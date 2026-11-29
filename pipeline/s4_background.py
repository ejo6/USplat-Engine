"""S4 background splat (E-04, PRD §7.2 S4, FR-12). See docs/recon-pipeline.md and docs/splat-quality.md.

gsplat training on the keyframes with the S3b cameras, directly in our world frame (no normalization).
Movers (S2 union mask) are excluded from BOTH the RGB and the depth losses (Orbis PR #80): the rendered
image/depth is replaced by the target inside the mask, so those pixels give no error and no gradient.
MCMC densification with a fixed splat cap; init from DA3 keyframe depth.
Holes (E-07): mask pixels no keyframe ever saw (S4a) are supervised with the LaMa-inpainted frame at --hole-weight.
Quality options (all off by default, so a default run matches the demo worlds):
  --holdout N        every Nth keyframe is left out of training and scored (PSNR/SSIM/LPIPS) after it
  --pose-opt         learn a small pose correction per keyframe; refined cameras go to S4/cameras.json
  --appearance       learn a colour/exposure correction per keyframe (phone auto-exposure)
  --init-conf q      drop the lowest-confidence fraction q of DA3 depth per keyframe from the init points
  --init-voxel m     merge init points into m-sized voxels instead of sampling them at random
  --depth-decay      fade the DA3 depth loss linearly to 0 over training

  in : work/<id>/S0/frames/*.jpg, S3/cameras.json, S3/depth/<stem>.npy (E-03), S3/raw_conf/<stem>.npy,
       S2/masks/union/<stem>.png (A-01), S4/holes/<stem>.png + .jpg (S4a, optional)
  out: work/<id>/S4/world.ply     standard 3DGS ply, world frame, cropped to the scene box
       work/<id>/S4/train.json    {steps, seconds, splats, psnr (train views), test (held-out scores), options}
       work/<id>/S4/cameras.json  only with --pose-opt: S3's cameras with the refined poses (S5, S9 read it)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

STAGE = "S4"
CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def progress(pct, eta=None):
    print(json.dumps({"stage": STAGE, "pct": round(pct, 1), "eta": None if eta is None else int(eta)}), flush=True)


def fail(detail):
    print(json.dumps({"error": "reconstruction_failed", "detail": detail}), flush=True)
    sys.exit(1)


def backproject(depth, K, c2w_cv, keep, stride):
    """depth (h,w) with K at that resolution, OpenCV c2w -> (N,3) world points and their pixel rows/cols."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    m = keep[v, u] & (depth[v, u] > 0)
    u, v = u[m], v[m]
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    pts = np.stack([x, y, z, np.ones_like(z)], 1) @ c2w_cv.T
    return pts[:, :3], v, u


def confident(conf, valid, drop):
    """Mask of pixels at or above the `drop` quantile of this frame's DA3 confidence (among valid pixels)."""
    if drop <= 0 or not valid.any():
        return np.ones_like(valid)
    return conf >= np.quantile(conf[valid], drop)


def voxel_merge(pts, cols, size):
    """Average the points (and their colours) that share a `size` m voxel: one init splat per voxel."""
    _, inv, cnt = np.unique(np.floor(pts / size).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    mean = lambda a: np.stack([np.bincount(inv, a[:, i]) for i in range(a.shape[1])], 1) / cnt[:, None]
    return mean(pts), mean(cols)


def split_holdout(n, every):
    """Keyframe positions -> (train, test). Every `every`-th is held out, offset into the middle of its block."""
    test = set(range(every // 2, n, every)) if every else set()
    return [j for j in range(n) if j not in test], sorted(test)


def se3_exp(d):
    """(N,6) [rotation vector, translation] -> (N,4,4) rigid transforms; identity at 0."""
    import torch
    S = torch.zeros(len(d), 4, 4, dtype=d.dtype, device=d.device)
    w = d[:, :3]
    S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    S[:, 1, 0], S[:, 2, 0], S[:, 2, 1] = w[:, 2], -w[:, 1], w[:, 0]
    S[:, :3, 3] = d[:, 3:]
    return torch.linalg.matrix_exp(S)


def fit_affine(src, dst):
    """(P,3) colours: src mapped by the least-squares affine colour transform onto dst."""
    import torch
    X = torch.cat([src, torch.ones_like(src[:, :1])], 1)
    return X @ torch.linalg.lstsq(X, dst).solution


def ssim_map(a, b, window=11, sigma=1.5):
    """(1,3,H,W) images in [0,1] -> SSIM map (1,3,H,W)."""
    import torch
    import torch.nn.functional as F
    g = torch.exp(-((torch.arange(window, device=a.device) - window // 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum())[None, :] * (g / g.sum())[:, None]
    k = g.expand(3, 1, window, window)
    f = lambda x: F.conv2d(x, k, padding=window // 2, groups=3)
    mu_a, mu_b = f(a), f(b)
    s_a, s_b, s_ab = f(a * a) - mu_a**2, f(b * b) - mu_b**2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    return ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_a + s_b + c2))


def needle_log_ratio(log_scales):
    """log(longest / middle axis). Flat discs (thin third axis) are fine on surfaces; needles streak off the path."""
    s = log_scales.sort(1).values
    return s[:, 2] - s[:, 1]


def psnr(err2, keep):
    """Masked PSNR from squared error (1,H,W,3) and keep (1,H,W,1)."""
    return -10 * math.log10(max((err2 * keep).sum().item() / (keep.sum().item() * 3), 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path, help="work/<id>")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--cap", type=int, default=1_500_000, help="max splats (PRD §10.8 LoD budget)")
    ap.add_argument("--init", type=int, default=300_000, help="initial splats from DA3 depth")
    ap.add_argument("--sh-degree", type=int, default=1)
    ap.add_argument("--depth-weight", type=float, default=0.1)
    ap.add_argument("--max-dist", type=float, default=80, help="drop init points farther than this from their camera (m)")
    ap.add_argument("--hole-weight", type=float, default=0.2, help="loss weight of LaMa-filled hole pixels (S4a)")
    ap.add_argument("--max-needle", type=float, default=5, help="longest/middle splat axis ratio allowed before the penalty")
    ap.add_argument("--needle-weight", type=float, default=0.1)
    ap.add_argument("--holdout", type=int, default=0, help="hold out every Nth keyframe and score it (0 = train on all)")
    ap.add_argument("--eval-align-steps", type=int, default=200,
                    help="per held-out view, steps fitting its pose to the frozen splat before scoring")
    ap.add_argument("--pose-opt", action="store_true", help="learn a pose correction per keyframe")
    ap.add_argument("--pose-lr", type=float, default=1e-5, help="Adam lr of the pose corrections (rad and m)")
    ap.add_argument("--appearance", action="store_true", help="learn a colour/exposure correction per keyframe")
    ap.add_argument("--init-conf", type=float, default=0, help="drop this lowest-confidence fraction of DA3 depth (0-1)")
    ap.add_argument("--init-voxel", type=float, default=0, help="merge init points per voxel of this size in m (0 = random)")
    ap.add_argument("--depth-decay", action="store_true", help="fade the depth loss linearly to 0 over training")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = args.work / STAGE
    if (out / "world.ply").exists() and not args.force:
        print(f"{out / 'world.ply'} exists, skipping", file=sys.stderr)
        return
    cams = json.loads((args.work / "S3" / "cameras.json").read_text())
    W, H, I = cams["width"], cams["height"], cams["intrinsics"]
    stems = [p.stem for p in sorted((args.work / "S0" / "frames").glob("*.jpg"))]
    kf = cams["keyframes"]
    mask_dir = args.work / "S2" / "masks" / "union"
    if not mask_dir.exists():
        print("warning: no S2 union masks, movers will be baked into the splat", file=sys.stderr)
    else:  # a keyframe without its mask would bake people in, so leave it out
        dropped = [f for f in kf if not (mask_dir / f"{stems[f]}.png").exists()]
        kf = [f for f in kf if f not in dropped]
        if dropped:
            print(f"warning: {len(dropped)} keyframes have no S2 mask and are skipped", file=sys.stderr)
    train, test = split_holdout(len(kf), args.holdout)
    c2w_cv = np.array([cams["frames"][f]["c2w"] for f in kf]).reshape(-1, 4, 4) @ CV_FROM_GL
    K = np.array([[I["fx"], 0, I["cx"]], [0, I["fy"], I["cy"]], [0, 0, 1]])
    progress(0)

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from scipy.spatial import cKDTree
    from gsplat import export_splats, rasterization
    from gsplat.strategy import MCMCStrategy
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # Load keyframes: RGB, keep mask (1 = background), DA3 world depth. Init points come from training views only.
    imgs, keeps, holes, depths, pts, cols = [], [], [], [], [], []
    for j, f in enumerate(kf):
        rgb = np.asarray(Image.open(args.work / "S0" / "frames" / f"{stems[f]}.jpg").convert("RGB"))
        keep = np.ones((H, W), bool)
        if (mask_dir / f"{stems[f]}.png").exists():
            keep = np.asarray(Image.open(mask_dir / f"{stems[f]}.png").convert("L")) < 128
        hole = np.zeros((H, W), bool)
        if (hole_png := args.work / "S4" / "holes" / f"{stems[f]}.png").exists():  # E-07: LaMa fill as the target there
            hole = np.asarray(Image.open(hole_png).convert("L")) >= 128
            rgb = np.where(hole[..., None], np.asarray(Image.open(hole_png.with_suffix(".jpg")).convert("RGB")), rgb)
        holes.append(torch.from_numpy(hole))
        d = np.load(args.work / "S3" / "depth" / f"{stems[f]}.npy").astype(np.float32)
        dh, dw = d.shape
        keep_d = np.asarray(Image.fromarray(keep).resize((dw, dh), Image.NEAREST))
        d[d > args.max_dist] = 0
        imgs.append(torch.from_numpy(rgb))
        keeps.append(torch.from_numpy(keep))
        depths.append(torch.from_numpy(np.where(keep_d, d, 0)))
        if j in test:
            continue
        if args.init_conf > 0:
            conf = np.load(args.work / "S3" / "raw_conf" / f"{stems[f]}.npy").astype(np.float32)
            keep_d = keep_d & confident(conf, keep_d & (d > 0), args.init_conf)
        Kd = K * np.array([[dw / W], [dh / H], [1]])
        p, v, u = backproject(d, Kd, c2w_cv[j], keep_d, stride=2)
        pts.append(p)
        cols.append(np.asarray(Image.fromarray(rgb).resize((dw, dh)))[v, u] / 255.0)
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    if args.init_voxel > 0:
        pts, cols = voxel_merge(pts, cols, args.init_voxel)
    sel = np.random.default_rng(0).choice(len(pts), min(args.init, len(pts)), replace=False)
    pts, cols = pts[sel], cols[sel]
    lo, hi = np.percentile(pts, 0.5, 0), np.percentile(pts, 99.5, 0)
    box = (lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    cam_centers = c2w_cv[:, :3, 3]
    scene_scale = 1.1 * max(1.0, np.linalg.norm(cam_centers - cam_centers.mean(0), axis=1).max())
    print(f"{len(train)} training + {len(test)} held-out keyframes, {len(pts)} init points, "
          f"scene scale {scene_scale:.2f}", file=sys.stderr)

    imgs = torch.stack(imgs).to(dev)  # uint8 (N,H,W,3)
    keeps = torch.stack(keeps).to(dev)
    holes = torch.stack(holes).to(dev)
    depths = torch.stack(depths).to(dev)
    viewmats = torch.from_numpy(np.linalg.inv(c2w_cv)).float().to(dev)
    Kt = torch.from_numpy(K).float().to(dev)[None]

    # Gaussians (MCMC init: opacity 0.5, scale 0.1 x mean distance to 3 nearest neighbours).
    nn_d = cKDTree(pts).query(pts, k=4)[0][:, 1:].mean(1)
    n = len(pts)
    C0 = 0.28209479177387814  # SH band 0
    params = torch.nn.ParameterDict({
        "means": torch.from_numpy(pts).float(),
        "scales": torch.log(torch.from_numpy(np.maximum(nn_d, 1e-4) * 0.1)).float()[:, None].repeat(1, 3),
        "quats": F.normalize(torch.randn(n, 4), dim=-1),
        "opacities": torch.logit(torch.full((n,), 0.5)),
        "sh0": ((torch.from_numpy(cols).float() - 0.5) / C0)[:, None, :],
        "shN": torch.zeros(n, (args.sh_degree + 1) ** 2 - 1, 3),
    }).to(dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    means_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / args.steps))
    strategy = MCMCStrategy(cap_max=args.cap, refine_stop_iter=int(args.steps * 0.85))
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state()
    # Per-keyframe corrections, not part of the splat: pose (rotation vector + translation, applied to the
    # world-to-camera matrix) and colour (3x3 + bias on the render). Both start at the identity.
    extra = []
    poses = torch.zeros(len(kf), 6, device=dev, requires_grad=True)
    if args.pose_opt:
        extra.append(torch.optim.Adam([poses], lr=args.pose_lr))
    color_m = torch.eye(3, device=dev).repeat(len(kf), 1, 1).requires_grad_()
    color_b = torch.zeros(len(kf), 3, device=dev, requires_grad=True)
    if args.appearance:
        extra.append(torch.optim.Adam([color_m, color_b], lr=5e-4))
    progress(5)

    def render(p, vm, deg, bg):
        return rasterization(
            p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
            torch.cat([p["sh0"], p["shN"]], 1), vm, Kt, W, H, sh_degree=deg, render_mode="RGB+ED", packed=False,
            backgrounds=bg)

    t0, psnrs = time.time(), []
    rng = np.random.default_rng(0)
    for step in range(args.steps):
        j = train[int(rng.integers(len(train)))]
        gt = imgs[j].float()[None] / 255
        keep = keeps[j][None, ..., None].float()
        hole = holes[j][None, ..., None].float()
        vm = se3_exp(poses[j:j + 1]) @ viewmats[j:j + 1] if args.pose_opt else viewmats[j:j + 1]
        # Random background: any see-through gap shows a random colour and is penalized, so the splat has to be
        # opaque everywhere the frame has content. With a black background, dark mist got faked by dark floaters.
        out_img, alpha, info = render(params, vm, min(step // 1000, args.sh_degree), torch.rand(1, 3, device=dev))
        img = out_img[..., :3]
        if args.appearance:
            img = img @ color_m[j].T + color_b[j]
        rgb = img * keep + gt * (1 - keep)  # movers: no error, no gradient
        # Holes (inside the mask): w*render + (1-w)*LaMa, so their error and gradient are scaled by hole_weight.
        rgb = rgb + hole * args.hole_weight * (img - gt)
        l1 = (rgb - gt).abs().mean()
        ssim = ssim_map(rgb.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)).mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim)
        # Depth: rendered expected depth at DA3 resolution vs DA3, relative L1 where DA3 is valid (movers already 0).
        dgt = depths[j]
        dr = F.interpolate(out_img[..., 3:4].permute(0, 3, 1, 2), size=dgt.shape, mode="area")[0, 0]
        valid = dgt > 0
        dw_ = args.depth_weight * (1 - step / args.steps if args.depth_decay else 1)
        if valid.any() and dw_ > 0:
            loss = loss + dw_ * ((dr[valid] - dgt[valid]).abs() / dgt[valid]).mean()
        loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean() + 0.01 * torch.exp(params["scales"]).mean()
        # KAN-81: needle splats look right from the filmed views but streak off the path. Penalize log(longest/middle) past the cap.
        loss = loss + args.needle_weight * F.relu(needle_log_ratio(params["scales"]) - math.log(args.max_needle)).mean()
        if args.appearance:  # keep the average correction at the identity, so the splat keeps the true colours
            loss = loss + ((color_m.mean(0) - torch.eye(3, device=dev)) ** 2).sum() + (color_b.mean(0) ** 2).sum()
        loss.backward()
        for o in [*opts.values(), *extra]:
            o.step()
            o.zero_grad(set_to_none=True)
        means_sched.step()
        strategy.step_post_backward(params, opts, state, step, info, lr=means_sched.get_last_lr()[0])
        if step >= args.steps - 500:
            with torch.no_grad():
                psnrs.append(psnr((rgb - gt) ** 2, keep))
        if step % max(1, args.steps // 100) == 0 and step:
            el = time.time() - t0
            progress(5 + 85 * step / args.steps, el / step * (args.steps - step))

    frozen = {k: v.detach() for k, v in params.items()}
    test_report = evaluate(frozen, render, test, imgs, keeps, viewmats, poses, args, dev) if test else None
    progress(98)

    with torch.no_grad():
        m = params["means"]
        inside = ((m >= torch.tensor(box[0], device=dev)) & (m <= torch.tensor(box[1], device=dev))).all(1)
        out.mkdir(parents=True, exist_ok=True)
        export_splats(m[inside], params["scales"][inside], params["quats"][inside], params["opacities"][inside],
                      params["sh0"][inside], params["shN"][inside], format="ply", save_to=str(out / "world.ply"))
    refined = out / "cameras.json"
    refined.unlink(missing_ok=True)
    if args.pose_opt:  # refined keyframe poses (held-out ones as aligned in evaluate), re-interpolated to every frame
        from s3_cameras import interpolate_c2w
        with torch.no_grad():
            vm = (se3_exp(poses) @ viewmats).cpu().numpy().astype(np.float64)
        c2w_gl = interpolate_c2w(kf, np.linalg.inv(vm) @ CV_FROM_GL, len(cams["frames"]))
        shift = np.linalg.norm(c2w_gl[kf, :3, 3] - (c2w_cv @ CV_FROM_GL)[:, :3, 3], axis=1)
        print(f"pose-opt: keyframe centres moved median {np.median(shift) * 100:.1f} cm, max {shift.max() * 100:.1f} cm",
              file=sys.stderr)
        refined.write_text(json.dumps({**cams, "refinedBy": "S4 --pose-opt", "frames": [
            {"f": i, "c2w": [round(float(x), 6) for x in c2w_gl[i].ravel()]} for i in range(len(c2w_gl))]}))
    stats = {"steps": args.steps, "seconds": round(time.time() - t0), "splats": int(inside.sum()),
             "psnr": round(float(np.mean(psnrs)), 2) if psnrs else None, "box": [box[0].tolist(), box[1].tolist()],
             "over_needle": round(float((needle_log_ratio(params["scales"][inside]) > math.log(args.max_needle)).float().mean()), 4),
             "test": test_report,
             "options": {k: getattr(args, k) for k in ("holdout", "pose_opt", "appearance", "init_conf", "init_voxel",
                                                       "depth_decay", "init", "cap", "sh_degree", "depth_weight")}}
    (out / "train.json").write_text(json.dumps(stats, indent=1))
    print(f"S4: {stats}", file=sys.stderr)
    progress(100, 0)


def evaluate(params, render, test, imgs, keeps, viewmats, poses, args, dev):
    """Score held-out keyframes on non-mover pixels. Each view's pose is first fitted to the frozen splat for
    --eval-align-steps, so runs with and without --pose-opt are compared on the splat, not on DA3's pose error.
    psnr_cc is PSNR after a least-squares colour fit (exposure differences removed). Aligned poses go into `poses`."""
    import lpips
    import torch
    lpips_fn = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev)
    deg, black = args.sh_degree, torch.zeros(1, 3, device=dev)
    frames = []
    for j in test:
        gt = imgs[j].float()[None] / 255
        keep = keeps[j][None, ..., None].float()
        delta = torch.zeros(1, 6, device=dev, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=5e-4)
        for _ in range(args.eval_align_steps):
            img = render(params, se3_exp(delta) @ viewmats[j:j + 1], deg, black)[0][..., :3]
            loss = ((img - gt).abs() * keep).sum() / keep.sum()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            poses[j] = delta[0]
            img = render(params, se3_exp(delta) @ viewmats[j:j + 1], deg, black)[0][..., :3].clamp(0, 1)
            comp = img * keep + gt * (1 - keep)  # movers count as perfect, then are left out of the means
            k = keep[0, ..., 0] > 0
            cc = img.clone()
            cc[0][k] = fit_affine(img[0][k], gt[0][k]).clamp(0, 1)
            nchw = lambda x: x.permute(0, 3, 1, 2)
            smap = ssim_map(nchw(comp), nchw(gt)).mean(1)[0]
            lmap = lpips_fn(nchw(comp) * 2 - 1, nchw(gt) * 2 - 1)[0, 0]
            frames.append({"j": j, "psnr": round(psnr((img - gt) ** 2, keep), 2),
                           "psnr_cc": round(psnr((cc - gt) ** 2, keep), 2),
                           "ssim": round(smap[k].mean().item(), 4), "lpips": round(lmap[k].mean().item(), 4)})
    mean = lambda key: round(float(np.mean([f[key] for f in frames])), 4)
    report = {"views": len(frames), **{key: mean(key) for key in ("psnr", "psnr_cc", "ssim", "lpips")}, "frames": frames}
    print(f"held-out ({report['views']} views): psnr {report['psnr']} (colour-fitted {report['psnr_cc']}), "
          f"ssim {report['ssim']}, lpips {report['lpips']}", file=sys.stderr)
    return report


if __name__ == "__main__":
    main()
