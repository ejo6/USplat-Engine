import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s4_background import backproject  # noqa: E402


def test_backproject_respects_mask_and_pose():
    depth = np.full((4, 6), 2.0, np.float32)
    keep = np.ones((4, 6), bool)
    keep[:, :3] = False  # left half is a mover
    K = np.array([[3.0, 0, 3], [0, 3, 2], [0, 0, 1]])
    c2w = np.eye(4)
    c2w[:3, 3] = [10, 0, 0]
    pts, v, u = backproject(depth, K, c2w, keep, stride=1)
    assert len(pts) == 12 and (u >= 3).all()
    np.testing.assert_allclose(pts[:, 2], 2.0)
    assert (pts[:, 0] > 10).all()  # right half of the image, shifted by the camera position


def test_ssim_is_one_for_identical_images():
    torch = pytest.importorskip("torch")
    from s4_background import ssim_map
    a = torch.rand(1, 3, 32, 32)
    assert torch.allclose(ssim_map(a, a).mean(), torch.tensor(1.0), atol=1e-4)
    assert ssim_map(a, torch.rand(1, 3, 32, 32)).mean() < 0.5


def test_confident_drops_the_lowest_fraction():
    from s4_background import confident
    conf = np.arange(10, dtype=np.float32).reshape(2, 5)
    valid = np.ones((2, 5), bool)
    assert confident(conf, valid, 0.3).sum() == 7
    assert confident(conf, valid, 0).all()


def test_voxel_merge_averages_points_and_colours_per_voxel():
    from s4_background import voxel_merge
    pts = np.array([[0.01, 0, 0], [0.03, 0, 0], [0.5, 0, 0]])
    cols = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    p, c = voxel_merge(pts, cols, 0.1)
    order = np.argsort(p[:, 0])
    np.testing.assert_allclose(p[order], [[0.02, 0, 0], [0.5, 0, 0]])
    np.testing.assert_allclose(c[order], [[0.5, 0.5, 0], [0, 0, 1]])


def test_split_holdout():
    from s4_background import split_holdout
    train, test = split_holdout(10, 4)
    assert test == [2, 6] and sorted(train + test) == list(range(10))
    assert split_holdout(5, 0) == ([0, 1, 2, 3, 4], [])


def test_se3_exp_is_rigid_and_identity_at_zero():
    torch = pytest.importorskip("torch")
    from scipy.spatial.transform import Rotation
    from s4_background import se3_exp
    assert torch.allclose(se3_exp(torch.zeros(2, 6)), torch.eye(4).expand(2, 4, 4))
    d = torch.tensor([[0.1, -0.2, 0.3, 1.0, 2.0, 3.0]], dtype=torch.float64)
    T = se3_exp(d)[0].numpy()
    np.testing.assert_allclose(T[:3, :3], Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix(), atol=1e-10)
    np.testing.assert_allclose(T[3], [0, 0, 0, 1])
    d.requires_grad_()
    se3_exp(d).sum().backward()  # differentiable, so the poses can be learned
    assert d.grad.abs().sum() > 0


def test_fit_affine_undoes_an_exposure_change():
    torch = pytest.importorskip("torch")
    from s4_background import fit_affine
    src = torch.rand(500, 3)
    dst = src * 0.7 + 0.1
    assert torch.allclose(fit_affine(src, dst), dst, atol=1e-5)


@pytest.mark.parametrize("options", [[], ["--holdout", "2", "--eval-align-steps", "3", "--pose-opt", "--appearance",
                                          "--init-conf", "0.2", "--init-voxel", "0.05", "--depth-decay"]])
def test_main_runs_end_to_end_with_stand_in_gsplat(tmp_path, monkeypatch, options):
    """Defaults, then every S4 option on: on CPU, with a toy differentiable rasterizer in place of gsplat and LPIPS."""
    torch = pytest.importorskip("torch")
    import json
    import types
    from PIL import Image
    import s4_background

    W, H, n = 32, 18, 9
    for d in ("S0/frames", "S3/depth", "S3/raw_conf", "S2/masks/union"):
        (tmp_path / d).mkdir(parents=True)
    rng = np.random.default_rng(0)
    frames = []
    for f in range(n):
        Image.fromarray((rng.random((H, W, 3)) * 255).astype(np.uint8)).save(tmp_path / f"S0/frames/{f:05d}.jpg")
        mask = np.zeros((H, W), np.uint8)
        mask[:4, :4] = 255
        Image.fromarray(mask).save(tmp_path / f"S2/masks/union/{f:05d}.png")
        np.save(tmp_path / f"S3/depth/{f:05d}.npy", rng.uniform(2, 5, (9, 16)).astype(np.float32))
        np.save(tmp_path / f"S3/raw_conf/{f:05d}.npy", rng.random((9, 16)).astype(np.float16))
        c2w = np.eye(4)
        c2w[0, 3] = 0.1 * f
        frames.append({"f": f, "c2w": c2w.ravel().tolist()})
    (tmp_path / "S3/cameras.json").write_text(json.dumps({
        "fps": 30, "width": W, "height": H, "intrinsics": {"fx": 20, "fy": 20, "cx": 16, "cy": 9},
        "keyframes": list(range(0, n, 2)), "frames": frames}))

    def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, backgrounds, **kw):
        rgb = torch.sigmoid(colors[:, 0].mean(0) + opacities.mean() + scales.mean() + quats.mean()) \
            + viewmats[:, :3, 3].sum() * 0.01
        depth = means[:, 2].mean() + viewmats[:, 2, 3]
        img = torch.cat([rgb.expand(1, height, width, 3), depth.reshape(1, 1, 1, 1).expand(1, height, width, 1)], -1)
        return img, None, {}

    class MCMCStrategy:
        def __init__(self, **kw): pass
        def check_sanity(self, *a): pass
        def initialize_state(self): return {}
        def step_post_backward(self, *a, **kw): pass

    def export_splats(means, *a, save_to, **kw):
        Path(save_to).write_text(str(len(means)))

    class LPIPS(torch.nn.Module):
        def __init__(self, **kw): super().__init__()
        def forward(self, a, b): return (a - b).abs().mean(1, keepdim=True)

    gsplat = types.ModuleType("gsplat")
    gsplat.rasterization, gsplat.export_splats = rasterization, export_splats
    strategy = types.ModuleType("gsplat.strategy")
    strategy.MCMCStrategy = MCMCStrategy
    monkeypatch.setitem(sys.modules, "gsplat", gsplat)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", strategy)
    monkeypatch.setitem(sys.modules, "lpips", types.SimpleNamespace(LPIPS=LPIPS))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["s4", "--work", str(tmp_path), "--steps", "20", "--init", "200", *options])
    s4_background.main()

    stats = json.loads((tmp_path / "S4/train.json").read_text())
    if not options:  # defaults: no held-out scores, no refined cameras, same init as before
        assert stats["test"] is None and not (tmp_path / "S4/cameras.json").exists() and 180 < stats["splats"] <= 200  # box crop
        return
    assert stats["test"]["views"] == 2 and {"psnr", "psnr_cc", "ssim", "lpips"} <= set(stats["test"])
    assert stats["options"]["pose_opt"] and stats["options"]["holdout"] == 2
    refined = json.loads((tmp_path / "S4/cameras.json").read_text())
    assert len(refined["frames"]) == n and refined["refinedBy"] == "S4 --pose-opt"
    assert stats["splats"] < 200 and (tmp_path / "S4/world.ply").read_text() == str(stats["splats"])  # voxel merge
