# Splat quality work

How we measure splat quality, the options added to improve it, and what is still to do. Stage details: [recon-pipeline.md](recon-pipeline.md). Running: [pipeline-runner.md](pipeline-runner.md).

## Where quality is lost (as of the hackathon build)

- **Cameras (S3):**
  - Poses come from one DA3 feed-forward solve at 504 px. There is no bundle adjustment and no lens distortion model.
  - Intrinsics are the median over keyframes.
  - Keyframes are a fixed every 6th frame (5 fps), whether or not the frame is blurred.
- **Training (S4):**
  - Poses are frozen.
  - The init is 300k points picked at random from back-projected DA3 depth, with DA3's confidence unused.
  - The DA3 depth loss stays at full weight for the whole run.
  - Nothing compensates for the phone's auto-exposure.
- **Measurement:** S9b scores mostly frames the splat was trained on, so it can't tell a better splat from an overfit one.

## Measuring: held-out views

`--set S4.holdout=8` leaves every 8th keyframe out of training (and out of the init points), then scores those views on non-mover pixels.

| Score | Meaning | Better |
|---|---|---|
| `psnr` | Colour error | higher |
| `psnr_cc` | PSNR after a least-squares colour fit, so exposure differences don't count | higher |
| `ssim` | Structure | higher |
| `lpips` | Perceptual distance (AlexNet), the closest of the four to "looks right" | lower |

- **Fitting each held-out pose first:** before scoring, each held-out view's pose is fitted to the frozen splat for `--eval-align-steps` (default 200). Without this, a `--pose-opt` run would be scored at DA3's unrefined poses and look worse than it is. All runs get the fit, so the comparison is fair.
- **Where the scores land:** in `S4/train.json` (`test`, with per-view scores), `run.json` (`test`) and `runs.jsonl`.
- **Compare runs with:** `python pipeline/tools/runs.py work/<id> [work/<id2> ...]`.
- **Fair comparisons only:** compare runs with the same `holdout` (they score the same views). Turn holdout off for the final build of a world, since it trains on 1/8 fewer views.

## Options

All are off by default, so a plain run reproduces the demo worlds. `--preset refine` turns them all on.

| Option | Targets | What it does |
|---|---|---|
| `S3.sharp=true` | Blur, low light | The keyframe is the sharpest frame of each 6-frame window (variance of the Laplacian at 320 px), plus the first and last frames. |
| `S4.pose-opt=true` | DA3 pose error | Learns a rigid correction per keyframe (rotation vector + translation, Adam at `--pose-lr` 1e-5, applied to world-to-camera). Writes `S4/cameras.json`. |
| `S4.appearance=true` | Auto-exposure, white balance | Learns a 3×3 + bias colour transform per keyframe on the render. The *average* transform is held at the identity, so the splat keeps the true colours. The viewer never applies the transforms. |
| `S4.init-conf=0.2` | Noisy init | Drops the lowest 20% of each keyframe's DA3 confidence before back-projecting. |
| `S4.init-voxel=0.02` | Duplicated init | Averages init points per 2 cm voxel, so they spread over the scene, then samples `--init` of them. |
| `S4.depth-decay=true` | Monocular depth bias | Fades the depth loss linearly to 0, so the image loss decides the fine geometry. |
| `S3.kf-fps=10` | Too few views | Already existed: twice the training views (DA3 chunks past 360 keyframes). |

**Refined cameras:**
- With `--pose-opt`, `S4/cameras.json` holds S3's cameras with the refined keyframe poses (held-out ones as fitted), re-interpolated to every frame.
- S5, S9a (the packaged `s0/cameras.json`) and S9b read it, so the ride-along camera matches the splat.
- S4a, S6 and S8 run before S4 and still use S3's poses, so people can be off by the size of the correction (printed in `run.err` as `pose-opt: keyframe centres moved …`). If the shifts turn out bigger than a few cm, move people placement onto the refined cameras.

## Experiment protocol

1. Pick 3–4 benchmark clips, each one continuous shot:
   - a daylight 0.5× walk (our best case);
   - a low-light clip;
   - one with people;
   - one with a long camera path.
2. Run each with `--no-people --set S4.holdout=8`:
   - defaults;
   - each option alone;
   - `--preset refine`.

   S0–S3 are cached after the first run. Only `S3.sharp` re-runs DA3, because it changes the keyframes.
   ```bash
   pipeline/remote.sh <box> clip.mov --no-people --set S4.holdout=8
   pipeline/remote.sh <box> --id clip --no-people --set S4.holdout=8 --set S4.pose-opt=true
   pipeline/remote.sh <box> --id clip --no-people --set S4.holdout=8 --preset refine
   python pipeline/tools/runs.py work/clip
   ```
3. Keep what helps (mostly LPIPS, then PSNR), fold it into the defaults, and record the numbers below.
4. Look at the worlds too: off-path views (`qa/view_*.jpg`, or walking around) can get worse while held-out scores improve.

## Results

No held-out comparison yet: the protocol above hasn't been run. The `refine` preset did build the v2 worlds of 2026-11-29 (all options on, 30k steps, no holdout). Their numbers aren't comparable across clips, but they show where it struggles:

| World | Train PSNR | S9b align PSNR / SSIM | Splats | Notes |
|---|---|---|---|---|
| IMG_6716 v2 | 36.0 | 28.5 / 0.962 | 1.42M | Phone clip; pose-opt moved keyframes 0.6 cm median, 2.2 cm max |
| IMG_6722 v2 | 33.2 | 24.2 / 0.944 | 1.37M | Phone clip |
| IMG_6723 v2 | 31.5 | 23.7 / 0.908 | 1.41M | Phone clip |
| 2PBXchYQdao v2 | 29.9 | 22.4 / 0.871 | 1.47M | YouTube |
| h357f076SRw v2 | 28.4 | 19.4 / 0.783 | 1.41M | YouTube, dense forest |
| CEl6P5wo6ro v2 | 20.2 | 18.4 / 0.769 | 0.65M | YouTube, dark stone chamber with a crowd: failed (blurry) |


| Clip | Run | psnr | psnr_cc | ssim | lpips | Notes |
|---|---|---|---|---|---|---|

## Next, depending on results

- **Bundle adjustment:** if `pose-opt` gains a lot, do it at full resolution. Start COLMAP's `point_triangulator` and bundle adjuster from DA3's poses, with a radial distortion model (for 0.5× clips). That also gives a sparse, multi-view-consistent init point cloud.
- **Low light:** denoise frames before S3/S4.
- **Novel views (±10°):** render nearby off-path views, repair them with a diffusion model (Difix3D+ style) and train on them. Do this after the rest, since it's the most expensive.
