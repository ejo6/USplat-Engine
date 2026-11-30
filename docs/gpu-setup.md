# GPU box setup (S-07 / KAN-19)

How the GPU box is built and how to bring a fresh pod back up. Weights live on the global volume and the built envs are snapshotted onto it, so a new pod needs one `link` command plus the time to untar the snapshot.

## Box

| | |
|---|---|
| Provider | RunPod (Vultr Cloud GPUs were unavailable in every region) |
| GPU | 1× A40 48 GB, On-Demand, **$0.60/h**. Datacenter **CA-MTL-1**, which also has H100 (Low availability) for jobs that run out of memory on 48 GB |
| Image | `runpod/pytorch:2.1.0-cu1290-torch280-ubuntu2404` (driver supports CUDA 13.x, so it runs every env below) |
| Volume | **Global volume** mounted at `/workspace` (usable from any datacenter, so the GPU type can change). It is GeeseFS (S3-backed): **data only**. No execute bits, and `chmod`, `chown` and setting timestamps are all refused, so nothing that runs can live there (Miniforge, conda envs, git clones and Rust all fail). Symlinks and plain reads/writes work. First 100 GB free, then $0.09/GB/month + IOPS; delete it when done |
| Container disk | Wiped on every new pod. Use at least 100 GB (a 200 GB disk was used): the five envs are about 43 GB, the box about 51 GB in total, and `lhm`'s SAM 2 build temporarily pulls an 8 GB torch, which filled a 50 GB disk twice. Everything that executes lives in `/root/box` and is symlinked into `/workspace` (`envs`, `miniforge`, `src`, `cargo`, `rust`, `work`, `uploads`, `repo/worlds`, `.cache/torch*`), so `/workspace/envs/...` paths keep working. `setup_gpu.sh snapshot` tars it onto the volume and `link` restores it on a new pod. `work/` and `worlds/` are not snapshotted: a new pod restarts from S0, and `remote.sh` copies `worlds/<id>` to your laptop |
| Teammate access | Public keys in `/workspace/authorized_keys` are re-added to every new pod by `setup_gpu.sh link` |
| Pod settings | SSH over exposed TCP (port 22); global volume mount `/workspace` |
| Arch | The CUDA arch list is `8.6;9.0` (A40, H100) in `run.py` and `smoke.sh`. An A100 is 8.0: add it and clear `/workspace/.cache/torch_extensions` before switching |
| Access | Add your SSH public key in RunPod **Settings → SSH Public Keys** before deploying. Use the pod's **Connect → "SSH over exposed TCP"** line (`ssh root@<ip> -p <port>`); the IP and port change for every new pod |

## Layout

```
/workspace/  (global volume, data only)
  hf/               HF_HOME (all Hugging Face weights)
  weights/          LHM/pretrained_models, GVHMR/checkpoints (symlinked into src/ by setup_gpu.sh base)
  models/           SMPL/SMPL-X (copied by hand)
  cache/            box.tar.zst + box.tar.zst.ok: the snapshot below
  .cache/torch/     symlink -> container disk (torch hub: big-lama, lpips weights; part of the snapshot)
  .env              HF_TOKEN etc. (never commit)
  repo/pipeline/ repo/config/  copy of this repo's pipeline/ and config/ (remote.sh rsyncs them)
  envs/ miniforge/ src/ cargo/ rust/ work/ uploads/ repo/worlds/ .cache/torch_extensions/   symlinks -> /root/box/...
/root/box/  (container disk) the real miniforge, envs, src/<repo> (cloned --depth 1, unpinned), cargo, rust, work, uploads, worlds, cache
```

The snapshot (`/workspace/cache/box.tar.zst`) holds `miniforge`, `envs`, `src` (weights are symlinks, so not included), `cache/torch` and `cache/torch_extensions` (gsplat's compiled kernels). Re-run `setup_gpu.sh snapshot` after you change an env.

## Fresh pod (volume already set up)

```bash
rsync -rl pipeline config root@<ip>:/workspace/repo/ -e "ssh -p <port>"            # if the scripts changed
ssh root@<ip> -p <port> 'bash /workspace/repo/pipeline/envs/setup_gpu.sh link'    # symlinks, keys, apt, PATH/HF_HOME in .bashrc, restores the snapshot
```

Run scripts with `bash script.sh` (no exec bit on the volume). Use `rsync -rl` (not `-a` or `-t`): the volume rejects `chown` and timestamps. When extracting tar onto the volume use `--no-same-owner --no-same-permissions -m`, and extract to the real path, not through a symlink.

## Building from scratch (new volume)

Put `HF_TOKEN=...` in `/workspace/.env` first (SAM 3 is gated), then:

```bash
ssh root@<ip> -p <port> 'mkdir -p /workspace/repo'
rsync -rl pipeline config root@<ip>:/workspace/repo/ -e "ssh -p <port>"
ssh root@<ip> -p <port> 'bash /workspace/repo/pipeline/envs/setup_gpu.sh'   # link + base + 5 envs + weights + snapshot; re-runnable
bash pipeline/envs/smoke.sh da3 gsplat sam3 spark gvhmr                      # optional; set SMOKE_CLIP=<mp4>, the default clip needs a Pi3 clone
```

`setup_gpu.sh base` installs Miniforge, the `src/` repos and Spark's `build-lod` (Rust is only installed to build it); `setup_gpu.sh <env> ...` builds only those envs; `download_weights.sh` can be run alone. SMPL/SMPL-X are not downloaded: copy or link them to `/workspace/models/smplx` and `/workspace/models/smpl` (see Weights), then re-run `download_weights.sh` to link them into GVHMR. A snapshot is only taken if every env built.

## Versions

The pod is **Ubuntu 24.04**, CUDA toolkit **12.9**, system torch **2.8.0** (image `runpod/pytorch:2.1.0-cu1290-torch280-ubuntu2404`, where 2.1.0 is the RunPod template version). The system torch is never used: each env below has its own torch with its own bundled CUDA runtime, and the driver supports CUDA 13.x, so all of them run. `nvcc` comes from the conda `cuda-toolkit` (12.4 in `recon`, 12.1 in `lhm`), not from the image.

## Envs

Run with `/workspace/envs/<name>/bin/python` (no activation needed). Specs: `pipeline/envs/<name>.yml`; the extra install steps are in `setup_gpu.sh`.

| Env | Python / torch | Contents | Used by |
|---|---|---|---|
| `recon` | 3.11 / 2.5.1 cu124 | Depth Anything 3 (editable), gsplat 1.5.3, lpips (S4 held-out scores), plyfile, conda `cuda-toolkit=12.4`. Also runs `run.py` itself, S0 (system ffmpeg) and S4a LaMa (TorchScript) | S0, S3–S5, S9 |
| `sam3` | 3.12 / 2.7.1 cu126 | SAM 3 repo (editable) + transformers 5.24 (`Sam3VideoModel`, used by `s2_masks.py`) + kernels | S2 (Adam) |
| `people` | 3.10 / 2.3.0 cu121 | GVHMR (editable, pytorch3d wheel) | S6 |
| `lhm` | 3.10 / 2.3.0 cu121 | LHM requirements, pytorch3d, BasicSR, SAM 2 fork, diff-gaussian-rasterization, simple-knn, conda `cuda-toolkit=12.1` | S7 (Adam) |
| `depth` | 3.10 / 2.1.1 cu121 | Video Depth Anything requirements | S8 (Adam) |

Spark `build-lod` (S9a) is a Rust binary at `/workspace/src/spark/rust/target/release/build-lod` (override with `$BUILD_LOD`), built with `cargo build --release` in `rust/build-lod`. Its toolchain is in `/workspace/rust` and `/workspace/cargo`.

**Compiling CUDA code (gsplat JIT, LHM extensions):** the conda `cuda-toolkit` puts headers under `targets/`. `run.py` sets the variables below for each stage itself. For running a script by hand, export them first (as `smoke.sh` does):

```bash
R=/workspace/envs/recon; T=$R/targets/x86_64-linux
export CUDA_HOME=$R CPATH=$T/include LIBRARY_PATH=$T/lib PATH=$R/bin:$PATH \
       TORCH_CUDA_ARCH_LIST="8.6;9.0" TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions
```

The compiled gsplat kernels are cached in `/workspace/.cache/torch_extensions`, so only the first run on a volume pays the ~4 min compile.

## Weights

All via `download_weights.sh`. Hugging Face models land in `HF_HOME=/workspace/hf`.

| Model | Source | Notes |
|---|---|---|
| DA3 | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | Best quality; CC BY-NC |
| SAM 3 | `facebook/sam3` | Gated: needs `HF_TOKEN` in `/workspace/.env` from an account with approved access |
| Video Depth Anything | `depth-anything/Metric-Video-Depth-Anything-Small` | Symlinked into `src/Video-Depth-Anything/checkpoints/` (S8) |
| big-lama | TorchScript `big-lama.pt` (GitHub release of simple-lama-inpainting) | `/workspace/.cache/torch/hub/checkpoints/` (S4a) |
| GVHMR | HF mirror `camenduru/GVHMR` → `src/GVHMR/inputs/checkpoints/` | dpvo, gvhmr, hmr2, vitpose, yolo |
| LHM | ModelScope `Damo_XR_Lab/LHM-1B` (6.9 GB, about 30 min) + LHM prior tar (Aliyun) → `src/LHM/pretrained_models/` | The model is linked at `pretrained_models/Damo_XR_Lab/LHM-1B`, the first place LHM looks; see Gotchas. The prior is an 18.8 GB tar, extracted then deleted |
| SMPL / SMPL-X | For now `/workspace/models/smplx` and `/workspace/models/smpl` are symlinks to the copies bundled in LHM's prior (`src/LHM/pretrained_models/human_model_files/`) | Linked into GVHMR `inputs/checkpoints/body_models/`. The SMPL licence expects each user to register at smpl-x.is.tue.mpg.de / smpl.is.tue.mpg.de (Adam, S-02) |


## Smoke tests

`bash pipeline/envs/smoke.sh <test>...` on the shared input (`$SMOKE_CLIP`, default Pi3's `man_walking_long` sample, cut to 3 s at 720p, 10 frames). Measured on the A40, 2026-11-21. Times include model load. The `lama` and `lhm` tests were changed after the cleanup (LaMa now runs in `recon`, and `lhm` is now an import check) and haven't been re-run.

| Test | Env | Result | Time | Peak VRAM |
|---|---|---|---|---|
| `da3` | recon | ✅ depth, extrinsics, intrinsics for 10 frames (504 px default res) | 67 s | 10.6 GB |
| `gsplat` | recon | ✅ 100k Gaussians rasterized at 1280×720, backward OK | 235 s first run (JIT compile), then cached | 0.1 GB |
| `sam3` | sam3 | ✅ video session, text prompt "person" → masks, boxes, IDs | 69 s | 6.3 GB |
| `lama` | recon | not re-run since the move from the `lama` env (was ✅ in 16 s) | | |
| `lhm` | lhm | import check, not re-run (the old full test made an avatar in 226 s) | | |
| `spark` | recon | ✅ `build-lod --quality` on 50k random splats → `rand-lod.rad` | 1 s | |
| `gvhmr` | people | ✅ static-camera demo: `hmr4d_results.pt` + in-camera and global renders | 73 s | |

## Gotchas

- **`lhm`'s CUDA extensions** (`diff-gaussian-rasterization`, `simple-knn`) compile with the image's `/usr/local/cuda` nvcc 12.9, not the conda 12.1 toolkit, because `build()` doesn't put the env's `bin` on PATH. They import fine under torch 2.3.0+cu121, but a full S7 run on the new box hasn't been tested.
- **LHM-1B weights:** LHM resolves `model_name=LHM-1B` to the ModelScope copy first, at `pretrained_models/Damo_XR_Lab/LHM-1B/step_*`, and then to the HF cache. The HF repo `3DAIGC/LHM-1B` downloads, but building from it fails with `HfModel.__init__() missing 1 required positional argument: 'config'`. Once it's in the HF cache, it is found ahead of a ModelScope download in any other place. So `download_weights.sh` fetches ModelScope's copy and links it where LHM looks first. Without that, S7's first run spends about 30 min downloading it (the volume takes LHM's small chunked writes at 2–5 MB/s, against about 130 MB/s from the network).
- **Container RAM is 50 GB** (`/sys/fs/cgroup/memory.max`), even though `free` shows the host's 503 GB. A whole 60 s clip in one SAM 3 session went past it and S2 was OOM-killed (`oom_kill` in `/sys/fs/cgroup/memory.events`), which is why S2 runs in 900-frame chunks. Run **one pipeline at a time**: two runs share the GPU (both slow down) and the 50 GB.
- **Links into the HF cache:** link to the resolved blob (`readlink -f`). GeeseFS reads a link to a snapshot entry, itself a link, as an empty file (S8 failed with `EOFError` loading VDA).
- **The global volume is GeeseFS:** no exec bit and no `chmod`/`chown`/utimes. `shutil.copy` (it chmods), installers and git clones fail on it, so they run on the container disk. HF downloads work but print harmless "Could not set the permissions" warnings.
- **`chumpy`** (used by GVHMR and LHM) only builds with `pip install --no-build-isolation chumpy==0.70`, because its setup.py imports pip.
- **GVHMR checkpoints:** Google Drive blocks scripted downloads, so they come from the HF mirror `camenduru/GVHMR` (same files and sizes as the official Drive folder).
- **`pkg_resources`:** Video Depth Anything's `imageio-ffmpeg 0.4.7` and SAM 3's `model_builder.py` both import it, so `depth` and `sam3` pin `setuptools==69.5.1`. Also set `IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg`.
- **DA3 memory:** the nested giant model runs out of memory at 1288 px even with 65 keyframes on the A40. At 504 px it needs 15 GB for 65 keyframes and 41.6 GB for 390, so S3 solves at 504 px (see `recon-pipeline.md`).
- **GVHMR and LHM can't share an env** (GVHMR needs `timm 0.9.12`, LHM needs `timm 1.0.15`), so they are `people` and `lhm`.
