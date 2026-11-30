#!/usr/bin/env bash
# Downloads model weights onto the volume (setup_gpu.sh links src/LHM/pretrained_models and src/GVHMR/inputs/checkpoints
# to /workspace/weights). Safe to re-run (skips what exists).
# SAM 3 needs HF_TOKEN in /workspace/.env (account with facebook/sam3 access).
# SMPL/SMPL-X must be copied by hand to /workspace/models/smplx and /workspace/models/smpl (registration-gated).
set -uo pipefail
W=/workspace
export PATH=$W/miniforge/bin:$PATH HF_HOME=$W/hf HF_HUB_ENABLE_HF_TRANSFER=0
[ -f $W/.env ] && set -a && . $W/.env && set +a
python -c "import huggingface_hub" 2>/dev/null || pip install -q huggingface_hub
hf() { python -c "from huggingface_hub import snapshot_download as s; print(s('$1'${2:+, cache_dir='$2'}))" && echo "W_OK $1" || echo "W_FAIL $1"; }

hf depth-anything/DA3NESTED-GIANT-LARGE-1.1      # S3 cameras+depth (best quality)
hf depth-anything/Metric-Video-Depth-Anything-Small   # S8 people layer (pipeline/s8_people_layer.py), linked below
# S7 avatars. LHM resolves model_name=LHM-1B to ModelScope's local copy first (pretrained_models/Damo_XR_Lab/LHM-1B),
# then the HF cache. The HF repo (3DAIGC/LHM-1B) fails to build (HfModel.__init__ missing 'config'), so fetch
# ModelScope's (6.9 GB, ~30 min) and link it where LHM looks first; otherwise S7 downloads it on its first run.
P=$W/src/LHM/pretrained_models
[ -e $P/Damo_XR_Lab/LHM-1B ] || { D=$($W/envs/lhm/bin/python -c "from modelscope import snapshot_download as s; print(s('Damo_XR_Lab/LHM-1B', cache_dir='$P'))" | tail -1) \
  && mkdir -p $P/Damo_XR_Lab && ln -sfn "$D" $P/Damo_XR_Lab/LHM-1B && echo "W_OK LHM-1B" || echo "W_FAIL LHM-1B"; }
if [ -n "${HF_TOKEN:-}" ]; then hf facebook/sam3; else echo "W_SKIP facebook/sam3 (no HF_TOKEN)"; fi

cd $W/src/LHM && [ -d pretrained_models/human_model_files ] || \
  { wget -qO- https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LHM/LHM_prior_model.tar \
    | tar -C $W/weights/LHM --no-same-owner --no-same-permissions --no-overwrite-dir -m -xf - && echo "W_OK LHM prior" || echo "W_FAIL LHM prior"; }  # streamed; the volume rejects chmod/utimes

V=$W/src/Video-Depth-Anything/checkpoints && mkdir -p $V && \
  ln -sf $(readlink -f $HF_HOME/hub/models--depth-anything--Metric-Video-Depth-Anything-Small/snapshots/*/metric_video_depth_anything_vits.pth) \
    $V/metric_video_depth_anything_vits.pth \
  && echo "W_OK VDA metric small linked" || echo "W_FAIL VDA metric small link"  # to the blob: GeeseFS reads a link to HF's snapshot link as 0 bytes

C=$W/src/GVHMR/inputs/checkpoints && mkdir -p $C/body_models
[ -f $C/gvhmr/gvhmr_siga24_release.ckpt ] || \
  { python -c "from huggingface_hub import snapshot_download as s; s('camenduru/GVHMR', local_dir='$C', allow_patterns=['dpvo/*','gvhmr/*','hmr2/*','vitpose/*','yolo/*'])" \
    && echo "W_OK GVHMR ckpts" || echo "W_FAIL GVHMR ckpts"; }  # HF mirror of the official Google Drive folder (Drive blocks scripted downloads)
for m in smplx smpl; do [ -d $W/models/$m ] && ln -sfn $W/models/$m $C/body_models/$m; done
[ -d $W/models/smplx ] && echo "W_OK smplx linked" || echo "W_SKIP SMPL-X (copy files to $W/models/smplx)"
L=$W/.cache/torch/hub/checkpoints/big-lama.pt && mkdir -p $(dirname $L) && { [ -f $L ] || wget -q -O $L \
  https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt; } && echo "W_OK big-lama" || echo "W_FAIL big-lama"  # S4a
echo WEIGHTS_DONE
