#!/usr/bin/env bash
# Builds the GPU box. /workspace is a RunPod global volume (GeeseFS): data only. It has no exec bits and rejects
# chmod/chown/utimes, so nothing that runs can live there. Everything that executes (conda, envs, repos, Rust,
# work/) lives on the container disk under $B and is symlinked into /workspace, so /workspace/envs/... paths keep
# working. `snapshot` tars it onto the volume; `link` restores it on a new pod in minutes instead of rebuilding.
# Usage: setup_gpu.sh              fresh volume: link + base + envs + weights + snapshot (re-runnable, skips what exists)
#        setup_gpu.sh link         every new pod: symlinks, keys, apt packages, restores the snapshot if there is one
#        setup_gpu.sh base | snapshot | <env> ...   just that step, or just those envs
set -uo pipefail
W=/workspace B=/root/box S=/workspace/cache/box.tar.zst
export PATH=$B/miniforge/bin:$PATH
export CONDA_PKGS_DIRS=$B/cache/conda PIP_CACHE_DIR=$B/cache/pip HF_HOME=$W/hf
HERE=$(cd "$(dirname "$0")" && pwd)

link() {  # per pod: the container disk is wiped on every new pod
  ln -sfn $W /data
  mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys && cat $W/authorized_keys 2>/dev/null | while read -r k; do grep -qF "$k" ~/.ssh/authorized_keys || echo "$k" >> ~/.ssh/authorized_keys; done  # teammates' keys
  apt-get update -qq && apt-get install -y -qq git-lfs ffmpeg build-essential libgl1 libglib2.0-0 tmux zstd >/dev/null
  mkdir -p $B/envs $B/src $B/work $B/uploads $B/cache/torch $B/cache/torch_extensions $W/.cache $W/cache  # miniforge/cargo/rust: their installers create them
  for p in miniforge envs src cargo rust work uploads .cache/torch .cache/torch_extensions; do
    if [ -d $W/$p ] && [ ! -L $W/$p ]; then echo "$W/$p is a real directory on the volume (old layout): delete it"; return 1; fi
    ln -sfn $B/${p#.} $W/$p
  done
  mkdir -p $B/worlds $W/repo && ln -sfn $B/worlds $W/repo/worlds  # S9 packages with shutil.copy, which chmods; remote.sh pulls worlds/<id> to the laptop
  grep -q HF_HOME ~/.bashrc || cat >> ~/.bashrc <<RC
export PATH=$B/miniforge/bin:\$PATH HF_HOME=$W/hf IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg CONDA_PKGS_DIRS=$B/cache/conda PIP_CACHE_DIR=$B/cache/pip
[ -f $W/.env ] && set -a && . $W/.env && set +a
RC
  if [ -f $S.ok ] && [ ! -x $B/miniforge/bin/mamba ]; then echo "restoring $S"; zstd -dc $S | tar -C $B -xf -; fi
}

snapshot() {  # conda, envs, repos, gsplat's compiled kernels and torch hub weights -> one file on the volume
  mkdir -p $W/cache && rm -f $S.ok
  tar -C $B -cf - miniforge envs src cache/torch cache/torch_extensions | zstd -T0 -3 -q -f -o $S && touch $S.ok && echo "SNAPSHOT_OK $(du -h $S | cut -f1)"
}

wlink() {  # a repo path that holds weights -> a directory on the volume, so the weights survive the container disk
  local t=$B/src/$1; mkdir -p $W/weights/$2 $(dirname $t) && { [ -L $t ] || rm -rf $t; } && ln -sfn $W/weights/$2 $t
}

base() {  # once per pod build: conda, the model repos, Spark's build-lod (Rust is only installed to build it)
  [ -x $B/miniforge/bin/mamba ] || { curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p $B/miniforge >/dev/null; }
  cd $B/src || return 1
  for r in ByteDance-Seed/Depth-Anything-3 facebookresearch/sam3 zju3dv/GVHMR aigc3d/LHM DepthAnything/Video-Depth-Anything sparkjsdev/spark; do
    [ -d ${r#*/} ] || git clone -q --depth 1 https://github.com/$r
  done
  wlink LHM/pretrained_models LHM/pretrained_models; wlink GVHMR/inputs/checkpoints GVHMR/checkpoints
  [ -x spark/rust/target/release/build-lod ] || {
    export RUSTUP_HOME=$B/rust CARGO_HOME=$B/cargo PATH=$B/cargo/bin:$PATH
    [ -x $B/cargo/bin/cargo ] || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path >/dev/null
    (cd spark/rust/build-lod && cargo build --release); }
}

build() {
  local e=$1 p=$B/envs/$1 s=$B/src
  [ -d $p ] || mamba env create -y -q -p $p -f $HERE/$e.yml || return 1
  local pip="$p/bin/pip install -q"
  case $e in
    recon) $pip -e $s/Depth-Anything-3 ;;
    sam3)  $pip -e $s/sam3 ;;
    people) $pip numpy==1.23.5 && $pip --no-build-isolation chumpy==0.70 \
             && $pip -r $s/GVHMR/requirements.txt && $pip -e $s/GVHMR ;;
    lhm)   (cd $s/LHM && $pip numpy==1.23.0 && $pip --no-build-isolation chumpy==0.70 && $pip -r requirements.txt && $p/bin/pip uninstall -y -q basicsr \
             && $pip git+https://github.com/XPixelGroup/BasicSR git+https://github.com/hitsz-zuoqi/sam2/ \
             && $pip --no-build-isolation git+https://github.com/ashawkey/diff-gaussian-rasterization/ git+https://github.com/camenduru/simple-knn/) ;;
  esac
}

case ${1:-} in
  link) link; exit ;;
  base) base; exit ;;
  snapshot) snapshot; exit ;;
  "") link && base || exit 1; set -- recon sam3 people lhm depth; full=1 ;;
esac
bad=0
for e in "$@"; do build $e 2>&1 && echo "ENV_OK $e" || { echo "ENV_FAIL $e"; bad=1; }; done
if [ -n "${full:-}" ]; then
  bash $HERE/download_weights.sh
  [ $bad = 0 ] && snapshot || echo "no snapshot: an env failed, fix it and run: setup_gpu.sh snapshot"
fi
exit $bad
