#!/usr/bin/env bash
# Builds the GPU box. Toolchains, repos, envs and weights live on the volume (/workspace); work/ and uploads/
# live on the pod's container disk (symlinked into /workspace by `link`).
# Usage: setup_gpu.sh              fresh volume: link + base + all envs + weights (re-runnable, skips what exists)
#        setup_gpu.sh link         every new pod: /data link, keys, apt packages, work/ and uploads/ on the container disk
#        setup_gpu.sh base | <env> ...   just the toolchains and repos, or just those envs
set -uo pipefail
W=/workspace
export PATH=$W/miniforge/bin:$PATH
export CONDA_PKGS_DIRS=$W/.cache/conda PIP_CACHE_DIR=$W/.cache/pip HF_HOME=$W/hf
HERE=$(cd "$(dirname "$0")" && pwd)

link() {  # per-pod setup: container disk is wiped on every new pod
  ln -sfn $W /data
  mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys && cat $W/authorized_keys 2>/dev/null | while read -r k; do grep -qF "$k" ~/.ssh/authorized_keys || echo "$k" >> ~/.ssh/authorized_keys; done  # teammates' keys
  apt-get install -y -qq git-lfs ffmpeg build-essential libgl1 libglib2.0-0 tmux >/dev/null
  for d in work uploads; do  # heavy read/write: keep on the container disk, not the volume
    mkdir -p /root/$d; { [ -d $W/$d ] && [ ! -L $W/$d ]; } || ln -sfn /root/$d $W/$d
  done
  grep -q HF_HOME ~/.bashrc || cat >> ~/.bashrc <<RC
export PATH=$W/miniforge/bin:\$PATH HF_HOME=$W/hf IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg CONDA_PKGS_DIRS=$W/.cache/conda PIP_CACHE_DIR=$W/.cache/pip
[ -f $W/.env ] && set -a && . $W/.env && set +a
RC
}

base() {  # once per volume: conda, Rust, the model repos, Spark's build-lod
  [ -x $W/miniforge/bin/mamba ] || { curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p $W/miniforge >/dev/null; }
  export RUSTUP_HOME=$W/rust CARGO_HOME=$W/cargo PATH=$W/cargo/bin:$PATH
  [ -x $W/cargo/bin/cargo ] || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path >/dev/null
  mkdir -p $W/src && cd $W/src || return 1
  for r in ByteDance-Seed/Depth-Anything-3 facebookresearch/sam3 zju3dv/GVHMR aigc3d/LHM DepthAnything/Video-Depth-Anything sparkjsdev/spark; do
    [ -d ${r#*/} ] || git clone -q --depth 1 https://github.com/$r
  done
  [ -x spark/rust/target/release/build-lod ] || (cd spark/rust/build-lod && cargo build --release)
}

build() {
  local e=$1 p=$W/envs/$1
  [ -d $p ] || mamba env create -y -q -p $p -f $HERE/$e.yml || return 1
  local pip="$p/bin/pip install -q"
  case $e in
    recon) $pip -e $W/src/Depth-Anything-3 ;;
    sam3)  $pip -e $W/src/sam3 ;;
    people) $pip numpy==1.23.5 && $pip --no-build-isolation chumpy==0.70 \
             && $pip -r $W/src/GVHMR/requirements.txt && $pip -e $W/src/GVHMR ;;
    lhm)   (cd $W/src/LHM && $pip numpy==1.23.0 && $pip --no-build-isolation chumpy==0.70 && $pip -r requirements.txt && $p/bin/pip uninstall -y -q basicsr \
             && $pip git+https://github.com/XPixelGroup/BasicSR git+https://github.com/hitsz-zuoqi/sam2/ \
             && $pip --no-build-isolation git+https://github.com/ashawkey/diff-gaussian-rasterization/ git+https://github.com/camenduru/simple-knn/) ;;
  esac
}

case ${1:-} in
  link) link; exit ;;
  base) base; exit ;;
  "") link; base || exit 1; set -- recon sam3 people lhm depth; full=1 ;;
esac
for e in "$@"; do build $e 2>&1 && echo "ENV_OK $e" || echo "ENV_FAIL $e"; done
[ -z "${full:-}" ] || bash $HERE/download_weights.sh
