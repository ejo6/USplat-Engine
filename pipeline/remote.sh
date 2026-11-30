#!/usr/bin/env bash
# Laptop -> GPU box -> laptop in one command. Copies pipeline/ and config/ and the clip to the box, runs
# pipeline/run.py there (detached, so a dropped ssh doesn't kill it), streams its progress, then copies the
# packaged world into the next free worlds/<id>/v<N>/ (earlier versions are kept; the viewer opens the newest),
# and run.json, runs.jsonl, S4's train.json and qa/ into work/<id>/.
#   pipeline/remote.sh <user@host:port> clip.mp4 [run.py args...]     e.g. --preset fast --set S4.steps=50000
#   pipeline/remote.sh <user@host:port> --id <id> [run.py args...]    re-run stages of a clip already on the box
# Env: GPU=<index> picks the GPU (CUDA_VISIBLE_DEVICES), SSH_OPTS="-i $HOME/.ssh/id_ed25519" extra ssh options.
set -euo pipefail
[ $# -ge 2 ] || { sed -n 2,7p "$0"; exit 1; }
TARGET=$1; shift
HOST=${TARGET%:*}; PORT=22; [[ $TARGET == *:* ]] && PORT=${TARGET##*:}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# Keepalives drop a dead connection within ~2 min instead of leaving tail -f hanging silently.
KA="-o ServerAliveInterval=30 -o ServerAliveCountMax=4"
W=/workspace; SSH="ssh -p $PORT $KA ${SSH_OPTS:-} $HOST"; RSH="ssh -p $PORT $KA ${SSH_OPTS:-}"

ARGS=()
if [ -f "$1" ]; then
  CLIP=$1; shift
  ID=$(basename "${CLIP%.*}")
  rsync -t -e "$RSH" "$CLIP" "$HOST:$W/uploads/"
  ARGS+=(--video "$W/uploads/$(basename "$CLIP")")
fi
ARGS+=("$@")
for ((i = 0; i < ${#ARGS[@]} - 1; i++)); do [ "${ARGS[i]}" = --id ] && ID=${ARGS[i+1]}; done
[ -n "${ID:-}" ] || { echo "give a clip file or --id"; exit 1; }

rsync -rl --delete --exclude __pycache__ -e "$RSH" "$ROOT/pipeline" "$ROOT/config" "$HOST:$W/repo/"
COMMIT=$(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet HEAD -- pipeline config || echo -dirty)
OUT=$W/work/$ID
PID=$($SSH "mkdir -p $OUT && cd $W/repo || exit 1; PIPELINE_COMMIT=$COMMIT ${GPU:+CUDA_VISIBLE_DEVICES=$GPU} nohup \
  $W/envs/recon/bin/python pipeline/run.py --work-root $W/work $(printf '%q ' "${ARGS[@]}") \
  > $OUT/run.out 2> $OUT/run.err < /dev/null & echo \$!")
echo "running on $HOST as pid $PID (log: $OUT/run.out, $OUT/run.err)"
$SSH "tail --pid=$PID -n +1 -f $OUT/run.out" || echo "lost the connection; waiting for the run to finish on the box"
until $SSH "! kill -0 $PID 2>/dev/null"; do sleep 30; done  # never copy back a half-finished world

if $SSH "tail -1 $OUT/run.out" | grep -q '"error"'; then
  $SSH "tail -30 $OUT/run.err"
  exit 1
fi
# The box always packages into v1 (s9_package.py); locally it becomes the next free version.
V=1; while [ -e "$ROOT/worlds/$ID/v$V" ]; do V=$((V + 1)); done
mkdir -p "$ROOT/worlds/$ID/v$V" "$ROOT/work/$ID"
rsync -rlt -e "$RSH" --exclude world.spz "$HOST:$W/repo/worlds/$ID/v1/" "$ROOT/worlds/$ID/v$V/" \
  || { rmdir "$ROOT/worlds/$ID/v$V"; echo "no packaged world (S9a not run)"; }
rsync -rlt -e "$RSH" "$HOST:$OUT/run.json" "$HOST:$OUT/runs.jsonl" "$HOST:$OUT/S4/train.json" "$HOST:$OUT/qa" \
  "$ROOT/work/$ID/" 2>/dev/null || true
echo "done: worlds/$ID/v$V  (npm --prefix web run dev, then open http://localhost:5173/w/$ID)"
