#!/usr/bin/env bash
# Train one model on the TPU VM, resumable. Always passes --resume (a no-op when there is no latest.pt).
# Launch detached so the ssh session can drop:
#   nohup bash scripts/tpu_train.sh configs/eps_cosine.yaml 100000 > /dev/null 2>&1 < /dev/null &
# Status (RUNNING|DONE|FAILED) is written to $OUT/runs/<name>/status on the bucket; the live log is
# ~/logs/<name>.log on the VM and is copied to $OUT/runs/<name>/train.log every 5 minutes and at exit.
# Sampling/FID are done locally from the checkpoints (see README), so this script trains only.
set -uo pipefail
cd "$(dirname "$0")/.."
source "$HOME/venv/bin/activate"
source scripts/tpu_env.sh
CFG="$1"; STEPS="${2:-}"
# Atomic single-instance guard: two launchers (orchestrator + a manual one) racing past a pgrep check both
# started trainers once; the second crashed on the busy TPU and stamped the status FAILED for the healthy one.
LOCK="/tmp/ece661-train-$(basename "$CFG" .yaml).lock"
exec 9>"$LOCK"
if ! flock -n 9; then echo "another tpu_train.sh for $CFG holds $LOCK; refusing to start twice"; exit 1; fi
NAME=$(python -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CFG")
OUT=${OUT:-/mnt/group/kuo/ece661-diffusion}
RUN="$OUT/runs/$NAME"; mkdir -p "$RUN" "$HOME/logs"
LOG="$HOME/logs/$NAME.log"
touch /tmp/ece661-busy
( while true; do touch /tmp/ece661-busy; cp -f "$LOG" "$RUN/train.log" 2>/dev/null; sleep 300; done ) & KEEP=$!
finish() { kill "$KEEP" 2>/dev/null; cp -f "$LOG" "$RUN/train.log" 2>/dev/null; rm -f /tmp/ece661-busy; }
trap finish EXIT
echo RUNNING > "$RUN/status"
echo "== $(date -u +%FT%TZ) start/resume $NAME on $(hostname), steps=${STEPS:-config} ==" >> "$LOG"
STEP_ARG=(); [ -n "$STEPS" ] && STEP_ARG=(--steps "$STEPS")
if python train.py --config "$CFG" "${STEP_ARG[@]}" --device xla --out_root "$OUT" --resume >> "$LOG" 2>&1; then
  echo DONE > "$RUN/status"
else
  echo FAILED > "$RUN/status"
fi
echo "== $(date -u +%FT%TZ) exit status $(cat "$RUN/status") ==" >> "$LOG"
