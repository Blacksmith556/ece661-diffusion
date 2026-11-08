#!/usr/bin/env bash
# Local evaluation of finished models on the laptop GPU, strictly one model at a time (laptop memory):
#   FID/IS at DDIM 10/20/50/100 (10k samples each), trajectory drift vs DDIM-1000 (512 images, MSE + LPIPS),
#   per-timestep x0 error on 2000 CIFAR test images. Results -> docs/results/{fid,drift,x0err}_<name>.json
#   bash scripts/eval_all.sh eps_cosine x0_cosine v_cosine
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
mkdir -p docs/results
for NAME in "$@"; do
  CK=checkpoints/$NAME/latest.pt
  [ -f "$CK" ] || { echo "[eval_all] missing $CK (run make_deliverables.sh $NAME first)"; continue; }
  for job in fid drift x0err; do
    OUT=docs/results/${job}_$NAME.json
    if [ -s "$OUT" ]; then echo "[eval_all] $OUT exists, skipping"; continue; fi
    echo "[eval_all] $(date -u +%FT%TZ) $NAME $job start"
    case $job in
      fid)   $PY eval/fid_is.py   --ckpt "$CK" --steps 10,20,50,100 --n 10000 --seed 0 --out "$OUT" ;;
      drift) $PY eval/drift.py    --ckpt "$CK" --n 512 --ks 10,20,50,100 --seed 0 --out "$OUT" ;;
      x0err) $PY eval/x0_error.py --ckpt "$CK" --n 2000 --seed 0 --out "$OUT" ;;
    esac
    echo "[eval_all] $(date -u +%FT%TZ) $NAME $job exit $?"
  done
done
