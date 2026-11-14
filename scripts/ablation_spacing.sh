#!/usr/bin/env bash
# Sampling-only ablation of the DDIM timestep grid on existing checkpoints (local GPU, one model at a time):
#   (a) linspace incl. t=999 = the study setting (docs/results/fid_<name>.json, not recomputed)
#   (b) trailing spacing (999, 899, ..., 99 for 10 steps)      -> docs/results/ablation_<name>_trailing.json
#   (c) linspace starting at t=980 instead of 999                -> docs/results/ablation_<name>_t980.json
#   bash scripts/ablation_spacing.sh eps_cosine v_cosine
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
for NAME in "$@"; do
  CK=checkpoints/$NAME/latest.pt
  [ -f "$CK" ] || { echo "[ablation] missing $CK"; continue; }
  for v in trailing t980; do
    OUT=docs/results/ablation_${NAME}_$v.json
    if [ -s "$OUT" ]; then echo "[ablation] $OUT exists, skipping"; continue; fi
    case $v in trailing) EXTRA="--spacing trailing";; t980) EXTRA="--t_start 980";; esac
    echo "[ablation] $(date -u +%FT%TZ) $NAME $v start"
    $PY eval/fid_is.py --ckpt "$CK" --steps 10,20 --n 10000 --seed 0 $EXTRA --out "$OUT"
    echo "[ablation] $(date -u +%FT%TZ) $NAME $v exit $?"
  done
done
