#!/usr/bin/env bash
# Pilot: eps + cosine, full-size U-Net, 2000 steps on TPU. Records ms/step and copies results to /mnt/group.
#   bash scripts/tpu_pilot.sh [steps]
set -euo pipefail
cd "$(dirname "$0")/.."
source "$HOME/venv/bin/activate"
STEPS="${1:-2000}"
OUT=/mnt/group/kuo/ece661-diffusion
if ! mkdir -p "$OUT" 2>/dev/null || ! touch "$OUT/.w" 2>/dev/null; then
  echo "WARNING: /mnt/group not writable, using ~/out (copy to the bucket afterwards)"; OUT="$HOME/out"; mkdir -p "$OUT"
fi
touch /tmp/ece661-busy
export PJRT_DEVICE=TPU
python -m pytest tests -q -x 2>&1 | tail -2
START=$(date +%s)
python train.py --config configs/eps_cosine.yaml --steps "$STEPS" --device xla --out_root "$OUT" 2>&1 | tee "$OUT/pilot_train.log"
END=$(date +%s)
echo "pilot wall seconds: $((END-START)) for $STEPS steps" | tee -a "$OUT/pilot_train.log"
python sample.py --ckpt "$OUT/checkpoints/eps_cosine/latest.pt" --sampler ddim --steps 50 --n 64 --device xla --out_dir "$OUT/samples/pilot" 2>&1 | tee -a "$OUT/pilot_train.log"
rm -f /tmp/ece661-busy
echo "== pilot done; artifacts in $OUT =="
