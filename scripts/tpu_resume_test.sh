#!/usr/bin/env bash
# Short resume check on the TPU (run once before the long runs): train eps_cosine for 300 steps with a
# checkpoint every 100, then run again to 500 steps with --resume and verify it continued from step 300
# and that loss.csv has no duplicate steps. Writes to ~/resume_test (scratch, deleted with the VM). ~5 min.
set -euo pipefail
cd "$(dirname "$0")/.."
source "$HOME/venv/bin/activate"
source scripts/tpu_env.sh
OUT="$HOME/resume_test"; rm -rf "$OUT"
python train.py --config configs/eps_cosine.yaml --steps 300 --save_every 100 --keep_every 100 --device xla --out_root "$OUT" 2>&1 | tail -3
python train.py --config configs/eps_cosine.yaml --steps 500 --save_every 100 --keep_every 100 --device xla --out_root "$OUT" --resume 2>&1 | tee /tmp/resume2.log | tail -3
grep -q "resumed from step 300" /tmp/resume2.log || { echo "RESUME TEST FAILED: no resume line"; exit 1; }
python - "$OUT" <<'PY'
import csv, sys, os, torch
out = sys.argv[1]
steps = [int(r["step"]) for r in csv.DictReader(open(os.path.join(out, "runs/eps_cosine/loss.csv")))]
assert steps == sorted(set(steps)) and steps[-1] == 500, steps
ck = torch.load(os.path.join(out, "checkpoints/eps_cosine/latest.pt"), map_location="cpu")
assert ck["step"] == 500, ck["step"]
print("RESUME TEST OK: steps", steps[0], "..", steps[-1], "unique rows", len(steps), "latest step", ck["step"])
PY
