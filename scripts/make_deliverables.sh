#!/usr/bin/env bash
# After a model finishes on the TPU: fetch its final checkpoint + logs from the bucket, then make the Topic-7
# deliverables locally on the GPU (all sampling from EMA weights):
#   loss curve  -> docs/figs/<name>/loss.png
#   grids       -> docs/figs/<name>/{ddpm1000,ddim10,ddim20,ddim50,ddim100}_*.png (same noise for all)
#   bash scripts/make_deliverables.sh eps_cosine
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; N="${N:-64}"
PY=.venv/Scripts/python
B=kuo/ece661-diffusion
mkdir -p checkpoints/$NAME runs/$NAME docs/figs/$NAME
$PY scripts/bucket.py get $B/checkpoints/$NAME/latest.pt checkpoints/$NAME/latest.pt
$PY scripts/bucket.py get $B/checkpoints/$NAME/config_resolved.json checkpoints/$NAME/config_resolved.json
$PY scripts/bucket.py get $B/runs/$NAME/loss.csv runs/$NAME/loss.csv
$PY scripts/bucket.py get $B/runs/$NAME/train.log runs/$NAME/train.log || true
cp runs/$NAME/loss.csv docs/figs/$NAME/loss.csv
$PY scripts/plot_loss.py runs/$NAME/loss.csv --out docs/figs/$NAME/loss.png --title "$NAME training loss (MSE)"
$PY sample.py --ckpt checkpoints/$NAME/latest.pt --all --n "$N" --seed 0 --out_dir docs/figs/$NAME
$PY - "$NAME" <<'PY'
import csv, json, sys, torch
name = sys.argv[1]
ck = torch.load(f"checkpoints/{name}/latest.pt", map_location="cpu")
rows = list(csv.DictReader(open(f"runs/{name}/loss.csv")))
last = rows[-1]; tail = [float(r["loss"]) for r in rows[-50:]]
print(f"[deliverables] {name}: checkpoint step {ck['step']}, final loss {float(last['loss']):.4f}, "
      f"mean of last 50 log points {sum(tail)/len(tail):.4f}, train time {float(last['time'])/3600:.2f} h (last segment)")
PY
ls -la docs/figs/$NAME
