#!/usr/bin/env bash
# Local evaluation of finished models on the laptop GPU, strictly one model at a time (laptop memory):
#   FID/IS at DDIM 10/20/50/100 (10k samples each), trajectory drift vs DDIM-1000 (512 images, MSE + LPIPS),
#   per-timestep x0 error on 2000 CIFAR test images. Results -> docs/results/{fid,drift,x0err}_<name>.json
#   bash scripts/eval_all.sh eps_cosine x0_cosine v_cosine
# A result is "done" only if scripts/audit_results.py accepts it (all budgets, right n, finite numbers); a partial file
# from a crashed run is rerun. A crashed step prints FAILED and the script exits 1 after finishing the other jobs.
# Env: EVAL_ROOT (repo root), PY (python for the eval scripts), AUDIT_PY (python for the audit; defaults to PY).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
AUDIT=$HERE/audit_results.py
cd "${EVAL_ROOT:-$HERE/..}"
PY=${PY:-.venv/Scripts/python}
AUDIT_PY=${AUDIT_PY:-$PY}
mkdir -p docs/results
fail=0
for NAME in "$@"; do
  CK=checkpoints/$NAME/latest.pt
  [ -f "$CK" ] || { echo "[eval_all] missing $CK (run make_deliverables.sh $NAME first)"; fail=1; continue; }
  for job in fid drift x0err; do
    OUT=docs/results/${job}_$NAME.json
    if [ -s "$OUT" ]; then
      if $AUDIT_PY "$AUDIT" "$OUT" > /dev/null 2>&1; then echo "[eval_all] $OUT complete, skipping"; continue; fi
      echo "[eval_all] $OUT is partial/incomplete, rerunning:"; $AUDIT_PY "$AUDIT" "$OUT" || true
    fi
    echo "[eval_all] $(date -u +%FT%TZ) $NAME $job start"
    case $job in
      fid)   $PY eval/fid_is.py   --ckpt "$CK" --steps 10,20,50,100 --n 10000 --seed 0 --out "$OUT" ;;
      drift) $PY eval/drift.py    --ckpt "$CK" --n 512 --ks 10,20,50,100 --seed 0 --out "$OUT" ;;
      x0err) $PY eval/x0_error.py --ckpt "$CK" --n 2000 --seed 0 --out "$OUT" ;;
    esac
    rc=$?
    echo "[eval_all] $(date -u +%FT%TZ) $NAME $job exit $rc"
    if [ "$rc" -ne 0 ]; then echo "[eval_all] FAILED: $NAME $job (exit $rc); $OUT left as is for inspection"; fail=1; fi
  done
done
[ "$fail" -eq 0 ] || echo "[eval_all] FAILED: at least one job did not complete"
exit $fail
