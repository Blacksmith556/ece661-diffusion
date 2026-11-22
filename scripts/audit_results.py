"""Audit docs/results/*.json: every file must be complete (all DDIM budgets / scales / curve points for its kind), use the
expected sample count, come from the 100k checkpoint and contain only finite numbers.  A crashed eval leaves a partial file;
this is what scripts/eval_all.sh uses to decide whether a result is done.
    python scripts/audit_results.py                 # audit everything, exit 1 if any problem
    python scripts/audit_results.py docs/results/fid_eps_cosine.json ...   # specific files
"""
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = 100000
EXPECTED = {
    # kind: (required DDIM budgets or scales, sample count, per-entry metrics that must be finite)
    "fid": {"budgets": ["10", "20", "50", "100"], "n": 10000, "metrics": ["fid", "is_mean", "is_std"]},
    "ablation": {"budgets": ["10", "20"], "n": 10000, "metrics": ["fid", "is_mean", "is_std"]},
    "drift": {"budgets": ["10", "20", "50", "100"], "n": 512, "metrics": ["mse", "lpips"]},
    "x0err": {"n": 2000, "ts": [0, 999], "metrics": ["mse", "mse_clipped"]},
    "cfg_sweep": {"scales": [0, 0.5, 1, 2, 3, 5], "n": 10000, "metrics": ["fid", "is_mean", "accuracy"]},
}


def kind_of(path):
    b = os.path.basename(path)
    if b == "cfg_sweep.json":
        return "cfg_sweep"
    k = b.split("_", 1)[0]
    return k if k in EXPECTED else None


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def audit(path):
    """Returns a list of problem strings (empty = complete and sane)."""
    kind = kind_of(path)
    if kind is None:
        return [f"{path}: unknown result kind"]
    try:
        d = json.load(open(path))
    except (ValueError, OSError) as e:
        return [f"{path}: cannot parse ({e})"]
    exp, probs = EXPECTED[kind], []
    if d.get("n") != exp["n"]:
        probs.append(f"n = {d.get('n')} (expected {exp['n']})")
    if kind != "cfg_sweep" or "ckpt_step" in d:
        if d.get("ckpt_step") != STEP:
            probs.append(f"ckpt_step = {d.get('ckpt_step')} (expected {STEP})")
    if "budgets" in exp:
        have = d.get("ddim", {})
        missing = [k for k in exp["budgets"] if k not in have]
        if missing:
            probs.append("missing DDIM " + ", ".join(missing))
        for k, r in have.items():
            for m in exp["metrics"]:
                if not _finite(r.get(m)):
                    probs.append(f"DDIM {k}: {m} not finite ({r.get(m)!r})")
    elif "scales" in exp:
        have = {float(r["scale"]): r for r in d.get("scales", [])}
        missing = [s for s in exp["scales"] if float(s) not in have]
        if missing:
            probs.append("missing scale " + ", ".join(f"{s:g}" for s in missing))
        for s, r in have.items():
            for m in exp["metrics"]:
                if not _finite(r.get(m)):
                    probs.append(f"scale {s:g}: {m} not finite ({r.get(m)!r})")
    else:
        curve = {r["t"]: r for r in d.get("curve", [])}
        for t in exp["ts"]:
            if t not in curve:
                probs.append(f"missing t = {t}")
        for t, r in curve.items():
            for m in exp["metrics"]:
                if not _finite(r.get(m)):
                    probs.append(f"t = {t}: {m} not finite ({r.get(m)!r})")
    return [f"{os.path.basename(path)}: {p}" for p in probs]


def main(argv):
    files = argv or sorted(glob.glob(os.path.join(ROOT, "docs", "results", "*.json")))
    bad = 0
    for f in files:
        probs = audit(f)
        if probs:
            bad += 1
            print("\n".join(probs))
        else:
            print(f"{os.path.basename(f)}: OK")
    print(f"{len(files) - bad}/{len(files)} complete")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
