"""Render the study metrics in docs/results/*.json as markdown tables and splice them into README.md between
<!-- results:start --> and <!-- results:end -->.  FID is always labelled by its sample count (FID-10k).
    python scripts/results_tables.py            # rewrite README section
    python scripts/results_tables.py --print    # just print
"""
import glob, json, os, sys

ORDER = ["eps_linear", "eps_cosine", "x0_linear", "x0_cosine", "v_linear", "v_cosine", "eps_cosine_vweight", "cfg_eps_cosine"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(kind):
    out = {}
    for f in glob.glob(os.path.join(ROOT, "docs", "results", f"{kind}_*.json")):
        d = json.load(open(f))
        out[d["name"]] = d
    return [out[n] for n in ORDER if n in out] + [d for n, d in sorted(out.items()) if n not in ORDER]


def table(header, rows):
    w = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    fmt = lambda r: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |"
    return "\n".join([fmt(header), "|" + "|".join("-" * (x + 2) for x in w) + "|"] + [fmt(r) for r in rows])


def cell(d, k, key, nd=2):
    """One table cell; '-' while an evaluation is still running and the JSON only has some step counts."""
    r = d["ddim"].get(str(k))
    return f"{r[key]:.{nd}f}" if r is not None else "-"


def render():
    parts = []
    fid = load("fid")
    if fid:
        ks = sorted({int(k) for d in fid for k in d["ddim"]})
        n = fid[0]["n"]
        parts.append(f"**FID-{n//1000}k / IS** ({n//1000}k EMA samples per cell, seed 0, vs CIFAR-10 train 50k; "
                     f"IS over 10 splits). Lower FID / higher IS is better.\n")
        parts.append(table(["model"] + [f"DDIM-{k} FID-{n//1000}k" for k in ks] + [f"DDIM-{k} IS" for k in ks],
                           [[d["name"]] + [cell(d, k, "fid") for k in ks] + [cell(d, k, "is_mean") for k in ks] for d in fid]))
    drift = load("drift")
    if drift:
        ks = sorted({int(k) for d in drift for k in d["ddim"]})
        parts.append(f"\n**Trajectory drift** vs DDIM-1000 from the same noise ({drift[0]['n']} images, seed 0): "
                     f"mean per-image MSE in [-1,1] pixel space / mean LPIPS (AlexNet).\n")
        parts.append(table(["model"] + [f"DDIM-{k} MSE" for k in ks] + [f"DDIM-{k} LPIPS" for k in ks],
                           [[d["name"]] + [cell(d, k, "mse", 4) for k in ks] + [cell(d, k, "lpips", 4) for k in ks]
                            for d in drift]))
    x0 = load("x0err")
    if x0:
        ts = [10, 100, 300, 500, 700, 900, 999]
        parts.append(f"\n**Per-timestep x0 error** on {x0[0]['n']} CIFAR-10 test images (seed 0): MSE of the model's "
                     f"x0 estimate after clipping to [-1,1]; unclipped value in brackets where it differs by >1%.\n")
        rows = []
        for d in x0:
            c = {r["t"]: r for r in d["curve"]}
            row = [d["name"]]
            for t in ts:
                r = c[t]
                s = f"{r['mse_clipped']:.4f}"
                if abs(r["mse"] - r["mse_clipped"]) > 0.01 * r["mse_clipped"]:
                    s += f" ({r['mse']:.3g})"
                row.append(s)
            rows.append(row)
        parts.append(table(["model"] + [f"t={t}" for t in ts], rows))
    abl = {}
    for f in glob.glob(os.path.join(ROOT, "docs", "results", "ablation_*.json")):
        d = json.load(open(f)); abl.setdefault(d["name"], {})[os.path.basename(f).rsplit("_", 1)[1][:-5]] = d
    base = {d["name"]: d for d in load("fid")}
    if abl:
        n = next(iter(next(iter(abl.values())).values()))["n"]
        parts.append(f"\n**Sampling-only ablation of the DDIM timestep grid** (same checkpoints and noise, FID-{n//1000}k / IS): "
                     "(a) linspace incl. t=999 = study setting; (b) trailing spacing (999, 899, ..., 99 for 10 steps, never t=0); "
                     "(c) linspace starting at t=980.\n")
        rows = []
        for name in [m for m in ORDER if m in abl]:
            for key, label in (("base", "(a) linspace, t_start=999"), ("trailing", "(b) trailing"),
                               ("t980", "(c) linspace, t_start=980")):
                d = base.get(name) if key == "base" else abl[name].get(key)
                if d is None:
                    continue
                rows.append([name, label] + [f"{d['ddim'][k]['fid']:.2f} / {d['ddim'][k]['is_mean']:.2f}"
                                             if k in d["ddim"] else "-" for k in ("10", "20")])
        parts.append(table(["model", "timestep grid", "DDIM-10 FID / IS", "DDIM-20 FID / IS"], rows))
    cfgp = os.path.join(ROOT, "docs", "results", "cfg_sweep.json")
    if os.path.exists(cfgp):
        d = json.load(open(cfgp))
        parts.append(f"\n**CFG guidance sweep** ({d['name']}, DDIM-{d['steps']}, {d['n']//1000}k samples with balanced labels, "
                     f"guidance constant across timesteps; classifier = ResNet-20, CIFAR-10 test accuracy "
                     f"{d.get('classifier_test_acc') or float('nan'):.3f}).\n")
        parts.append(table(["scale w", f"FID-{d['n']//1000}k", "IS", "classifier accuracy"],
                           [[f"{r['scale']:g}", f"{r['fid']:.2f}", f"{r['is_mean']:.2f}", f"{r['accuracy']:.3f}"]
                            for r in d["scales"]]))
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    md = render()
    if "--print" in sys.argv:
        print(md); sys.exit()
    for rel in ("README.md", os.path.join("docs", "RESULTS.md")):   # same tables in both, between the same markers
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            continue
        s = open(p, encoding="utf-8").read()
        a, b = "<!-- results:start -->", "<!-- results:end -->"
        i, j = s.index(a) + len(a), s.index(b)
        open(p, "w", encoding="utf-8", newline="\n").write(s[:i] + "\n" + md + s[j:])
        print(f"{rel} results section updated")
