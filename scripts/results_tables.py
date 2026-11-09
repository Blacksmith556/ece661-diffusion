"""Render the study metrics in docs/results/*.json as markdown tables and splice them into README.md between
<!-- results:start --> and <!-- results:end -->.  FID is always labelled by its sample count (FID-10k).
    python scripts/results_tables.py            # rewrite README section
    python scripts/results_tables.py --print    # just print
"""
import glob, json, os, sys

ORDER = ["eps_linear", "eps_cosine", "x0_linear", "x0_cosine", "v_linear", "v_cosine", "cfg_eps_cosine"]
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


def render():
    parts = []
    fid = load("fid")
    if fid:
        ks = sorted({int(k) for d in fid for k in d["ddim"]})
        n = fid[0]["n"]
        parts.append(f"**FID-{n//1000}k / IS** ({n//1000}k EMA samples per cell, seed 0, vs CIFAR-10 train 50k; "
                     f"IS over 10 splits). Lower FID / higher IS is better.\n")
        parts.append(table(["model"] + [f"DDIM-{k} FID-{n//1000}k" for k in ks] + [f"DDIM-{k} IS" for k in ks],
                           [[d["name"]] + [f"{d['ddim'][str(k)]['fid']:.2f}" for k in ks]
                            + [f"{d['ddim'][str(k)]['is_mean']:.2f}" for k in ks] for d in fid]))
    drift = load("drift")
    if drift:
        ks = sorted({int(k) for d in drift for k in d["ddim"]})
        parts.append(f"\n**Trajectory drift** vs DDIM-1000 from the same noise ({drift[0]['n']} images, seed 0): "
                     f"mean per-image MSE in [-1,1] pixel space / mean LPIPS (AlexNet).\n")
        parts.append(table(["model"] + [f"DDIM-{k} MSE" for k in ks] + [f"DDIM-{k} LPIPS" for k in ks],
                           [[d["name"]] + [f"{d['ddim'][str(k)]['mse']:.4f}" for k in ks]
                            + [f"{d['ddim'][str(k)]['lpips']:.4f}" for k in ks] for d in drift]))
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
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    md = render()
    if "--print" in sys.argv:
        print(md); sys.exit()
    p = os.path.join(ROOT, "README.md")
    s = open(p, encoding="utf-8").read()
    a, b = "<!-- results:start -->", "<!-- results:end -->"
    i, j = s.index(a) + len(a), s.index(b)
    open(p, "w", encoding="utf-8", newline="\n").write(s[:i] + "\n" + md + s[j:])
    print("README results section updated")
