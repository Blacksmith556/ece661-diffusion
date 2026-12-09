"""Poster assets from docs/results/*.json (numbers never typed by hand) and docs/figs.
    python poster/make_assets.py
Writes poster/fid_table.tex (main FID-10k / IS table, best per column in bold) and
poster/figs/grid_<name>.png (DDIM-10 sample grids upscaled 4x with nearest-neighbour so the
32x32 pixels stay sharp at poster size).
"""
import json, os
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "docs", "results")
OUT = os.path.join(ROOT, "poster")
ORDER = ["eps_linear", "eps_cosine", "x0_linear", "x0_cosine", "v_linear", "v_cosine", "eps_cosine_vweight", "cfg_eps_cosine"]
LABEL = {"eps_cosine_vweight": r"eps\_cosine\_vweight", "cfg_eps_cosine": r"cfg\_eps\_cosine (w = 0)"}
BUDGETS = ["10", "20", "50", "100"]


def fid_table():
    rows = []
    for n in ORDER:
        p = os.path.join(RES, f"fid_{n}.json")
        if os.path.exists(p):
            d = json.load(open(p))
            assert d["n"] == 10000, (n, d["n"])
            rows.append((n, [d["ddim"][k]["fid"] for k in BUDGETS], d["ddim"]["100"]["is_mean"]))
    study = [r for r in rows if r[0] in ORDER[:6]]          # bold = best among the six study models
    best_fid = [min(r[1][i] for r in study) for i in range(4)]
    best_is = max(r[2] for r in study)
    lines = [r"\begin{tabular}{@{}l rrrr r@{}}", r"\toprule",
             r"model & \multicolumn{4}{c}{FID-10k $\downarrow$ at DDIM steps} & IS $\uparrow$ \\",
             r" & 10 & 20 & 50 & 100 & @100 \\", r"\midrule"]
    for i, (n, fids, is100) in enumerate(rows):
        if i == 6:
            lines.append(r"\midrule")
        cells = [(r"\textbf{%.1f}" % f) if f == best_fid[j] and n in ORDER[:6] else "%.1f" % f for j, f in enumerate(fids)]
        isc = (r"\textbf{%.2f}" % is100) if is100 == best_is and n in ORDER[:6] else "%.2f" % is100
        lines.append(r"\texttt{%s} & %s & %s \\" % (LABEL.get(n, n.replace("_", r"\_")), " & ".join(cells), isc))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "fid_table.tex"), "w").write("\n".join(lines) + "\n")


def grids():
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    for n in ("eps_cosine", "v_cosine", "eps_cosine_vweight"):
        im = Image.open(os.path.join(ROOT, "docs", "figs", n, "latest_ddim10.png"))
        im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(os.path.join(OUT, "figs", f"grid_{n}.png"))


def plots(scale=1.7, cfg_scale=1.6):
    """Summary plots at poster font scale -> poster/figs/*.pdf (same code as docs/figs/summary)."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import plot_results
    plot_results.set_font_scale(scale)
    plot_results.main(os.path.join(OUT, "figs"))
    # the three-panel sweep is wider, so it gets a smaller scale
    plot_results.set_font_scale(cfg_scale)
    plot_results.plot_cfg_sweep(json.load(open(os.path.join(RES, "cfg_sweep.json"))), os.path.join(OUT, "figs", "cfg_sweep.png"))


if __name__ == "__main__":
    fid_table(); grids(); plots(); print("wrote", OUT)
