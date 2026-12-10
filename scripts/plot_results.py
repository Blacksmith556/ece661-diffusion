"""Summary plots across models from docs/results/*.json -> docs/figs/summary/{fid_vs_steps,drift,x0err,cfg_sweep,grids_ddim10}.{png,pdf}
    python scripts/plot_results.py
Encoding: colour = prediction target (eps blue, x0 orange, v aqua), line style = schedule (linear solid, cosine dashed;
eps_cosine_vweight dash-dot, cfg_eps_cosine dotted).
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figs", "summary")
ORDER = ["eps_linear", "eps_cosine", "x0_linear", "x0_cosine", "v_linear", "v_cosine", "eps_cosine_vweight", "cfg_eps_cosine"]
COLOR = {"eps": "#2a78d6", "x0": "#eb6834", "v": "#1baf7a"}
STYLE = {"linear": "-", "cosine": "--"}
# the two extra eps/cosine runs share eps_cosine's colour and get their own line style
STYLE_BY_NAME = {"eps_cosine_vweight": "-.", "cfg_eps_cosine": ":"}


FS = 1.0  # font scale, see set_font_scale (the poster uses ~1.7)
WIDTH = 10.0  # figure width in inches for the two-panel plots (README 10, paper 7)
CFG_WIDTH = 13.0  # width of the three-panel CFG sweep
LEGEND_BELOW = False  # one legend row under the panels instead of inside the first panel
HEIGHT = 1.0  # multiplies the panel height (paper figures use < 1 to save page space)
X0ERR_LEGEND = True  # the paper drops the x0-error legend (same styles as the FID figure)
LEGEND_NCOL = 4


def set_paper_style(width=7.0, scale=0.9, height=1.0):
    """Paper figures: full text width, small fonts, legend row below the panels, optional height factor."""
    global WIDTH, CFG_WIDTH, LEGEND_BELOW, HEIGHT
    WIDTH, CFG_WIDTH, LEGEND_BELOW, HEIGHT = width, width, True, height
    set_font_scale(scale)


def set_font_scale(s):
    """Scale every font in the summary plots by s (poster use); 1.0 = README size."""
    global FS
    FS = s
    plt.rcParams.update({"font.size": 10 * s, "axes.titlesize": 12 * s, "axes.labelsize": 10 * s,
                         "xtick.labelsize": 10 * s, "ytick.labelsize": 10 * s, "legend.fontsize": 10 * s,
                         "figure.titlesize": 12 * s})


def ls(d):
    return STYLE_BY_NAME.get(d["name"], STYLE[d["schedule"]])
GRID, AXIS, INK = "#e1e0d9", "#c3c2b7", "#4a4a47"


def load(kind):
    out = {}
    for f in glob.glob(os.path.join(ROOT, "docs", "results", f"{kind}_*.json")):
        d = json.load(open(f)); out[d["name"]] = d
    return [out[n] for n in ORDER if n in out]


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=INK); ax.set_ylabel(ylabel, color=INK); ax.set_title(title, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK)


def save_both(fig, stem):
    """Write <stem>.png (for the README) and <stem>.pdf (vector, for LaTeX)."""
    fig.savefig(stem + ".png", dpi=150); fig.savefig(stem + ".pdf")


def plot_grid_comparison(items, stem):
    """Side-by-side sample grids: items = [(title, png_path), ...] -> <stem>.png/.pdf. Returns the figure."""
    from PIL import Image
    fig, axes = plt.subplots(1, len(items), figsize=(4.2 * len(items), 4.5))
    for ax, (title, path) in zip(axes if len(items) > 1 else [axes], items):
        ax.imshow(Image.open(path), interpolation="nearest"); ax.set_title(title, color=INK, loc="left", fontsize=11 * FS)
        ax.set_axis_off()
    fig.tight_layout(); save_both(fig, stem)
    return fig


def legend(fig, ax, loc):
    """README size: legend inside the panel at loc. Poster scale (FS > 1): one legend row below both panels."""
    if FS > 1 or LEGEND_BELOW:
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=LEGEND_NCOL, frameon=False, fontsize=9 * FS, columnspacing=1.0, handlelength=2.0)
        rows = -(-len(l) // LEGEND_NCOL)
        fig.tight_layout(rect=(0, (0.17 if FS > 1 else 0.065 * rows) / HEIGHT, 1, 1))
    else:
        ax.legend(frameon=False, fontsize=9, loc=loc); fig.tight_layout()


def line(ax, d, xs, ys):
    ax.plot(xs, ys, ls(d), color=COLOR[d["target"]], linewidth=1.8, marker="o", markersize=5,
            markerfacecolor="white", markeredgewidth=1.5, label=d["name"])


CFG_CONVENTION = ("out = uncond + (1 + w) (cond - uncond)   (diffusion/samplers.py: cfg_wrap)\n"
                  "w = 0: plain conditional model;  w = 1: 2 cond - uncond (Ho & Salimans w = 1, 'guidance scale 2' elsewhere)")


def plot_cfg_sweep(d, out):
    """FID-10k, IS and classifier accuracy vs the guidance scale w from docs/results/cfg_sweep.json.
    The x axis states the CFG formula so the meaning of w = 0 and w = 1 is never ambiguous. Returns the figure."""
    ws = [r["scale"] for r in d["scales"]]
    compact = FS > 1 or LEGEND_BELOW  # poster / paper: short titles, integer ticks, one-line convention, no suptitle
    fig, axes = plt.subplots(1, 3, figsize=(CFG_WIDTH, HEIGHT * 0.33 * CFG_WIDTH * (1.35 if FS > 1 else 1.3 if LEGEND_BELOW else 1)))
    n = d["n"] // 1000
    vs = "" if compact else " vs guidance scale"
    for ax, key, ylab, title in ((axes[0], "fid", f"FID-{n}k" if compact else f"FID-{n}k (lower is better)", f"FID-{n}k" + vs),
                                 (axes[1], "is_mean", "Inception score" if compact else "Inception score (higher is better)", "IS" + vs),
                                 (axes[2], "accuracy", "accuracy" if compact else "ResNet-20 accuracy on samples", ("ResNet-20 accuracy" if compact else "Class fidelity") + vs)):
        ax.plot(ws, [r[key] for r in d["scales"]], "-", color=COLOR["eps"], linewidth=1.8, marker="o", markersize=5,
                markerfacecolor="white", markeredgewidth=1.5, label=d["name"])
        style(ax, "guidance scale w", ylab, title)
        ax.set_xticks([w for w in ws if w == int(w)] if compact else ws)
    best = min(d["scales"], key=lambda r: r["fid"])
    axes[0].annotate(f"min {best['fid']:.2f} at w = {best['scale']:g}", (best["scale"], best["fid"]),
                     xytext=(8, 10), textcoords="offset points", fontsize=9 * FS, color=INK)
    if d.get("classifier_test_acc"):
        axes[2].axhline(d["classifier_test_acc"], color=AXIS, linewidth=1, linestyle="--")
        axes[2].annotate(f"real test images: {d['classifier_test_acc']:.3f}", (ws[0], d["classifier_test_acc"]),
                         xytext=(4, -12), textcoords="offset points", fontsize=8.5 * FS, color=INK)
    axes[1].set_xlabel("guidance scale w\n" + (CFG_CONVENTION.split("   ")[0] if compact else CFG_CONVENTION), color=INK, fontsize=8.5 * FS)
    if not compact:
        fig.suptitle(f"CFG sweep: {d['name']}, DDIM-{d['steps']}, {n}k samples with balanced labels", color=INK, x=0.01, ha="left")
    fig.tight_layout(); save_both(fig, os.path.splitext(out)[0])
    return fig


def main(out=None):
    global OUT
    if out: OUT = out
    os.makedirs(OUT, exist_ok=True)
    sweep = os.path.join(ROOT, "docs", "results", "cfg_sweep.json")
    if os.path.exists(sweep):
        plt.close(plot_cfg_sweep(json.load(open(sweep)), os.path.join(OUT, "cfg_sweep.png")))
    fid = load("fid")
    if fid:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT * 0.4 * WIDTH * (1.4 if FS > 1 else 1.15 if LEGEND_BELOW else 1)))
        for d in fid:
            ks = sorted(int(k) for k in d["ddim"])
            line(axes[0], d, ks, [d["ddim"][str(k)]["fid"] for k in ks])
            line(axes[1], d, ks, [d["ddim"][str(k)]["is_mean"] for k in ks])
        n = fid[0]["n"] // 1000
        style(axes[0], "DDIM steps", f"FID-{n}k" if LEGEND_BELOW else f"FID-{n}k (lower is better)", f"FID-{n}k vs sampling budget")
        style(axes[1], "DDIM steps", "Inception score" if LEGEND_BELOW else "Inception score (higher is better)", "IS vs sampling budget")
        for ax in axes: ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"])
        legend(fig, axes[0], "upper right"); save_both(fig, os.path.join(OUT, "fid_vs_steps")); plt.close(fig)
    drift = load("drift")
    if drift:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT * 0.4 * WIDTH * (1.4 if FS > 1 else 1.15 if LEGEND_BELOW else 1)))
        for d in drift:
            ks = sorted(int(k) for k in d["ddim"])
            line(axes[0], d, ks, [d["ddim"][str(k)]["mse"] for k in ks])
            line(axes[1], d, ks, [d["ddim"][str(k)]["lpips"] for k in ks])
        style(axes[0], "DDIM steps k", "MSE vs DDIM-1000 (pixel space in [-1,1])", "Trajectory drift: MSE")
        style(axes[1], "DDIM steps k", "LPIPS vs DDIM-1000", "Trajectory drift: LPIPS")
        for ax in axes:
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"])
        legend(fig, axes[0], "upper right"); save_both(fig, os.path.join(OUT, "drift")); plt.close(fig)
    x0 = load("x0err")
    if x0:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT * 0.4 * WIDTH * (1.4 if FS > 1 else 1.15 if LEGEND_BELOW else 1)))
        for d in x0:
            ts = [r["t"] for r in d["curve"]]
            axes[0].plot(ts, [r["mse_clipped"] for r in d["curve"]], ls(d), color=COLOR[d["target"]],
                         linewidth=1.8, label=d["name"])
            axes[1].plot(ts, [r["mse"] for r in d["curve"]], ls(d), color=COLOR[d["target"]], linewidth=1.8,
                         label=d["name"])
        style(axes[0], "timestep t", "clipped x0 MSE (log)" if LEGEND_BELOW else "MSE of clipped x0 estimate", "x0 error, clipped" + ("" if FS > 1 or LEGEND_BELOW else f" ({x0[0]['n']} test images)"))
        style(axes[1], "timestep t", "raw x0 MSE (log)" if FS > 1 or LEGEND_BELOW else "MSE of raw x0 estimate (log)", "x0 error, raw")
        axes[0].set_yscale("log"); axes[1].set_yscale("log")
        if X0ERR_LEGEND:
            legend(fig, axes[0], "upper left")
        else:
            fig.tight_layout()
        save_both(fig, os.path.join(OUT, "x0err")); plt.close(fig)
    grids = [(n, os.path.join(ROOT, "docs", "figs", n, "latest_ddim10.png")) for n in ("eps_cosine", "v_cosine", "eps_cosine_vweight")]
    if all(os.path.exists(p) for _, p in grids):
        plt.close(plot_grid_comparison([(f"{n}  (DDIM-10, seed 0)", p) for n, p in grids], os.path.join(OUT, "grids_ddim10")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
