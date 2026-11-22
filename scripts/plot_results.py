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
        ax.imshow(Image.open(path), interpolation="nearest"); ax.set_title(title, color=INK, loc="left", fontsize=11)
        ax.set_axis_off()
    fig.tight_layout(); save_both(fig, stem)
    return fig


def line(ax, d, xs, ys):
    ax.plot(xs, ys, ls(d), color=COLOR[d["target"]], linewidth=1.8, marker="o", markersize=5,
            markerfacecolor="white", markeredgewidth=1.5, label=d["name"])


CFG_CONVENTION = ("out = uncond + (1 + w) (cond - uncond)   (diffusion/samplers.py: cfg_wrap)\n"
                  "w = 0: plain conditional model;  w = 1: 2 cond - uncond (Ho & Salimans w = 1, 'guidance scale 2' elsewhere)")


def plot_cfg_sweep(d, out):
    """FID-10k, IS and classifier accuracy vs the guidance scale w from docs/results/cfg_sweep.json.
    The x axis states the CFG formula so the meaning of w = 0 and w = 1 is never ambiguous. Returns the figure."""
    ws = [r["scale"] for r in d["scales"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    n = d["n"] // 1000
    for ax, key, ylab, title in ((axes[0], "fid", f"FID-{n}k (lower is better)", f"FID-{n}k vs guidance scale"),
                                 (axes[1], "is_mean", "Inception score (higher is better)", "IS vs guidance scale"),
                                 (axes[2], "accuracy", "ResNet-20 accuracy on samples", "Class fidelity vs guidance scale")):
        ax.plot(ws, [r[key] for r in d["scales"]], "-", color=COLOR["eps"], linewidth=1.8, marker="o", markersize=5,
                markerfacecolor="white", markeredgewidth=1.5, label=d["name"])
        style(ax, "guidance scale w", ylab, title)
        ax.set_xticks(ws)
    best = min(d["scales"], key=lambda r: r["fid"])
    axes[0].annotate(f"min {best['fid']:.2f} at w = {best['scale']:g}", (best["scale"], best["fid"]),
                     xytext=(8, 10), textcoords="offset points", fontsize=9, color=INK)
    if d.get("classifier_test_acc"):
        axes[2].axhline(d["classifier_test_acc"], color=AXIS, linewidth=1, linestyle="--")
        axes[2].annotate(f"real test images: {d['classifier_test_acc']:.3f}", (ws[0], d["classifier_test_acc"]),
                         xytext=(4, -12), textcoords="offset points", fontsize=8.5, color=INK)
    axes[1].set_xlabel("guidance scale w\n" + CFG_CONVENTION, color=INK, fontsize=8.5)
    fig.suptitle(f"CFG sweep: {d['name']}, DDIM-{d['steps']}, {n}k samples with balanced labels", color=INK, x=0.01, ha="left")
    fig.tight_layout(); save_both(fig, os.path.splitext(out)[0])
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    sweep = os.path.join(ROOT, "docs", "results", "cfg_sweep.json")
    if os.path.exists(sweep):
        plt.close(plot_cfg_sweep(json.load(open(sweep)), os.path.join(OUT, "cfg_sweep.png")))
    fid = load("fid")
    if fid:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for d in fid:
            ks = sorted(int(k) for k in d["ddim"])
            line(axes[0], d, ks, [d["ddim"][str(k)]["fid"] for k in ks])
            line(axes[1], d, ks, [d["ddim"][str(k)]["is_mean"] for k in ks])
        n = fid[0]["n"] // 1000
        style(axes[0], "DDIM steps", f"FID-{n}k (lower is better)", f"FID-{n}k vs sampling budget")
        style(axes[1], "DDIM steps", "Inception score (higher is better)", "IS vs sampling budget")
        for ax in axes: ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"])
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout(); save_both(fig, os.path.join(OUT, "fid_vs_steps")); plt.close(fig)
    drift = load("drift")
    if drift:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for d in drift:
            ks = sorted(int(k) for k in d["ddim"])
            line(axes[0], d, ks, [d["ddim"][str(k)]["mse"] for k in ks])
            line(axes[1], d, ks, [d["ddim"][str(k)]["lpips"] for k in ks])
        style(axes[0], "DDIM steps k", "MSE vs DDIM-1000 (pixel space in [-1,1])", "Trajectory drift: MSE")
        style(axes[1], "DDIM steps k", "LPIPS vs DDIM-1000", "Trajectory drift: LPIPS")
        for ax in axes:
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"])
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout(); save_both(fig, os.path.join(OUT, "drift")); plt.close(fig)
    x0 = load("x0err")
    if x0:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for d in x0:
            ts = [r["t"] for r in d["curve"]]
            axes[0].plot(ts, [r["mse_clipped"] for r in d["curve"]], ls(d), color=COLOR[d["target"]],
                         linewidth=1.8, label=d["name"])
            axes[1].plot(ts, [r["mse"] for r in d["curve"]], ls(d), color=COLOR[d["target"]], linewidth=1.8,
                         label=d["name"])
        style(axes[0], "timestep t", "MSE of clipped x0 estimate", f"x0 error per timestep, clipped ({x0[0]['n']} test images)")
        style(axes[1], "timestep t", "MSE of raw x0 estimate (log)", "x0 error per timestep, raw")
        axes[0].set_yscale("log"); axes[1].set_yscale("log")
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout(); save_both(fig, os.path.join(OUT, "x0err")); plt.close(fig)
    grids = [(n, os.path.join(ROOT, "docs", "figs", n, "latest_ddim10.png")) for n in ("eps_cosine", "v_cosine", "eps_cosine_vweight")]
    if all(os.path.exists(p) for _, p in grids):
        plt.close(plot_grid_comparison([(f"{n}  (DDIM-10, seed 0)", p) for n, p in grids], os.path.join(OUT, "grids_ddim10")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
