"""Summary plots across models from docs/results/*.json -> docs/figs/summary/{fid_vs_steps,drift,x0err}.png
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


def line(ax, d, xs, ys):
    ax.plot(xs, ys, ls(d), color=COLOR[d["target"]], linewidth=1.8, marker="o", markersize=5,
            markerfacecolor="white", markeredgewidth=1.5, label=d["name"])


def main():
    os.makedirs(OUT, exist_ok=True)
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
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fid_vs_steps.png"), dpi=150); plt.close(fig)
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
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "drift.png"), dpi=150); plt.close(fig)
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
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "x0err.png"), dpi=150); plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
