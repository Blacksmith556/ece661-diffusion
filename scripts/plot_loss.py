"""Plot training loss curves from one or more runs/<name>/loss.csv files.

    python scripts/plot_loss.py runs/eps_cosine/loss.csv --out docs/figs/loss_eps_cosine.png
    python scripts/plot_loss.py runs/*/loss.csv --out docs/figs/loss_all.png --smooth 20
"""
import argparse
import csv
import os


def load_loss(path):
    """Returns (steps, loss) sorted by step; if a step appears twice (a resumed run that was killed after
    logging), the last row wins."""
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["step"])] = float(r["loss"])
    steps = sorted(rows)
    return steps, [rows[s] for s in steps]


def _smooth(y, k):
    if k <= 1:
        return list(y)
    out, acc = [], 0.0
    for i, v in enumerate(y):
        acc += v
        if i >= k:
            acc -= y[i - k]
        out.append(acc / min(i + 1, k))
    return out


def plot_loss(paths, out, smooth=10, logy=True, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    for p in paths:
        steps, loss = load_loss(p)
        label = os.path.basename(os.path.dirname(os.path.abspath(p))) or p
        ax.plot(steps, _smooth(loss, smooth), lw=1.3, label=f"{label} (final {loss[-1]:.4f})")
    ax.set_xlabel("training step"); ax.set_ylabel(f"MSE loss (moving avg of {smooth} log points)")
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    ax.set_title(title or "training loss")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smooth", type=int, default=10)
    ap.add_argument("--linear", action="store_true", help="linear y axis instead of log")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    print(plot_loss(args.csv, args.out, smooth=args.smooth, logy=not args.linear, title=args.title))


if __name__ == "__main__":
    main()
