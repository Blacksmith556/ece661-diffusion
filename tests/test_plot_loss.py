import os
import csv

from scripts.plot_loss import load_loss, plot_loss


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "loss", "lr", "time"]); w.writerows(rows)


def test_load_loss_keeps_last_row_per_step_and_sorts(tmp_path):
    p = tmp_path / "loss.csv"
    _write(p, [[100, 0.9, 1e-5, 1.0], [200, 0.5, 2e-5, 2.0], [200, 0.4, 2e-5, 3.0], [50, 1.2, 5e-6, 0.5]])
    steps, loss = load_loss(str(p))
    assert steps == [50, 100, 200]
    assert loss == [1.2, 0.9, 0.4]


def test_plot_loss_writes_png(tmp_path):
    p = tmp_path / "loss.csv"
    _write(p, [[i * 100, 1.0 / (i + 1), 1e-4, i] for i in range(1, 30)])
    out = tmp_path / "loss.png"
    plot_loss([str(p)], str(out), smooth=5)
    assert out.exists() and out.stat().st_size > 1000
