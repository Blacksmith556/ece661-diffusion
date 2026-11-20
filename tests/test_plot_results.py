import json

from scripts.plot_results import plot_cfg_sweep


def _sweep():
    return {"name": "cfg_eps_cosine", "steps": 50, "n": 10000, "classifier_test_acc": 0.898,
            "scales": [{"scale": s, "fid": f, "is_mean": i, "accuracy": a}
                       for s, f, i, a in [(0, 14.7, 8.4, 0.80), (0.5, 10.5, 8.8, 0.92), (1, 10.1, 8.9, 0.96),
                                          (2, 13.0, 9.2, 0.985), (3, 17.2, 9.2, 0.99), (5, 25.0, 9.0, 0.995)]]}


def test_plot_cfg_sweep_writes_png_and_states_convention_on_axis(tmp_path):
    out = tmp_path / "cfg_sweep.png"
    fig = plot_cfg_sweep(_sweep(), str(out))
    assert out.exists() and out.stat().st_size > 1000
    xlabels = [ax.get_xlabel() for ax in fig.axes]
    assert any("(1 + w)" in x and "cond - uncond" in x and "w = 0" in x for x in xlabels), xlabels


def test_plot_cfg_sweep_plots_every_scale(tmp_path):
    d = _sweep()
    fig = plot_cfg_sweep(d, str(tmp_path / "s.png"))
    xs = sorted(set(float(v) for ax in fig.axes for ln in ax.get_lines() for v in ln.get_xdata()))
    assert xs == [r["scale"] for r in d["scales"]]
