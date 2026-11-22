import json

from scripts.audit_results import audit, EXPECTED


def _fid(name="m", ks=("10", "20", "50", "100"), n=10000, step=100000):
    return {"name": name, "target": "eps", "schedule": "cosine", "ckpt_step": step, "n": n,
            "ddim": {k: {"fid": 10.0, "is_mean": 8.0, "is_std": 0.1, "gen_seconds": 1.0} for k in ks}}


def _write(p, d):
    p.write_text(json.dumps(d))
    return str(p)


def test_complete_fid_json_passes(tmp_path):
    assert audit(_write(tmp_path / "fid_m.json", _fid())) == []


def test_partial_fid_json_reports_missing_budgets(tmp_path):
    probs = audit(_write(tmp_path / "fid_m.json", _fid(ks=("10",))))
    assert any("missing DDIM 20" in p and "50" in p and "100" in p for p in probs), probs


def test_wrong_sample_count_is_reported(tmp_path):
    probs = audit(_write(tmp_path / "fid_m.json", _fid(n=5000)))
    assert any("n = 5000" in p and "10000" in p for p in probs), probs


def test_non_finite_metric_is_reported(tmp_path):
    d = _fid(); d["ddim"]["50"]["fid"] = float("nan")
    probs = audit(_write(tmp_path / "fid_m.json", d))
    assert any("not finite" in p and "50" in p for p in probs), probs


def test_wrong_checkpoint_step_is_reported(tmp_path):
    probs = audit(_write(tmp_path / "fid_m.json", _fid(step=80000)))
    assert any("ckpt_step" in p for p in probs), probs


def test_ablation_needs_only_10_and_20(tmp_path):
    assert audit(_write(tmp_path / "ablation_m_t980.json", _fid(ks=("10", "20")))) == []


def test_sweep_needs_every_scale_with_finite_metrics(tmp_path):
    d = {"name": "cfg", "steps": 50, "n": 10000, "ckpt_step": 100000,
         "scales": [{"scale": s, "fid": 1.0, "is_mean": 1.0, "accuracy": 0.9} for s in (0, 0.5, 1, 2, 3)]}
    probs = audit(_write(tmp_path / "cfg_sweep.json", d))
    assert any("missing scale 5" in p for p in probs), probs


def test_x0err_needs_full_curve(tmp_path):
    d = {"name": "m", "ckpt_step": 100000, "n": 2000, "curve": [{"t": 0, "mse": 0.1, "mse_clipped": 0.1}]}
    probs = audit(_write(tmp_path / "x0err_m.json", d))
    assert any("t = 999" in p for p in probs), probs


def test_unreadable_json_is_a_problem(tmp_path):
    p = tmp_path / "fid_m.json"; p.write_text("{not json")
    assert audit(str(p)) and "cannot parse" in audit(str(p))[0]


def test_expected_table_covers_all_kinds():
    assert set(EXPECTED) >= {"fid", "drift", "x0err", "ablation", "cfg_sweep"}
