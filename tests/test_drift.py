import torch

from test_fid_is import _tiny_ckpt
from eval.drift import drift_metrics


def test_drift_zero_against_itself_and_positive_for_fewer_steps(tmp_path):
    p = _tiny_ckpt(tmp_path)
    r = drift_metrics(p, n=6, ks=(2, 4), ref_steps=4, seed=0, device="cpu", batch=3, use_lpips=False)
    assert set(r.keys()) == {"2", "4"}
    assert r["4"]["mse"] < 1e-10                      # k == reference steps: identical trajectory
    assert r["2"]["mse"] > 1e-6                       # fewer steps: drift
    assert "lpips" not in r["2"]


def test_drift_is_deterministic_in_seed(tmp_path):
    p = _tiny_ckpt(tmp_path)
    a = drift_metrics(p, n=4, ks=(2,), ref_steps=4, seed=1, device="cpu", batch=4, use_lpips=False)
    b = drift_metrics(p, n=4, ks=(2,), ref_steps=4, seed=1, device="cpu", batch=4, use_lpips=False)
    assert a["2"]["mse"] == b["2"]["mse"]
