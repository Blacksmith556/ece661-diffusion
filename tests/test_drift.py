import torch

from test_fid_is import _tiny_ckpt
from eval.drift import drift_metrics


class _LinearEpsModel(torch.nn.Module):
    """eps_hat = sqrt(1 - abar_t) * x_t, so x0_hat = sqrt(abar_t) * x_t stays bounded: an untrained UNet saturates the
    x0 clip at every step and then all DDIM budgets return the same +-1 image (no drift to measure)."""
    def __init__(self, sched):
        super().__init__()
        self.ab = sched.alphas_cumprod

    def forward(self, x, t, y=None):
        return x * (1 - self.ab[t]).sqrt().view(-1, 1, 1, 1)


def _patch_linear_model(monkeypatch, p):
    import eval.drift as drift
    real = drift.load_ema_model
    def fake(ckpt, device):
        model, cfg, sched = real(ckpt, device)
        return _LinearEpsModel(sched).to(device).eval(), cfg, sched
    monkeypatch.setattr(drift, "load_ema_model", fake)


def test_drift_zero_against_itself_and_positive_for_fewer_steps(tmp_path, monkeypatch):
    p = _tiny_ckpt(tmp_path)
    _patch_linear_model(monkeypatch, p)
    r = drift_metrics(p, n=6, ks=(2, 4), ref_steps=4, seed=0, device="cpu", batch=3, use_lpips=False)
    assert set(r.keys()) == {"2", "4"}
    assert r["4"]["mse"] < 1e-10                      # k == reference steps: identical trajectory
    assert r["2"]["mse"] > 1e-6                       # fewer steps: drift
    assert "lpips" not in r["2"]


def test_drift_is_deterministic_in_seed(tmp_path, monkeypatch):
    p = _tiny_ckpt(tmp_path)
    _patch_linear_model(monkeypatch, p)
    a = drift_metrics(p, n=4, ks=(2,), ref_steps=4, seed=1, device="cpu", batch=4, use_lpips=False)
    b = drift_metrics(p, n=4, ks=(2,), ref_steps=4, seed=1, device="cpu", batch=4, use_lpips=False)
    assert a["2"]["mse"] == b["2"]["mse"]
