import torch
import pytest

from diffusion.schedules import make_schedule
from diffusion.unet import UNet
from diffusion.ema import EMA
from train import diffusion_loss, train_step


def _tiny():
    torch.manual_seed(0)
    net = UNet(base_ch=16, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(), dropout=0.0, image_size=8)
    return net


@pytest.mark.parametrize("target", ["eps", "x0", "v"])
def test_diffusion_loss_is_finite_scalar(target):
    net = _tiny()
    s = make_schedule("cosine")
    x0 = torch.rand(4, 3, 8, 8) * 2 - 1
    t = torch.tensor([0, 10, 500, 999])
    noise = torch.randn_like(x0)
    loss = diffusion_loss(net, s, target, x0, t, noise)
    assert loss.dim() == 0 and torch.isfinite(loss)


def test_loss_with_perfect_prediction_is_zero():
    """If the network returned the exact target the MSE must be 0 -> checks target wiring."""
    s = make_schedule("linear")
    x0 = torch.rand(2, 3, 8, 8) * 2 - 1
    noise = torch.randn_like(x0)
    t = torch.tensor([100, 700])

    class Oracle(torch.nn.Module):
        def forward(self, xt, tt, y=None):
            from diffusion.targets import make_target
            return make_target("v", x0, noise, s.alphas_cumprod[tt])
    loss = diffusion_loss(Oracle(), s, "v", x0, t, noise)
    assert loss.item() < 1e-10


def test_train_step_decreases_loss_on_fixed_batch():
    net = _tiny()
    s = make_schedule("linear")
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ema = EMA(net, decay=0.9)
    g = torch.Generator().manual_seed(1)
    x0 = torch.rand(8, 3, 8, 8, generator=g) * 2 - 1
    first = None
    for i in range(30):
        t = torch.randint(0, 1000, (8,), generator=g)
        noise = torch.randn(8, 3, 8, 8, generator=g)
        loss = train_step(net, opt, ema, s, "eps", x0, t, noise)
        assert torch.isfinite(loss)
        first = loss if first is None else first
    assert loss < first
    # EMA moved away from init toward live weights
    live = dict(net.named_parameters())
    moved = any(not torch.equal(ema.shadow[n], live[n]) for n in live)
    assert moved


# ----------------------------------------------------------------------------- resume
import os
import shutil
import sys
import csv as _csv

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_tiny_cfg(tmp_path):
    cfg = dict(name="rt", target="eps", schedule="linear", T=1000, seed=0, image_size=32, batch_size=4,
               lr=1e-3, warmup=1, steps=5, ema_decay=0.9, grad_clip=1.0, log_every=1, save_every=100,
               keep_every=100, data_root=os.path.join(REPO, "data"),
               model=dict(base_ch=8, ch_mult=[1, 2], num_res_blocks=1, attn_resolutions=[], dropout=0.0))
    p = tmp_path / "rt.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def _run_main(monkeypatch, argv):
    import train
    monkeypatch.setattr(sys, "argv", ["train.py"] + argv)
    train.main()


def _csv_steps(path):
    with open(path, newline="") as f:
        rows = list(_csv.DictReader(f))
    return [int(r["step"]) for r in rows]


def test_resume_continues_from_latest_and_dedups_log(tmp_path, monkeypatch, capsys):
    cfg = _write_tiny_cfg(tmp_path)
    out = str(tmp_path / "out")
    common = ["--config", cfg, "--device", "cpu", "--out_root", out, "--save_every", "1", "--keep_every", "2"]
    _run_main(monkeypatch, common + ["--steps", "5"])
    ck = os.path.join(out, "checkpoints", "rt")
    # latest.pt every save_every (=1) step; numbered copies only at keep_every multiples and the final step
    assert sorted(f for f in os.listdir(ck) if f.startswith("ckpt_")) == ["ckpt_0000002.pt", "ckpt_0000004.pt", "ckpt_0000005.pt"]
    assert torch.load(os.path.join(ck, "latest.pt"), map_location="cpu")["step"] == 5
    assert _csv_steps(os.path.join(out, "runs", "rt", "loss.csv")) == [1, 2, 3, 4, 5]

    # simulate a session killed after the step-5 log row but with the last good checkpoint at step 4
    shutil.copyfile(os.path.join(ck, "ckpt_0000004.pt"), os.path.join(ck, "latest.pt"))
    capsys.readouterr()
    _run_main(monkeypatch, common + ["--steps", "6", "--resume"])
    assert "resumed from step 4" in capsys.readouterr().out
    assert torch.load(os.path.join(ck, "latest.pt"), map_location="cpu")["step"] == 6
    assert os.path.exists(os.path.join(ck, "ckpt_0000006.pt"))
    # stale row for step 5 was dropped and rewritten once; steps strictly increasing, no duplicates
    assert _csv_steps(os.path.join(out, "runs", "rt", "loss.csv")) == [1, 2, 3, 4, 5, 6]


def test_resume_without_checkpoint_starts_fresh(tmp_path, monkeypatch, capsys):
    cfg = _write_tiny_cfg(tmp_path)
    out = str(tmp_path / "out")
    _run_main(monkeypatch, ["--config", cfg, "--device", "cpu", "--out_root", out, "--steps", "2", "--resume"])
    assert "resumed" not in capsys.readouterr().out
    assert torch.load(os.path.join(out, "checkpoints", "rt", "latest.pt"), map_location="cpu")["step"] == 2


# ----------------------------------------------------------------------------- loss weighting (eps_cosine_vweight)
def _eps_as_v(eps_hat, xt, ab):
    """The v-prediction implied by an eps-prediction: v_hat = alpha*eps_hat - sigma*x0_hat, x0_hat = (xt - sigma*eps_hat)/alpha."""
    a = ab.sqrt().view(-1, 1, 1, 1); s = (1 - ab).sqrt().view(-1, 1, 1, 1)
    return a * eps_hat - s * (xt - s * eps_hat) / a


def test_v_equivalent_weighted_eps_loss_equals_v_loss():
    """loss_weight='v_equivalent' weights the per-sample eps MSE by 1/alpha_t^2 = 1 + 1/SNR_t; on random inputs
    (including t=999 under cosine) it must equal the plain v-target MSE of the equivalent v-prediction."""
    s = make_schedule("cosine")
    g = torch.Generator().manual_seed(3)
    x0 = (torch.rand(6, 3, 8, 8, generator=g, dtype=torch.float64) * 2 - 1)
    noise = torch.randn(6, 3, 8, 8, generator=g, dtype=torch.float64)
    t = torch.tensor([0, 7, 250, 600, 990, 999])
    eps_hat = torch.randn(6, 3, 8, 8, generator=g, dtype=torch.float64)
    ab = s.alphas_cumprod.double()[t]

    class EpsNet(torch.nn.Module):
        def forward(self, xt, tt, y=None):
            return eps_hat

    class VNet(torch.nn.Module):
        def forward(self, xt, tt, y=None):
            return _eps_as_v(eps_hat, xt, ab)

    weighted = diffusion_loss(EpsNet(), s, "eps", x0, t, noise, loss_weight="v_equivalent")
    v_loss = diffusion_loss(VNet(), s, "v", x0, t, noise)
    assert torch.isfinite(weighted)
    assert torch.allclose(weighted, v_loss, rtol=1e-6), (weighted.item(), v_loss.item())


def test_default_loss_weight_is_plain_mse():
    s = make_schedule("cosine")
    x0 = torch.rand(3, 3, 8, 8) * 2 - 1
    noise = torch.randn_like(x0)
    t = torch.tensor([5, 500, 999])
    out = torch.randn_like(x0)

    class Net(torch.nn.Module):
        def forward(self, xt, tt, y=None):
            return out
    assert torch.allclose(diffusion_loss(Net(), s, "eps", x0, t, noise), torch.nn.functional.mse_loss(out, noise))
    assert torch.allclose(diffusion_loss(Net(), s, "eps", x0, t, noise, loss_weight=None),
                          torch.nn.functional.mse_loss(out, noise))


def test_unknown_loss_weight_rejected():
    s = make_schedule("linear")
    x0 = torch.zeros(1, 3, 8, 8); noise = torch.zeros_like(x0); t = torch.tensor([1])
    with pytest.raises(ValueError):
        diffusion_loss(_tiny(), s, "eps", x0, t, noise, loss_weight="snr")
