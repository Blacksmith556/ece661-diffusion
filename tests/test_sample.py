import os
import torch

from diffusion.unet import UNet
from diffusion.ema import EMA
from sample import load_ema_model, sample_images


def _fake_ckpt(tmp_path):
    cfg = {"name": "t", "target": "v", "schedule": "cosine", "T": 1000, "image_size": 8, "num_classes": None,
           "model": {"base_ch": 16, "ch_mult": [1, 2], "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0}}
    torch.manual_seed(0)
    net = UNet(base_ch=16, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(), dropout=0.0, image_size=8)
    ema = EMA(net, 0.5)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    ema.update(net)                      # ema != live now
    p = os.path.join(tmp_path, "ckpt.pt")
    torch.save({"model": net.state_dict(), "ema": ema.state_dict(), "opt": {}, "step": 7, "config": cfg}, p)
    return p, ema


def test_load_ema_model_uses_ema_weights(tmp_path):
    p, ema = _fake_ckpt(tmp_path)
    model, cfg, sched = load_ema_model(p, device="cpu")
    assert not model.training
    for n, par in model.named_parameters():
        assert torch.equal(par, ema.shadow[n])
    assert cfg["target"] == "v" and sched.name == "cosine"


def test_sample_images_shapes_and_range(tmp_path):
    p, _ = _fake_ckpt(tmp_path)
    model, cfg, sched = load_ema_model(p, device="cpu")
    xT = torch.randn(4, 3, 8, 8)
    for sampler, steps in [("ddim", 10), ("ddim", 20)]:
        x = sample_images(model, cfg, sched, xT, sampler=sampler, steps=steps)
        assert x.shape == (4, 3, 8, 8)
        assert x.min() >= -1.0 and x.max() <= 1.0


def test_sample_images_forwards_spacing_and_t_start(tmp_path, monkeypatch):
    import sample as S
    p, _ = _fake_ckpt(tmp_path)
    model, cfg, sched = load_ema_model(p, "cpu")
    seen = {}

    def fake_ddim(net, sched, target, xT, **kw):
        seen.update(kw); return xT
    monkeypatch.setattr(S, "ddim_sample", fake_ddim)
    xT = torch.randn(2, 3, 8, 8)
    sample_images(model, cfg, sched, xT, sampler="ddim", steps=10, spacing="trailing", t_start=None)
    assert seen["spacing"] == "trailing" and seen["t_start"] is None
    sample_images(model, cfg, sched, xT, sampler="ddim", steps=10, t_start=980)
    assert seen["spacing"] == "linspace" and seen["t_start"] == 980
