import os

import torch

from diffusion.unet import UNet
from diffusion.ema import EMA
from train import save_ckpt
from eval.fid_is import generate_uint8, Uint8Dataset


def _tiny_ckpt(tmp_path, target="eps", schedule="cosine"):
    torch.manual_seed(0)
    net = UNet(base_ch=8, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(), dropout=0.0, image_size=32)
    ema = EMA(net, decay=0.9)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    cfg = dict(name="tiny", target=target, schedule=schedule, T=1000, image_size=32,
               model=dict(base_ch=8, ch_mult=[1, 2], num_res_blocks=1, attn_resolutions=[], dropout=0.0))
    p = str(tmp_path / "latest.pt")
    save_ckpt(p, net, ema, opt, 1, cfg)
    return p


def test_generate_uint8_shape_dtype_range_and_determinism(tmp_path):
    p = _tiny_ckpt(tmp_path)
    a = generate_uint8(p, n=10, steps=4, batch=4, seed=0, device="cpu")
    b = generate_uint8(p, n=10, steps=4, batch=4, seed=0, device="cpu")
    assert a.shape == (10, 3, 32, 32) and a.dtype == torch.uint8
    assert torch.equal(a, b)
    c = generate_uint8(p, n=10, steps=4, batch=4, seed=1, device="cpu")
    assert not torch.equal(a, c)


def test_uint8_dataset_items_are_chw_uint8(tmp_path):
    x = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
    ds = Uint8Dataset(x)
    assert len(ds) == 5
    item = ds[2]
    assert item.dtype == torch.uint8 and item.shape == (3, 32, 32) and torch.equal(item, x[2])


def test_generate_uint8_forwards_spacing_and_t_start(tmp_path, monkeypatch):
    import eval.fid_is as F
    p = _tiny_ckpt(tmp_path)
    seen = {}

    def fake_sample_images(model, cfg, sched, xT, **kw):
        seen.update(kw); return xT.clamp(-1, 1)
    monkeypatch.setattr(F, "sample_images", fake_sample_images)
    generate_uint8(p, n=4, steps=4, batch=4, seed=0, device="cpu", spacing="trailing", t_start=None)
    assert seen["spacing"] == "trailing" and seen["t_start"] is None
    generate_uint8(p, n=4, steps=4, batch=4, seed=0, device="cpu", t_start=980)
    assert seen["spacing"] == "linspace" and seen["t_start"] == 980
