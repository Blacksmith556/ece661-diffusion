import math
import torch
import pytest

from diffusion.unet import UNet, timestep_embedding


def test_timestep_embedding_shape_and_values():
    t = torch.tensor([0, 1, 500, 999])
    emb = timestep_embedding(t, dim=16)
    assert emb.shape == (4, 16)
    # t=0 -> sin part all zeros, cos part all ones
    assert torch.allclose(emb[0, :8], torch.zeros(8))
    assert torch.allclose(emb[0, 8:], torch.ones(8))
    assert emb.abs().max() <= 1.0 + 1e-6


def tiny_unet(**kw):
    cfg = dict(in_ch=3, base_ch=16, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(8,), dropout=0.0, image_size=16)
    cfg.update(kw)
    return UNet(**cfg)


def test_unet_output_shape_matches_input():
    net = tiny_unet()
    x = torch.randn(2, 3, 16, 16)
    t = torch.tensor([3, 700])
    y = net(x, t)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def _randomize(net):
    # output / residual convs are zero-initialised, so randomise to test connectivity
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0, 0.05)


def test_unet_class_conditional_and_null_token():
    net = tiny_unet(num_classes=10)
    _randomize(net)
    x = torch.randn(2, 3, 16, 16)
    t = torch.tensor([10, 20])
    y_c = net(x, t, y=torch.tensor([3, 7]))
    y_null = net(x, t, y=torch.full((2,), net.null_class, dtype=torch.long))
    assert y_c.shape == x.shape and y_null.shape == x.shape
    assert not torch.allclose(y_c, y_null)
    assert net.null_class == 10


def test_unet_unconditional_rejects_labels():
    net = tiny_unet()
    with pytest.raises(ValueError):
        net(torch.randn(1, 3, 16, 16), torch.tensor([1]), y=torch.tensor([0]))


def test_full_unet_param_count_about_15M():
    """Study config: base 96, 2 downsamplings (32->16->8), attention at 16x16 -> ~14.5M params."""
    net = UNet(in_ch=3, base_ch=96, ch_mult=(1, 2, 2), num_res_blocks=2, attn_resolutions=(16,), dropout=0.1)
    n = sum(p.numel() for p in net.parameters())
    assert 13e6 < n < 17e6, n


def test_timestep_changes_output():
    net = tiny_unet()
    _randomize(net)
    x = torch.randn(2, 3, 16, 16)
    a = net(x, torch.tensor([5, 5]))
    b = net(x, torch.tensor([900, 900]))
    assert not torch.allclose(a, b)
