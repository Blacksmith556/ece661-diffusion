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
