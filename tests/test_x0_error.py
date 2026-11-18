import torch
import pytest

from diffusion.schedules import make_schedule
from diffusion.targets import make_target
from eval.x0_error import x0_error_curve


class Oracle(torch.nn.Module):
    """Returns the exact target for the (x0, noise) pair it was built with."""
    def __init__(self, target, sched, x0, noise):
        super().__init__(); self.target, self.sched, self.x0, self.noise = target, sched, x0, noise

    def forward(self, xt, t, y=None):
        return make_target(self.target, self.x0, self.noise, self.sched.alphas_cumprod[t])


@pytest.mark.parametrize("target", ["eps", "x0", "v"])
def test_oracle_has_zero_x0_error_on_moderate_timesteps(target):
    s = make_schedule("cosine")
    g = torch.Generator().manual_seed(0)
    x0 = (torch.rand(8, 3, 8, 8, generator=g) * 2 - 1).double()
    noise = torch.randn(8, 3, 8, 8, generator=g).double()
    ts = [1, 100, 500, 900]
    res = x0_error_curve(Oracle(target, s, x0, noise), s, target, x0, noise, ts)
    assert [r["t"] for r in res] == ts
    for r in res:
        assert r["mse"] < 1e-8 and r["mse_clipped"] < 1e-8


def test_wrong_prediction_gives_positive_error():
    s = make_schedule("linear")
    x0 = torch.zeros(4, 3, 8, 8); noise = torch.randn(4, 3, 8, 8)

    class Zero(torch.nn.Module):
        def forward(self, xt, t, y=None):
            return torch.zeros_like(xt)
    res = x0_error_curve(Zero(), s, "eps", x0, noise, [500])   # eps_hat=0 -> x0_hat = x_t/alpha != 0
    assert res[0]["mse"] > 0.1


def test_load_test_images_returns_matching_labels():
    """Conditional checkpoints are evaluated with the true test labels, so the loader must return them aligned."""
    import torchvision
    from eval.x0_error import load_test_images
    x, noise, y = load_test_images(6, "data", "cpu")
    ds = torchvision.datasets.CIFAR10("data", train=False, download=False)
    assert x.shape == (6, 3, 32, 32) and noise.shape == x.shape
    assert y.dtype == torch.long and y.tolist() == list(ds.targets[:6])
