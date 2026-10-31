import math
import torch
import pytest

from diffusion.schedules import make_schedule


@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_alphas_cumprod_monotone_and_ends(name):
    s = make_schedule(name, T=1000)
    ab = s.alphas_cumprod
    assert ab.shape == (1000,)
    assert torch.all(ab[1:] < ab[:-1]), "alpha_bar must be strictly decreasing"
    assert ab[0] > 0.99
    assert ab[-1] < 1e-2, f"alpha_bar_T should be near 0, got {ab[-1].item()}"
    assert torch.all(s.betas > 0) and torch.all(s.betas <= 0.999)


def test_linear_betas_endpoints():
    s = make_schedule("linear", T=1000)
    assert math.isclose(s.betas[0].item(), 1e-4, rel_tol=1e-4)
    assert math.isclose(s.betas[-1].item(), 0.02, rel_tol=1e-4)


def test_cosine_matches_closed_form_early():
    # improved-DDPM cosine: alpha_bar(t) = f(t)/f(0), f(t)=cos^2(((t/T)+s)/(1+s) * pi/2)
    T, s_ = 1000, 0.008
    s = make_schedule("cosine", T=T)
    def f(t):
        return math.cos((t / T + s_) / (1 + s_) * math.pi / 2) ** 2
    for t in [1, 10, 100, 500]:
        expected = f(t) / f(0)
        assert math.isclose(s.alphas_cumprod[t - 1].item(), expected, rel_tol=1e-3), (t, expected)


def test_q_sample_formula_and_shapes():
    s = make_schedule("linear", T=1000)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(4, 3, 32, 32, generator=g)
    noise = torch.randn(4, 3, 32, 32, generator=g)
    t = torch.tensor([0, 17, 500, 999])
    xt = s.q_sample(x0, t, noise)
    assert xt.shape == x0.shape
    ab = s.alphas_cumprod[t].view(-1, 1, 1, 1)
    expected = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
    assert torch.allclose(xt, expected, atol=1e-6)


def test_q_sample_at_t0_is_almost_x0():
    s = make_schedule("cosine", T=1000)
    x0 = torch.ones(2, 3, 8, 8)
    noise = torch.randn(2, 3, 8, 8)
    xt = s.q_sample(x0, torch.zeros(2, dtype=torch.long), noise)
    assert (xt - x0).abs().max() < 0.2
