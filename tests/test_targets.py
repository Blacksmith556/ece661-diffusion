import torch
import pytest

from diffusion.schedules import make_schedule
from diffusion.targets import make_target, to_x0_eps, TARGETS


def _setup(seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    s = make_schedule("cosine", T=1000)
    x0 = torch.randn(8, 3, 32, 32, generator=g, dtype=dtype)
    eps = torch.randn(8, 3, 32, 32, generator=g, dtype=dtype)
    t = torch.tensor([0, 1, 50, 200, 500, 800, 998, 999])
    xt = s.q_sample(x0, t, eps)
    ab = s.alphas_cumprod[t]
    return x0, eps, t, xt, ab


def test_targets_list():
    assert set(TARGETS) == {"eps", "x0", "v"}


def test_make_target_eps_and_x0_identity():
    x0, eps, t, xt, ab = _setup()
    assert torch.equal(make_target("eps", x0, eps, ab), eps)
    assert torch.equal(make_target("x0", x0, eps, ab), x0)


def test_make_target_v_definition():
    x0, eps, t, xt, ab = _setup()
    a = ab.sqrt().view(-1, 1, 1, 1)
    s = (1 - ab).sqrt().view(-1, 1, 1, 1)
    v = make_target("v", x0, eps, ab)
    assert torch.allclose(v, a * eps - s * x0, atol=1e-6)


@pytest.mark.parametrize("target", ["eps", "x0", "v"])
def test_round_trip_recovers_x0_and_eps(target):
    """Feeding the *true* target back through to_x0_eps must return (x0, eps) to 1e-5 (float64, all t)."""
    x0, eps, t, xt, ab = _setup()
    true_out = make_target(target, x0, eps, ab)
    x0_hat, eps_hat = to_x0_eps(target, true_out, xt, ab)
    assert x0_hat.dtype == torch.float64
    assert torch.allclose(x0_hat, x0, atol=1e-5), (x0_hat - x0).abs().max()
    assert torch.allclose(eps_hat, eps, atol=1e-5), (eps_hat - eps).abs().max()


@pytest.mark.parametrize("target", ["eps", "x0", "v"])
def test_round_trip_float32_moderate_t(target):
    """In float32 (what training uses) the round trip holds to 1e-4 away from the extreme ends,
    where dividing by alpha_t (eps-pred, t~T) or sigma_t (x0-pred, t~0) is ill-conditioned."""
    x0, eps, t, xt, ab = _setup(dtype=torch.float32)
    keep = (t >= 1) & (t <= 950)
    true_out = make_target(target, x0, eps, ab)
    x0_hat, eps_hat = to_x0_eps(target, true_out, xt, ab)
    assert torch.allclose(x0_hat[keep], x0[keep], atol=1e-4), (x0_hat[keep] - x0[keep]).abs().max()
    assert torch.allclose(eps_hat[keep], eps[keep], atol=1e-4), (eps_hat[keep] - eps[keep]).abs().max()


def test_v_round_trip_through_x0():
    """x0 -> v -> x0 and eps -> v -> eps chains."""
    x0, eps, t, xt, ab = _setup(1)
    v = make_target("v", x0, eps, ab)
    x0_hat, eps_hat = to_x0_eps("v", v, xt, ab)
    v_again = make_target("v", x0_hat, eps_hat, ab)
    assert torch.allclose(v_again, v, atol=1e-5)


def test_unknown_target_raises():
    x0, eps, t, xt, ab = _setup()
    with pytest.raises(ValueError):
        make_target("score", x0, eps, ab)
    with pytest.raises(ValueError):
        to_x0_eps("score", eps, xt, ab)
