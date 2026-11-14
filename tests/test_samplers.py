import torch
import pytest

from diffusion.schedules import make_schedule
from diffusion.targets import make_target
from diffusion.samplers import ddim_sample, ddpm_sample, ddim_timesteps, cfg_wrap


class Oracle(torch.nn.Module):
    """Knows the clean image: returns the exact target for the given x_t. The DDIM (eta=0)
    trajectory from any x_T must then land exactly on x0 regardless of step count."""

    def __init__(self, x0, sched, target):
        super().__init__()
        self.x0, self.s, self.target = x0, sched, target

    def forward(self, xt, t, y=None):
        ab = self.s.alphas_cumprod[t]
        a = ab.sqrt().view(-1, 1, 1, 1); sg = (1 - ab).sqrt().view(-1, 1, 1, 1)
        eps = (xt - a * self.x0) / sg
        return make_target(self.target, self.x0, eps, ab)


def test_ddim_timesteps_cover_range():
    for k in (10, 20, 50, 100, 1000):
        ts = ddim_timesteps(1000, k)
        assert len(ts) == k
        assert ts[0] == 999 and ts[-1] >= 0 and all(a > b for a, b in zip(ts, ts[1:]))


@pytest.mark.parametrize("target", ["eps", "x0", "v"])
@pytest.mark.parametrize("steps", [10, 100])
def test_ddim_oracle_recovers_x0_for_every_target(target, steps):
    g = torch.Generator().manual_seed(0)
    x0 = (torch.rand(2, 3, 8, 8, generator=g) * 1.6 - 0.8).double()
    s = make_schedule("cosine")
    s = type(s)(s.name, s.betas.double(), s.alphas.double(), s.alphas_cumprod.double(), s.T)
    model = Oracle(x0, s, target)
    xT = torch.randn(2, 3, 8, 8, generator=g).double()
    out = ddim_sample(model, s, target, xT, steps=steps, eta=0.0, clip_x0=False)
    assert out.shape == x0.shape
    assert torch.allclose(out, x0, atol=1e-4), (out - x0).abs().max()


def test_ddim_clips_x0_hat():
    g = torch.Generator().manual_seed(0)
    x0 = torch.full((1, 3, 8, 8), 3.0)   # out of range on purpose
    s = make_schedule("linear")
    model = Oracle(x0, s, "x0")
    out = ddim_sample(model, s, "x0", torch.randn(1, 3, 8, 8, generator=g), steps=20, clip_x0=True)
    assert out.max() <= 1.0 + 1e-6


def test_ddpm_oracle_lands_near_x0():
    g = torch.Generator().manual_seed(0)
    x0 = torch.rand(2, 3, 8, 8, generator=g) * 1.6 - 0.8
    s = make_schedule("linear")
    model = Oracle(x0, s, "eps")
    out = ddpm_sample(model, s, "eps", torch.randn(2, 3, 8, 8, generator=g), generator=g)
    assert out.shape == x0.shape
    # ancestral noise is injected every step but the oracle keeps pulling back to x0
    assert (out - x0).abs().mean() < 0.05


def test_ddim_is_deterministic_given_noise():
    g = torch.Generator().manual_seed(0)
    x0 = torch.rand(1, 3, 8, 8, generator=g) * 2 - 1
    s = make_schedule("cosine")
    model = Oracle(x0, s, "v")
    xT = torch.randn(1, 3, 8, 8, generator=g)
    a = ddim_sample(model, s, "v", xT.clone(), steps=10)
    b = ddim_sample(model, s, "v", xT.clone(), steps=10)
    assert torch.equal(a, b)


def test_cfg_wrap_constant_scale_formula():
    class M(torch.nn.Module):
        null_class = 10
        def forward(self, xt, t, y=None):
            # output depends on label so cond != uncond
            return xt * 0 + y.float().view(-1, 1, 1, 1)
    m = M()
    xt = torch.zeros(2, 3, 4, 4); t = torch.tensor([5, 5]); y = torch.tensor([2, 4])
    w = 3.0
    out = cfg_wrap(m, w)(xt, t, y)
    uncond = torch.full_like(xt, 10.0)
    cond = y.float().view(-1, 1, 1, 1).expand_as(xt)
    assert torch.allclose(out, uncond + (1 + w) * (cond - uncond))  # w=0 -> plain conditional
    assert torch.allclose(cfg_wrap(m, 0.0)(xt, t, y), cond)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_samplers_run_with_schedule_on_gpu():
    """Regression: schedule moved to GPU + CPU-created constants must not mix devices."""
    g = torch.Generator().manual_seed(0)
    x0 = (torch.rand(1, 3, 8, 8, generator=g) * 2 - 1).cuda()
    s = make_schedule("linear").to("cuda")
    model = Oracle(x0, s, "eps")
    xT = torch.randn(1, 3, 8, 8, generator=g).cuda()
    a = ddim_sample(model, s, "eps", xT.clone(), steps=10)
    b = ddpm_sample(model, s, "eps", xT.clone(), generator=g)
    assert a.device.type == "cuda" and b.device.type == "cuda"
    assert torch.allclose(a, x0, atol=1e-3)


# --- timestep spacing ablation (sampling-only): linspace (default), trailing, and a lower start timestep ---

def test_ddim_timesteps_linspace_includes_both_endpoints():
    assert ddim_timesteps(1000, 10) == [999, 888, 777, 666, 555, 444, 333, 222, 111, 0]
    assert ddim_timesteps(1000, 10, spacing="linspace") == ddim_timesteps(1000, 10)


def test_ddim_timesteps_trailing_never_visits_t0():
    # Lin et al. 2024 "trailing": round(arange(T, 0, -T/steps)) - 1
    assert ddim_timesteps(1000, 10, spacing="trailing") == [999, 899, 799, 699, 599, 499, 399, 299, 199, 99]
    assert ddim_timesteps(1000, 20, spacing="trailing")[-1] == 49


def test_ddim_timesteps_t_start_lowers_first_timestep():
    ts = ddim_timesteps(1000, 10, t_start=980)
    assert ts[0] == 980 and ts[-1] == 0 and len(ts) == 10
    assert ts == [round(v) for v in torch.linspace(980, 0, 10).tolist()]


def test_ddim_timesteps_rejects_unknown_spacing():
    with pytest.raises(ValueError):
        ddim_timesteps(1000, 10, spacing="leading")


class Recorder(torch.nn.Module):
    """Returns zeros (eps target) and records the timesteps it was called with."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, xt, t, y=None):
        self.calls.append(int(t[0]))
        return torch.zeros_like(xt)


def test_ddim_sample_uses_requested_spacing_and_start():
    s = make_schedule("cosine")
    xT = torch.randn(1, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    m = Recorder(); ddim_sample(m, s, "eps", xT, steps=10, spacing="trailing")
    assert m.calls == ddim_timesteps(1000, 10, spacing="trailing")
    m = Recorder(); ddim_sample(m, s, "eps", xT, steps=10, t_start=980)
    assert m.calls[0] == 980 and m.calls[-1] == 0
