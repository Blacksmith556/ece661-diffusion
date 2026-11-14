"""Samplers shared by every model.

Every model output is first converted to (x0_hat, eps_hat) via targets.to_x0_eps; x0_hat is
clipped to [-1, 1] (equally for all targets) and eps_hat re-derived from the clipped x0_hat.
Only then does the DDPM / DDIM update run, so the update rule is identical across targets.
"""
import torch

from .targets import to_x0_eps


def ddim_timesteps(T: int, steps: int, spacing: str = "linspace", t_start: int = None):
    """`steps` descending integer timesteps.
    spacing="linspace" (default, used for every study result): round(linspace(t_start, 0, steps)) with t_start = T-1,
        so both endpoints t=T-1 and t=0 are always visited.
    spacing="trailing" (Lin et al. 2024): round(arange(T, 0, -T/steps)) - 1, e.g. 999, 899, ..., 99 for 10 steps;
        t=0 is never visited (t_start must be None).
    t_start lowers the first timestep of the linspace rule (sampling-only ablation, e.g. 980 instead of 999)."""
    if spacing == "linspace":
        first = T - 1 if t_start is None else int(t_start)
        ts = torch.linspace(first, 0, steps).round().long().tolist()
    elif spacing == "trailing":
        if t_start is not None:
            raise ValueError("t_start only applies to spacing='linspace'")
        ts = (torch.arange(T, 0, -T / steps).round().long() - 1).tolist()[:steps]
    else:
        raise ValueError(f"unknown spacing {spacing!r}; use 'linspace' or 'trailing'")
    assert len(set(ts)) == steps, "steps must be <= T"
    return ts


def _bc(v, like):
    return torch.as_tensor(v, dtype=like.dtype, device=like.device).view(-1, *([1] * (like.dim() - 1)))


@torch.no_grad()
def predict_x0_eps(model, sched, target, xt, t, y=None, clip_x0=True):
    out = model(xt, t, y) if y is not None else model(xt, t)
    ab = sched.alphas_cumprod.to(xt.device)[t]
    x0_hat, eps_hat = to_x0_eps(target, out, xt, ab)
    if clip_x0:
        x0_hat = x0_hat.clamp(-1.0, 1.0)
        a, s = _bc(ab, xt).sqrt(), (1 - _bc(ab, xt)).sqrt()
        eps_hat = (xt - a * x0_hat) / s
    return x0_hat, eps_hat


@torch.no_grad()
def ddim_sample(model, sched, target, xT, steps=50, eta=0.0, clip_x0=True, y=None, generator=None,
                return_trajectory=False, spacing="linspace", t_start=None):
    """DDIM (Song et al. 2021) with `steps` evenly spaced timesteps; eta=0 is deterministic.
    spacing / t_start select the timestep grid (see ddim_timesteps); the defaults are what every study result uses."""
    x = xT
    B = x.shape[0]
    ab_all = sched.alphas_cumprod.to(device=x.device, dtype=x.dtype)
    one = torch.ones((), dtype=x.dtype, device=x.device)
    ts = ddim_timesteps(sched.T, steps, spacing, t_start)
    traj = []
    for i, t in enumerate(ts):
        tt = torch.full((B,), t, dtype=torch.long, device=x.device)
        x0_hat, eps_hat = predict_x0_eps(model, sched, target, x, tt, y, clip_x0)
        ab_t = ab_all[t]
        ab_prev = ab_all[ts[i + 1]] if i + 1 < len(ts) else one
        sigma = eta * ((1 - ab_prev) / (1 - ab_t)).sqrt() * (1 - ab_t / ab_prev).sqrt()
        dir_coef = (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt()
        x = ab_prev.sqrt() * x0_hat + dir_coef * eps_hat
        if eta > 0 and i + 1 < len(ts):
            noise = torch.randn(x.shape, generator=generator, dtype=x.dtype).to(x.device)
            x = x + sigma * noise
        if return_trajectory:
            traj.append(x)
    return (x, traj) if return_trajectory else x


@torch.no_grad()
def ddpm_sample(model, sched, target, xT, clip_x0=True, y=None, generator=None):
    """Ancestral DDPM sampler over all T steps with the posterior variance (beta_tilde)."""
    x = xT
    B = x.shape[0]
    ab = sched.alphas_cumprod.to(device=x.device, dtype=x.dtype)
    betas = sched.betas.to(device=x.device, dtype=x.dtype)
    alphas = sched.alphas.to(device=x.device, dtype=x.dtype)
    ab_prev_all = torch.cat([torch.ones(1, dtype=x.dtype, device=x.device), ab[:-1]])
    for t in range(sched.T - 1, -1, -1):
        tt = torch.full((B,), t, dtype=torch.long, device=x.device)
        x0_hat, _ = predict_x0_eps(model, sched, target, x, tt, y, clip_x0)
        ab_t, ab_prev, beta_t, alpha_t = ab[t], ab_prev_all[t], betas[t], alphas[t]
        coef_x0 = beta_t * ab_prev.sqrt() / (1 - ab_t)
        coef_xt = (1 - ab_prev) * alpha_t.sqrt() / (1 - ab_t)
        mean = coef_x0 * x0_hat + coef_xt * x
        if t > 0:
            var = beta_t * (1 - ab_prev) / (1 - ab_t)
            noise = torch.randn(x.shape, generator=generator, dtype=x.dtype).to(x.device)
            x = mean + var.sqrt() * noise
        else:
            x = mean
    return x


def cfg_wrap(model, scale: float):
    """Classifier-free guidance with a scale that is CONSTANT across timesteps:
        out = uncond + (1 + scale) * (cond - uncond)   (scale=0 -> plain conditional model)
    Conditional and unconditional passes are batched together."""
    null = model.null_class

    def f(xt, t, y):
        y_null = torch.full_like(y, null)
        out = model(torch.cat([xt, xt]), torch.cat([t, t]), torch.cat([y, y_null]))
        cond, uncond = out.chunk(2)
        return uncond + (1.0 + scale) * (cond - uncond)
    return f
