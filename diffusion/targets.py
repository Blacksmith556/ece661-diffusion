"""Prediction targets (eps / x0 / v) and the single place that converts a model output
back into (x0_hat, eps_hat). The shared DDIM sampler only ever consumes (x0_hat, eps_hat).

Notation (alpha_t = sqrt(abar_t), sigma_t = sqrt(1-abar_t)):
    x_t   = alpha_t x0 + sigma_t eps
    v     = alpha_t eps - sigma_t x0
    eps-pred:  x0_hat  = (x_t - sigma_t eps_hat) / alpha_t
    x0-pred:   eps_hat = (x_t - alpha_t x0_hat) / sigma_t
    v-pred:    x0_hat  = alpha_t x_t - sigma_t v_hat ;  eps_hat = sigma_t x_t + alpha_t v_hat
"""
import torch

TARGETS = ("eps", "x0", "v")


def _coeffs(alphas_cumprod_t: torch.Tensor, like: torch.Tensor):
    ab = alphas_cumprod_t.to(like.dtype).view(-1, *([1] * (like.dim() - 1)))
    return ab.sqrt(), (1 - ab).sqrt()


def make_target(target: str, x0: torch.Tensor, eps: torch.Tensor, alphas_cumprod_t: torch.Tensor) -> torch.Tensor:
    """Regression target for the network given clean x0, noise eps and per-sample abar_t."""
    if target == "eps":
        return eps
    if target == "x0":
        return x0
    if target == "v":
        a, s = _coeffs(alphas_cumprod_t, x0)
        return a * eps - s * x0
    raise ValueError(f"unknown target {target!r}; use one of {TARGETS}")


def to_x0_eps(target: str, out: torch.Tensor, x_t: torch.Tensor, alphas_cumprod_t: torch.Tensor):
    """Convert network output `out` (interpreted as `target`) into (x0_hat, eps_hat)."""
    a, s = _coeffs(alphas_cumprod_t, x_t)
    if target == "eps":
        eps_hat = out
        x0_hat = (x_t - s * eps_hat) / a
    elif target == "x0":
        x0_hat = out
        eps_hat = (x_t - a * x0_hat) / s
    elif target == "v":
        x0_hat = a * x_t - s * out
        eps_hat = s * x_t + a * out
    else:
        raise ValueError(f"unknown target {target!r}; use one of {TARGETS}")
    return x0_hat, eps_hat
