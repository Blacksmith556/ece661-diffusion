"""Noise schedules for DDPM/DDIM: linear and cosine betas, alpha_bar, q_sample.

All math is kept as plain tensors so it runs unchanged on CPU, CUDA and TPU/XLA.
"""
import math
from dataclasses import dataclass

import torch


def linear_betas(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Ho et al. 2020 linear schedule."""
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)


def cosine_betas(T: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Nichol & Dhariwal 2021 cosine schedule.

    alpha_bar(t) = f(t)/f(0), f(t) = cos^2(((t/T)+s)/(1+s) * pi/2); betas are derived from
    consecutive alpha_bar ratios and clipped at max_beta to avoid singularities near t=T.
    """
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=max_beta)


def _extract(a: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Gather per-sample coefficients a[t] and reshape/cast to broadcast against `like`."""
    out = a.to(t.device)[t].to(like.dtype)
    return out.view(-1, *([1] * (like.dim() - 1)))


@dataclass
class Schedule:
    name: str
    betas: torch.Tensor            # [T]
    alphas: torch.Tensor           # [T]  = 1 - betas
    alphas_cumprod: torch.Tensor   # [T]  = prod alphas
    T: int

    @property
    def sqrt_alphas_cumprod(self):
        return self.alphas_cumprod.sqrt()

    @property
    def sqrt_one_minus_alphas_cumprod(self):
        return (1 - self.alphas_cumprod).sqrt()

    def alpha_sigma(self, t: torch.Tensor, like: torch.Tensor):
        """Return (alpha_t, sigma_t) = (sqrt(abar_t), sqrt(1-abar_t)) broadcastable to `like`."""
        ab = _extract(self.alphas_cumprod, t, like)
        return ab.sqrt(), (1 - ab).sqrt()

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward process: x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) noise."""
        a, s = self.alpha_sigma(t, x0)
        return a * x0 + s * noise

    def to(self, device):
        return Schedule(self.name, self.betas.to(device), self.alphas.to(device),
                        self.alphas_cumprod.to(device), self.T)


def make_schedule(name: str, T: int = 1000) -> Schedule:
    if name == "linear":
        betas = linear_betas(T)
    elif name == "cosine":
        betas = cosine_betas(T)
    else:
        raise ValueError(f"unknown schedule {name!r}; use 'linear' or 'cosine'")
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return Schedule(name, betas.float(), alphas.float(), alphas_cumprod.float(), T)
