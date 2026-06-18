"""Cosine noise schedule + forward process (PRD §4).

Implements the Nichol & Dhariwal cosine schedule and `q_sample` (forward
noising). Kept model-agnostic so it can be unit-tested on its own in Phase 0.

    x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps,   eps ~ N(0, I)
    abar_t = f(t)/f(0),  f(t) = cos((t/T + s)/(1+s) * pi/2)^2,  s = 0.008
"""

from __future__ import annotations

import math

import torch


def cosine_alpha_bar(timesteps: int = 1000, s: float = 0.008) -> torch.Tensor:
    """Return `alpha_bar` (cumulative product of alphas) of shape [timesteps]."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / timesteps + s) / (1 + s)) * (math.pi / 2)) ** 2
    alpha_bar = f / f[0]
    # betas from the abar ratios, clipped for numerical stability (N&D appendix)
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    betas = betas.clamp(max=0.999)
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0).to(torch.float32)


class NoiseSchedule:
    """Holds precomputed schedule tensors and the forward `q_sample`."""

    def __init__(self, timesteps: int = 1000, s: float = 0.008) -> None:
        self.timesteps = timesteps
        self.alpha_bar = cosine_alpha_bar(timesteps, s)          # [T]
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)

    def to(self, device) -> "NoiseSchedule":
        self.alpha_bar = self.alpha_bar.to(device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(device)
        self.sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar.to(device)
        return self

    def _gather(self, vec: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
        """Index `vec` by per-sample `t` and reshape to broadcast over a clip."""
        out = vec.to(t.device)[t]
        return out.view(-1, *([1] * (ndim - 1)))

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward-noise `x0` to timestep `t`. Returns `(x_t, noise)`.

        `x0`: [B, ...]; `t`: [B] long in [0, timesteps). One shared `t` per clip
        (noise applied identically across frames in `t`), per PRD §4.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sa = self._gather(self.sqrt_alpha_bar, t, x0.ndim)
        soma = self._gather(self.sqrt_one_minus_alpha_bar, t, x0.ndim)
        return sa * x0 + soma * noise, noise

    def sample_timesteps(self, batch: int, device=None, generator=None) -> torch.Tensor:
        return torch.randint(
            0, self.timesteps, (batch,), device=device, generator=generator
        )
