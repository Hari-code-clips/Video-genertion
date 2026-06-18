"""Timestep + class embeddings for adaLN-Zero conditioning (PRD §3.4).

`cond = t_emb (+ class_emb)`. The class embedding has an extra **null token**
at index `num_classes` for classifier-free guidance (class -> null).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Standard sinusoidal embedding of integer timesteps. `t`: [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:  # pad odd dims
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, hidden: int | None = None) -> None:
        super().__init__()
        hidden = hidden or dim
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(sinusoidal_timestep_embedding(t, self.dim))


class ClassEmbedder(nn.Module):
    """Class embedding with a trailing null token at index `num_classes`."""

    def __init__(self, num_classes: int, dim: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.null_index = num_classes
        self.embed = nn.Embedding(num_classes + 1, dim)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.embed(labels)

    def null_labels(self, batch: int, device) -> torch.Tensor:
        return torch.full((batch,), self.null_index, dtype=torch.long, device=device)
