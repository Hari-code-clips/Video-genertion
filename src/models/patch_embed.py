"""Spacetime patch embedding + unpatchify + separate spatial/temporal pos-embeds.

PRD §3.2 & §3.7. Tokens are shaped `[B, T, N, D]` with `N = (H/p)*(W/p)`.
The input may carry frame-conditioning channels (`2C+1`, §3.7); only this
projection changes, the rest of the model is untouched.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(
        self,
        *,
        resolution: int,
        patch: int,
        in_channels: int,
        dim: int,
        frames: int,
    ) -> None:
        super().__init__()
        assert resolution % patch == 0, "resolution must be divisible by patch"
        self.resolution = resolution
        self.patch = patch
        self.in_channels = in_channels
        self.dim = dim
        self.grid = resolution // patch
        self.num_patches = self.grid * self.grid          # N
        self.patch_dim = in_channels * patch * patch

        self.proj = nn.Linear(self.patch_dim, dim)
        # separate learned positional embeddings (§3.2)
        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, self.num_patches, dim))
        self.temporal_pos = nn.Parameter(torch.zeros(1, frames, 1, dim))
        nn.init.normal_(self.spatial_pos, std=0.02)
        nn.init.normal_(self.temporal_pos, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """[B,T,Cin,H,W] -> [B,T,N,patch_dim]."""
        B, T, C, H, W = x.shape
        p, g = self.patch, self.grid
        x = x.reshape(B, T, C, g, p, g, p)
        x = x.permute(0, 1, 3, 5, 2, 4, 6)             # [B,T,g,g,C,p,p]
        x = x.reshape(B, T, g * g, C * p * p)          # [B,T,N,patch_dim]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B,T,Cin,H,W] -> tokens [B,T,N,D] with pos-embeds added."""
        tokens = self.proj(self.patchify(x))           # [B,T,N,D]
        T = tokens.shape[1]
        tokens = tokens + self.spatial_pos + self.temporal_pos[:, :T]
        return tokens

    def unpatchify(self, tokens: torch.Tensor, out_channels: int) -> torch.Tensor:
        """[B,T,N,out_channels*p*p] -> [B,T,out_channels,H,W]."""
        B, T, N, _ = tokens.shape
        p, g, C = self.patch, self.grid, out_channels
        x = tokens.reshape(B, T, g, g, C, p, p)
        x = x.permute(0, 1, 4, 2, 5, 3, 6)             # [B,T,C,g,p,g,p]
        x = x.reshape(B, T, C, g * p, g * p)           # [B,T,C,H,W]
        return x
