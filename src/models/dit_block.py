"""DiT block: factorized spacetime self-attn + text cross-attn + adaLN-Zero + MLP.

PRD §3.3 / §3.4. Per block, in order: spatial self-attn -> temporal self-attn ->
text cross-attn -> MLP. Each sub-layer is adaLN-modulated and gated; gates and the
final conditioning-MLP layer are zero-init so every block (incl. cross-attn)
starts as the identity. Temporal and text sub-layers are config-gated to support
the PRD's spatial-only / adaLN-class vs cross-attn ablations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sdpa(q, k, v, n_heads):
    """Multi-head scaled-dot-product attention. q,k,v: [B, L, D] -> [B, Lq, D]."""
    B, Lq, D = q.shape
    Lk = k.shape[1]
    h, hd = n_heads, D // n_heads
    q = q.view(B, Lq, h, hd).transpose(1, 2)
    k = k.view(B, Lk, h, hd).transpose(1, 2)
    v = v.view(B, Lk, h, hd).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(B, Lq, D)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.proj(_sdpa(q, k, v, self.n_heads))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k, v = self.kv(ctx).chunk(2, dim=-1)
        return self.proj(_sdpa(q, k, v, self.n_heads))


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: int = 4) -> None:
        super().__init__()
        hidden = dim * ratio
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """LN(x)*(1+scale)+shift. x:[B,T,N,D]; shift/scale:[B,D]."""
    return x * (1 + scale[:, None, None]) + shift[:, None, None]


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        *,
        mlp_ratio: int = 4,
        use_temporal: bool = True,
        use_text: bool = True,
    ) -> None:
        super().__init__()
        self.use_temporal = use_temporal
        self.use_text = use_text

        self.norm_s = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.spatial = SelfAttention(dim, n_heads)
        if use_temporal:
            self.norm_t = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.temporal = SelfAttention(dim, n_heads)
        if use_text:
            self.norm_x = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.cross = CrossAttention(dim, n_heads)
        self.norm_m = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = MLP(dim, mlp_ratio)

        # adaLN-Zero modulation: produces (shift, scale, gate) per active sub-layer.
        self.n_mods = 1 + int(use_temporal) + int(use_text) + 1  # spatial[, temp][, text], mlp
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, self.n_mods * 3 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,                      # [B,T,N,D]
        cond: torch.Tensor,                   # [B,D]
        text_ctx: torch.Tensor | None = None, # [B,L,D]
    ) -> torch.Tensor:
        B, T, N, D = x.shape
        mods = self.ada(cond).chunk(self.n_mods * 3, dim=-1)
        it = iter(mods)

        def take():
            return next(it), next(it), next(it)  # shift, scale, gate

        # 1. spatial self-attention over N tokens within each frame
        sh, sc, g = take()
        h = modulate(self.norm_s(x), sh, sc)
        h = self.spatial(h.reshape(B * T, N, D)).reshape(B, T, N, D)
        x = x + g[:, None, None] * h

        # 2. temporal self-attention over T tokens at each spatial location
        if self.use_temporal:
            sh, sc, g = take()
            h = modulate(self.norm_t(x), sh, sc)              # [B,T,N,D]
            h = h.permute(0, 2, 1, 3).reshape(B * N, T, D)    # [B*N,T,D]
            h = self.temporal(h)
            h = h.reshape(B, N, T, D).permute(0, 2, 1, 3)     # [B,T,N,D]
            x = x + g[:, None, None] * h

        # 3. text cross-attention (queries = patch tokens). Identity when no text.
        if self.use_text:
            sh, sc, g = take()
            if text_ctx is not None:
                h = modulate(self.norm_x(x), sh, sc).reshape(B, T * N, D)
                h = self.cross(h, text_ctx).reshape(B, T, N, D)
                x = x + g[:, None, None] * h

        # 4. MLP
        sh, sc, g = take()
        h = self.mlp(modulate(self.norm_m(x), sh, sc))
        x = x + g[:, None, None] * h
        return x
