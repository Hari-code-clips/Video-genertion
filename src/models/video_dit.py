"""VideoDiT — the full model: embeds -> L DiT blocks -> eps head (PRD §3).

One architecture for image / class->video / text->video / image->video. Feature
switches (`use_temporal`, `use_text`, `use_frame_cond`) gate the temporal axis,
text cross-attention, and the `2C+1` frame-conditioning channels — these double
as the PRD's ablation knobs (§8 Phase 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .dit_block import DiTBlock, modulate
from .embeddings import ClassEmbedder, TimestepEmbedder
from .patch_embed import PatchEmbed


@dataclass
class VideoDiTConfig:
    resolution: int = 32
    frames: int = 8
    channels: int = 1            # C
    patch: int = 4               # p
    width: int = 128             # D
    depth: int = 6               # L
    n_heads: int = 4
    mlp_ratio: int = 4
    num_classes: int = 10
    text_dim: int = 512          # t5-small encoder hidden size
    use_temporal: bool = True
    use_text: bool = True
    use_frame_cond: bool = True

    @property
    def in_channels(self) -> int:
        # 2C+1 with frame conditioning (noised clip + clean frames + mask); else C.
        return 2 * self.channels + 1 if self.use_frame_cond else self.channels


class FinalLayer(nn.Module):
    """adaLN-modulated LayerNorm -> linear to patch pixels (zero-init)."""

    def __init__(self, dim: int, patch_dim_out: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, patch_dim_out)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.ada[-1].weight); nn.init.zeros_(self.ada[-1].bias)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.ada(cond).chunk(2, dim=-1)
        return self.linear(modulate(self.norm(x), shift, scale))


class VideoDiT(nn.Module):
    def __init__(self, cfg: VideoDiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(
            resolution=cfg.resolution, patch=cfg.patch,
            in_channels=cfg.in_channels, dim=cfg.width, frames=cfg.frames,
        )
        self.t_embed = TimestepEmbedder(cfg.width)
        self.c_embed = ClassEmbedder(cfg.num_classes, cfg.width)
        if cfg.use_text:
            self.text_proj = nn.Linear(cfg.text_dim, cfg.width)
        self.blocks = nn.ModuleList([
            DiTBlock(cfg.width, cfg.n_heads, mlp_ratio=cfg.mlp_ratio,
                     use_temporal=cfg.use_temporal, use_text=cfg.use_text)
            for _ in range(cfg.depth)
        ])
        self.final = FinalLayer(cfg.width, cfg.channels * cfg.patch * cfg.patch)

    @property
    def null_class(self) -> int:
        return self.c_embed.null_index

    def forward(
        self,
        x: torch.Tensor,                       # [B,T,Cin,H,W] (Cin = in_channels)
        t: torch.Tensor,                       # [B]
        labels: torch.Tensor | None = None,    # [B] (defaults to null token)
        text_emb: torch.Tensor | None = None,  # [B,L,text_dim] frozen encoder output
    ) -> torch.Tensor:
        B = x.shape[0]
        if labels is None:
            labels = self.c_embed.null_labels(B, x.device)
        cond = self.t_embed(t) + self.c_embed(labels)        # [B,D]

        text_ctx = None
        if self.cfg.use_text and text_emb is not None:
            text_ctx = self.text_proj(text_emb)              # [B,L,D]

        tokens = self.patch_embed(x)                         # [B,T,N,D]
        for block in self.blocks:
            tokens = block(tokens, cond, text_ctx)
        tokens = self.final(tokens, cond)                    # [B,T,N,C*p*p]
        return self.patch_embed.unpatchify(tokens, self.cfg.channels)  # [B,T,C,H,W]


def build_model(cfg) -> VideoDiT:
    """Build a VideoDiT from a loaded Config (config/*.yaml)."""
    m = cfg.model
    d = cfg.data
    return VideoDiT(VideoDiTConfig(
        resolution=d.resolution, frames=d.frames, channels=d.channels,
        patch=m.patch, width=m.width, depth=m.depth, n_heads=m.n_heads,
        mlp_ratio=m.mlp_ratio, num_classes=d.num_classes,
        use_temporal=m.get("use_temporal", True),
        use_text=m.get("use_text", True),
        use_frame_cond=m.get("use_frame_cond", True),
    ))
