"""Visualization helpers: clips -> GIF, sample grids -> PNG."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1,1] tensor -> [0,255] uint8 numpy."""
    x = ((x.detach().cpu().float() + 1) / 2).clamp(0, 1)
    return (x.numpy() * 255).astype(np.uint8)


def save_gif(clip: torch.Tensor, path, fps: int = 8, upscale: int = 4) -> None:
    """clip [T,1,H,W] in [-1,1] -> animated GIF."""
    import imageio.v2 as imageio

    frames = to_uint8(clip)[:, 0]                     # [T,H,W]
    if upscale > 1:
        frames = frames.repeat(upscale, axis=1).repeat(upscale, axis=2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, list(frames), fps=fps, loop=0)


def save_clip_grid(clips: torch.Tensor, path, labels=None, max_frames: int = 8) -> None:
    """clips [B,T,1,H,W] -> a grid PNG, one row per clip, columns = frames."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B, T = clips.shape[0], min(clips.shape[1], max_frames)
    fig, axes = plt.subplots(B, T, figsize=(T * 1.1, B * 1.1), squeeze=False)
    imgs = to_uint8(clips)
    for r in range(B):
        for c in range(T):
            ax = axes[r][c]
            ax.imshow(imgs[r, c, 0], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0 and labels is not None:
                ax.set_ylabel(str(labels[r]), fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_image_grid(images: torch.Tensor, path, ncol: int = 10) -> None:
    """images [B,1,H,W] -> grid PNG (for image-generation samples)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B = images.shape[0]
    nrow = (B + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.0, nrow * 1.0), squeeze=False)
    imgs = to_uint8(images)
    for i in range(nrow * ncol):
        ax = axes[i // ncol][i % ncol]
        ax.set_xticks([]); ax.set_yticks([])
        if i < B:
            ax.imshow(imgs[i, 0], cmap="gray", vmin=0, vmax=255)
        else:
            ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
