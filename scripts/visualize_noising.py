"""Phase 0 sanity: visualize a clip noised at increasing t (clean -> pure noise).

Saves a grid PNG to assets/ and (if imageio is present) a GIF of one clean clip.

    python scripts/visualize_noising.py --config config/tiny.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.moving_mnist import MovingMNIST, collate  # noqa: E402
from src.diffusion.schedule import NoiseSchedule  # noqa: E402
from src.utils.config import config_from_args, add_config_args  # noqa: E402


def to_img(x: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> [0,1] for display."""
    return ((x + 1) / 2).clamp(0, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--out", default="assets/noising.png")
    args = parser.parse_args()
    cfg = config_from_args(args)

    torch.manual_seed(cfg.seed)
    ds = MovingMNIST(
        frames=cfg.data.frames,
        canvas_size=cfg.data.canvas_size,
        digit_size=cfg.data.digit_size,
        margin=cfg.data.margin,
        seed=cfg.seed,
    )
    clip, label, caption = next(iter(ds))
    print(f"label={label} caption={caption!r} clip={tuple(clip.shape)} "
          f"range=[{clip.min():.2f},{clip.max():.2f}]")

    sched = NoiseSchedule(cfg.diffusion.timesteps, cfg.diffusion.cosine_s)
    T = cfg.diffusion.timesteps
    levels = [0, T // 8, T // 4, T // 2, 3 * T // 4, T - 1]

    # noise the first frame at each level; lay out rows=levels, cols=a few frames
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show_frames = min(cfg.data.frames, 6)
    fig, axes = plt.subplots(len(levels), show_frames, figsize=(show_frames * 1.2, len(levels) * 1.2))
    for r, t in enumerate(levels):
        xt, _ = sched.q_sample(clip[None], torch.tensor([t]))
        for c in range(show_frames):
            ax = axes[r, c]
            ax.imshow(to_img(xt[0, c, 0]).numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"t={t}", fontsize=8)
    fig.suptitle(f"q_sample noising — {caption}", fontsize=9)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
