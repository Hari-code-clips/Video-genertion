"""Generate showcase deliverables into assets/ from the trained checkpoint:
animated text->video GIFs, a class->video grid, and an image->video example.

    python scripts/finalize_assets.py --ckpt runs/tiny/latest.pt --config config/tiny.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.moving_mnist import MovingMNIST, collate
from src.diffusion.gaussian_diffusion import GaussianDiffusion, GuidanceWeights
from src.diffusion.schedule import NoiseSchedule
from src.models.video_dit import build_model
from src.models.text_encoder import FrozenT5Encoder
from src.utils.config import load_config
from src.utils.viz import save_clip_grid, save_gif, to_uint8


def grid_gif(clips, path, ncol, fps=8, upscale=4):
    """Animated GIF: tile [B,T,1,H,W] into a per-frame grid."""
    import imageio.v2 as imageio
    B, T, _, H, W = clips.shape
    nrow = (B + ncol - 1) // ncol
    imgs = to_uint8(clips)[:, :, 0]                      # [B,T,H,W]
    frames = []
    for t in range(T):
        canvas = np.zeros((nrow * H, ncol * W), np.uint8)
        for b in range(B):
            r, c = divmod(b, ncol)
            canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = imgs[b, t]
        frames.append(canvas.repeat(upscale, 0).repeat(upscale, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/tiny.yaml")
    ap.add_argument("--ckpt", default="runs/tiny/latest.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--w-text", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()

    cfg = load_config(args.config, [f"device={args.device}"])
    dev = args.device
    m = build_model(cfg).to(dev).eval()
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    m.load_state_dict(ck["ema"]); print("loaded EMA @ step", ck["step"])
    diff = GaussianDiffusion(NoiseSchedule(cfg.diffusion.timesteps, cfg.diffusion.cosine_s),
                             use_frame_cond=cfg.model.use_frame_cond)
    enc = FrozenT5Encoder(cfg.model.text_encoder, cfg.data.max_caption_tokens, dev)
    d = cfg.data

    # 1. text->video showcase grid (one prompt per digit)
    from src.data.moving_mnist import DIGIT_WORDS, DIRECTION_WORDS
    prompts = [f"a {DIGIT_WORDS[i]} moving {DIRECTION_WORDS[(i * 3) % 8]}" for i in range(10)]
    emb, _ = enc.encode(prompts); null, _ = enc.null_embedding(10)
    shape = (10, d.frames, d.channels, d.resolution, d.resolution)
    clips = diff.ddim_sample(m, shape, steps=args.steps, text_emb=emb, text_null=null,
                             guidance=GuidanceWeights(w_text=args.w_text), device=dev,
                             generator=torch.Generator(dev).manual_seed(0))
    save_clip_grid(clips, "assets/text2video_grid.png", labels=prompts)
    grid_gif(clips, "assets/text2video_grid.gif", ncol=5)
    for i in (1, 4, 7):
        save_gif(clips[i], f"assets/text2video_{DIGIT_WORDS[i]}.gif")
    print("text->video assets saved")

    # 2. image->video: give a real digit as frame 0, animate it
    ds = MovingMNIST(frames=d.frames, canvas_size=d.canvas_size, digit_size=d.digit_size, seed=5)
    it = iter(ds); cl, lb, cap = collate([next(it) for _ in range(4)])
    cond = torch.zeros(4, *shape[1:]); cond[:, 0] = cl[:, 0]
    given = torch.zeros(4, d.frames, dtype=torch.bool); given[:, 0] = True
    i2v = diff.ddim_sample(m, (4, *shape[1:]), steps=args.steps, labels=lb.to(dev),
                           cond_frames=cond.to(dev), given=given.to(dev),
                           guidance=GuidanceWeights(w_class=1.5, w_frame=1.5), device=dev,
                           generator=torch.Generator(dev).manual_seed(0))
    grid_gif(i2v, "assets/image2video.gif", ncol=4)
    save_clip_grid(i2v, "assets/image2video.png", labels=lb.tolist())
    print("image->video assets saved")
    print("done -> assets/")


if __name__ == "__main__":
    main()
