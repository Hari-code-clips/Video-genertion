"""Sampling — image / class->video / text->video / image->video (PRD §3.7-3.8).

Exposes a reusable `VideoDiTSampler` (used by the Gradio demo) and a CLI:

    python src/sample.py --config config/tiny.yaml --ckpt runs/tiny/latest.pt \
        --mode text --prompt "a seven moving up" --out assets/sample.gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.diffusion.gaussian_diffusion import GaussianDiffusion, GuidanceWeights  # noqa: E402
from src.diffusion.schedule import NoiseSchedule  # noqa: E402
from src.models.video_dit import build_model  # noqa: E402
from src.utils.config import add_config_args, config_from_args  # noqa: E402
from src.utils.training import load_checkpoint, resolve_device  # noqa: E402
from src.utils.viz import save_clip_grid, save_gif, save_image_grid  # noqa: E402


class VideoDiTSampler:
    def __init__(self, cfg, ckpt_path: str | None = None, *, device=None, use_ema=True) -> None:
        self.cfg = cfg
        self.device = device or resolve_device(cfg.device)
        self.model = build_model(cfg).to(self.device).eval()
        if ckpt_path:
            self._load(ckpt_path, use_ema)
        self.diffusion = GaussianDiffusion(
            NoiseSchedule(cfg.diffusion.timesteps, cfg.diffusion.cosine_s),
            use_frame_cond=cfg.model.get("use_frame_cond", True),
        )
        self.text_enc = None
        if cfg.model.get("use_text", True):
            from src.models.text_encoder import FrozenT5Encoder
            self.text_enc = FrozenT5Encoder(
                cfg.model.text_encoder, cfg.data.max_caption_tokens, self.device
            )

    def _load(self, path, use_ema) -> None:
        import torch as _t
        ck = _t.load(path, map_location=self.device, weights_only=False)
        sd = ck["ema"] if (use_ema and ck.get("ema") is not None) else ck["model"]
        self.model.load_state_dict(sd)

    def _encode(self, prompt: str | None, batch: int):
        if self.text_enc is None or prompt is None:
            return None, None
        emb, _ = self.text_enc.encode([prompt] * batch)
        null, _ = self.text_enc.null_embedding(batch)
        return emb, null

    @torch.no_grad()
    def generate_video(
        self,
        *,
        digit: int | None = None,
        prompt: str | None = None,
        start_frame: torch.Tensor | None = None,   # [H,W] or [1,H,W] in [-1,1]
        w_class: float = 2.0,
        w_text: float = 4.0,
        w_frame: float = 2.0,
        steps: int | None = None,
        seed: int | None = None,
    ) -> torch.Tensor:
        d, m = self.cfg.data, self.cfg.model
        T, C, H = d.frames, d.channels, d.resolution
        shape = (1, T, C, H, H)
        gen = None if seed is None else torch.Generator(self.device).manual_seed(seed)

        labels = None
        gw = GuidanceWeights()
        if digit is not None:
            labels = torch.tensor([digit], device=self.device)
            gw.w_class = w_class
        text_emb, text_null = self._encode(prompt, 1)
        if text_emb is not None:
            gw.w_text = w_text

        cond_frames = given = None
        if start_frame is not None and m.get("use_frame_cond", True):
            sf = start_frame.to(self.device).float()
            if sf.ndim == 2:
                sf = sf[None]
            cond_frames = torch.zeros(shape, device=self.device)
            cond_frames[0, 0] = sf
            given = torch.zeros(1, T, dtype=torch.bool, device=self.device)
            given[0, 0] = True
            gw.w_frame = w_frame

        clip = self.diffusion.ddim_sample(
            self.model, shape, steps=steps or self.cfg.diffusion.sampler_steps,
            labels=labels, text_emb=text_emb, text_null=text_null,
            cond_frames=cond_frames, given=given, guidance=gw,
            device=self.device, generator=gen,
        )
        return clip[0].cpu()                       # [T,C,H,W]

    @torch.no_grad()
    def generate_image(self, digit: int | None = None, w_class: float = 2.0,
                       steps: int | None = None, seed: int | None = None) -> torch.Tensor:
        """Image generation = the T=1 case (PRD §3, Phase 1). Returns [C,H,W]."""
        clip = self.generate_video(digit=digit, w_class=w_class, steps=steps, seed=seed)
        return clip[0]                             # first (only meaningful) frame


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--mode", choices=["image", "class", "text", "i2v"], default="class")
    parser.add_argument("--digit", type=int, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--start-image", type=str, default=None, help="path to a grayscale start frame")
    parser.add_argument("--out", default="assets/sample.gif")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=1, help="number of samples (grid modes)")
    args = parser.parse_args()
    cfg = config_from_args(args)

    sampler = VideoDiTSampler(cfg, args.ckpt)

    start = None
    if args.start_image:
        import imageio.v2 as imageio
        import numpy as np
        img = imageio.imread(args.start_image)
        if img.ndim == 3:
            img = img.mean(-1)
        H = cfg.data.resolution
        import torch.nn.functional as F
        t = torch.from_numpy(np.asarray(img)).float()[None, None] / 255.0
        t = F.interpolate(t, size=(H, H), mode="bilinear", align_corners=False)
        start = t[0, 0] * 2 - 1

    if args.mode == "image":
        imgs = torch.stack([sampler.generate_image(digit=args.digit, seed=args.seed + i)
                            for i in range(args.n)])
        save_image_grid(imgs, args.out.replace(".gif", ".png"))
        print(f"saved {args.out.replace('.gif', '.png')}")
        return

    clip = sampler.generate_video(
        digit=args.digit if args.mode in ("class", "i2v") else None,
        prompt=args.prompt if args.mode in ("text", "i2v") else None,
        start_frame=start if args.mode == "i2v" else None,
        seed=args.seed,
    )
    save_gif(clip, args.out)
    save_clip_grid(clip[None], args.out.replace(".gif", ".png"))
    print(f"saved {args.out} (+ .png grid)")


if __name__ == "__main__":
    main()
