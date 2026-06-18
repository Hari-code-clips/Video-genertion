"""Training loop — AMP, EMA, warmup, checkpoint/resume (PRD §4, §10).

    python src/train.py --config config/tiny.yaml
    python src/train.py --config config/small.yaml --set train.steps=300000

Resumes automatically from <out_dir>/latest.pt if present (Kaggle-friendly).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.moving_mnist import MovingMNIST, all_captions, collate  # noqa: E402
from src.diffusion.gaussian_diffusion import GaussianDiffusion, GuidanceWeights  # noqa: E402
from src.diffusion.schedule import NoiseSchedule  # noqa: E402
from src.models.video_dit import build_model  # noqa: E402
from src.utils.config import add_config_args, config_from_args  # noqa: E402
from src.utils.viz import save_clip_grid, save_gif  # noqa: E402
from src.utils.training import (  # noqa: E402
    EMA, amp_dtype, latest_checkpoint, load_checkpoint, resolve_device,
    save_checkpoint, warmup_lr,
)


def build_text_encoder(cfg, device):
    if not cfg.model.get("use_text", True):
        return None
    from src.models.text_encoder import FrozenT5Encoder

    enc = FrozenT5Encoder(cfg.model.text_encoder, cfg.data.max_caption_tokens, device)
    enc.precompute(all_captions())   # cache the closed caption set once
    return enc


@torch.no_grad()
def sample_preview(model, diffusion, cfg, device, step, out_dir, text_enc=None) -> None:
    """Sample grid from the live model, saved to disk. Uses text->video when the
    text encoder is present (the mode the model trains on most), else class->video."""
    model.eval()
    d = cfg.data
    if text_enc is not None:
        from src.data.moving_mnist import DIRECTION_WORDS, DIGIT_WORDS
        prompts = [f"a {DIGIT_WORDS[i]} moving {DIRECTION_WORDS[(i * 3) % 8]}" for i in range(10)]
        emb, _ = text_enc.encode(prompts)
        null, _ = text_enc.null_embedding(10)
        gw = GuidanceWeights(w_text=cfg.eval.guidance_w_text)
        labels, row_labels = None, prompts
    else:
        emb = null = None
        labels = torch.arange(10, device=device)
        gw = GuidanceWeights(w_class=cfg.eval.guidance_w)
        row_labels = list(range(10))
    shape = (10, d.frames, d.channels, d.resolution, d.resolution)
    clips = diffusion.ddim_sample(
        model, shape, steps=cfg.diffusion.sampler_steps, labels=labels,
        text_emb=emb, text_null=null, guidance=gw, device=device,
        generator=torch.Generator(device).manual_seed(0),
    )
    sdir = Path(out_dir) / "samples"
    save_clip_grid(clips, sdir / f"step_{step:06d}.png", labels=row_labels)
    for dg in (3, 7):
        save_gif(clips[dg], sdir / f"step_{step:06d}_digit{dg}.gif")
    print(f"saved samples @ step {step} -> {sdir}")


def make_loader(cfg) -> DataLoader:
    ds = MovingMNIST(
        frames=cfg.data.frames, canvas_size=cfg.data.canvas_size,
        digit_size=cfg.data.digit_size, margin=cfg.data.margin, seed=cfg.seed,
    )
    workers = cfg.train.get("num_workers", 0)
    return DataLoader(ds, batch_size=cfg.train.batch_size, collate_fn=collate,
                      num_workers=workers, persistent_workers=workers > 0)


def train(cfg, max_steps_override: int | None = None) -> None:
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    print(f"device={device} config={cfg.name}")

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.1f}M")

    schedule = NoiseSchedule(cfg.diffusion.timesteps, cfg.diffusion.cosine_s)
    diffusion = GaussianDiffusion(schedule, use_frame_cond=cfg.model.get("use_frame_cond", True))
    text_enc = build_text_encoder(cfg, device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay, betas=(0.9, 0.99))
    ema = EMA(model, cfg.train.ema_decay)
    use_amp, dtype = amp_dtype(cfg.train.precision, device)

    out_dir = Path(cfg.train.out_dir)
    start_step = 0
    ckpt = latest_checkpoint(out_dir)
    if ckpt is not None:
        start_step = load_checkpoint(ckpt, model=model, ema=ema, optimizer=opt, map_location=device)
        print(f"resumed from {ckpt} @ step {start_step}")

    loader = make_loader(cfg)
    max_steps = max_steps_override or cfg.train.steps
    grad_accum = cfg.train.get("grad_accum", 1)

    model.train()
    step = start_step
    t0 = time.time()
    data_iter = iter(loader)
    while step < max_steps:
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            clips, labels, captions = next(data_iter)
            clips, labels = clips.to(device), labels.to(device)
            text_emb = text_null = None
            if text_enc is not None:
                text_emb, _ = text_enc.encode(captions)
                text_null, _ = text_enc.null_embedding(clips.shape[0])

            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                loss = diffusion.training_loss(
                    model, clips, labels=labels, text_emb=text_emb, text_null=text_null,
                    frame_mode_probs=cfg.data.frame_mode_probs,
                    p_uncond=cfg.diffusion.p_uncond,
                    p_uncond_text=cfg.diffusion.p_uncond_text,
                    p_uncond_frame=cfg.diffusion.p_uncond_frame,
                    min_snr_gamma=cfg.diffusion.get("min_snr_gamma", 5.0),
                ) / grad_accum
            loss.backward()
            loss_val += float(loss.detach()) * grad_accum

        for g in opt.param_groups:
            g["lr"] = warmup_lr(step, cfg.train.lr, cfg.train.warmup_steps)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        step += 1

        if step % 50 == 0:
            rate = 50 / (time.time() - t0); t0 = time.time()
            print(f"step {step}/{max_steps} loss {loss_val:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{rate:.1f} it/s")
        if step % cfg.train.ckpt_every == 0 or step == max_steps:
            save_checkpoint(out_dir / "latest.pt", step=step, model=model, ema=ema,
                            optimizer=opt, cfg=cfg)
            print(f"saved checkpoint @ step {step}")
        if step % cfg.train.get("sample_every", cfg.train.ckpt_every) == 0 or step == max_steps:
            try:
                sample_preview(model, diffusion, cfg, device, step, out_dir, text_enc)
            except Exception as exc:  # never let sampling kill training
                print(f"[warn] sample_preview failed @ step {step}: {exc}")
            model.train()

    print("training done")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--max-steps", type=int, default=None, help="override for smoke runs")
    args = parser.parse_args()
    cfg = config_from_args(args)
    train(cfg, args.max_steps)


if __name__ == "__main__":
    main()
