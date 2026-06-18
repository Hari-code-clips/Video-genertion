"""Diagnostic: does the trained model actually denoise? (systematic debugging)

1. one-step x0 prediction at low/high t (bypasses the iterative sampler)
2. sampler with text_null (empty prompt) vs text=None
Run on CPU so it doesn't contend with MPS training.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.moving_mnist import MovingMNIST, collate
from src.diffusion.gaussian_diffusion import GaussianDiffusion, GuidanceWeights, build_frame_input
from src.diffusion.schedule import NoiseSchedule
from src.models.video_dit import build_model
from src.utils.config import load_config
from src.utils.viz import save_clip_grid

cfg = load_config("config/tiny.yaml", ["device=cpu"])
dev = "cpu"
model = build_model(cfg).to(dev).eval()
ck = torch.load("runs/tiny/latest.pt", map_location=dev, weights_only=False)
model.load_state_dict(ck["ema"])
print("loaded EMA @ step", ck["step"])

sched = NoiseSchedule(cfg.diffusion.timesteps, cfg.diffusion.cosine_s)
diff = GaussianDiffusion(sched, use_frame_cond=cfg.model.use_frame_cond)

# real batch
ds = MovingMNIST(frames=cfg.data.frames, canvas_size=cfg.data.canvas_size,
                 digit_size=cfg.data.digit_size, seed=1)
it = iter(ds)
clips, labels, caps = collate([next(it) for _ in range(4)])
print("captions:", caps)

# text embeddings (the model was trained WITH text)
from src.models.text_encoder import FrozenT5Encoder
enc = FrozenT5Encoder(cfg.model.text_encoder, cfg.data.max_caption_tokens, dev)
text_emb, _ = enc.encode(list(caps))
text_null, _ = enc.null_embedding(4)


@torch.no_grad()
def one_step(t_val, with_text):
    t = torch.full((4,), t_val, dtype=torch.long)
    x_t, noise = sched.q_sample(clips, t)
    given = torch.zeros(4, cfg.data.frames, dtype=torch.bool)
    inp = build_frame_input(x_t, clips, given)
    te = text_emb if with_text else None
    eps = model(inp, t, labels, te)
    abar = sched.alpha_bar[t_val]
    x0 = ((x_t - (1 - abar).sqrt() * eps) / abar.sqrt()).clamp(-1, 1)
    err = (eps - noise).pow(2).mean().item()
    rec = (x0 - clips).pow(2).mean().item()
    print(f"t={t_val:4d} text={with_text}  eps_mse={err:.4f}  x0_recon_mse={rec:.4f}")
    return x0


print("\n-- one-step denoising (low t should reconstruct well) --")
for tv in (50, 200, 500):
    one_step(tv, with_text=True)
    one_step(tv, with_text=False)

x0 = one_step(100, with_text=True)
save_clip_grid(clips, "runs/tiny/diag_clean.png", labels=labels.tolist())
save_clip_grid(x0, "runs/tiny/diag_recon_t100.png", labels=labels.tolist())

print("\n-- full DDIM sample: text_null vs text=None --")
shape = (4, cfg.data.frames, cfg.data.channels, cfg.data.resolution, cfg.data.resolution)
g = torch.Generator(dev).manual_seed(0)
c1 = diff.ddim_sample(model, shape, steps=50, labels=labels, text_emb=text_emb, text_null=text_null,
                      guidance=GuidanceWeights(w_class=2.0, w_text=4.0), device=dev,
                      generator=torch.Generator(dev).manual_seed(0))
save_clip_grid(c1, "runs/tiny/diag_sample_text.png", labels=labels.tolist())
c2 = diff.ddim_sample(model, shape, steps=50, labels=labels, device=dev,
                      guidance=GuidanceWeights(w_class=2.0),
                      generator=torch.Generator(dev).manual_seed(0))
save_clip_grid(c2, "runs/tiny/diag_sample_classonly.png", labels=labels.tolist())
print("saved diag_*.png to runs/tiny/")
