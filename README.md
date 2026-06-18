# VideoDiT — a video diffusion transformer, from scratch

A pixel-space **Diffusion Transformer (DiT)** for short grayscale video, built from
scratch in PyTorch and trained on procedural Moving MNIST. One model, four modes:
**image generation**, **class→video**, **(templated) text→video**, and
**image→video** — combinable (e.g. text + a start frame). Trained with DDPM
(ε-prediction), sampled with DDIM, evaluated with FVD / per-frame FID /
prompt-following, and shipped as a Gradio demo.

See [`video-dit-prd.md`](video-dit-prd.md) for the full build spec.

> **Honest scope.** Text uses a *closed templated grammar* (a digit + a compass
> direction, e.g. *"a seven moving up-left"*), not free-form prose. For free-form
> text/image → *real* video, two companion apps wrap pretrained CogVideoX
> ([`app_t2v/`](app_t2v), [`app_i2v/`](app_i2v)).

## Architecture

Tokens are spacetime patches `[B, T, N, D]` (`N = (H/p)²`). Each of `L` DiT blocks
applies, in order: **spatial self-attention** (within a frame) → **temporal
self-attention** (across frames at one location) → **text cross-attention** →
**MLP**. Conditioning has two pathways:

- **adaLN-Zero** carries the timestep (always) and the class label. Every residual
  gate is zero-init, so blocks start as the identity.
- **Cross-attention** carries the frozen-t5-small text embedding.

**Image generation / image→video** come from one unified mechanism: the patch-embed
input is the channel concat `[x_t | clean given-frames | mask]` (`2C+1` channels);
only the input projection changes. Frame mode is randomized per clip during
training (whole-clip / I2V / interp) and the loss is computed over non-given frames
only. Three independent classifier-free-guidance signals (class / text / frame) are
dropped during training and composed at sampling time.

| File | Role |
|---|---|
| `src/data/moving_mnist.py` | procedural clips + closed templated captions + fixed eval set |
| `src/diffusion/schedule.py` | cosine schedule, `q_sample` |
| `src/diffusion/gaussian_diffusion.py` | masked loss, frame conditioning, DDIM + multi-signal CFG |
| `src/models/{embeddings,patch_embed,dit_block,video_dit,text_encoder}.py` | the model |
| `src/{train,sample,eval}.py` | training (AMP/EMA/resume), sampling (all modes + GIF), metrics |
| `app/`, `app_i2v/`, `app_t2v/` | Gradio demos |

## Setup

PyTorch has no wheels for Python 3.14 yet — use Python ≤ 3.13.

```bash
uv venv --python 3.13 .venv      # or: python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # (uv pip install ... is faster)
.venv/bin/python -m pytest tests/ -q                  # 18 shape/sanity tests
```

## Run

```bash
# dev (MacBook MPS, tiny config)
.venv/bin/python src/train.py --config config/tiny.yaml

# real training (Kaggle T4) — resumes from runs/.../latest.pt automatically
python src/train.py --config config/small.yaml

# sample (image / class / text / image->video)
python src/sample.py --config config/small.yaml --ckpt runs/small/latest.pt \
    --mode text --prompt "a seven moving up-left" --out assets/text_7.gif
python src/sample.py --config config/small.yaml --ckpt runs/small/latest.pt \
    --mode i2v --digit 3 --start-image my_digit.png --out assets/i2v_3.gif

# evaluate
python src/eval.py --config config/small.yaml --ckpt runs/small/latest.pt

# demo
python app/gradio_app.py --config config/small.yaml --ckpt runs/small/latest.pt
```

Any config value can be overridden on the CLI: `--set model.width=256 train.lr=2e-4`.
The feature switches `model.use_temporal`, `model.use_text`, `model.use_frame_cond`
double as the ablation knobs (PRD §8 Phase 3).

## Results

**Dev run (`tiny`, 40k steps, MacBook MPS):** the from-scratch model generates
coherent moving digits across modes — see `assets/text2video_grid.gif` (one prompt
per digit), `assets/text2video_one.gif` (a clean "1" translating upward), and
`assets/image2video.gif` (a given digit animated). Generate fresh showcase assets
from any checkpoint with `python scripts/finalize_assets.py --ckpt runs/tiny/latest.pt`.

The `tiny` config is the dev/smoke scale (PRD §10); identity/sharpness keep improving
with steps and the **`small` config on a T4 is the quality target**.

**Eval-pipeline validation (`tiny` @ 44k steps, MacBook MPS).** `src/eval.py` runs
end to end and produces all PRD §6 metrics. Numbers below are a *small-N smoke run*
(`--num-clips 64`, 50 DDIM steps) — at N < the feature dimension the Fréchet metrics
are noisy, so treat these as a pipeline check, not the headline result:

| Mode | FVD↓ | per-frame FID↓ | digit-match↑ | motion-match↑ |
|---|---|---|---|---|
| class (adaLN) | — | — | **81%** (N=16) | n/a |
| text (cross-attn) | 33 | 82 | 42% | 9% (≈chance) |

Reproduce: `.venv/bin/python src/eval.py --config config/tiny.yaml --ckpt runs/tiny/latest.pt --mode text --num-clips 64`.
The gap is informative and expected at tiny scale: the **adaLN class path is already
strong (81% digit-match) while text cross-attention is still weak** (digit-match 42%,
direction at chance) — text conditioning needs the `small`/T4 budget to take hold.

**To finish the table**, run the `small` config on a T4 to convergence, then eval with
the full `eval.num_clips=2048` and fill: FVD, per-frame FID, prompt-following
(digit-match %, motion-match %), the CFG-on/off delta, and the
factorized-vs-spatial-only and adaLN-class-vs-text-cross-attention ablations.

## Companion apps (pretrained, open-source, free T4)

| App | Model(s) | Flow |
|---|---|---|
| [`app_t2i/`](app_t2i) | FLUX.1-schnell (Apache-2.0) · SDXL fallback | prompt → image |
| [`app_t2v/`](app_t2v) | `THUDM/CogVideoX-5b` | free-form prompt → video |
| [`app_i2v/`](app_i2v) | `THUDM/CogVideoX-5b-I2V` | image (+ optional prompt) → video |
| [`app_studio/`](app_studio) | FLUX.1-schnell + CogVideoX-5b-I2V | prompt → image → video (+ animate your own image) |

`app_studio` is the unified flow: a strong open image model sets a crisp keyframe,
then image→video animates it (better than direct text→video on a T4); stages load
on demand so the 12B image model and 5B video model never co-reside in 16 GB.
**Default output is ~10s.** Two animation backends (env `VIDEO_BACKEND`): `cogvideox`
(default) chains ~6s chunks and trims to the exact target (some drift over length);
`framepack` (FramePack / HunyuanVideo) generates long video in **one smooth pass with
no chaining seams** — recommended for clean ~10s+. See PRD Appendix C. Each app runs on a free T4 (bf16 + sequential CPU offload + VAE
tiling/slicing) and exposes only its input(s) + Generate — no technical knobs.
See each folder's `kaggle_*.ipynb`.
