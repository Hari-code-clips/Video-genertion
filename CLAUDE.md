# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

The PRD (`video-dit-prd.md`) is the authoritative source — self-contained, specifying every shape, hyperparameter, and acceptance test. **Build strictly phase by phase, verifying each phase's acceptance criteria before moving on** (PRD §8).

**Progress:** All phases **coded and smoke-verified** end-to-end (18 passing tests; train→checkpoint→EMA→sample→GIF and the t5-small text path all run). What remains is the user's job: **real training** of the `small` config on a T4, then filling the README results/ablation tables and `assets/` GIFs. The code is config-driven and resumable; nothing is mocked.

Key implementation notes:
- The single `VideoDiT` supports all four modes; `model.use_temporal` / `use_text` / `use_frame_cond` gate the temporal axis, text cross-attention, and the `2C+1` frame-conditioning channels — these triple as the PRD's ablation knobs. **Sampling must pass the same flags the checkpoint was trained with** (build_model reads them from config).
- DDIM sampler uses *composable* multi-signal CFG: `eps_uncond + Σ w_i·(eps_i − eps_uncond)`. The unconditional text pass uses the empty-prompt embedding (`text_null`), matching the training drop — not zeros.
- `src/eval.py` FVD uses torchvision's Kinetics-pretrained `r3d_18` as an available I3D substitute (documented in-file); swap in canonical I3D by replacing `VideoFeatureExtractor`.
- Companion apps (`app_i2v`, `app_t2v`) have their own `requirements.txt` (diffusers) and are not exercised by the core venv/tests — they need a T4.

**Dev setup:** Python 3.14 is installed system-wide but PyTorch has no 3.14 wheels — use the project venv at `.venv` (Python 3.13, created with `uv`). Run everything via `.venv/bin/python`. Tests: `.venv/bin/python -m pytest tests/ -q`.

## What this is

`VideoDiT-from-scratch`: a **from-scratch PyTorch video diffusion transformer (DiT)** — one model for image generation, class→video, (templated) text→video, and image→video — trained on procedural Moving MNIST, evaluated with FVD/FID, shipped as a Gradio demo. The point is owning the implementation end to end. Reference repos (Latte, PixArt-α, DiT) are for **reading only — do not copy code** (PRD §11). Off-the-shelf components are allowed *only* for the frozen text encoder (t5-small/CLIP) and eval metrics (I3D/FVD, InceptionV3-FID).

There are also **separate companion-app tracks** that wrap pretrained models via diffusers for *real* (non-MNIST) output, independent of the from-scratch model and sharing no model code with it:
- `app_i2v/` — real **image→video** via `THUDM/CogVideoX-5b-I2V` (PRD Appendix A).
- `app_t2v/` — free-form **text→video** via `THUDM/CogVideoX-5b` (PRD Appendix B).
- `app_t2i/` — **text→image** via FLUX.1-schnell (Apache-2.0; SDXL fallback via `T2I_MODEL=sdxl`) (PRD Appendix C).
- `app_studio/` — unified **prompt→image→video** (FLUX keyframe → animation), stages loaded on demand to fit a T4; default output ~10s. Animation backend via `VIDEO_BACKEND`: `cogvideox` (chain ~6s chunks + trim) or `framepack` (smooth long video in one pass, no seams — `app_studio/framepack.py`) (PRD Appendix C).

**Critical scope distinction:** the from-scratch model's text→video is a *closed templated digit grammar* (§3.8) on MNIST — it can NOT do free-form prose. Any "type any sentence → real video" or "upload any photo → real video" flow is served **only** by the companion apps. The four user flows and their tracks are tabled in PRD §1 ("Two delivery tracks") — consult it before building anything user-facing.

## Commands

The repo structure and tooling are defined by PRD §7 but not yet created. Expected workflow once scaffolded:

```bash
pip install -r requirements.txt
python src/train.py  --config config/tiny.yaml      # dev (MacBook MPS)
python src/train.py  --config config/small.yaml     # real training (Kaggle T4); must resume from latest checkpoint
python src/sample.py --config <cfg> ...             # text→video / class→video / image→video / image
python src/eval.py   --config <cfg> ...             # FVD + per-frame FID + prompt-following
python app/gradio_app.py                            # demo
pytest tests/test_shapes.py                         # shape/sanity tests — run per phase
```

Everything must be **config- and CLI-driven** so identical code runs on MPS dev and T4 training.

## Architecture (the model)

A DiT over spacetime patch tokens `[B, T, N, D]`. Read PRD §3 for exact shapes. Key structural decisions that span multiple files:

- **Factorized spacetime attention** (PRD §3.3) — each block does spatial self-attn (reshape `[B·T, N, D]`) → temporal self-attn (reshape `[B·N, T, D]`) → text cross-attn → MLP. Avoids full `O((T·N)²)`.
- **Two conditioning pathways** (PRD §3.4): **adaLN-Zero** carries timestep (always) + class label; **cross-attention** carries text. Class index `num_classes` is the **null token** `∅`. Class and text are redundant by design (text encodes the digit) — this enables the adaLN-class vs cross-attn ablation.
- **adaLN-Zero init is load-bearing**: zero-init every residual gate and the final conditioning-MLP layer so every block (incl. cross-attn) starts as identity and is identity when no text/class is supplied.
- **Unified frame conditioning** (PRD §3.7) is how image→video exists without a second model: the patch-embed input is `[x_t, c_frames, mask]` channel-concatenated → `2C+1` channels. **Only the input projection changes.** Training randomizes the frame mode per clip (whole-clip / I2V / interp at 0.5/0.4/0.1); ε-MSE loss is computed **only on non-given frames**.
- **Output**: predict ε only with fixed sampling variance — do **not** learn Σ in v1.

## Diffusion (PRD §4)

ε-prediction DDPM training with a **cosine** schedule (`T_train=1000`), **DDIM** deterministic sampling (50–250 steps), **EMA** decay 0.9999 (sample from EMA weights). Three **independent** CFG signals, each dropped during training with its own probability and guided separately at sampling: class (`p_uncond`), text (`p_uncond_text`), frame (`p_uncond_frame`) — all 0.1. They compose.

## Data (PRD §5)

Procedural single-digit Moving MNIST generated on the fly, returning `(clip [T,1,H,W], label, caption)`. Pixels normalized to `[-1, 1]`. Captions come **for free** from generation params via a **closed templated grammar** (digit + compass direction + optional speed/bounce, PRD §3.8) — *not free-form prose*. Cache frozen text embeddings for the closed caption set. Hold out a **fixed-seed eval set** (~2048 clips) so metrics are comparable across runs. Bug guard: enforce `digit_size <= canvas_size - margin`.

## Conventions that bite

- **Honest scope**: text is a templated grammar only. Don't claim/build free-form prompting.
- **MPS dev** uses float32 (some ops lack bf16/fp16 on MPS; CPU fallback is acceptable for dev). **T4** uses bf16/AMP.
- **Checkpointing**: Kaggle sessions are time-limited (~30 hrs/week) — `train.py` must checkpoint frequently and resume from the latest checkpoint automatically.
- Two reference configs only: `tiny` (MPS dev, ~5–8M params) and `small` (T4, ~40–60M). Concrete hyperparameters are in PRD §9 — use them, don't guess.
- Companion app UI (`app_i2v/`) has a **hard requirement**: expose only image upload + optional prompt; never show steps/guidance/seed/resolution/fps/param counts.
