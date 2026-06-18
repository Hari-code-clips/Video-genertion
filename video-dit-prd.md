# PRD — VideoDiT-from-scratch

**A video diffusion *transformer* (DiT) built from scratch in PyTorch — one model for (templated) text→video, class→video, image generation, and image→video — trained on Moving MNIST, evaluated with FVD, with a Gradio demo.**

> Audience: this document is written to be handed to **Claude Code** as a build spec. It is self-contained — every architectural choice, shape, hyperparameter, and acceptance test needed to build the project is here. Build it **phase by phase** and verify each phase's acceptance criteria before moving on.

---

## 1. Goal & definition of done

Build the *diffusion* counterpart to a from-scratch GPT: own the architecture end to end, not just call a library. The headline deliverable is **one model**, trained from scratch on Moving MNIST, that generates short grayscale clips under several kinds of control — a digit class, a (templated) text prompt, and/or a given start frame — evaluated quantitatively and shipped as a demo. Along the way it teaches every major conditioning mechanism in modern generative video: **adaLN-Zero, cross-attention, frame/inpainting conditioning, and classifier-free guidance**.

**Done when all of these are true:**
- Training runs reproducibly from a single command, resumable from checkpoint.
- The trained model generates **coherent moving digits**: identity stable across frames, smooth motion.
- **Classifier-free guidance (CFG)** measurably improves quality/adherence (documented deltas), over both text and image conditioning.
- **FVD** + **per-frame FID** on a held-out set, plus **prompt-following accuracy** (digit + motion direction), reported in the README.
- One architecture, **four modes**: **image generation** (single frame), **class→video**, **(templated) text→video**, and **image→video** (given first frame) — combinable (e.g. text + start frame).
- A **Gradio demo** (prompt / digit / optional start-image → GIF; plus stills), deployable to a HF Space.
- README documents the architecture, results table, sample GIFs, design decisions, and run instructions.

**Explicitly NOT the goal *for the from-scratch model*:** SOTA quality; **open-ended / free-form natural-language prompts** (the from-scratch model's text uses a closed templated grammar — §3.8); large models/data. Chase a *working, documented, evaluated* pipeline, not benchmark numbers.

**Two delivery tracks (read this first).** The project ships *both* a learning artifact and usable demos. Map every user-facing flow to its track before building:

| User flow | Track | Where |
|---|---|---|
| Type a **templated digit** prompt → digit video | From-scratch DiT | Phase 2.75 (§3.8) |
| Provide a **static digit** as frame 0 → digit video | From-scratch DiT | Phase 2.5 (§3.7) |
| Upload a **real image** (+ optional prompt) → real video | Pretrained companion app | Appendix A (CogVideoX-5b-I2V) |
| Type a **free-form prose** prompt (no image) → real video | Pretrained companion app | Appendix B (CogVideoX-5b T2V) |

The from-scratch model is the portfolio/learning piece (MNIST digits, closed grammar). The companion apps (Appendix A + B) are the "real, usable output" pieces and may be merged into one demo. Free-form prose is **only** ever served by the pretrained companion apps — never by the from-scratch model.

---

## 2. Scope

**In scope (v1):**
- Pixel-space diffusion (denoise raw pixels, no VAE).
- Class-conditional generation (digit `0–9`) + classifier-free guidance.
- Factorized spacetime-attention DiT backbone.
- Procedurally generated single-digit Moving MNIST.
- DDPM training (ε-prediction) + DDIM sampling.
- **Image generation** — sampling a single frame (the `T=1` case; delivered by Phase 1).
- **Image-to-video** — generating a clip conditioned on a given first frame, via the unified frame-conditioning mechanism (§3.7).
- **(Templated) text→video** — a frozen text encoder + cross-attention, with prompts auto-generated from each clip's parameters (§3.8). Closed grammar, not free-form prose.
- FVD + FID + prompt-following evaluation, sample-GIF generation, Gradio demo.

**Stretch (v2, after v1 is done and documented):**
- Latent diffusion: add a small VAE, denoise in latent space, compare FVD + training speed vs pixel-space (Phase 4). This moves the project closer to the real Latte / Sora design and gives it a growth story.
- Video interpolation / prediction: condition on first **and** last frame (or first-k frames) — a near-free extension of the same frame-conditioning mechanism (§3.7).

**Non-goals (do not build):**
- **No open-ended / free-form natural-language prompting** — text conditioning uses a closed templated grammar (§3.8); for free-form prose use a pretrained model (CogVideoX / Wan / LTX).
- No multi-GPU distributed training (single MPS device or single T4).
- No exotic schedulers or samplers beyond DDPM-train / DDIM-sample for v1.

---

## 3. Architecture spec (the model)

A **Diffusion Transformer (DiT)** operating on spacetime patch tokens, with **adaLN-Zero** (timestep + class) and **cross-attention** (text). We deliberately choose a transformer backbone over a U-Net: it reuses the attention machinery from the GPT project, it's the architecture family behind Sora, and it gives a clean "two pillars of generative AI" portfolio story.

### 3.1 Tensor shapes & notation
- Clip: `x ∈ R^{B × T × C × H × W}`, with `C = 1` (grayscale).
- `T` = frames per clip, `H = W` = resolution, `p` = patch size.
- Patches per frame: `N = (H/p) · (W/p)`.
- Token sequence length per clip: `T · N`.
- Model width: `D`. Depth: `L` blocks. Heads: `n_heads`. Text tokens: `L_text`.

### 3.2 Patch embedding (spacetime)
- Split each frame into non-overlapping `p×p` patches; flatten each to `p·p·C` and linear-project to `D`. Result: tokens shaped `[B, T, N, D]`.
- Add two **separate** learned positional embeddings:
  - **Spatial** pos-embed of length `N` (broadcast across `T`).
  - **Temporal** pos-embed of length `T` (broadcast across `N`).
- Provide a matching `unpatchify` that maps `[B, T, N, p·p·C] → [B, T, C, H, W]`.

### 3.3 DiT block — factorized spacetime attention (+ text cross-attention)
Each of the `L` blocks operates on tokens `[B, T, N, D]` and applies, in order:
1. **Spatial self-attention** — reshape to `[B·T, N, D]`, multi-head self-attention over the `N` spatial tokens (attends *within* a frame).
2. **Temporal self-attention** — reshape to `[B·N, T, D]`, multi-head self-attention over the `T` temporal tokens (attends *across* frames at the same spatial location).
3. **Text cross-attention** — patch tokens are the queries; the encoded text tokens are keys/values (§3.8). Active only when a caption is supplied; its residual gate is **zero-init**, so the block is identity when there is no text.
4. **MLP** — pointwise feed-forward (expansion ratio 4, GELU).

Each sub-layer is adaLN-modulated and gated (§3.4). Factorization keeps self-attention cheap (avoids full `O((T·N)²)`); cross-attention is `O(T·N · L_text)` with a short caption, so it's negligible. The model fits a single T4.

### 3.4 Conditioning — adaLN-Zero (timestep + class) and cross-attention (text)
Two complementary pathways:
- **adaLN-Zero** injects the **timestep** `t` (always) and, optionally, the **class** label `c`. Sinusoidal timestep embed and `nn.Embedding(num_classes + 1, D)` (index `num_classes` is the **null token** `∅`) → small MLP → per-block `(scale, shift)` for each sub-layer's pre-LayerNorm and a `gate` per residual. `cond = t_emb (+ class_emb)`.
  - Modulated norm: `LN(x) · (1 + scale) + shift`.
  - Gated residual: `x = x + gate · sublayer(modulated_norm(x))`.
  - **Zero-init** the gates (and the final conditioning-MLP layer) so every block — including the cross-attention sub-layer — starts as the identity.
- **Cross-attention** injects the **text** prompt as a token sequence (§3.8).
- **Class vs text:** the class label is the *simple* semantic signal used to get Phases 1–2 working; text (added in Phase 2.75) is the *general* one and **encodes the digit in the caption**, so it can fully replace class. The model keeps both inputs — use class, text, or neither — which also gives a clean ablation (adaLN-class vs cross-attn-text).
- Each semantic signal has its own CFG drop: `p_uncond` (class → `∅`), `p_uncond_text` (text → empty prompt).

### 3.5 Output head
- Final adaLN-modulated LayerNorm → linear to `p·p·C` → `unpatchify` → predicted noise `ε_θ ∈ R^{B × T × C × H × W}`.
- v1 predicts **ε only** with a fixed sampling variance (do **not** learn Σ in v1 — keep it simple).

### 3.6 Reference configs
| Config | Use | `D` | `L` | `n_heads` | `p` | `T` | `H=W` | ~Params |
|---|---|---|---|---|---|---|---|---|
| `tiny` | MacBook MPS dev / smoke tests | 128 | 6 | 4 | 4 | 8 | 32 | ~5–8M |
| `small` | Kaggle T4 real training | 384 | 12 | 6 | 4 | 16 | 32 | ~40–60M |

Params above are the DiT backbone only; the text encoder is frozen and not trained (§3.8). `small` at 64×64 is the quality target after 32×32 works; keep it config-driven.

### 3.7 Frame-conditioning modes — image generation & image-to-video
The model handles whole-clip, image→video, and interpolation through **one unified frame-conditioning mechanism**. This is how image-to-video is added *without* a second model.

**Mechanism — channel-concatenated frame conditioning.** The patch-embed input is the channel-wise concatenation, per frame, of:
- `x_t` — the noised clip (`C` channels).
- `c_frames` — the *clean* conditioning frames in their own slots, zeros elsewhere (`C` channels). For image→video, frame 0 holds the given image; all other frames are zero.
- `mask` — a per-frame binary channel (`1` channel) marking which frames are "given" (`1` for frame 0 in I2V, `0` otherwise).

So the input has `2C + 1` channels (3 for `C=1`); **only the input projection changes** — the rest of the architecture is untouched.

**Training — randomize the frame mode per clip** so a single model learns all of them:
- **whole-clip** (mask all `0`): generate every frame.
- **image→video** (mask frame 0 = `1`, supply the clean frame 0).
- *(stretch)* **interpolation** (mask frames 0 and `T−1`).

Sample these with fixed probabilities (suggested 0.5 / 0.4 / 0.1). The ε-MSE loss is computed only on the **non-given** frames.

**CFG over frame conditioning** is independent of class/text CFG: with probability `p_uncond_frame = 0.1`, drop the conditioning frame (mask → `0`, `c_frames` → zero) during training, so guidance can be applied to the image condition at sampling time.

> On Moving MNIST the "input image" is just a static digit (sampled from MNIST, or hand-drawn in the demo) placed on the canvas as frame 0.

### 3.8 Text conditioning — templated prompts (the text→video mechanism)
This adds the real text→video steering mechanism — a **frozen text encoder feeding cross-attention with classifier-free guidance** — exactly as PixArt-α / Latte-T2V / SD3 do.

> **Honest scope.** The "language" is a **closed templated grammar** describing a digit and its motion, auto-generated from each clip's own generation parameters (§5). It teaches the full mechanism (encoder → cross-attention → text-CFG) but does **not** generalize to free-form prose. For open-ended prompts, use a pretrained model.

**Text encoder (frozen).** Use a small frozen pretrained encoder — recommended **`t5-small`** (encoder last-hidden-states, dim 512), or CLIP's text encoder as a lighter alternative. Project its token embeddings to model dim `D` with a single learned linear layer. The encoder is **frozen** (no grads); because the caption space is closed, you can **precompute and cache** the embeddings for every templated caption, making text effectively free at train time.

**Cross-attention.** In each block, patch tokens (queries) attend to the projected text-token sequence (keys/values). Standard multi-head attention with the block's `n_heads`. adaLN-modulated pre-norm + zero-init gated residual → identity at init and when the prompt is empty.

**Caption grammar (closed).** Captions are built from the digit label + trajectory, e.g. `"{article} {digit_word} {speed?} {motion}"`:
- digit → "a 7", "the digit 3", "an 8" (word from the label).
- motion → one of 8 compass directions from the initial velocity ("moving up", "drifting to the bottom-left", "moving right"), plus optional "bouncing" if the trajectory reflects off a wall.
- speed (optional) → "slowly" / "quickly" from velocity magnitude.

A few hundred distinct captions — enough to learn text→motion binding, small enough to cache.

**Text-CFG.** Drop the caption (replace with the empty/null prompt embedding) with `p_uncond_text = 0.1` during training. At sampling: `ε̂ = ε(∅) + w_text · (ε(prompt) − ε(∅))`. Text and image-frame CFG are independent and may be combined.

**Composition.** Text is orthogonal to frame conditioning (§3.7): do text→video (caption, no given frame), image→video (given frame, no caption), or **both** (animate this image *according to* this prompt). In text-conditioned runs, set the class input to the null token and let the caption carry digit identity.

**Inference modes (full model):**
- *Text→video* → encode caption, cross-attend, mask all `0`.
- *Text + image→video* → caption + frame 0 given.
- *Class→video / image→video / image-gen* → as in §3.7 (text empty).

---

## 4. Diffusion spec

- **Forward process:** `x_t = √(ᾱ_t)·x_0 + √(1−ᾱ_t)·ε`, with `ε ~ N(0, I)`. One shared timestep `t` per clip (noise applied to all frames identically in `t`).
- **Schedule:** cosine (Nichol & Dhariwal): `ᾱ_t = f(t)/f(0)`, `f(t) = cos((t/T + s)/(1+s) · π/2)²`, `s = 0.008`. `T_train = 1000`.
- **Objective:** simple noise-prediction MSE: `L = E [ ‖ε − ε_θ(x_t, t, cond)‖² ]`, where `cond` is any combination of class, text, and given frames. With frame conditioning, the loss is over **non-given** frames only (§3.7).
- **CFG training:** independently drop each signal — class with `p_uncond`, text with `p_uncond_text`, the conditioning frame with `p_uncond_frame`.
- **Sampling:** DDIM, deterministic, 50–250 steps. Guide on text and/or image; e.g. text-CFG `ε̂ = ε(∅) + w·(ε(prompt) − ε(∅))`. Guidance scales are independent per signal.
- **EMA:** maintain an exponential moving average of weights (decay `0.9999`); sample from EMA weights.

---

## 5. Data spec — procedural single-digit Moving MNIST

Generate clips on the fly so every clip has a clean class label **and a templated caption** (both for free), and data is effectively infinite.

**Generator algorithm (per clip):**
1. Sample an MNIST training image and its label `c`.
2. Resize the digit to `digit_size` (config; 16 for 32×32, 28 for 64×64).
3. Place it at a random position on a `canvas_size × canvas_size` black canvas with a random 2D velocity `v`.
4. For `T` frames, move the digit and **bounce** it off the walls (reflect velocity); render each frame and record whether a bounce occurred.
5. Build the **caption** from `(c, direction(v), |v|, bounced?)` per the §3.8 grammar.
6. Normalize pixels to `[-1, 1]`. Return `(clip ∈ R^{T×1×H×W}, label c, caption)`.

> Bug guard: `canvas_size` must be meaningfully larger than `digit_size` or the digit can't move. Enforce `digit_size <= canvas_size - margin`.

- Captions come **for free** from the generation parameters — no manual captioning. Cache the frozen text embeddings for the closed caption set (§3.8).
- Provide a `torch.utils.data.Dataset` / `IterableDataset` + `DataLoader` returning `(clip, label, caption)`.
- Hold out a **fixed eval set** (fixed seed, e.g. 2,048 clips) for FVD/FID/prompt-following so numbers are comparable across runs.
- **No new data is needed for image→video** — the conditioning frame is just frame 0 of the same clips, exposed via the mask (§3.7). The diffusion code builds `c_frames` / `mask` per the sampled frame mode.
- (Optional harder eval, v2: standard 2-digit Moving MNIST — note as a comment, don't build in v1.)

---

## 6. Evaluation spec

The eval rigor is the portfolio differentiator — implement it properly, not as an afterthought.

- **FVD (Fréchet Video Distance)** — primary video metric. Uses a pretrained **I3D** feature extractor. Use a standard, well-known FVD implementation/I3D weights (this is a *metric*, not the model — using an established implementation is correct and expected). Compute on the fixed held-out set.
- **Per-frame FID** — secondary sanity metric, InceptionV3 features over individual frames.
- **Prompt-following accuracy** (text→video) — two checks: **(a) digit match** — run a small MNIST classifier on generated frames; does the predicted class match the prompted digit? **(b) motion match** — estimate the digit's per-frame centroid, derive the trajectory direction, and compare to the prompted direction. Report both as % adherence; this is the text-fidelity analog.
- **Qualitative** — labeled sample-GIF grids (one row per digit `0–9`, and a prompt grid) saved to `assets/` for the README.
- **Guidance sweeps** — FVD vs class/image guidance and prompt-following vs `w_text`; pick demo defaults from the curves.

---

## 7. Repo structure

```
video-dit/
├── README.md                      # architecture, results, GIFs, how-to-run, design notes
├── PRD.md                         # this document
├── requirements.txt
├── config/
│   ├── tiny.yaml                  # MPS dev
│   └── small.yaml                 # T4 training
├── src/
│   ├── data/
│   │   └── moving_mnist.py        # generator: clips + labels + templated captions; Dataset/DataLoader
│   ├── diffusion/
│   │   ├── schedule.py            # cosine schedule, ᾱ_t, q_sample
│   │   └── gaussian_diffusion.py  # training loss, DDIM sampler, multi-signal CFG
│   ├── models/
│   │   ├── embeddings.py          # sinusoidal timestep embed; class embed + null token
│   │   ├── text_encoder.py        # frozen t5-small wrapper + caption→embedding cache
│   │   ├── patch_embed.py         # spacetime patchify/unpatchify + pos-embeds (+ frame-cond channels)
│   │   ├── dit_block.py           # spatial+temporal self-attn + text cross-attn + adaLN-Zero + MLP
│   │   └── video_dit.py           # full model: embeds → L blocks → head
│   ├── train.py                   # training loop, AMP, EMA, checkpoint/resume
│   ├── sample.py                  # sample: text→video, class→video, image→video, image (+GIF export)
│   └── eval.py                    # FVD + per-frame FID + prompt-following
├── notebooks/
│   └── kaggle_train.ipynb         # clone-from-GitHub training notebook for T4
├── app/
│   └── gradio_app.py              # demo: prompt / digit / optional start-image → video; + stills
├── assets/                        # sample GIFs for README
└── tests/
    └── test_shapes.py             # shape/sanity tests (run per phase)
```

---

## 8. Phased build plan

Each phase ends with **acceptance criteria** that must pass before the next phase. This keeps a working artifact at every step (a finished, working pipeline beats an ambitious broken one). Build strictly in order — each phase is independently shippable and de-risks the next.

### Phase 0 — Scaffolding + data + diffusion math (no model yet)
- Create repo structure, `requirements.txt`, YAML config loader.
- Implement the Moving MNIST generator (§5) + `DataLoader` (clips + labels + captions).
- Implement the cosine schedule + `q_sample` (forward noising).
- Write a small script/cell that visualizes a clip noised at increasing `t` (clean → pure noise).
- **Acceptance:** can sample a batch of `(clip, label, caption)` with correct shapes/range `[-1,1]`; captions read sensibly; the noising visualization looks right; `test_shapes.py` passes for data + `q_sample`.

### Phase 1 — Image DiT (collapse the time axis; get diffusion working first)
- Build `embeddings.py`, 2D `patch_embed`, a **spatial-only** DiT block (spatial attn + MLP + adaLN-Zero, **no temporal or cross-attention yet**), and the ε-prediction head.
- Train on single MNIST frames (treat as `T = 1`) to validate the whole DDPM + DiT + CFG machinery in the simplest setting.
- Implement DDIM sampling + class-CFG.
- **Acceptance:** generates clearly recognizable, **class-conditioned** MNIST digits (ask for a 3 → get a 3); CFG visibly sharpens samples; per-frame FID is reported. This de-risks everything before the time axis is added.
- **Note:** this phase *is* your image generator — keep a `sample_image()` entrypoint; it satisfies the image-generation mode for the whole project.

### Phase 2 — Video DiT (add the temporal axis) — *core deliverable*
- Extend `patch_embed` to spacetime (frames × patches) with temporal pos-embed.
- Extend the DiT block to **factorized spatial-then-temporal** attention (§3.3).
- Extend the sampler to generate full clips; class-CFG over clips.
- Train on procedural Moving MNIST (`small` config, 32×32, 16 frames) on the T4.
- **Acceptance:** generates **coherent moving digits** — stable identity across frames, smooth motion; class-conditioning works; **FVD computed** on the held-out set; sample GIFs saved. This is the working video model.

### Phase 2.5 — Image-to-video via frame conditioning
- Add the frame-conditioning input channels + mask to the patch embed (`2C+1` channels) and implement per-clip frame-mode randomization + `p_uncond_frame` (§3.7).
- Update the sampler to accept a given first frame (plus optional inpainting-style frame pinning).
- Retrain `small` with frame-mode randomization on — **same data, no new dataset**.
- **Acceptance:** given a static digit as frame 0, the model generates a clip that **starts from that exact digit** and animates it coherently; class→video still works (no FVD regression); image→video samples saved. (Optional: first+last-frame interpolation works.)

### Phase 2.75 — Text conditioning (templated prompts)
- Add a frozen **t5-small** text-encoder wrapper with embedding caching (`models/text_encoder.py`); captions already come from the generator (§5).
- Add a **text cross-attention** sub-layer to the DiT block (zero-init gate) and **text-CFG** (`p_uncond_text`); set the class input to the null token for text runs.
- Update the sampler to take a prompt; combine with image→video when a start frame is given.
- Retrain `small` with captions (same clips — captions are free).
- **Acceptance:** prompt *"a 7 moving up-left"* → a **7** that moves **up-left** (both digit and direction match); text-CFG improves adherence (report **prompt-following %**); text + start-frame works (animate a given digit per the prompt); class/image modes don't regress (FVD stable).
- **Honest note:** prompts are the closed templated grammar of §3.8, not free-form prose.

### Phase 3 — Polish, eval rigor, demo, docs (portfolio layer)
- Wire in EMA sampling, proper **FVD (I3D)**, per-frame FID, **prompt-following accuracy**, and labeled sample-GIF grids.
- **Ablations** (the differentiator) — run and document at least:
  - CFG **on vs off** (FVD / prompt-following delta).
  - factorized spacetime **vs** spatial-only attention (does temporal attention help motion coherence?).
  - **adaLN-class vs text cross-attention** as the semantic signal (and prompt-following with cross-attn on/off).
  - (optional) `tiny` vs `small` model size.
- Build the **Gradio** demo (prompt / digit / optional start-image → GIF; plus image generation) and deploy to a HF Space.
- Write the **README**: architecture overview, results table (FVD/FID + prompt-following + guidance curves), sample GIFs, design decisions, "what I learned," and exact run instructions.
- **Acceptance:** reproducible training, documented numbers + ablation table, live demo, clean README.

### Phase 4 — Latent diffusion (stretch / v2)
- Add a small VAE (or a lightweight pretrained one), move diffusion to latent space, retrain.
- Compare FVD **and** training throughput vs pixel-space; document the trade-off.
- **Acceptance:** latent-space model trains and samples; comparison table added to README.

---

## 9. Configs (concrete starting hyperparameters)

Put these in `config/*.yaml`; don't make Claude Code guess.

| Param | `tiny` (MPS) | `small` (T4) |
|---|---|---|
| resolution `H=W` | 32 | 32 (→ 64 later) |
| frames `T` | 8 | 16 |
| patch `p` | 4 | 4 |
| width `D` | 128 | 384 |
| depth `L` | 6 | 12 |
| heads | 4 | 6 |
| diffusion steps `T_train` | 1000 | 1000 |
| schedule | cosine | cosine |
| sampler steps (DDIM) | 50 | 100–250 |
| batch size | 16 | 32–64 (grad-accum if OOM) |
| optimizer | AdamW, wd 0 | AdamW, wd 0 |
| lr | 1e-4 | 1e-4 |
| warmup steps | 500 | 1000 |
| EMA decay | 0.9999 | 0.9999 |
| precision | float32 (MPS) | bf16/AMP (T4) |
| text encoder | t5-small (frozen) | t5-small (frozen) |
| max caption tokens `L_text` | 32 | 32 |
| frame-mode probs (whole / I2V / interp) | 0.5 / 0.4 / 0.1 | 0.5 / 0.4 / 0.1 |
| `p_uncond` (class CFG drop) | 0.1 | 0.1 |
| `p_uncond_frame` (image CFG drop) | 0.1 | 0.1 |
| `p_uncond_text` (text CFG drop) | 0.1 | 0.1 |
| eval guidance `w` (class/image) | 2.0 | sweep {1,1.5,2,3,4} |
| eval text guidance `w_text` | 4.0 | sweep {2,4,6} |
| digit_size / canvas | 16 / 32 | 16 / 32 (28 / 64 later) |

> In text-conditioned runs the class input is the null token (caption carries the digit); keep the class path for early phases and the ablation.

---

## 10. Hardware & training workflow

- **Phases 0–1:** develop on the MacBook (M4 Pro, MPS) with the `tiny` config for fast iteration. MPS notes: use **float32** (some ops lack fp16/bf16 support on MPS); a few ops may fall back to CPU — acceptable for dev. The frozen text encoder runs fine on MPS, and cached caption embeddings avoid running it in the training loop at all.
- **Phase 2+ training:** run on **Kaggle free T4** via the clone-from-GitHub workflow:
  1. `!git clone <repo>` → `!pip install -r requirements.txt`.
  2. Run `train.py --config config/small.yaml`.
  3. Checkpoint frequently to `/kaggle/working`; the loop must **resume from the latest checkpoint** (Kaggle sessions are time-limited; ~30 hrs/week budget).
- Use **bf16/AMP** on the T4; save EMA weights alongside raw weights.
- Keep everything config- and CLI-driven so the same code runs on both machines.

---

## 11. Reference & licensing posture

- **Latte** (`Vchitect/Latte`, Apache-2.0) is the primary **reading reference** — its spacetime patch embedding, factorized attention variants, and timestep/class injection map directly onto this spec. It's the published, peer-reviewed version of what we're building.
- **PixArt-α** is the canonical **DiT + frozen T5 + cross-attention** text-conditioning reference; §3.8 follows it (and Latte's T2V variant).
- **DiT** (`facebookresearch/DiT`, CC-BY-NC) is a secondary reference for adaLN-Zero and the image-DiT structure.
- **Posture: read to understand, implement from scratch.** Do **not** copy code from these repos — this is a from-scratch project and the whole point is owning the implementation. The resulting code is your own IP.
- **Exception — frozen building blocks & metrics:** the **frozen text encoder** (t5-small/CLIP) and the **eval metrics** (I3D/FVD, InceptionV3-FID) are off-the-shelf components, not the model; using established implementations for them is correct and expected.

---

## 12. Deliverables checklist

- [ ] `src/` implementation per the repo structure, from scratch.
- [ ] Procedural Moving MNIST generator with labels **+ templated captions** + fixed held-out eval set.
- [ ] Trained `small` checkpoint (32×32) + EMA weights.
- [ ] FVD + per-frame FID numbers + guidance sweep curves.
- [ ] **Text→video** samples (templated prompts) + **prompt-following accuracy** (digit + direction).
- [ ] Ablation table (CFG on/off; factorized vs spatial-only; adaLN-class vs text cross-attention).
- [ ] Sample-GIF grids in `assets/`.
- [ ] **Image-generation** samples + **image→video** samples in `assets/`.
- [ ] Gradio demo + HF Space (text→video, image→video, image generation).
- [ ] README: architecture, results, GIFs, design decisions, run instructions.
- [ ] (Stretch) Phase 4 latent-diffusion comparison.

---

### Build order summary
**Phase 0** (data + math) → **Phase 1** (image DiT — also your *image generator*) → **Phase 2** (video DiT, the core model) → **Phase 2.5** (image→video via frame conditioning) → **Phase 2.75** (templated text→video via cross-attention) → **Phase 3** (eval + demo + docs) → **Phase 4** (latent, optional). Verify each phase's acceptance criteria before proceeding.

**Companion apps (independent of Phases 0–4):** **Appendix A** (real image→video, CogVideoX-5b-I2V) and **Appendix B** (free-form text→video, CogVideoX-5b). Build these on their own track whenever; they can be merged into a single demo.

---

## Appendix A — Companion app: real image→video with a pretrained model

> **Separate track.** This is *not* part of the from-scratch model above — it's a small companion app that *uses* a pretrained open-source model to animate real images. The project ships two things: the from-scratch DiT (what you learn from) and this app (real, usable output). Build it independently of Phases 0–4.

**Model: `THUDM/CogVideoX-5b-I2V`.** Chosen as the best balance of output quality and "runs on a free T4": diffusers-native (a few lines of Python), runs on a T4 with bf16 + sequential CPU offload + VAE tiling/slicing (+ optional torchao/quanto quantization). ~6-second clips from an image + optional prompt.

**Decision record (why not the others):**
- The 16 GB **T4 is an older Turing card → no FP8**, so the high-end models are out locally. LTX-2.3 (22B) and Wan-14B at full quality need 24 GB+/FP8.
- If you later want more quality and will tolerate ComfyUI + ~480p + slow runs, **Wan 2.2 14B via GGUF** is the best-output-that-fits (Apache-2.0).
- For top-tier output without hardware pain, run any model via a **hosted API** (e.g. fal.ai) — same open weights, no GPU.
- **License:** CogVideoX uses a custom ("other") license — free for research/personal use; check terms before any commercial use. Fine for portfolio.

**Clean UI (hard requirement):** the demo exposes **only** an image upload and an optional prompt box, plus a Generate button → video out. Everything technical is fixed internally and **never shown**: inference steps, guidance scale, seed, resolution, fps, frame count, parameter counts. No numeric sliders, no model-size labels.

**Minimal additions (separate folder):**
```
video-dit/
└── app_i2v/
    ├── pipeline.py        # load CogVideoX-5b-I2V via diffusers; offload + tiling; fixed defaults
    ├── gradio_app.py      # UI: image (+ optional prompt) → Generate → video; no knobs
    └── kaggle_i2v.ipynb   # run on a free T4 (clone repo, pip install, launch)
```

**Run notes:** use diffusers `CogVideoXImageToVideoPipeline` with `torch_dtype=bfloat16`, `enable_sequential_cpu_offload()`, `vae.enable_tiling()`, and `vae.enable_slicing()` — this is what brings it onto a 16 GB T4. Hard-code sensible defaults out of the UI (e.g. `num_inference_steps=50`, `num_frames=49`, `guidance_scale=6`, `fps=8`).

**Done when:** you upload a photo (+ optional prompt) in the demo and get a coherent short clip back, with zero technical settings visible. (Optional: deploy to a HF Space.)

---

## Appendix B — Companion app: free-form text→video with a pretrained model

> **Separate track.** Like Appendix A, this is *not* part of the from-scratch model — it's a companion app that *uses* a pretrained open-source model. It covers the one user flow the from-scratch DiT cannot: **type any free-form sentence (no image) → get a real video.** The from-scratch model's text→video is a closed templated digit grammar (§3.8); this app is for open-ended prose. Build it independently of Phases 0–4, and it can share UI/infra patterns with Appendix A.

**Model: `THUDM/CogVideoX-5b`** (the text-to-video sibling of Appendix A's I2V model). Chosen for the same reasons: diffusers-native (`CogVideoXPipeline`), runs on a free T4 with bf16 + sequential CPU offload + VAE tiling/slicing (+ optional torchao/quanto quantization), ~6-second clips from a prompt alone. Using the same model family as Appendix A keeps the dependency surface and run recipe identical.

**Decision record (why this, consistent with Appendix A):**
- Same 16 GB **T4 / no-FP8** constraint rules out LTX-2.3 (22B) and Wan-14B at full quality locally.
- **Wan 2.2 14B via GGUF** (ComfyUI, ~480p, slow) is the higher-quality-that-fits alternative if you outgrow CogVideoX.
- For top-tier output without GPU pain, run any T2V model via a **hosted API** (e.g. fal.ai) — same open weights, no local GPU.
- **License:** CogVideoX custom ("other") license — free for research/personal/portfolio use; check terms before any commercial use.

**Clean UI (hard requirement, same posture as Appendix A):** the demo exposes **only** a prompt box plus a Generate button → video out. Everything technical is fixed internally and **never shown**: inference steps, guidance scale, seed, resolution, fps, frame count, parameter counts. No numeric sliders, no model-size labels.

**Minimal additions (separate folder):**
```
video-dit/
└── app_t2v/
    ├── pipeline.py        # load CogVideoX-5b (T2V) via diffusers; offload + tiling; fixed defaults
    ├── gradio_app.py      # UI: prompt → Generate → video; no knobs
    └── kaggle_t2v.ipynb   # run on a free T4 (clone repo, pip install, launch)
```

**Run notes:** use diffusers `CogVideoXPipeline` with `torch_dtype=bfloat16`, `enable_sequential_cpu_offload()`, `vae.enable_tiling()`, and `vae.enable_slicing()` — same T4-fitting recipe as Appendix A. Hard-code sensible defaults out of the UI (e.g. `num_inference_steps=50`, `num_frames=49`, `guidance_scale=6`, `fps=8`).

**Done when:** you type a free-form prompt (no image) in the demo and get a coherent short clip back, with zero technical settings visible. (Optional: deploy to a HF Space — or merge into one demo with Appendix A so the same app does prompt→video, image→video, and prompt+image→video.)

---

## Appendix C — Companion app: open-source text→image + a unified prompt→image→video studio

> **Separate track.** Like Appendices A/B, this uses *pretrained* open-source models, not the from-scratch DiT. It adds the **text→image** capability and a **unified studio** that chains *prompt → high-quality still → animated video* — which produces better video on limited hardware than direct text→video, because a strong image model sets a crisp keyframe before animation. All open-source, all on a free 16 GB T4.

**Image model: `black-forest-labs/FLUX.1-schnell`.** Chosen as the best *fully open* (Apache-2.0, commercial-OK) text→image model that fits a T4: diffusers-native (`FluxPipeline`), 4-step inference, runs on 16 GB via `enable_sequential_cpu_offload()` + VAE tiling/slicing. Lighter/faster alternative: **SDXL base 1.0** (`stabilityai/stable-diffusion-xl-base-1.0`, OpenRAIL++) via `T2I_MODEL=sdxl` — fits the T4 comfortably with `enable_model_cpu_offload()`.

**Video stages reuse Appendix A/B** (CogVideoX-5b-I2V for animation). The studio loads stages **on demand and frees the previous one**, so the 12B image model and the 5B video model never sit in T4 memory at once.

**Decision record:**
- FLUX.1-**schnell** (not -dev) because schnell is Apache-2.0; -dev is non-commercial.
- Quality-vs-fit: FLUX = best open quality but tight/slow on T4 (offload streams layers); SDXL = great quality, comfortable + faster on T4. Default FLUX, one-env-var fallback to SDXL.
- **Length:** native CogVideoX clips are ~6s. Two animation backends (env `VIDEO_BACKEND`):
  - `cogvideox` (default) — **clip-chaining**: feed each clip's last frame as the next clip's start, then trim to the exact target (6/10/20/30s). Some identity drift accumulates over length.
  - `framepack` — **FramePack** (`lllyasviel/FramePackI2V_HY`, HunyuanVideo backbone) generates long video in **one smooth pass with no chaining seams**, on low VRAM (~6 GB+), via `HunyuanVideoFramepackPipeline`. This is the recommended path for clean ~10s+ output. Default output is **~10s**.

**Clean UI (same hard-requirement posture as A/B):** prompt box, optional image upload (animate your own), a length choice, and Generate. No steps/guidance/seed/resolution/fps/model knobs.

**Minimal additions (separate folders):**
```
video-dit/
├── app_t2i/                 # text→image only
│   ├── pipeline.py          # FLUX.1-schnell (or SDXL); offload; fixed defaults
│   ├── gradio_app.py        # UI: prompt → Generate → image; no knobs
│   └── kaggle_t2i.ipynb
└── app_studio/              # unified prompt → image → video (+ animate-your-image)
    ├── pipeline.py          # FLUX (t2i) + CogVideoX-I2V (i2v); on-demand load/free; clip-chaining + trim
    ├── framepack.py         # FramePack backend: smooth long I2V in one pass (VIDEO_BACKEND=framepack)
    ├── gradio_app.py        # UI: prompt / optional image / length (~6/10/20/30s) → Generate → image + video
    └── kaggle_studio.ipynb
```

**Run notes:** FLUX — `FluxPipeline.from_pretrained(..., torch_dtype=bfloat16)`, `enable_sequential_cpu_offload()`, `guidance_scale=0.0`, `num_inference_steps=4`, `max_sequence_length=256`. Studio chains `num_frames=49 @ 8fps` chunks (~6s each) for longer durations.

**Done when:** you type a prompt and get back both a high-quality image and a coherent video (or upload an image and get it animated), with zero technical settings visible, running on a free T4.
