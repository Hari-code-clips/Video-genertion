"""Gaussian diffusion: masked training loss + DDIM sampler + multi-signal CFG.

PRD §3.7, §4. eps-prediction MSE over non-given frames; frame-mode randomization
(whole-clip / image->video / interpolation) builds the `2C+1` conditioning input;
independent CFG drops for class/text/frame. Sampling is deterministic DDIM with
composable classifier-free guidance over any subset of {class, text, frame}.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .schedule import NoiseSchedule

# frame modes
WHOLE, I2V, INTERP = 0, 1, 2


def sample_given_masks(
    batch: int, frames: int, probs, *, device=None, generator=None
) -> torch.Tensor:
    """Per-clip frame-mode -> boolean [B,T] mask of *given* (conditioning) frames."""
    probs_t = torch.tensor(probs, dtype=torch.float32)
    modes = torch.multinomial(probs_t, batch, replacement=True, generator=generator)
    given = torch.zeros(batch, frames, dtype=torch.bool)
    given[modes == I2V, 0] = True
    given[modes == INTERP, 0] = True
    given[modes == INTERP, frames - 1] = True
    return given.to(device) if device is not None else given


def build_frame_input(
    x_t: torch.Tensor, x0: torch.Tensor, given: torch.Tensor
) -> torch.Tensor:
    """Channel-concat [x_t | clean-given-frames | mask] -> [B,T,2C+1,H,W] (§3.7)."""
    B, T, C, H, W = x_t.shape
    m = given.view(B, T, 1, 1, 1).to(x_t.dtype)
    c_frames = x0 * m
    mask_plane = m.expand(B, T, 1, H, W)
    return torch.cat([x_t, c_frames, mask_plane], dim=2)


@dataclass
class GuidanceWeights:
    w_class: float = 0.0
    w_text: float = 0.0
    w_frame: float = 0.0


class GaussianDiffusion:
    def __init__(self, schedule: NoiseSchedule, *, use_frame_cond: bool = True) -> None:
        self.schedule = schedule
        self.use_frame_cond = use_frame_cond

    # ---- model input assembly ------------------------------------------------
    def _model_input(self, x_t, x0, given):
        if not self.use_frame_cond:
            return x_t
        if given is None:
            given = torch.zeros(x_t.shape[0], x_t.shape[1], dtype=torch.bool, device=x_t.device)
        return build_frame_input(x_t, x0, given)

    # ---- training ------------------------------------------------------------
    def training_loss(
        self,
        model,
        x0: torch.Tensor,                     # [B,T,C,H,W]
        *,
        labels: torch.Tensor | None = None,
        text_emb: torch.Tensor | None = None,
        text_null: torch.Tensor | None = None,
        frame_mode_probs=(0.5, 0.4, 0.1),
        p_uncond: float = 0.1,
        p_uncond_text: float = 0.1,
        p_uncond_frame: float = 0.1,
        min_snr_gamma: float = 5.0,
        generator=None,
    ) -> torch.Tensor:
        B, T, C, H, W = x0.shape
        device = x0.device
        t = self.schedule.sample_timesteps(B, device=device, generator=generator)
        x_t, noise = self.schedule.q_sample(x0, t)

        # frame-mode randomization (only meaningful with frame conditioning)
        if self.use_frame_cond:
            given = sample_given_masks(B, T, frame_mode_probs, device=device, generator=generator)
            drop_frame = torch.rand(B, device=device, generator=generator) < p_uncond_frame
            given[drop_frame] = False                       # frame-CFG drop
        else:
            given = torch.zeros(B, T, dtype=torch.bool, device=device)

        # class-CFG drop
        if labels is not None:
            drop_c = torch.rand(B, device=device, generator=generator) < p_uncond
            labels = labels.clone()
            labels[drop_c] = model.null_class

        # text-CFG drop
        if text_emb is not None and text_null is not None:
            drop_t = torch.rand(B, device=device, generator=generator) < p_uncond_text
            text_emb = torch.where(drop_t.view(B, 1, 1), text_null, text_emb)

        model_in = self._model_input(x_t, x0, given)
        pred = model(model_in, t, labels, text_emb)

        # per-sample eps-MSE over non-given frames only (§3.7)
        w = (~given).to(pred.dtype).view(B, T, 1, 1, 1)
        sq = ((pred - noise) ** 2 * w).flatten(1).sum(1)
        denom = w.flatten(1).sum(1) * C * H * W
        per_sample = sq / denom.clamp(min=1.0)                  # [B]

        # Min-SNR-gamma weighting (Hang et al. 2023): balances loss across
        # timesteps so mid/high-t structure-forming steps aren't under-weighted.
        if min_snr_gamma and min_snr_gamma > 0:
            abar_t = self.schedule.alpha_bar.to(device)[t]
            snr = abar_t / (1 - abar_t).clamp(min=1e-8)
            weight = snr.clamp(max=min_snr_gamma) / snr.clamp(min=1e-8)
            per_sample = per_sample * weight
        return per_sample.mean()

    # ---- sampling ------------------------------------------------------------
    @torch.no_grad()
    def ddim_sample(
        self,
        model,
        shape,                                # (B,T,C,H,W)
        *,
        steps: int = 50,
        labels: torch.Tensor | None = None,
        text_emb: torch.Tensor | None = None,
        text_null: torch.Tensor | None = None,     # empty-prompt embedding (uncond text)
        cond_frames: torch.Tensor | None = None,   # [B,T,C,H,W] clean, used where given
        given: torch.Tensor | None = None,         # [B,T] bool
        guidance: GuidanceWeights | None = None,
        pin_frames: bool = True,
        device="cpu",
        generator=None,
    ) -> torch.Tensor:
        B, T, C, H, W = shape
        guidance = guidance or GuidanceWeights()
        sched = self.schedule
        x = torch.randn(shape, device=device, generator=generator)

        if given is None:
            given = torch.zeros(B, T, dtype=torch.bool, device=device)
        if cond_frames is None:
            cond_frames = torch.zeros(shape, device=device)

        # build the set of conditioning "variants" to evaluate for composed CFG
        null_labels = torch.full((B,), model.null_class, dtype=torch.long, device=device)
        no_given = torch.zeros(B, T, dtype=torch.bool, device=device)
        # unconditional text must match training (empty-prompt embedding, not zeros)
        text_off = None
        if text_emb is not None:
            text_off = text_null if text_null is not None else torch.zeros_like(text_emb)

        # each variant: (label, text, given_mask, weight_key)
        variants = [("uncond", null_labels, text_off, no_given)]
        if labels is not None and guidance.w_class > 0:
            variants.append(("class", labels, text_off, no_given))
        if text_emb is not None and guidance.w_text > 0:
            variants.append(("text", null_labels, text_emb, no_given))
        if guidance.w_frame > 0 and given.any():
            variants.append(("frame", null_labels, text_off, given))
        # the "full" conditional path actually used when no guidance is requested
        cond_label = labels if labels is not None else null_labels
        cond_text = text_emb if text_emb is not None else text_off
        unguided = len(variants) == 1

        steps_seq = torch.linspace(sched.timesteps - 1, 0, steps).round().long().tolist()
        for i, t_cur in enumerate(steps_seq):
            t_prev = steps_seq[i + 1] if i + 1 < len(steps_seq) else 0
            tb = torch.full((B,), t_cur, dtype=torch.long, device=device)

            # inpainting-style pinning: re-noise known frames to the current level
            if pin_frames and given.any():
                x_known, _ = sched.q_sample(cond_frames, tb)
                gm = given.view(B, T, 1, 1, 1)
                x = torch.where(gm, x_known, x)

            if unguided:
                model_in = self._model_input(x, cond_frames, given)
                eps = model(model_in, tb, cond_label, cond_text)
            else:
                # batch all variants through one forward pass
                xs, ts, lbls, txts = [], [], [], []
                for _, lab, txt, gmask in variants:
                    xs.append(self._model_input(x, cond_frames, gmask))
                    ts.append(tb)
                    lbls.append(lab)
                    txts.append(txt if txt is not None else None)
                x_in = torch.cat(xs, 0)
                t_in = torch.cat(ts, 0)
                l_in = torch.cat(lbls, 0)
                txt_in = torch.cat([t for t in txts], 0) if text_emb is not None else None
                eps_all = model(x_in, t_in, l_in, txt_in).chunk(len(variants), 0)
                names = [v[0] for v in variants]
                eps = eps_all[names.index("uncond")].clone()
                for name, e in zip(names, eps_all):
                    if name == "class":
                        eps = eps + guidance.w_class * (e - eps_all[0])
                    elif name == "text":
                        eps = eps + guidance.w_text * (e - eps_all[0])
                    elif name == "frame":
                        eps = eps + guidance.w_frame * (e - eps_all[0])

            # DDIM deterministic update (eta = 0)
            abar_t = sched.alpha_bar.to(device)[t_cur].clamp(min=1e-8)
            abar_p = sched.alpha_bar.to(device)[t_prev] if i + 1 < len(steps_seq) else torch.tensor(1.0, device=device)
            x0_pred = ((x - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()).clamp(-1, 1)
            # recompute eps to stay consistent with the clamped x0 (IDDPM/DiT) — without
            # this the clamp throws the trajectory off-manifold and sampling -> noise.
            eps = (x - abar_t.sqrt() * x0_pred) / (1 - abar_t).sqrt()
            x = abar_p.sqrt() * x0_pred + (1 - abar_p).sqrt() * eps

        if given.any():  # pin final output to the exact given frames
            gm = given.view(B, T, 1, 1, 1)
            x = torch.where(gm, cond_frames, x)
        return x.clamp(-1, 1)
