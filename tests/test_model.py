"""Shape & sanity tests for the model and diffusion (Phases 1–2.75)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.diffusion.gaussian_diffusion import (  # noqa: E402
    GaussianDiffusion, GuidanceWeights, build_frame_input, sample_given_masks,
)
from src.diffusion.schedule import NoiseSchedule  # noqa: E402
from src.models.patch_embed import PatchEmbed  # noqa: E402
from src.models.video_dit import VideoDiT, VideoDiTConfig  # noqa: E402


def tiny_cfg(**kw):
    base = dict(resolution=16, frames=4, channels=1, patch=4, width=32,
                depth=2, n_heads=4, num_classes=10, text_dim=8)
    base.update(kw)
    return VideoDiTConfig(**base)


# --- patch embed roundtrip -------------------------------------------------

def test_patchify_unpatchify_roundtrip():
    pe = PatchEmbed(resolution=16, patch=4, in_channels=2, dim=32, frames=4)
    x = torch.randn(2, 4, 2, 16, 16)
    patches = pe.patchify(x)
    assert patches.shape == (2, 4, 16, 2 * 16)   # N=16, patch_dim=2*4*4=32
    # unpatchify of the same layout (1-channel) must restore [B,T,C,H,W]
    pe1 = PatchEmbed(resolution=16, patch=4, in_channels=1, dim=32, frames=4)
    x1 = torch.randn(2, 4, 1, 16, 16)
    recon = pe1.unpatchify(pe1.patchify(x1), out_channels=1)
    assert torch.allclose(recon, x1, atol=1e-5)


# --- model forward ---------------------------------------------------------

def test_model_forward_full():
    cfg = tiny_cfg(use_frame_cond=True, use_temporal=True, use_text=True)
    model = VideoDiT(cfg)
    B = 2
    x = torch.randn(B, cfg.frames, cfg.in_channels, cfg.resolution, cfg.resolution)
    t = torch.randint(0, 1000, (B,))
    labels = torch.randint(0, 10, (B,))
    text = torch.randn(B, 5, cfg.text_dim)
    out = model(x, t, labels, text)
    assert out.shape == (B, cfg.frames, cfg.channels, cfg.resolution, cfg.resolution)


def test_model_spatial_only_and_no_text():
    cfg = tiny_cfg(use_frame_cond=False, use_temporal=False, use_text=False)
    model = VideoDiT(cfg)
    B = 2
    x = torch.randn(B, cfg.frames, cfg.channels, cfg.resolution, cfg.resolution)
    out = model(x, torch.zeros(B, dtype=torch.long), torch.randint(0, 10, (B,)))
    assert out.shape == x.shape


def test_adaln_zero_is_identity_eps_at_init():
    # zero-init gates -> at init the network output is ~0 (pure passthrough of head)
    cfg = tiny_cfg()
    model = VideoDiT(cfg)
    x = torch.randn(1, cfg.frames, cfg.in_channels, cfg.resolution, cfg.resolution)
    out = model(x, torch.zeros(1, dtype=torch.long))
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


# --- frame conditioning ----------------------------------------------------

def test_build_frame_input_channels_and_given():
    x_t = torch.randn(2, 4, 1, 16, 16)
    x0 = torch.randn(2, 4, 1, 16, 16)
    given = torch.zeros(2, 4, dtype=torch.bool)
    given[:, 0] = True
    inp = build_frame_input(x_t, x0, given)
    assert inp.shape == (2, 4, 3, 16, 16)        # 2C+1
    # clean frame copied into c_frames slot only where given
    assert torch.allclose(inp[:, 0, 1], x0[:, 0, 0])
    assert torch.allclose(inp[:, 1, 1], torch.zeros_like(x0[:, 1, 0]))
    assert torch.all(inp[:, 0, 2] == 1.0) and torch.all(inp[:, 1, 2] == 0.0)


def test_sample_given_masks_modes():
    g = torch.Generator().manual_seed(0)
    masks = sample_given_masks(2000, 4, (0.5, 0.4, 0.1), generator=g)
    # whole-clip clips have no given frames; i2v has frame0; interp has 0 and last
    counts = masks.sum(dim=1)
    assert set(counts.tolist()) <= {0, 1, 2}


# --- diffusion loss + sampler ----------------------------------------------

def test_training_loss_scalar_and_finite():
    cfg = tiny_cfg()
    model = VideoDiT(cfg)
    diff = GaussianDiffusion(NoiseSchedule(1000), use_frame_cond=True)
    x0 = torch.randn(2, cfg.frames, 1, cfg.resolution, cfg.resolution)
    labels = torch.randint(0, 10, (2,))
    text = torch.randn(2, 5, cfg.text_dim)
    text_null = torch.zeros_like(text)
    loss = diff.training_loss(model, x0, labels=labels, text_emb=text, text_null=text_null,
                              generator=torch.Generator().manual_seed(0))
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()  # gradients flow
    assert any(p.grad is not None for p in model.parameters())


def test_ddim_sample_shapes_unguided_and_guided():
    cfg = tiny_cfg()
    model = VideoDiT(cfg)
    diff = GaussianDiffusion(NoiseSchedule(1000), use_frame_cond=True)
    shape = (2, cfg.frames, 1, cfg.resolution, cfg.resolution)
    g = torch.Generator().manual_seed(0)
    out = diff.ddim_sample(model, shape, steps=4, generator=g)
    assert out.shape == shape and torch.isfinite(out).all()

    labels = torch.randint(0, 10, (2,))
    text = torch.randn(2, 5, cfg.text_dim)
    given = torch.zeros(2, cfg.frames, dtype=torch.bool); given[:, 0] = True
    cond_frames = torch.randn(shape).tanh()   # valid pixel range [-1,1]
    out2 = diff.ddim_sample(
        model, shape, steps=4, labels=labels, text_emb=text, text_null=torch.zeros_like(text),
        cond_frames=cond_frames, given=given,
        guidance=GuidanceWeights(w_class=2.0, w_text=4.0, w_frame=1.5),
        generator=torch.Generator().manual_seed(0),
    )
    assert out2.shape == shape and torch.isfinite(out2).all()
    # given frame pinned exactly to the supplied clean frame
    assert torch.allclose(out2[:, 0], cond_frames[:, 0], atol=1e-4)
