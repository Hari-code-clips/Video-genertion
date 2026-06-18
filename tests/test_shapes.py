"""Phase 0 shape & sanity tests (PRD §8, Phase 0 acceptance).

Covers the data generator (shapes/range/captions) and the forward diffusion
(`q_sample`). Uses synthetic digits so the suite runs offline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.moving_mnist import (  # noqa: E402
    MovingMNIST, all_captions, build_caption, collate,
    velocity_direction_index, _synthetic_digits,
)
from src.diffusion.schedule import NoiseSchedule, cosine_alpha_bar  # noqa: E402

DIGITS = _synthetic_digits()  # offline source shared across tests


def make_ds(frames=8, canvas=32, digit=16):
    return MovingMNIST(frames=frames, canvas_size=canvas, digit_size=digit,
                       seed=0, digits=DIGITS)


# --- data ------------------------------------------------------------------

def test_clip_shape_and_range():
    ds = make_ds(frames=8, canvas=32, digit=16)
    clip, label, caption = next(iter(ds))
    assert clip.shape == (8, 1, 32, 32)
    assert clip.min() >= -1.0 - 1e-5 and clip.max() <= 1.0 + 1e-5
    assert -1.0 <= clip.min() and clip.max() <= 1.0
    assert 0 <= label <= 9
    assert isinstance(caption, str) and len(caption) > 0


def test_pixels_actually_span_range():
    # a placed digit -> some pixels near +1 (white), background near -1 (black)
    ds = make_ds()
    clip, _, _ = next(iter(ds))
    assert clip.max() > 0.0          # some bright pixels
    assert clip.min() < -0.5         # black background


def test_collate_batches_correctly():
    ds = make_ds(frames=8, canvas=32, digit=16)
    it = iter(ds)
    batch = [next(it) for _ in range(4)]
    clips, labels, captions = collate(batch)
    assert clips.shape == (4, 8, 1, 32, 32)
    assert labels.shape == (4,) and labels.dtype == torch.long
    assert len(captions) == 4 and all(isinstance(c, str) for c in captions)


def test_bug_guard_digit_must_fit():
    import pytest
    with pytest.raises(ValueError):
        MovingMNIST(canvas_size=32, digit_size=32, margin=2, digits=DIGITS)


def test_caption_grammar_closed_and_sane():
    caps = all_captions()
    # 10 digits * 8 dirs * 2 speeds * 2 bounced = 320 distinct captions
    assert len(caps) == 320
    assert len(set(caps)) == 320
    assert build_caption(7, velocity_direction_index(-1.0, -1.0), False, False) == \
        "a seven moving slowly up-left"
    assert build_caption(8, 0, True, True) == "an eight moving quickly right, bouncing"


def test_direction_mapping():
    assert velocity_direction_index(1.0, 0.0) == 0     # right
    assert velocity_direction_index(0.0, -1.0) == 2    # up (screen)
    assert velocity_direction_index(-1.0, 0.0) == 4    # left
    assert velocity_direction_index(0.0, 1.0) == 6     # down


def test_eval_set_is_deterministic():
    from src.data.moving_mnist import build_eval_set
    a = build_eval_set(8, seed=42, digits=DIGITS)
    b = build_eval_set(8, seed=42, digits=DIGITS)
    assert torch.equal(a[0][0], b[0][0])
    assert [x[2] for x in a] == [x[2] for x in b]


# --- diffusion -------------------------------------------------------------

def test_alpha_bar_monotone_and_bounded():
    ab = cosine_alpha_bar(1000)
    assert ab.shape == (1000,)
    assert ab[0] <= 1.0 and ab[0] > 0.9        # near-clean at t=0
    assert ab[-1] < 0.05                        # near-pure-noise at t=T-1
    assert torch.all(ab[1:] <= ab[:-1] + 1e-6)  # non-increasing


def test_q_sample_shape_and_reconstruction():
    sched = NoiseSchedule(1000)
    x0 = torch.randn(3, 8, 1, 32, 32)
    t = torch.tensor([0, 500, 999])
    noise = torch.randn_like(x0)
    xt, returned = sched.q_sample(x0, t, noise)
    assert xt.shape == x0.shape
    assert torch.equal(returned, noise)
    # at t=0, abar≈1 -> x_t ≈ x0
    assert torch.allclose(xt[0], x0[0], atol=5e-2)


def test_q_sample_t0_close_clean_tT_close_noise():
    sched = NoiseSchedule(1000)
    x0 = torch.ones(1, 4, 1, 16, 16)
    noise = torch.randn_like(x0)
    near_clean, _ = sched.q_sample(x0, torch.tensor([0]), noise)
    near_noise, _ = sched.q_sample(x0, torch.tensor([999]), noise)
    assert (near_clean - x0).abs().mean() < (near_noise - x0).abs().mean()
