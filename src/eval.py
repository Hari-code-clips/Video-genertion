"""Evaluation — FVD, per-frame FID, prompt-following accuracy (PRD §6).

- per-frame FID: InceptionV3 features over individual frames.
- FVD: Frechet distance over video features. Per PRD §6 the canonical extractor
  is I3D; we use torchvision's Kinetics-pretrained r3d_18 as an available,
  established 3D-CNN feature extractor (swap in I3D weights as a drop-in by
  replacing `VideoFeatureExtractor`). It is a metric, not the model.
- prompt-following: (a) digit-match via a small MNIST classifier; (b) motion-match
  via per-frame centroid trajectory vs the prompted compass direction.

Feature extractors and the FID/FVD framework are off-the-shelf metric components
(PRD §11 exception). Functions are usable standalone; `main()` wires a full run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.moving_mnist import DIRECTION_WORDS, velocity_direction_index  # noqa: E402


# ---------------------------------------------------------------------------
# Frechet distance
# ---------------------------------------------------------------------------

def frechet_distance(f_real: np.ndarray, f_gen: np.ndarray) -> float:
    """FID/FVD core: Frechet distance between two Gaussian-fit feature sets."""
    from scipy import linalg

    mu1, mu2 = f_real.mean(0), f_gen.mean(0)
    s1 = np.cov(f_real, rowvar=False)
    s2 = np.cov(f_gen, rowvar=False)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):       # older scipy returns (sqrt, errest)
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))


def _prep_rgb(x: torch.Tensor, size: int) -> torch.Tensor:
    """[N,1,H,W] in [-1,1] -> [N,3,size,size] in [0,1] for ImageNet/Kinetics nets."""
    x = (x + 1) / 2
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.repeat(1, 3, 1, 1).clamp(0, 1)


# ---------------------------------------------------------------------------
# Feature extractors
# ---------------------------------------------------------------------------

class InceptionFeatures:
    """InceptionV3 pool3 (2048-d) features for per-frame FID."""

    def __init__(self, device="cpu") -> None:
        from torchvision.models import Inception_V3_Weights, inception_v3

        self.device = device
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        net.fc = nn.Identity()
        self.net = net.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor, batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, frames.shape[0], batch):
            x = _prep_rgb(frames[i : i + batch].to(self.device), 299)
            x = (x - self.mean) / self.std
            out.append(self.net(x).cpu().numpy())
        return np.concatenate(out, 0)


class VideoFeatureExtractor:
    """Kinetics-pretrained r3d_18 features for FVD (I3D drop-in replacement)."""

    def __init__(self, device="cpu") -> None:
        from torchvision.models.video import R3D_18_Weights, r3d_18

        self.device = device
        net = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
        net.fc = nn.Identity()
        self.net = net.to(device).eval()
        self.mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

    @torch.no_grad()
    def __call__(self, clips: torch.Tensor, batch: int = 8) -> np.ndarray:
        """clips [N,T,1,H,W] in [-1,1] -> [N,512]."""
        out = []
        for i in range(0, clips.shape[0], batch):
            c = clips[i : i + batch].to(self.device)
            N, T = c.shape[:2]
            frames = _prep_rgb(c.reshape(N * T, 1, *c.shape[-2:]), 112)
            v = frames.reshape(N, T, 3, 112, 112).permute(0, 2, 1, 3, 4)   # [N,3,T,H,W]
            v = (v - self.mean) / self.std
            out.append(self.net(v).cpu().numpy())
        return np.concatenate(out, 0)


def compute_fid(real_frames, gen_frames, device="cpu") -> float:
    feat = InceptionFeatures(device)
    return frechet_distance(feat(real_frames), feat(gen_frames))


def compute_fvd(real_clips, gen_clips, device="cpu") -> float:
    feat = VideoFeatureExtractor(device)
    return frechet_distance(feat(real_clips), feat(gen_clips))


# ---------------------------------------------------------------------------
# Prompt-following: digit-match (classifier) + motion-match (centroid)
# ---------------------------------------------------------------------------

class MNISTClassifier(nn.Module):
    def __init__(self, resolution: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * (resolution // 4) ** 2, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def train_mnist_classifier(resolution=32, digit_size=16, canvas_size=32,
                           steps=600, device="cpu", path="runs/mnist_clf.pt"):
    """Train (or load) a small classifier on digits rendered like the eval frames."""
    from src.data.moving_mnist import MovingMNIST
    clf = MNISTClassifier(resolution).to(device)
    p = Path(path)
    if p.exists():
        clf.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        return clf.eval()
    ds = MovingMNIST(frames=1, canvas_size=canvas_size, digit_size=digit_size, seed=7)
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    it = iter(ds)
    clf.train()
    for _ in range(steps):
        batch = [next(it) for _ in range(64)]
        x = torch.stack([b[0][0] for b in batch]).to(device)       # [B,1,H,W]
        y = torch.tensor([b[1] for b in batch], device=device)
        loss = F.cross_entropy(clf(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clf.state_dict(), p)
    return clf.eval()


@torch.no_grad()
def digit_match_accuracy(clips, target_digits, classifier, device="cpu") -> float:
    """Run the classifier per frame; majority-vote the digit; compare to target."""
    clf = classifier.to(device).eval()
    correct = 0
    for clip, target in zip(clips, target_digits):
        logits = clf(clip.to(device))                  # [T,10]
        pred = logits.softmax(-1).mean(0).argmax().item()
        correct += int(pred == target)
    return correct / max(len(target_digits), 1)


def estimate_direction(clip: torch.Tensor) -> int:
    """Centroid trajectory -> compass-direction index (matches the caption grammar)."""
    frames = ((clip + 1) / 2).clamp(0, 1)[:, 0]        # [T,H,W]
    T, H, W = frames.shape
    ys, xs = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    cxs, cys = [], []
    for t in range(T):
        m = frames[t]
        s = m.sum().clamp(min=1e-6)
        cxs.append(float((m * xs).sum() / s))
        cys.append(float((m * ys).sum() / s))
    # average displacement (velocity) across frames
    vx = float(np.mean(np.diff(cxs))) if T > 1 else 0.0
    vy = float(np.mean(np.diff(cys))) if T > 1 else 0.0
    return velocity_direction_index(vx, vy)


def motion_match_accuracy(clips, target_directions) -> float:
    correct = sum(int(estimate_direction(c) == d) for c, d in zip(clips, target_directions))
    return correct / max(len(target_directions), 1)


def _self_test():
    """Smoke check that the metric plumbing runs on random tensors."""
    real = torch.randn(40, 1, 32, 32).tanh()
    gen = torch.randn(40, 1, 32, 32).tanh()
    print("frechet_distance(random):", round(frechet_distance(
        np.random.randn(40, 16), np.random.randn(40, 16)), 3))
    clip = torch.full((8, 1, 32, 32), -1.0)
    clip[:, 0, 10:14, torch.arange(8) + 5] = 1.0     # a blob moving right
    print("estimate_direction(moving right):", DIRECTION_WORDS[estimate_direction(clip)])


# ---------------------------------------------------------------------------
# Full eval run (PRD §6) — wires the metrics above against generated clips
# ---------------------------------------------------------------------------

_DIRECTION_INDEX = {w: i for i, w in enumerate(DIRECTION_WORDS)}


def _caption_direction_index(caption: str) -> int | None:
    """Recover the prompted compass-direction index from a closed-grammar caption."""
    for tok in caption.replace(",", " ").split():
        if tok in _DIRECTION_INDEX:
            return _DIRECTION_INDEX[tok]
    return None


@torch.no_grad()
def _generate_matching(sampler, eval_set, *, mode, steps, batch, device):
    """Generate one clip per eval entry, conditioned to match its (digit, caption).

    `class` mode conditions on the label via adaLN; `text` mode conditions on the
    caption via cross-attention (so the prompted direction is testable). Returns a
    tensor [N, T, C, H, W] aligned with `eval_set`.
    """
    from src.diffusion.gaussian_diffusion import GuidanceWeights

    d, m = sampler.cfg.data, sampler.cfg.model
    T, C, H = d.frames, d.channels, d.resolution
    ev = sampler.cfg.eval
    out = []
    for i in range(0, len(eval_set), batch):
        chunk = eval_set[i : i + batch]
        b = len(chunk)
        shape = (b, T, C, H, H)
        gw = GuidanceWeights()

        labels = text_emb = text_null = None
        if mode == "class":
            labels = torch.tensor([e[1] for e in chunk], device=device)
            gw.w_class = float(ev.guidance_w)
        else:  # text
            if sampler.text_enc is None:
                raise SystemExit("text mode needs model.use_text=true in the config")
            captions = [e[2] for e in chunk]
            text_emb, _ = sampler.text_enc.encode(captions)
            text_null, _ = sampler.text_enc.null_embedding(b)
            gw.w_text = float(ev.guidance_w_text)

        clips = sampler.diffusion.ddim_sample(
            sampler.model, shape, steps=steps,
            labels=labels, text_emb=text_emb, text_null=text_null,
            guidance=gw, device=device,
        )
        out.append(clips.cpu())
        print(f"  generated {min(i + b, len(eval_set))}/{len(eval_set)}", flush=True)
    return torch.cat(out, 0)


def run_eval(cfg, ckpt, *, mode="text", num_clips=128, steps=None, use_ema=True,
             metric_device="cpu", out_path=None) -> dict:
    """Generate clips for the fixed eval set and report FVD / FID / prompt-following."""
    from src.data.moving_mnist import build_eval_set
    from src.sample import VideoDiTSampler

    sampler = VideoDiTSampler(cfg, ckpt, use_ema=use_ema)
    device = sampler.device
    steps = steps or cfg.diffusion.sampler_steps
    d = cfg.data

    print(f"building fixed eval set ({num_clips} clips, seed=12345) ...", flush=True)
    eval_set = build_eval_set(
        num_clips=num_clips, frames=d.frames, canvas_size=d.canvas_size,
        digit_size=d.digit_size, margin=d.margin,
    )
    real = torch.stack([e[0] for e in eval_set])               # [N,T,C,H,W]
    target_digits = [e[1] for e in eval_set]

    print(f"sampling {num_clips} clips ({mode} mode, {steps} DDIM steps) ...", flush=True)
    gen = _generate_matching(sampler, eval_set, mode=mode, steps=steps,
                             batch=cfg.train.batch_size, device=device)

    print("computing metrics ...", flush=True)
    N, T = real.shape[:2]
    real_frames = real.reshape(N * T, *real.shape[2:])
    gen_frames = gen.reshape(N * T, *gen.shape[2:])

    results = {
        "mode": mode, "num_clips": N, "steps": steps,
        "fvd": compute_fvd(real, gen, device=metric_device),
        "fid": compute_fid(real_frames, gen_frames, device=metric_device),
    }

    clf = train_mnist_classifier(
        resolution=d.resolution, digit_size=d.digit_size,
        canvas_size=d.canvas_size, device=metric_device,
    )
    results["digit_match"] = digit_match_accuracy(gen, target_digits, clf, device=metric_device)

    if mode == "text":
        target_dirs = [_caption_direction_index(e[2]) for e in eval_set]
        pairs = [(c, dd) for c, dd in zip(gen, target_dirs) if dd is not None]
        if pairs:
            results["motion_match"] = motion_match_accuracy(
                [c for c, _ in pairs], [dd for _, dd in pairs])

    print("\n=== eval results ===")
    print(f"  FVD (r3d_18):        {results['fvd']:.2f}")
    print(f"  per-frame FID:       {results['fid']:.2f}")
    print(f"  digit-match acc:     {results['digit_match'] * 100:.1f}%")
    if "motion_match" in results:
        print(f"  motion-match acc:    {results['motion_match'] * 100:.1f}%")
    if N < 512:
        print(f"  note: N={N} < feature dim -> FVD/FID are noisy; the small/T4 run "
              f"with num_clips={cfg.eval.num_clips} is the real metric.")

    if out_path:
        import json
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(results, indent=2))
        print(f"  wrote {out_path}")
    return results


def main() -> None:
    import argparse

    from src.utils.config import add_config_args, config_from_args

    # `--self-test` is a standalone metric smoke check: no config/ckpt needed.
    if "--self-test" in sys.argv:
        _self_test()
        return

    parser = argparse.ArgumentParser(description="VideoDiT evaluation (PRD §6)")
    add_config_args(parser)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--mode", choices=["class", "text"], default="text")
    parser.add_argument("--num-clips", type=int, default=128,
                        help="held-out clips to score (default 128 for local; "
                             "use config eval.num_clips for the real metric)")
    parser.add_argument("--steps", type=int, default=None, help="DDIM steps")
    parser.add_argument("--no-ema", action="store_true", help="score raw weights, not EMA")
    parser.add_argument("--metric-device", default="cpu",
                        help="device for FID/FVD/classifier nets (cpu is safest on MPS)")
    parser.add_argument("--out", default=None, help="write results json here")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if not args.ckpt:
        parser.error("--ckpt is required (unless --self-test)")

    cfg = config_from_args(args)
    run_eval(cfg, args.ckpt, mode=args.mode, num_clips=args.num_clips,
             steps=args.steps, use_ema=not args.no_ema,
             metric_device=args.metric_device, out_path=args.out)


if __name__ == "__main__":
    main()
