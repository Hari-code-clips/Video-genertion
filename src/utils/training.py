"""Shared training utilities: device resolution, EMA, LR warmup, checkpointing."""

from __future__ import annotations

import copy
from pathlib import Path

import torch


def resolve_device(requested: str) -> torch.device:
    """Honor the config device, falling back to cpu when unavailable."""
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(precision: str, device: torch.device):
    """Return (use_amp, dtype) for autocast. MPS stays float32 (PRD §10)."""
    if device.type == "cuda" and precision in ("bf16", "fp16", "amp"):
        return True, (torch.bfloat16 if precision != "fp16" else torch.float16)
    return False, torch.float32


class EMA:
    """Exponential moving average of model weights (PRD §4, decay 0.9999)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(p)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, sd):
        self.shadow.load_state_dict(sd)


def warmup_lr(step: int, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return base_lr
    return base_lr * min(1.0, (step + 1) / warmup_steps)


def save_checkpoint(path, *, step, model, ema, optimizer, cfg) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "cfg": cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg),
        },
        path,
    )


def load_checkpoint(path, *, model, ema=None, optimizer=None, map_location="cpu") -> int:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if ema is not None and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt["ema"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("step", 0)


def latest_checkpoint(out_dir) -> Path | None:
    out_dir = Path(out_dir)
    latest = out_dir / "latest.pt"
    return latest if latest.exists() else None
