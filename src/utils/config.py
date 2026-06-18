"""YAML config loading with dot-access and CLI overrides.

The PRD requires everything to be config- and CLI-driven so the same code runs
on MPS (dev) and a T4 (training). Configs live in `config/*.yaml`; this module
loads one into a lightweight namespace that supports both attribute and item
access, plus `--key value` / `--a.b value` overrides from the command line.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """A dict that also allows attribute access, recursively.

    `cfg.model.width` and `cfg["model"]["width"]` are equivalent.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for key, value in list(self.items()):
            if isinstance(value, dict) and not isinstance(value, Config):
                self[key] = Config(value)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = Config(value) if isinstance(value, dict) else value

    def to_dict(self) -> dict:
        out: dict = {}
        for key, value in self.items():
            out[key] = value.to_dict() if isinstance(value, Config) else value
        return out


def _coerce(value: str) -> Any:
    """Parse a CLI string into bool/int/float/str (YAML-style)."""
    return yaml.safe_load(value)


def _set_nested(cfg: Config, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], Config):
            node[key] = Config()
        node = node[key]
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML config and apply `key=value` or `key value` overrides.

    Overrides use dotted keys for nesting, e.g. `model.width=256`.
    """
    path = Path(path)
    with path.open("r") as fh:
        data = yaml.safe_load(fh) or {}
    cfg = Config(data)

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got: {item!r}")
        key, _, raw = item.partition("=")
        _set_nested(cfg, key.strip(), _coerce(raw.strip()))
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Register `--config` and `--set key=value` on an argparse parser."""
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override config entries, e.g. --set model.width=256 train.lr=2e-4",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    return load_config(args.config, args.set)
