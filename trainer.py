"""Compatibility shim: training now lives in ``train.py``.

Prefer running ``python train.py`` (or calling :func:`train.main`) directly.
"""
from __future__ import annotations

from .train import main as _main


def train_from_config(cfg, device=None) -> None:
    _main(cfg)


__all__ = ["train_from_config"]