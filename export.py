"""Export the generator weights from a TamilTTS-TinyCodec training checkpoint as a standalone file.

Drops the discriminator, optimizer states, schedulers and code hit counters, so
the result is just ``state_dict`` of :class:`tinycodec.model.AudioCodec` plus a
copy of ``config.json`` next to it (which ``infer.py`` picks up automatically).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch

__all__ = ["export"]


def export(checkpoint: str | Path, out: str | Path, config: str | Path | None = None) -> Path:
    """Write ``<out>/generator.pt`` holding only the generator weights."""
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    generator = state.get("generator", state)
    if not isinstance(generator, dict):
        raise ValueError(f"{checkpoint} does not contain a generator state dict")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "generator.pt"
    torch.save({k: v for k, v in generator.items()}, target)

    config_path = Path(config) if config else checkpoint.parent / "config.json"
    if config_path.exists():
        shutil.copyfile(config_path, out / "config.json")
    else:
        print(f"[warn] no config.json at {config_path}; infer.py will need --config")

    n = sum(v.numel() for v in generator.values())
    size = target.stat().st_size / 1e6
    print(f"[export] {checkpoint.name} -> {target} ({n / 1e6:.2f}M params, {size:.1f} MB)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="training checkpoint (.pt)")
    parser.add_argument("--out", default=None, help="output directory (default: <checkpoint dir>/export)")
    parser.add_argument("--config", default=None, help="config.json (default: next to the checkpoint)")
    args = parser.parse_args()

    out = args.out or str(Path(args.checkpoint).parent / "export")
    export(args.checkpoint, out, args.config)


if __name__ == "__main__":
    main()
