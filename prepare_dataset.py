"""Pre-resample a saved HF audio dataset to 24 kHz mono WAV files."""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT.parent))
if _ROOT.name != "vocoder":
    sys.modules.setdefault("vocoder", importlib.import_module(_ROOT.name))

from vocoder.audio import read_audio, read_audio_bytes, resample_audio, save_audio
from vocoder.data.dataset import load_local_dataset


def _extract(row, audio_column: str):
    cell = row.get(audio_column)
    if isinstance(cell, dict):
        if cell.get("bytes"):
            return read_audio_bytes(cell["bytes"])
        if cell.get("path"):
            return read_audio(cell["path"])
    if isinstance(cell, str) and cell:
        return read_audio(cell)
    raise ValueError("row has no usable audio cell")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="saved HF dataset directory")
    parser.add_argument("--dst", required=True, help="output directory for WAV files")
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--audio-column", default="audio")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument("--min-seconds", type=float, default=0.35)
    parser.add_argument("--shard", type=int, default=1000, help="files per subdirectory")
    parser.add_argument("--limit", type=int, default=0, help="only process the first N rows")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    print(f"[load] {src}")
    dataset = load_local_dataset(src)
    n = len(dataset) if args.limit <= 0 else min(len(dataset), args.limit)
    print(f"[load] {len(dataset)} rows, processing {n}")

    counts = {"ok": 0, "too_long": 0, "too_short": 0, "error": 0}
    total_samples = 0
    started = time.time()

    def process(i: int) -> tuple[str, int]:
        try:
            wav, sr = _extract(dataset[i], args.audio_column)
        except Exception:
            return "error", 0
        seconds = wav.numel() / max(1, sr)
        if seconds > args.max_seconds:
            return "too_long", 0
        if seconds < args.min_seconds:
            return "too_short", 0
        if sr != args.sample_rate:
            wav = resample_audio(wav, sr, args.sample_rate)
        out = dst / f"{i // args.shard:05d}" / f"{i:07d}.wav"
        save_audio(out, wav, args.sample_rate)
        return "ok", int(wav.numel())

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for done, (status, samples) in enumerate(
            pool.map(process, range(n), chunksize=16), start=1
        ):
            counts[status] += 1
            total_samples += samples
            if done % 2000 == 0 or done == n:
                elapsed = time.time() - started
                rate = done / max(elapsed, 1e-6)
                print(
                    f"[{done}/{n}] ok={counts['ok']} long={counts['too_long']} "
                    f"short={counts['too_short']} err={counts['error']} "
                    f"({rate:.1f} rows/s, {elapsed / 60:.1f} min)",
                    flush=True,
                )

    hours = total_samples / args.sample_rate / 3600
    size_gb = sum(p.stat().st_size for p in dst.rglob("*.wav")) / 2**30
    print(
        f"[done] kept {counts['ok']} clips, {hours:.1f} h of audio, "
        f"{size_gb:.1f} GB under {dst}"
    )
    print(f"[done] skipped {counts['too_long']} long, {counts['too_short']} short, "
          f"{counts['error']} errors")


if __name__ == "__main__":
    main()
