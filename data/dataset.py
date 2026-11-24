"""On-the-fly mel datasets for waveform reconstruction.

Two sources are supported:

* :class:`VocoderDataset` scans a directory for audio files.
* :class:`HFVocoderDataset` reads a HuggingFace ``datasets.Dataset`` row by row
  (the ``audio`` column or a ``wav_path`` column), which is handy for corpora
  such as ``ai4bharat/Rasa`` that are distributed as parquet shards.
"""
from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..audio import (
    load_audio,
    read_audio,
    read_audio_bytes,
    resample_audio,
    scan_audio_files,
)
from ..config import AudioConfig
from ..mel import MelSpectrogram

__all__ = [
    "AudioTooShortError",
    "AudioTooLongError",
    "VocoderDataset",
    "HFVocoderDataset",
    "load_hf_dataset",
    "load_local_dataset",
    "waveform_from_row",
]


class AudioTooShortError(RuntimeError):
    """Raised when a file has fewer frames than ``min_frames``."""


class AudioTooLongError(RuntimeError):
    """Raised when a file is longer than the configured maximum duration."""


# --------------------------------------------------------------------------- #
# HuggingFace helpers
# --------------------------------------------------------------------------- #
def load_hf_dataset(
    name: str,
    config: str | None = None,
    split: str | None = None,
    cache_dir: str | None = None,
    streaming: bool = False,
):
    """Thin wrapper around ``datasets.load_dataset`` with a helpful error."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "the 'datasets' package is required to read a HuggingFace dataset; "
            "install it with `pip install datasets`"
        ) from exc

    return load_dataset(
        name,
        config,
        split=split,
        cache_dir=cache_dir,
        streaming=streaming,
    )


def load_local_dataset(path: str | Path):
    """Load a dataset previously written with ``Dataset.save_to_disk``."""
    try:
        from datasets import load_from_disk  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "the 'datasets' package is required to read a saved dataset; "
            "install it with `pip install datasets`"
        ) from exc

    return load_from_disk(str(path))


def waveform_from_row(
    row: Mapping[str, Any],
    audio_column: str = "audio",
    path_column: str = "wav_path",
    sample_rate: int | None = None,
) -> tuple[torch.Tensor, str]:
    """Extract a mono waveform from one HF dataset row.

    ``audio_column`` may hold a decoded ``datasets.Audio`` dict (``array`` +
    ``sampling_rate``), an undecoded dict (``bytes`` + ``path``), a path string,
    or ``None``. Falls back to ``path_column`` when the audio column is empty.
    """
    path = str(row.get(path_column) or "")
    cell = row.get(audio_column) if audio_column in row else None

    if cell is not None:
        wav, sr = _decode_audio_cell(cell)
    elif path:
        wav, sr = read_audio(path)
    else:
        raise KeyError(
            f"row has neither a usable {audio_column!r} nor {path_column!r} column"
        )

    if sample_rate is not None and sr != sample_rate:
        wav = resample_audio(wav, sr, sample_rate)

    return wav.float().clamp_(-1.0, 1.0), path


def _decode_audio_cell(cell: Any) -> tuple[torch.Tensor, int]:
    if isinstance(cell, Mapping):
        array = cell.get("array")
        if array is not None:
            sr = cell.get("sampling_rate")
            if not sr:
                raise ValueError("decoded audio is missing 'sampling_rate'")
            return _array_to_waveform(array), int(sr)

        data = cell.get("bytes")
        if data:
            return read_audio_bytes(data)

        path = cell.get("path")
        if path:
            return read_audio(path)

        raise ValueError("audio dict has no 'array', 'bytes' or 'path' entry")

    if isinstance(cell, (str, Path)):
        return read_audio(cell)

    if isinstance(cell, np.ndarray):
        raise ValueError(
            "audio column is a bare numpy array with no sample rate; load the "
            "dataset with its Audio feature enabled so 'sampling_rate' is available"
        )

    raise TypeError(f"unsupported audio cell type: {type(cell)!r}")


def _array_to_waveform(array: Any) -> torch.Tensor:
    arr = np.asarray(array)
    if arr.dtype.kind in "iu":
        info = np.iinfo(arr.dtype)
        arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim > 1:
        # HF Audio stores mono as 1-D; for stereo assume the shorter axis is
        # channels (works for both (N, C) and (C, N)).
        axis = 1 if arr.shape[1] <= arr.shape[0] else 0
        arr = arr.mean(axis=axis)

    return torch.from_numpy(np.ascontiguousarray(arr).reshape(-1))


# --------------------------------------------------------------------------- #
# Shared crop / mel pipeline
# --------------------------------------------------------------------------- #
class _MelCropDataset(Dataset):
    """Alignment contract shared by all sources.

    Every item satisfies ``wav.numel() == mel.size(-1) * hop_length``. Mel
    frames are computed from the crop with ``center=True`` (one extra frame)
    and trimmed, so the decoder's ``T * 256`` output lines up sample-for-sample
    with the target waveform.
    """

    def __init__(
        self,
        audio_cfg: AudioConfig,
        segment_frames: int | None = None,
        random_crop: bool = True,
        min_frames: int = 1,
        max_frames: int | None = None,
        mel_mean: float | None = None,
        mel_std: float | None = None,
    ):
        self.audio_cfg = audio_cfg
        self.segment_frames = segment_frames
        self.random_crop = random_crop
        self.min_frames = int(min_frames)
        self.max_frames = max_frames
        self.mel_fn = MelSpectrogram(audio_cfg, mean=mel_mean, std=mel_std)
        self.mel_fn.eval()

        if segment_frames is not None and segment_frames < min_frames:
            raise ValueError("segment_frames must be >= min_frames")

    # Subclasses ------------------------------------------------------- #
    def _load_waveform(self, index: int) -> tuple[torch.Tensor, str]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    def __getitem__(self, index: int) -> dict:
        n = len(self)
        if n == 0:
            raise RuntimeError("dataset is empty")
        # Walk forward on unusable files instead of crashing the worker.
        for offset in range(n):
            i = (index + offset) % n
            try:
                wav, path = self._load_waveform(i)
                return self._prepare(wav, path)
            except (AudioTooShortError, AudioTooLongError):
                continue
        raise RuntimeError(f"none of the {n} audio files yielded a usable segment")

    def _prepare(self, wav: torch.Tensor, path: str) -> dict:
        hop = self.audio_cfg.hop_length
        wav = wav.reshape(-1)

        # Skip very long recordings (> 15 s) instead of cropping them.
        if wav.numel() > 15 * self.audio_cfg.sample_rate:
            raise AudioTooLongError(path)

        if self.max_frames is not None:
            wav = wav[..., : self.max_frames * hop + hop]

        if self.segment_frames is not None:
            want = self.segment_frames * hop
            if wav.numel() < want:
                if wav.numel() // hop < self.min_frames:
                    raise AudioTooShortError(path)
                wav = F.pad(wav, (0, want - wav.numel()))
            else:
                start = random.randint(0, wav.numel() - want) if self.random_crop else 0
                wav = wav[start : start + want]

        max_frames = wav.numel() // hop
        if max_frames < self.min_frames:
            raise AudioTooShortError(path)

        with torch.no_grad():
            mel = self.mel_fn(wav)                       # (n_mels, T_mel)

        frames = min(mel.size(-1), max_frames)
        mel = mel[:, :frames].contiguous()
        wav = wav[: frames * hop].contiguous()

        return {
            "mel": mel,
            "wav": wav.unsqueeze(0),                     # (1, frames * hop)
            "length": frames,                            # mel frames
            "path": path,
        }


# --------------------------------------------------------------------------- #
# Directory source
# --------------------------------------------------------------------------- #
class VocoderDataset(_MelCropDataset):
    """Loads audio files from a directory, optional random crops, (mel, wav)."""

    def __init__(
        self,
        root: str | Path,
        audio_cfg: AudioConfig,
        segment_frames: int | None = None,
        random_crop: bool = True,
        min_frames: int = 1,
        max_frames: int | None = None,
        mel_mean: float | None = None,
        mel_std: float | None = None,
        extensions: tuple[str, ...] = (".wav",),
    ):
        super().__init__(
            audio_cfg=audio_cfg,
            segment_frames=segment_frames,
            random_crop=random_crop,
            min_frames=min_frames,
            max_frames=max_frames,
            mel_mean=mel_mean,
            mel_std=mel_std,
        )

        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"audio directory not found: {root}")

        self.files = scan_audio_files(root, extensions)
        if not self.files:
            raise FileNotFoundError(
                f"no audio files with extensions {extensions} found under {root}"
            )

        self.root = root

    def __len__(self) -> int:
        return len(self.files)

    def _load_waveform(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.files[index]
        wav = load_audio(path, sample_rate=self.audio_cfg.sample_rate, mono=True)
        return wav, path


# --------------------------------------------------------------------------- #
# HuggingFace source
# --------------------------------------------------------------------------- #
class HFVocoderDataset(_MelCropDataset):
    """Reads waveforms from a HuggingFace ``Dataset`` (e.g. ``ai4bharat/Rasa``).

    The audio is resampled to ``audio_cfg.sample_rate`` on the fly, so 48 kHz
    corpora work without an offline conversion step. For faster epochs, cache
    pre-resampled WAVs and use :class:`VocoderDataset` instead.
    """

    def __init__(
        self,
        dataset,
        audio_cfg: AudioConfig,
        audio_column: str = "audio",
        path_column: str = "wav_path",
        segment_frames: int | None = None,
        random_crop: bool = True,
        min_frames: int = 1,
        max_frames: int | None = None,
        mel_mean: float | None = None,
        mel_std: float | None = None,
    ):
        super().__init__(
            audio_cfg=audio_cfg,
            segment_frames=segment_frames,
            random_crop=random_crop,
            min_frames=min_frames,
            max_frames=max_frames,
            mel_mean=mel_mean,
            mel_std=mel_std,
        )

        self.dataset = dataset
        self.audio_column = audio_column
        self.path_column = path_column

        if not hasattr(dataset, "column_names") and hasattr(dataset, "keys"):
            raise ValueError(
                "expected a single dataset split, got a DatasetDict; pass "
                "split='train' (or another split) to load_dataset"
            )

        columns = getattr(dataset, "column_names", None)
        if columns is not None and audio_column not in columns and path_column not in columns:
            raise ValueError(
                f"dataset has neither an {audio_column!r} nor a {path_column!r} column; "
                f"available columns: {columns}"
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def _load_waveform(self, index: int) -> tuple[torch.Tensor, str]:
        row = self.dataset[index]
        return waveform_from_row(
            row,
            audio_column=self.audio_column,
            path_column=self.path_column,
            sample_rate=self.audio_cfg.sample_rate,
        )
