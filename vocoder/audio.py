"""Audio I/O helpers with a dependency-free WAV fallback."""

from __future__ import annotations

import json
import math
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

__all__ = [
    "load_audio",
    "read_audio",
    "read_audio_bytes",
    "save_audio",
    "resample_audio",
    "scan_audio_files",
    "load_mel_stats",
    "compute_mel_stats",
]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_wav_stdlib(path: str | Path | BytesIO) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path) if not hasattr(path, "read") else path, "rb") as f:
        n_channels = f.getnchannels()
        sampwidth = f.getsampwidth()
        sr = f.getframerate()
        n_frames = f.getnframes()
        comptype = f.getcomptype()
        raw = f.readframes(n_frames)

    if comptype != "NONE":
        raise ValueError(f"unsupported WAV compression {comptype!r} in {path}")

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        data = v.astype(np.float32) / float(1 << 23)
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"unsupported sample width {sampwidth} in {path}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data.astype(np.float32), int(sr)


def _read_with_ffmpeg(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode audio through the ``ffmpeg`` CLI (catch-all format fallback)."""
    import shutil
    import subprocess
    import tempfile

    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg executable not found on PATH")

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "decoded.wav"
        cmd = [
            exe, "-y", "-v", "error", "-i", str(path), "-vn",
            "-c:a", "pcm_s16le", str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(
                f"ffmpeg could not decode {path}: {proc.stderr.strip() or 'unknown error'}"
            )
        return _read_wav_stdlib(out)


def _read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    # 1. libsndfile via soundfile (fast path, limited to its supported formats).
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data.astype(np.float32), int(sr)
    except ImportError:
        pass
    except Exception:
        # soundfile is installed but cannot decode this format (e.g. M4A).
        pass

    # 2. torchaudio.
    try:
        import torchaudio  # type: ignore

        wav, sr = torchaudio.load(str(path))
        return wav.mean(dim=0).numpy().astype(np.float32), int(sr)
    except ImportError:
        pass
    except Exception:
        pass

    # 3. ffmpeg (covers AAC/M4A/MP4 and anything else it supports).
    try:
        return _read_with_ffmpeg(path)
    except Exception:
        pass

    # 4. stdlib wave (uncompressed PCM WAV only).
    try:
        return _read_wav_stdlib(path)
    except Exception as exc:
        raise ValueError(
            f"Could not decode audio file {path!r} with soundfile, torchaudio, "
            "ffmpeg, or the stdlib WAV reader. Install ffmpeg or convert the "
            f"file to WAV/FLAC first. Last error: {exc}"
        ) from exc


def _sinc_resample(x: torch.Tensor, orig_sr: int, new_sr: int, taps: int = 16) -> torch.Tensor:
    """Windowed-sinc resampling fallback (only used without torchaudio)."""
    if orig_sr == new_sr:
        return x

    n = x.numel()
    out_len = int(round(n * new_sr / orig_sr))
    if out_len <= 0:
        return x[:0]

    t = torch.arange(out_len, dtype=torch.float64) * (orig_sr / new_sr)
    base = torch.floor(t).long()
    frac = t - base

    half = taps // 2
    offsets = torch.arange(-half + 1, half + 1, dtype=torch.float64)
    pos = base[:, None] + offsets[None, :]
    dist = frac[:, None] - offsets[None, :]

    beta = 8.0
    win = torch.special.i0(
        beta * torch.sqrt((1.0 - (dist / half).clamp(-1.0, 1.0) ** 2).clamp_min(0.0))
    ) / float(torch.special.i0(torch.tensor(beta, dtype=torch.float64)))
    kernel = torch.sinc(dist) * win
    kernel = kernel / kernel.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    idx = pos.clamp(0, n - 1).long()
    gathered = x.double()[idx]
    y = (gathered * kernel).sum(dim=-1)
    return y.to(x.dtype)


_RESAMPLE_WARNED: set[tuple[int, int]] = set()


def resample_audio(wav: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
    if orig_sr == new_sr:
        return wav
    try:
        import torchaudio  # type: ignore

        return torchaudio.functional.resample(wav, orig_sr, new_sr)
    except ImportError:
        key = (int(orig_sr), int(new_sr))
        if key not in _RESAMPLE_WARNED:
            _RESAMPLE_WARNED.add(key)
            warnings.warn(
                f"resampling {orig_sr} Hz -> {new_sr} Hz with the built-in sinc "
                "resampler; install a matching torchaudio build for the fast path.",
                stacklevel=2,
            )
        return _sinc_resample(wav, orig_sr, new_sr)


def read_audio(
    path: str | Path,
    mono: bool = True,
) -> tuple[torch.Tensor, int]:
    """Read an audio file as ``(float32 tensor, sample_rate)`` without resampling."""
    data, sr = _read_audio(path)
    return _to_waveform(data, mono), int(sr)


def read_audio_bytes(
    data: bytes,
    mono: bool = True,
) -> tuple[torch.Tensor, int]:
    """Decode in-memory audio bytes (as stored by ``datasets.Audio``)."""
    try:
        import soundfile as sf  # type: ignore

        array, sr = sf.read(BytesIO(data), dtype="float32", always_2d=False)
        return _to_waveform(array, mono), int(sr)
    except ImportError:
        pass

    try:
        import torchaudio  # type: ignore

        wav, sr = torchaudio.load(BytesIO(data))
        if mono and wav.dim() > 1:
            wav = wav.mean(dim=0)
        return wav.float().clamp_(-1.0, 1.0), int(sr)
    except ImportError:
        pass

    array, sr = _read_wav_stdlib(BytesIO(data))
    return _to_waveform(array, mono), int(sr)


def _to_waveform(data: np.ndarray, mono: bool) -> torch.Tensor:
    wav = torch.from_numpy(np.ascontiguousarray(data)).float()
    if not mono and wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if mono and wav.dim() > 1:
        wav = wav.mean(dim=0)
    return wav.clamp_(-1.0, 1.0)


def load_audio(
    path: str | Path,
    sample_rate: int | None = None,
    mono: bool = True,
) -> torch.Tensor:
    """Load an audio file as a float32 tensor of shape (samples,)."""
    wav, sr = read_audio(path, mono=mono)

    if sample_rate is not None and sr != sample_rate:
        wav = resample_audio(wav, sr, sample_rate)

    return wav.float().clamp_(-1.0, 1.0)


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def save_audio(path: str | Path, wav: torch.Tensor, sample_rate: int) -> None:
    """Save a mono float tensor in [-1, 1]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    wav = wav.detach().float().cpu().reshape(-1).clamp_(-1.0, 1.0)

    try:
        import soundfile as sf  # type: ignore

        sf.write(str(path), wav.numpy(), sample_rate, subtype="PCM_16")
        return
    except ImportError:
        pass

    import wave

    pcm = (wav.numpy() * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(sample_rate))
        f.writeframes(pcm)


# --------------------------------------------------------------------------- #
# Dataset helpers
# --------------------------------------------------------------------------- #
def scan_audio_files(root: str | Path, extensions: tuple[str, ...]) -> list[str]:
    root = Path(root)
    exts = {e.lower() for e in extensions}
    if root.is_file():
        return [str(root)] if root.suffix.lower() in exts else []
    return [str(p) for p in sorted(root.rglob("*")) if p.suffix.lower() in exts]


def load_mel_stats(
    path: str | Path | None,
    fallback_mean: float,
    fallback_std: float,
) -> tuple[float, float]:
    if path is None:
        return float(fallback_mean), float(fallback_std)

    path = Path(path)
    if not path.exists():
        warnings.warn(
            f"mel stats file {path} not found; using fallback mean={fallback_mean} "
            f"std={fallback_std}. Run compute_mel_stats for better normalization.",
            stacklevel=2,
        )
        return float(fallback_mean), float(fallback_std)

    data = json.loads(path.read_text())
    mean, std = float(data["mean"]), float(data["std"])
    if std <= 0:
        raise ValueError(f"invalid std {std} in {path}")
    return mean, std


@torch.no_grad()
def compute_mel_stats(
    files: list[str],
    mel_fn,
    sample_rate: int,
    max_files: int | None = None,
) -> tuple[float, float, int]:
    """Streaming mean/std of un-normalized log-mel values."""
    count = 0
    total = 0.0
    total_sq = 0.0

    for i, path in enumerate(files):
        if max_files is not None and i >= max_files:
            break
        try:
            wav = load_audio(path, sample_rate=sample_rate, mono=True)
        except Exception:
            continue
        if wav.numel() < mel_fn.cfg.n_fft:
            continue
        mel = mel_fn.log_mel(wav, normalize=False).double()
        count += mel.numel()
        total += mel.sum().item()
        total_sq += mel.pow(2).sum().item()

    if count == 0:
        raise RuntimeError("no usable audio files found while computing mel statistics")

    mean = total / count
    var = max(total_sq / count - mean * mean, 1e-8)
    return float(mean), float(math.sqrt(var)), int(count)
