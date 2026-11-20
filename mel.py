"""Log-mel extraction implemented with torch.stft.

The filterbank follows librosa's Slaney-mel conventions so that mels computed
here match mels computed by librosa with ``htk=False`` and ``norm="slaney"``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AudioConfig

__all__ = ["MelSpectrogram", "mel_filterbank", "hz_to_mel", "mel_to_hz"]


def hz_to_mel(freqs, htk: bool = False):
    freqs = np.asarray(freqs, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + freqs / 700.0)

    f_min, f_sp = 0.0, 200.0 / 3.0
    mels = (freqs - f_min) / f_sp
    min_log_hz, logstep = 1000.0, np.log(6.4) / 27.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    log_t = freqs >= min_log_hz
    mels = np.where(
        log_t,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        mels,
    )
    return mels


def mel_to_hz(mels, htk: bool = False):
    mels = np.asarray(mels, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)

    f_min, f_sp = 0.0, 200.0 / 3.0
    freqs = f_min + f_sp * mels
    min_log_hz, logstep = 1000.0, np.log(6.4) / 27.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    log_t = mels >= min_log_mel
    return np.where(
        log_t,
        min_log_hz * np.exp(logstep * (mels - min_log_mel)),
        freqs,
    )


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
    htk: bool = False,
    norm: str = "slaney",
) -> torch.Tensor:
    """Return a (n_mels, n_fft // 2 + 1) float32 triangular filterbank."""
    if f_max is None:
        f_max = sample_rate / 2.0

    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    mel_edges = np.linspace(
        hz_to_mel([f_min], htk)[0],
        hz_to_mel([f_max], htk)[0],
        n_mels + 2,
    )
    hz_edges = mel_to_hz(mel_edges, htk)
    fdiff = np.diff(hz_edges)

    # ramps[i, j] = hz_edge[i] - fft_freq[j]
    ramps = np.subtract.outer(hz_edges, fft_freqs)

    weights = np.zeros((n_mels, fft_freqs.size), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    if norm == "slaney":
        weights *= (2.0 / fdiff[1 : n_mels + 1])[:, None]

    return torch.from_numpy(weights.astype(np.float32))


class MelSpectrogram(nn.Module):
    """Differentiable log-mel front end.

    Accepts (N,), (B, N) or (B, 1, N) waveforms and returns log-mels with the
    same leading shape: (n_mels, T) or (B, n_mels, T).
    """

    def __init__(
        self,
        cfg: AudioConfig,
        mean: float | None = None,
        std: float | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.mel_mean = float(cfg.mel_mean if mean is None else mean)
        self.mel_std = float(cfg.mel_std if std is None else std)
        if self.mel_std <= 0:
            raise ValueError("mel_std must be positive")

        self.register_buffer(
            "filterbank",
            mel_filterbank(
                cfg.sample_rate,
                cfg.n_fft,
                cfg.n_mels,
                cfg.f_min,
                cfg.f_max,
                htk=cfg.mel_scale == "htk",
                norm=cfg.mel_norm,
            ),
            persistent=False,
        )
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

    # ------------------------------------------------------------------ #
    def _prepare(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        elif wav.dim() == 3:
            if wav.size(1) != 1:
                raise ValueError(f"expected 1 audio channel, got {wav.size(1)}")
            wav = wav.squeeze(1)
        elif wav.dim() != 2:
            raise ValueError(f"expected (N,), (B, N) or (B, 1, N); got {tuple(wav.shape)}")

        if wav.size(-1) < self.cfg.n_fft:
            wav = F.pad(wav, (0, self.cfg.n_fft - wav.size(-1)))
        return wav

    def _stft(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.win_length,
            window=self.window,
            center=self.cfg.center,
            pad_mode="constant",
            return_complex=True,
        )

    def log_mel(self, wav: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        unbatched = wav.dim() == 1
        wav = self._prepare(wav)

        # STFT and matmul should stay in float32 even under autocast.
        with torch.autocast(device_type=wav.device.type, enabled=False):
            wav = wav.float()
            mag = self._stft(wav).abs()
            if self.cfg.power != 1.0:
                mag = mag.pow(self.cfg.power)

            fb = self.filterbank.to(device=mag.device, dtype=mag.dtype)
            mel = torch.matmul(fb, mag)                      # (B, n_mels, T)
            logmel = torch.log(mel.clamp_min(self.cfg.log_eps))

            if normalize and self.cfg.standardize:
                logmel = (logmel - self.mel_mean) / self.mel_std

        return logmel[0] if unbatched else logmel

    def forward(self, wav: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        return self.log_mel(wav, normalize=normalize)
