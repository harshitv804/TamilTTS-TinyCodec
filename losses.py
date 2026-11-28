"""Training objectives: reconstruction, adversarial and feature matching."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AudioConfig
from .mel import MelSpectrogram

__all__ = [
    "MultiResolutionSTFTLoss",
    "ReconstructionLoss",
    "FeatureMatchingLoss",
    "HingeGeneratorAdversarialLoss",
    "HingeDiscriminatorAdversarialLoss",
    "DEFAULT_RESOLUTIONS",
]

# (n_fft, hop_length, win_length) - covers roughly 23 ms .. 93 ms windows at
# 22.05 kHz, i.e. both fine harmonic detail and coarse envelope.
DEFAULT_RESOLUTIONS = (
    (1024, 256, 1024),
    (2048, 512, 2048),
    (512, 128, 512),
)


def _as_waveform(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        if x.size(1) != 1:
            raise ValueError(f"expected mono waveform, got {x.size(1)} channels")
        x = x.squeeze(1)
    return x


def _frames_from_mask(
    mask: torch.Tensor,
    n_frames: int,
    hop_length: int,
    n_fft: int,
    center: bool,
) -> torch.Tensor:
    """Map a sample-level mask to an STFT-frame-level float mask."""
    lengths = mask.sum(dim=1)
    idx = torch.arange(n_frames, device=mask.device) * hop_length
    if center:
        end = idx + n_fft // 2
    else:
        end = idx + n_fft
    valid = end[None, :] <= lengths[:, None]
    return valid.unsqueeze(1).to(mask.dtype)


class _STFTResolution(nn.Module):
    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int,
        center: bool = False,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.center = center
        self.eps = eps
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def _spectrogram(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            pad_mode="constant",
            return_complex=True,
        ).abs()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        wav_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pred.size(-1) < self.n_fft:
            pad = self.n_fft - pred.size(-1)
            pred = F.pad(pred, (0, pad))
            target = F.pad(target, (0, pad))

        mag_p = self._spectrogram(pred)
        mag_t = self._spectrogram(target)

        frame_mask = None
        if wav_mask is not None:
            frame_mask = _frames_from_mask(
                wav_mask, mag_p.size(-1), self.hop_length, self.n_fft, self.center
            )
            mag_p = mag_p * frame_mask
            mag_t = mag_t * frame_mask

        # spectral convergence
        diff_norm = torch.linalg.vector_norm(mag_p - mag_t, dim=(-2, -1))
        target_norm = torch.linalg.vector_norm(mag_t, dim=(-2, -1))
        sc = (diff_norm / (target_norm + self.eps)).mean()

        # log-magnitude L1
        log_p = torch.log(mag_p.clamp_min(self.eps))
        log_t = torch.log(mag_t.clamp_min(self.eps))
        diff = (log_p - log_t).abs()

        if frame_mask is not None:
            denom = (frame_mask.sum() * mag_p.size(-2)).clamp_min(1.0)
            logmag = (diff * frame_mask).sum() / denom
        else:
            logmag = diff.mean()

        return sc, logmag


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = DEFAULT_RESOLUTIONS,
        center: bool = False,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.resolutions = nn.ModuleList(
            [_STFTResolution(n_fft, hop, win, center=center, eps=eps) for n_fft, hop, win in resolutions]
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        wav_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred = _as_waveform(pred)
        target = _as_waveform(target)

        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            target = target.float()
            if wav_mask is not None:
                wav_mask = wav_mask.to(pred.device).bool()

            sc_total = pred.new_zeros(())
            lm_total = pred.new_zeros(())
            for res in self.resolutions:
                sc, logmag = res(pred, target, wav_mask)
                sc_total = sc_total + sc
                lm_total = lm_total + logmag

            n = len(self.resolutions)
            return sc_total / n, lm_total / n, (sc_total + lm_total) / n


class ReconstructionLoss(nn.Module):
    """Weighted sum of multi-resolution STFT and log-mel L1 losses."""

    def __init__(
        self,
        audio_cfg: AudioConfig,
        mel_mean: float | None = None,
        mel_std: float | None = None,
        stft_weight: float = 1.0,
        mel_weight: float = 1.0,
        resolutions: tuple[tuple[int, int, int], ...] = DEFAULT_RESOLUTIONS,
    ):
        super().__init__()
        self.hop_length = int(audio_cfg.hop_length)
        self.stft_loss = MultiResolutionSTFTLoss(resolutions=resolutions)
        # Same front end (and therefore same normalization) as the dataset.
        self.mel_fn = MelSpectrogram(audio_cfg, mean=mel_mean, std=mel_std)
        self.stft_weight = float(stft_weight)
        self.mel_weight = float(mel_weight)

    def forward(
        self,
        pred_wav: torch.Tensor,
        target_wav: torch.Tensor,
        target_mel: torch.Tensor,
        mel_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred = _as_waveform(pred_wav)
        target = _as_waveform(target_wav)

        wav_mask = None
        if mel_mask is not None:
            # Frame mask -> sample mask. For the contiguous prefix produced by
            # the collator this is identical to ``arange(n) < lengths * hop``,
            # but it keeps ``mel_mask`` the single source of truth and avoids
            # carrying a (B, T * hop) tensor through the batch.
            n = pred.size(-1)
            wav_mask = mel_mask.to(pred.device).repeat_interleave(self.hop_length, dim=-1)
            wav_mask = wav_mask[..., :n]
            if wav_mask.size(-1) < n:
                wav_mask = F.pad(wav_mask, (0, n - wav_mask.size(-1)))
            # Padded samples must not influence either branch of the loss.
            pred = pred * wav_mask.to(pred.dtype)
            target = target * wav_mask.to(target.dtype)

        sc, logmag, stft_total = self.stft_loss(pred, target, wav_mask)

        # mel reconstruction on the generated waveform
        pred_mel = self.mel_fn(pred)
        frames = target_mel.size(-1)
        pred_mel = pred_mel[..., :frames]
        if pred_mel.size(-1) < frames:
            pred_mel = F.pad(pred_mel, (0, frames - pred_mel.size(-1)))

        diff = (pred_mel - target_mel).abs()
        if mel_mask is not None:
            m = mel_mask[:, None, :].to(diff.dtype)
            mel_l1 = (diff * m).sum() / (m.sum() * diff.size(-2)).clamp_min(1.0)
        else:
            mel_l1 = diff.mean()

        total = self.stft_weight * stft_total + self.mel_weight * mel_l1

        parts = {
            "loss": float(total.detach()),
            "stft": float(stft_total.detach()),
            "stft_sc": float(sc.detach()),
            "stft_logmag": float(logmag.detach()),
            "mel": float(mel_l1.detach()),
        }
        return total, parts


class FeatureMatchingLoss(nn.Module):
    """L1 distance between real and generated discriminator feature maps."""

    def forward(
        self,
        real_features: list[list[torch.Tensor]],
        fake_features: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        if len(real_features) != len(fake_features):
            raise ValueError(
                "real_features and fake_features must come from the same "
                f"discriminators; got {len(real_features)} and "
                f"{len(fake_features)}"
            )

        total: torch.Tensor | None = None
        layers = 0
        for real_maps, fake_maps in zip(real_features, fake_features):
            if len(real_maps) != len(fake_maps):
                raise ValueError(
                    "real and fake feature maps differ in layer count: "
                    f"{len(real_maps)} and {len(fake_maps)}"
                )
            for real_map, fake_map in zip(real_maps, fake_maps):
                distance = (real_map.detach().float() - fake_map.float()).abs().mean()
                total = distance if total is None else total + distance
                layers += 1

        if total is None:
            raise ValueError("no feature maps to match")
        return total / layers


class HingeGeneratorAdversarialLoss(nn.Module):
    """Hinge generator objective: ``-mean(D(fake))`` over all sub-discriminators."""

    def forward(
        self, fake_scores: list[torch.Tensor]
    ) -> torch.Tensor:
        total: torch.Tensor | None = None
        for score in fake_scores:
            term = -score.float().mean()
            total = term if total is None else total + term
        if total is None:
            raise ValueError("no discriminator scores")
        return total / len(fake_scores)


class HingeDiscriminatorAdversarialLoss(nn.Module):
    """Hinge discriminator objective over every sub-discriminator score."""

    def forward(
        self,
        real_scores: list[torch.Tensor],
        fake_scores: list[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if len(real_scores) != len(fake_scores):
            raise ValueError(
                "real_scores and fake_scores must have the same length; got "
                f"{len(real_scores)} and {len(fake_scores)}"
            )
        if not real_scores:
            raise ValueError("no discriminator scores")

        real_loss: torch.Tensor | None = None
        fake_loss: torch.Tensor | None = None
        for real, fake in zip(real_scores, fake_scores):
            real_term = F.relu(1.0 - real.float()).mean()
            fake_term = F.relu(1.0 + fake.float()).mean()
            real_loss = real_term if real_loss is None else real_loss + real_term
            fake_loss = fake_term if fake_loss is None else fake_loss + fake_term

        n = len(real_scores)
        real_loss = real_loss / n
        fake_loss = fake_loss / n
        total = real_loss + fake_loss
        return total, {
            "real": float(real_loss.detach()),
            "fake": float(fake_loss.detach()),
        }

