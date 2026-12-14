"""Training objectives: waveform/STFT/mel reconstruction, adversarial and feature matching."""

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
    "GeneratorAdversarialLoss",
    "DiscriminatorAdversarialLoss",
    "DEFAULT_RESOLUTIONS",
]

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

        # linear-magnitude L1
        lin_diff = (mag_p - mag_t).abs()
        # log-magnitude L1
        log_p = torch.log(mag_p.clamp_min(self.eps))
        log_t = torch.log(mag_t.clamp_min(self.eps))
        log_diff = (log_p - log_t).abs()

        if frame_mask is not None:
            denom = (frame_mask.sum() * mag_p.size(-2)).clamp_min(1.0)
            mag_l1 = (lin_diff * frame_mask).sum() / denom
            logmag = (log_diff * frame_mask).sum() / denom
        else:
            mag_l1 = lin_diff.mean()
            logmag = log_diff.mean()

        return sc, logmag, mag_l1


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = DEFAULT_RESOLUTIONS,
        center: bool = False,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.resolutions = nn.ModuleList(
            [
                _STFTResolution(n_fft, hop, win, center=center, eps=eps)
                for n_fft, hop, win in resolutions
            ]
        )

    def forward_detailed(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        wav_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pred = _as_waveform(pred)
        target = _as_waveform(target)

        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            target = target.float()
            if wav_mask is not None:
                wav_mask = wav_mask.to(pred.device).bool()

            sc_total = pred.new_zeros(())
            lm_total = pred.new_zeros(())
            mag_total = pred.new_zeros(())
            for res in self.resolutions:
                sc, logmag, mag_l1 = res(pred, target, wav_mask)
                sc_total = sc_total + sc
                lm_total = lm_total + logmag
                mag_total = mag_total + mag_l1

            n = len(self.resolutions)
            return (
                sc_total / n,
                lm_total / n,
                mag_total / n,
                (sc_total + lm_total + mag_total) / n,
            )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        wav_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sc, logmag, _, total = self.forward_detailed(pred, target, wav_mask)
        return sc, logmag, total


class ReconstructionLoss(nn.Module):
    """Weighted sum of waveform L1, multi-resolution STFT, and log-mel L1 losses."""

    def __init__(
        self,
        audio_cfg: AudioConfig,
        mel_mean: float | None = None,
        mel_std: float | None = None,
        wav_weight: float = 1.0,
        stft_weight: float = 1.0,
        mel_weight: float = 1.0,
        codec_hop: int | None = None,
        resolutions: tuple[tuple[int, int, int], ...] = DEFAULT_RESOLUTIONS,
    ):
        super().__init__()
        self.audio_hop = int(audio_cfg.hop_length)
        self.codec_hop = int(audio_cfg.hop_length if codec_hop is None else codec_hop)
        self.stft_loss = MultiResolutionSTFTLoss(resolutions=resolutions)
        self.mel_fn = MelSpectrogram(audio_cfg, mean=mel_mean, std=mel_std)
        self.wav_weight = float(wav_weight)
        self.stft_weight = float(stft_weight)
        self.mel_weight = float(mel_weight)

    def forward(
        self,
        pred_wav: torch.Tensor,
        target_wav: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        wav_mask: torch.Tensor | None = None,
        target_mel: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred = _as_waveform(pred_wav)
        target = _as_waveform(target_wav)

        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            target = target.float()
            n = pred.size(-1)

            if wav_mask is None and token_mask is not None:
                wav_mask = token_mask.to(pred.device).repeat_interleave(
                    self.codec_hop, dim=-1
                )
            if wav_mask is not None:
                wav_mask = wav_mask.to(pred.device).bool()[..., :n]
                if wav_mask.size(-1) < n:
                    wav_mask = F.pad(wav_mask, (0, n - wav_mask.size(-1)))
                m_wav = wav_mask.to(pred.dtype)
                pred = pred * m_wav
                target = target * m_wav
                wav_l1 = (pred - target).abs().sum() / m_wav.sum().clamp_min(1.0)
            else:
                wav_l1 = (pred - target).abs().mean()

            sc, logmag, mag_l1, stft_total = self.stft_loss.forward_detailed(
                pred, target, wav_mask
            )

            pred_mel = self.mel_fn(pred)
            if target_mel is None:
                target_mel = self.mel_fn(target)
            frames = min(pred_mel.size(-1), target_mel.size(-1))
            pred_mel = pred_mel[..., :frames]
            target_mel = target_mel[..., :frames]

            mel_diff = (pred_mel - target_mel).abs()
            if wav_mask is not None:
                mel_frame_mask = _frames_from_mask(
                    wav_mask,
                    frames,
                    self.audio_hop,
                    self.mel_fn.cfg.n_fft,
                    self.mel_fn.cfg.center,
                ).to(mel_diff.dtype)
                mel_l1 = (mel_diff * mel_frame_mask).sum() / (
                    mel_frame_mask.sum() * mel_diff.size(-2)
                ).clamp_min(1.0)
            else:
                mel_l1 = mel_diff.mean()

            total = (
                self.wav_weight * wav_l1
                + self.stft_weight * stft_total
                + self.mel_weight * mel_l1
            )

        parts = {
            "loss": float(total.detach()),
            "wav": float(wav_l1.detach()),
            "stft": float(stft_total.detach()),
            "stft_sc": float(sc.detach()),
            "stft_logmag": float(logmag.detach()),
            "stft_mag": float(mag_l1.detach()),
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
        distances = [
            F.l1_loss(real.detach().float(), fake.float())
            for real_maps, fake_maps in zip(real_features, fake_features, strict=True)
            for real, fake in zip(real_maps, fake_maps, strict=True)
        ]
        if not distances:
            raise ValueError("no feature maps to match")
        return torch.stack(distances).mean()


class _AdversarialLoss(nn.Module):
    """Shared hinge / LSGAN mode validation."""

    def __init__(self, mode: str = "hinge"):
        super().__init__()
        self.mode = str(mode).lower()
        if self.mode not in ("hinge", "lsgan"):
            raise ValueError(f"adv mode must be 'hinge' or 'lsgan', got {mode!r}")


class GeneratorAdversarialLoss(_AdversarialLoss):
    """Generator adversarial objective averaged over sub-discriminators."""

    def forward(self, fake_scores: list[torch.Tensor]) -> torch.Tensor:
        if not fake_scores:
            raise ValueError("no discriminator scores")
        if self.mode == "hinge":
            terms = [-score.float().mean() for score in fake_scores]
        else:
            terms = [(score.float() - 1.0).pow(2).mean() for score in fake_scores]
        return torch.stack(terms).mean()


class DiscriminatorAdversarialLoss(_AdversarialLoss):
    """Discriminator adversarial objective over every sub-discriminator."""

    def forward(
        self,
        real_scores: list[torch.Tensor],
        fake_scores: list[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if not real_scores:
            raise ValueError("no discriminator scores")
        if len(real_scores) != len(fake_scores):
            raise ValueError(
                "real_scores and fake_scores must have the same length. Got "
                f"{len(real_scores)} and {len(fake_scores)}"
            )
        if self.mode == "hinge":
            real_terms = [F.relu(1.0 - r.float()).mean() for r in real_scores]
            fake_terms = [F.relu(1.0 + f.float()).mean() for f in fake_scores]
        else:
            real_terms = [(r.float() - 1.0).pow(2).mean() for r in real_scores]
            fake_terms = [f.float().pow(2).mean() for f in fake_scores]
        real_loss = torch.stack(real_terms).mean()
        fake_loss = torch.stack(fake_terms).mean()
        return real_loss + fake_loss, {
            "real": float(real_loss.detach()),
            "fake": float(fake_loss.detach()),
        }
