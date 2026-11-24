"""Collate function producing padded, masked vocoder batches."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.nn.utils.rnn import pad_sequence

__all__ = ["VocoderBatch", "VocoderCollator", "vocoder_collate"]


@dataclass
class VocoderBatch:
    """Padded batch.

    mel:        (B, n_mels, T)  standardized log-mel
    wav:        (B, 1, T * hop) target waveform
    mel_mask:   (B, T)  bool, True for real frames
    wav_lengths:(B,)    valid samples per item
    paths:      list of source files (useful for logging)
    """

    mel: torch.Tensor
    wav: torch.Tensor
    mel_mask: torch.Tensor
    wav_lengths: torch.Tensor
    paths: list[str] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return self.mel.size(-1)

    def to(self, device: torch.device, non_blocking: bool = False) -> "VocoderBatch":
        return VocoderBatch(
            mel=self.mel.to(device, non_blocking=non_blocking),
            wav=self.wav.to(device, non_blocking=non_blocking),
            mel_mask=self.mel_mask.to(device, non_blocking=non_blocking),
            wav_lengths=self.wav_lengths.to(device, non_blocking=non_blocking),
            paths=self.paths,
        )


class VocoderCollator:
    def __init__(self, hop_length: int):
        self.hop_length = int(hop_length)

    def __call__(self, items: list[dict]) -> VocoderBatch:
        if not items:
            raise ValueError("cannot collate an empty batch")

        lengths = torch.tensor([int(it["length"]) for it in items], dtype=torch.long)
        frames = int(lengths.max())
        n_mels = items[0]["mel"].size(0)

        # Dynamic padding via pad_sequence (time dimension is last for wav,
        # so transpose mel to (T, n_mels) first).
        mels = [it["mel"].transpose(0, 1).contiguous() for it in items]   # (T, n_mels)
        wavs = [it["wav"].reshape(-1) for it in items]                    # (T*hop,)

        mel_padded = pad_sequence(mels, batch_first=True, padding_value=0.0)  # (B, T_max, n_mels)
        wav_padded = pad_sequence(wavs, batch_first=True, padding_value=0.0)  # (B, T_max*hop)

        mel = mel_padded.transpose(1, 2).contiguous()   # (B, n_mels, T_max)
        wav = wav_padded.unsqueeze(1)                   # (B, 1, T_max*hop)

        mel_mask = torch.arange(frames, dtype=torch.long)[None, :] < lengths[:, None]
        wav_lengths = lengths * self.hop_length

        return VocoderBatch(
            mel=mel,
            wav=wav,
            mel_mask=mel_mask,
            wav_lengths=wav_lengths,
            paths=[it["path"] for it in items],
        )


def vocoder_collate(items: list[dict], hop_length: int = 256) -> VocoderBatch:
    """Functional form, handy for ``functools.partial``."""
    return VocoderCollator(hop_length)(items)
