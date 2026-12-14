"""Collate function producing padded, masked waveform batches for codec training."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.nn.utils.rnn import pad_sequence

__all__ = ["CodecBatch", "CodecCollator", "TinyCodecBatch", "TinyCodecCollator"]


@dataclass
class CodecBatch:
    """Padded batch: wav, token_mask, wav_lengths, and source paths."""

    wav: torch.Tensor
    token_mask: torch.Tensor
    wav_lengths: torch.Tensor
    paths: list[str] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return self.token_mask.size(-1)

    def to(self, device: torch.device, non_blocking: bool = False) -> "CodecBatch":
        return CodecBatch(
            wav=self.wav.to(device, non_blocking=non_blocking),
            token_mask=self.token_mask.to(device, non_blocking=non_blocking),
            wav_lengths=self.wav_lengths.to(device, non_blocking=non_blocking),
            paths=self.paths,
        )


TinyCodecBatch = CodecBatch


class CodecCollator:
    def __init__(self, hop_length: int):
        self.hop_length = int(hop_length)

    def __call__(self, items: list[dict]) -> CodecBatch:
        if not items:
            raise ValueError("cannot collate an empty batch")

        lengths = torch.tensor([int(it["length"]) for it in items], dtype=torch.long)
        wavs = [it["wav"].reshape(-1) for it in items]

        wav_padded = pad_sequence(wavs, batch_first=True, padding_value=0.0)
        frames = wav_padded.size(-1) // self.hop_length
        wav = wav_padded[:, : frames * self.hop_length].unsqueeze(1)

        token_mask = torch.arange(frames, dtype=torch.long)[None, :] < lengths[:, None]
        wav_lengths = lengths * self.hop_length

        return CodecBatch(
            wav=wav,
            token_mask=token_mask,
            wav_lengths=wav_lengths,
            paths=[it["path"] for it in items],
        )


TinyCodecCollator = CodecCollator
