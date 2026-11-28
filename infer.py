"""Evaluate a trained checkpoint: log-mel -> waveform, with reconstruction metrics."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

# Flat-package rule: this directory *is* the package, so import it from the parent.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from IndicVocoder.audio import load_audio, save_audio, scan_audio_files  # noqa: E402
from IndicVocoder.config import AudioConfig, Config, DataConfig, LLGConfig, TrainConfig  # noqa: E402
from IndicVocoder.losses import ReconstructionLoss  # noqa: E402
from IndicVocoder.mel import MelSpectrogram  # noqa: E402
from IndicVocoder.model import LLGGenerator  # noqa: E402

__all__ = ["load_config", "load_model", "synthesize", "high_band_flatness", "main"]


def load_config(path: str | Path) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = Config(
        model=LLGConfig(**raw["model"]),
        audio=AudioConfig(**raw["audio"]),
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
    )
    return cfg


def load_model(
    checkpoint: str | Path,
    config: str | Path | None,
    device: torch.device,
) -> tuple[LLGGenerator, Config, float, float, int]:
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    config_path = Path(config) if config else checkpoint.parent / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"config not found: {config_path} (pass --config to point at the run's config.json)"
        )
    cfg = load_config(config_path)

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = state.get("generator", state)
    model = LLGGenerator(cfg.model)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    # Use the normalization the weights were trained with.
    stats = state.get("mel_stats") or {}
    mean = float(stats.get("mean", cfg.audio.mel_mean))
    std = float(stats.get("std", cfg.audio.mel_std))
    step = int(state.get("step", -1))
    return model, cfg, mean, std, step


@torch.no_grad()
def synthesize(
    model: LLGGenerator,
    cfg: Config,
    mel_fn: MelSpectrogram,
    wav: torch.Tensor,
    device: torch.device,
    max_frames: int = 2048,
) -> torch.Tensor:
    """Condition on the mel of ``wav`` and return the generated waveform (1, N)."""
    hop = cfg.audio.hop_length
    n = (wav.numel() // hop) * hop          # alignment: N must be T * hop
    if n == 0:
        raise ValueError(f"audio too short: {wav.numel()} samples")
    wav = wav[:n]

    mel = mel_fn.log_mel(wav)               # (n_mels, T+1): center=True adds a frame
    # Training aligns T mel frames to exactly T * hop samples, so drop the
    # extra center frame here too (see VocoderDataset).
    mel = mel[..., : n // hop]
    total_frames = mel.size(-1)

    pieces = []
    # The encoder is bidirectional, so chunk with a modest overlap and
    # cross-fade to avoid a seam every ``max_frames`` frames.
    chunk = max(1, min(max_frames, total_frames))
    overlap = min(32, chunk // 4) if chunk < total_frames else 0
    start = 0
    while start < total_frames:
        end = min(start + chunk, total_frames)
        seg = mel[:, start:end].unsqueeze(0).to(device)
        mask = torch.ones(1, seg.size(-1), dtype=torch.bool, device=device)
        out = model(seg, mask)[0, 0]          # (seg_frames * hop,)
        if overlap and pieces:
            fade = min(overlap * hop, out.numel(), pieces[-1].numel())
            ramp = torch.linspace(0, 1, fade, device=out.device, dtype=out.dtype)
            pieces[-1][-fade:] = pieces[-1][-fade:] * (1 - ramp) + out[:fade] * ramp
            out = out[fade:]
        pieces.append(out)
        if end >= total_frames:
            break
        start = end - overlap

    pred = torch.cat(pieces)[: n]
    if pred.numel() < n:
        pred = torch.nn.functional.pad(pred, (0, n - pred.numel()))
    return pred.detach().cpu().unsqueeze(0)


def high_band_flatness(
    wav: torch.Tensor,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    low_hz: float = 4000.0,
) -> float:
    """Energy-weighted spectral flatness above ``low_hz``, in (0, 1]."""
    flat = wav.detach().float().reshape(-1)
    if flat.numel() < n_fft:
        flat = torch.nn.functional.pad(flat, (0, n_fft - flat.numel()))

    magnitude = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop_length,
        window=torch.hann_window(n_fft, device=flat.device),
        center=True,
        return_complex=True,
    ).abs()
    # ``torch.stft`` returns ``n_fft // 2 + 1`` bins spanning 0 .. Nyquist.
    freqs = torch.linspace(0.0, sample_rate / 2, magnitude.size(0), device=flat.device)
    band = freqs >= low_hz
    if not bool(band.any()):
        return float("nan")

    band_magnitude = magnitude[band].clamp_min(1e-10)      # (F, T)
    geometric = torch.exp(torch.log(band_magnitude).mean(dim=0))
    arithmetic = band_magnitude.mean(dim=0)
    per_frame = geometric / arithmetic.clamp_min(1e-10)

    # A band that carries no real energy (a pure tone, digital silence) only
    # reports the numerical noise floor, which always looks flat. Flatness is
    # undefined there, so say so instead of inventing a number. The ratio is
    # per frame, the same normalization flatness itself uses.
    band_power = band_magnitude.pow(2).sum(dim=0)
    frame_power = magnitude.pow(2).sum(dim=0).clamp_min(1e-20)
    if float((band_power / frame_power).median()) < 1e-6:
        return float("nan")

    # Frame weights: energy in the band, ignoring frames more than 40 dB below
    # the loudest one so silence does not vote.
    weights = arithmetic
    audible = weights >= weights.max() * 1e-2
    if not bool(audible.any()):
        return float("nan")
    return float((per_frame * weights)[audible].sum() / weights[audible].sum())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run a trained vocoder checkpoint on audio.")
    ap.add_argument("--checkpoint", default="runs/vocoder/latest.pt", help="path to .pt")
    ap.add_argument("--config", default=None, help="config.json (default: next to checkpoint)")
    ap.add_argument("--audio", nargs="+", default=None, help="audio file(s) to reconstruct")
    ap.add_argument("--n", type=int, default=3, help="files to sample when --audio is omitted")
    ap.add_argument("--out-dir", default=None, help="default: <checkpoint dir>/infer")
    ap.add_argument("--max-frames", type=int, default=2048, help="chunk length in mel frames")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    model, cfg, mean, std, step = load_model(args.checkpoint, args.config, device)
    mel_fn = MelSpectrogram(cfg.audio, mean=mean, std=std)
    criterion = ReconstructionLoss(cfg.audio, mel_mean=mean, mel_std=std)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ckpt] {args.checkpoint} (step {step})")
    print(f"[model] {n_params/1e6:.2f}M params | dim {cfg.model.dim} x {cfg.model.n_heads} heads x "
          f"{cfg.model.num_layers} layers | decoder {cfg.model.decoder_channels}")
    print(f"[audio] {cfg.audio.sample_rate} Hz, hop {cfg.audio.hop_length}, {cfg.audio.n_mels} mels")
    print(f"[norm] mel_mean {mean:.4f}, mel_std {std:.4f}")
    print("[decoder] deterministic (no noise input)")
    print(f"[device] {device}")

    if args.audio:
        files = [str(Path(p)) for p in args.audio]
    else:
        root = cfg.data.val_dir or cfg.data.train_dir
        if not root:
            ap.error("no --audio given and no data.val_dir/train_dir in the config")
        found = scan_audio_files(root, cfg.data.extensions)
        if not found:
            ap.error(f"no audio found under {root}")
        files = found[: args.n]

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).parent / "infer"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n{'file':<28}{'sec':>7}{'melL1':>8}{'stft_sc':>9}{'logmag':>8}"
        f"{'total':>8}{'flatness':>10}{'refFlat':>10}{'rtf':>7}"
    )
    totals = []
    for path in files:
        wav = load_audio(path, cfg.audio.sample_rate, mono=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        pred = synthesize(model, cfg, mel_fn, wav, device, args.max_frames)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0

        hop = cfg.audio.hop_length
        n = pred.size(-1)
        ref = wav[:n].unsqueeze(0)
        T = n // hop
        mel_in = mel_fn.log_mel(ref[0])[..., :T].unsqueeze(0)
        mask = torch.ones(1, T, dtype=torch.bool)
        _, parts = criterion(pred, ref, mel_in, mask)

        flatness = high_band_flatness(pred[0], cfg.audio.sample_rate)
        reference_flatness = high_band_flatness(ref[0], cfg.audio.sample_rate)

        secs = n / cfg.audio.sample_rate
        stem = Path(path).stem
        save_audio(out_dir / f"{stem}_pred.wav", pred[0], cfg.audio.sample_rate)
        save_audio(out_dir / f"{stem}_ref.wav", ref[0], cfg.audio.sample_rate)
        totals.append(
            {
                **parts,
                "flatness": flatness,
                "refFlat": reference_flatness,
            }
        )
        print(
            f"{stem:<28}{secs:>7.2f}{parts['mel']:>8.4f}{parts['stft_sc']:>9.4f}"
            f"{parts['stft_logmag']:>8.4f}{parts['loss']:>8.4f}"
            f"{flatness:>10.4f}{reference_flatness:>10.4f}"
            f"{secs/max(elapsed,1e-9):>7.1f}x"
        )

    if len(totals) > 1:
        keys = ("mel", "stft_sc", "stft_logmag", "loss", "flatness", "refFlat")
        mean_parts = {k: sum(t[k] for t in totals) / len(totals) for k in keys}
        print(
            f"\n{'mean':<28}{'':>7}{mean_parts['mel']:>8.4f}{mean_parts['stft_sc']:>9.4f}"
            f"{mean_parts['stft_logmag']:>8.4f}{mean_parts['loss']:>8.4f}"
            f"{mean_parts['flatness']:>10.4f}{mean_parts['refFlat']:>10.4f}"
        )

    print(f"\nwrote {len(files)} pair(s) to {out_dir}")
    print(
        "note: flatness = energy-weighted spectral flatness above 4 kHz "
        "(1.0 = white noise, near 0 = pure tone); refFlat is the reference."
    )
    print("note: rtf = audio seconds generated per second of wall clock (>1 is faster than real time)")


if __name__ == "__main__":
    main()
