"""Evaluate a trained TamilTTS-TinyCodec checkpoint by encoding audio to RVQ codes, decoding it back, and reporting metrics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch

from tinycodec.audio import load_audio, save_audio, scan_audio_files
from tinycodec.config import AudioConfig, CodecConfig, Config, DataConfig, TrainConfig
from tinycodec.data.dataset import load_local_dataset, waveform_from_row
from tinycodec.losses import ReconstructionLoss
from tinycodec.model import AudioCodec

__all__ = [
    "load_config",
    "load_model",
    "reconstruct",
    "synthesize",
    "high_band_flatness",
    "main",
]


def load_config(path: str | Path) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Config(
        model=CodecConfig(**raw["model"]),
        audio=AudioConfig(**raw["audio"]),
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
    )


def load_model(
    checkpoint: str | Path,
    config: str | Path | None,
    device: torch.device,
) -> tuple[AudioCodec, Config, float, float, int]:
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
    model = AudioCodec(cfg.model)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    stats = state.get("mel_stats") or {}
    mean = float(stats.get("mean", cfg.audio.mel_mean))
    std = float(stats.get("std", cfg.audio.mel_std))
    step = int(state.get("step", -1))
    return model, cfg, mean, std, step


@torch.no_grad()
def reconstruct(
    model: AudioCodec,
    cfg: Config,
    wav: torch.Tensor,
    device: torch.device,
    max_frames: int = 720,
    n_codebooks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode and decode ``wav`` through RVQ. Returns ``(wav_hat (1, N), codes (K, T))``."""
    hop = cfg.model.hop_length
    n = (wav.numel() // hop) * hop
    if n == 0:
        raise ValueError(f"audio too short: {wav.numel()} samples")
    wav_aligned = wav[:n]
    total_frames = n // hop

    if total_frames <= max_frames:
        inp = wav_aligned.view(1, 1, -1).to(device)
        codes = model.encode(inp, n_codebooks=n_codebooks)
        out = model.decode(codes)[0, 0, :n]
        return out.detach().cpu().unsqueeze(0), codes[0].detach().cpu()

    pieces = []
    code_pieces = []
    chunk = max(1, min(max_frames, total_frames))
    overlap = min(4, chunk // 4)
    start = 0
    while start < total_frames:
        end = min(start + chunk, total_frames)
        seg = wav_aligned[start * hop : end * hop].view(1, 1, -1).to(device)
        seg_codes = model.encode(seg, n_codebooks=n_codebooks)
        out = model.decode(seg_codes)[0, 0]
        if overlap and pieces:
            fade = min(overlap * hop, out.numel(), pieces[-1].numel())
            ramp = torch.linspace(0, 1, fade, device=out.device, dtype=out.dtype)
            pieces[-1][-fade:] = pieces[-1][-fade:] * (1 - ramp) + out[:fade] * ramp
            out = out[fade:]
            code_pieces.append(seg_codes[0, :, overlap:].detach().cpu())
        else:
            code_pieces.append(seg_codes[0].detach().cpu())
        pieces.append(out)
        if end >= total_frames:
            break
        start = end - overlap

    pred = torch.cat(pieces)[:n]
    if pred.numel() < n:
        pred = torch.nn.functional.pad(pred, (0, n - pred.numel()))
    codes = torch.cat(code_pieces, dim=-1)[:, :total_frames]
    return pred.detach().cpu().unsqueeze(0), codes


def synthesize(
    model: AudioCodec,
    cfg: Config,
    wav: torch.Tensor,
    device: torch.device,
    max_frames: int = 720,
    n_codebooks: int | None = None,
) -> torch.Tensor:
    pred, _ = reconstruct(
        model, cfg, wav, device, max_frames=max_frames, n_codebooks=n_codebooks
    )
    return pred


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
    freqs = torch.linspace(0.0, sample_rate / 2, magnitude.size(0), device=flat.device)
    band = freqs >= low_hz
    if not bool(band.any()):
        return float("nan")

    band_magnitude = magnitude[band].clamp_min(1e-10)
    geometric = torch.exp(torch.log(band_magnitude).mean(dim=0))
    arithmetic = band_magnitude.mean(dim=0)
    per_frame = geometric / arithmetic.clamp_min(1e-10)

    band_power = band_magnitude.pow(2).sum(dim=0)
    frame_power = magnitude.pow(2).sum(dim=0).clamp_min(1e-20)
    if float((band_power / frame_power).median()) < 1e-6:
        return float("nan")

    weights = arithmetic
    audible = weights >= weights.max() * 1e-2
    if not bool(audible.any()):
        return float("nan")
    return float((per_frame * weights)[audible].sum() / weights[audible].sum())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run a trained TamilTTS-TinyCodec checkpoint on audio.")
    ap.add_argument("--checkpoint", default="checkpoints/tinycodec_12hz/latest.pt", help="path to .pt")
    ap.add_argument("--config", default=None, help="config.json (default: next to checkpoint)")
    ap.add_argument("--audio", nargs="+", default=None, help="audio file(s) to reconstruct")
    ap.add_argument("--n", type=int, default=3, help="files to sample when --audio is omitted")
    ap.add_argument("--n-codebooks", type=int, default=None, help="number of RVQ stages to use")
    ap.add_argument("--save-codes", action="store_true", help="also save <stem>_codes.pt")
    ap.add_argument("--print-codes", action="store_true", help="print encoded RVQ tokens from encode()")
    ap.add_argument("--out-dir", default=None, help="default: <checkpoint dir>/infer")
    ap.add_argument("--max-frames", type=int, default=720, help="chunk length in 12 Hz codec frames")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    model, cfg, mean, std, step = load_model(args.checkpoint, args.config, device)
    criterion = ReconstructionLoss(
        cfg.audio,
        mel_mean=mean,
        mel_std=std,
        wav_weight=cfg.train.wav_loss_weight,
        stft_weight=cfg.train.stft_loss_weight,
        mel_weight=cfg.train.mel_loss_weight,
        codec_hop=cfg.model.hop_length,
    )

    n_params = sum(p.numel() for p in model.parameters())
    used_q = args.n_codebooks or cfg.model.n_codebooks
    frame_hz = cfg.model.sample_rate / cfg.model.hop_length
    print(f"[ckpt] {args.checkpoint} (step {step})")
    print(
        f"[model] {n_params / 1e6:.2f}M params | channels {cfg.model.channels} | "
        f"Transformer enc={cfg.model.encoder_transformer_layers} dec={cfg.model.decoder_transformer_layers} "
        f"d={cfg.model.transformer_dim} | "
        f"RVQ {used_q}/{cfg.model.n_codebooks} x {cfg.model.codebook_size} (dim={cfg.model.codebook_dim})"
    )
    print(f"[audio] {cfg.model.sample_rate} Hz, hop {cfg.model.hop_length} ({frame_hz:.2f} Hz)")
    print(f"[device] {device}")

    items: list[tuple[str, torch.Tensor]] = []
    if args.audio:
        for path in args.audio:
            p = str(Path(path))
            items.append((Path(p).stem, load_audio(p, cfg.model.sample_rate, mono=True)))
    else:
        root = cfg.data.val_dir or cfg.data.train_dir
        if not root:
            ap.error("no --audio given and no data.val_dir/train_dir in the config")
        root_p = Path(root)
        if (root_p / "dataset_info.json").is_file() or (root_p / "dataset_dict.json").is_file():
            raw = load_local_dataset(root)
            if hasattr(raw, "keys"):
                for split in ("validation", "val", "test", "train"):
                    if split in raw:
                        raw = raw[split]
                        break
            for i in range(min(args.n, len(raw))):
                wav, row_path = waveform_from_row(
                    raw[i],
                    audio_column=cfg.data.hf_audio_column,
                    path_column=None,
                    sample_rate=cfg.model.sample_rate,
                )
                stem = Path(row_path).stem if row_path else f"sample_{i:05d}"
                items.append((stem, wav))
        else:
            found = scan_audio_files(root, cfg.data.extensions)
            if not found:
                ap.error(f"no audio found under {root}")
            for p in found[: args.n]:
                items.append((Path(p).stem, load_audio(p, cfg.model.sample_rate, mono=True)))

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).parent / "infer"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n{'file':<28}{'sec':>7}{'wavL1':>8}{'melL1':>8}{'stft_sc':>9}{'logmag':>8}"
        f"{'total':>8}{'flatness':>10}{'refFlat':>10}{'rtf':>7}"
    )
    totals = []
    for stem, wav in items:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        pred, codes = reconstruct(
            model, cfg, wav, device, args.max_frames, n_codebooks=args.n_codebooks
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0

        n = pred.size(-1)
        ref = wav[:n].unsqueeze(0)
        _, parts = criterion(pred, ref)

        flatness = high_band_flatness(pred[0], cfg.model.sample_rate)
        reference_flatness = high_band_flatness(ref[0], cfg.model.sample_rate)

        secs = n / cfg.model.sample_rate
        save_audio(out_dir / f"{stem}_pred.wav", pred[0], cfg.model.sample_rate)
        save_audio(out_dir / f"{stem}_ref.wav", ref[0], cfg.model.sample_rate)
        if args.save_codes:
            torch.save(codes, out_dir / f"{stem}_codes.pt")
        if args.print_codes:
            print(f"\n[codes] {stem}: shape={tuple(codes.shape)} dtype={codes.dtype}")
            print(codes)
        totals.append(
            {
                **parts,
                "flatness": flatness,
                "refFlat": reference_flatness,
            }
        )
        print(
            f"{stem:<28}{secs:>7.2f}{parts['wav']:>8.4f}{parts['mel']:>8.4f}"
            f"{parts['stft_sc']:>9.4f}{parts['stft_logmag']:>8.4f}{parts['loss']:>8.4f}"
            f"{flatness:>10.4f}{reference_flatness:>10.4f}"
            f"{secs / max(elapsed, 1e-9):>7.1f}x"
        )

    if len(totals) > 1:
        keys = ("wav", "mel", "stft_sc", "stft_logmag", "loss", "flatness", "refFlat")
        mean_parts = {k: sum(t[k] for t in totals) / len(totals) for k in keys}
        print(
            f"\n{'mean':<28}{'':>7}{mean_parts['wav']:>8.4f}{mean_parts['mel']:>8.4f}"
            f"{mean_parts['stft_sc']:>9.4f}{mean_parts['stft_logmag']:>8.4f}"
            f"{mean_parts['loss']:>8.4f}{mean_parts['flatness']:>10.4f}"
            f"{mean_parts['refFlat']:>10.4f}"
        )

    print(f"\nwrote {len(items)} pair(s) to {out_dir}")
    print(
        "note: flatness is the energy-weighted spectral flatness above 4 kHz. "
        "A value of 1.0 is white noise. A value near 0 is a pure tone. "
        "refFlat is the reference."
    )
    print(
        "note: rtf is audio seconds generated per second of wall clock. "
        "Above 1 is faster than real time."
    )


if __name__ == "__main__":
    main()
