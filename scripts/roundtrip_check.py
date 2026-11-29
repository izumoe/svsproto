"""Verify end-to-end audio -> features -> mel+f0 -> pretrained 44.1kHz NSF-HiFiGAN -> audio roundtrip."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from svsproto.config import Config, load_config
from svsproto.features.extract import extract_all
from svsproto.features.f0 import extract_f0
from svsproto.features.mel import compute_mel_and_mag, load_audio, save_audio
from svsproto.vocoder.nsf_hifigan import VOCODER_PRESETS, NsfHifiGanVocoder, download_openvpi_vocoder


def _make_vocal_like_clip(
    sr: int,
    segments: list[tuple[float, float | None, list[tuple[float, float]], float]],
    vibrato_hz: float = 5.4,
    vibrato_cents: float = 35.0,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize a clean vocal-like test clip (formant-filtered pulse train + breath/fricative)."""
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []

    for dur, f0_hz, formants, breath in segments:
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        if f0_hz is not None and f0_hz > 0:
            vib = 2.0 ** ((vibrato_cents / 1200.0) * np.sin(2.0 * np.pi * vibrato_hz * t))
            inst_f0 = f0_hz * vib
            phase = 2.0 * np.pi * np.cumsum(inst_f0) / float(sr)
            glottal = np.zeros(n, dtype=np.float32)
            max_k = int(min(9000.0, sr * 0.45) // f0_hz)
            for k in range(1, max_k + 1):
                glottal += (1.0 / (k ** 1.2)) * np.sin(k * phase)
            # Apply formant bandpass resonances
            filtered = np.zeros(n, dtype=np.float32)
            for fc, gain in formants:
                lo = max(60.0, fc * 0.78)
                hi = min(sr * 0.45, fc * 1.25)
                sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
                filtered += gain * sosfilt(sos, glottal).astype(np.float32)
            noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            sos_hp = butter(2, 1200.0, btype="highpass", fs=sr, output="sos")
            breath_noise = sosfilt(sos_hp, noise).astype(np.float32)
            sig = filtered / (np.max(np.abs(filtered)) + 1e-6) * 0.45 + breath * breath_noise
        else:
            # Unvoiced fricative / breath burst
            noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            sos_bp = butter(2, [2800.0, 7500.0], btype="bandpass", fs=sr, output="sos")
            sig = sosfilt(sos_bp, noise).astype(np.float32)
            sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.12

        fade = max(1, min(n // 4, int(0.02 * sr)))
        env = np.ones(n, dtype=np.float32)
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        chunks.append(sig * env)

    wav = np.concatenate(chunks)
    return np.clip(wav, -0.95, 0.95).astype(np.float32)


def build_default_test_clips(out_dir: Path, sr: int) -> list[Path]:
    clips_dir = out_dir / "inputs"
    clips_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "clip1_vowel_a_A3.wav",
            [(2.4, 220.0, [(750.0, 1.0), (1200.0, 0.7), (2600.0, 0.35)], 0.03)],
            1,
        ),
        (
            "clip2_melody_s_breathy.wav",
            [
                (0.7, 261.63, [(650.0, 1.0), (1100.0, 0.6), (2500.0, 0.3)], 0.02),
                (0.25, None, [], 0.2),
                (0.7, 329.63, [(500.0, 1.0), (1700.0, 0.55), (2700.0, 0.3)], 0.03),
                (0.9, 392.00, [(700.0, 1.0), (1250.0, 0.6), (2600.0, 0.25)], 0.14),
            ],
            2,
        ),
        (
            "clip3_bright_i_E5.wav",
            [(2.0, 659.25, [(320.0, 0.8), (2250.0, 1.0), (3100.0, 0.65)], 0.015)],
            3,
        ),
    ]
    paths: list[Path] = []
    for name, segs, seed in specs:
        wav = _make_vocal_like_clip(sr, segs, seed=seed)
        p = clips_dir / name
        save_audio(p, wav, sr)
        paths.append(p)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify NSF-HiFiGAN mel+f0 roundtrip.")
    parser.add_argument("--wavs", type=Path, nargs="*", default=None, help="Optional input wav paths")
    parser.add_argument("--vocoder-dir", type=Path, default=Path("pretrained/nsf_hifigan_44.1k"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/roundtrip"))
    parser.add_argument(
        "--vocoder-preset",
        type=str,
        default="nsf_hifigan_2024",
        choices=list(VOCODER_PRESETS.keys()),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "auto", "cuda", "coreml", "dml"],
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--f0-backend", type=str, default="auto", choices=["auto", "fcpe", "pyin"])
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config.exists() else Config()
    download_openvpi_vocoder(args.vocoder_dir, preset=args.vocoder_preset)
    vocoder = NsfHifiGanVocoder(args.vocoder_dir, device=args.device)
    vocoder.validate_audio_config(cfg.audio)

    wav_paths = args.wavs if args.wavs else build_default_test_clips(args.out_dir, cfg.audio.sample_rate)
    recon_dir = args.out_dir / "reconstructed"
    recon_dir.mkdir(parents=True, exist_ok=True)

    header = (
        f"{'clip':<26} {'dur_s':>6} {'frames':>6} {'mel_L1':>8} "
        f"{'f0_cents':>9} {'energy_dB':>10} {'breath':>7} {'tension':>8} {'voc_RTF':>8}"
    )
    print(header)
    print("-" * len(header))

    all_ok = True
    name_counts: dict[str, int] = {}
    for p in wav_paths:
        name_counts[p.name] = name_counts.get(p.name, 0) + 1

    for wav_path in wav_paths:
        out_name = (
            f"{wav_path.parent.name}_{wav_path.name}"
            if name_counts.get(wav_path.name, 0) > 1
            else wav_path.name
        )
        audio = load_audio(wav_path, sr=cfg.audio.sample_rate)
        bundle = extract_all(audio, cfg, f0_backend=args.f0_backend)

        t0 = time.perf_counter()
        wav_recon = vocoder.infer(bundle.mel, bundle.f0_hz)
        voc_sec = time.perf_counter() - t0
        dur_s = len(audio) / float(cfg.audio.sample_rate)
        voc_rtf = voc_sec / max(dur_s, 1e-6)

        if not np.all(np.isfinite(wav_recon)) or float(np.max(np.abs(wav_recon))) < 1e-4:
            print(f"FAIL: {out_name} produced non-finite or silent output.", file=sys.stderr)
            all_ok = False
            continue

        out_path = recon_dir / out_name
        save_audio(out_path, wav_recon, cfg.audio.sample_rate)

        mel_recon, _ = compute_mel_and_mag(wav_recon, cfg.audio)
        n_cmp = min(bundle.mel.shape[1], mel_recon.shape[1])
        mel_l1 = float(np.mean(np.abs(bundle.mel[:, :n_cmp] - mel_recon[:, :n_cmp])))

        f0_recon = extract_f0(
            wav_recon,
            sr=cfg.audio.sample_rate,
            hop_size=cfg.audio.hop_size,
            n_frames=mel_recon.shape[1],
            backend=args.f0_backend,
            f0_min=cfg.features.f0_min,
            f0_max=cfg.features.f0_max,
        )
        both_voiced = (bundle.f0_hz[:n_cmp] > 0) & (f0_recon[:n_cmp] > 0)
        if np.any(both_voiced):
            cents_err = np.abs(1200.0 * np.log2(f0_recon[:n_cmp][both_voiced] / bundle.f0_hz[:n_cmp][both_voiced]))
            f0_med_cents = float(np.median(cents_err))
        else:
            f0_med_cents = 0.0

        voiced_mask = bundle.uv > 0.5
        b_mean = float(np.mean(bundle.breathiness[voiced_mask])) if np.any(voiced_mask) else float(np.mean(bundle.breathiness))
        t_mean = float(np.mean(bundle.tension[voiced_mask])) if np.any(voiced_mask) else float(np.mean(bundle.tension))
        e_mean = float(np.mean(bundle.energy))

        print(
            f"{out_name:<26} {dur_s:6.2f} {bundle.n_frames:6d} {mel_l1:8.4f} "
            f"{f0_med_cents:9.2f} {e_mean:10.2f} {b_mean:7.3f} {t_mean:8.3f} {voc_rtf:8.4f}"
        )

        if mel_l1 > 1.2 or f0_med_cents > 50.0:
            print(
                f"FAIL: {out_name} exceeded roundtrip threshold (mel_l1={mel_l1:.3f}, f0_cents={f0_med_cents:.1f})",
                file=sys.stderr,
            )
            all_ok = False

    print(f"\nReconstructed audio saved in: {recon_dir}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
