"""Unified feature extraction pipeline and CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from svsproto.config import Config, load_config
from svsproto.features.controls import extract_breathiness_and_tension, extract_energy
from svsproto.features.f0 import extract_f0, process_f0
from svsproto.features.mel import compute_mel_and_mag, load_audio


@dataclass
class FeatureBundle:
    mel: np.ndarray  # [n_mels, T]
    f0_hz: np.ndarray  # [T]
    log_f0: np.ndarray  # [T]
    uv: np.ndarray  # [T]
    energy: np.ndarray  # [T]
    breathiness: np.ndarray  # [T]
    tension: np.ndarray  # [T]
    n_frames: int

    def controls_matrix(self) -> np.ndarray:
        """Stack 5 continuous/flag control curves as [5, T] float32."""
        return np.stack(
            [self.log_f0, self.uv, self.energy, self.breathiness, self.tension],
            axis=0,
        ).astype(np.float32)


def extract_all(
    audio: np.ndarray,
    cfg: Config,
    f0_backend: str | None = None,
    device: str = "cpu",
) -> FeatureBundle:
    """Extract mel-spectrogram, F0, and explicit DSP control curves from audio."""
    acfg = cfg.audio
    fcfg = cfg.features
    mel, stft_mag = compute_mel_and_mag(audio, acfg)
    n_frames = mel.shape[1]

    raw_f0 = extract_f0(
        audio=audio,
        sr=acfg.sample_rate,
        hop_size=acfg.hop_size,
        n_frames=n_frames,
        backend=f0_backend or fcfg.f0_backend,
        f0_min=fcfg.f0_min,
        f0_max=fcfg.f0_max,
        device=device,
    )
    f0_info = process_f0(raw_f0)

    energy = extract_energy(
        audio=audio,
        win_size=acfg.win_size,
        hop_size=acfg.hop_size,
        n_frames=n_frames,
        min_db=fcfg.energy_min_db,
        max_db=fcfg.energy_max_db,
    )
    breathiness, tension = extract_breathiness_and_tension(
        stft_mag=stft_mag,
        f0_hz=f0_info["f0_hz"],
        sr=acfg.sample_rate,
        n_fft=acfg.n_fft,
        fmax=acfg.fmax,
        breath_min_db=fcfg.breathiness_min_db,
        breath_max_db=fcfg.breathiness_max_db,
        tension_min=fcfg.tension_min,
        tension_max=fcfg.tension_max,
    )

    return FeatureBundle(
        mel=mel,
        f0_hz=f0_info["f0_hz"],
        log_f0=f0_info["log_f0"],
        uv=f0_info["uv"],
        energy=energy,
        breathiness=breathiness,
        tension=tension,
        n_frames=n_frames,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SVS features from a wav file.")
    parser.add_argument("wav", type=Path, help="Input audio file")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz path")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config")
    parser.add_argument("--f0-backend", type=str, default=None, choices=["auto", "fcpe", "pyin"])
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else Config()
    audio = load_audio(args.wav, sr=cfg.audio.sample_rate)
    bundle = extract_all(audio, cfg, f0_backend=args.f0_backend)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        mel=bundle.mel,
        f0_hz=bundle.f0_hz,
        log_f0=bundle.log_f0,
        uv=bundle.uv,
        energy=bundle.energy,
        breathiness=bundle.breathiness,
        tension=bundle.tension,
    )
    print(f"Saved features ({bundle.n_frames} frames) to {args.out}")


if __name__ == "__main__":
    main()
