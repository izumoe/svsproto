"""OpenVPI nvSTFT-compatible mel-spectrogram extraction and audio I/O."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from svsproto.config import AudioConfig


@lru_cache(maxsize=8)
def _cached_mel_basis(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
    mel_scale: str,
) -> np.ndarray:
    """Cache librosa Slaney mel filterbank matrix [n_mels, n_fft // 2 + 1]."""
    htk = mel_scale == "htk"
    basis = librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=htk,
        norm="slaney",
    )
    return basis.astype(np.float32)


def load_audio(path: str | Path, sr: int = 44100) -> np.ndarray:
    """Load an audio file as mono float32 resampled to `sr`."""
    audio, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr, res_type="soxr_hq")
    return np.clip(audio.astype(np.float32), -1.0, 1.0)


def save_audio(path: str | Path, audio: np.ndarray, sr: int = 44100) -> None:
    """Write mono float32 audio safely to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak > 1.0:
        audio = audio / (peak + 1e-6)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sr, subtype="PCM_16")


def compute_mel_and_mag(
    audio: np.ndarray,
    cfg: AudioConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute OpenVPI nvSTFT-compatible log-mel spectrogram and linear STFT magnitude.

    Uses reflect padding of `(n_fft - hop_size) // 2` on both sides with `center=False`
    so `n_frames == len(audio) // hop_size` (after trimming/padding audio cleanly).

    Returns:
        mel: [n_mels, T] float32 log-mel spectrogram
        stft_mag: [n_fft // 2 + 1, T] float32 linear magnitude spectrogram
    """
    audio_np = np.asarray(audio, dtype=np.float32).reshape(-1)
    pad_size = (cfg.n_fft - cfg.hop_size) // 2
    if audio_np.shape[0] < cfg.hop_size:
        audio_np = np.pad(audio_np, (0, cfg.hop_size - audio_np.shape[0]))

    y = torch.from_numpy(audio_np).unsqueeze(0)
    # torch reflect pad requires input length > pad_size
    if y.shape[-1] <= pad_size:
        y = F.pad(y, (0, pad_size + 1 - y.shape[-1]), mode="constant", value=0.0)
    y_pad = F.pad(y.unsqueeze(1), (pad_size, pad_size), mode="reflect").squeeze(1)

    window = torch.hann_window(cfg.win_size, dtype=y_pad.dtype, device=y_pad.device)
    spec = torch.stft(
        y_pad,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_size,
        win_length=cfg.win_size,
        window=window,
        center=False,
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    # Match nvSTFT sqrt(real^2 + imag^2 + 1e-9)
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9).squeeze(0).numpy()

    mel_basis = _cached_mel_basis(
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        mel_scale=cfg.mel_scale,
    )
    mel_lin = np.matmul(mel_basis, mag)
    mel_clamped = np.maximum(mel_lin, cfg.mel_clip_val)

    if cfg.mel_base == "e":
        mel = np.log(mel_clamped)
    elif cfg.mel_base == "10":
        mel = np.log10(mel_clamped)
    else:
        raise ValueError(f"Unsupported mel_base={cfg.mel_base!r}; expected 'e' or '10'.")

    return mel.astype(np.float32), mag.astype(np.float32)
