"""Deterministic DSP extractors for frame-level energy, breathiness, and tension."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def extract_energy(
    audio: np.ndarray,
    win_size: int,
    hop_size: int,
    n_frames: int,
    min_db: float = -80.0,
    max_db: float = 0.0,
) -> np.ndarray:
    """Compute frame-level RMS energy in dB aligned to STFT frames."""
    audio_np = np.asarray(audio, dtype=np.float32).reshape(-1)
    pad_size = (win_size - hop_size) // 2
    padded = np.pad(audio_np, (pad_size, pad_size), mode="reflect")
    needed_len = (n_frames - 1) * hop_size + win_size
    if padded.shape[0] < needed_len:
        padded = np.pad(padded, (0, needed_len - padded.shape[0]), mode="constant")

    rms = np.empty(n_frames, dtype=np.float32)
    for t in range(n_frames):
        start = t * hop_size
        frame = padded[start : start + win_size]
        rms[t] = float(np.sqrt(np.mean(frame * frame) + 1e-12))

    energy_db = 20.0 * np.log10(np.maximum(rms, 1e-5))
    return np.clip(energy_db, min_db, max_db).astype(np.float32)


def extract_breathiness_and_tension(
    stft_mag: np.ndarray,
    f0_hz: np.ndarray,
    sr: int,
    n_fft: int,
    fmax: float = 16000.0,
    breath_min_db: float = -30.0,
    breath_max_db: float = 0.0,
    tension_min: float = -8.0,
    tension_max: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute disentangled breathiness and tension curves from STFT magnitude + F0.

    - Breathiness (`[breath_min_db, breath_max_db]` dB): log aperiodic-to-harmonic energy ratio
      `10 * log10((E_aper + eps) / (E_harm + eps))` over `1000-8000` Hz on voiced frames,
      and `breath_max_db` on unvoiced frames.
    - Tension (`[tension_min, tension_max]`): spectral tilt `log(E_high) - log(E_low)`
      between `[1500, 6000]` Hz and `[80, 1000]` Hz, computed strictly over harmonic bins
      on voiced frames so breath noise does not leak into tension.
    """
    mag = np.asarray(stft_mag, dtype=np.float32)
    f0 = np.asarray(f0_hz, dtype=np.float32).reshape(-1)
    n_bins, n_frames = mag.shape
    if f0.shape[0] != n_frames:
        raise ValueError(f"Frame mismatch: stft_mag has {n_frames}, f0_hz has {f0.shape[0]}")

    power = mag * mag
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    df = float(sr) / float(n_fft)

    breath_mask_freq = (freqs >= 1000.0) & (freqs <= min(8000.0, fmax))
    low_band = (freqs >= 80.0) & (freqs <= 1000.0)
    high_band = (freqs >= 1500.0) & (freqs <= min(6000.0, fmax))

    breathiness = np.full(n_frames, breath_max_db, dtype=np.float32)
    tension = np.zeros(n_frames, dtype=np.float32)
    voiced = f0 > 0.0

    for t in range(n_frames):
        p_t = power[:, t]
        if voiced[t]:
            f0_t = float(f0[t])
            half_w = max(0.25 * f0_t, 1.5 * df)
            harm_mask = np.zeros(n_bins, dtype=bool)
            max_k = int(min(fmax, sr * 0.5) // f0_t)
            for k in range(1, max_k + 1):
                center = k * f0_t
                lo_bin = max(0, int(np.floor((center - half_w) / df)))
                hi_bin = min(n_bins - 1, int(np.ceil((center + half_w) / df)))
                harm_mask[lo_bin : hi_bin + 1] = True

            e_harm = float(np.sum(p_t[harm_mask & breath_mask_freq]))
            e_aper = float(np.sum(p_t[(~harm_mask) & breath_mask_freq]))
            breathiness[t] = 10.0 * np.log10((e_aper + 1e-8) / (e_harm + 1e-8))

            # Evaluate spectral tilt on noise-subtracted harmonic energy so breath noise
            # falling inside harmonic comb bins does not bias tension.
            m_harm_low = harm_mask & low_band
            m_aper_low = (~harm_mask) & low_band
            m_harm_high = harm_mask & high_band
            m_aper_high = (~harm_mask) & high_band

            e_low_raw = float(np.sum(p_t[m_harm_low]))
            e_high_raw = float(np.sum(p_t[m_harm_high]))

            if np.any(m_aper_low):
                noise_low = float(np.median(p_t[m_aper_low])) / 0.693147
                e_low = max(e_low_raw - float(np.sum(m_harm_low)) * noise_low, 1e-12)
            else:
                e_low = e_low_raw

            if np.any(m_aper_high):
                noise_high = float(np.median(p_t[m_aper_high])) / 0.693147
                e_high = max(e_high_raw - float(np.sum(m_harm_high)) * noise_high, 1e-12)
            else:
                e_high = e_high_raw

            tension[t] = np.log(e_high + 1e-6) - np.log(e_low + 1e-6)
        else:
            breathiness[t] = breath_max_db
            e_low = float(np.sum(p_t[low_band]))
            e_high = float(np.sum(p_t[high_band]))
            tension[t] = np.log(e_high + 1e-6) - np.log(e_low + 1e-6)

    if np.any(voiced):
        voiced_b = median_filter(breathiness[voiced], size=3, mode="nearest")
        breathiness[voiced] = np.clip(voiced_b, breath_min_db, breath_max_db)

    tension = np.clip(tension, tension_min, tension_max).astype(np.float32)
    return breathiness.astype(np.float32), tension
