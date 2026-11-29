"""Unit tests for mel alignment and disentangled DSP control extractors."""

import numpy as np
from scipy.signal import butter, sosfilt

from svsproto.config import AudioConfig
from svsproto.features.controls import extract_breathiness_and_tension, extract_energy
from svsproto.features.mel import compute_mel_and_mag


def _make_harmonic(
    sr: int,
    dur: float,
    f0: float,
    n_harmonics: int = 12,
    tilt_exp: float = 1.2,
    noise_amp: float = 0.0,
    amp: float = 0.3,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, n_harmonics + 1):
        if k * f0 >= sr * 0.45:
            break
        sig += (1.0 / (k ** tilt_exp)) * np.sin(2.0 * np.pi * k * f0 * t)
    sig = sig / (np.max(np.abs(sig)) + 1e-6) * amp
    if noise_amp > 0.0:
        noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        sos = butter(2, 1000.0, btype="highpass", fs=sr, output="sos")
        hp_noise = sosfilt(sos, noise).astype(np.float32)
        hp_noise = hp_noise / (np.std(hp_noise) + 1e-6) * noise_amp
        sig = sig + hp_noise
    return sig.astype(np.float32)


def test_mel_frame_alignment_and_log_base() -> None:
    cfg_e = AudioConfig(mel_base="e")
    cfg_10 = AudioConfig(mel_base="10")
    sr = cfg_e.sample_rate
    y = _make_harmonic(sr, dur=1.0, f0=220.0)
    mel_e, mag = compute_mel_and_mag(y, cfg_e)
    mel_10, _ = compute_mel_and_mag(y, cfg_10)

    assert mel_e.shape == (cfg_e.n_mels, len(y) // cfg_e.hop_size)
    assert mag.shape[1] == mel_e.shape[1]
    assert np.all(np.isfinite(mel_e))
    np.testing.assert_allclose(mel_e, mel_10 * np.log(10.0), rtol=1e-4, atol=1e-4)


def test_control_disentanglement() -> None:
    cfg = AudioConfig()
    sr = cfg.sample_rate
    dur = 0.8
    f0_val = 220.0

    quiet = _make_harmonic(sr, dur, f0_val, amp=0.05)
    loud = _make_harmonic(sr, dur, f0_val, amp=0.50)
    _, mag_q = compute_mel_and_mag(quiet, cfg)
    _, mag_l = compute_mel_and_mag(loud, cfg)
    e_q = extract_energy(quiet, cfg.win_size, cfg.hop_size, mag_q.shape[1])
    e_l = extract_energy(loud, cfg.win_size, cfg.hop_size, mag_l.shape[1])
    assert float(np.mean(e_l)) > float(np.mean(e_q)) + 12.0

    # Breathiness increases when high-frequency aspiration noise is added, while harmonic tension stays close
    clean = _make_harmonic(sr, dur, f0_val, tilt_exp=1.3, noise_amp=0.0, amp=0.35)
    breathy = _make_harmonic(sr, dur, f0_val, tilt_exp=1.3, noise_amp=0.20, amp=0.35)
    _, mag_c = compute_mel_and_mag(clean, cfg)
    _, mag_b = compute_mel_and_mag(breathy, cfg)
    f0_arr = np.full(mag_c.shape[1], f0_val, dtype=np.float32)

    b_c, t_c = extract_breathiness_and_tension(mag_c, f0_arr, sr, cfg.n_fft, cfg.fmax)
    b_b, t_b = extract_breathiness_and_tension(mag_b, f0_arr, sr, cfg.n_fft, cfg.fmax)
    assert float(np.min(b_c)) >= -30.0 and float(np.max(b_b)) <= 0.0
    assert float(np.median(b_b)) > float(np.median(b_c)) + 6.0
    assert abs(float(np.median(t_b)) - float(np.median(t_c))) < 1.0

    # Tension increases for brighter harmonic tilt
    dark = _make_harmonic(sr, dur, f0_val, n_harmonics=25, tilt_exp=2.2, amp=0.35)
    bright = _make_harmonic(sr, dur, f0_val, n_harmonics=25, tilt_exp=0.4, amp=0.35)
    _, mag_d = compute_mel_and_mag(dark, cfg)
    _, mag_br = compute_mel_and_mag(bright, cfg)
    _, t_d = extract_breathiness_and_tension(mag_d, f0_arr, sr, cfg.n_fft, cfg.fmax)
    _, t_br = extract_breathiness_and_tension(mag_br, f0_arr, sr, cfg.n_fft, cfg.fmax)
    assert float(np.median(t_br)) > float(np.median(t_d)) + 1.5
