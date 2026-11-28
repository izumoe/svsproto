"""Pitch (F0) extraction using TorchFCPE or deterministic pYIN fallback."""

from __future__ import annotations

import importlib.util
from functools import lru_cache

import librosa
import numpy as np
import torch


def has_torchfcpe() -> bool:
    return importlib.util.find_spec("torchfcpe") is not None


@lru_cache(maxsize=4)
def _load_fcpe_model(device: str):
    from torchfcpe import spawn_bundled_infer_model

    return spawn_bundled_infer_model(device=device)


def _align_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[0] == target_len:
        return arr
    if arr.shape[0] > target_len:
        return arr[:target_len]
    pad = target_len - arr.shape[0]
    edge_val = float(arr[-1]) if arr.size > 0 else 0.0
    return np.pad(arr, (0, pad), mode="constant", constant_values=edge_val)


def extract_f0(
    audio: np.ndarray,
    sr: int,
    hop_size: int,
    n_frames: int,
    backend: str = "auto",
    f0_min: float = 65.0,
    f0_max: float = 1100.0,
    device: str = "cpu",
) -> np.ndarray:
    """Extract F0 contour in Hz aligned to `n_frames`. Unvoiced frames are 0.0."""
    chosen = backend
    if chosen == "auto":
        chosen = "fcpe" if has_torchfcpe() else "pyin"

    audio_np = np.asarray(audio, dtype=np.float32).reshape(-1)
    if chosen == "fcpe":
        if not has_torchfcpe():
            raise ImportError(
                "torchfcpe is not installed. Install with `pip install torchfcpe` or use backend='pyin'."
            )
        fcpe_sr = 16000
        audio_16k = (
            librosa.resample(audio_np, orig_sr=sr, target_sr=fcpe_sr, res_type="soxr_hq")
            if sr != fcpe_sr
            else audio_np
        )
        tensor = torch.from_numpy(audio_16k).float().unsqueeze(0).unsqueeze(-1).to(device)
        model = _load_fcpe_model(device)
        with torch.no_grad():
            f0 = model.infer(
                tensor,
                sr=fcpe_sr,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=f0_min,
                f0_max=f0_max,
                interp_uv=False,
                output_interp_target_length=n_frames,
            )
        f0_np = f0.squeeze().detach().cpu().numpy().astype(np.float32)
        f0_np = np.where(np.isfinite(f0_np) & (f0_np >= f0_min), f0_np, 0.0).astype(np.float32)
        return _align_length(f0_np, n_frames)

    if chosen == "pyin":
        # Downsample internally to 16kHz for faster and cleaner pYIN pitch tracking,
        # scaling hop_length proportionally and aligning to exact `n_frames`.
        work_sr = 16000
        if sr != work_sr:
            audio_work = librosa.resample(audio_np, orig_sr=sr, target_sr=work_sr, res_type="soxr_hq")
            work_hop = max(1, int(round(hop_size * work_sr / sr)))
        else:
            audio_work = audio_np
            work_hop = hop_size
        f0_raw, voiced_flag, _ = librosa.pyin(
            audio_work,
            fmin=f0_min,
            fmax=f0_max,
            sr=work_sr,
            frame_length=2048,
            hop_length=work_hop,
            center=True,
        )
        f0_clean = np.where(
            voiced_flag & np.isfinite(f0_raw) & (f0_raw >= f0_min),
            f0_raw,
            0.0,
        ).astype(np.float32)
        # Resample frame grid linearly on voiced indices if ratio differed slightly
        if f0_clean.shape[0] != n_frames and f0_clean.shape[0] > 1:
            src_x = np.linspace(0.0, 1.0, f0_clean.shape[0])
            dst_x = np.linspace(0.0, 1.0, n_frames)
            # Nearest-neighbor for voiced/unvoiced mask, linear on voiced log-f0
            uv_src = (f0_clean > 0).astype(np.float32)
            uv_dst = np.interp(dst_x, src_x, uv_src) >= 0.5
            if np.any(f0_clean > 0):
                voiced_idx = np.flatnonzero(f0_clean > 0)
                interp_log = np.interp(
                    dst_x,
                    src_x[voiced_idx],
                    np.log(f0_clean[voiced_idx]),
                )
                f0_clean = np.where(uv_dst, np.exp(interp_log), 0.0).astype(np.float32)
            else:
                f0_clean = np.zeros(n_frames, dtype=np.float32)
        return _align_length(f0_clean, n_frames)

    raise ValueError(f"Unsupported F0 backend {backend!r}; expected 'auto', 'fcpe', or 'pyin'.")


def process_f0(f0_hz: np.ndarray, default_unvoiced_hz: float = 220.0) -> dict[str, np.ndarray]:
    """Convert raw F0 (0 for unvoiced) into uv flag, log-interpolated F0, and log2(f0/440)."""
    f0 = np.asarray(f0_hz, dtype=np.float32).reshape(-1)
    uv = (f0 > 0.0).astype(np.float32)
    voiced_idx = np.flatnonzero(uv > 0.5)

    if voiced_idx.size == 0:
        f0_interp = np.full_like(f0, default_unvoiced_hz, dtype=np.float32)
    else:
        all_idx = np.arange(f0.shape[0], dtype=np.float32)
        log_voiced = np.log(f0[voiced_idx])
        f0_interp = np.exp(np.interp(all_idx, voiced_idx.astype(np.float32), log_voiced)).astype(
            np.float32
        )

    log_f0 = np.log2(np.maximum(f0_interp, 1e-3) / 440.0).astype(np.float32)
    return {
        "f0_hz": np.where(uv > 0.5, f0, 0.0).astype(np.float32),
        "uv": uv,
        "f0_interp_hz": f0_interp,
        "log_f0": log_f0,
    }
