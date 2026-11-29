"""OpenVPI 44.1kHz NSF-HiFiGAN ONNX vocoder downloader and inference wrapper."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml

from svsproto.config import AudioConfig

DEFAULT_RELEASE_TAG = "nsf-hifigan-44.1k-hop512-128bin-2024.02"
DEFAULT_ASSET_SUBSTRING = "logE.oudep"

VOCODER_PRESETS: dict[str, tuple[str, str]] = {
    "nsf_hifigan_2024": ("nsf-hifigan-44.1k-hop512-128bin-2024.02", "logE.oudep"),
    "pc_nsf_hifigan_2025": ("pc-nsf-hifigan-44.1k-hop512-128bin-2025.02", ".oudep"),
}


def download_openvpi_vocoder(
    dest_dir: str | Path,
    release_tag: str = DEFAULT_RELEASE_TAG,
    asset_substring: str = DEFAULT_ASSET_SUBSTRING,
    preset: str | None = None,
) -> Path:
    """Download and extract an OpenVPI NSF-HiFiGAN `.oudep` package if not present."""
    if preset is not None:
        if preset not in VOCODER_PRESETS:
            raise ValueError(
                f"Unknown vocoder preset={preset!r}; expected one of {sorted(VOCODER_PRESETS)}"
            )
        release_tag, asset_substring = VOCODER_PRESETS[preset]

    dest = Path(dest_dir)
    if any(dest.rglob("vocoder.yaml")) and any(dest.rglob("*.onnx")):
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    api_url = f"https://api.github.com/repos/openvpi/vocoders/releases/tags/{release_tag}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "svsproto"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    asset_url = None
    fallback_oudep_url = None
    for asset in release.get("assets", []):
        name = asset.get("name", "")
        url = asset.get("browser_download_url")
        if asset_substring in name:
            asset_url = url
            break
        if fallback_oudep_url is None and name.endswith(".oudep"):
            fallback_oudep_url = url
    asset_url = asset_url or fallback_oudep_url
    if asset_url is None:
        raise RuntimeError(
            f"Asset matching {asset_substring!r} not found in release {release_tag}"
        )

    archive_path = dest / "vocoder.oudep"
    urllib.request.urlretrieve(asset_url, archive_path)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest)
    archive_path.unlink(missing_ok=True)
    return dest


class NsfHifiGanVocoder:
    """ONNX Runtime wrapper around OpenVPI 44.1kHz NSF-HiFiGAN / PC-NSF-HiFiGAN."""

    def __init__(
        self,
        vocoder_dir: str | Path,
        device: str = "cpu",
        num_threads: int = 0,
    ) -> None:
        self.vocoder_dir = Path(vocoder_dir)
        yaml_path = self.vocoder_dir / "vocoder.yaml"
        if not yaml_path.exists():
            yaml_path = next(self.vocoder_dir.rglob("vocoder.yaml"), yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"vocoder.yaml not found in {self.vocoder_dir}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            self.config: dict[str, Any] = yaml.safe_load(f)

        model_dir = yaml_path.parent
        model_name = self.config.get("model")
        onnx_path = model_dir / model_name if model_name else next(model_dir.glob("*.onnx"))
        if not onnx_path.exists():
            raise FileNotFoundError(f"Vocoder ONNX file not found: {onnx_path}")

        sess_opts = ort.SessionOptions()
        if num_threads > 0:
            sess_opts.intra_op_num_threads = num_threads
            sess_opts.inter_op_num_threads = 1

        avail = set(ort.get_available_providers())
        dev = device.lower()
        if dev == "auto":
            preferred = [
                "CUDAExecutionProvider",
                "CoreMLExecutionProvider",
                "DmlExecutionProvider",
                "DirectMLExecutionProvider",
                "CPUExecutionProvider",
            ]
        elif dev.startswith("cuda"):
            preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif dev == "coreml":
            preferred = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        elif dev in {"dml", "directml"}:
            preferred = ["DmlExecutionProvider", "DirectMLExecutionProvider", "CPUExecutionProvider"]
        else:
            preferred = ["CPUExecutionProvider"]
        providers = [p for p in preferred if p in avail] or ["CPUExecutionProvider"]
        self.providers = providers

        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        self.mel_name = inputs[0].name
        self.f0_name = inputs[1].name
        self.extra_inputs = inputs[2:]
        self.out_name = outputs[0].name
        mel_shape = inputs[0].shape
        self.n_mels = int(self.config.get("num_mel_bins", 128))
        # Detect [B, T, n_mels] vs [B, n_mels, T] from inspected ONNX input shape
        self.mel_time_first = len(mel_shape) == 3 and mel_shape[-1] == self.n_mels

        self.sample_rate = int(self.config.get("sample_rate", 44100))
        self.hop_size = int(self.config.get("hop_size", 512))
        self.mel_base = str(self.config.get("mel_base", "e"))

    def validate_audio_config(self, audio_cfg: AudioConfig) -> None:
        """Fail fast if feature extraction STFT/mel parameters diverge from vocoder.yaml."""
        checks = [
            ("sample_rate", audio_cfg.sample_rate, self.sample_rate),
            ("hop_size", audio_cfg.hop_size, self.hop_size),
            ("win_size", audio_cfg.win_size, int(self.config.get("win_size", 2048))),
            ("n_fft", audio_cfg.n_fft, int(self.config.get("fft_size", 2048))),
            ("n_mels", audio_cfg.n_mels, self.n_mels),
            ("fmin", float(audio_cfg.fmin), float(self.config.get("mel_fmin", 40.0))),
            ("fmax", float(audio_cfg.fmax), float(self.config.get("mel_fmax", 16000.0))),
            ("mel_base", str(audio_cfg.mel_base), self.mel_base),
        ]
        mismatches = [f"{k}: config={a} != vocoder={b}" for k, a, b in checks if a != b]
        if mismatches:
            raise ValueError("AudioConfig mismatches vocoder.yaml:\n  " + "\n  ".join(mismatches))

    def infer(self, mel: np.ndarray, f0_hz: np.ndarray) -> np.ndarray:
        """Synthesize mono waveform from `[n_mels, T]` (or `[1, n_mels, T]`) mel and `[T]` F0 in Hz."""
        mel_arr = np.asarray(mel, dtype=np.float32)
        if mel_arr.ndim == 2:
            if mel_arr.shape[0] != self.n_mels and mel_arr.shape[1] == self.n_mels:
                mel_arr = mel_arr.T
            mel_arr = mel_arr[None, :, :]  # [1, n_mels, T]
        elif mel_arr.ndim == 3 and mel_arr.shape[1] != self.n_mels and mel_arr.shape[2] == self.n_mels:
            mel_arr = np.transpose(mel_arr, (0, 2, 1))

        if mel_arr.shape[1] != self.n_mels:
            raise ValueError(f"Expected {self.n_mels} mel bins, got shape {mel_arr.shape}")

        mel_in = np.transpose(mel_arr, (0, 2, 1)) if self.mel_time_first else mel_arr

        f0_arr = np.asarray(f0_hz, dtype=np.float32)
        if f0_arr.ndim == 1:
            f0_arr = f0_arr[None, :]

        if f0_arr.shape[1] != mel_arr.shape[2]:
            raise ValueError(
                f"Frame mismatch between mel ({mel_arr.shape[2]}) and f0 ({f0_arr.shape[1]})"
            )

        feed: dict[str, np.ndarray] = {
            self.mel_name: np.ascontiguousarray(mel_in, dtype=np.float32),
            self.f0_name: np.ascontiguousarray(f0_arr, dtype=np.float32),
        }
        t_frames = mel_arr.shape[2]
        for extra in self.extra_inputs:
            shape = extra.shape
            if len(shape) == 1:
                feed[extra.name] = np.zeros((1,), dtype=np.float32)
            elif len(shape) == 2:
                dim1 = t_frames if (isinstance(shape[1], str) or shape[1] is None) else int(shape[1])
                feed[extra.name] = np.zeros((1, dim1), dtype=np.float32)
            else:
                dims = [
                    1 if i == 0 else (t_frames if (isinstance(d, str) or d is None) else int(d))
                    for i, d in enumerate(shape)
                ]
                feed[extra.name] = np.zeros(tuple(dims), dtype=np.float32)
        wav = self.session.run([self.out_name], feed)[0]
        return np.asarray(wav, dtype=np.float32).reshape(-1)
