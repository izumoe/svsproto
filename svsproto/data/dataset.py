"""Cached dataset, normalization stats, collation, and synthetic test generator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from svsproto.config import Config
from svsproto.data.phonemes import PhonemeVocab, rasterize_phonemes
from svsproto.features.extract import extract_all


@dataclass
class FeatureStats:
    mel_mean: np.ndarray  # [n_mels]
    mel_std: np.ndarray  # [n_mels]
    ctrl_mean: np.ndarray  # [5]: [log_f0, uv, energy, breathiness, tension]
    ctrl_std: np.ndarray  # [5]

    def normalize_mel(self, mel: np.ndarray) -> np.ndarray:
        return ((mel - self.mel_mean[:, None]) / self.mel_std[:, None]).astype(np.float32)

    def denormalize_mel(self, mel_norm: np.ndarray) -> np.ndarray:
        return (mel_norm * self.mel_std[:, None] + self.mel_mean[:, None]).astype(np.float32)

    def normalize_controls(self, controls: np.ndarray) -> np.ndarray:
        """Normalize [5, T] controls, zero unvoiced breathiness, and clamp outliers."""
        out = (controls - self.ctrl_mean[:, None]) / self.ctrl_std[:, None]
        uv_mask = controls[1] > 0.5
        out[1] = controls[1]
        # Zero normalized breathiness on unvoiced frames so uv==0 doesn't inject +14sigma shocks
        out[3] = np.where(uv_mask, out[3], 0.0)
        for idx in (0, 2, 3, 4):
            out[idx] = np.clip(out[idx], -5.0, 5.0)
        return out.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mel_mean": self.mel_mean.tolist(),
            "mel_std": self.mel_std.tolist(),
            "ctrl_mean": self.ctrl_mean.tolist(),
            "ctrl_std": self.ctrl_std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureStats:
        return cls(
            mel_mean=np.asarray(data["mel_mean"], dtype=np.float32),
            mel_std=np.maximum(np.asarray(data["mel_std"], dtype=np.float32), 1e-4),
            ctrl_mean=np.asarray(data["ctrl_mean"], dtype=np.float32),
            ctrl_std=np.maximum(np.asarray(data["ctrl_std"], dtype=np.float32), 1e-4),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> FeatureStats:
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class CachedSVSDataset(Dataset):
    """Dataset backed by preprocessed `.npz` utterance files."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        max_frames: int | None = 512,
        stats: FeatureStats | None = None,
        seed: int = 42,
        cache_in_ram: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_frames = max_frames if split == "train" else None
        self.stats = stats or FeatureStats.load(self.data_dir / "stats.json")
        self.rng = np.random.default_rng(seed)

        manifest_path = self.data_dir / f"{split}.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        self.entries: list[dict[str, Any]] = entries
        self._ram_cache: list[dict[str, Any]] | None = None
        if cache_in_ram:
            if len(self.entries) > 20:
                from tqdm import tqdm

                it = tqdm(self.entries, desc=f"Caching {split} in RAM")
            else:
                it = self.entries
            self._ram_cache = [self._load_entry(e) for e in it]

    def __len__(self) -> int:
        return len(self.entries)

    def _load_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        npz_path = self.data_dir / entry["path"]
        with np.load(npz_path) as data:
            mel = data["mel"].astype(np.float32)  # [n_mels, T]
            ph_ids = data["ph_ids"].astype(np.int64)  # [T]
            ph_pos = data["ph_pos"].astype(np.float32)  # [T]
            ph_dur_log = data["ph_dur_log"].astype(np.float32)  # [T]
            controls = np.stack(
                [
                    data["log_f0"].astype(np.float32),
                    data["uv"].astype(np.float32),
                    data["energy"].astype(np.float32),
                    data["breathiness"].astype(np.float32),
                    data["tension"].astype(np.float32),
                ],
                axis=0,
            )

        return {
            "utt_id": entry["utt_id"],
            "mel": self.stats.normalize_mel(mel),
            "ph_ids": ph_ids,
            "ph_pos": ph_pos,
            "ph_dur_log": ph_dur_log,
            "controls": self.stats.normalize_controls(controls),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self._ram_cache[idx] if self._ram_cache is not None else self._load_entry(self.entries[idx])
        mel = item["mel"]
        ph_ids = item["ph_ids"]
        ph_pos = item["ph_pos"]
        ph_dur_log = item["ph_dur_log"]
        controls = item["controls"]

        t_len = mel.shape[1]
        if self.max_frames is not None and t_len > self.max_frames:
            start = int(self.rng.integers(0, t_len - self.max_frames + 1))
            end = start + self.max_frames
            mel = mel[:, start:end]
            ph_ids = ph_ids[start:end]
            ph_pos = ph_pos[start:end]
            ph_dur_log = ph_dur_log[start:end]
            controls = controls[:, start:end]

        return {
            "utt_id": item["utt_id"],
            "mel": torch.from_numpy(np.array(mel, copy=True)),
            "ph_ids": torch.from_numpy(np.array(ph_ids, copy=True)),
            "ph_pos": torch.from_numpy(np.array(ph_pos, copy=True)),
            "ph_dur_log": torch.from_numpy(np.array(ph_dur_log, copy=True)),
            "controls": torch.from_numpy(np.array(controls, copy=True)),
            "length": int(mel.shape[1]),
        }


def collate_svs_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-pad variable-length SVS items into a batch dictionary."""
    bsz = len(items)
    max_t = max(it["length"] for it in items)
    n_mels = items[0]["mel"].shape[0]
    n_ctrl = items[0]["controls"].shape[0]

    mel = torch.zeros(bsz, n_mels, max_t, dtype=torch.float32)
    ph_ids = torch.zeros(bsz, max_t, dtype=torch.long)
    ph_pos = torch.zeros(bsz, max_t, dtype=torch.float32)
    ph_dur_log = torch.zeros(bsz, max_t, dtype=torch.float32)
    controls = torch.zeros(bsz, n_ctrl, max_t, dtype=torch.float32)
    mask = torch.zeros(bsz, max_t, dtype=torch.bool)
    lengths = torch.zeros(bsz, dtype=torch.long)
    utt_ids: list[str] = []

    for i, it in enumerate(items):
        t = it["length"]
        mel[i, :, :t] = it["mel"]
        ph_ids[i, :t] = it["ph_ids"]
        ph_pos[i, :t] = it["ph_pos"]
        ph_dur_log[i, :t] = it["ph_dur_log"]
        controls[i, :, :t] = it["controls"]
        mask[i, :t] = True
        lengths[i] = t
        utt_ids.append(it["utt_id"])

    return {
        "utt_id": utt_ids,
        "mel": mel,
        "ph_ids": ph_ids,
        "ph_pos": ph_pos,
        "ph_dur_log": ph_dur_log,
        "controls": controls,
        "mask": mask,
        "lengths": lengths,
    }


class StatsAccumulator:
    """Streaming dataset statistics with voiced-only normalization for pitch, breathiness, and tension."""

    VOICED_INDICES = (0, 3, 4)

    def __init__(self, n_mels: int, n_controls: int = 5) -> None:
        self.mel_sum = np.zeros(n_mels, dtype=np.float64)
        self.mel_sq = np.zeros(n_mels, dtype=np.float64)
        self.ctrl_sum = np.zeros(n_controls, dtype=np.float64)
        self.ctrl_sq = np.zeros(n_controls, dtype=np.float64)
        self.voiced_sum = np.zeros(n_controls, dtype=np.float64)
        self.voiced_sq = np.zeros(n_controls, dtype=np.float64)
        self.total_frames = 0
        self.voiced_frames = 0

    def update(self, mel: np.ndarray, controls: np.ndarray, uv: np.ndarray) -> None:
        self.mel_sum += np.sum(mel, axis=1)
        self.mel_sq += np.sum(mel.astype(np.float64) ** 2, axis=1)
        self.ctrl_sum += np.sum(controls, axis=1)
        self.ctrl_sq += np.sum(controls.astype(np.float64) ** 2, axis=1)
        self.total_frames += int(mel.shape[1])

        voiced = uv > 0.5
        if np.any(voiced):
            v_ctrl = controls[:, voiced]
            self.voiced_sum += np.sum(v_ctrl, axis=1)
            self.voiced_sq += np.sum(v_ctrl.astype(np.float64) ** 2, axis=1)
            self.voiced_frames += int(np.sum(voiced))

    def finalize(self) -> FeatureStats:
        if self.total_frames == 0:
            raise RuntimeError("No frames accumulated for FeatureStats.")
        mel_mean = (self.mel_sum / self.total_frames).astype(np.float32)
        mel_var = np.maximum(self.mel_sq / self.total_frames - mel_mean.astype(np.float64) ** 2, 1e-6)
        mel_std = np.sqrt(mel_var).astype(np.float32)

        ctrl_mean = (self.ctrl_sum / self.total_frames).astype(np.float32)
        ctrl_var = np.maximum(self.ctrl_sq / self.total_frames - ctrl_mean.astype(np.float64) ** 2, 1e-6)
        ctrl_std = np.sqrt(ctrl_var).astype(np.float32)

        if self.voiced_frames > 0:
            v_mean = (self.voiced_sum / self.voiced_frames).astype(np.float32)
            v_var = np.maximum(self.voiced_sq / self.voiced_frames - v_mean.astype(np.float64) ** 2, 1e-6)
            v_std = np.sqrt(v_var).astype(np.float32)
            for idx in self.VOICED_INDICES:
                ctrl_mean[idx] = v_mean[idx]
                ctrl_std[idx] = v_std[idx]

        # Keep uv binary flag unscaled
        ctrl_mean[1] = 0.0
        ctrl_std[1] = 1.0
        return FeatureStats(
            mel_mean=mel_mean, mel_std=mel_std, ctrl_mean=ctrl_mean, ctrl_std=ctrl_std
        )


def _synth_test_utterance_audio(
    sr: int,
    dur_sec: float,
    f0_hz: float,
    breath_level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n_samples = int(round(dur_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    vib = 1.0 + 0.015 * np.sin(2.0 * np.pi * 5.2 * t)
    phase = 2.0 * np.pi * np.cumsum(f0_hz * vib) / float(sr)
    sig = np.zeros_like(t)
    for k in range(1, 10):
        sig += (1.0 / (k ** 1.15)) * np.sin(k * phase)
    noise = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    mix = 0.25 * sig + breath_level * noise
    env = np.minimum(1.0, np.minimum(t / 0.03, (dur_sec - t) / 0.03)).astype(np.float32)
    return np.clip(mix * np.maximum(env, 0.0), -0.95, 0.95).astype(np.float32)


def create_synthetic_cached_dataset(
    out_dir: str | Path,
    cfg: Config,
    n_train: int = 8,
    n_val: int = 2,
    seed: int = 123,
) -> Path:
    """Create a small synthetic cached `.npz` dataset for smoke tests and CI."""
    out = Path(out_dir)
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    vocab_tokens = ["a", "e", "i", "o", "u", "n", "l", "s"]
    vocab = PhonemeVocab.build_from_utterances([vocab_tokens])
    vocab.save(out / "vocab.json")

    stats_acc = StatsAccumulator(cfg.audio.n_mels)

    train_entries: list[dict[str, Any]] = []
    val_entries: list[dict[str, Any]] = []

    total = n_train + n_val
    for idx in range(total):
        utt_id = f"syn_{idx:03d}"
        phs = ["SP", "l", "a", "s", "i", "SP"]
        durs = [0.1, 0.15, 0.45, 0.15, 0.45, 0.1]
        total_dur = sum(durs)
        f0_base = float(220.0 * (2.0 ** (idx / 12.0)))
        audio = _synth_test_utterance_audio(
            cfg.audio.sample_rate, total_dur, f0_base, breath_level=0.04, rng=rng
        )
        bundle = extract_all(audio, cfg, f0_backend="pyin")
        rast = rasterize_phonemes(
            phs, durs, bundle.n_frames, cfg.audio.sample_rate, cfg.audio.hop_size, vocab
        )
        rel_path = f"features/{utt_id}.npz"
        np.savez(
            out / rel_path,
            mel=bundle.mel,
            f0_hz=bundle.f0_hz,
            log_f0=bundle.log_f0,
            uv=bundle.uv,
            energy=bundle.energy,
            breathiness=bundle.breathiness,
            tension=bundle.tension,
            ph_ids=rast["ph_ids"],
            ph_pos=rast["ph_pos"],
            ph_dur_log=rast["ph_dur_log"],
        )

        stats_acc.update(bundle.mel, bundle.controls_matrix(), bundle.uv)

        rec = {"utt_id": utt_id, "path": rel_path, "n_frames": bundle.n_frames}
        if idx < n_train:
            train_entries.append(rec)
        else:
            val_entries.append(rec)

    stats = stats_acc.finalize()
    stats.save(out / "stats.json")

    with open(out / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_entries, f, indent=2)
    with open(out / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_entries, f, indent=2)
    return out
