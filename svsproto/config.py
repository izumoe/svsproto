"""Configuration dataclasses and YAML serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 44100
    n_fft: int = 2048
    win_size: int = 2048
    hop_size: int = 512
    n_mels: int = 128
    fmin: float = 40.0
    fmax: float = 16000.0
    mel_base: str = "e"  # "e" or "10"
    mel_scale: str = "slaney"
    mel_clip_val: float = 1e-5

    @property
    def frame_rate(self) -> float:
        return float(self.sample_rate) / float(self.hop_size)


@dataclass
class FeatureConfig:
    f0_backend: str = "auto"  # "auto" | "fcpe" | "pyin"
    f0_min: float = 65.0
    f0_max: float = 1100.0
    energy_min_db: float = -80.0
    energy_max_db: float = 0.0
    breathiness_min_db: float = -30.0
    breathiness_max_db: float = 0.0
    tension_min: float = -8.0
    tension_max: float = 4.0


@dataclass
class ModelConfig:
    backbone: str = "convnext"  # "convnext" | "dit"
    cond_dim: int = 256
    hidden_dim: int = 256
    cond_layers: int = 2
    cond_kernel_size: int = 5
    num_layers: int = 10
    num_heads: int = 6
    kernel_size: int = 7
    mlp_ratio: float = 3.0
    n_controls: int = 5  # [log_f0, uv, energy, breathiness, tension]
    cond_drop_prob: float = 0.0
    time_sampling: str = "logit_normal"  # "logit_normal" | "uniform"
    dilations: list[int] = field(default_factory=lambda: [1])
    use_2d_stem: bool = False
    flow_loss_type: str = "l1_mse"  # "l1_mse" | "mse"
    mel_recon_weight: float = 0.0
    mel_recon_min_t: float = 0.0
    high_freq_weight: float = 1.0
    cfg_scale: float = 1.0


@dataclass
class TrainConfig:
    batch_size: int = 16
    max_frames: int = 512
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    total_steps: int = 30000
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    val_every: int = 500
    media_every: int = 2000
    save_every: int = 2000
    log_every: int = 50
    num_workers: int = 2
    amp: bool = True
    seed: int = 42


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return cls(
            audio=AudioConfig(**data.get("audio", {})),
            features=FeatureConfig(**data.get("features", {})),
            model=ModelConfig(**data.get("model", {})),
            train=TrainConfig(**data.get("train", {})),
        )


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.from_dict(raw)


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
