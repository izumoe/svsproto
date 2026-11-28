"""svsproto: controllable singing voice synthesis prototype with rectified flow matching."""

from svsproto.config import (
    AudioConfig,
    Config,
    FeatureConfig,
    ModelConfig,
    TrainConfig,
    load_config,
    save_config,
)

__version__ = "0.1.0"

__all__ = [
    "AudioConfig",
    "FeatureConfig",
    "ModelConfig",
    "TrainConfig",
    "Config",
    "load_config",
    "save_config",
]
