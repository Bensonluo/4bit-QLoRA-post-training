"""Configuration package for QLoRA post-training."""

from typing import Any

from config.base import (
    DataConfig,
    LoggingConfig,
    LoRAConfig,
    ModelConfig,
    TrainingConfig,
)

__all__ = [
    "ModelConfig",
    "LoRAConfig",
    "TrainingConfig",
    "DataConfig",
    "LoggingConfig",
    "DPOConfig",
]


# Imported on first use: `config.dpo` builds its preset config at import time, which
# detects the platform and loads torch. Pages that only need the base config skip that.
def __getattr__(name: str) -> Any:
    if name == "DPOConfig":
        from config.dpo import DPOConfig

        return DPOConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
