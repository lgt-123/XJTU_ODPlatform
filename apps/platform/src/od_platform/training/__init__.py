"""训练与评估 — 训练编排、配置管理、评估指标."""

from od_platform.training.config import TrainingConfig
from od_platform.training.trainer import train, validate

__all__ = ["TrainingConfig", "train", "validate"]
