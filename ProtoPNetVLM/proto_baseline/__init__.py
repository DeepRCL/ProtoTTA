"""ProtoPNet model package used by ``protopnet_tta`` (VGG19-BN backbone, modular head).

This is the subset of our ProtoPNet reimplementation needed to build the model and load a
trained checkpoint: the configuration classes, the model, and the receptive-field utilities.
"""

from .config import (
    ExperimentConfig,
    HeadConfig,
    ModelConfig,
    OptimizerConfig,
    TrainingConfig,
    DataConfig,
)
from .model import (
    PrototypeHead,
    LinearPrototypeHead,
    MLPPrototypeHead,
    KANPrototypeHead,
    build_head,
    ProtoPNetModel,
    build_backbone,
)

__all__ = [
    "ExperimentConfig",
    "HeadConfig",
    "ModelConfig",
    "OptimizerConfig",
    "TrainingConfig",
    "DataConfig",
    "PrototypeHead",
    "LinearPrototypeHead",
    "MLPPrototypeHead",
    "KANPrototypeHead",
    "build_head",
    "ProtoPNetModel",
    "build_backbone",
]
