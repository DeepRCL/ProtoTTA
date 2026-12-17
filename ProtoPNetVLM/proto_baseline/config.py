"""
Configuration dataclasses and helpers for ProtoPNet experiments.

Centralising these definitions allows each project member to reuse the same
hyperparameter schema while implementing their respective modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class HeadConfig:
    """Settings that describe how prototype activations are mapped to logits."""

    name: str = "linear"

    # MLP head
    hidden_dims: tuple[int, ...] = field(default_factory=tuple)
    activation: str = "relu"
    dropout: float = 0.0
    final_bias: bool = False

    # KAN head
    kan_hidden_dims: tuple[int, ...] = field(default_factory=tuple)
    kan_grid_size: int = 5
    kan_spline_order: int = 3
    kan_scale_noise: float = 0.1
    kan_scale_base: float = 1.0
    kan_scale_spline: float = 1.0
    kan_grid_eps: float = 0.02
    kan_activation: str = "silu"
    kan_regularize_activation: float = 1.0
    kan_regularize_entropy: float = 1.0


@dataclass
class ModelConfig:
    """Parameters required to construct a ProtoPNet-style feature extractor."""

    base_architecture: str = "vgg19"
    img_size: int = 224
    prototype_shape: tuple[int, int, int, int] = (2000, 128, 1, 1)
    num_classes: int = 200
    prototype_activation: str = "log"
    add_on_layers_type: str = "regular"
    pretrained: bool = True


@dataclass
class OptimizerConfig:
    """Configuration for optimizer hyperparameters."""

    # Learning rates for different components
    lr_features: float = 1e-4
    lr_add_on_layers: float = 3e-3
    lr_prototype_vectors: float = 3e-3
    lr_last_layer: float = 1e-4

    # Optimizer settings
    weight_decay: float = 1e-3
    head_lr_multiplier: float = 1.0
    head_weight_decay: float = 1e-3

    # Scheduler settings
    joint_lr_step_size: int = 5
    joint_lr_gamma: float = 0.1


@dataclass
class TrainingConfig:
    """Controls optimisation horizons and runtime options."""

    warm_epochs: int = 5
    joint_epochs: int = 95
    total_epochs: int = 100
    last_layer_iterations: int = 20
    device: str = "cuda"
    precision: str = "fp32"
    push_start_epoch: int = 10
    push_interval: int = 10
    loss_coefficients: Dict[str, float] = field(
        # default_factory=lambda: {"crs_ent": 1.0, "clst": 0.8, "sep": -0.08, "l1": 1e-4}
        default_factory=lambda: {"crs_ent": 1.0, "clst": 0.8, "sep": 0, "l1": 1e-4}
    )


@dataclass
class DataConfig:
    """Input data layout used to build dataloaders."""

    train_dir: str = ""
    test_dir: str = ""
    push_dir: str = ""
    batch_sizes: Dict[str, int] = field(
        default_factory=lambda: {"train": 80, "test": 100, "push": 75}
    )
    num_workers: int = 4


@dataclass
class ExperimentConfig:
    """Bundle high-level settings for convenience."""

    model: ModelConfig = field(default_factory=ModelConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: Optional[DataConfig] = field(default_factory=DataConfig)
