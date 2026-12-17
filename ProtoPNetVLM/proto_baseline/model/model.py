"""
Model building blocks for a modular ProtoPNet implementation.

This module wires our DenseNet-based ProtoPNet core into a pluggable prediction
head so that future checkpoints can swap the linear classifier for richer
alternatives without touching the prototype machinery.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

try:
	from ..config import HeadConfig, ModelConfig  # type: ignore
except ImportError:
	# Fallback when running from 'proto_baseline' where 'model' is top-level
	from config import HeadConfig, ModelConfig  # type: ignore
from .heads import LinearPrototypeHead, PrototypeHead, build_head
from .core import ProtoPNetCore


def build_backbone(config: ModelConfig) -> ProtoPNetCore:
    """Instantiate the ProtoPNet backbone used by the modular wrapper."""
    return ProtoPNetCore(
        base_architecture=config.base_architecture,
        img_size=config.img_size,
        prototype_shape=config.prototype_shape,
        num_classes=config.num_classes,
        add_on_layers_type=config.add_on_layers_type,
        prototype_activation=config.prototype_activation,
        pretrained=config.pretrained,
    )


class ProtoPNetModel(nn.Module):
    """Wraps the ProtoPNet core with a pluggable prediction head."""

    def __init__(
        self,
        blueprint: ModelConfig,
        head_config: HeadConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = blueprint
        self.core = build_backbone(blueprint)
        head = build_head(
            num_prototypes=self.core.num_prototypes,
            num_classes=self.core.num_classes,
            config=head_config,
            prototype_class_identity=self.core.prototype_class_identity,
            base_layer=getattr(self.core, "last_layer", None),
        )
        self.head = head
        if isinstance(self.head, LinearPrototypeHead):
            # Ensure downstream code can keep referencing ``core.last_layer``.
            self.core.last_layer = self.head.linear

        # Pre-compute and cache receptive-field metadata for downstream utilities.
        self._proto_layer_rf_info: Tuple[float, float, float, float] = tuple(
            self.core.proto_layer_rf_info
        )
        self.core._proto_layer_rf_info = self._proto_layer_rf_info

    @property
    def prototypes(self) -> nn.Parameter:
        """Return the learnable prototype tensor."""
        return self.core.prototype_vectors

    @property
    def num_prototypes(self) -> int:
        """Return the number of prototypes."""
        return self.core.num_prototypes

    @property
    def num_classes(self) -> int:
        """Return the number of classes."""
        return self.core.num_classes

    @property
    def prototype_shape(self) -> tuple:
        """Return the shape of the prototype tensor."""
        return self.core.prototype_shape

    @property
    def epsilon(self) -> float:
        """Return epsilon for numerical stability."""
        return self.core.epsilon

    @property
    def prototype_activation_function(self) -> str:
        """Return the prototype activation function name."""
        return self.core.prototype_activation_function

    @property
    def proto_layer_rf_info(self) -> Tuple[float, float, float, float]:
        """Receptive-field metadata for the prototype layer."""

        return self._proto_layer_rf_info

    @proto_layer_rf_info.setter
    def proto_layer_rf_info(self, value: Tuple[float, float, float, float]) -> None:
        self._proto_layer_rf_info = tuple(value)
        self.core._proto_layer_rf_info = self._proto_layer_rf_info

    @property
    def prototype_class_identity(self):
        """Return the prototype class identity matrix."""
        return self.core.prototype_class_identity

    @property
    def prototype_vectors(self) -> nn.Parameter:
        """Return the learnable prototype tensor (alias for prototypes)."""
        return self.core.prototype_vectors

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute class logits and prototype distances for a batch of images."""
        distances = self.core.prototype_distances(images)
        min_distances = -F.max_pool2d(
            -distances,
            kernel_size=(distances.size(2), distances.size(3)),
        )
        min_distances = min_distances.view(-1, self.core.num_prototypes)
        prototype_scores = self.core.distance_2_similarity(min_distances)
        logits = self.head(prototype_scores)
        return logits, min_distances

    def projection(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the push-forward pass used when projecting prototypes."""
        return self.core.push_forward(images)

    def push_forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the push-forward pass used when projecting prototypes (alias for projection)."""
        return self.core.push_forward(images)

    def prune_prototypes(self, prototypes_to_prune: Sequence[int]) -> dict:
        """Remove prototypes and synchronise bookkeeping with the head."""
        if not prototypes_to_prune:
            return {}

        to_drop = sorted({int(idx) for idx in prototypes_to_prune})
        if not to_drop:
            return {}

        keep_indices = [idx for idx in range(self.core.num_prototypes) if idx not in to_drop]

        replacements = self.core.prune_prototypes(prototypes_to_prune)

        head_module = self.head
        if isinstance(head_module, PrototypeHead):
            head_replacements = head_module.on_prototypes_pruned(
                keep_indices=keep_indices,
                core_replacements=replacements,
            )
            if head_replacements:
                replacements.update(head_replacements)
        else:
            if hasattr(head_module, "num_prototypes"):
                head_module.num_prototypes = self.core.num_prototypes
            if isinstance(head_module, LinearPrototypeHead) and "core.last_layer.weight" in replacements:
                head_module.linear.in_features = self.core.num_prototypes
                head_module.linear.weight = self.core.last_layer.weight
                replacements["head.linear.weight"] = (
                    replacements["core.last_layer.weight"][0],
                    head_module.linear.weight,
                )

        return replacements
