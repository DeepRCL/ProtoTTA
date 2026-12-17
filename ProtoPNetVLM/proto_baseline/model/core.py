"""
Core model components for the ProtoPNet reimplementation.

The classes defined here implement the feature extractor, add-on layers,
prototype similarity computation, and last-layer wiring described in the
original ProtoPNet paper.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models
try:
	from ..utils.receptive_field import compute_proto_layer_rf_info_v2  # type: ignore
except ImportError:
	# Fallback when running scripts from the 'proto_baseline' folder where 'model' is top-level
	from utils.receptive_field import compute_proto_layer_rf_info_v2  # type: ignore

_VGG_CONFIG: Dict[str, Tuple] = {
    "vgg11": (models.vgg11, getattr(models, "VGG11_Weights", None), 512),
    "vgg11_bn": (models.vgg11_bn, getattr(models, "VGG11_BN_Weights", None), 512),
    "vgg13": (models.vgg13, getattr(models, "VGG13_Weights", None), 512),
    "vgg13_bn": (models.vgg13_bn, getattr(models, "VGG13_BN_Weights", None), 512),
    "vgg16": (models.vgg16, getattr(models, "VGG16_Weights", None), 512),
    "vgg16_bn": (models.vgg16_bn, getattr(models, "VGG16_BN_Weights", None), 512),
    "vgg19": (models.vgg19, getattr(models, "VGG19_Weights", None), 512),
    "vgg19_bn": (models.vgg19_bn, getattr(models, "VGG19_BN_Weights", None), 512),
}


def build_feature_extractor(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Construct a VGG feature extractor up to the final convolution block."""
    key = name.lower()
    if key not in _VGG_CONFIG:
        raise ValueError(f"Backbone '{name}' is not supported. Choose from {list(_VGG_CONFIG)}.")

    builder, weights_enum, out_channels = _VGG_CONFIG[key]
    weights = weights_enum.DEFAULT if pretrained and weights_enum is not None else None
    backbone = builder(weights=weights)
    features = backbone.features
    return features, out_channels


class PrototypeAddOn(nn.Module):
    """Channel-reduction stack that maps backbone features to prototype dimension."""

    def __init__(self, in_channels: int, out_channels: int, layout: str = "bottleneck") -> None:
        super().__init__()
        layout = layout.lower()
        layers = nn.Sequential()

        if layout == "regular":
            layers = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
                nn.Sigmoid(),
            )
        elif layout == "bottleneck":
            # Mirror the reference ProtoPNet bottleneck layout. Each stage applies
            # Conv(current→next), ReLU, Conv(next→next), then either ReLU (if shrinking
            # again) or Sigmoid (if we've hit the target channels). For DenseNet-121
            # (1024→256) this yields: Conv(1024→512), ReLU, Conv(512→512), ReLU,
            #                        Conv(512→256), ReLU, Conv(256→256), Sigmoid.
            blocks: List[nn.Module] = []
            current = in_channels
            first_stage = True

            while current > out_channels or first_stage:
                next_channels = max(out_channels, current // 2)
                blocks.append(nn.Conv2d(current, next_channels, kernel_size=1, bias=False))
                blocks.append(nn.ReLU(inplace=True))
                blocks.append(nn.Conv2d(next_channels, next_channels, kernel_size=1, bias=False))
                if next_channels > out_channels:
                    blocks.append(nn.ReLU(inplace=True))
                else:
                    assert next_channels == out_channels
                    blocks.append(nn.Sigmoid())
                current = next_channels
                first_stage = False
            layers = nn.Sequential(*blocks)
        else:
            raise ValueError(f"Unknown add-on layout '{layout}'.")

        self.layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ProtoPNetCore(nn.Module):
    """End-to-end prototype network excluding the externally pluggable head."""

    def __init__(
        self,
        *,
        base_architecture: str,
        img_size: int,
        prototype_shape: Tuple[int, int, int, int],
        num_classes: int,
        add_on_layers_type: str,
        prototype_activation: str,
        pretrained: bool,
    ) -> None:
        super().__init__()
        features, feature_channels = build_feature_extractor(base_architecture, pretrained)
        self.features = features
        self.img_size = img_size
        self.prototype_shape = prototype_shape
        self.num_classes = num_classes
        self.num_prototypes = prototype_shape[0]
        if self.num_prototypes % num_classes != 0:
            raise ValueError("Number of prototypes must be divisible by num_classes.")
        self.prototype_activation = prototype_activation.lower()
        self.epsilon = 1e-4  # Small constant for numerical stability in log activation
        self.base_architecture = base_architecture
        self.add_on_layers = PrototypeAddOn(
            in_channels=feature_channels,
            out_channels=prototype_shape[1],
            layout=add_on_layers_type,
        )

        self.prototype_vectors = nn.Parameter(torch.rand(prototype_shape))
        self.register_buffer("ones", torch.ones(prototype_shape))

        prototypes_per_class = self.num_prototypes // num_classes
        identity = torch.zeros(self.num_prototypes, num_classes, dtype=torch.float32)
        for proto_idx in range(self.num_prototypes):
            class_idx = proto_idx // prototypes_per_class
            identity[proto_idx, class_idx] = 1.0
        self.register_buffer("prototype_class_identity", identity)

        self.last_layer = nn.Linear(self.num_prototypes, num_classes, bias=False)
        self._reset_parameters()
        self._proto_layer_rf_info: Optional[Tuple[float, float, float, float]] = None

    def _reset_parameters(self) -> None:
        for module in self.add_on_layers.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        with torch.no_grad():
            self.prototype_vectors.uniform_(0, 1)
        self.set_last_layer_connections()

    def set_last_layer_connections(self, incorrect_strength: float = -0.5) -> None:
        positive = self.prototype_class_identity.t().to(self.last_layer.weight.device)
        negative = 1 - positive
        with torch.no_grad():
            self.last_layer.weight.copy_(positive + incorrect_strength * negative)

    def conv_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.add_on_layers(x)

    def _l2_convolution(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = F.conv2d(x ** 2, self.ones)
        proto_sq = (self.prototype_vectors ** 2).sum(dim=(1, 2, 3)).view(-1, 1, 1)
        x_proto = F.conv2d(x, self.prototype_vectors)
        return torch.relu(x_sq - 2 * x_proto + proto_sq)

    def prototype_distances(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv_features(x)
        return self._l2_convolution(features)

    def distance_2_similarity(self, distances: torch.Tensor) -> torch.Tensor:
        if self.prototype_activation == "log":
            return torch.log((distances + 1.0) / (distances + 1e-4))
        if self.prototype_activation == "linear":
            return -distances
        raise ValueError(f"Unsupported prototype activation '{self.prototype_activation}'.")

    def push_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.conv_features(x)
        return features, self._l2_convolution(features)

    @property
    def prototype_activation_function(self) -> str:
        """Alias for prototype_activation to match original API."""
        return self.prototype_activation

    @property
    def proto_layer_rf_info(self) -> Tuple[float, float, float, float]:
        """Return cached receptive-field metadata for the prototype layer."""

        if self._proto_layer_rf_info is None:
            self._proto_layer_rf_info = self._compute_proto_layer_rf_info()
        return self._proto_layer_rf_info

    def _compute_proto_layer_rf_info(self) -> Tuple[float, float, float, float]:
        """Compute receptive-field metadata by walking the feature extractor."""

        filter_sizes, strides, paddings = self._collect_receptive_field_layers()
        rf_info = compute_proto_layer_rf_info_v2(
            img_size=self.img_size,
            layer_filter_sizes=filter_sizes,
            layer_strides=strides,
            layer_paddings=paddings,
            prototype_kernel_size=self.prototype_shape[2],
        )
        return tuple(float(value) for value in rf_info)

    def _collect_receptive_field_layers(self) -> Tuple[List[int], List[int], List[Union[str, int]]]:
        """Enumerate convolutional/pooling layers that affect the receptive field."""

        filter_sizes: List[int] = []
        strides: List[int] = []
        paddings: List[Union[str, int]] = []

        def _as_int(value: Union[int, Sequence[int], torch.Size]) -> int:
            if isinstance(value, torch.Size):
                value = tuple(value)
            if isinstance(value, (tuple, list)):
                return int(value[0])
            return int(value)

        def _record(module: nn.Module) -> None:
            if isinstance(module, nn.Conv2d):
                filter_sizes.append(_as_int(module.kernel_size))
                strides.append(_as_int(module.stride))
                padding = module.padding
                if isinstance(padding, str):
                    paddings.append(padding.upper())
                else:
                    paddings.append(_as_int(padding))
            elif isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
                filter_sizes.append(_as_int(module.kernel_size))
                stride = module.stride if module.stride is not None else module.kernel_size
                strides.append(_as_int(stride))
                paddings.append(_as_int(module.padding))

        for module in self.features.modules():
            if module is self.features:
                continue
            _record(module)

        for module in self.add_on_layers.modules():
            if module is self.add_on_layers:
                continue
            _record(module)

        return filter_sizes, strides, paddings

    def prune_prototypes(self, prototypes_to_prune: Sequence[int]) -> Dict[str, Tuple[nn.Parameter, nn.Parameter]]:
        """Remove the selected prototypes and shrink associated parameters.

        Args:
            prototypes_to_prune: Iterable of prototype indices to excise.

        Returns:
            Mapping describing parameter replacements ``old → new`` so that
            optimizers can refresh their references.
        """
        if not prototypes_to_prune:
            return {}

        to_drop = sorted({int(idx) for idx in prototypes_to_prune})
        if not to_drop:
            return {}

        if to_drop[0] < 0 or to_drop[-1] >= self.num_prototypes:
            raise ValueError("Prototype index out of range.")

        keep_indices = [idx for idx in range(self.num_prototypes) if idx not in to_drop]
        if not keep_indices:
            raise ValueError("Cannot prune all prototypes from the model.")
        if len(keep_indices) == self.num_prototypes:
            return {}

        device = self.prototype_vectors.device
        keep_tensor = torch.tensor(keep_indices, dtype=torch.long, device=device)
        replacements: Dict[str, Tuple[nn.Parameter, nn.Parameter]] = {}

        old_prototypes = self.prototype_vectors
        old_last_layer_weight = self.last_layer.weight

        with torch.no_grad():
            # Prototype tensors
            pruned_prototypes = self.prototype_vectors.data.index_select(0, keep_tensor).clone()
        self.prototype_vectors = nn.Parameter(pruned_prototypes, requires_grad=True)
        replacements["core.prototype_vectors"] = (old_prototypes, self.prototype_vectors)

        pruned_ones = self.ones.data.index_select(0, keep_tensor).clone()
        self.ones = nn.Parameter(pruned_ones, requires_grad=False)

        # Class identity buffer
        new_identity = self.prototype_class_identity.index_select(0, keep_tensor).clone()
        self._buffers["prototype_class_identity"] = new_identity
        self.prototype_class_identity = new_identity

        # Last-layer weights keep the corresponding columns
        updated_weight = self.last_layer.weight.data.index_select(1, keep_tensor).clone()
        self.last_layer.weight = nn.Parameter(updated_weight, requires_grad=True)
        self.last_layer.in_features = len(keep_indices)
        replacements["core.last_layer.weight"] = (old_last_layer_weight, self.last_layer.weight)

        self.num_prototypes = len(keep_indices)
        self.prototype_shape = (
            self.num_prototypes,
            self.prototype_shape[1],
            self.prototype_shape[2],
            self.prototype_shape[3],
        )

        return replacements


__all__ = ["ProtoPNetCore", "build_feature_extractor"]
