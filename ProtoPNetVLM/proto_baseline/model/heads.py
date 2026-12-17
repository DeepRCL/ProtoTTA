"""
Head modules that transform prototype similarity scores into class logits.

The default ProtoPNet uses a single bias-free linear layer. For experimentation
with richer mappings (e.g., MLPs, KAN), we expose an
extensible interface that can be subclassed or configured via simple factories.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple, Type

import torch
from torch import nn

try:  # only needed for KAN heads; the SICAPv2 checkpoint uses the linear head
	from efficient_kan import KAN
except ImportError:  # pragma: no cover
	KAN = None

try:
	from ..config import HeadConfig  # type: ignore
except ImportError:
	# Fallback when running from 'proto_baseline' where 'model' is top-level
	from config import HeadConfig  # type: ignore


class PrototypeHead(nn.Module):
    """Base interface for modules consuming prototype activations.

    Subclasses receive a tensor of shape ``(batch_size, num_prototypes)`` and
    must return class logits of shape ``(batch_size, num_classes)``.
    """

    def __init__(self, num_prototypes: int, num_classes: int) -> None:
        super().__init__()
        self.num_prototypes = num_prototypes
        self.num_classes = num_classes

    def forward(self, prototype_scores: torch.Tensor) -> torch.Tensor:
        """Transform prototype activations into class logits.

        Args:
            prototype_scores: Tensor of shape ``(batch, num_prototypes)``.

        Returns:
            Tensor of shape ``(batch, num_classes)`` containing logits.
        """
        raise NotImplementedError("PrototypeHead subclasses must implement forward.")

    def reset_parameters(self) -> None:
        """(Optional) Custom parameter initialization hook."""

    def l1_penalty(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return the L1 norm used in the original training objective."""
        raise NotImplementedError("PrototypeHead subclasses must override l1_penalty.")

    def on_prototypes_pruned(
        self,
        keep_indices: Sequence[int],
        core_replacements: Dict[str, Tuple[nn.Parameter, nn.Parameter]] | None = None,
    ) -> Dict[str, Tuple[nn.Parameter, nn.Parameter]]:
        """Allow heads to refresh internal parameters after prototype pruning."""
        self.num_prototypes = len(keep_indices)
        return {}


class LinearPrototypeHead(PrototypeHead):
    """Standard bias-free linear layer used in ProtoPNet."""

    def __init__(
        self,
        num_prototypes: int,
        num_classes: int,
        prototype_class_identity: torch.Tensor | None = None,
        incorrect_strength: float = -0.5,
        base_layer: nn.Linear | None = None,
    ) -> None:
        super().__init__(num_prototypes=num_prototypes, num_classes=num_classes)
        self.linear = base_layer if base_layer is not None else nn.Linear(num_prototypes, num_classes, bias=False)
        if prototype_class_identity is not None:
            self.set_class_connections(
            prototype_class_identity=prototype_class_identity,
            incorrect_strength=incorrect_strength,
        )
        else:
            self.reset_parameters()

    def forward(self, prototype_scores: torch.Tensor) -> torch.Tensor:
        return self.linear(prototype_scores)

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.linear.weight)

    def set_class_connections(
        self,
        prototype_class_identity: torch.Tensor,
        incorrect_strength: float = -0.5,
    ) -> None:
        """Initialize weights to match ProtoPNet's +1/-0.5 scheme.

        Args:
            prototype_class_identity: Tensor of shape
                ``(num_prototypes, num_classes)`` indicating ownership.
            incorrect_strength: Value assigned to connections between a prototype
                and logits of other classes (default: -0.5).
        """
        if prototype_class_identity.dim() != 2:
            raise ValueError("prototype_class_identity must be 2D (num_prototypes x num_classes).")
        if prototype_class_identity.shape[0] != self.num_prototypes:
            raise ValueError("First dimension of prototype_class_identity must match num_prototypes.")
        if prototype_class_identity.shape[1] != self.num_classes:
            raise ValueError("Second dimension of prototype_class_identity must match num_classes.")

        positive_locations = prototype_class_identity.t().to(
            device=self.linear.weight.device,
            dtype=self.linear.weight.dtype,
        )
        negative_locations = 1 - positive_locations
        with torch.no_grad():
            self.linear.weight.copy_(positive_locations + incorrect_strength * negative_locations)

    def l1_penalty(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        weights = self.linear.weight
        if mask is None:
            return weights.norm(p=1)
        return (weights * mask).norm(p=1)

    def on_prototypes_pruned(
        self,
        keep_indices: Sequence[int],
        core_replacements: Dict[str, Tuple[nn.Parameter, nn.Parameter]] | None = None,
    ) -> Dict[str, Tuple[nn.Parameter, nn.Parameter]]:
        replacements = super().on_prototypes_pruned(keep_indices, core_replacements) or {}

        if core_replacements and "core.last_layer.weight" in core_replacements:
            old_weight, new_weight = core_replacements["core.last_layer.weight"]
            self.linear.in_features = self.num_prototypes
            self.linear.weight = new_weight
        else:
            old_weight = self.linear.weight
            device = old_weight.device
            keep_tensor = torch.as_tensor(keep_indices, dtype=torch.long, device=device)
            pruned_weight = old_weight.data.index_select(1, keep_tensor).clone()
            self.linear.weight = nn.Parameter(pruned_weight, requires_grad=True)
            self.linear.in_features = self.num_prototypes
        replacements["head.linear.weight"] = (old_weight, self.linear.weight)
        return replacements


_ACTIVATION_REGISTRY: Dict[str, Type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "identity": nn.Identity,
}


class MLPPrototypeHead(PrototypeHead):
    """Multi-layer perceptron head mapping prototype activations to logits."""

    def __init__(
        self,
        num_prototypes: int,
        num_classes: int,
        hidden_dims: Sequence[int],
        activation: str = "relu",
        dropout: float = 0.0,
        final_bias: bool = False,
    ) -> None:
        if not hidden_dims:
            raise ValueError("MLPPrototypeHead requires at least one hidden layer dimension.")

        super().__init__(num_prototypes=num_prototypes, num_classes=num_classes)

        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        activation_key = activation.lower()
        if activation_key not in _ACTIVATION_REGISTRY:
            raise ValueError(
                f"Unsupported activation '{activation}'. "
                f"Available options: {sorted(_ACTIVATION_REGISTRY.keys())}"
            )
        self.activation_name = activation_key

        activation_cls = _ACTIVATION_REGISTRY[self.activation_name]
        self.activation = activation_cls()

        self.dropout_prob = float(dropout)
        self.dropout = nn.Dropout(p=self.dropout_prob) if self.dropout_prob > 0 else None
        self.final_bias = final_bias

        layer_dims = (num_prototypes, *self.hidden_dims, num_classes)
        linears = []
        for idx in range(len(layer_dims) - 1):
            in_features = layer_dims[idx]
            out_features = layer_dims[idx + 1]
            is_last = idx == len(layer_dims) - 2
            bias = final_bias if is_last else True
            linears.append(nn.Linear(in_features, out_features, bias=bias))
        self.linears = nn.ModuleList(linears)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for linear in self.linears:
            nn.init.kaiming_uniform_(linear.weight, a=math.sqrt(5))
            if linear.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(linear.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(linear.bias, -bound, bound)

    def forward(self, prototype_scores: torch.Tensor) -> torch.Tensor:
        x = prototype_scores
        for idx, linear in enumerate(self.linears):
            x = linear(x)
            if idx < len(self.linears) - 1:
                x = self.activation(x)
                if self.dropout is not None:
                    x = self.dropout(x)
        return x

    def l1_penalty(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.linears[0].weight.new_zeros(())

    def on_prototypes_pruned(
        self,
        keep_indices: Sequence[int],
        core_replacements: Dict[str, Tuple[nn.Parameter, nn.Parameter]] | None = None,
    ) -> Dict[str, Tuple[nn.Parameter, nn.Parameter]]:
        replacements = super().on_prototypes_pruned(keep_indices, core_replacements)
        if replacements is None:
            replacements = {}

        first_linear = self.linears[0]
        old_weight = first_linear.weight
        device = old_weight.device
        keep_tensor = torch.as_tensor(keep_indices, dtype=torch.long, device=device)
        pruned_weight = old_weight.data.index_select(1, keep_tensor).clone()
        first_linear.in_features = self.num_prototypes
        first_linear.weight = nn.Parameter(pruned_weight, requires_grad=True)
        replacements["head.linears.0.weight"] = (old_weight, first_linear.weight)
        return replacements


class KANPrototypeHead(PrototypeHead):
    """Kolmogorov-Arnold network head mapping prototype activations to logits."""

    def __init__(
        self,
        num_prototypes: int,
        num_classes: int,
        hidden_dims: Sequence[int],
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        grid_eps=0.02,
        grid_range=[-1, 15],
        activation: str = "silu",
    ) -> None:
        """Initialize a KAN-based prototype head.
        
        Args:
            num_prototypes: Number of prototype units in the network.
            num_classes: Target number of classes.
            hidden_dims: Sequence of hidden layer dimensions (excludes input/output).
            grid_size: Number of grid intervals for B-spline basis functions.
            spline_order: Degree of the B-spline polynomials.
            scale_noise: Noise scale for spline weight initialization.
            scale_base: Scaling factor for base weight initialization.
            scale_spline: Scaling factor for spline weight initialization.
            grid_eps: Interpolation factor between uniform and adaptive grids (important for update_grid).
            grid_range: Min and max values for the initial spline grid.
            activation: Base activation function name.
        """
        super().__init__(num_prototypes=num_prototypes, num_classes=num_classes)

        activation_key = activation.lower()
        if activation_key not in _ACTIVATION_REGISTRY:
            raise ValueError(
                f"Unsupported activation '{activation}'. "
                f"Available options: {sorted(_ACTIVATION_REGISTRY.keys())}"
            )
        activation_cls = _ACTIVATION_REGISTRY[activation_key]

        if KAN is None:
            raise ImportError("KAN heads need the efficient-kan package")
        hidden_dims = (num_prototypes, *hidden_dims, num_classes)
        self.kan = KAN(
            layers_hidden = hidden_dims,
            grid_size=grid_size,
            spline_order=spline_order,
            scale_noise=scale_noise,
            scale_base=scale_base,
            scale_spline=scale_spline,
            grid_eps=grid_eps,
            grid_range=grid_range,
            base_activation=activation_cls,
        )

    def forward(self, prototype_scores: torch.Tensor, update_grid: bool = False) -> torch.Tensor:
        """Wrapper for the KAN forward pass.
        
        Args:
            prototype_scores: Tensor of shape ``(batch, num_prototypes)``.
            update_grid: If True, adapts spline grids based on input distribution.
        """
        return self.kan(prototype_scores, update_grid)

    def l1_penalty(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Use KAN's spline regularization in place of L1 penalty.
        
        Args:
            mask: Optional mask tensor (ignored for KAN; kept for interface compatibility).
            
        Returns:
            Scalar tensor combining activation and entropy regularization losses.
            
        Note:
            The mask parameter is ignored since KAN uses its own regularization scheme
            that encourages sparsity in spline weights via activation and entropy terms.
        """
        return self.kan.regularization_loss(regularize_activation=1.0, regularize_entropy=1.0)

    def on_prototypes_pruned(
        self,
        keep_indices: Sequence[int],
        core_replacements: Dict[str, Tuple[nn.Parameter, nn.Parameter]] | None = None,
    ) -> Dict[str, Tuple[nn.Parameter, nn.Parameter]]:
        """Prune the first KAN layer to match the reduced number of prototypes.
        
        Args:
            keep_indices: Indices of prototypes to keep.
            core_replacements: Optional dict of parameter replacements from core pruning.
            
        Returns:
            Dictionary mapping parameter names to (old_param, new_param) tuples.
        """
        replacements = super().on_prototypes_pruned(keep_indices, core_replacements) or {}
        
        # Get the first layer of the KAN network (takes prototype scores as input)
        first_layer = self.kan.layers[0]
        device = first_layer.base_weight.device
        keep_tensor = torch.as_tensor(keep_indices, dtype=torch.long, device=device)
        
        # Prune base_weight: shape (out_features, in_features)
        # We need to select columns (in_features dimension)
        old_base_weight = first_layer.base_weight
        pruned_base_weight = old_base_weight.data.index_select(1, keep_tensor).clone()
        first_layer.base_weight = nn.Parameter(pruned_base_weight, requires_grad=True)
        replacements["head.kan.layers.0.base_weight"] = (old_base_weight, first_layer.base_weight)
        
        # Prune spline_weight: shape (out_features, in_features, grid_size + spline_order)
        # We need to select along dimension 1 (in_features)
        old_spline_weight = first_layer.spline_weight
        pruned_spline_weight = old_spline_weight.data.index_select(1, keep_tensor).clone()
        first_layer.spline_weight = nn.Parameter(pruned_spline_weight, requires_grad=True)
        replacements["head.kan.layers.0.spline_weight"] = (old_spline_weight, first_layer.spline_weight)
        
        # Prune spline_scaler if it exists: shape (out_features, in_features)
        if first_layer.enable_standalone_scale_spline:
            old_spline_scaler = first_layer.spline_scaler
            pruned_spline_scaler = old_spline_scaler.data.index_select(1, keep_tensor).clone()
            first_layer.spline_scaler = nn.Parameter(pruned_spline_scaler, requires_grad=True)
            replacements["head.kan.layers.0.spline_scaler"] = (old_spline_scaler, first_layer.spline_scaler)
        
        # Prune grid buffer: shape (in_features, grid_size + 2 * spline_order + 1)
        # We need to select along dimension 0 (in_features)
        old_grid = first_layer.grid
        pruned_grid = old_grid.data.index_select(0, keep_tensor).clone()
        first_layer.register_buffer("grid", pruned_grid)
        
        # Update in_features count
        first_layer.in_features = self.num_prototypes
        
        return replacements


_HEAD_REGISTRY: Dict[str, Type[PrototypeHead]] = {
    "linear": LinearPrototypeHead,
    "mlp": MLPPrototypeHead,
    "kan": KANPrototypeHead,
}


def build_head(
    num_prototypes: int,
    num_classes: int,
    config: HeadConfig | None = None,
    prototype_class_identity: torch.Tensor | None = None,
    base_layer: nn.Linear | None = None,
) -> PrototypeHead:
    """Instantiate a head module from a configuration object.

    Args:
        num_prototypes: Number of prototype units in the network.
        num_classes: Target number of classes.
        config: Optional ``HeadConfig`` describing the desired head. Defaults to
            the standard linear head.

    Returns:
        A ``PrototypeHead`` instance ready to be attached to the model.
    """
    if config is None:
        return LinearPrototypeHead(
            num_prototypes=num_prototypes,
            num_classes=num_classes,
            prototype_class_identity=prototype_class_identity,
            base_layer=base_layer,
        )

    head_type = config.name.lower()
    if head_type not in _HEAD_REGISTRY:
        raise ValueError(
            f"Unknown head type '{config.name}'. Valid options: {list(_HEAD_REGISTRY)}."
        )

    head_cls = _HEAD_REGISTRY[head_type]
    if head_cls is LinearPrototypeHead:
        return LinearPrototypeHead(
            num_prototypes=num_prototypes,
            num_classes=num_classes,
            prototype_class_identity=prototype_class_identity,
            base_layer=base_layer,
        )

    if head_cls is MLPPrototypeHead:
        hidden_dims = config.hidden_dims
        if not hidden_dims:
            raise ValueError("MLP head requires 'hidden_dims' to define at least one hidden layer.")
        return MLPPrototypeHead(
            num_prototypes=num_prototypes,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            activation=config.activation,
            dropout=config.dropout,
            final_bias=config.final_bias,
        )
    
    if head_cls is KANPrototypeHead:
        return KANPrototypeHead(
            num_prototypes=num_prototypes,
            num_classes=num_classes,
            hidden_dims=config.kan_hidden_dims,
            grid_size=config.kan_grid_size,
            spline_order=config.kan_spline_order,
            scale_noise=config.kan_scale_noise,
            scale_base=config.kan_scale_base,
            scale_spline=config.kan_scale_spline,
            grid_eps=config.kan_grid_eps,
            activation=config.kan_activation,
        )

    raise NotImplementedError(f"Head type '{config.name}' is registered but not yet constructed.")
