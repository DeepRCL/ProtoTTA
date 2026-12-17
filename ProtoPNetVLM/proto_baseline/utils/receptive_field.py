"""Receptive field utilities for the ProtoPNet baseline.

These helpers keep track of spatial metadata as feature maps pass through the
convolutional stack so that prototype projections can recover the original
image regions that activated most strongly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple, Union
import numpy as np
Numeric = Union[int, float]


@dataclass
class ReceptiveFieldInfo:
    """Simple struct describing the state of the receptive field at a layer."""

    size: float  # spatial resolution (assumed square)
    jump: float  # distance (in pixels) between neighbouring receptive field centers
    receptive: float  # actual receptive field size
    start: float  # center coordinate of the first receptive field

    def as_list(self) -> List[float]:
        return [self.size, self.jump, self.receptive, self.start]

    @classmethod
    def from_sequence(cls, values: Sequence[Numeric]) -> "ReceptiveFieldInfo":
        return cls(size=float(values[0]), jump=float(values[1]), receptive=float(values[2]), start=float(values[3]))

    def propagate(self, filter_size: int, stride: int, padding: Union[str, int]) -> "ReceptiveFieldInfo":
        n_out, pad_total = _resolve_output_geometry(
            input_size=self.size,
            filter_size=filter_size,
            stride=stride,
            padding=padding,
        )
        half_pad = math.floor(pad_total / 2)
        jump = self.jump * stride
        receptive = self.receptive + (filter_size - 1) * self.jump
        start = self.start + ((filter_size - 1) / 2 - half_pad) * self.jump
        return ReceptiveFieldInfo(size=n_out, jump=jump, receptive=receptive, start=start)


def _resolve_output_geometry(
    input_size: float,
    filter_size: int,
    stride: int,
    padding: Union[str, int],
) -> Tuple[float, int]:
    if isinstance(padding, str):
        mode = padding.upper()
        if mode == "SAME":
            n_out = math.ceil(float(input_size) / float(stride))
            remainder = input_size % stride
            pad = max(filter_size - (stride if remainder == 0 else remainder), 0)
        elif mode == "VALID":
            n_out = math.ceil(float(input_size - filter_size + 1) / float(stride))
            pad = 0
        else:
            raise ValueError(f"Unsupported padding mode: {padding}")
    else:
        numeric_padding = padding
        if hasattr(numeric_padding, "item") and not isinstance(numeric_padding, str):
            try:
                numeric_padding = numeric_padding.item()
            except ValueError:
                pass
        try:
            pad_value = float(numeric_padding)
        except (TypeError, ValueError):
            try:
                pad_value = float(np.asarray(numeric_padding).item())
            except Exception as exc:
                raise ValueError(f"Unsupported padding mode: {padding}") from exc
        pad = int(pad_value) * 2
        n_out = math.floor((input_size - filter_size + pad) / stride) + 1

    # Sanity check mirroring the original implementation.
    assert n_out == math.floor((input_size - filter_size + pad) / stride) + 1
    return n_out, pad


def compute_layer_rf_info(
    layer_filter_size: int,
    layer_stride: int,
    layer_padding: Union[str, int],
    previous_layer_rf_info: Sequence[Numeric],
) -> List[Numeric]:
    """Propagate receptive-field metadata through a single layer."""

    info = ReceptiveFieldInfo.from_sequence(previous_layer_rf_info)
    return info.propagate(layer_filter_size, layer_stride, layer_padding).as_list()


def compute_rf_protoL_at_spatial_location(
    img_size: int,
    height_index: int,
    width_index: int,
    protoL_rf_info: Sequence[Numeric],
) -> List[int]:
    """Return receptive field bounds for a location in the prototype layer."""

    info = ReceptiveFieldInfo.from_sequence(protoL_rf_info)

    if height_index >= info.size or width_index >= info.size:
        raise ValueError("prototype coordinates exceed layer dimensions")

    center_h = info.start + height_index * info.jump
    center_w = info.start + width_index * info.jump

    rf_start_height = max(int(center_h - (info.receptive / 2)), 0)
    rf_end_height = min(int(center_h + (info.receptive / 2)), img_size)
    rf_start_width = max(int(center_w - (info.receptive / 2)), 0)
    rf_end_width = min(int(center_w + (info.receptive / 2)), img_size)

    return [rf_start_height, rf_end_height, rf_start_width, rf_end_width]


def compute_rf_prototype(
    img_size: int,
    prototype_patch_index: Sequence[int],
    protoL_rf_info: Sequence[Numeric],
) -> List[int]:
    """Return receptive field information for a single prototype."""

    img_index, height_index, width_index = prototype_patch_index
    rf_bounds = compute_rf_protoL_at_spatial_location(img_size, height_index, width_index, protoL_rf_info)
    return [img_index, *rf_bounds]


def compute_rf_prototypes(
    img_size: int,
    prototype_patch_indices: Iterable[Sequence[int]],
    protoL_rf_info: Sequence[Numeric],
) -> List[List[int]]:
    """Return receptive field information for a collection of prototypes."""

    return [compute_rf_prototype(img_size, idx, protoL_rf_info) for idx in prototype_patch_indices]


def compute_proto_layer_rf_info_v2(
    img_size: int,
    layer_filter_sizes: Sequence[int],
    layer_strides: Sequence[int],
    layer_paddings: Sequence[Union[str, int]],
    prototype_kernel_size: int,
) -> List[Numeric]:
    """Return prototype-layer receptive-field metadata from explicit layer specs."""

    if not (len(layer_filter_sizes) == len(layer_strides) == len(layer_paddings)):
        raise ValueError("Layer metadata lists must be the same length")

    rf_info = ReceptiveFieldInfo(size=img_size, jump=1, receptive=1, start=0.5)

    for filter_size, stride, padding in zip(layer_filter_sizes, layer_strides, layer_paddings):
        rf_info = rf_info.propagate(filter_size, stride, padding)

    rf_info = rf_info.propagate(prototype_kernel_size, 1, "VALID")
    return rf_info.as_list()


__all__ = [
    "compute_layer_rf_info",
    "compute_proto_layer_rf_info_v2",
    "compute_rf_prototype",
    "compute_rf_prototypes",
    "compute_rf_protoL_at_spatial_location",
]
