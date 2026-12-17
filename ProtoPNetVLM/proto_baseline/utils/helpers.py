"""Common helper utilities for the ProtoPNet baseline.

The functions in this module are adapted from the original ProtoPNet
implementation (https://github.com/cfchen-duke/ProtoPNet) with light
modernisation for typing, docstrings, and defensive checks.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import torch
from torch import Tensor


def list_of_distances(x: Tensor, y: Tensor) -> Tensor:
    """Return pairwise squared Euclidean distances between the rows of ``x`` and ``y``.

    Args:
        x: Tensor of shape ``(n, d)``.
        y: Tensor of shape ``(m, d)``.

    Returns:
        Tensor of shape ``(n, m)`` containing the squared distances.
    """

    return torch.sum((torch.unsqueeze(x, dim=2) - torch.unsqueeze(y.t(), dim=0)) ** 2, dim=1)


def make_one_hot(target: Tensor, target_one_hot: Tensor) -> None:
    """In-place conversion of integer labels to one-hot vectors.

    Args:
        target: Tensor of integer labels shaped ``(batch,)``.
        target_one_hot: Preallocated tensor shaped ``(batch, num_classes)``.
    """

    target = target.view(-1, 1)
    target_one_hot.zero_()
    target_one_hot.scatter_(dim=1, index=target, value=1.0)


def makedir(path: os.PathLike | str) -> None:
    """Create ``path`` (and parents) if it does not already exist."""

    Path(path).mkdir(parents=True, exist_ok=True)


def print_and_write(message: str, file_obj) -> None:
    """Mirror ``message`` to stdout and the provided file-like object."""

    print(message)
    file_obj.write(message + "\n")


def find_high_activation_crop(activation_map: np.ndarray, percentile: float = 95.0) -> Tuple[int, int, int, int]:
    """Return the bounding box of the high-activation region in ``activation_map``.

    This replicates the behaviour from the original ProtoPNet code: values below
    ``percentile`` are suppressed and the tightest bounding box around the
    remaining activations is returned. If the activation map is completely
    suppressed the entire map is returned.
    """

    if activation_map.ndim != 2:
        raise ValueError("activation_map must be a 2D array")

    threshold = np.percentile(activation_map, percentile)
    mask = np.where(activation_map >= threshold, 1.0, 0.0)

    def _find_bounds(array: Iterable[np.ndarray]) -> Tuple[int, int]:
        lower = 0
        upper = len(array) - 1
        for lower in range(len(array)):
            if np.max(array[lower]) > 0.5:
                break
        else:
            return 0, array.shape[0]

        for upper in range(len(array) - 1, -1, -1):
            if np.max(array[upper]) > 0.5:
                break

        return lower, upper + 1

    lower_y, upper_y = _find_bounds(mask)
    lower_x, upper_x = _find_bounds(mask.T)

    return lower_y, upper_y, lower_x, upper_x


__all__ = [
    "find_high_activation_crop",
    "list_of_distances",
    "makedir",
    "make_one_hot",
    "print_and_write",
]
