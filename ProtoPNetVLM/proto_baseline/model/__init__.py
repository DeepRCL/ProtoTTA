"""Model components for ProtoPNet."""

from .core import ProtoPNetCore, build_feature_extractor
from .heads import (
    PrototypeHead,
    LinearPrototypeHead,
    MLPPrototypeHead,
    build_head,
    KANPrototypeHead,
)
from .model import ProtoPNetModel, build_backbone

__all__ = [
    "ProtoPNetCore",
    "build_feature_extractor",
    "PrototypeHead",
    "LinearPrototypeHead",
    "MLPPrototypeHead",
    "KANPrototypeHead",
    "build_head",
    "ProtoPNetModel",
    "build_backbone",
]
