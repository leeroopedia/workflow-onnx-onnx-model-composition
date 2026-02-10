"""Composition module - core logic for merging, prefixing, and connecting ONNX models."""

from src.composition.merger import ModelMerger
from src.composition.prefixer import add_namespace_prefix
from src.composition.dimension_expander import expand_output_dimensions
from src.composition.io_mapper import build_io_map, validate_io_map

__all__ = [
    "ModelMerger",
    "add_namespace_prefix",
    "expand_output_dimensions",
    "build_io_map",
    "validate_io_map",
]
