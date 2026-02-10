"""Model loading utilities for ONNX models.

Provides functions to load one or more ONNX models from disk with
validation and informative error handling.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import onnx
from onnx import ModelProto

logger = logging.getLogger(__name__)


def load_model(
    path: str | Path,
    load_external_data: bool = True,
) -> ModelProto:
    """Load a single ONNX model from disk.

    Args:
        path: Path to the .onnx model file.
        load_external_data: Whether to load external tensor data. Set False
            when external data is in a different directory.

    Returns:
        Loaded ModelProto instance.

    Raises:
        FileNotFoundError: If the model file does not exist.
        onnx.checker.ValidationError: If the model is structurally invalid.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    logger.info("Loading model from %s", path)
    model = onnx.load_model(str(path), load_external_data=load_external_data)

    opset = ", ".join(
        f"{op.domain or 'ai.onnx'}={op.version}" for op in model.opset_import
    )
    logger.info(
        "Loaded model '%s' (IR v%d, opset: %s) with %d nodes",
        model.graph.name,
        model.ir_version,
        opset,
        len(model.graph.node),
    )
    return model


def load_models(
    paths: Sequence[str | Path],
    load_external_data: bool = True,
) -> list[ModelProto]:
    """Load multiple ONNX models from disk.

    Args:
        paths: Sequence of paths to .onnx model files.
        load_external_data: Whether to load external tensor data.

    Returns:
        List of loaded ModelProto instances.

    Raises:
        ValueError: If fewer than 2 model paths are provided.
    """
    if len(paths) < 2:
        raise ValueError("At least two model paths are required for composition")

    models = []
    for p in paths:
        models.append(load_model(p, load_external_data=load_external_data))
    return models
