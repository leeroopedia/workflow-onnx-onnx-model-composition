"""Model saving utilities for ONNX models.

Provides functions to save ONNX models to disk with optional external
data storage for large models.
"""

from __future__ import annotations

import logging
from pathlib import Path

import onnx
from onnx import ModelProto

logger = logging.getLogger(__name__)


def save_model(
    model: ModelProto,
    path: str | Path,
    save_as_external_data: bool = False,
    all_tensors_to_one_file: bool = True,
    location: str | None = None,
    size_threshold: int = 1024,
) -> Path:
    """Save an ONNX model to disk.

    Args:
        model: The ModelProto to save.
        path: Output file path (typically .onnx extension).
        save_as_external_data: If True, stores large tensors in a separate file.
        all_tensors_to_one_file: If True, all external tensors go to one file.
        location: Name of the external data file (relative to model path).
        size_threshold: Minimum tensor size in bytes to externalize.

    Returns:
        The Path where the model was saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving model to %s", path)
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=save_as_external_data,
        all_tensors_to_one_file=all_tensors_to_one_file,
        location=location,
        size_threshold=size_threshold,
    )

    size_mb = path.stat().st_size / (1024 * 1024)
    logger.info("Model saved successfully (%.2f MB)", size_mb)
    return path
