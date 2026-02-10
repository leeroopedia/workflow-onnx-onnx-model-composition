"""Model validation utilities.

Wraps onnx.checker.check_model with additional logging and
user-friendly error reporting.
"""

from __future__ import annotations

import logging

from onnx import ModelProto, checker, shape_inference

logger = logging.getLogger(__name__)


def validate_model(
    model: ModelProto,
    full_check: bool = False,
    run_shape_inference: bool = False,
) -> ModelProto:
    """Validate an ONNX model and optionally run shape inference.

    Args:
        model: The ModelProto to validate.
        full_check: If True, also checks shapes via shape inference
            during validation.
        run_shape_inference: If True, returns a new model with inferred
            shape information populated in value_info fields.

    Returns:
        The original model (if run_shape_inference=False) or a new
        ModelProto with inferred shapes.

    Raises:
        onnx.checker.ValidationError: If the model fails validation.
    """
    logger.info("Validating model '%s'...", model.graph.name)

    checker.check_model(model, full_check=full_check)
    logger.info("Model passed ONNX checker validation")

    if run_shape_inference:
        logger.info("Running shape inference...")
        model = shape_inference.infer_shapes(model)
        logger.info("Shape inference complete")

    return model
