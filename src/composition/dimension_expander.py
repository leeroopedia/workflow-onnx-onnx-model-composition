"""Output dimension expansion for ONNX models.

Inserts an extra dimension of size 1 at a specified axis for each model
output. Useful for aligning batch dimensions between models before merging.
Wraps onnx.compose.expand_out_dim.
"""

from __future__ import annotations

import logging

from onnx import ModelProto
from onnx.compose import expand_out_dim

logger = logging.getLogger(__name__)


def expand_output_dimensions(
    model: ModelProto,
    dim_idx: int = 0,
    inplace: bool = False,
) -> ModelProto:
    """Insert an extra dimension of extent 1 to each model output.

    This adds an Unsqueeze node after each output to insert a new axis.
    Commonly used when a downstream model expects a batch dimension that
    the upstream model does not produce.

    Args:
        model: The ModelProto whose outputs will be expanded.
        dim_idx: Index where the new dimension is inserted.
            Use 0 for batch dimension at the front, or negative values
            to count from the back.
        inplace: If True, mutate the model directly; otherwise copy first.

    Returns:
        ModelProto with expanded output dimensions.

    Example:
        If a model outputs shape [10, 5] and dim_idx=0, the new output
        shape becomes [1, 10, 5].
    """
    logger.info(
        "Expanding output dimensions of model '%s' at axis %d",
        model.graph.name,
        dim_idx,
    )

    expanded = expand_out_dim(model, dim_idx=dim_idx, inplace=inplace)

    logger.info(
        "Expanded outputs: %s",
        [out.name for out in expanded.graph.output],
    )
    return expanded
