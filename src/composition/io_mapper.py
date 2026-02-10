"""I/O mapping utilities for connecting ONNX model outputs to inputs.

Provides functions to build and validate the io_map data structure
used by onnx.compose.merge_models to wire model outputs to inputs.
"""

from __future__ import annotations

import logging
from typing import Sequence

from onnx import ModelProto

logger = logging.getLogger(__name__)


def build_io_map(
    m1_output_names: Sequence[str],
    m2_input_names: Sequence[str],
) -> list[tuple[str, str]]:
    """Build an I/O map by pairing outputs from model 1 with inputs of model 2.

    Pairs are created positionally: the first output connects to the first
    input, and so on. Both sequences must have the same length.

    Args:
        m1_output_names: Output names from the first model.
        m2_input_names: Input names from the second model.

    Returns:
        List of (output_name, input_name) tuples.

    Raises:
        ValueError: If the sequences have different lengths.
    """
    if len(m1_output_names) != len(m2_input_names):
        raise ValueError(
            f"Cannot build positional I/O map: model 1 has {len(m1_output_names)} "
            f"outputs but model 2 has {len(m2_input_names)} inputs. "
            "Provide explicit mappings instead."
        )

    io_map = list(zip(m1_output_names, m2_input_names))
    logger.info("Built I/O map with %d connections: %s", len(io_map), io_map)
    return io_map


def validate_io_map(
    io_map: list[tuple[str, str]],
    m1: ModelProto,
    m2: ModelProto,
) -> list[str]:
    """Validate an I/O map against two models.

    Checks that every output name in the map exists in model 1's outputs
    and every input name exists in model 2's inputs.

    Args:
        io_map: The I/O map to validate.
        m1: The first model (outputs side).
        m2: The second model (inputs side).

    Returns:
        List of warning messages (empty if fully valid).

    Raises:
        ValueError: If any name in the I/O map does not exist in the
            corresponding model.
    """
    m1_outputs = {out.name for out in m1.graph.output}
    m2_inputs = {inp.name for inp in m2.graph.input}

    errors = []
    for out_name, in_name in io_map:
        if out_name not in m1_outputs:
            errors.append(
                f"Output '{out_name}' not found in model 1. "
                f"Available outputs: {sorted(m1_outputs)}"
            )
        if in_name not in m2_inputs:
            errors.append(
                f"Input '{in_name}' not found in model 2. "
                f"Available inputs: {sorted(m2_inputs)}"
            )

    if errors:
        raise ValueError("Invalid I/O map:\n" + "\n".join(f"  - {e}" for e in errors))

    logger.info("I/O map validated successfully with %d connections", len(io_map))
    return []
