"""Namespace prefixing for ONNX models.

Adds unique prefixes to all named elements in an ONNX model to prevent
name collisions when merging multiple models. Wraps onnx.compose.add_prefix.
"""

from __future__ import annotations

import logging

from onnx import ModelProto
from onnx.compose import add_prefix

logger = logging.getLogger(__name__)


def add_namespace_prefix(
    model: ModelProto,
    prefix: str,
    rename_nodes: bool = True,
    rename_edges: bool = True,
    rename_inputs: bool = True,
    rename_outputs: bool = True,
    rename_initializers: bool = True,
    rename_value_infos: bool = True,
    rename_functions: bool = True,
    inplace: bool = False,
) -> ModelProto:
    """Add a namespace prefix to all names in an ONNX model.

    This prevents name collisions when two models share identical node,
    edge, input, output, or initializer names. Apply before merging.

    Args:
        model: The ModelProto to prefix.
        prefix: The prefix string (e.g., "encoder/", "step1_").
        rename_nodes: Whether to prefix node names.
        rename_edges: Whether to prefix intermediate edge names.
        rename_inputs: Whether to prefix graph input names.
        rename_outputs: Whether to prefix graph output names.
        rename_initializers: Whether to prefix initializer names.
        rename_value_infos: Whether to prefix value_info names.
        rename_functions: Whether to prefix local function names.
        inplace: If True, mutate the model directly; otherwise copy first.

    Returns:
        ModelProto with prefixed names.
    """
    if not prefix:
        raise ValueError("Prefix must be a non-empty string")

    logger.info(
        "Adding prefix '%s' to model '%s' (inplace=%s)",
        prefix,
        model.graph.name,
        inplace,
    )

    prefixed = add_prefix(
        model,
        prefix=prefix,
        rename_nodes=rename_nodes,
        rename_edges=rename_edges,
        rename_inputs=rename_inputs,
        rename_outputs=rename_outputs,
        rename_initializers=rename_initializers,
        rename_value_infos=rename_value_infos,
        rename_functions=rename_functions,
        inplace=inplace,
    )

    logger.info(
        "Prefixed model inputs: %s",
        [inp.name for inp in prefixed.graph.input],
    )
    logger.info(
        "Prefixed model outputs: %s",
        [out.name for out in prefixed.graph.output],
    )

    return prefixed
