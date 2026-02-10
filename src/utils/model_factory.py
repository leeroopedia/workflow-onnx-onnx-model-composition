"""Factory functions for creating simple ONNX models.

Provides helper functions to programmatically build small ONNX models,
useful for testing and demonstrating the composition workflow.
"""

from __future__ import annotations

import logging

import numpy as np
from onnx import ModelProto, TensorProto, checker, helper

logger = logging.getLogger(__name__)


def create_simple_model(
    name: str,
    op_type: str,
    input_names: list[str],
    output_names: list[str],
    input_shapes: list[list[int]],
    output_shapes: list[list[int]],
    input_types: list[int] | None = None,
    output_types: list[int] | None = None,
    opset_version: int = 21,
    **op_kwargs: object,
) -> ModelProto:
    """Create a simple single-operator ONNX model.

    Builds a minimal ONNX model containing one operator node, useful
    for testing composition workflows.

    Args:
        name: Graph name for the model.
        op_type: ONNX operator type (e.g., "Relu", "Sigmoid", "Add").
        input_names: List of input tensor names.
        output_names: List of output tensor names.
        input_shapes: List of shapes for each input tensor.
        output_shapes: List of shapes for each output tensor.
        input_types: Optional list of TensorProto element types for inputs.
            Defaults to FLOAT for all inputs.
        output_types: Optional list of TensorProto element types for outputs.
            Defaults to FLOAT for all outputs.
        opset_version: ONNX opset version. Defaults to 21.
        **op_kwargs: Additional keyword arguments passed as operator attributes.

    Returns:
        A validated ModelProto with a single operator node.

    Example:
        >>> model = create_simple_model(
        ...     name="relu_model",
        ...     op_type="Relu",
        ...     input_names=["X"],
        ...     output_names=["Y"],
        ...     input_shapes=[[1, 10]],
        ...     output_shapes=[[1, 10]],
        ... )
    """
    if input_types is None:
        input_types = [TensorProto.FLOAT] * len(input_names)
    if output_types is None:
        output_types = [TensorProto.FLOAT] * len(output_names)

    inputs = [
        helper.make_tensor_value_info(n, t, s)
        for n, t, s in zip(input_names, input_types, input_shapes)
    ]
    outputs = [
        helper.make_tensor_value_info(n, t, s)
        for n, t, s in zip(output_names, output_types, output_shapes)
    ]

    node = helper.make_node(
        op_type,
        inputs=input_names,
        outputs=output_names,
        name=f"{name}_{op_type}",
        **op_kwargs,
    )

    graph = helper.make_graph(
        nodes=[node],
        name=name,
        inputs=inputs,
        outputs=outputs,
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset_version)],
    )
    model.ir_version = 10

    checker.check_model(model)
    logger.info("Created model '%s' with op '%s'", name, op_type)
    return model
