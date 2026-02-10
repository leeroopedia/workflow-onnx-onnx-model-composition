"""Model inspection utilities for ONNX models.

Provides functions to examine model structure, inputs, outputs,
and other metadata useful for planning composition.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from onnx import ModelProto, TensorProto

logger = logging.getLogger(__name__)

# Map ONNX element type enums to readable names
_ELEM_TYPE_NAMES = {
    TensorProto.FLOAT: "float32",
    TensorProto.UINT8: "uint8",
    TensorProto.INT8: "int8",
    TensorProto.UINT16: "uint16",
    TensorProto.INT16: "int16",
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int64",
    TensorProto.STRING: "string",
    TensorProto.BOOL: "bool",
    TensorProto.FLOAT16: "float16",
    TensorProto.DOUBLE: "float64",
}


@dataclass
class TensorInfo:
    """Description of a tensor's name, data type, and shape."""

    name: str
    dtype: str
    shape: list[int | str]


def _get_tensor_info(value_info_proto: object) -> TensorInfo:
    """Extract tensor metadata from a ValueInfoProto."""
    name = value_info_proto.name
    tensor_type = value_info_proto.type.tensor_type
    dtype = _ELEM_TYPE_NAMES.get(tensor_type.elem_type, f"type({tensor_type.elem_type})")
    shape = []
    if tensor_type.HasField("shape"):
        for dim in tensor_type.shape.dim:
            if dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append(dim.dim_value)
    return TensorInfo(name=name, dtype=dtype, shape=shape)


def inspect_model(model: ModelProto) -> dict:
    """Inspect an ONNX model and return a structured summary.

    Args:
        model: The ModelProto to inspect.

    Returns:
        Dictionary with model metadata, inputs, outputs, and node info.
    """
    inputs = [_get_tensor_info(inp) for inp in model.graph.input]
    outputs = [_get_tensor_info(out) for out in model.graph.output]

    opset_versions = {
        (op.domain or "ai.onnx"): op.version for op in model.opset_import
    }

    op_counts: dict[str, int] = {}
    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    return {
        "graph_name": model.graph.name,
        "ir_version": model.ir_version,
        "opset_versions": opset_versions,
        "num_nodes": len(model.graph.node),
        "num_initializers": len(model.graph.initializer),
        "inputs": inputs,
        "outputs": outputs,
        "op_counts": op_counts,
    }


def print_model_summary(model: ModelProto, label: str = "Model") -> None:
    """Print a human-readable summary of an ONNX model.

    Args:
        model: The ModelProto to summarize.
        label: A label to identify the model in output.
    """
    info = inspect_model(model)

    print(f"\n{'=' * 60}")
    print(f"  {label}: {info['graph_name']}")
    print(f"{'=' * 60}")
    print(f"  IR Version:    {info['ir_version']}")
    print(f"  Opset:         {info['opset_versions']}")
    print(f"  Nodes:         {info['num_nodes']}")
    print(f"  Initializers:  {info['num_initializers']}")

    print(f"\n  Inputs ({len(info['inputs'])}):")
    for t in info["inputs"]:
        print(f"    - {t.name}: {t.dtype}{t.shape}")

    print(f"\n  Outputs ({len(info['outputs'])}):")
    for t in info["outputs"]:
        print(f"    - {t.name}: {t.dtype}{t.shape}")

    print(f"\n  Operator Counts:")
    for op, count in sorted(info["op_counts"].items()):
        print(f"    - {op}: {count}")
    print()
