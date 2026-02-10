#!/usr/bin/env python3
"""Example: Compose an encoder model with a decoder model.

Demonstrates chaining a linear encoder (MatMul + Add) with a linear decoder
(MatMul + Add) into a single end-to-end model. This simulates composing an
embedding layer with a classification head.

Usage:
    python examples/encoder_decoder.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.composition.merger import ModelMerger
from src.models.inspector import print_model_summary
from src.models.saver import save_model
from src.utils.validation import validate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_linear_model(
    name: str,
    input_name: str,
    output_name: str,
    input_dim: int,
    output_dim: int,
    opset_version: int = 21,
) -> onnx.ModelProto:
    """Build a simple linear model: output = input @ W + b.

    Args:
        name: Graph name.
        input_name: Name of the input tensor.
        output_name: Name of the output tensor.
        input_dim: Size of the input feature dimension.
        output_dim: Size of the output feature dimension.
        opset_version: ONNX opset version.

    Returns:
        A validated ModelProto.
    """
    # Create weight and bias initializers
    W = numpy_helper.from_array(
        np.random.randn(input_dim, output_dim).astype(np.float32),
        name=f"{name}_W",
    )
    b = numpy_helper.from_array(
        np.random.randn(output_dim).astype(np.float32),
        name=f"{name}_b",
    )

    # Define graph structure
    matmul_out = f"{name}_matmul_out"
    matmul_node = helper.make_node(
        "MatMul",
        inputs=[input_name, f"{name}_W"],
        outputs=[matmul_out],
        name=f"{name}_matmul",
    )
    add_node = helper.make_node(
        "Add",
        inputs=[matmul_out, f"{name}_b"],
        outputs=[output_name],
        name=f"{name}_add",
    )

    graph = helper.make_graph(
        nodes=[matmul_node, add_node],
        name=name,
        inputs=[
            helper.make_tensor_value_info(input_name, TensorProto.FLOAT, [1, input_dim])
        ],
        outputs=[
            helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [1, output_dim])
        ],
        initializer=[W, b],
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset_version)],
    )
    model.ir_version = 10
    checker.check_model(model)
    return model


def main() -> None:
    np.random.seed(42)

    # ── Build encoder (input_dim=20 -> hidden_dim=10) ──
    encoder = build_linear_model(
        name="encoder",
        input_name="raw_features",
        output_name="encoded",
        input_dim=20,
        output_dim=10,
    )
    print_model_summary(encoder, label="Encoder")

    # ── Build decoder (hidden_dim=10 -> output_dim=5) ──
    decoder = build_linear_model(
        name="decoder",
        input_name="hidden",
        output_name="predictions",
        input_dim=10,
        output_dim=5,
    )
    print_model_summary(decoder, label="Decoder")

    # ── Compose: encoder -> decoder ──
    merger = ModelMerger()
    composed = merger.merge(
        m1=encoder,
        m2=decoder,
        io_map=[("encoded", "hidden")],
        prefix1="enc/",
        prefix2="dec/",
    )
    print_model_summary(composed, label="Encoder-Decoder Pipeline")

    # ── Validate and save ──
    composed = validate_model(composed, full_check=True)
    output_path = Path("output/encoder_decoder_composed.onnx")
    save_model(composed, output_path)

    # ── Verify with ReferenceEvaluator ──
    from onnx.reference import ReferenceEvaluator

    evaluator = ReferenceEvaluator(composed)
    test_input = np.random.randn(1, 20).astype(np.float32)
    results = evaluator.run(None, {"enc/raw_features": test_input})

    logger.info("Input shape:  %s", test_input.shape)
    logger.info("Output shape: %s", results[0].shape)
    logger.info("Output:       %s", results[0])
    logger.info("Encoder-decoder composition completed successfully!")


if __name__ == "__main__":
    main()
