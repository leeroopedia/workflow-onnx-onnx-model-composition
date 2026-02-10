#!/usr/bin/env python3
"""Demonstrate the ONNX Model Composition workflow end-to-end.

Creates two simple models (a Relu stage and a Sigmoid stage), composes
them into a single model, and verifies the result with the ONNX
ReferenceEvaluator.

Usage:
    python scripts/demo.py
    python scripts/demo.py --output demo_composed.onnx
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.composition.merger import ModelMerger
from src.models.inspector import print_model_summary
from src.models.saver import save_model
from src.utils.model_factory import create_simple_model
from src.utils.validation import validate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=str,
        default="demo_composed.onnx",
        help="Output path for the composed model (default: demo_composed.onnx)",
    )
    args = parser.parse_args()

    # ── Step 1: Create two simple models ──
    logger.info("Creating Model 1: Relu activation")
    model_relu = create_simple_model(
        name="relu_stage",
        op_type="Relu",
        input_names=["X"],
        output_names=["relu_out"],
        input_shapes=[[1, 10]],
        output_shapes=[[1, 10]],
    )
    print_model_summary(model_relu, label="Model 1 (Relu)")

    logger.info("Creating Model 2: Sigmoid activation")
    model_sigmoid = create_simple_model(
        name="sigmoid_stage",
        op_type="Sigmoid",
        input_names=["sigmoid_in"],
        output_names=["Y"],
        input_shapes=[[1, 10]],
        output_shapes=[[1, 10]],
    )
    print_model_summary(model_sigmoid, label="Model 2 (Sigmoid)")

    # ── Step 2: Define the I/O map ──
    io_map = [("relu_out", "sigmoid_in")]
    logger.info("I/O map: %s", io_map)

    # ── Step 3: Merge the models ──
    merger = ModelMerger()
    composed = merger.merge(
        m1=model_relu,
        m2=model_sigmoid,
        io_map=io_map,
        prefix1="stage1/",
        prefix2="stage2/",
    )
    print_model_summary(composed, label="Composed Model (Relu -> Sigmoid)")

    # ── Step 4: Validate ──
    composed = validate_model(composed, full_check=True)
    logger.info("Composed model passed validation")

    # ── Step 5: Save ──
    save_model(composed, args.output)

    # ── Step 6: Verify with ReferenceEvaluator ──
    logger.info("Verifying composed model with ReferenceEvaluator...")
    from onnx.reference import ReferenceEvaluator

    evaluator = ReferenceEvaluator(composed)
    test_input = np.array([[-1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, -9.0, 10.0]], dtype=np.float32)
    results = evaluator.run(None, {"stage1/X": test_input})

    # Expected: sigmoid(relu(x)) — negatives become 0 -> sigmoid(0)=0.5,
    # positives pass through relu then sigmoid
    expected = 1.0 / (1.0 + np.exp(-np.maximum(test_input, 0)))
    np.testing.assert_allclose(results[0], expected, rtol=1e-5)

    logger.info("Verification passed!")
    logger.info("  Input:    %s", test_input)
    logger.info("  Output:   %s", results[0])
    logger.info("  Expected: %s", expected)


if __name__ == "__main__":
    main()
