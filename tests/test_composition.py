"""Tests for the ONNX Model Composition workflow.

Run with: pytest tests/test_composition.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from onnx import checker
from onnx.reference import ReferenceEvaluator

from src.composition.io_mapper import build_io_map, validate_io_map
from src.composition.merger import ModelMerger
from src.composition.prefixer import add_namespace_prefix
from src.composition.dimension_expander import expand_output_dimensions
from src.utils.model_factory import create_simple_model
from src.utils.validation import validate_model


@pytest.fixture
def relu_model():
    """Create a simple Relu model for testing."""
    return create_simple_model(
        name="relu_test",
        op_type="Relu",
        input_names=["X"],
        output_names=["relu_out"],
        input_shapes=[[1, 10]],
        output_shapes=[[1, 10]],
    )


@pytest.fixture
def sigmoid_model():
    """Create a simple Sigmoid model for testing."""
    return create_simple_model(
        name="sigmoid_test",
        op_type="Sigmoid",
        input_names=["sigmoid_in"],
        output_names=["Y"],
        input_shapes=[[1, 10]],
        output_shapes=[[1, 10]],
    )


class TestModelFactory:
    """Tests for model creation utilities."""

    def test_create_simple_model(self, relu_model):
        checker.check_model(relu_model)
        assert relu_model.graph.name == "relu_test"
        assert len(relu_model.graph.node) == 1
        assert relu_model.graph.node[0].op_type == "Relu"

    def test_create_model_with_custom_opset(self):
        model = create_simple_model(
            name="test_opset",
            op_type="Relu",
            input_names=["A"],
            output_names=["B"],
            input_shapes=[[5]],
            output_shapes=[[5]],
            opset_version=17,
        )
        assert model.opset_import[0].version == 17


class TestPrefixer:
    """Tests for namespace prefix operations."""

    def test_add_prefix(self, relu_model):
        prefixed = add_namespace_prefix(relu_model, prefix="test/")
        assert prefixed.graph.input[0].name == "test/X"
        assert prefixed.graph.output[0].name == "test/relu_out"

    def test_add_prefix_not_inplace(self, relu_model):
        original_input = relu_model.graph.input[0].name
        add_namespace_prefix(relu_model, prefix="p/", inplace=False)
        assert relu_model.graph.input[0].name == original_input

    def test_empty_prefix_raises(self, relu_model):
        with pytest.raises(ValueError, match="non-empty"):
            add_namespace_prefix(relu_model, prefix="")


class TestIOMapper:
    """Tests for I/O mapping utilities."""

    def test_build_io_map_positional(self):
        io_map = build_io_map(["out1", "out2"], ["in1", "in2"])
        assert io_map == [("out1", "in1"), ("out2", "in2")]

    def test_build_io_map_length_mismatch(self):
        with pytest.raises(ValueError, match="Cannot build positional"):
            build_io_map(["out1"], ["in1", "in2"])

    def test_validate_io_map(self, relu_model, sigmoid_model):
        io_map = [("relu_out", "sigmoid_in")]
        warnings = validate_io_map(io_map, relu_model, sigmoid_model)
        assert warnings == []

    def test_validate_io_map_invalid(self, relu_model, sigmoid_model):
        io_map = [("nonexistent", "sigmoid_in")]
        with pytest.raises(ValueError, match="not found in model 1"):
            validate_io_map(io_map, relu_model, sigmoid_model)


class TestMerger:
    """Tests for the model merging workflow."""

    def test_basic_merge(self, relu_model, sigmoid_model):
        merger = ModelMerger()
        composed = merger.merge(
            m1=relu_model,
            m2=sigmoid_model,
            io_map=[("relu_out", "sigmoid_in")],
            prefix1="m1/",
            prefix2="m2/",
        )
        checker.check_model(composed)
        assert len(composed.graph.input) == 1
        assert len(composed.graph.output) == 1

    def test_merge_correctness(self, relu_model, sigmoid_model):
        merger = ModelMerger()
        composed = merger.merge(
            m1=relu_model,
            m2=sigmoid_model,
            io_map=[("relu_out", "sigmoid_in")],
            prefix1="s1/",
            prefix2="s2/",
        )

        evaluator = ReferenceEvaluator(composed)
        x = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -4.0, 5.0, -6.0, 7.0]], dtype=np.float32)
        results = evaluator.run(None, {"s1/X": x})

        expected = 1.0 / (1.0 + np.exp(-np.maximum(x, 0)))
        np.testing.assert_allclose(results[0], expected, rtol=1e-5)


class TestDimensionExpander:
    """Tests for output dimension expansion."""

    def test_expand_dim_0(self, relu_model):
        expanded = expand_output_dimensions(relu_model, dim_idx=0)
        checker.check_model(expanded)
        # Original output shape [1, 10] -> [1, 1, 10]
        out_shape = expanded.graph.output[0].type.tensor_type.shape
        dims = [d.dim_value for d in out_shape.dim]
        assert dims == [1, 1, 10]


class TestValidation:
    """Tests for model validation utilities."""

    def test_validate_valid_model(self, relu_model):
        result = validate_model(relu_model)
        assert result is not None

    def test_validate_with_shape_inference(self, relu_model):
        result = validate_model(relu_model, run_shape_inference=True)
        assert result is not None
