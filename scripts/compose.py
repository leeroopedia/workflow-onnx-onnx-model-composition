#!/usr/bin/env python3
"""Compose two ONNX models into a single merged model.

This is the main entry point for the ONNX Model Composition workflow.
It loads two models, optionally applies namespace prefixes and dimension
expansion, connects outputs to inputs via an I/O map, and saves the
resulting composed model.

Usage:
    # Using a config file:
    python scripts/compose.py --config config/default.yaml

    # Using command-line arguments:
    python scripts/compose.py \\
        --model1 preprocessing.onnx \\
        --model2 classifier.onnx \\
        --io-map "preprocess_out:classify_in" \\
        --prefix1 "pre/" --prefix2 "cls/" \\
        --output composed.onnx

    # Show help:
    python scripts/compose.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.composition.dimension_expander import expand_output_dimensions
from src.composition.merger import ModelMerger
from src.models.inspector import print_model_summary
from src.models.loader import load_model
from src.models.saver import save_model
from src.utils.validation import validate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_io_map(io_map_strs: list[str]) -> list[tuple[str, str]]:
    """Parse I/O map strings of the form 'output_name:input_name'.

    Args:
        io_map_strs: List of colon-separated name pairs.

    Returns:
        List of (output_name, input_name) tuples.
    """
    io_map = []
    for entry in io_map_strs:
        parts = entry.split(":")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid I/O map entry '{entry}'. "
                "Expected format: 'output_name:input_name'"
            )
        io_map.append((parts[0].strip(), parts[1].strip()))
    return io_map


def load_config(config_path: str) -> dict:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model1",
        type=str,
        default=None,
        help="Path to first ONNX model",
    )
    parser.add_argument(
        "--model2",
        type=str,
        default=None,
        help="Path to second ONNX model",
    )
    parser.add_argument(
        "--io-map",
        type=str,
        nargs="+",
        default=None,
        help="I/O map entries as 'output:input' pairs",
    )
    parser.add_argument(
        "--prefix1",
        type=str,
        default=None,
        help="Namespace prefix for model 1",
    )
    parser.add_argument(
        "--prefix2",
        type=str,
        default=None,
        help="Namespace prefix for model 2",
    )
    parser.add_argument(
        "--expand-dim",
        type=int,
        default=None,
        help="Axis index for output dimension expansion on model 1",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="composed_model.onnx",
        help="Output path for the composed model (default: composed_model.onnx)",
    )
    parser.add_argument(
        "--full-check",
        action="store_true",
        default=False,
        help="Run full validation with shape inference",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable debug-level logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load configuration
    config: dict = {}
    if args.config:
        config = load_config(args.config)

    # Resolve parameters (CLI overrides config)
    model1_path = args.model1 or config.get("models", {}).get("model1_path", "")
    model2_path = args.model2 or config.get("models", {}).get("model2_path", "")

    if not model1_path or not model2_path:
        parser.error("Both --model1 and --model2 are required (or set in config)")

    prefix1 = args.prefix1 or config.get("prefixes", {}).get("prefix1")
    prefix2 = args.prefix2 or config.get("prefixes", {}).get("prefix2")

    if args.io_map:
        io_map = parse_io_map(args.io_map)
    else:
        raw_map = config.get("io_map", [])
        io_map = [(pair[0], pair[1]) for pair in raw_map] if raw_map else []

    expand_dim = args.expand_dim
    if expand_dim is None:
        expand_dim = config.get("expand_dim")

    output_path = args.output
    if output_path == "composed_model.onnx" and config.get("output", {}).get("path"):
        output_path = config["output"]["path"]

    full_check = args.full_check or config.get("validation", {}).get("full_check", False)

    # ── Step 1: Load Source Models ──
    logger.info("Step 1: Loading source models")
    m1 = load_model(model1_path)
    m2 = load_model(model2_path)

    print_model_summary(m1, label="Model 1")
    print_model_summary(m2, label="Model 2")

    # ── Step 2: Dimension Expansion (optional) ──
    if expand_dim is not None:
        logger.info("Step 2: Expanding output dimensions at axis %d", expand_dim)
        m1 = expand_output_dimensions(m1, dim_idx=expand_dim)
    else:
        logger.info("Step 2: Skipping dimension expansion (not requested)")

    # ── Step 3: Merge the Models ──
    if not io_map:
        logger.error(
            "No I/O map provided. Specify --io-map or set io_map in config. "
            "Use 'python scripts/inspect.py' to see model input/output names."
        )
        sys.exit(1)

    logger.info("Step 3: Merging models with I/O map: %s", io_map)
    merger = ModelMerger()
    composed = merger.merge(
        m1=m1,
        m2=m2,
        io_map=io_map,
        prefix1=prefix1,
        prefix2=prefix2,
        name=config.get("metadata", {}).get("name"),
        doc_string=config.get("metadata", {}).get("doc_string"),
    )

    # ── Step 4: Validate and Save ──
    logger.info("Step 4: Validating composed model")
    composed = validate_model(composed, full_check=full_check)

    print_model_summary(composed, label="Composed Model")

    logger.info("Step 5: Saving composed model")
    save_external = config.get("output", {}).get("save_external_data", False)
    save_model(composed, output_path, save_as_external_data=save_external)

    logger.info("Composition workflow completed successfully!")
    logger.info("Output: %s", Path(output_path).resolve())


if __name__ == "__main__":
    main()
