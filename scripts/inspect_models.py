#!/usr/bin/env python3
"""Inspect ONNX models to plan composition.

Displays model inputs, outputs, operators, and other metadata that is
useful for designing the I/O map before running composition.

Usage:
    python scripts/inspect_models.py model1.onnx model2.onnx
    python scripts/inspect_models.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.inspector import print_model_summary
from src.models.loader import load_model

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
        "models",
        nargs="+",
        help="Paths to ONNX model files to inspect",
    )

    args = parser.parse_args()

    for i, model_path in enumerate(args.models, start=1):
        model = load_model(model_path)
        print_model_summary(model, label=f"Model {i} ({Path(model_path).name})")

    if len(args.models) >= 2:
        print("\n" + "=" * 60)
        print("  Composition Hints")
        print("=" * 60)
        m1 = load_model(args.models[0])
        m2 = load_model(args.models[1])

        m1_outs = [out.name for out in m1.graph.output]
        m2_ins = [inp.name for inp in m2.graph.input]

        print(f"\n  Model 1 outputs: {m1_outs}")
        print(f"  Model 2 inputs:  {m2_ins}")
        print(f"\n  Example --io-map arguments:")
        for out_name in m1_outs:
            for in_name in m2_ins:
                print(f'    --io-map "{out_name}:{in_name}"')
        print()


if __name__ == "__main__":
    main()
