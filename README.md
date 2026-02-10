# ONNX Model Composition

> Merge multiple ONNX models into a single composed model by connecting outputs to inputs, creating unified inference pipelines.

## Overview

### What is this?

ONNX Model Composition takes two or more separately-built ONNX models and combines them into a single model file. It wires the outputs of one model to the inputs of the next, producing a unified computation graph that runs as one unit.

### Why use this?

ML systems often involve multiple stages — preprocessing, feature extraction, classification — that are developed and trained independently. Deploying them as separate models adds complexity: you need to manage multiple model files, handle intermediate data transfer, and coordinate version compatibility. Composing them into one model eliminates that overhead and enables single-file deployment to any ONNX runtime.

### When to use this?

Use this workflow when you have two or more ONNX models that need to run sequentially or in parallel and you want a single `.onnx` file as output.

**Example use cases:**
- Chain a preprocessing model with an inference model into a single deployable artifact
- Combine an encoder with a decoder into an end-to-end pipeline
- Merge a feature extractor with a classification head
- Build ensemble models from multiple sub-models operating on shared inputs

---

## Quick Start

### Prerequisites

- Python 3.10+
- No GPU required — this is a graph manipulation workflow

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-onnx-onnx-model-composition.git
cd workflow-onnx-onnx-model-composition
pip install -r requirements.txt
```

### Run the Demo

The demo creates two simple models (Relu and Sigmoid), composes them, and verifies the result:

```bash
python scripts/demo.py
```

### Compose Your Own Models

```bash
# 1. Inspect your models to see inputs and outputs
python scripts/inspect_models.py model_a.onnx model_b.onnx

# 2. Compose them with an I/O map
python scripts/compose.py \
    --model1 model_a.onnx \
    --model2 model_b.onnx \
    --io-map "model_a_output:model_b_input" \
    --prefix1 "a/" --prefix2 "b/" \
    --output composed.onnx
```

---

## Project Structure

```
workflow-onnx-onnx-model-composition/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default composition parameters
├── src/
│   ├── __init__.py
│   ├── composition/              # Core composition logic
│   │   ├── __init__.py
│   │   ├── merger.py             # ModelMerger class (merge two models)
│   │   ├── prefixer.py           # Namespace prefix operations
│   │   ├── dimension_expander.py # Output dimension expansion
│   │   └── io_mapper.py          # I/O map building and validation
│   ├── models/                   # Model I/O and inspection
│   │   ├── __init__.py
│   │   ├── loader.py             # Load ONNX models from disk
│   │   ├── saver.py              # Save ONNX models to disk
│   │   └── inspector.py          # Print model summaries
│   └── utils/                    # Helpers
│       ├── __init__.py
│       ├── model_factory.py      # Create simple test models
│       └── validation.py         # Model validation wrapper
├── scripts/
│   ├── compose.py                # Main entry point for composition
│   ├── inspect_models.py         # Inspect model I/O before composing
│   └── demo.py                   # End-to-end demo with verification
├── examples/
│   └── encoder_decoder.py        # Encoder-decoder composition example
└── tests/
    └── test_composition.py       # Unit tests
```

**Why this structure?** This is an ML infrastructure tool, not a training pipeline. The code is organized by responsibility: `composition/` contains the core merge logic, `models/` handles I/O, and `utils/` provides helpers. The `scripts/` directory provides clear entry points for the three main operations: inspecting, composing, and demoing.

---

## Configuration

Composition can be configured via a YAML file or command-line arguments. CLI arguments override config file values.

### Config File

```bash
python scripts/compose.py --config config/default.yaml
```

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| `model1_path` | `--model1` | Path to the first ONNX model | (required) |
| `model2_path` | `--model2` | Path to the second ONNX model | (required) |
| `io_map` | `--io-map` | Output-to-input name pairs | (required) |
| `prefix1` | `--prefix1` | Namespace prefix for model 1 | `m1/` |
| `prefix2` | `--prefix2` | Namespace prefix for model 2 | `m2/` |
| `expand_dim` | `--expand-dim` | Axis for dimension expansion | None (skip) |
| `output` | `--output` | Output file path | `composed_model.onnx` |
| `full_check` | `--full-check` | Run full validation with shape inference | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The composition workflow follows six steps:

**1. Load Source Models** — Load two ONNX models from disk. Both must share the same IR version and opset versions.

**2. Add Namespace Prefixes** — Apply unique prefixes (e.g., `encoder/`, `decoder/`) to all names in each model to prevent collisions when their graphs merge.

**3. Expand Output Dimensions (optional)** — If models disagree on batch dimensions, insert a size-1 dimension at the specified axis. Use `--expand-dim 0` to add a batch dimension.

**4. Define the I/O Map** — Specify which outputs from model 1 connect to which inputs in model 2. Use `scripts/inspect_models.py` to discover the names.

**5. Merge the Models** — The merger combines both graphs, wires the connections, and produces a single ModelProto. Name collision checks run automatically.

**6. Validate and Save** — The ONNX checker validates the composed model. Optionally run shape inference with `--full-check`. The result is saved to disk.

### Advanced Options

```bash
# Compose with explicit input/output filtering
python scripts/compose.py \
    --model1 encoder.onnx \
    --model2 decoder.onnx \
    --io-map "enc_out:dec_in" \
    --prefix1 "enc/" --prefix2 "dec/" \
    --full-check \
    --output pipeline.onnx

# Add batch dimension before merging
python scripts/compose.py \
    --model1 unbatched.onnx \
    --model2 batched.onnx \
    --io-map "feature:batch_input" \
    --expand-dim 0 \
    --output aligned.onnx
```

### Using the Python API Directly

```python
from src.composition.merger import ModelMerger
from src.models.loader import load_model
from src.models.saver import save_model

m1 = load_model("encoder.onnx")
m2 = load_model("decoder.onnx")

merger = ModelMerger()
composed = merger.merge(
    m1=m1,
    m2=m2,
    io_map=[("encoder_output", "decoder_input")],
    prefix1="enc/",
    prefix2="dec/",
)

save_model(composed, "pipeline.onnx")
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. All public functions have docstrings with Args/Returns documentation.

---

## References

- [ONNX GitHub Repository](https://github.com/onnx/onnx)
- [ONNX Compose API Reference](https://onnx.ai/onnx/api/compose.html)
- [ONNX Python API Overview](https://onnx.ai/onnx/api)

---

## License

Apache-2.0 — see the [ONNX project license](https://github.com/onnx/onnx/blob/main/LICENSE).
