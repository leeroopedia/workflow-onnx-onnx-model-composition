"""Model merging — the core composition operation.

Combines two ONNX models into a single model by connecting specified
outputs of the first model to inputs of the second. Wraps
onnx.compose.merge_models with additional logging and convenience.
"""

from __future__ import annotations

import logging
from typing import Sequence

from onnx import ModelProto
from onnx.compose import merge_models

from src.composition.io_mapper import validate_io_map

logger = logging.getLogger(__name__)


class ModelMerger:
    """Merges two ONNX models into one composed model.

    The merger connects outputs of model 1 to inputs of model 2 according
    to the supplied I/O map. Name collisions are handled automatically via
    optional prefix parameters.

    Example:
        >>> merger = ModelMerger()
        >>> composed = merger.merge(
        ...     m1=encoder_model,
        ...     m2=decoder_model,
        ...     io_map=[("encoder_out", "decoder_in")],
        ...     prefix1="encoder/",
        ...     prefix2="decoder/",
        ... )
    """

    def merge(
        self,
        m1: ModelProto,
        m2: ModelProto,
        io_map: list[tuple[str, str]],
        inputs: list[str] | None = None,
        outputs: list[str] | None = None,
        prefix1: str | None = None,
        prefix2: str | None = None,
        name: str | None = None,
        doc_string: str | None = None,
        producer_name: str | None = "onnx.compose.merge_models",
        producer_version: str | None = "1.0",
        domain: str | None = "",
        model_version: int | None = 1,
    ) -> ModelProto:
        """Merge two ONNX models via an I/O map.

        Args:
            m1: First model (upstream).
            m2: Second model (downstream).
            io_map: List of (output_name, input_name) pairs connecting
                m1 outputs to m2 inputs.
            inputs: Optional explicit list of inputs for the composed model.
                Defaults to all unconnected inputs from both models.
            outputs: Optional explicit list of outputs for the composed model.
                Defaults to all unconnected outputs from both models.
            prefix1: Optional prefix for all names in m1 (avoids collisions).
            prefix2: Optional prefix for all names in m2 (avoids collisions).
            name: Optional name for the composed graph.
            doc_string: Optional docstring for the composed graph.
            producer_name: Producer metadata for the composed model.
            producer_version: Producer version metadata.
            domain: Domain metadata.
            model_version: Model version metadata.

        Returns:
            Merged ModelProto. The ONNX checker is run internally by
            onnx.compose.merge_models before returning.

        Raises:
            ValueError: If the I/O map is invalid, models have incompatible
                IR versions or opset versions, or name collisions remain.
            onnx.checker.ValidationError: If the merged model fails validation.
        """
        logger.info(
            "Merging models: '%s' (%d nodes) + '%s' (%d nodes)",
            m1.graph.name,
            len(m1.graph.node),
            m2.graph.name,
            len(m2.graph.node),
        )
        logger.info("I/O map: %s", io_map)

        if prefix1:
            logger.info("Prefix for model 1: '%s'", prefix1)
        if prefix2:
            logger.info("Prefix for model 2: '%s'", prefix2)

        composed = merge_models(
            m1,
            m2,
            io_map=io_map,
            inputs=inputs,
            outputs=outputs,
            prefix1=prefix1,
            prefix2=prefix2,
            name=name,
            doc_string=doc_string,
            producer_name=producer_name,
            producer_version=producer_version,
            domain=domain,
            model_version=model_version,
        )

        logger.info(
            "Merge complete: '%s' with %d nodes, %d inputs, %d outputs",
            composed.graph.name,
            len(composed.graph.node),
            len(composed.graph.input),
            len(composed.graph.output),
        )

        return composed
