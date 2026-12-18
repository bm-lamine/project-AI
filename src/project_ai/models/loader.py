from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from project_ai.models.errors import UnsupportedModelError
from project_ai.models.layer import Activation, DenseLayer
from project_ai.models.model import NeuralNetwork

SUPPORTED_ACTIVATIONS = {"linear", "relu"}


def _as_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UnsupportedModelError(f"{context} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise UnsupportedModelError(f"{context} must be finite")
    return result


def _parse_layer(raw: Any, index: int) -> DenseLayer:
    if not isinstance(raw, dict):
        raise UnsupportedModelError(f"layer {index} must be an object")
    activation_name = raw.get("activation", "linear")
    if activation_name not in SUPPORTED_ACTIVATIONS:
        raise UnsupportedModelError(
            f"layer {index}: unsupported activation {activation_name!r}; "
            f"supported: {', '.join(sorted(SUPPORTED_ACTIVATIONS))}"
        )
    activation = Activation.RELU if activation_name == "relu" else Activation.IDENTITY

    raw_weights = raw.get("weights")
    raw_biases = raw.get("biases")
    if not isinstance(raw_weights, list) or not isinstance(raw_biases, list):
        raise UnsupportedModelError(f"layer {index}: weights and biases must be arrays")
    if not raw_weights:
        raise UnsupportedModelError(f"layer {index}: weights must not be empty")
    if len(raw_weights) != len(raw_biases):
        raise UnsupportedModelError(
            f"layer {index}: got {len(raw_weights)} weight rows and {len(raw_biases)} biases"
        )
    output_size = len(raw_weights)
    input_size = len(raw_weights[0]) if isinstance(raw_weights[0], list) else 0
    if input_size == 0:
        raise UnsupportedModelError(
            f"layer {index}: each weight row must be a non-empty array"
        )
    weights: list[tuple[float, ...]] = []
    for row_index, row in enumerate(raw_weights):
        if not isinstance(row, list) or len(row) != input_size:
            raise UnsupportedModelError(
                f"layer {index}: weight row {row_index} must contain {input_size} values"
            )
        weights.append(
            tuple(
                _as_float(value, f"layer {index} weight [{row_index}][{column}]")
                for column, value in enumerate(row)
            )
        )
    biases = tuple(
        _as_float(value, f"layer {index} bias [{bias_index}]")
        for bias_index, value in enumerate(raw_biases)
    )
    return DenseLayer(tuple(weights), biases, activation)


def load_network(path: str | Path) -> NeuralNetwork:
    """Load a deterministic JSON network description.

    Schema: {"name": str, "layers": [{"weights": [[float, ...], ...],
    "biases": [float, ...], "activation": "linear"|"relu"}, ...]}
    """
    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UnsupportedModelError(
            f"cannot read network file {file_path}: {exc}"
        ) from exc
    return network_from_dict(raw)


def network_from_dict(raw: Any) -> NeuralNetwork:
    if not isinstance(raw, dict):
        raise UnsupportedModelError("network must be an object")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise UnsupportedModelError("network name must be a non-empty string")
    raw_layers = raw.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise UnsupportedModelError("network layers must be a non-empty array")
    layers = tuple(_parse_layer(layer, index) for index, layer in enumerate(raw_layers))
    return NeuralNetwork(name, layers)
