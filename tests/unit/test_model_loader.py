from __future__ import annotations

import json
from pathlib import Path

import pytest
from project_ai.models import (
    Activation,
    DenseLayer,
    NeuralNetwork,
    UnsupportedModelError,
    load_network,
    network_from_dict,
)


def tiny_network_raw() -> dict[str, object]:
    return {
        "name": "tiny",
        "layers": [
            {
                "weights": [[1.0, -2.0], [-0.5, 3.0]],
                "biases": [0.5, -1.0],
                "activation": "relu",
            },
            {
                "weights": [[1.0, 1.0]],
                "biases": [0.0],
                "activation": "linear",
            },
        ],
    }


def test_network_from_dict_preserves_layer_semantics() -> None:
    network = network_from_dict(tiny_network_raw())

    assert network.name == "tiny"
    assert network.input_size == 2
    assert network.output_size == 1
    assert network.activation_summary == (Activation.RELU, Activation.IDENTITY)
    assert network.evaluate((1.0, 1.0)) == (1.5,)
    assert network.evaluate((2.0, 0.0)) == (2.5,)


def test_load_network_reads_json_file(tmp_path: Path) -> None:
    path = tmp_path / "network.json"
    path.write_text(json.dumps(tiny_network_raw()), encoding="utf-8")

    network = load_network(path)

    assert network.fingerprint() == network_from_dict(tiny_network_raw()).fingerprint()


def test_fingerprint_changes_with_weights() -> None:
    raw = tiny_network_raw()
    first = network_from_dict(raw)
    raw["layers"] = [
        {
            "weights": [[2.0, -2.0], [-0.5, 3.0]],
            "biases": [0.5, -1.0],
            "activation": "relu",
        },
        {"weights": [[1.0, 1.0]], "biases": [0.0], "activation": "linear"},
    ]
    second = network_from_dict(raw)

    assert first.fingerprint() != second.fingerprint()


def test_rejects_unsupported_activation() -> None:
    raw = tiny_network_raw()
    raw["layers"] = [{"weights": [[1.0]], "biases": [0.0], "activation": "sigmoid"}]

    with pytest.raises(UnsupportedModelError, match="unsupported activation"):
        network_from_dict(raw)


def test_rejects_non_finite_weights() -> None:
    raw = tiny_network_raw()
    raw["layers"] = [
        {
            "weights": [[float("nan")]],
            "biases": [0.0],
            "activation": "relu",
        }
    ]

    with pytest.raises(UnsupportedModelError, match="must be finite"):
        network_from_dict(raw)


def test_rejects_mismatched_layer_dimensions() -> None:
    with pytest.raises(ValueError, match="outputs 1"):
        NeuralNetwork(
            "bad",
            (
                DenseLayer(((1.0,),), (0.0,), Activation.RELU),
                DenseLayer(((1.0, 1.0),), (0.0,), Activation.IDENTITY),
            ),
        )


def test_rejects_bad_input_size() -> None:
    network = network_from_dict(tiny_network_raw())

    with pytest.raises(ValueError, match="expected 2 inputs"):
        network.evaluate((1.0,))


def test_rejects_non_finite_input() -> None:
    network = network_from_dict(tiny_network_raw())

    with pytest.raises(ValueError, match="inputs must be finite"):
        network.evaluate((float("inf"), 1.0))
