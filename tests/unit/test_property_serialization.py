from __future__ import annotations

import json

from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.spec import (
    Comparison,
    ComparisonOperator,
    InputVariable,
    InputVariableRef,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
    property_to_dict,
)
from project_ai.spec.examples import agreement_property


def simple_property() -> NeuroSymbolicProperty:
    return NeuroSymbolicProperty(
        name="shared_input",
        inputs=(InputVariable("x", 2),),
        precondition=Comparison(
            ComparisonOperator.GE, InputVariableRef("x", 0), NumericConstant(0.0)
        ),
        assignments=(
            NetworkAssignment("y_a", "a", "x"),
            NetworkAssignment("y_b", "b", "x"),
        ),
        postcondition=Comparison(
            ComparisonOperator.LE,
            NetworkOutputVariableRef("y_a", 0),
            NetworkOutputVariableRef("y_b", 0),
        ),
    )


def test_property_is_serializable() -> None:
    data = property_to_dict(simple_property())

    encoded = json.dumps(data, sort_keys=True)
    decoded = json.loads(encoded)

    assert decoded["name"] == "shared_input"
    assert decoded["inputs"] == [{"name": "x", "size": 2}]
    assert decoded["precondition"]["operator"] == "ge"
    assert decoded["assignments"] == [
        {"result_name": "y_a", "network_name": "a", "input_name": "x"},
        {"result_name": "y_b", "network_name": "b", "input_name": "x"},
    ]
    assert decoded["postcondition"]["left"]["name"] == "y_a"


def test_agreement_property_is_serializable() -> None:
    property = agreement_property("a", "b", 2, 2, 0.1)
    data = property_to_dict(property)

    assert json.loads(json.dumps(data))["name"] == "agreement"
    assert len(data["assignments"]) == 2


def test_network_fingerprint_remains_available_for_provenance() -> None:
    network = NeuralNetwork(
        "a",
        (DenseLayer(((1.0, 0.0), (0.0, 1.0)), (0.0, 0.0), Activation.IDENTITY),),
    )

    assert len(network.fingerprint()) == 64
