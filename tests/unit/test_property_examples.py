from __future__ import annotations

import pytest
from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.spec import validate_property
from project_ai.spec.examples import (
    agreement_property,
    bounded_input_property,
    detector_implies_target_property,
)


def make_network(name: str, input_size: int, output_size: int) -> NeuralNetwork:
    weights = tuple(
        tuple(
            1.0 if input_index == output_index else 0.0
            for input_index in range(input_size)
        )
        for output_index in range(output_size)
    )
    return NeuralNetwork(
        name,
        (DenseLayer(weights, (0.0,) * output_size, Activation.IDENTITY),),
    )


NETWORKS = {
    "a": make_network("a", 2, 2),
    "b": make_network("b", 2, 2),
    "classifier": make_network("classifier", 2, 2),
    "detector": make_network("detector", 2, 1),
}


def test_examples_are_valid() -> None:
    properties = (
        agreement_property("a", "b", 2, 2, 0.1),
        detector_implies_target_property("classifier", "detector", 2, 1),
        bounded_input_property("a", 2, (1.0, 2.0)),
    )

    for property in properties:
        validated = validate_property(property, NETWORKS)
        assert validated.property is property


def test_agreement_example_uses_shared_input() -> None:
    property = agreement_property("a", "b", 2, 2, 0.1)

    assert property.assignments[0].input_name == property.assignments[1].input_name


def test_example_builders_reject_bad_arguments() -> None:
    with pytest.raises(ValueError, match="epsilon"):
        agreement_property("a", "b", 2, 2, -0.1)
    with pytest.raises(ValueError, match="target_index"):
        detector_implies_target_property("classifier", "detector", 2, -1)
    with pytest.raises(ValueError, match="upper_bounds"):
        bounded_input_property("a", 2, (1.0,))
