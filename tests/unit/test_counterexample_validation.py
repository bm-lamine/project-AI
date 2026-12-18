from __future__ import annotations

import pytest
from project_ai.counterexample import (
    CounterexampleValidationError,
    validate_counterexample,
)
from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.solver import Counterexample
from project_ai.spec.ast import (
    BooleanConstant,
    Comparison,
    ComparisonOperator,
    InputVariable,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
)


def _property() -> NeuroSymbolicProperty:
    return NeuroSymbolicProperty(
        name="nonnegative",
        inputs=(InputVariable("x", 1),),
        precondition=BooleanConstant(True),
        assignments=(NetworkAssignment("y", "net", "x"),),
        postcondition=Comparison(
            ComparisonOperator.GE,
            NetworkOutputVariableRef("y", 0),
            NumericConstant(0.0),
        ),
    )


def _networks() -> dict[str, NeuralNetwork]:
    return {
        "net": NeuralNetwork(
            "net",
            (DenseLayer(((1.0,),), (0.0,), Activation.IDENTITY),),
        )
    }


def test_valid_counterexample_is_replayed_and_confirmed() -> None:
    validation = validate_counterexample(
        _property(),
        _networks(),
        Counterexample(inputs={"x": (-1.0,)}),
    )

    assert validation.precondition
    assert not validation.postcondition
    assert validation.violation_reproduced
    assert validation.outputs == {"y": (-1.0,)}


def test_non_violating_counterexample_is_not_confirmed() -> None:
    validation = validate_counterexample(
        _property(),
        _networks(),
        Counterexample(inputs={"x": (1.0,)}),
    )

    assert not validation.violation_reproduced


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"x": (), "extra": ()},
        {"x": (1.0, 2.0)},
        {"x": (float("inf"),)},
        {"x": (True,)},
    ],
)
def test_malformed_counterexamples_are_rejected(
    inputs: dict[str, tuple[object, ...]],
) -> None:
    with pytest.raises(CounterexampleValidationError):
        validate_counterexample(
            _property(),
            _networks(),
            Counterexample(inputs=inputs),
        )


def test_negative_tolerance_is_rejected() -> None:
    with pytest.raises(CounterexampleValidationError, match="tolerance"):
        validate_counterexample(
            _property(),
            _networks(),
            Counterexample(inputs={"x": (-1.0,)}),
            tolerance=-1.0,
        )
