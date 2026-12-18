from __future__ import annotations

import pytest
from project_ai.spec import (
    ArithmeticExpression,
    ArithmeticOperator,
    Comparison,
    ComparisonOperator,
    Implication,
    InputVariableRef,
    NumericConstant,
    UnsupportedOperatorError,
    evaluate_boolean,
    evaluate_property,
)
from project_ai.spec.ast import BooleanConstant, NeuroSymbolicProperty


def _property() -> NeuroSymbolicProperty:
    return NeuroSymbolicProperty(
        name="nonnegative_on_nonnegative",
        inputs=(),
        precondition=Comparison(
            ComparisonOperator.GE,
            InputVariableRef("x", 0),
            NumericConstant(0.0),
        ),
        assignments=(),
        postcondition=Comparison(
            ComparisonOperator.GE,
            InputVariableRef("y", 0),
            NumericConstant(0.0),
        ),
    )


def test_evaluate_property_returns_precondition_and_postcondition() -> None:
    property = _property()

    assert evaluate_property(property, {"x": (1.0,)}, {"y": (2.0,)}) == (True, True)
    assert evaluate_property(property, {"x": (-1.0,)}, {"y": (2.0,)}) == (False, True)
    assert evaluate_property(property, {"x": (1.0,)}, {"y": (-2.0,)}) == (True, False)


def test_comparisons_use_tolerance_at_boundary() -> None:
    expression = Comparison(
        ComparisonOperator.EQ,
        InputVariableRef("x", 0),
        NumericConstant(1.0),
    )

    assert evaluate_boolean(expression, {"x": (1.0 + 1e-10,)}, {})
    assert not evaluate_boolean(
        expression,
        {"x": (1.0 + 1e-10,)},
        {},
        tolerance=1e-12,
    )


def test_boolean_implication_and_negation() -> None:
    implication = Implication(BooleanConstant(False), BooleanConstant(False))

    assert evaluate_boolean(implication, {}, {})
    assert (
        evaluate_boolean(
            Implication(BooleanConstant(True), BooleanConstant(False)),
            {},
            {},
        )
        is False
    )


def test_power_expression_is_rejected_during_replay() -> None:
    expression = Comparison(
        ComparisonOperator.EQ,
        ArithmeticExpression(
            ArithmeticOperator.POWER,
            (InputVariableRef("x", 0), NumericConstant(2.0)),
        ),
        NumericConstant(1.0),
    )

    with pytest.raises(UnsupportedOperatorError, match="power"):
        evaluate_boolean(expression, {"x": (1.0,)}, {})
