from __future__ import annotations

from dataclasses import replace

import pytest
from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.spec import (
    ArithmeticExpression,
    ArithmeticOperator,
    BooleanConstant,
    BooleanOperation,
    BooleanOperator,
    Comparison,
    ComparisonOperator,
    Implication,
    InputVariable,
    InputVariableRef,
    Negation,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
    PropertyValidationError,
    UnsupportedOperatorError,
    validate_property,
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


def property_with_postcondition(
    postcondition: object,
) -> NeuroSymbolicProperty:
    return replace(simple_property(), postcondition=postcondition)


def property_with_precondition(
    precondition: object,
) -> NeuroSymbolicProperty:
    return replace(simple_property(), precondition=precondition)


def test_valid_property_with_multiple_assignments_and_shared_input() -> None:
    validated = validate_property(simple_property(), NETWORKS)

    assert dict(validated.input_sizes) == {"x": 2}
    assert dict(validated.output_sizes) == {"y_a": 2, "y_b": 2}
    assert dict(validated.assignment_networks) == {"y_a": "a", "y_b": "b"}


def test_valid_property_with_distinct_inputs() -> None:
    property = NeuroSymbolicProperty(
        name="distinct_inputs",
        inputs=(InputVariable("x_a", 2), InputVariable("x_b", 2)),
        precondition=BooleanConstant(True),
        assignments=(
            NetworkAssignment("y_a", "a", "x_a"),
            NetworkAssignment("y_b", "b", "x_b"),
        ),
        postcondition=BooleanConstant(True),
    )

    validated = validate_property(property, NETWORKS)

    assert dict(validated.input_sizes) == {"x_a": 2, "x_b": 2}


def test_valid_scalar_multiplication_and_negation() -> None:
    postcondition = Comparison(
        ComparisonOperator.LE,
        ArithmeticExpression(
            ArithmeticOperator.MULTIPLY,
            (NumericConstant(2.0), InputVariableRef("x", 0)),
        ),
        ArithmeticExpression(ArithmeticOperator.NEGATE, (NumericConstant(1.0),)),
    )

    validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_valid_implication_and_negation() -> None:
    implication = Implication(
        Comparison(
            ComparisonOperator.GE, InputVariableRef("x", 0), NumericConstant(0.0)
        ),
        Comparison(
            ComparisonOperator.LE,
            NetworkOutputVariableRef("y_a", 0),
            NumericConstant(1.0),
        ),
    )
    negated = Negation(implication)

    validate_property(property_with_postcondition(negated), NETWORKS)


def test_missing_network_reference() -> None:
    property = replace(
        simple_property(),
        assignments=(
            NetworkAssignment("y_a", "missing", "x"),
            NetworkAssignment("y_b", "b", "x"),
        ),
    )

    with pytest.raises(PropertyValidationError, match="unknown network"):
        validate_property(property, NETWORKS)


def test_incorrect_input_dimension() -> None:
    property = replace(simple_property(), inputs=(InputVariable("x", 3),))

    with pytest.raises(PropertyValidationError, match="expects 2"):
        validate_property(property, NETWORKS)


def test_undefined_input_variable_in_precondition() -> None:
    precondition = Comparison(
        ComparisonOperator.GE, InputVariableRef("missing", 0), NumericConstant(0.0)
    )

    with pytest.raises(PropertyValidationError, match="undefined input variable"):
        validate_property(property_with_precondition(precondition), NETWORKS)


def test_undefined_input_variable_in_assignment() -> None:
    property = replace(
        simple_property(),
        assignments=(NetworkAssignment("y_a", "a", "missing"),),
    )

    with pytest.raises(PropertyValidationError, match="undefined assignment input"):
        validate_property(property, NETWORKS)


def test_assignment_cannot_consume_network_output_variable() -> None:
    property = replace(
        simple_property(),
        assignments=(NetworkAssignment("y_a", "a", "y_b"),),
    )

    with pytest.raises(PropertyValidationError, match="undefined assignment input"):
        validate_property(property, NETWORKS)


def test_undefined_output_reference_in_postcondition() -> None:
    postcondition = Comparison(
        ComparisonOperator.GE,
        NetworkOutputVariableRef("missing_output", 0),
        NumericConstant(0.0),
    )

    with pytest.raises(PropertyValidationError, match="undefined network output"):
        validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_output_reference_in_precondition_rejected() -> None:
    precondition = Comparison(
        ComparisonOperator.GE,
        NetworkOutputVariableRef("y_a", 0),
        NumericConstant(0.0),
    )

    with pytest.raises(PropertyValidationError, match="undefined network output"):
        validate_property(property_with_precondition(precondition), NETWORKS)


def test_output_index_out_of_range() -> None:
    postcondition = Comparison(
        ComparisonOperator.GE,
        NetworkOutputVariableRef("y_a", 2),
        NumericConstant(0.0),
    )

    with pytest.raises(PropertyValidationError, match="outside declared size"):
        validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_duplicate_output_variable_rejected() -> None:
    property = replace(
        simple_property(),
        assignments=(
            NetworkAssignment("y_a", "a", "x"),
            NetworkAssignment("y_a", "b", "x"),
        ),
    )

    with pytest.raises(PropertyValidationError, match="duplicate or shadowing"):
        validate_property(property, NETWORKS)


def test_comparison_type_mismatch() -> None:
    precondition = Comparison(
        ComparisonOperator.EQ, BooleanConstant(True), NumericConstant(1.0)
    )

    with pytest.raises(PropertyValidationError, match="expected real"):
        validate_property(property_with_precondition(precondition), NETWORKS)


def test_implication_requires_boolean_antecedent() -> None:
    precondition = Implication(NumericConstant(1.0), BooleanConstant(True))

    with pytest.raises(PropertyValidationError, match="expected boolean"):
        validate_property(property_with_precondition(precondition), NETWORKS)


def test_arithmetic_requires_real_operands() -> None:
    postcondition = Comparison(
        ComparisonOperator.LE,
        ArithmeticExpression(
            ArithmeticOperator.ADD, (BooleanConstant(True), NumericConstant(1.0))
        ),
        NumericConstant(0.0),
    )

    with pytest.raises(PropertyValidationError, match="expected real"):
        validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_variable_multiplication_is_unsupported() -> None:
    postcondition = Comparison(
        ComparisonOperator.LE,
        ArithmeticExpression(
            ArithmeticOperator.MULTIPLY,
            (InputVariableRef("x", 0), InputVariableRef("x", 1)),
        ),
        NumericConstant(1.0),
    )

    with pytest.raises(
        UnsupportedOperatorError, match="multiplication of non-constant"
    ):
        validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_division_by_variable_is_unsupported() -> None:
    postcondition = Comparison(
        ComparisonOperator.LE,
        ArithmeticExpression(
            ArithmeticOperator.DIVIDE,
            (NumericConstant(1.0), InputVariableRef("x", 0)),
        ),
        NumericConstant(1.0),
    )

    with pytest.raises(UnsupportedOperatorError, match="division by a non-constant"):
        validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_division_by_zero_rejected() -> None:
    postcondition = Comparison(
        ComparisonOperator.LE,
        ArithmeticExpression(
            ArithmeticOperator.DIVIDE, (NumericConstant(1.0), NumericConstant(0.0))
        ),
        NumericConstant(1.0),
    )

    with pytest.raises(PropertyValidationError, match="division by zero"):
        validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_power_operator_is_unsupported() -> None:
    postcondition = Comparison(
        ComparisonOperator.LE,
        ArithmeticExpression(
            ArithmeticOperator.POWER, (InputVariableRef("x", 0), NumericConstant(2.0))
        ),
        NumericConstant(1.0),
    )

    with pytest.raises(UnsupportedOperatorError, match="power is not supported"):
        validate_property(property_with_postcondition(postcondition), NETWORKS)


def test_xor_operator_is_unsupported() -> None:
    precondition = BooleanOperation(
        BooleanOperator.XOR, (BooleanConstant(True), BooleanConstant(False))
    )

    with pytest.raises(UnsupportedOperatorError, match="unsupported boolean operator"):
        validate_property(property_with_precondition(precondition), NETWORKS)


def test_non_finite_numeric_constant_rejected() -> None:
    precondition = Comparison(
        ComparisonOperator.GE,
        InputVariableRef("x", 0),
        NumericConstant(float("inf")),
    )

    with pytest.raises(PropertyValidationError, match="must be finite"):
        validate_property(property_with_precondition(precondition), NETWORKS)


def test_empty_assignments_rejected() -> None:
    property = replace(simple_property(), assignments=())

    with pytest.raises(
        PropertyValidationError, match="at least one network assignment"
    ):
        validate_property(property, NETWORKS)
