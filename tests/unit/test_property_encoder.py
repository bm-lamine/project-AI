from __future__ import annotations

from project_ai.encoding import (
    PropertyEncoder,
    SymbolicConjunction,
    SymbolicConstant,
    SymbolicNegation,
    SymbolicScaled,
    SymbolicSum,
    SymbolicVariableRef,
)
from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.spec.ast import (
    ArithmeticExpression,
    ArithmeticOperator,
    BooleanConstant,
    Comparison,
    ComparisonOperator,
    Implication,
    InputVariable,
    InputVariableRef,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
)
from project_ai.spec.examples import bounded_input_property


def identity_network(name: str, size: int = 1) -> NeuralNetwork:
    weights = tuple(
        tuple(
            1.0 if input_index == output_index else 0.0 for input_index in range(size)
        )
        for output_index in range(size)
    )
    return NeuralNetwork(
        name,
        (DenseLayer(weights, (0.0,) * size, Activation.IDENTITY),),
    )


def test_property_encoder_builds_negated_violation_query() -> None:
    property = bounded_input_property("net", 1, (-1.0,))
    query = PropertyEncoder().encode(property, {"net": identity_network("net")})

    assert query.property_name == property.name
    assert tuple(query.input_variables) == ("x",)
    assert tuple(query.encoded_networks) == ("y",)
    assert len(query.assignment_constraints) == 3
    assert len(query.violation.operands) == 3
    assert query.violation.operands[0] == query.precondition
    assert query.violation.operands[1] == SymbolicConjunction(
        query.assignment_constraints
    )
    assert query.violation.operands[2] == SymbolicNegation(query.postcondition)


def test_property_encoder_translates_linear_arithmetic() -> None:
    property = NeuroSymbolicProperty(
        name="arithmetic",
        inputs=(InputVariable("x", 1),),
        precondition=Comparison(
            ComparisonOperator.LE,
            ArithmeticExpression(
                ArithmeticOperator.ADD,
                (InputVariableRef("x", 0), NumericConstant(1.0)),
            ),
            NumericConstant(3.0),
        ),
        assignments=(NetworkAssignment("y", "net", "x"),),
        postcondition=Comparison(
            ComparisonOperator.EQ,
            ArithmeticExpression(
                ArithmeticOperator.DIVIDE,
                (NetworkOutputVariableRef("y", 0), NumericConstant(2.0)),
            ),
            NumericConstant(1.0),
        ),
    )
    query = PropertyEncoder().encode(property, {"net": identity_network("net")})

    input_variable = query.input_variables["x"][0]
    output_variable = query.encoded_networks["y"].output_variables[0]
    assert query.precondition.left == SymbolicSum(
        (SymbolicVariableRef(input_variable), SymbolicConstant(1.0))
    )
    assert query.postcondition.left == SymbolicScaled(
        0.5, SymbolicVariableRef(output_variable)
    )


def test_property_encoder_translates_boolean_structure() -> None:
    property = NeuroSymbolicProperty(
        name="boolean",
        inputs=(InputVariable("x", 1),),
        precondition=BooleanConstant(True),
        assignments=(NetworkAssignment("y", "net", "x"),),
        postcondition=Implication(
            Comparison(
                ComparisonOperator.GT,
                InputVariableRef("x", 0),
                NumericConstant(0.0),
            ),
            Comparison(
                ComparisonOperator.GE,
                NetworkOutputVariableRef("y", 0),
                NumericConstant(0.0),
            ),
        ),
    )
    query = PropertyEncoder().encode(property, {"net": identity_network("net")})

    assert query.precondition.value is True
    assert query.postcondition.antecedent.operator.value == "gt"
    assert query.postcondition.consequent.operator.value == "ge"
