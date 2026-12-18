from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from project_ai.models import NeuralNetwork
from project_ai.spec.ast import (
    ArithmeticExpression,
    ArithmeticOperator,
    BooleanConstant,
    BooleanOperation,
    BooleanOperator,
    Comparison,
    ComparisonOperator,
    Expression,
    ExpressionType,
    Implication,
    InputVariableRef,
    Negation,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
    RealExpression,
)
from project_ai.spec.errors import PropertyValidationError, UnsupportedOperatorError


@dataclass(frozen=True, slots=True)
class ValidatedProperty:
    property: NeuroSymbolicProperty
    input_sizes: Mapping[str, int]
    output_sizes: Mapping[str, int]
    assignment_networks: Mapping[str, str]


def _check_name(name: object, label: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise PropertyValidationError(f"{label} must be a non-empty string")
    return name


def _check_positive_size(size: object, label: str) -> int:
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise PropertyValidationError(f"{label} must be a positive integer")
    return size


def _check_index(index: object, size: int, label: str) -> int:
    if isinstance(index, bool) or not isinstance(index, int):
        raise PropertyValidationError(f"{label} index must be an integer")
    if index < 0 or index >= size:
        raise PropertyValidationError(
            f"{label} index {index} is outside declared size {size}"
        )
    return index


def _infer_real_operands(
    operands: tuple[RealExpression, ...],
    input_sizes: Mapping[str, int],
    output_sizes: Mapping[str, int],
) -> None:
    for operand in operands:
        _expect_type(operand, ExpressionType.REAL, input_sizes, output_sizes)


def _infer_arithmetic(
    expression: ArithmeticExpression,
    input_sizes: Mapping[str, int],
    output_sizes: Mapping[str, int],
) -> ExpressionType:
    operator = expression.operator
    operands = expression.operands

    if not isinstance(operator, ArithmeticOperator):
        raise PropertyValidationError(
            "arithmetic operator must be an ArithmeticOperator"
        )
    if operator is ArithmeticOperator.POWER:
        raise UnsupportedOperatorError(
            "power is not supported by the linear MVP fragment"
        )

    if operator is ArithmeticOperator.ADD:
        if len(operands) < 2:
            raise PropertyValidationError("addition requires at least two operands")
        _infer_real_operands(operands, input_sizes, output_sizes)
        return ExpressionType.REAL

    if operator is ArithmeticOperator.SUBTRACT:
        if len(operands) != 2:
            raise PropertyValidationError("subtraction requires exactly two operands")
        _infer_real_operands(operands, input_sizes, output_sizes)
        return ExpressionType.REAL

    if operator is ArithmeticOperator.NEGATE:
        if len(operands) != 1:
            raise PropertyValidationError("negation requires exactly one operand")
        _infer_real_operands(operands, input_sizes, output_sizes)
        return ExpressionType.REAL

    if operator is ArithmeticOperator.MULTIPLY:
        if len(operands) < 2:
            raise PropertyValidationError(
                "multiplication requires at least two operands"
            )
        _infer_real_operands(operands, input_sizes, output_sizes)
        if not any(isinstance(operand, NumericConstant) for operand in operands):
            raise UnsupportedOperatorError(
                "multiplication of non-constant expressions is not supported "
                "by the linear MVP fragment"
            )
        return ExpressionType.REAL

    if operator is ArithmeticOperator.DIVIDE:
        if len(operands) != 2:
            raise PropertyValidationError("division requires exactly two operands")
        _infer_real_operands(operands, input_sizes, output_sizes)
        denominator = operands[1]
        if not isinstance(denominator, NumericConstant):
            raise UnsupportedOperatorError(
                "division by a non-constant expression is not supported"
            )
        if denominator.value == 0:
            raise PropertyValidationError("division by zero is not allowed")
        return ExpressionType.REAL

    raise UnsupportedOperatorError(f"unsupported arithmetic operator: {operator!r}")


def _expect_type(
    expression: Expression,
    expected: ExpressionType,
    input_sizes: Mapping[str, int],
    output_sizes: Mapping[str, int],
) -> ExpressionType:
    actual = _infer_expression(expression, input_sizes, output_sizes)
    if actual is not expected:
        raise PropertyValidationError(
            f"{type(expression).__name__} has type {actual.value}, expected {expected.value}"
        )
    return actual


def _infer_expression(
    expression: Expression,
    input_sizes: Mapping[str, int],
    output_sizes: Mapping[str, int],
) -> ExpressionType:
    if isinstance(expression, NumericConstant):
        value = expression.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PropertyValidationError("numeric constant must be an int or float")
        if not math.isfinite(float(value)):
            raise PropertyValidationError("numeric constant must be finite")
        return ExpressionType.REAL

    if isinstance(expression, BooleanConstant):
        if not isinstance(expression.value, bool):
            raise PropertyValidationError("boolean constant must be a bool")
        return ExpressionType.BOOLEAN

    if isinstance(expression, InputVariableRef):
        name = _check_name(expression.name, "input variable name")
        if name not in input_sizes:
            raise PropertyValidationError(f"undefined input variable: {name!r}")
        _check_index(expression.index, input_sizes[name], f"input variable {name!r}")
        return ExpressionType.REAL

    if isinstance(expression, NetworkOutputVariableRef):
        name = _check_name(expression.name, "network output variable name")
        if name not in output_sizes:
            raise PropertyValidationError(
                f"undefined network output variable: {name!r}"
            )
        _check_index(expression.index, output_sizes[name], f"network output {name!r}")
        return ExpressionType.REAL

    if isinstance(expression, ArithmeticExpression):
        return _infer_arithmetic(expression, input_sizes, output_sizes)

    if isinstance(expression, Comparison):
        _expect_type(expression.left, ExpressionType.REAL, input_sizes, output_sizes)
        _expect_type(expression.right, ExpressionType.REAL, input_sizes, output_sizes)
        if not isinstance(expression.operator, ComparisonOperator):
            raise PropertyValidationError(
                "comparison operator must be a ComparisonOperator"
            )
        return ExpressionType.BOOLEAN

    if isinstance(expression, BooleanOperation):
        if not isinstance(expression.operator, BooleanOperator):
            raise PropertyValidationError("boolean operator must be a BooleanOperator")
        if expression.operator not in {BooleanOperator.AND, BooleanOperator.OR}:
            raise UnsupportedOperatorError(
                f"unsupported boolean operator: {expression.operator!r}"
            )
        if len(expression.operands) < 2:
            raise PropertyValidationError(
                "boolean operation requires at least two operands"
            )
        for operand in expression.operands:
            _expect_type(operand, ExpressionType.BOOLEAN, input_sizes, output_sizes)
        return ExpressionType.BOOLEAN

    if isinstance(expression, Implication):
        _expect_type(
            expression.antecedent, ExpressionType.BOOLEAN, input_sizes, output_sizes
        )
        _expect_type(
            expression.consequent, ExpressionType.BOOLEAN, input_sizes, output_sizes
        )
        return ExpressionType.BOOLEAN

    if isinstance(expression, Negation):
        _expect_type(
            expression.operand, ExpressionType.BOOLEAN, input_sizes, output_sizes
        )
        return ExpressionType.BOOLEAN

    raise PropertyValidationError(
        f"unsupported expression node: {type(expression).__name__}"
    )


def validate_property(
    property: NeuroSymbolicProperty,
    networks: Mapping[str, NeuralNetwork],
) -> ValidatedProperty:
    _check_name(property.name, "property name")

    input_sizes: dict[str, int] = {}
    for input_variable in property.inputs:
        name = _check_name(input_variable.name, "input variable name")
        if name in input_sizes:
            raise PropertyValidationError(f"duplicate input variable: {name!r}")
        input_sizes[name] = _check_positive_size(
            input_variable.size, f"input variable {name!r} size"
        )
    if not input_sizes:
        raise PropertyValidationError(
            "property must declare at least one input variable"
        )

    _expect_type(property.precondition, ExpressionType.BOOLEAN, input_sizes, {})

    if not property.assignments:
        raise PropertyValidationError(
            "property must contain at least one network assignment"
        )

    output_sizes: dict[str, int] = {}
    assignment_networks: dict[str, str] = {}
    for assignment in property.assignments:
        result_name = _check_name(
            assignment.result_name, "network output variable name"
        )
        network_name = _check_name(assignment.network_name, "network name")
        input_name = _check_name(assignment.input_name, "assignment input name")

        if result_name in input_sizes or result_name in output_sizes:
            raise PropertyValidationError(
                f"duplicate or shadowing variable: {result_name!r}"
            )
        if input_name not in input_sizes:
            raise PropertyValidationError(
                f"undefined assignment input variable: {input_name!r}"
            )
        if network_name not in networks:
            raise PropertyValidationError(f"unknown network: {network_name!r}")
        network = networks[network_name]
        if not isinstance(network, NeuralNetwork):
            raise PropertyValidationError(
                f"network registry entry {network_name!r} is not a NeuralNetwork"
            )
        if input_sizes[input_name] != network.input_size:
            raise PropertyValidationError(
                f"input variable {input_name!r} has size {input_sizes[input_name]}, "
                f"but network {network_name!r} expects {network.input_size}"
            )

        output_sizes[result_name] = network.output_size
        assignment_networks[result_name] = network_name

    _expect_type(
        property.postcondition, ExpressionType.BOOLEAN, input_sizes, output_sizes
    )

    return ValidatedProperty(
        property=property,
        input_sizes=dict(input_sizes),
        output_sizes=dict(output_sizes),
        assignment_networks=dict(assignment_networks),
    )
