from __future__ import annotations

from collections.abc import Mapping

from project_ai.spec.ast import (
    ArithmeticExpression,
    ArithmeticOperator,
    BooleanConstant,
    BooleanExpression,
    BooleanOperation,
    BooleanOperator,
    Comparison,
    ComparisonOperator,
    Implication,
    InputVariableRef,
    Negation,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
    RealExpression,
)
from project_ai.spec.errors import PropertyValidationError, UnsupportedOperatorError

DEFAULT_TOLERANCE = 1e-9


def _close(left: float, right: float, tolerance: float) -> bool:
    scale = max(1.0, abs(left), abs(right))
    return abs(left - right) <= tolerance * scale


def _vector_value(
    name: str,
    index: int,
    inputs: Mapping[str, tuple[float, ...]],
    outputs: Mapping[str, tuple[float, ...]],
) -> float:
    vector = inputs.get(name)
    if vector is None:
        vector = outputs.get(name)
    if vector is None:
        raise PropertyValidationError(f"undefined variable in replay: {name!r}")
    if index < 0 or index >= len(vector):
        raise PropertyValidationError(
            f"variable {name!r} index {index} is outside replay vector size {len(vector)}"
        )
    return float(vector[index])


def evaluate_real(
    expression: RealExpression,
    inputs: Mapping[str, tuple[float, ...]],
    outputs: Mapping[str, tuple[float, ...]],
    tolerance: float = DEFAULT_TOLERANCE,
) -> float:
    if isinstance(expression, NumericConstant):
        return float(expression.value)
    if isinstance(expression, InputVariableRef):
        return _vector_value(expression.name, expression.index, inputs, outputs)
    if isinstance(expression, NetworkOutputVariableRef):
        return _vector_value(expression.name, expression.index, inputs, outputs)
    if isinstance(expression, ArithmeticExpression):
        operator = expression.operator
        operands = tuple(
            evaluate_real(item, inputs, outputs, tolerance)
            for item in expression.operands
        )
        if operator is ArithmeticOperator.ADD:
            return sum(operands)
        if operator is ArithmeticOperator.SUBTRACT:
            if len(operands) != 2:
                raise PropertyValidationError(
                    "subtraction requires exactly two operands"
                )
            return operands[0] - operands[1]
        if operator is ArithmeticOperator.NEGATE:
            if len(operands) != 1:
                raise PropertyValidationError("negation requires exactly one operand")
            return -operands[0]
        if operator is ArithmeticOperator.MULTIPLY:
            result = 1.0
            for operand in operands:
                result *= operand
            return result
        if operator is ArithmeticOperator.DIVIDE:
            if len(operands) != 2:
                raise PropertyValidationError("division requires exactly two operands")
            if operands[1] == 0:
                raise PropertyValidationError("division by zero during replay")
            return operands[0] / operands[1]
        if operator is ArithmeticOperator.POWER:
            raise UnsupportedOperatorError(
                "power is not supported by the linear MVP fragment"
            )
        raise UnsupportedOperatorError(f"unsupported arithmetic operator: {operator!r}")
    raise PropertyValidationError(
        f"unsupported real expression during replay: {type(expression).__name__}"
    )


def evaluate_boolean(
    expression: BooleanExpression,
    inputs: Mapping[str, tuple[float, ...]],
    outputs: Mapping[str, tuple[float, ...]],
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    if isinstance(expression, BooleanConstant):
        return expression.value
    if isinstance(expression, Comparison):
        left = evaluate_real(expression.left, inputs, outputs, tolerance)
        right = evaluate_real(expression.right, inputs, outputs, tolerance)
        close = _close(left, right, tolerance)
        operator = expression.operator
        if operator is ComparisonOperator.EQ:
            return close
        if operator is ComparisonOperator.NEQ:
            return not close
        if operator is ComparisonOperator.LT:
            return left < right and not close
        if operator is ComparisonOperator.LE:
            return left <= right or close
        if operator is ComparisonOperator.GT:
            return left > right and not close
        if operator is ComparisonOperator.GE:
            return left >= right or close
        raise UnsupportedOperatorError(f"unsupported comparison operator: {operator!r}")
    if isinstance(expression, BooleanOperation):
        values = tuple(
            evaluate_boolean(item, inputs, outputs, tolerance)
            for item in expression.operands
        )
        if expression.operator is BooleanOperator.AND:
            return all(values)
        if expression.operator is BooleanOperator.OR:
            return any(values)
        raise UnsupportedOperatorError(
            f"unsupported boolean operator: {expression.operator!r}"
        )
    if isinstance(expression, Implication):
        antecedent = evaluate_boolean(expression.antecedent, inputs, outputs, tolerance)
        consequent = evaluate_boolean(expression.consequent, inputs, outputs, tolerance)
        return not antecedent or consequent
    if isinstance(expression, Negation):
        return not evaluate_boolean(expression.operand, inputs, outputs, tolerance)
    raise PropertyValidationError(
        f"unsupported boolean expression during replay: {type(expression).__name__}"
    )


def evaluate_property(
    property: NeuroSymbolicProperty,
    inputs: Mapping[str, tuple[float, ...]],
    outputs: Mapping[str, tuple[float, ...]],
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[bool, bool]:
    precondition = evaluate_boolean(property.precondition, inputs, outputs, tolerance)
    postcondition = evaluate_boolean(property.postcondition, inputs, outputs, tolerance)
    return precondition, postcondition
