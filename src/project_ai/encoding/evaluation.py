from __future__ import annotations

import math
from collections.abc import Mapping

from project_ai.encoding.network import EncodedNetwork
from project_ai.encoding.symbolic import (
    SymbolicConstant,
    SymbolicEquality,
    SymbolicExpression,
    SymbolicMax,
    SymbolicScaled,
    SymbolicSum,
    SymbolicVariableRef,
)


def evaluate_expression(
    expression: SymbolicExpression,
    values: Mapping[str, float],
) -> float:
    if isinstance(expression, SymbolicConstant):
        return float(expression.value)
    if isinstance(expression, SymbolicVariableRef):
        name = expression.variable.name
        if name not in values:
            raise ValueError(f"no value for symbolic variable {name!r}")
        return float(values[name])
    if isinstance(expression, SymbolicSum):
        return sum(evaluate_expression(term, values) for term in expression.terms)
    if isinstance(expression, SymbolicScaled):
        return float(expression.coefficient) * evaluate_expression(
            expression.expression, values
        )
    if isinstance(expression, SymbolicMax):
        return max(
            evaluate_expression(expression.left, values),
            evaluate_expression(expression.right, values),
        )
    raise ValueError(f"unsupported symbolic expression: {type(expression).__name__}")


def evaluate_encoded_network(
    encoded: EncodedNetwork,
    inputs: tuple[float, ...] | Mapping[str, float],
) -> dict[str, float]:
    if isinstance(inputs, Mapping):
        missing = [
            variable.name
            for variable in encoded.input_variables
            if variable.name not in inputs
        ]
        if missing:
            raise ValueError(f"missing input values: {missing}")
        values = {
            variable.name: float(inputs[variable.name])
            for variable in encoded.input_variables
        }
    else:
        if len(inputs) != len(encoded.input_variables):
            raise ValueError(
                f"expected {len(encoded.input_variables)} inputs, got {len(inputs)}"
            )
        values = {
            variable.name: float(value)
            for variable, value in zip(encoded.input_variables, inputs, strict=True)
        }
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("input values must be finite")

    for constraint in encoded.constraints:
        values[constraint.left.variable.name] = evaluate_expression(
            constraint.right, values
        )
    return values


def encoded_output_values(
    encoded: EncodedNetwork,
    values: Mapping[str, float],
) -> tuple[float, ...]:
    return tuple(float(values[variable.name]) for variable in encoded.output_variables)


def constraints_hold(
    encoded: EncodedNetwork,
    values: Mapping[str, float],
    tolerance: float = 1e-9,
) -> bool:
    return all(
        _equality_holds(constraint, values, tolerance)
        for constraint in encoded.constraints
    )


def _equality_holds(
    constraint: SymbolicEquality,
    values: Mapping[str, float],
    tolerance: float,
) -> bool:
    left = evaluate_expression(constraint.left, values)
    right = evaluate_expression(constraint.right, values)
    return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)
