from __future__ import annotations

import math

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
    InputVariable,
    InputVariableRef,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
)


def _conjunction(expressions: tuple[BooleanExpression, ...]) -> BooleanExpression:
    if not expressions:
        raise ValueError("conjunction requires at least one expression")
    if len(expressions) == 1:
        return expressions[0]
    return BooleanOperation(BooleanOperator.AND, expressions)


def agreement_property(
    left_network: str,
    right_network: str,
    input_size: int,
    output_size: int,
    epsilon: float,
    *,
    input_name: str = "x",
    left_output: str = "y_left",
    right_output: str = "y_right",
    name: str = "agreement",
) -> NeuroSymbolicProperty:
    if output_size <= 0:
        raise ValueError("output_size must be positive")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be a finite non-negative number")

    inequalities: list[BooleanExpression] = []
    for index in range(output_size):
        left = NetworkOutputVariableRef(left_output, index)
        right = NetworkOutputVariableRef(right_output, index)
        inequalities.append(
            Comparison(
                ComparisonOperator.LE,
                ArithmeticExpression(ArithmeticOperator.SUBTRACT, (left, right)),
                NumericConstant(epsilon),
            )
        )
        inequalities.append(
            Comparison(
                ComparisonOperator.LE,
                ArithmeticExpression(ArithmeticOperator.SUBTRACT, (right, left)),
                NumericConstant(epsilon),
            )
        )

    return NeuroSymbolicProperty(
        name=name,
        inputs=(InputVariable(input_name, input_size),),
        precondition=BooleanConstant(True),
        assignments=(
            NetworkAssignment(left_output, left_network, input_name),
            NetworkAssignment(right_output, right_network, input_name),
        ),
        postcondition=_conjunction(tuple(inequalities)),
    )


def detector_implies_target_property(
    classifier_network: str,
    detector_network: str,
    input_size: int,
    target_index: int,
    *,
    input_name: str = "x",
    classifier_output: str = "y_nuv",
    detector_output: str = "y_spec",
    name: str = "detector_implies_target",
) -> NeuroSymbolicProperty:
    if target_index < 0:
        raise ValueError("target_index must be non-negative")

    return NeuroSymbolicProperty(
        name=name,
        inputs=(InputVariable(input_name, input_size),),
        precondition=BooleanConstant(True),
        assignments=(
            NetworkAssignment(classifier_output, classifier_network, input_name),
            NetworkAssignment(detector_output, detector_network, input_name),
        ),
        postcondition=Implication(
            Comparison(
                ComparisonOperator.GT,
                NetworkOutputVariableRef(detector_output, 0),
                NumericConstant(0.5),
            ),
            Comparison(
                ComparisonOperator.GT,
                NetworkOutputVariableRef(classifier_output, target_index),
                NumericConstant(0.0),
            ),
        ),
    )


def bounded_input_property(
    network_name: str,
    input_size: int,
    upper_bounds: tuple[float, ...],
    *,
    input_name: str = "x",
    output_name: str = "y",
    name: str = "bounded_input",
) -> NeuroSymbolicProperty:
    if len(upper_bounds) != input_size:
        raise ValueError("upper_bounds length must match input_size")
    if any(not math.isfinite(bound) for bound in upper_bounds):
        raise ValueError("upper_bounds must be finite")

    preconditions = tuple(
        Comparison(
            ComparisonOperator.LE,
            InputVariableRef(input_name, index),
            NumericConstant(bound),
        )
        for index, bound in enumerate(upper_bounds)
    )

    return NeuroSymbolicProperty(
        name=name,
        inputs=(InputVariable(input_name, input_size),),
        precondition=_conjunction(preconditions),
        assignments=(NetworkAssignment(output_name, network_name, input_name),),
        postcondition=Comparison(
            ComparisonOperator.GE,
            NetworkOutputVariableRef(output_name, 0),
            NumericConstant(0.0),
        ),
    )
