from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from project_ai.counterexample.errors import CounterexampleValidationError
from project_ai.models import NeuralNetwork
from project_ai.solver.result import Counterexample
from project_ai.spec.ast import NeuroSymbolicProperty
from project_ai.spec.evaluation import DEFAULT_TOLERANCE, evaluate_property


@dataclass(frozen=True, slots=True)
class CounterexampleValidation:
    inputs: Mapping[str, tuple[float, ...]]
    outputs: Mapping[str, tuple[float, ...]]
    precondition: bool
    postcondition: bool
    tolerance: float

    @property
    def violation_reproduced(self) -> bool:
        return self.precondition and not self.postcondition


def validate_counterexample(
    property: NeuroSymbolicProperty,
    networks: Mapping[str, NeuralNetwork],
    counterexample: Counterexample,
    tolerance: float = DEFAULT_TOLERANCE,
) -> CounterexampleValidation:
    if not math.isfinite(tolerance) or tolerance < 0:
        raise CounterexampleValidationError("tolerance must be finite and non-negative")

    declared = {item.name: item.size for item in property.inputs}
    provided = set(counterexample.inputs)
    if provided != set(declared):
        missing = sorted(set(declared) - provided)
        extra = sorted(provided - set(declared))
        raise CounterexampleValidationError(
            f"counterexample inputs do not match property inputs; missing={missing}, extra={extra}"
        )

    inputs: dict[str, tuple[float, ...]] = {}
    for name, size in declared.items():
        values = counterexample.inputs[name]
        if len(values) != size:
            raise CounterexampleValidationError(
                f"counterexample input {name!r} has size {len(values)}, expected {size}"
            )
        checked: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise CounterexampleValidationError(
                    f"counterexample input {name!r} must contain numbers"
                )
            number = float(value)
            if not math.isfinite(number):
                raise CounterexampleValidationError(
                    f"counterexample input {name!r} must contain finite numbers"
                )
            checked.append(number)
        inputs[name] = tuple(checked)

    outputs: dict[str, tuple[float, ...]] = {}
    for assignment in property.assignments:
        network = networks.get(assignment.network_name)
        if network is None:
            raise CounterexampleValidationError(
                f"unknown network in counterexample replay: {assignment.network_name!r}"
            )
        outputs[assignment.result_name] = tuple(
            float(value) for value in network.evaluate(inputs[assignment.input_name])
        )

    precondition, postcondition = evaluate_property(
        property, inputs, outputs, tolerance
    )
    return CounterexampleValidation(
        inputs=inputs,
        outputs=outputs,
        precondition=precondition,
        postcondition=postcondition,
        tolerance=tolerance,
    )
