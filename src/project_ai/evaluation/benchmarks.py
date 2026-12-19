from __future__ import annotations

from dataclasses import dataclass

from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.spec.ast import (
    ArithmeticExpression,
    ArithmeticOperator,
    BooleanConstant,
    BooleanOperation,
    BooleanOperator,
    Comparison,
    ComparisonOperator,
    InputVariable,
    InputVariableRef,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
)


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    family: str
    scale: str
    description: str
    networks: dict[str, NeuralNetwork]
    property: NeuroSymbolicProperty
    expected_status: str


def _identity(name: str) -> NeuralNetwork:
    return NeuralNetwork(name, (DenseLayer(((1.0,),), (0.0,), Activation.IDENTITY),))


def _relu(name: str) -> NeuralNetwork:
    return NeuralNetwork(name, (DenseLayer(((1.0,),), (0.0,), Activation.RELU),))


def _shifted_relu(name: str, bias: float) -> NeuralNetwork:
    return NeuralNetwork(
        name,
        (
            DenseLayer(((1.0,),), (bias,), Activation.RELU),
            DenseLayer(((1.0,),), (0.0,), Activation.IDENTITY),
        ),
    )


def _relu_chain(
    name: str, width: int, depth: int, output_bias: float = 0.0
) -> NeuralNetwork:
    layers: list[DenseLayer] = []
    in_size = 1
    for layer_index in range(depth):
        out_size = width
        if layer_index == 0:
            weights = tuple((1.0,) for _ in range(out_size))
        else:
            rows = []
            for j in range(out_size):
                row = [0.0] * in_size
                if j < in_size:
                    row[j] = 1.0
                rows.append(tuple(row))
            weights = tuple(rows)
        layers.append(
            DenseLayer(weights, tuple(0.0 for _ in range(out_size)), Activation.RELU)
        )
        in_size = out_size
    final_weights = (tuple(1.0 / width for _ in range(width)),)
    layers.append(DenseLayer(final_weights, (output_bias,), Activation.IDENTITY))
    return NeuralNetwork(name, tuple(layers))


def _nonnegative_property(
    network_name: str, property_name: str
) -> NeuroSymbolicProperty:
    return NeuroSymbolicProperty(
        name=property_name,
        inputs=(InputVariable("x", 1),),
        precondition=BooleanConstant(True),
        assignments=(NetworkAssignment("y", network_name, "x"),),
        postcondition=Comparison(
            ComparisonOperator.GE,
            NetworkOutputVariableRef("y", 0),
            NumericConstant(0.0),
        ),
    )


def _bounded_input_nonnegative_property(
    network_name: str, property_name: str, lower: float = -1.0, upper: float = 1.0
) -> NeuroSymbolicProperty:
    return NeuroSymbolicProperty(
        name=property_name,
        inputs=(InputVariable("x", 1),),
        precondition=BooleanOperation(
            BooleanOperator.AND,
            (
                Comparison(
                    ComparisonOperator.GE,
                    InputVariableRef("x", 0),
                    NumericConstant(lower),
                ),
                Comparison(
                    ComparisonOperator.LE,
                    InputVariableRef("x", 0),
                    NumericConstant(upper),
                ),
            ),
        ),
        assignments=(NetworkAssignment("y", network_name, "x"),),
        postcondition=Comparison(
            ComparisonOperator.GE,
            NetworkOutputVariableRef("y", 0),
            NumericConstant(0.0),
        ),
    )


def _agreement_property(
    net_a: str,
    net_b: str,
    property_name: str,
    epsilon: float,
    bounded: bool = True,
) -> NeuroSymbolicProperty:
    precondition = (
        BooleanOperation(
            BooleanOperator.AND,
            (
                Comparison(
                    ComparisonOperator.GE,
                    InputVariableRef("x", 0),
                    NumericConstant(-1.0),
                ),
                Comparison(
                    ComparisonOperator.LE,
                    InputVariableRef("x", 0),
                    NumericConstant(1.0),
                ),
            ),
        )
        if bounded
        else BooleanConstant(True)
    )
    return NeuroSymbolicProperty(
        name=property_name,
        inputs=(InputVariable("x", 1),),
        precondition=precondition,
        assignments=(
            NetworkAssignment("y_a", net_a, "x"),
            NetworkAssignment("y_b", net_b, "x"),
        ),
        postcondition=BooleanOperation(
            BooleanOperator.AND,
            (
                Comparison(
                    ComparisonOperator.LE,
                    ArithmeticExpression(
                        ArithmeticOperator.SUBTRACT,
                        (
                            NetworkOutputVariableRef("y_a", 0),
                            NetworkOutputVariableRef("y_b", 0),
                        ),
                    ),
                    NumericConstant(epsilon),
                ),
                Comparison(
                    ComparisonOperator.LE,
                    ArithmeticExpression(
                        ArithmeticOperator.SUBTRACT,
                        (
                            NetworkOutputVariableRef("y_b", 0),
                            NetworkOutputVariableRef("y_a", 0),
                        ),
                    ),
                    NumericConstant(epsilon),
                ),
            ),
        ),
    )


def benchmark_cases() -> tuple[BenchmarkCase, ...]:
    small_relu = _shifted_relu("small_relu", 0.0)
    small_ref = _shifted_relu("small_ref", 0.1)
    small_id = _identity("small_id")

    medium_a = _relu_chain("medium_a", width=8, depth=2, output_bias=0.0)
    medium_b = _relu_chain("medium_b", width=8, depth=2, output_bias=0.05)

    larger_a = _relu_chain("larger_a", width=12, depth=3, output_bias=0.0)
    larger_b = _relu_chain("larger_b", width=12, depth=3, output_bias=0.1)
    larger_relu = _relu_chain("larger_relu", width=12, depth=3, output_bias=0.0)

    return (
        BenchmarkCase(
            case_id="small-verified-agreement",
            family="agreement",
            scale="small",
            description="Two small ReLU networks differ by <=0.1 on [-1,1]; epsilon=0.2 is verified.",
            networks={"small_relu": small_relu, "small_ref": small_ref},
            property=_agreement_property(
                "small_relu", "small_ref", "small_agreement_verified", epsilon=0.2
            ),
            expected_status="VERIFIED",
        ),
        BenchmarkCase(
            case_id="small-violated-nonnegative",
            family="safety",
            scale="small",
            description="Identity network can produce negative output; non-negativity is violated.",
            networks={"small_id": small_id},
            property=_nonnegative_property("small_id", "small_nonnegative_violated"),
            expected_status="COUNTEREXAMPLE",
        ),
        BenchmarkCase(
            case_id="medium-verified-agreement",
            family="agreement",
            scale="medium",
            description="Medium ReLU chains (8x2) differ by 0.05 on bounded input; epsilon=0.1 verified.",
            networks={"medium_a": medium_a, "medium_b": medium_b},
            property=_agreement_property(
                "medium_a", "medium_b", "medium_agreement_verified", epsilon=0.1
            ),
            expected_status="VERIFIED",
        ),
        BenchmarkCase(
            case_id="medium-violated-agreement",
            family="agreement",
            scale="medium",
            description="Medium ReLU chains differ by 0.05 but epsilon=0.01 is too tight; violated.",
            networks={"medium_a": medium_a, "medium_b": medium_b},
            property=_agreement_property(
                "medium_a", "medium_b", "medium_agreement_violated", epsilon=0.01
            ),
            expected_status="COUNTEREXAMPLE",
        ),
        BenchmarkCase(
            case_id="larger-verified-relu-nonnegative",
            family="relu-safety",
            scale="larger",
            description="Larger ReLU chain (12x3) is non-negative on bounded input by ReLU construction.",
            networks={"larger_relu": larger_relu},
            property=_bounded_input_nonnegative_property(
                "larger_relu", "larger_relu_nonnegative_verified"
            ),
            expected_status="VERIFIED",
        ),
        BenchmarkCase(
            case_id="larger-violated-agreement",
            family="agreement",
            scale="larger",
            description="Larger ReLU chains differ by 0.1; epsilon=0.01 is violated.",
            networks={"larger_a": larger_a, "larger_b": larger_b},
            property=_agreement_property(
                "larger_a", "larger_b", "larger_agreement_violated", epsilon=0.01
            ),
            expected_status="COUNTEREXAMPLE",
        ),
    )
