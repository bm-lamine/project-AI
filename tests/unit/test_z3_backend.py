from __future__ import annotations

import pytest
from project_ai import VerificationStatus
from project_ai.encoding.symbolic import (
    SymbolicBooleanConstant,
    SymbolicBooleanExpression,
    SymbolicConstant,
    SymbolicExpression,
)
from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.solver import (
    Counterexample,
    SolverOutcome,
    SolverResult,
    UnsupportedSolverExpressionError,
    Z3Backend,
    normalize_solver_outcome,
    to_verification_status,
    verify_property,
)
from project_ai.spec.ast import (
    BooleanConstant,
    Comparison,
    ComparisonOperator,
    InputVariable,
    InputVariableRef,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
)
from project_ai.spec.examples import agreement_property, bounded_input_property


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


def nonnegative_property(
    network_name: str = "net",
    *,
    precondition: BooleanConstant = BooleanConstant(True),
) -> NeuroSymbolicProperty:
    return NeuroSymbolicProperty(
        name="nonnegative",
        inputs=(InputVariable("x", 1),),
        precondition=precondition,
        assignments=(NetworkAssignment("y", network_name, "x"),),
        postcondition=Comparison(
            ComparisonOperator.GE,
            NetworkOutputVariableRef("y", 0),
            NumericConstant(0.0),
        ),
    )


@pytest.mark.parametrize(
    ("raw", "reason", "expected"),
    [
        ("sat", None, SolverOutcome.SAT),
        ("unsat", None, SolverOutcome.UNSAT),
        ("unknown", "timeout", SolverOutcome.TIMEOUT),
        ("unknown", "canceled", SolverOutcome.TIMEOUT),
        ("unknown", "incomplete", SolverOutcome.UNKNOWN),
        ("bogus", None, SolverOutcome.ERROR),
    ],
)
def test_solver_outcome_normalization(
    raw: str,
    reason: str | None,
    expected: SolverOutcome,
) -> None:
    assert normalize_solver_outcome(raw, reason) is expected


def test_solver_outcome_values_are_stable() -> None:
    assert {outcome.value for outcome in SolverOutcome} == {
        "SAT",
        "UNSAT",
        "UNKNOWN",
        "TIMEOUT",
        "ERROR",
    }


@pytest.mark.parametrize(
    ("outcome", "has_counterexample", "expected"),
    [
        (SolverOutcome.UNSAT, False, VerificationStatus.VERIFIED),
        (SolverOutcome.SAT, True, VerificationStatus.COUNTEREXAMPLE),
        (SolverOutcome.SAT, False, VerificationStatus.ERROR),
        (SolverOutcome.UNKNOWN, False, VerificationStatus.UNKNOWN),
        (SolverOutcome.TIMEOUT, False, VerificationStatus.TIMEOUT),
        (SolverOutcome.ERROR, False, VerificationStatus.ERROR),
    ],
)
def test_solver_result_maps_to_verification_status(
    outcome: SolverOutcome,
    has_counterexample: bool,
    expected: VerificationStatus,
) -> None:
    result = SolverResult(
        solver_name="stub",
        outcome=outcome,
        counterexample=Counterexample(inputs={"x": (0.0,)})
        if has_counterexample
        else None,
    )

    assert to_verification_status(result) is expected


def test_unknown_and_timeout_results_are_not_conclusive() -> None:
    for outcome in (SolverOutcome.UNKNOWN, SolverOutcome.TIMEOUT, SolverOutcome.ERROR):
        result = SolverResult(solver_name="stub", outcome=outcome)
        assert not result.is_conclusive
        assert to_verification_status(result) not in {
            VerificationStatus.VERIFIED,
            VerificationStatus.COUNTEREXAMPLE,
        }


def test_sat_query_returns_counterexample_that_replays() -> None:
    network = identity_network("net")
    outcome = verify_property(nonnegative_property(), {"net": network})

    assert outcome.solver_result.outcome is SolverOutcome.SAT
    assert outcome.status is VerificationStatus.COUNTEREXAMPLE
    assert outcome.is_conclusive
    counterexample = outcome.solver_result.counterexample
    assert counterexample is not None
    assert tuple(counterexample.inputs) == ("x",)
    x_value = counterexample.inputs["x"][0]
    assert x_value < 0
    assert network.evaluate((x_value,))[0] == pytest.approx(x_value)
    assert network.evaluate((x_value,))[0] < 0


def test_unsat_query_with_precondition_is_verified() -> None:
    outcome = verify_property(
        nonnegative_property(
            precondition=Comparison(
                ComparisonOperator.GE,
                InputVariableRef("x", 0),
                NumericConstant(0.0),
            )
        ),
        {"net": identity_network("net")},
    )

    assert outcome.solver_result.outcome is SolverOutcome.UNSAT
    assert outcome.solver_result.counterexample is None
    assert outcome.status is VerificationStatus.VERIFIED
    assert outcome.is_conclusive


def test_relu_is_encoded_as_exact_nonnegative_max() -> None:
    relu = NeuralNetwork(
        "relu",
        (DenseLayer(((1.0,),), (0.0,), Activation.RELU),),
    )
    outcome = verify_property(nonnegative_property("relu"), {"relu": relu})

    assert outcome.solver_result.outcome is SolverOutcome.UNSAT
    assert outcome.status is VerificationStatus.VERIFIED


def test_shared_network_invocations_share_input_variables() -> None:
    property = agreement_property("a", "b", 1, 1, 0.0)
    networks = {"a": identity_network("a"), "b": identity_network("b")}
    outcome = verify_property(property, networks)

    shared_input = outcome.encoded_query.input_variables["x"][0]
    assert all(
        outcome.encoded_query.encoded_networks[name].input_variables == (shared_input,)
        for name in ("y_left", "y_right")
    )
    assert outcome.solver_result.outcome is SolverOutcome.UNSAT


def test_independent_network_invocations_can_violate_agreement() -> None:
    property = NeuroSymbolicProperty(
        name="independent_agreement",
        inputs=(InputVariable("x_a", 1), InputVariable("x_b", 1)),
        precondition=BooleanConstant(True),
        assignments=(
            NetworkAssignment("y_a", "a", "x_a"),
            NetworkAssignment("y_b", "b", "x_b"),
        ),
        postcondition=Comparison(
            ComparisonOperator.EQ,
            NetworkOutputVariableRef("y_a", 0),
            NetworkOutputVariableRef("y_b", 0),
        ),
    )
    networks = {"a": identity_network("a"), "b": identity_network("b")}
    outcome = verify_property(property, networks)

    assert outcome.solver_result.outcome is SolverOutcome.SAT
    counterexample = outcome.solver_result.counterexample
    assert counterexample is not None
    assert tuple(counterexample.inputs) == ("x_a", "x_b")
    assert counterexample.inputs["x_a"] != counterexample.inputs["x_b"]


def test_bounded_input_property_is_encoded_into_precondition() -> None:
    property = bounded_input_property("net", 1, (-1.0,))
    outcome = verify_property(property, {"net": identity_network("net")})

    assert outcome.encoded_query.precondition.right == SymbolicConstant(-1.0)
    assert outcome.solver_result.outcome is SolverOutcome.SAT


def test_invalid_timeout_rejected() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        Z3Backend().check(SymbolicBooleanConstant(True), {}, timeout_ms=0)


def test_unsupported_boolean_expression_rejected() -> None:
    class UnsupportedBoolean(SymbolicBooleanExpression):
        pass

    with pytest.raises(UnsupportedSolverExpressionError, match="unsupported boolean"):
        Z3Backend().translate(UnsupportedBoolean())


def test_unsupported_arithmetic_expression_rejected() -> None:
    class UnsupportedArithmetic(SymbolicExpression):
        pass

    with pytest.raises(
        UnsupportedSolverExpressionError, match="unsupported arithmetic"
    ):
        Z3Backend().translate_expression(UnsupportedArithmetic())
