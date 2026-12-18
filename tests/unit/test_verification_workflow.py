from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
from project_ai import VerificationStatus
from project_ai.encoding.symbolic import SymbolicBooleanExpression, SymbolicVariable
from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.solver import Counterexample, SolverOutcome, SolverResult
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
from project_ai.verification import verify, verify_files


class StaticSolver:
    def __init__(
        self,
        outcome: SolverOutcome,
        counterexample: Counterexample | None = None,
        diagnostics: str | None = None,
    ) -> None:
        self.outcome = outcome
        self.counterexample = counterexample
        self.diagnostics = diagnostics

    @property
    def name(self) -> str:
        return "stub"

    def check(
        self,
        query: SymbolicBooleanExpression,
        input_variables: Mapping[str, tuple[SymbolicVariable, ...]],
        timeout_ms: int | None = None,
    ) -> SolverResult:
        return SolverResult(
            solver_name=self.name,
            outcome=self.outcome,
            counterexample=self.counterexample,
            diagnostics=self.diagnostics,
            elapsed_ms=1.0,
        )


def _networks() -> dict[str, NeuralNetwork]:
    return {
        "net": NeuralNetwork(
            "net",
            (DenseLayer(((1.0,),), (0.0,), Activation.IDENTITY),),
        )
    }


def _property(precondition: BooleanConstant | Comparison) -> NeuroSymbolicProperty:
    return NeuroSymbolicProperty(
        name="nonnegative",
        inputs=(InputVariable("x", 1),),
        precondition=precondition,
        assignments=(NetworkAssignment("y", "net", "x"),),
        postcondition=Comparison(
            ComparisonOperator.GE,
            NetworkOutputVariableRef("y", 0),
            NumericConstant(0.0),
        ),
    )


def test_unsat_workflow_is_verified() -> None:
    property = _property(
        Comparison(
            ComparisonOperator.GE,
            InputVariableRef("x", 0),
            NumericConstant(0.0),
        )
    )

    report = verify(property, _networks())

    assert report.status is VerificationStatus.VERIFIED
    assert report.is_conclusive
    assert report.counterexample is None
    assert report.solver_outcome == SolverOutcome.UNSAT.value
    assert report.solver_name == "z3"
    assert report.model_ids == {"net": _networks()["net"].fingerprint()}
    assert report.total_time_ms is not None


def test_sat_workflow_confirms_replayed_counterexample() -> None:
    report = verify(_property(BooleanConstant(True)), _networks())

    assert report.status is VerificationStatus.COUNTEREXAMPLE
    assert report.is_conclusive
    assert report.counterexample is not None
    x_value = report.counterexample["inputs"]["x"][0]
    assert x_value < 0
    validation = report.details["counterexample_validation"]
    assert validation["violation_reproduced"] is True
    assert validation["outputs"] == {"y": [x_value]}


def test_replay_mismatch_is_internal_error_without_confirmed_counterexample() -> None:
    solver = StaticSolver(
        SolverOutcome.SAT,
        counterexample=Counterexample(inputs={"x": (1.0,)}),
    )
    property = _property(
        Comparison(
            ComparisonOperator.GE,
            InputVariableRef("x", 0),
            NumericConstant(0.0),
        )
    )

    report = verify(property, _networks(), solver=solver)

    assert report.status is VerificationStatus.ERROR
    assert not report.is_conclusive
    assert report.counterexample is None
    assert report.details["error_type"] == "CounterexampleReplayMismatch"
    assert report.details["rejected_counterexample_inputs"] == {"x": [1.0]}


def test_sat_without_counterexample_is_error() -> None:
    report = verify(
        _property(BooleanConstant(True)),
        _networks(),
        solver=StaticSolver(SolverOutcome.SAT),
    )

    assert report.status is VerificationStatus.ERROR
    assert report.counterexample is None
    assert "without a counterexample" in report.message


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (SolverOutcome.UNKNOWN, VerificationStatus.UNKNOWN),
        (SolverOutcome.TIMEOUT, VerificationStatus.TIMEOUT),
        (SolverOutcome.ERROR, VerificationStatus.ERROR),
    ],
)
def test_inconclusive_solver_results_are_not_success(
    outcome: SolverOutcome,
    expected: VerificationStatus,
) -> None:
    report = verify(
        _property(BooleanConstant(True)),
        _networks(),
        solver=StaticSolver(outcome, diagnostics="solver diagnostic"),
        timeout_ms=10,
    )

    assert report.status is expected
    assert not report.is_conclusive
    assert report.solver_diagnostics == "solver diagnostic"
    assert report.timeout_ms == 10


def test_invalid_property_is_reported_as_error() -> None:
    property = NeuroSymbolicProperty(
        name="missing_network",
        inputs=(InputVariable("x", 1),),
        precondition=BooleanConstant(True),
        assignments=(NetworkAssignment("y", "missing", "x"),),
        postcondition=BooleanConstant(True),
    )

    report = verify(property, _networks())

    assert report.status is VerificationStatus.ERROR
    assert not report.is_conclusive
    assert "unknown network" in report.message


def test_invalid_tolerance_is_reported_as_error() -> None:
    report = verify(
        _property(BooleanConstant(True)),
        _networks(),
        tolerance=-1.0,
    )

    assert report.status is VerificationStatus.ERROR
    assert report.details["error_type"] == "InvalidTolerance"


def test_verify_files_runs_examples() -> None:
    root = Path(__file__).resolve().parents[2]
    model = root / "examples" / "models" / "agreement.json"

    verified = verify_files(
        [model],
        root / "examples" / "properties" / "agreement_verified.json",
    )
    violated = verify_files(
        [model],
        root / "examples" / "properties" / "nonnegative_violated.json",
    )

    assert verified.status is VerificationStatus.VERIFIED
    assert violated.status is VerificationStatus.COUNTEREXAMPLE
    assert violated.counterexample is not None


def test_verify_files_reports_invalid_model_input(tmp_path: Path) -> None:
    model = tmp_path / "model.json"
    model.write_text('{"name": "bad", "layers": []}', encoding="utf-8")
    property_path = Path(__file__).resolve().parents[2] / (
        "examples/properties/nonnegative_violated.json"
    )

    report = verify_files([model], property_path)

    assert report.status is VerificationStatus.ERROR
    assert "input error" in report.message
