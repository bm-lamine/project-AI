from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from project_ai.counterexample.validation import (
    CounterexampleValidation,
    validate_counterexample,
)
from project_ai.models import NeuralNetwork
from project_ai.models.loader import network_from_dict
from project_ai.reporting.result import VerificationReport, VerificationStatus
from project_ai.solver.api import VerificationOutcome
from project_ai.solver.api import verify_property as solve_property
from project_ai.solver.base import SolverAdapter
from project_ai.solver.result import SolverOutcome
from project_ai.spec.ast import NeuroSymbolicProperty
from project_ai.spec.evaluation import DEFAULT_TOLERANCE
from project_ai.spec.serialization import load_property, property_to_dict
from project_ai.spec.validation import validate_property


def _model_fingerprints(networks: Mapping[str, NeuralNetwork]) -> dict[str, str]:
    return {name: network.fingerprint() for name, network in networks.items()}


def _validation_dict(validation: CounterexampleValidation) -> dict[str, Any]:
    return {
        "inputs": {name: list(values) for name, values in validation.inputs.items()},
        "outputs": {name: list(values) for name, values in validation.outputs.items()},
        "precondition": validation.precondition,
        "postcondition": validation.postcondition,
        "violation_reproduced": validation.violation_reproduced,
        "tolerance": validation.tolerance,
    }


def verify(
    property: NeuroSymbolicProperty,
    networks: Mapping[str, NeuralNetwork],
    *,
    solver: SolverAdapter | None = None,
    timeout_ms: int | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> VerificationReport:
    started = perf_counter()
    property_name = property.name
    model_ids = _model_fingerprints(networks)
    if not math.isfinite(tolerance) or tolerance < 0:
        return VerificationReport(
            property_name=property_name,
            status=VerificationStatus.ERROR,
            message="invalid tolerance: must be finite and non-negative",
            model_ids=model_ids,
            details={"error_type": "InvalidTolerance", "tolerance": tolerance},
            total_time_ms=(perf_counter() - started) * 1000.0,
            timeout_ms=timeout_ms,
        )
    base_details: dict[str, Any] = {
        "property": property_to_dict(property),
        "tolerance": tolerance,
        "assumptions": [
            "Z3 uses real arithmetic",
            "counterexamples are replayed with Python floating-point evaluation",
            "result applies only to the supported dense linear/ReLU fragment",
        ],
    }

    try:
        outcome: VerificationOutcome = solve_property(
            property,
            networks,
            solver=solver,
            timeout_ms=timeout_ms,
        )
    except Exception as exc:
        return VerificationReport(
            property_name=property_name,
            status=VerificationStatus.ERROR,
            message=f"verification failed: {type(exc).__name__}: {exc}",
            model_ids=model_ids,
            details={**base_details, "error_type": type(exc).__name__},
            total_time_ms=(perf_counter() - started) * 1000.0,
            timeout_ms=timeout_ms,
        )

    solver_result = outcome.solver_result
    solver_outcome = solver_result.outcome.value
    common = {
        "property_name": property_name,
        "solver_name": solver_result.solver_name,
        "solver_outcome": solver_outcome,
        "solver_time_ms": solver_result.elapsed_ms,
        "total_time_ms": (perf_counter() - started) * 1000.0,
        "timeout_ms": timeout_ms,
        "solver_diagnostics": solver_result.diagnostics,
        "model_ids": model_ids,
    }

    if outcome.status is VerificationStatus.VERIFIED:
        return VerificationReport(
            **common,
            status=VerificationStatus.VERIFIED,
            message="Property verified for the encoded fragment.",
            details={**base_details, "verification_scope": "encoded solver semantics"},
        )

    if outcome.status is VerificationStatus.COUNTEREXAMPLE:
        counterexample = solver_result.counterexample
        if counterexample is None:
            return VerificationReport(
                **common,
                status=VerificationStatus.ERROR,
                message="Solver reported SAT without a counterexample.",
                details={**base_details, "error_type": "MissingCounterexample"},
            )
        try:
            validation = validate_counterexample(
                property,
                networks,
                counterexample,
                tolerance=tolerance,
            )
        except Exception as exc:
            return VerificationReport(
                **common,
                status=VerificationStatus.ERROR,
                message=f"counterexample replay failed: {type(exc).__name__}: {exc}",
                details={
                    **base_details,
                    "error_type": type(exc).__name__,
                    "rejected_counterexample_inputs": {
                        name: list(values)
                        for name, values in counterexample.inputs.items()
                    },
                },
            )
        if not validation.violation_reproduced:
            return VerificationReport(
                **common,
                status=VerificationStatus.ERROR,
                message="Solver SAT result did not replay as a property violation.",
                details={
                    **base_details,
                    "error_type": "CounterexampleReplayMismatch",
                    "rejected_counterexample_inputs": {
                        name: list(values) for name, values in validation.inputs.items()
                    },
                    "counterexample_validation": _validation_dict(validation),
                },
            )
        return VerificationReport(
            **common,
            status=VerificationStatus.COUNTEREXAMPLE,
            message="Violation confirmed by numeric replay.",
            counterexample={
                "inputs": {
                    name: list(values) for name, values in validation.inputs.items()
                }
            },
            details={
                **base_details,
                "counterexample_validation": _validation_dict(validation),
            },
        )

    if (
        outcome.status is VerificationStatus.ERROR
        and solver_outcome == SolverOutcome.SAT.value
    ):
        message = "Solver reported SAT without a counterexample."
    else:
        message = f"Inconclusive verification result: {solver_outcome}."
    return VerificationReport(
        **common,
        status=outcome.status,
        message=message,
        details={**base_details, "solver_diagnostics": solver_result.diagnostics},
    )


def _read_json(path: str | Path, label: str) -> Any:
    file_path = Path(path)
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label} file {file_path}: {exc}") from exc


def load_networks(paths: Sequence[str | Path]) -> dict[str, NeuralNetwork]:
    networks: dict[str, NeuralNetwork] = {}
    for path in paths:
        raw = _read_json(path, "model")
        raw_networks = (
            raw["networks"] if isinstance(raw, dict) and "networks" in raw else [raw]
        )
        if not isinstance(raw_networks, list) or not raw_networks:
            raise ValueError(f"model file {path} must contain one or more networks")
        for raw_network in raw_networks:
            network = network_from_dict(raw_network)
            if network.name in networks:
                raise ValueError(f"duplicate network name: {network.name!r}")
            networks[network.name] = network
    if not networks:
        raise ValueError("at least one model file is required")
    return networks


def verify_files(
    model_paths: Sequence[str | Path],
    property_path: str | Path,
    *,
    solver: SolverAdapter | None = None,
    timeout_ms: int | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> VerificationReport:
    started = perf_counter()
    property_name = Path(property_path).stem
    try:
        networks = load_networks(model_paths)
        property = load_property(property_path)
        validate_property(property, networks)
    except Exception as exc:
        return VerificationReport(
            property_name=property_name,
            status=VerificationStatus.ERROR,
            message=f"input error: {type(exc).__name__}: {exc}",
            details={"error_type": type(exc).__name__},
            total_time_ms=(perf_counter() - started) * 1000.0,
            timeout_ms=timeout_ms,
        )
    report = verify(
        property,
        networks,
        solver=solver,
        timeout_ms=timeout_ms,
        tolerance=tolerance,
    )
    return replace(report, total_time_ms=(perf_counter() - started) * 1000.0)
