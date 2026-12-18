from __future__ import annotations

import json

from project_ai import VerificationStatus
from project_ai.reporting import VerificationReport, report_to_dict, report_to_json


def _report() -> VerificationReport:
    return VerificationReport(
        property_name="property",
        status=VerificationStatus.COUNTEREXAMPLE,
        message="violation confirmed",
        solver_name="z3",
        solver_outcome="SAT",
        solver_time_ms=1.5,
        total_time_ms=2.5,
        timeout_ms=1000,
        solver_diagnostics=None,
        model_ids={"net": "abc"},
        counterexample={"inputs": {"x": [-1.0]}},
        details={"tolerance": 1e-9},
    )


def test_report_dict_contains_required_fields() -> None:
    data = report_to_dict(_report())

    assert data["status"] == "COUNTEREXAMPLE"
    assert data["property_name"] == "property"
    assert data["message"] == "violation confirmed"
    assert data["solver_outcome"] == "SAT"
    assert data["solver_time_ms"] == 1.5
    assert data["total_time_ms"] == 2.5
    assert data["solver_diagnostics"] is None
    assert data["model_ids"] == {"net": "abc"}
    assert data["counterexample"] == {"inputs": {"x": [-1.0]}}
    assert data["is_conclusive"] is True


def test_report_json_has_stable_key_order() -> None:
    report = _report()
    output = report_to_json(report)

    assert output == json.dumps(
        report_to_dict(report),
        sort_keys=True,
        separators=(",", ":"),
    )
