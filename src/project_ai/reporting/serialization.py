from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

from project_ai.reporting.result import VerificationReport


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name)) for field in fields(value)
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def report_to_dict(report: VerificationReport) -> dict[str, Any]:
    return {
        "status": report.status.value,
        "property_name": report.property_name,
        "message": report.message,
        "solver_name": report.solver_name,
        "solver_outcome": report.solver_outcome,
        "solver_time_ms": report.solver_time_ms,
        "total_time_ms": report.total_time_ms,
        "timeout_ms": report.timeout_ms,
        "solver_diagnostics": report.solver_diagnostics,
        "model_ids": _jsonable(report.model_ids),
        "counterexample": _jsonable(report.counterexample),
        "details": _jsonable(report.details),
        "is_conclusive": report.is_conclusive,
    }


def report_to_json(report: VerificationReport) -> str:
    return json.dumps(report_to_dict(report), sort_keys=True, separators=(",", ":"))
