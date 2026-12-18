from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from project_ai.reporting.result import VerificationStatus


class SolverOutcome(str, Enum):
    SAT = "SAT"
    UNSAT = "UNSAT"
    UNKNOWN = "UNKNOWN"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class Counterexample:
    inputs: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class SolverResult:
    solver_name: str
    outcome: SolverOutcome
    counterexample: Counterexample | None = None
    diagnostics: str | None = None
    elapsed_ms: float | None = None

    @property
    def is_conclusive(self) -> bool:
        return self.outcome in {SolverOutcome.SAT, SolverOutcome.UNSAT}


def normalize_solver_outcome(
    raw_outcome: str, reason: str | None = None
) -> SolverOutcome:
    normalized = raw_outcome.strip().lower()
    if normalized == "sat":
        return SolverOutcome.SAT
    if normalized == "unsat":
        return SolverOutcome.UNSAT
    if normalized == "unknown":
        if reason is not None:
            lowered = reason.lower()
            if "timeout" in lowered or "time out" in lowered or "cancel" in lowered:
                return SolverOutcome.TIMEOUT
        return SolverOutcome.UNKNOWN
    return SolverOutcome.ERROR


def to_verification_status(result: SolverResult) -> VerificationStatus:
    if result.outcome is SolverOutcome.UNSAT:
        return VerificationStatus.VERIFIED
    if result.outcome is SolverOutcome.SAT:
        if result.counterexample is None:
            return VerificationStatus.ERROR
        return VerificationStatus.COUNTEREXAMPLE
    if result.outcome is SolverOutcome.UNKNOWN:
        return VerificationStatus.UNKNOWN
    if result.outcome is SolverOutcome.TIMEOUT:
        return VerificationStatus.TIMEOUT
    return VerificationStatus.ERROR
