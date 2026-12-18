from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class VerificationStatus(str, Enum):
    """Normalized verification outcome.

    VERIFIED means the negated property was UNSAT for the encoded model/fragment.
    UNKNOWN/TIMEOUT/ERROR are inconclusive and must never be reported as verified.
    """

    VERIFIED = "VERIFIED"
    COUNTEREXAMPLE = "COUNTEREXAMPLE"
    UNKNOWN = "UNKNOWN"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class VerificationReport:
    property_name: str
    status: VerificationStatus
    message: str
    solver_name: str | None = None
    solver_time_ms: float | None = None
    model_ids: dict[str, str] = field(default_factory=dict)
    counterexample: dict[str, Any] | None = None
    details: dict[str, Any] = field(default_factory=dict)
    solver_outcome: str | None = None
    total_time_ms: float | None = None
    timeout_ms: int | None = None
    solver_diagnostics: str | None = None

    @property
    def is_conclusive(self) -> bool:
        return self.status in {
            VerificationStatus.VERIFIED,
            VerificationStatus.COUNTEREXAMPLE,
        }
