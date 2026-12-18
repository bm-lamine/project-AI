from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from project_ai.encoding.property_encoder import PropertyEncoder
from project_ai.encoding.query import EncodedQuery
from project_ai.models import NeuralNetwork
from project_ai.reporting.result import VerificationStatus
from project_ai.solver.base import SolverAdapter
from project_ai.solver.result import SolverResult, to_verification_status
from project_ai.solver.z3_backend import Z3Backend
from project_ai.spec.ast import NeuroSymbolicProperty


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    property_name: str
    encoded_query: EncodedQuery
    solver_result: SolverResult
    status: VerificationStatus

    @property
    def is_conclusive(self) -> bool:
        return self.status in {
            VerificationStatus.VERIFIED,
            VerificationStatus.COUNTEREXAMPLE,
        }


def verify_property(
    property: NeuroSymbolicProperty,
    networks: Mapping[str, NeuralNetwork],
    solver: SolverAdapter | None = None,
    timeout_ms: int | None = None,
) -> VerificationOutcome:
    encoded_query = PropertyEncoder().encode(property, networks)
    backend = solver if solver is not None else Z3Backend()
    solver_result = backend.check(
        encoded_query.violation,
        encoded_query.input_variables,
        timeout_ms=timeout_ms,
    )
    return VerificationOutcome(
        property_name=encoded_query.property_name,
        encoded_query=encoded_query,
        solver_result=solver_result,
        status=to_verification_status(solver_result),
    )
