from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from project_ai.encoding.symbolic import SymbolicBooleanExpression, SymbolicVariable
from project_ai.solver.result import SolverResult


class SolverAdapter(Protocol):
    @property
    def name(self) -> str: ...

    def check(
        self,
        query: SymbolicBooleanExpression,
        input_variables: Mapping[str, tuple[SymbolicVariable, ...]],
        timeout_ms: int | None = None,
    ) -> SolverResult: ...
