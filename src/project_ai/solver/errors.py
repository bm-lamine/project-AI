from __future__ import annotations


class SolverError(Exception):
    """Raised when a solver backend cannot produce a structured result."""


class UnsupportedSolverExpressionError(SolverError):
    """Raised when a symbolic expression is outside the backend fragment."""
