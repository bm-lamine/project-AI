from __future__ import annotations

import operator
from collections.abc import Mapping
from time import perf_counter

import z3

from project_ai.encoding.symbolic import (
    SymbolicBooleanConstant,
    SymbolicBooleanExpression,
    SymbolicComparison,
    SymbolicComparisonOperator,
    SymbolicConjunction,
    SymbolicConstant,
    SymbolicDisjunction,
    SymbolicEquality,
    SymbolicExpression,
    SymbolicImplication,
    SymbolicMax,
    SymbolicNegation,
    SymbolicScaled,
    SymbolicSum,
    SymbolicVariable,
    SymbolicVariableRef,
)
from project_ai.solver.errors import (
    SolverError,
    UnsupportedSolverExpressionError,
)
from project_ai.solver.result import (
    Counterexample,
    SolverOutcome,
    SolverResult,
    normalize_solver_outcome,
)

_COMPARISON_OPERATORS = {
    SymbolicComparisonOperator.EQ: operator.eq,
    SymbolicComparisonOperator.NEQ: operator.ne,
    SymbolicComparisonOperator.LT: operator.lt,
    SymbolicComparisonOperator.LE: operator.le,
    SymbolicComparisonOperator.GT: operator.gt,
    SymbolicComparisonOperator.GE: operator.ge,
}


class Z3Backend:
    def __init__(self) -> None:
        self._real_cache: dict[str, z3.ArithRef] = {}

    @property
    def name(self) -> str:
        return "z3"

    def check(
        self,
        query: SymbolicBooleanExpression,
        input_variables: Mapping[str, tuple[SymbolicVariable, ...]],
        timeout_ms: int | None = None,
    ) -> SolverResult:
        self._validate_timeout(timeout_ms)
        started = perf_counter()
        solver = z3.Solver()
        if timeout_ms is not None:
            solver.set(timeout=timeout_ms)

        try:
            solver.add(self.translate(query))
            raw_outcome = solver.check()
            reason = solver.reason_unknown() if raw_outcome == z3.unknown else None
            outcome = normalize_solver_outcome(str(raw_outcome), reason)
            elapsed_ms = (perf_counter() - started) * 1000.0
            counterexample = None
            if outcome is SolverOutcome.SAT:
                try:
                    counterexample = self._counterexample(
                        solver.model(), input_variables
                    )
                except (AttributeError, TypeError, ValueError) as exc:
                    return SolverResult(
                        solver_name=self.name,
                        outcome=SolverOutcome.ERROR,
                        diagnostics=f"failed to extract counterexample: {exc}",
                        elapsed_ms=elapsed_ms,
                    )
            return SolverResult(
                solver_name=self.name,
                outcome=outcome,
                counterexample=counterexample,
                diagnostics=reason,
                elapsed_ms=elapsed_ms,
            )
        except UnsupportedSolverExpressionError:
            raise
        except Exception as exc:
            raise SolverError(f"z3 backend failed: {exc}") from exc

    def translate(self, expression: SymbolicBooleanExpression) -> z3.BoolRef:
        result = self._translate_boolean(expression)
        if not z3.is_bool(result):
            raise UnsupportedSolverExpressionError(
                f"expression did not translate to a boolean: {type(expression).__name__}"
            )
        return result

    def translate_expression(self, expression: SymbolicExpression) -> z3.ArithRef:
        result = self._translate_expression(expression)
        if not z3.is_arith(result):
            raise UnsupportedSolverExpressionError(
                f"expression did not translate to arithmetic: {type(expression).__name__}"
            )
        return result

    def _translate_boolean(self, expression: SymbolicBooleanExpression) -> z3.BoolRef:
        if isinstance(expression, SymbolicBooleanConstant):
            return z3.BoolVal(expression.value)
        if isinstance(expression, SymbolicEquality):
            return self._translate_expression(
                expression.left
            ) == self._translate_expression(expression.right)
        if isinstance(expression, SymbolicComparison):
            operation = _COMPARISON_OPERATORS.get(expression.operator)
            if operation is None:
                raise UnsupportedSolverExpressionError(
                    f"unsupported comparison operator: {expression.operator!r}"
                )
            return operation(
                self._translate_expression(expression.left),
                self._translate_expression(expression.right),
            )
        if isinstance(expression, SymbolicConjunction):
            operands = tuple(
                self._translate_boolean(item) for item in expression.operands
            )
            return z3.And(*operands) if operands else z3.BoolVal(True)
        if isinstance(expression, SymbolicDisjunction):
            operands = tuple(
                self._translate_boolean(item) for item in expression.operands
            )
            return z3.Or(*operands) if operands else z3.BoolVal(False)
        if isinstance(expression, SymbolicNegation):
            return z3.Not(self._translate_boolean(expression.operand))
        if isinstance(expression, SymbolicImplication):
            return z3.Implies(
                self._translate_boolean(expression.antecedent),
                self._translate_boolean(expression.consequent),
            )
        raise UnsupportedSolverExpressionError(
            f"unsupported boolean expression: {type(expression).__name__}"
        )

    def _translate_expression(self, expression: SymbolicExpression) -> z3.ArithRef:
        if isinstance(expression, SymbolicConstant):
            return z3.RealVal(str(expression.value))
        if isinstance(expression, SymbolicVariableRef):
            return self._real(expression.variable.name)
        if isinstance(expression, SymbolicSum):
            operands = tuple(
                self._translate_expression(item) for item in expression.terms
            )
            return z3.Sum(*operands) if operands else z3.RealVal(0.0)
        if isinstance(expression, SymbolicScaled):
            coefficient = z3.RealVal(str(expression.coefficient))
            return coefficient * self._translate_expression(expression.expression)
        if isinstance(expression, SymbolicMax):
            left = self._translate_expression(expression.left)
            right = self._translate_expression(expression.right)
            return z3.If(left >= right, left, right)
        raise UnsupportedSolverExpressionError(
            f"unsupported arithmetic expression: {type(expression).__name__}"
        )

    def _real(self, name: str) -> z3.ArithRef:
        variable = self._real_cache.get(name)
        if variable is None:
            variable = z3.Real(name)
            self._real_cache[name] = variable
        return variable

    def _counterexample(
        self,
        model: z3.ModelRef,
        input_variables: Mapping[str, tuple[SymbolicVariable, ...]],
    ) -> Counterexample:
        extracted: dict[str, tuple[float, ...]] = {}
        for name, variables in input_variables.items():
            values: list[float] = []
            for variable in variables:
                value = model.eval(self._real(variable.name), model_completion=True)
                values.append(self._as_float(value))
            extracted[name] = tuple(values)
        return Counterexample(inputs=extracted)

    @staticmethod
    def _as_float(value: z3.ExprRef) -> float:
        try:
            return float(value.as_fraction())
        except AttributeError, TypeError, ValueError:
            decimal = value.as_decimal(20)
            return float(decimal.rstrip("?"))

    @staticmethod
    def _validate_timeout(timeout_ms: int | None) -> None:
        if timeout_ms is None:
            return
        if (
            isinstance(timeout_ms, bool)
            or not isinstance(timeout_ms, int)
            or timeout_ms <= 0
        ):
            raise ValueError("timeout_ms must be a positive integer or None")
