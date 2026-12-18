from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True, slots=True)
class SymbolicVariable:
    name: str


class VariableRole(str, Enum):
    INPUT = "input"
    PRE_ACTIVATION = "pre_activation"
    ACTIVATION = "activation"
    OUTPUT = "output"


@dataclass(frozen=True, slots=True)
class VariableKey:
    invocation: str
    role: VariableRole
    layer: int
    index: int


@dataclass(frozen=True, slots=True)
class SymbolicExpression:
    pass


@dataclass(frozen=True, slots=True)
class SymbolicConstant(SymbolicExpression):
    value: float


@dataclass(frozen=True, slots=True)
class SymbolicVariableRef(SymbolicExpression):
    variable: SymbolicVariable


@dataclass(frozen=True, slots=True)
class SymbolicSum(SymbolicExpression):
    terms: tuple[SymbolicExpression, ...]


@dataclass(frozen=True, slots=True)
class SymbolicScaled(SymbolicExpression):
    coefficient: float
    expression: SymbolicExpression


@dataclass(frozen=True, slots=True)
class SymbolicMax(SymbolicExpression):
    left: SymbolicExpression
    right: SymbolicExpression


@dataclass(frozen=True, slots=True)
class SymbolicBooleanExpression:
    pass


class SymbolicComparisonOperator(str, Enum):
    EQ = "eq"
    NEQ = "neq"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


@dataclass(frozen=True, slots=True)
class SymbolicBooleanConstant(SymbolicBooleanExpression):
    value: bool


@dataclass(frozen=True, slots=True)
class SymbolicEquality(SymbolicBooleanExpression):
    left: SymbolicVariableRef
    right: SymbolicExpression


@dataclass(frozen=True, slots=True)
class SymbolicComparison(SymbolicBooleanExpression):
    operator: SymbolicComparisonOperator
    left: SymbolicExpression
    right: SymbolicExpression


@dataclass(frozen=True, slots=True)
class SymbolicConjunction(SymbolicBooleanExpression):
    operands: tuple[SymbolicBooleanExpression, ...]


@dataclass(frozen=True, slots=True)
class SymbolicDisjunction(SymbolicBooleanExpression):
    operands: tuple[SymbolicBooleanExpression, ...]


@dataclass(frozen=True, slots=True)
class SymbolicNegation(SymbolicBooleanExpression):
    operand: SymbolicBooleanExpression


@dataclass(frozen=True, slots=True)
class SymbolicImplication(SymbolicBooleanExpression):
    antecedent: SymbolicBooleanExpression
    consequent: SymbolicBooleanExpression
