from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ExpressionType(str, Enum):
    REAL = "real"
    BOOLEAN = "boolean"


class ArithmeticOperator(str, Enum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"
    NEGATE = "negate"
    POWER = "power"


class ComparisonOperator(str, Enum):
    EQ = "eq"
    NEQ = "neq"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


class BooleanOperator(str, Enum):
    AND = "and"
    OR = "or"
    XOR = "xor"


@dataclass(frozen=True, slots=True)
class Expression:
    pass


@dataclass(frozen=True, slots=True)
class RealExpression(Expression):
    pass


@dataclass(frozen=True, slots=True)
class BooleanExpression(Expression):
    pass


@dataclass(frozen=True, slots=True)
class NumericConstant(RealExpression):
    value: float


@dataclass(frozen=True, slots=True)
class BooleanConstant(BooleanExpression):
    value: bool


@dataclass(frozen=True, slots=True)
class InputVariableRef(RealExpression):
    name: str
    index: int


@dataclass(frozen=True, slots=True)
class NetworkOutputVariableRef(RealExpression):
    name: str
    index: int


@dataclass(frozen=True, slots=True)
class ArithmeticExpression(RealExpression):
    operator: ArithmeticOperator
    operands: tuple[RealExpression, ...]


@dataclass(frozen=True, slots=True)
class Comparison(BooleanExpression):
    operator: ComparisonOperator
    left: RealExpression
    right: RealExpression


@dataclass(frozen=True, slots=True)
class BooleanOperation(BooleanExpression):
    operator: BooleanOperator
    operands: tuple[BooleanExpression, ...]


@dataclass(frozen=True, slots=True)
class Implication(BooleanExpression):
    antecedent: BooleanExpression
    consequent: BooleanExpression


@dataclass(frozen=True, slots=True)
class Negation(BooleanExpression):
    operand: BooleanExpression


@dataclass(frozen=True, slots=True)
class InputVariable:
    name: str
    size: int


@dataclass(frozen=True, slots=True)
class NetworkAssignment:
    result_name: str
    network_name: str
    input_name: str


@dataclass(frozen=True, slots=True)
class NeuroSymbolicProperty:
    name: str
    inputs: tuple[InputVariable, ...]
    precondition: BooleanExpression
    assignments: tuple[NetworkAssignment, ...]
    postcondition: BooleanExpression
