from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from project_ai.encoding.network import EncodedNetwork
from project_ai.encoding.registry import VariableRegistry
from project_ai.encoding.symbolic import (
    SymbolicBooleanExpression,
    SymbolicEquality,
    SymbolicVariable,
)


@dataclass(frozen=True, slots=True)
class EncodedQuery:
    property_name: str
    registry: VariableRegistry
    input_variables: Mapping[str, tuple[SymbolicVariable, ...]]
    encoded_networks: Mapping[str, EncodedNetwork]
    precondition: SymbolicBooleanExpression
    assignment_constraints: tuple[SymbolicEquality, ...]
    postcondition: SymbolicBooleanExpression
    violation: SymbolicBooleanExpression
