from __future__ import annotations

from dataclasses import dataclass

from project_ai.encoding.symbolic import SymbolicEquality, SymbolicVariable
from project_ai.models import NeuralNetwork


@dataclass(frozen=True, slots=True)
class EncodedNetwork:
    invocation_id: str
    network: NeuralNetwork
    input_variables: tuple[SymbolicVariable, ...]
    output_variables: tuple[SymbolicVariable, ...]
    constraints: tuple[SymbolicEquality, ...]
