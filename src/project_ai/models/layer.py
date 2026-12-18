from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Activation(str, Enum):
    IDENTITY = "identity"
    RELU = "relu"


@dataclass(frozen=True, slots=True)
class DenseLayer:
    weights: tuple[tuple[float, ...], ...]
    biases: tuple[float, ...]
    activation: Activation

    @property
    def input_size(self) -> int:
        return len(self.weights[0])

    @property
    def output_size(self) -> int:
        return len(self.weights)

    def evaluate(self, inputs: tuple[float, ...]) -> tuple[float, ...]:
        if len(inputs) != self.input_size:
            raise ValueError(f"expected {self.input_size} inputs, got {len(inputs)}")
        if any(not math.isfinite(value) for value in inputs):
            raise ValueError("inputs must be finite")
        outputs: list[float] = []
        for row, bias in zip(self.weights, self.biases, strict=True):
            value = sum(w * x for w, x in zip(row, inputs, strict=True)) + bias
            if self.activation is Activation.RELU:
                value = max(0.0, value)
            outputs.append(value)
        return tuple(outputs)
