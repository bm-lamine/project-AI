from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from project_ai.models.layer import Activation, DenseLayer


@dataclass(frozen=True, slots=True)
class NeuralNetwork:
    name: str
    layers: tuple[DenseLayer, ...]

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("network must contain at least one layer")
        for index, layer in enumerate(self.layers):
            if index == 0:
                continue
            previous = self.layers[index - 1]
            if previous.output_size != layer.input_size:
                raise ValueError(
                    f"layer {index} expects {layer.input_size} inputs, "
                    f"but layer {index - 1} outputs {previous.output_size}"
                )

    @property
    def input_size(self) -> int:
        return self.layers[0].input_size

    @property
    def output_size(self) -> int:
        return self.layers[-1].output_size

    @property
    def activation_summary(self) -> tuple[Activation, ...]:
        return tuple(layer.activation for layer in self.layers)

    def evaluate(self, inputs: tuple[float, ...]) -> tuple[float, ...]:
        if len(inputs) != self.input_size:
            raise ValueError(f"expected {self.input_size} inputs, got {len(inputs)}")
        outputs = inputs
        for layer in self.layers:
            outputs = layer.evaluate(outputs)
        return outputs

    def fingerprint(self) -> str:
        payload = {
            "name": self.name,
            "layers": [
                {
                    "weights": [list(row) for row in layer.weights],
                    "biases": list(layer.biases),
                    "activation": layer.activation.value,
                }
                for layer in self.layers
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()
