from __future__ import annotations

import math
from collections.abc import Mapping

from project_ai.encoding.errors import (
    DimensionMismatchError,
    EncodingError,
    UnsupportedActivationError,
    UnsupportedLayerError,
)
from project_ai.encoding.network import EncodedNetwork
from project_ai.encoding.registry import VariableRegistry
from project_ai.encoding.symbolic import (
    SymbolicConstant,
    SymbolicEquality,
    SymbolicExpression,
    SymbolicMax,
    SymbolicScaled,
    SymbolicSum,
    SymbolicVariable,
    SymbolicVariableRef,
    VariableRole,
)
from project_ai.models import Activation, DenseLayer, NeuralNetwork


class NetworkEncoder:
    def __init__(self, registry: VariableRegistry | None = None) -> None:
        self.registry = registry if registry is not None else VariableRegistry()
        self._encoded: dict[str, EncodedNetwork] = {}

    def encode(
        self,
        network: NeuralNetwork,
        invocation_id: str,
        input_variables: tuple[SymbolicVariable, ...],
    ) -> EncodedNetwork:
        if not isinstance(invocation_id, str) or not invocation_id.strip():
            raise EncodingError("invocation id must be a non-empty string")
        if invocation_id in self._encoded:
            raise EncodingError(f"duplicate invocation id: {invocation_id!r}")
        if not isinstance(network, NeuralNetwork):
            raise EncodingError("network must be a NeuralNetwork")
        self.registry.require_input_vector(input_variables)
        if len(input_variables) != network.input_size:
            raise DimensionMismatchError(
                f"network {network.name!r} expects {network.input_size} inputs, "
                f"got {len(input_variables)}"
            )

        current: tuple[SymbolicExpression, ...] = tuple(
            SymbolicVariableRef(variable) for variable in input_variables
        )
        constraints: list[SymbolicEquality] = []

        for layer_index, layer in enumerate(network.layers):
            if not isinstance(layer, DenseLayer):
                raise UnsupportedLayerError(
                    f"layer {layer_index} is not a supported DenseLayer"
                )
            if layer.activation not in (Activation.IDENTITY, Activation.RELU):
                raise UnsupportedActivationError(
                    f"layer {layer_index}: unsupported activation {layer.activation!r}"
                )
            if layer.input_size != len(current):
                raise DimensionMismatchError(
                    f"layer {layer_index} expects {layer.input_size} inputs, "
                    f"got {len(current)}"
                )
            if len(layer.biases) != layer.output_size:
                raise DimensionMismatchError(
                    f"layer {layer_index}: expected {layer.output_size} biases, "
                    f"got {len(layer.biases)}"
                )
            self._validate_layer_values(layer, layer_index)

            next_layer: list[SymbolicExpression] = []
            for neuron_index in range(layer.output_size):
                row = layer.weights[neuron_index]
                if len(row) != layer.input_size:
                    raise DimensionMismatchError(
                        f"layer {layer_index} row {neuron_index} has {len(row)} weights, "
                        f"expected {layer.input_size}"
                    )
                terms = tuple(
                    SymbolicScaled(float(weight), expression)
                    for weight, expression in zip(row, current, strict=True)
                ) + (SymbolicConstant(float(layer.biases[neuron_index])),)

                pre_variable = self.registry.allocate(
                    invocation_id,
                    VariableRole.PRE_ACTIVATION,
                    layer_index,
                    neuron_index,
                )
                constraints.append(
                    SymbolicEquality(
                        SymbolicVariableRef(pre_variable), SymbolicSum(terms)
                    )
                )

                pre_expression = SymbolicVariableRef(pre_variable)
                if layer.activation is Activation.RELU:
                    activation_expression: SymbolicExpression = SymbolicMax(
                        pre_expression, SymbolicConstant(0.0)
                    )
                elif layer.activation is Activation.IDENTITY:
                    activation_expression = pre_expression
                else:
                    raise UnsupportedActivationError(
                        f"layer {layer_index}: unsupported activation {layer.activation!r}"
                    )

                activation_variable = self.registry.allocate(
                    invocation_id,
                    VariableRole.ACTIVATION,
                    layer_index,
                    neuron_index,
                )
                constraints.append(
                    SymbolicEquality(
                        SymbolicVariableRef(activation_variable), activation_expression
                    )
                )
                next_layer.append(SymbolicVariableRef(activation_variable))

            current = tuple(next_layer)

        output_variables = tuple(
            self.registry.allocate(
                invocation_id,
                VariableRole.OUTPUT,
                len(network.layers) - 1,
                index,
            )
            for index in range(network.output_size)
        )
        for output_variable, activation_expression in zip(
            output_variables, current, strict=True
        ):
            constraints.append(
                SymbolicEquality(
                    SymbolicVariableRef(output_variable), activation_expression
                )
            )

        encoded = EncodedNetwork(
            invocation_id=invocation_id,
            network=network,
            input_variables=tuple(input_variables),
            output_variables=output_variables,
            constraints=tuple(constraints),
        )
        self._encoded[invocation_id] = encoded
        return encoded

    @staticmethod
    def _validate_layer_values(layer: DenseLayer, layer_index: int) -> None:
        for row_index, row in enumerate(layer.weights):
            for column_index, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EncodingError(
                        f"layer {layer_index} weight [{row_index}][{column_index}] "
                        "must be numeric"
                    )
                if not math.isfinite(float(value)):
                    raise EncodingError(
                        f"layer {layer_index} weight [{row_index}][{column_index}] "
                        "must be finite"
                    )
        for bias_index, value in enumerate(layer.biases):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EncodingError(
                    f"layer {layer_index} bias [{bias_index}] must be numeric"
                )
            if not math.isfinite(float(value)):
                raise EncodingError(
                    f"layer {layer_index} bias [{bias_index}] must be finite"
                )

    @property
    def encoded_invocations(self) -> Mapping[str, EncodedNetwork]:
        return dict(self._encoded)
