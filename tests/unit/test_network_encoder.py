from __future__ import annotations

import pytest
from project_ai.encoding import (
    DimensionMismatchError,
    EncodingError,
    NetworkEncoder,
    RegistryError,
    SymbolicConstant,
    SymbolicMax,
    SymbolicScaled,
    SymbolicSum,
    SymbolicVariable,
    SymbolicVariableRef,
    UnsupportedActivationError,
    UnsupportedLayerError,
    VariableRegistry,
    VariableRole,
    constraints_hold,
    encoded_output_values,
    evaluate_encoded_network,
)
from project_ai.models import Activation, DenseLayer, NeuralNetwork
from project_ai.spec import validate_property
from project_ai.spec.examples import agreement_property


def dense_network(name: str, input_size: int, output_size: int) -> NeuralNetwork:
    weights = tuple(
        tuple(
            1.0 if input_index == output_index else 0.0
            for input_index in range(input_size)
        )
        for output_index in range(output_size)
    )
    return NeuralNetwork(
        name,
        (DenseLayer(weights, (0.0,) * output_size, Activation.IDENTITY),),
    )


def test_dense_layer_encodes_weights_and_biases_in_output_orientation() -> None:
    network = NeuralNetwork(
        "dense",
        (
            DenseLayer(
                ((1.0, 2.0), (3.0, -1.0)),
                (0.5, -2.0),
                Activation.IDENTITY,
            ),
        ),
    )
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 2)
    encoded = NetworkEncoder(registry).encode(network, "y", inputs)

    assert encoded.constraints[0].right == SymbolicSum(
        (
            SymbolicScaled(1.0, SymbolicVariableRef(inputs[0])),
            SymbolicScaled(2.0, SymbolicVariableRef(inputs[1])),
            SymbolicConstant(0.5),
        )
    )
    assert encoded.constraints[2].right == SymbolicSum(
        (
            SymbolicScaled(3.0, SymbolicVariableRef(inputs[0])),
            SymbolicScaled(-1.0, SymbolicVariableRef(inputs[1])),
            SymbolicConstant(-2.0),
        )
    )

    numeric_input = (2.0, -0.5)
    values = evaluate_encoded_network(encoded, numeric_input)
    assert encoded_output_values(encoded, values) == pytest.approx(
        network.evaluate(numeric_input)
    )
    assert constraints_hold(encoded, values)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(-3.0, 0.0), (0.0, 0.0), (4.0, 4.0)],
)
def test_relu_encoding_is_exact_for_negative_zero_and_positive(
    value: float, expected: float
) -> None:
    network = NeuralNetwork(
        "relu",
        (DenseLayer(((1.0,),), (0.0,), Activation.RELU),),
    )
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 1)
    encoded = NetworkEncoder(registry).encode(network, "y", inputs)

    pre_variable = encoded.constraints[0].left.variable
    assert encoded.constraints[1].right == SymbolicMax(
        SymbolicVariableRef(pre_variable), SymbolicConstant(0.0)
    )

    values = evaluate_encoded_network(encoded, (value,))
    assert encoded_output_values(encoded, values) == pytest.approx((expected,))
    assert constraints_hold(encoded, values)


def test_multi_layer_network_matches_numeric_evaluation() -> None:
    network = NeuralNetwork(
        "multi",
        (
            DenseLayer(((1.0, -2.0), (-1.0, 0.5)), (0.25, -0.75), Activation.RELU),
            DenseLayer(((2.0, 3.0),), (-1.0,), Activation.IDENTITY),
        ),
    )
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 2)
    encoded = NetworkEncoder(registry).encode(network, "y", inputs)

    assert len(encoded.constraints) == 7
    for numeric_input in ((1.0, 2.0), (-1.0, 0.5), (0.0, 0.0)):
        values = evaluate_encoded_network(encoded, numeric_input)
        assert encoded_output_values(encoded, values) == pytest.approx(
            network.evaluate(numeric_input)
        )
        assert constraints_hold(encoded, values)

    invocation_variables = [
        key
        for key in registry.variables()
        if key.invocation == "y" and key.role is VariableRole.PRE_ACTIVATION
    ]
    assert len(invocation_variables) == 3


def test_multiple_invocations_can_share_inputs() -> None:
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 2)
    encoder = NetworkEncoder(registry)
    first = encoder.encode(dense_network("a", 2, 2), "y_a", inputs)
    second = encoder.encode(dense_network("b", 2, 2), "y_b", inputs)

    assert first.input_variables == second.input_variables == inputs
    assert first.output_variables != second.output_variables
    assert set(encoder.encoded_invocations) == {"y_a", "y_b"}


def test_multiple_invocations_can_use_independent_inputs() -> None:
    registry = VariableRegistry()
    first_inputs = registry.input_vector("x_a", 2)
    second_inputs = registry.input_vector("x_b", 2)
    encoder = NetworkEncoder(registry)
    first = encoder.encode(dense_network("a", 2, 2), "y_a", first_inputs)
    second = encoder.encode(dense_network("b", 2, 2), "y_b", second_inputs)

    assert first.input_variables != second.input_variables
    assert {variable.name for variable in first.input_variables}.isdisjoint(
        variable.name for variable in second.input_variables
    )


def test_property_assignments_map_to_invocations() -> None:
    networks = {
        "a": dense_network("a", 2, 2),
        "b": dense_network("b", 2, 2),
    }
    property = agreement_property("a", "b", 2, 2, 0.1)
    validated = validate_property(property, networks)
    registry = VariableRegistry()
    inputs = {
        name: registry.input_vector(name, size)
        for name, size in validated.input_sizes.items()
    }
    encoder = NetworkEncoder(registry)

    encoded = [
        encoder.encode(
            networks[assignment.network_name],
            assignment.result_name,
            inputs[assignment.input_name],
        )
        for assignment in validated.property.assignments
    ]

    assert [item.invocation_id for item in encoded] == ["y_left", "y_right"]
    assert encoded[0].input_variables == encoded[1].input_variables


def test_duplicate_invocation_id_rejected() -> None:
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 2)
    encoder = NetworkEncoder(registry)
    encoder.encode(dense_network("a", 2, 2), "y", inputs)

    with pytest.raises(EncodingError, match="duplicate invocation id"):
        encoder.encode(dense_network("b", 2, 2), "y", inputs)


def test_wrong_input_size_rejected() -> None:
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 2)

    with pytest.raises(DimensionMismatchError, match="expects 3 inputs"):
        NetworkEncoder(registry).encode(dense_network("a", 3, 2), "y", inputs)


def test_unregistered_input_variable_rejected() -> None:
    encoder = NetworkEncoder()

    with pytest.raises(RegistryError, match="unregistered input variable"):
        encoder.encode(dense_network("a", 1, 1), "y", (SymbolicVariable("rogue"),))


def test_unsupported_layer_rejected() -> None:
    class UnsupportedLayer:
        input_size = 1
        output_size = 1

    network = NeuralNetwork("bad", (UnsupportedLayer(),))
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 1)

    with pytest.raises(UnsupportedLayerError, match="not a supported DenseLayer"):
        NetworkEncoder(registry).encode(network, "y", inputs)


def test_unsupported_activation_rejected() -> None:
    layer = DenseLayer(((1.0,),), (0.0,), Activation.IDENTITY)
    object.__setattr__(layer, "activation", "sigmoid")
    network = NeuralNetwork("bad", (layer,))
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 1)

    with pytest.raises(UnsupportedActivationError, match="unsupported activation"):
        NetworkEncoder(registry).encode(network, "y", inputs)


def test_non_finite_weight_rejected() -> None:
    network = NeuralNetwork(
        "bad",
        (DenseLayer(((float("inf"),),), (0.0,), Activation.IDENTITY),),
    )
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 1)

    with pytest.raises(EncodingError, match="must be finite"):
        NetworkEncoder(registry).encode(network, "y", inputs)


def test_malformed_bias_count_rejected() -> None:
    network = NeuralNetwork(
        "bad",
        (DenseLayer(((1.0,), (2.0,)), (0.0,), Activation.IDENTITY),),
    )
    registry = VariableRegistry()
    inputs = registry.input_vector("x", 1)

    with pytest.raises(DimensionMismatchError, match="expected 2 biases"):
        NetworkEncoder(registry).encode(network, "y", inputs)
