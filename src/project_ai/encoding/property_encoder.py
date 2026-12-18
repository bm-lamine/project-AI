from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from project_ai.encoding.encoder import NetworkEncoder
from project_ai.encoding.errors import PropertyEncodingError, UnsupportedExpressionError
from project_ai.encoding.network import EncodedNetwork
from project_ai.encoding.query import EncodedQuery
from project_ai.encoding.registry import VariableRegistry
from project_ai.encoding.symbolic import (
    SymbolicBooleanConstant,
    SymbolicBooleanExpression,
    SymbolicComparison,
    SymbolicComparisonOperator,
    SymbolicConjunction,
    SymbolicConstant,
    SymbolicDisjunction,
    SymbolicExpression,
    SymbolicImplication,
    SymbolicNegation,
    SymbolicScaled,
    SymbolicSum,
    SymbolicVariable,
    SymbolicVariableRef,
)
from project_ai.models import NeuralNetwork
from project_ai.spec.ast import (
    ArithmeticExpression,
    ArithmeticOperator,
    BooleanConstant,
    BooleanExpression,
    BooleanOperation,
    BooleanOperator,
    Comparison,
    ComparisonOperator,
    Implication,
    InputVariableRef,
    Negation,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
    RealExpression,
)
from project_ai.spec.validation import validate_property

_COMPARISON_MAP = {
    ComparisonOperator.EQ: SymbolicComparisonOperator.EQ,
    ComparisonOperator.NEQ: SymbolicComparisonOperator.NEQ,
    ComparisonOperator.LT: SymbolicComparisonOperator.LT,
    ComparisonOperator.LE: SymbolicComparisonOperator.LE,
    ComparisonOperator.GT: SymbolicComparisonOperator.GT,
    ComparisonOperator.GE: SymbolicComparisonOperator.GE,
}


@dataclass(frozen=True, slots=True)
class _EncodingEnvironment:
    input_variables: Mapping[str, tuple[SymbolicVariable, ...]]
    output_variables: Mapping[str, tuple[SymbolicVariable, ...]]


class PropertyEncoder:
    def encode(
        self,
        property: NeuroSymbolicProperty,
        networks: Mapping[str, NeuralNetwork],
    ) -> EncodedQuery:
        validated = validate_property(property, networks)
        registry = VariableRegistry()
        input_variables = {
            name: registry.input_vector(name, size)
            for name, size in validated.input_sizes.items()
        }

        network_encoder = NetworkEncoder(registry)
        encoded_networks: dict[str, EncodedNetwork] = {}
        for assignment in property.assignments:
            encoded_networks[assignment.result_name] = network_encoder.encode(
                networks[assignment.network_name],
                assignment.result_name,
                input_variables[assignment.input_name],
            )

        environment = _EncodingEnvironment(
            input_variables=input_variables,
            output_variables={
                name: encoded.output_variables
                for name, encoded in encoded_networks.items()
            },
        )
        precondition = self._encode_boolean(property.precondition, environment)
        postcondition = self._encode_boolean(property.postcondition, environment)
        assignment_constraints = tuple(
            constraint
            for encoded in encoded_networks.values()
            for constraint in encoded.constraints
        )
        violation = SymbolicConjunction(
            (
                precondition,
                SymbolicConjunction(assignment_constraints),
                SymbolicNegation(postcondition),
            )
        )

        return EncodedQuery(
            property_name=property.name,
            registry=registry,
            input_variables=dict(input_variables),
            encoded_networks=dict(encoded_networks),
            precondition=precondition,
            assignment_constraints=assignment_constraints,
            postcondition=postcondition,
            violation=violation,
        )

    def _encode_boolean(
        self,
        expression: BooleanExpression,
        environment: _EncodingEnvironment,
    ) -> SymbolicBooleanExpression:
        if isinstance(expression, BooleanConstant):
            return SymbolicBooleanConstant(expression.value)
        if isinstance(expression, Comparison):
            operator = _COMPARISON_MAP.get(expression.operator)
            if operator is None:
                raise UnsupportedExpressionError(
                    f"unsupported comparison operator: {expression.operator!r}"
                )
            return SymbolicComparison(
                operator,
                self._encode_real(expression.left, environment),
                self._encode_real(expression.right, environment),
            )
        if isinstance(expression, BooleanOperation):
            if expression.operator is BooleanOperator.AND:
                return SymbolicConjunction(
                    tuple(
                        self._encode_boolean(item, environment)
                        for item in expression.operands
                    )
                )
            if expression.operator is BooleanOperator.OR:
                return SymbolicDisjunction(
                    tuple(
                        self._encode_boolean(item, environment)
                        for item in expression.operands
                    )
                )
            raise UnsupportedExpressionError(
                f"unsupported boolean operator: {expression.operator!r}"
            )
        if isinstance(expression, Implication):
            return SymbolicImplication(
                self._encode_boolean(expression.antecedent, environment),
                self._encode_boolean(expression.consequent, environment),
            )
        if isinstance(expression, Negation):
            return SymbolicNegation(
                self._encode_boolean(expression.operand, environment)
            )
        raise UnsupportedExpressionError(
            f"unsupported boolean expression: {type(expression).__name__}"
        )

    def _encode_real(
        self,
        expression: RealExpression,
        environment: _EncodingEnvironment,
    ) -> SymbolicExpression:
        if isinstance(expression, NumericConstant):
            return SymbolicConstant(float(expression.value))
        if isinstance(expression, InputVariableRef):
            return self._variable_ref(
                environment.input_variables, expression.name, expression.index
            )
        if isinstance(expression, NetworkOutputVariableRef):
            return self._variable_ref(
                environment.output_variables, expression.name, expression.index
            )
        if isinstance(expression, ArithmeticExpression):
            return self._encode_arithmetic(expression, environment)
        raise UnsupportedExpressionError(
            f"unsupported real expression: {type(expression).__name__}"
        )

    def _encode_arithmetic(
        self,
        expression: ArithmeticExpression,
        environment: _EncodingEnvironment,
    ) -> SymbolicExpression:
        operator = expression.operator
        operands = expression.operands

        if operator is ArithmeticOperator.ADD:
            return SymbolicSum(
                tuple(self._encode_real(item, environment) for item in operands)
            )
        if operator is ArithmeticOperator.SUBTRACT:
            if len(operands) != 2:
                raise PropertyEncodingError("subtraction requires exactly two operands")
            return SymbolicSum(
                (
                    self._encode_real(operands[0], environment),
                    SymbolicScaled(-1.0, self._encode_real(operands[1], environment)),
                )
            )
        if operator is ArithmeticOperator.NEGATE:
            if len(operands) != 1:
                raise PropertyEncodingError("negation requires exactly one operand")
            return SymbolicScaled(-1.0, self._encode_real(operands[0], environment))
        if operator is ArithmeticOperator.MULTIPLY:
            return self._encode_multiplication(operands, environment)
        if operator is ArithmeticOperator.DIVIDE:
            if len(operands) != 2 or not isinstance(operands[1], NumericConstant):
                raise UnsupportedExpressionError(
                    "division requires a numeric constant denominator"
                )
            denominator = float(operands[1].value)
            if denominator == 0:
                raise PropertyEncodingError("division by zero")
            return SymbolicScaled(
                1.0 / denominator, self._encode_real(operands[0], environment)
            )
        raise UnsupportedExpressionError(
            f"unsupported arithmetic operator: {operator!r}"
        )

    def _encode_multiplication(
        self,
        operands: tuple[RealExpression, ...],
        environment: _EncodingEnvironment,
    ) -> SymbolicExpression:
        constants = [item for item in operands if isinstance(item, NumericConstant)]
        variables = [item for item in operands if not isinstance(item, NumericConstant)]
        if len(variables) > 1:
            raise UnsupportedExpressionError(
                "multiplication of non-constant expressions is not supported"
            )
        coefficient = math.prod(float(item.value) for item in constants)
        if not variables:
            return SymbolicConstant(coefficient)
        if coefficient == 0:
            return SymbolicConstant(0.0)
        return SymbolicScaled(coefficient, self._encode_real(variables[0], environment))

    @staticmethod
    def _variable_ref(
        variables: Mapping[str, tuple[SymbolicVariable, ...]],
        name: str,
        index: int,
    ) -> SymbolicVariableRef:
        vector = variables.get(name)
        if vector is None:
            raise PropertyEncodingError(
                f"undefined variable in encoding environment: {name!r}"
            )
        if index < 0 or index >= len(vector):
            raise PropertyEncodingError(
                f"variable {name!r} index {index} is outside size {len(vector)}"
            )
        return SymbolicVariableRef(vector[index])
