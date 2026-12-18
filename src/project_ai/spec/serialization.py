from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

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
    InputVariable,
    InputVariableRef,
    Negation,
    NetworkAssignment,
    NetworkOutputVariableRef,
    NeuroSymbolicProperty,
    NumericConstant,
    RealExpression,
)
from project_ai.spec.errors import PropertyValidationError


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _to_jsonable(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def property_to_dict(property: NeuroSymbolicProperty) -> dict[str, Any]:
    result = _to_jsonable(property)
    return cast(dict[str, Any], result)


def _real_to_tagged_dict(expression: RealExpression) -> dict[str, Any]:
    if isinstance(expression, NumericConstant):
        return {"kind": "numeric_constant", "value": expression.value}
    if isinstance(expression, InputVariableRef):
        return {
            "kind": "input_ref",
            "name": expression.name,
            "index": expression.index,
        }
    if isinstance(expression, NetworkOutputVariableRef):
        return {
            "kind": "output_ref",
            "name": expression.name,
            "index": expression.index,
        }
    if isinstance(expression, ArithmeticExpression):
        return {
            "kind": "arithmetic",
            "operator": expression.operator.value,
            "operands": [_real_to_tagged_dict(item) for item in expression.operands],
        }
    raise PropertyValidationError(
        f"unsupported real expression: {type(expression).__name__}"
    )


def _boolean_to_tagged_dict(expression: BooleanExpression) -> dict[str, Any]:
    if isinstance(expression, BooleanConstant):
        return {"kind": "boolean_constant", "value": expression.value}
    if isinstance(expression, Comparison):
        return {
            "kind": "comparison",
            "operator": expression.operator.value,
            "left": _real_to_tagged_dict(expression.left),
            "right": _real_to_tagged_dict(expression.right),
        }
    if isinstance(expression, BooleanOperation):
        return {
            "kind": "boolean_operation",
            "operator": expression.operator.value,
            "operands": [_boolean_to_tagged_dict(item) for item in expression.operands],
        }
    if isinstance(expression, Implication):
        return {
            "kind": "implication",
            "antecedent": _boolean_to_tagged_dict(expression.antecedent),
            "consequent": _boolean_to_tagged_dict(expression.consequent),
        }
    if isinstance(expression, Negation):
        return {
            "kind": "negation",
            "operand": _boolean_to_tagged_dict(expression.operand),
        }
    raise PropertyValidationError(
        f"unsupported boolean expression: {type(expression).__name__}"
    )


def property_to_json_dict(property: NeuroSymbolicProperty) -> dict[str, Any]:
    return {
        "kind": "property",
        "name": property.name,
        "inputs": [
            {"kind": "input_variable", "name": item.name, "size": item.size}
            for item in property.inputs
        ],
        "precondition": _boolean_to_tagged_dict(property.precondition),
        "assignments": [
            {
                "kind": "network_assignment",
                "result_name": item.result_name,
                "network_name": item.network_name,
                "input_name": item.input_name,
            }
            for item in property.assignments
        ],
        "postcondition": _boolean_to_tagged_dict(property.postcondition),
    }


def _fail(path: str, message: str) -> None:
    raise PropertyValidationError(f"{path}: {message}")


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    return cast(dict[str, Any], value)


def _check_keys(raw: Mapping[str, Any], expected: set[str], path: str) -> None:
    actual = set(raw)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details: list[str] = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unexpected {extra}")
        _fail(path, ", ".join(details))


def _string(raw: Any, path: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        _fail(path, "must be a non-empty string")
    return raw


def _number(raw: Any, path: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        _fail(path, "must be a number")
    result = float(raw)
    if result != result or result in (float("inf"), float("-inf")):
        _fail(path, "must be finite")
    return result


def _index(raw: Any, path: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        _fail(path, "must be a non-negative integer")
    return raw


def _enum(raw: Any, enum_type: type[Enum], path: str) -> Any:
    if not isinstance(raw, str):
        _fail(path, "must be a string")
    try:
        return enum_type(raw)
    except ValueError:
        _fail(path, f"unsupported value {raw!r}")
    raise AssertionError


def _parse_real(raw: Any, path: str) -> RealExpression:
    item = _object(raw, path)
    kind = _string(item.get("kind"), f"{path}.kind")
    if kind == "numeric_constant":
        _check_keys(item, {"kind", "value"}, path)
        return NumericConstant(_number(item["value"], f"{path}.value"))
    if kind == "input_ref":
        _check_keys(item, {"kind", "name", "index"}, path)
        return InputVariableRef(
            _string(item["name"], f"{path}.name"),
            _index(item["index"], f"{path}.index"),
        )
    if kind == "output_ref":
        _check_keys(item, {"kind", "name", "index"}, path)
        return NetworkOutputVariableRef(
            _string(item["name"], f"{path}.name"),
            _index(item["index"], f"{path}.index"),
        )
    if kind == "arithmetic":
        _check_keys(item, {"kind", "operator", "operands"}, path)
        raw_operands = item["operands"]
        if not isinstance(raw_operands, list):
            _fail(f"{path}.operands", "must be an array")
        operands = tuple(
            _parse_real(value, f"{path}.operands[{index}]")
            for index, value in enumerate(raw_operands)
        )
        return ArithmeticExpression(
            _enum(item["operator"], ArithmeticOperator, f"{path}.operator"),
            operands,
        )
    _fail(f"{path}.kind", f"unsupported real expression {kind!r}")
    raise AssertionError


def _parse_boolean(raw: Any, path: str) -> BooleanExpression:
    item = _object(raw, path)
    kind = _string(item.get("kind"), f"{path}.kind")
    if kind == "boolean_constant":
        _check_keys(item, {"kind", "value"}, path)
        value = item["value"]
        if not isinstance(value, bool):
            _fail(f"{path}.value", "must be a boolean")
        return BooleanConstant(value)
    if kind == "comparison":
        _check_keys(item, {"kind", "operator", "left", "right"}, path)
        return Comparison(
            _enum(item["operator"], ComparisonOperator, f"{path}.operator"),
            _parse_real(item["left"], f"{path}.left"),
            _parse_real(item["right"], f"{path}.right"),
        )
    if kind == "boolean_operation":
        _check_keys(item, {"kind", "operator", "operands"}, path)
        raw_operands = item["operands"]
        if not isinstance(raw_operands, list):
            _fail(f"{path}.operands", "must be an array")
        operands = tuple(
            _parse_boolean(value, f"{path}.operands[{index}]")
            for index, value in enumerate(raw_operands)
        )
        return BooleanOperation(
            _enum(item["operator"], BooleanOperator, f"{path}.operator"),
            operands,
        )
    if kind == "implication":
        _check_keys(item, {"kind", "antecedent", "consequent"}, path)
        return Implication(
            _parse_boolean(item["antecedent"], f"{path}.antecedent"),
            _parse_boolean(item["consequent"], f"{path}.consequent"),
        )
    if kind == "negation":
        _check_keys(item, {"kind", "operand"}, path)
        return Negation(_parse_boolean(item["operand"], f"{path}.operand"))
    _fail(f"{path}.kind", f"unsupported boolean expression {kind!r}")
    raise AssertionError


def property_from_json_dict(raw: Any) -> NeuroSymbolicProperty:
    item = _object(raw, "property")
    kind = _string(item.get("kind"), "property.kind")
    if kind != "property":
        _fail("property.kind", f"expected 'property', got {kind!r}")
    _check_keys(
        item,
        {"kind", "name", "inputs", "precondition", "assignments", "postcondition"},
        "property",
    )

    raw_inputs = item["inputs"]
    if not isinstance(raw_inputs, list):
        _fail("property.inputs", "must be an array")
    inputs: list[InputVariable] = []
    for index, value in enumerate(raw_inputs):
        path = f"property.inputs[{index}]"
        input_item = _object(value, path)
        input_kind = _string(input_item.get("kind"), f"{path}.kind")
        if input_kind != "input_variable":
            _fail(f"{path}.kind", f"unsupported input declaration {input_kind!r}")
        _check_keys(input_item, {"kind", "name", "size"}, path)
        size = input_item["size"]
        if isinstance(size, bool) or not isinstance(size, int):
            _fail(f"{path}.size", "must be an integer")
        inputs.append(InputVariable(_string(input_item["name"], f"{path}.name"), size))

    raw_assignments = item["assignments"]
    if not isinstance(raw_assignments, list):
        _fail("property.assignments", "must be an array")
    assignments: list[NetworkAssignment] = []
    for index, value in enumerate(raw_assignments):
        path = f"property.assignments[{index}]"
        assignment_item = _object(value, path)
        assignment_kind = _string(assignment_item.get("kind"), f"{path}.kind")
        if assignment_kind != "network_assignment":
            _fail(f"{path}.kind", f"unsupported assignment {assignment_kind!r}")
        _check_keys(
            assignment_item,
            {"kind", "result_name", "network_name", "input_name"},
            path,
        )
        assignments.append(
            NetworkAssignment(
                _string(assignment_item["result_name"], f"{path}.result_name"),
                _string(assignment_item["network_name"], f"{path}.network_name"),
                _string(assignment_item["input_name"], f"{path}.input_name"),
            )
        )

    return NeuroSymbolicProperty(
        name=_string(item["name"], "property.name"),
        inputs=tuple(inputs),
        precondition=_parse_boolean(item["precondition"], "property.precondition"),
        assignments=tuple(assignments),
        postcondition=_parse_boolean(item["postcondition"], "property.postcondition"),
    )


def load_property(path: str | Path) -> NeuroSymbolicProperty:
    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PropertyValidationError(
            f"cannot read property file {file_path}: {exc}"
        ) from exc
    return property_from_json_dict(raw)
