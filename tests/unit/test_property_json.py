from __future__ import annotations

import json
from pathlib import Path

import pytest
from project_ai.spec import (
    PropertyValidationError,
    load_property,
    property_from_json_dict,
    property_to_json_dict,
)
from project_ai.spec.examples import agreement_property


def test_tagged_property_json_round_trips() -> None:
    property = agreement_property("a", "b", 2, 2, 0.1)

    decoded = property_from_json_dict(property_to_json_dict(property))

    assert decoded == property


def test_load_property_from_file(tmp_path: Path) -> None:
    path = tmp_path / "property.json"
    property = agreement_property("a", "b", 1, 1, 0.0)
    path.write_text(json.dumps(property_to_json_dict(property)), encoding="utf-8")

    assert load_property(path) == property


def test_property_json_rejects_unknown_kind() -> None:
    data = property_to_json_dict(agreement_property("a", "b", 1, 1, 0.0))
    data["precondition"]["kind"] = "mystery"

    with pytest.raises(PropertyValidationError, match="unsupported boolean expression"):
        property_from_json_dict(data)


def test_property_json_rejects_unknown_operator() -> None:
    data = property_to_json_dict(agreement_property("a", "b", 1, 1, 0.0))
    data["postcondition"]["operands"][0]["operator"] = "mystery"

    with pytest.raises(PropertyValidationError, match="unsupported value"):
        property_from_json_dict(data)


def test_property_json_rejects_extra_fields() -> None:
    data = property_to_json_dict(agreement_property("a", "b", 1, 1, 0.0))
    data["assignments"][0]["extra"] = 1

    with pytest.raises(PropertyValidationError, match="unexpected"):
        property_from_json_dict(data)
