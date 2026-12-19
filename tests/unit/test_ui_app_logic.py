from __future__ import annotations

import json

import pytest
from project_ai import VerificationStatus
from project_ai.reporting import report_to_dict
from project_ai.ui.app_logic import (
    MAX_UPLOAD_BYTES,
    load_example,
    load_networks_from_bytes,
    load_property_from_bytes,
    replay_status,
    report_download,
    run_verification,
    summarize_network,
    summarize_property,
)


def test_bundled_verified_example_runs() -> None:
    example, networks, property_obj = load_example("verified-agreement")
    report = run_verification(networks, property_obj, timeout_ms=2000)

    assert example.expected.startswith("VERIFIED")
    assert report.status is VerificationStatus.VERIFIED
    assert report.solver_outcome == "UNSAT"
    assert report.counterexample is None
    assert replay_status(report) == "Not applicable"


def test_bundled_violated_example_runs_with_replay() -> None:
    example, networks, property_obj = load_example("violated-nonnegative")
    report = run_verification(networks, property_obj, timeout_ms=2000)

    assert example.expected.startswith("COUNTEREXAMPLE")
    assert report.status is VerificationStatus.COUNTEREXAMPLE
    assert report.solver_outcome == "SAT"
    assert report.counterexample is not None
    assert "x" in report.counterexample["inputs"]
    assert replay_status(report) == "Replay confirmed violation"


def test_bundled_timeout_example_is_inconclusive() -> None:
    example, networks, property_obj = load_example("timeout-nonnegative")
    assert example.timeout_ms == 1
    assert example.expected.startswith("TIMEOUT")

    statuses = [
        run_verification(networks, property_obj, timeout_ms=example.timeout_ms).status
        for _ in range(5)
    ]

    assert all(status is VerificationStatus.TIMEOUT for status in statuses)


def test_upload_loaders_accept_valid_json() -> None:
    _, networks, property_obj = load_example("verified-agreement")
    model_bytes = json.dumps(
        {
            "networks": [
                {
                    "name": n.name,
                    "layers": [
                        {
                            "weights": [list(row) for row in layer.weights],
                            "biases": list(layer.biases),
                            "activation": "linear"
                            if layer.activation.value in {"linear", "identity"}
                            else layer.activation.value,
                        }
                        for layer in n.layers
                    ],
                }
                for n in networks.values()
            ]
        }
    ).encode("utf-8")
    prop_bytes = json.dumps(
        {
            "kind": "property",
            "name": property_obj.name,
            "inputs": [
                {"kind": "input_variable", "name": i.name, "size": i.size}
                for i in property_obj.inputs
            ],
            "precondition": {"kind": "boolean_constant", "value": True},
            "assignments": [
                {
                    "kind": "network_assignment",
                    "result_name": a.result_name,
                    "network_name": a.network_name,
                    "input_name": a.input_name,
                }
                for a in property_obj.assignments
            ],
            "postcondition": {
                "kind": "boolean_operation",
                "operator": "and",
                "operands": [
                    {
                        "kind": "comparison",
                        "operator": "le",
                        "left": {
                            "kind": "arithmetic",
                            "operator": "subtract",
                            "operands": [
                                {"kind": "output_ref", "name": "y_nuv", "index": 0},
                                {"kind": "output_ref", "name": "y_ref", "index": 0},
                            ],
                        },
                        "right": {"kind": "numeric_constant", "value": 0.0},
                    },
                    {
                        "kind": "comparison",
                        "operator": "le",
                        "left": {
                            "kind": "arithmetic",
                            "operator": "subtract",
                            "operands": [
                                {"kind": "output_ref", "name": "y_ref", "index": 0},
                                {"kind": "output_ref", "name": "y_nuv", "index": 0},
                            ],
                        },
                        "right": {"kind": "numeric_constant", "value": 0.0},
                    },
                ],
            },
        }
    ).encode("utf-8")

    loaded_networks = load_networks_from_bytes(model_bytes)
    loaded_property = load_property_from_bytes(prop_bytes)

    assert set(loaded_networks) == {"nuv", "reference"}
    assert loaded_property.name == "agreement_verified"


def test_upload_rejects_invalid_json() -> None:
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        load_networks_from_bytes(b"{")
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        load_property_from_bytes(b"nope")


def test_upload_rejects_oversized_file() -> None:
    payload = b"{" + b" " * MAX_UPLOAD_BYTES + b"}"
    with pytest.raises(ValueError, match="too large"):
        load_networks_from_bytes(payload)


def test_report_download_is_deterministic_json() -> None:
    _, networks, property_obj = load_example("verified-agreement")
    report = run_verification(networks, property_obj, timeout_ms=2000)

    name, data, mime = report_download(report)
    payload = json.loads(data.decode("utf-8"))

    assert name == "agreement_verified-report.json"
    assert mime == "application/json"
    assert payload == report_to_dict(report)
    assert data == json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def test_summaries_expose_architecture_and_property() -> None:
    _, networks, property_obj = load_example("verified-agreement")
    network_summary = summarize_network(next(iter(networks.values())))
    property_summary = summarize_property(property_obj)

    assert network_summary["layers"][0]["kind"] == "Dense"
    assert network_summary["layers"][0]["activation"] in {"linear", "identity"}
    assert property_summary["inputs"] == [{"name": "x", "size": 1}]
    assert property_summary["assignments"][0]["network_name"] == "nuv"
