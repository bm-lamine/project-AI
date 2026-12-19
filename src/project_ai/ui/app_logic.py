from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from project_ai.models import NeuralNetwork
from project_ai.models.loader import network_from_dict
from project_ai.reporting import VerificationReport, report_to_dict, report_to_json
from project_ai.spec import (
    NeuroSymbolicProperty,
    load_property,
    property_from_json_dict,
    property_to_json_dict,
)
from project_ai.verification import verify

MAX_UPLOAD_BYTES = 256 * 1024
ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_DIR = ROOT / "examples"


@dataclass(frozen=True, slots=True)
class ExampleCase:
    id: str
    title: str
    description: str
    expected: str
    model_path: Path
    property_path: Path
    explanation: str
    timeout_ms: int | None = None


EXAMPLES: tuple[ExampleCase, ...] = (
    ExampleCase(
        id="verified-agreement",
        title="Verified: network agreement",
        description="Two identical linear networks must agree on the same input.",
        expected="VERIFIED / UNSAT",
        model_path=EXAMPLES_DIR / "models" / "agreement.json",
        property_path=EXAMPLES_DIR / "properties" / "agreement_verified.json",
        explanation=(
            "The property states that y_nuv(x) - y_ref(x) <= 0 and y_ref(x) - y_nuv(x) <= 0. "
            "Because both bundled networks compute the same identity mapping, there is no input that "
            "satisfies the precondition and violates the postcondition. The solver returns UNSAT and the "
            "report is marked VERIFIED."
        ),
    ),
    ExampleCase(
        id="violated-nonnegative",
        title="Violated: nonnegative output",
        description="The identity network is required to always output a non-negative value.",
        expected="COUNTEREXAMPLE / SAT",
        model_path=EXAMPLES_DIR / "models" / "agreement.json",
        property_path=EXAMPLES_DIR / "properties" / "nonnegative_violated.json",
        explanation=(
            "The property requires y_nuv(x) >= 0 for all inputs. Z3 finds a satisfying assignment for the "
            "negated property, such as x = -1. The engine replays that input through the original network and "
            "confirms the postcondition fails, so the result is reported as a validated COUNTEREXAMPLE."
        ),
    ),
    ExampleCase(
        id="timeout-nonnegative",
        title="Timeout: nonnegative output",
        description="A deeper ReLU network with a deliberately short solver budget.",
        expected="TIMEOUT / TIMEOUT",
        model_path=EXAMPLES_DIR / "models" / "timeout_relu.json",
        property_path=EXAMPLES_DIR / "properties" / "timeout_nonnegative.json",
        explanation=(
            "The ReLU chain actually satisfies non-negativity on [-1,1], and it verifies with a longer timeout. "
            "The bundled example fixes the solver budget to 1 ms so Z3 reports TIMEOUT. This is inconclusive: "
            "a timeout is neither a proof nor a counterexample, and increasing the budget changes the result to "
            "VERIFIED."
        ),
        timeout_ms=1,
    ),
)


def get_example(example_id: str) -> ExampleCase:
    for example in EXAMPLES:
        if example.id == example_id:
            return example
    raise KeyError(f"unknown example: {example_id}")


def _read_json_bytes(data: bytes, label: str) -> Any:
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"{label} is too large ({len(data)} bytes); limit is {MAX_UPLOAD_BYTES} bytes"
        )
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {exc}") from exc


def load_networks_from_json(
    raw: Any, source: str = "model input"
) -> dict[str, NeuralNetwork]:
    raw_networks = (
        raw["networks"] if isinstance(raw, dict) and "networks" in raw else [raw]
    )
    if not isinstance(raw_networks, list) or not raw_networks:
        raise ValueError(
            f"{source} must contain one network object or a non-empty 'networks' array"
        )
    networks: dict[str, NeuralNetwork] = {}
    for item in raw_networks:
        network = network_from_dict(item)
        if network.name in networks:
            raise ValueError(f"duplicate network name: {network.name!r}")
        networks[network.name] = network
    return networks


def load_networks_from_bytes(
    data: bytes, source: str = "uploaded model"
) -> dict[str, NeuralNetwork]:
    return load_networks_from_json(_read_json_bytes(data, source), source)


def load_networks_from_path(path: Path) -> dict[str, NeuralNetwork]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return load_networks_from_json(raw, str(path.name))


def load_property_from_bytes(
    data: bytes, source: str = "uploaded property"
) -> NeuroSymbolicProperty:
    raw = _read_json_bytes(data, source)
    return property_from_json_dict(raw)


def load_property_from_path(path: Path) -> NeuroSymbolicProperty:
    return load_property(path)


def load_example(
    example_id: str,
) -> tuple[ExampleCase, dict[str, NeuralNetwork], NeuroSymbolicProperty]:
    example = get_example(example_id)
    return (
        example,
        load_networks_from_path(example.model_path),
        load_property_from_path(example.property_path),
    )


def summarize_network(network: NeuralNetwork) -> dict[str, Any]:
    return {
        "name": network.name,
        "input_size": network.input_size,
        "output_size": network.output_size,
        "layer_count": len(network.layers),
        "layers": [
            {
                "index": index,
                "kind": "Dense",
                "input_size": layer.input_size,
                "output_size": layer.output_size,
                "activation": layer.activation.value,
            }
            for index, layer in enumerate(network.layers)
        ],
        "fingerprint": network.fingerprint(),
    }


def summarize_property(property: NeuroSymbolicProperty) -> dict[str, Any]:
    return {
        "name": property.name,
        "inputs": [{"name": item.name, "size": item.size} for item in property.inputs],
        "assignments": [
            {
                "result_name": item.result_name,
                "network_name": item.network_name,
                "input_name": item.input_name,
            }
            for item in property.assignments
        ],
        "precondition": property_to_json_dict(property)["precondition"],
        "postcondition": property_to_json_dict(property)["postcondition"],
    }


def run_verification(
    networks: dict[str, NeuralNetwork],
    property: NeuroSymbolicProperty,
    timeout_ms: int | None = None,
) -> VerificationReport:
    return verify(property, networks, timeout_ms=timeout_ms)


def report_payload(report: VerificationReport) -> dict[str, Any]:
    return report_to_dict(report)


def report_download(report: VerificationReport) -> tuple[str, bytes, str]:
    name = f"{report.property_name or 'verification'}-report.json"
    return name, report_to_json(report).encode("utf-8"), "application/json"


def status_label_from_payload(report_data: dict[str, Any]) -> str:
    return f"{report_data.get('status', 'ERROR')} ({report_data.get('solver_outcome') or 'N/A'})"


def status_label(report: VerificationReport) -> str:
    return status_label_from_payload(report_to_dict(report))


def replay_status_from_payload(report_data: dict[str, Any]) -> str:
    validation = report_data.get("details", {}).get("counterexample_validation")
    if not isinstance(validation, dict):
        if report_data.get("status") == "COUNTEREXAMPLE":
            return "No replay validation recorded"
        return "Not applicable"
    if validation.get("violation_reproduced") is True:
        return "Replay confirmed violation"
    return "Replay did not confirm violation"


def replay_status(report: VerificationReport) -> str:
    return replay_status_from_payload(report_to_dict(report))
