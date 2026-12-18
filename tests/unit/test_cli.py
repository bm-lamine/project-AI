from __future__ import annotations

import json
from pathlib import Path

import pytest
from project_ai import VerificationStatus
from project_ai.cli import exit_code_for, main

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "examples" / "models" / "agreement.json"
VERIFIED = ROOT / "examples" / "properties" / "agreement_verified.json"
VIOLATED = ROOT / "examples" / "properties" / "nonnegative_violated.json"


def _verify_args(property_path: Path, *extra: str) -> list[str]:
    return [
        "verify",
        "--model",
        str(MODEL),
        "--property",
        str(property_path),
        *extra,
    ]


def test_cli_verified_summary(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(_verify_args(VERIFIED))

    output = capsys.readouterr().out
    assert code == 0
    assert "Status: VERIFIED" in output
    assert "Property: agreement_verified" in output


def test_cli_violated_summary(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(_verify_args(VIOLATED))

    output = capsys.readouterr().out
    assert code == 1
    assert "Status: COUNTEREXAMPLE" in output
    assert "Counterexample:" in output


def test_cli_json_output_is_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(_verify_args(VERIFIED, "--json"))

    output = capsys.readouterr().out.strip()
    parsed = json.loads(output)
    assert code == 0
    assert parsed["status"] == "VERIFIED"
    assert json.dumps(parsed, sort_keys=True, separators=(",", ":")) == output


def test_cli_invalid_input_is_exit_code_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_property = tmp_path / "bad.json"
    bad_property.write_text('{"kind": "mystery"}', encoding="utf-8")

    code = main(_verify_args(bad_property, "--json"))

    output = capsys.readouterr().out.strip()
    assert code == 2
    assert json.loads(output)["status"] == "ERROR"


def test_cli_rejects_nonpositive_timeout(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(_verify_args(VERIFIED, "--timeout-ms", "0"))

    assert code == 2
    assert "timeout" in capsys.readouterr().err.lower()


def test_exit_codes_distinguish_conclusive_and_inconclusive() -> None:
    assert exit_code_for(VerificationStatus.VERIFIED) == 0
    assert exit_code_for(VerificationStatus.COUNTEREXAMPLE) == 1
    for status in (
        VerificationStatus.UNKNOWN,
        VerificationStatus.TIMEOUT,
        VerificationStatus.ERROR,
    ):
        assert exit_code_for(status) == 2
