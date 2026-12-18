from __future__ import annotations

import pytest
from project_ai import VerificationStatus
from project_ai.reporting import VerificationReport


def test_only_sat_or_unsat_are_conclusive() -> None:
    for status in (VerificationStatus.VERIFIED, VerificationStatus.COUNTEREXAMPLE):
        report = VerificationReport("property", status, "done")
        assert report.is_conclusive

    for status in (
        VerificationStatus.UNKNOWN,
        VerificationStatus.TIMEOUT,
        VerificationStatus.ERROR,
    ):
        report = VerificationReport("property", status, "inconclusive")
        assert not report.is_conclusive


def test_status_values_are_stable() -> None:
    assert {status.value for status in VerificationStatus} == {
        "VERIFIED",
        "COUNTEREXAMPLE",
        "UNKNOWN",
        "TIMEOUT",
        "ERROR",
    }


@pytest.mark.parametrize("status", list(VerificationStatus))
def test_report_keeps_status(status: VerificationStatus) -> None:
    report = VerificationReport("property", status, "message")
    assert report.status is status
