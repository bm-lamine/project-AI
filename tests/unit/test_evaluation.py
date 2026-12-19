from __future__ import annotations

import json
from pathlib import Path

from project_ai.evaluation import (
    benchmark_cases,
    chart_svgs,
    generate_charts,
    results_to_csv,
    run_benchmark_suite,
    save_results,
)


def test_benchmark_cases_have_expected_shape() -> None:
    cases = benchmark_cases()
    assert len(cases) == 6
    scales = {c.scale for c in cases}
    assert {"small", "medium", "larger"} <= scales
    assert {c.expected_status for c in cases} == {"VERIFIED", "COUNTEREXAMPLE"}
    assert any(c.family == "relu-safety" for c in cases)


def test_benchmark_suite_smoke_runs_and_reports() -> None:
    payload = run_benchmark_suite(timeout_ms=2000, repeat=1)
    summary = payload["summary"]
    assert summary["total"] == 6
    assert summary["passed"] == 6
    assert summary["unknown"] == 0
    assert summary["timeout"] == 0
    assert summary["error"] == 0
    for row in payload["results"]:
        assert row["actual_status"] == row["expected_status"]
        assert row["constraint_count"] > 0
        assert row["total_time_ms"] >= 0
        assert "peak_memory_kb" in row
    csv = results_to_csv(payload["results"])
    assert "case_id" in csv.splitlines()[0]
    json.dumps(payload)


def test_result_exports(tmp_path: Path) -> None:
    payload = {
        "metadata": {"python": "3.14"},
        "summary": {"total": 1, "passed": 1},
        "results": [
            {
                "case_id": "example",
                "total_time_ms_mean": 1.25,
                "solver_time_ms_mean": 0.5,
                "peak_memory_kb_max": 1024.0,
            }
        ],
        "runs": [],
    }
    paths = save_results(payload, tmp_path / "reports")
    assert Path(paths["json"]).read_text(encoding="utf-8").startswith("{")
    assert "case_id" in Path(paths["csv"]).read_text(encoding="utf-8")
    chart_paths = generate_charts(payload["results"], tmp_path / "charts")
    assert len(chart_paths) == 3
    for path in chart_paths.values():
        assert Path(path).read_text(encoding="utf-8").startswith("<svg")


def test_chart_svg_generation() -> None:
    payload = run_benchmark_suite(timeout_ms=2000, repeat=1)
    svgs = chart_svgs(payload["results"])
    assert len(svgs) == 3
    for svg in svgs.values():
        assert svg.startswith("<svg")
        assert "Total" in svg or "Solver" in svg or "Peak" in svg
