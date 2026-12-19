from __future__ import annotations

import csv
import io
import json
import platform
import statistics
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from project_ai.evaluation.benchmarks import BenchmarkCase, benchmark_cases
from project_ai.solver import Z3Backend
from project_ai.verification import verify


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    case_id: str
    family: str
    scale: str
    description: str
    expected_status: str
    actual_status: str
    solver_outcome: str | None
    passed: bool
    input_size: int
    output_size: int
    total_layers: int
    relu_neurons: int
    total_neurons: int
    constraint_count: int
    encoding_time_ms: float
    solver_time_ms: float | None
    total_time_ms: float
    peak_memory_kb: float
    message: str


def _count_case(case: BenchmarkCase) -> dict[str, int]:
    relu_neurons = 0
    total_neurons = 0
    total_layers = 0
    input_size = 0
    output_size = 0
    for net in case.networks.values():
        total_layers += len(net.layers)
        input_size = max(input_size, net.input_size)
        output_size = max(output_size, net.output_size)
        for layer in net.layers:
            total_neurons += layer.output_size
            if layer.activation.value == "relu":
                relu_neurons += layer.output_size
    return {
        "input_size": input_size,
        "output_size": output_size,
        "total_layers": total_layers,
        "relu_neurons": relu_neurons,
        "total_neurons": total_neurons,
    }


def _encode_constraints(case: BenchmarkCase) -> tuple[int, float]:
    from project_ai.encoding import PropertyEncoder

    t0 = time.perf_counter()
    query = PropertyEncoder().encode(case.property, case.networks)
    count = len(query.assignment_constraints) + 3
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return count, elapsed_ms


def run_case(case: BenchmarkCase, timeout_ms: int = 5000) -> BenchmarkResult:
    counts = _count_case(case)
    constraint_count = 0
    encoding_time_ms = 0.0
    try:
        constraint_count, encoding_time_ms = _encode_constraints(case)
    except Exception:
        constraint_count = 0
        encoding_time_ms = 0.0

    tracemalloc.start()
    t0 = time.perf_counter()
    report = verify(
        case.property, case.networks, solver=Z3Backend(), timeout_ms=timeout_ms
    )
    total_time_ms = (time.perf_counter() - t0) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    actual_status = report.status.value
    return BenchmarkResult(
        case_id=case.case_id,
        family=case.family,
        scale=case.scale,
        description=case.description,
        expected_status=case.expected_status,
        actual_status=actual_status,
        solver_outcome=report.solver_outcome,
        passed=actual_status == case.expected_status,
        input_size=counts["input_size"],
        output_size=counts["output_size"],
        total_layers=counts["total_layers"],
        relu_neurons=counts["relu_neurons"],
        total_neurons=counts["total_neurons"],
        constraint_count=constraint_count,
        encoding_time_ms=round(encoding_time_ms, 4),
        solver_time_ms=round(report.solver_time_ms, 4)
        if report.solver_time_ms is not None
        else None,
        total_time_ms=round(total_time_ms, 4),
        peak_memory_kb=round(peak / 1024.0, 2),
        message=report.message,
    )


def run_benchmark_suite(
    timeout_ms: int = 5000,
    repeat: int = 1,
    cases: list[BenchmarkCase] | tuple[BenchmarkCase, ...] | None = None,
) -> dict[str, Any]:
    selected = list(cases) if cases is not None else list(benchmark_cases())
    all_runs: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for case in selected:
        runs: list[BenchmarkResult] = []
        for _ in range(max(1, repeat)):
            runs.append(run_case(case, timeout_ms=timeout_ms))
        rep = runs[-1]
        summary = asdict(rep)
        summary["runs"] = len(runs)
        summary["encoding_time_ms_mean"] = round(
            statistics.mean(r.encoding_time_ms for r in runs), 4
        )
        summary["total_time_ms_mean"] = round(
            statistics.mean(r.total_time_ms for r in runs), 4
        )
        solver_times = [r.solver_time_ms for r in runs if r.solver_time_ms is not None]
        summary["solver_time_ms_mean"] = (
            round(statistics.mean(solver_times), 4) if solver_times else None
        )
        summary["peak_memory_kb_max"] = round(max(r.peak_memory_kb for r in runs), 2)
        summaries.append(summary)
        for r in runs:
            all_runs.append(asdict(r))

    counts = {
        "total": len(summaries),
        "passed": sum(1 for s in summaries if s["passed"]),
        "verified": sum(1 for s in summaries if s["actual_status"] == "VERIFIED"),
        "counterexample": sum(
            1 for s in summaries if s["actual_status"] == "COUNTEREXAMPLE"
        ),
        "unknown": sum(1 for s in summaries if s["actual_status"] == "UNKNOWN"),
        "timeout": sum(1 for s in summaries if s["actual_status"] == "TIMEOUT"),
        "error": sum(1 for s in summaries if s["actual_status"] == "ERROR"),
    }

    return {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "machine": platform.machine(),
            "timeout_ms": timeout_ms,
            "repeat": repeat,
            "methodology": (
                "Each case builds a fresh property encoding (solver-independent) to measure encoding time and "
                "constraint count, then runs end-to-end verification via project_ai.verification.verify with "
                "Z3Backend (which performs its own encoding internally). Encoding time = separate PropertyEncoder.encode "
                "pass; solver time = backend-reported Z3 check time; total time = wall-clock for the verify() call "
                "(encoding+solve+replay/report). Peak memory = Python tracemalloc peak during verify() (not process RSS)."
            ),
            "limitations": [
                "Small synthetic networks only; not representative of production-scale models.",
                "tracemalloc measures Python allocations, not total process/Z3 native memory.",
                "Wall-clock times vary with system load and thermal state.",
                "Results apply only to the supported dense linear/ReLU fragment and real-arithmetic Z3 semantics.",
                "UNKNOWN/TIMEOUT are inconclusive and excluded from correctness claims.",
            ],
        },
        "summary": counts,
        "results": summaries,
        "runs": all_runs,
    }


def results_to_csv(results: list[dict[str, Any]]) -> str:
    if not results:
        return ""
    fieldnames = list(results[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in results:
        writer.writerow(row)
    return buf.getvalue()


def save_results(payload: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "benchmark-results.json"
    csv_path = out / "benchmark-results.csv"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    csv_path.write_text(results_to_csv(payload.get("results", [])), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path)}
