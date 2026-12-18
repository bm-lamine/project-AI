from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from project_ai.reporting.result import VerificationReport, VerificationStatus
from project_ai.reporting.serialization import report_to_json
from project_ai.verification import verify_files


def exit_code_for(status: VerificationStatus) -> int:
    if status is VerificationStatus.VERIFIED:
        return 0
    if status is VerificationStatus.COUNTEREXAMPLE:
        return 1
    return 2


def format_report(report: VerificationReport) -> str:
    lines = [
        f"Status: {report.status.value}",
        f"Property: {report.property_name}",
        f"Message: {report.message}",
    ]
    if report.solver_name is not None or report.solver_outcome is not None:
        solver = report.solver_name or "unknown"
        outcome = report.solver_outcome or "UNKNOWN"
        lines.append(f"Solver: {solver} ({outcome})")
    if report.solver_time_ms is not None or report.total_time_ms is not None:
        solver_time = (
            "n/a" if report.solver_time_ms is None else f"{report.solver_time_ms:.3f}"
        )
        total_time = (
            "n/a" if report.total_time_ms is None else f"{report.total_time_ms:.3f}"
        )
        lines.append(f"Time: solver={solver_time} ms, total={total_time} ms")
    if report.model_ids:
        lines.append("Models:")
        lines.extend(
            f"  {name}: {fingerprint}" for name, fingerprint in report.model_ids.items()
        )
    if report.solver_diagnostics:
        lines.append(f"Diagnostics: {report.solver_diagnostics}")
    if report.counterexample is not None:
        lines.append("Counterexample:")
        inputs = report.counterexample.get("inputs", {})
        for name, values in inputs.items():
            lines.append(f"  {name} = {values}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="project-ai")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser(
        "verify", help="verify a property against networks"
    )
    verify_parser.add_argument(
        "-m",
        "--model",
        action="append",
        required=True,
        help="model JSON file; repeat for multiple networks",
    )
    verify_parser.add_argument(
        "-p",
        "--property",
        required=True,
        help="property JSON file",
    )
    verify_parser.add_argument(
        "--timeout-ms",
        type=int,
        default=None,
        help="solver timeout in milliseconds",
    )
    verify_parser.add_argument(
        "--json",
        action="store_true",
        help="emit a deterministic JSON report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify":
        if args.timeout_ms is not None and args.timeout_ms <= 0:
            print("--timeout-ms must be positive", file=sys.stderr)
            return 2
        report = verify_files(args.model, args.property, timeout_ms=args.timeout_ms)
        print(report_to_json(report) if args.json else format_report(report))
        return exit_code_for(report.status)
    parser.print_help()
    return 2
