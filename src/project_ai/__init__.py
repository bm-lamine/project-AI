from project_ai.reporting.result import VerificationStatus

__all__ = ["VerificationStatus", "main"]


def main() -> int:
    from project_ai.cli import main as cli_main

    return cli_main()
