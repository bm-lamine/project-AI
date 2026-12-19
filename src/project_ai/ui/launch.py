from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    try:
        from streamlit.web import cli as stcli
    except Exception as exc:  # pragma: no cover
        print(f"Streamlit is required: {exc}", file=sys.stderr)
        return 2

    app_path = Path(__file__).with_name("streamlit_app.py")
    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]
    stcli.main()
    return 0
