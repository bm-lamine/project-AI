from __future__ import annotations

import json
import platform
import sys

import pandas as pd
import streamlit as st

from project_ai.evaluation import chart_svgs, results_to_csv, run_benchmark_suite
from project_ai.ui.app_logic import (
    EXAMPLES,
    MAX_UPLOAD_BYTES,
    load_example,
    load_networks_from_bytes,
    load_property_from_bytes,
    report_download,
    report_payload,
    run_verification,
    summarize_network,
    summarize_property,
)

st.set_page_config(page_title="Neuro-Symbolic Verifier", page_icon="NSV", layout="wide")


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f6f8fb; color: #1f2a37; }
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
        [data-testid="stSidebar"] { background: #eef2f7; border-right: 1px solid #d8e1ea; }
        .hero {
            background: linear-gradient(135deg, #17324d 0%, #2b5876 100%);
            color: #f8fafc; padding: 1.25rem 1.4rem; border-radius: 12px; margin-bottom: 1rem;
        }
        .hero h1 { margin: 0; font-size: 1.9rem; color: #f8fafc; }
        .hero p { margin: .45rem 0 0 0; color: #dbe7f3; font-size: 0.98rem; }
        .panel {
            background: #ffffff; border: 1px solid #dbe5ee; border-radius: 10px;
            padding: 1rem 1rem; margin-bottom: 0.9rem;
        }
        .muted { color: #5b6b7c; font-size: 0.94rem; }
        .status-pill {
            display: inline-block; padding: .35rem .75rem; border-radius: 999px;
            font-weight: 700; font-size: .9rem; letter-spacing: .02em;
        }
        .ok { background: #e7f5ec; color: #166534; border: 1px solid #b7dfc6; }
        .bad { background: #fdebec; color: #9f1239; border: 1px solid #f3c7cd; }
        .warn { background: #fff7e6; color: #92400e; border: 1px solid #f1d9a8; }
        .small-label { color: #5b6b7c; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _status_class(status: str) -> str:
    if status == "VERIFIED":
        return "ok"
    if status == "COUNTEREXAMPLE":
        return "bad"
    return "warn"


def _show_json(label: str, payload: object) -> None:
    st.code(json.dumps(payload, indent=2, ensure_ascii=False), language="json")


def _example_by_id(example_id: str):
    for example in EXAMPLES:
        if example.id == example_id:
            return example
    return EXAMPLES[0]


def dashboard_page() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Neuro-Symbolic Verifier</h1>
          <p>Research-inspired verification for small neural networks using NESAL-style properties,
          symbolic encoding, and Z3. Built for local, offline demonstration on modest hardware.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Supported layers", "Dense")
    c2.metric("Activations", "linear, relu")
    c3.metric("Solver", "Z3")
    c4.metric("Modes", "SAT/UNSAT/UNKNOWN")

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Verification workflow")
        st.markdown(
            """
            1. **Load models**: deterministic JSON networks (NUV and optional specification/reference networks).  
            2. **Load property**: typed NESAL-like property with precondition, network assignments, and postcondition.  
            3. **Encode**: network semantics and the negated property become solver constraints.  
            4. **Solve**: Z3 searches for a violation (`phi_pre AND phi_assign AND NOT phi_post`).  
            5. **Replay**: any SAT counterexample is executed against the original models before it is reported.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Supported fragment")
        st.markdown(
            """
            - Fully connected dense layers with finite real weights and biases.
            - Activations: `linear` (identity) and `relu` (`max(0, z)`).
            - Real-valued scalar comparisons and linear arithmetic.
            - Boolean structure: and, or, implication, negation.
            - Finite, fixed input/output dimensions declared in the property.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("What the result means")
        st.markdown(
            """
            <p><span class="status-pill ok">VERIFIED / UNSAT</span> No violating input exists in the encoded fragment.</p>
            <p><span class="status-pill bad">COUNTEREXAMPLE / SAT</span> A violation was found and replay-validated.</p>
            <p><span class="status-pill warn">UNKNOWN / TIMEOUT / ERROR</span> Inconclusive. Never treated as proof.</p>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="muted">Results apply to the encoded supported fragment and documented numeric semantics, not to unsupported architectures or real-world deployment.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Bundled demonstrations")
    for example in EXAMPLES:
        st.markdown(f"**{example.title}** — {example.description}  ")
        st.caption(f"Expected: {example.expected}")
    st.markdown("</div>", unsafe_allow_html=True)


def _load_inputs(source_mode: str, example_id: str):
    if source_mode == "Bundled example":
        example, networks, property_obj = load_example(example_id)
        return example, networks, property_obj, None

    st.info(
        f"Upload JSON files (max {MAX_UPLOAD_BYTES // 1024} KB each). The model file may contain one network or a `networks` array."
    )
    model_file = st.file_uploader("Model JSON", type=["json"], key="model_upload")
    property_file = st.file_uploader(
        "Property JSON", type=["json"], key="property_upload"
    )
    if model_file is None or property_file is None:
        return (
            None,
            None,
            None,
            "Upload both a model JSON file and a property JSON file to run verification.",
        )
    try:
        networks = load_networks_from_bytes(
            model_file.getvalue(), source=model_file.name
        )
        property_obj = load_property_from_bytes(
            property_file.getvalue(), source=property_file.name
        )
        return None, networks, property_obj, None
    except Exception as exc:
        return None, None, None, f"Input error: {exc}"


def workspace_page() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Verification Workspace</h1>
          <p>Select a bundled example or upload JSON files, inspect the model/property, and run the verifier.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    controls, main = st.columns([0.95, 2.05])
    with controls:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Inputs")
        source_mode = st.radio("Source", ["Bundled example", "Upload JSON"], index=0)
        example_id = EXAMPLES[0].id
        if source_mode == "Bundled example":
            example_id = st.selectbox(
                "Example",
                options=[e.id for e in EXAMPLES],
                format_func=lambda eid: _example_by_id(eid).title,
            )
        timeout_ms = st.number_input(
            "Timeout (ms)", min_value=0, max_value=60000, value=2000, step=100
        )
        timeout_value = int(timeout_ms) if timeout_ms > 0 else None
        run_clicked = st.button("Run verification", type="primary", width="stretch")
        st.caption("Runs locally using the existing Python engine and Z3 backend.")
        st.caption("Bundled examples with a fixed timeout override this value.")
        st.markdown("</div>", unsafe_allow_html=True)

    with main:
        example, networks, property_obj, input_error = _load_inputs(
            source_mode, example_id
        )

        if input_error:
            st.warning(input_error)

        effective_timeout_ms = timeout_value
        if networks and property_obj:
            if example:
                effective_timeout_ms = (
                    example.timeout_ms
                    if example.timeout_ms is not None
                    else timeout_value
                )
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.subheader(example.title)
                st.write(example.description)
                st.caption(f"Expected result: {example.expected}")
                if example.timeout_ms is not None:
                    st.caption(f"Fixed demo timeout: {example.timeout_ms} ms")
                st.markdown("</div>", unsafe_allow_html=True)

            info_a, info_b = st.columns(2)
            with info_a:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.subheader("Model architecture")
                for network in networks.values():
                    summary = summarize_network(network)
                    st.markdown(
                        f"**{summary['name']}** — in:{summary['input_size']} out:{summary['output_size']} layers:{summary['layer_count']}"
                    )
                    st.dataframe(
                        pd.DataFrame(summary["layers"]),
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption(f"Fingerprint: {summary['fingerprint']}")
                st.markdown("</div>", unsafe_allow_html=True)

            with info_b:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.subheader("Property summary")
                p = summarize_property(property_obj)
                st.markdown(f"**{p['name']}**")
                st.markdown("**Inputs**")
                st.dataframe(
                    pd.DataFrame(p["inputs"]), width="stretch", hide_index=True
                )
                st.markdown("**Assignments**")
                st.dataframe(
                    pd.DataFrame(p["assignments"]), width="stretch", hide_index=True
                )
                with st.expander("Precondition / Postcondition (JSON)"):
                    st.markdown("Precondition")
                    _show_json("precondition", p["precondition"])
                    st.markdown("Postcondition")
                    _show_json("postcondition", p["postcondition"])
                st.markdown("</div>", unsafe_allow_html=True)

            if run_clicked:
                with st.spinner("Running verification..."):
                    try:
                        report = run_verification(
                            networks, property_obj, timeout_ms=effective_timeout_ms
                        )
                    except Exception as exc:
                        st.error(f"Verification failed: {exc}")
                        return

                payload = report_payload(report)
                st.session_state["last_report"] = payload
                st.session_state["last_report_name"] = report_download(report)[0]
                st.session_state["last_example_explanation"] = (
                    example.explanation if example else None
                )

            report_data = st.session_state.get("last_report")
            if report_data:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.subheader("Result")
                status = report_data.get("status", "ERROR")
                pill_class = _status_class(status)
                st.markdown(
                    f'<span class="status-pill {pill_class}">{status_label_from_payload(report_data)}</span>',
                    unsafe_allow_html=True,
                )
                st.write(report_data.get("message", ""))

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Status", status)
                m2.metric(
                    "Solver outcome", str(report_data.get("solver_outcome") or "N/A")
                )
                m3.metric(
                    "Solver time (ms)", _fmt_ms(report_data.get("solver_time_ms"))
                )
                m4.metric("Total time (ms)", _fmt_ms(report_data.get("total_time_ms")))

                detail_left, detail_right = st.columns(2)
                with detail_left:
                    st.markdown("**Diagnostics**")
                    st.write(
                        report_data.get("solver_diagnostics")
                        or "No solver diagnostics."
                    )
                    st.markdown("**Replay status**")
                    st.write(replay_status_from_payload(report_data))
                with detail_right:
                    st.markdown("**What this means**")
                    st.write(result_explanation(status))

                counterexample = report_data.get("counterexample")
                if isinstance(counterexample, dict):
                    st.markdown("**Counterexample input values**")
                    inputs = counterexample.get("inputs", {})
                    rows = []
                    for name, values in inputs.items():
                        for idx, value in enumerate(values):
                            rows.append({"input": name, "index": idx, "value": value})
                    if rows:
                        st.dataframe(
                            pd.DataFrame(rows), width="stretch", hide_index=True
                        )
                    validation = report_data.get("details", {}).get(
                        "counterexample_validation", {}
                    )
                    if validation:
                        st.caption(
                            f"Replay validation: precondition={validation.get('precondition')} "
                            f"postcondition={validation.get('postcondition')} "
                            f"violation_reproduced={validation.get('violation_reproduced')}"
                        )

                explanation = st.session_state.get("last_example_explanation")
                if explanation:
                    with st.expander("Presentation explanation"):
                        st.write(explanation)

                report_name = st.session_state.get(
                    "last_report_name", "verification-report.json"
                )
                st.download_button(
                    "Download JSON report",
                    data=json.dumps(
                        report_data, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8"),
                    file_name=report_name,
                    mime="application/json",
                    width="content",
                )

                with st.expander("Full JSON report"):
                    _show_json("report", report_data)
                st.markdown("</div>", unsafe_allow_html=True)


def _fmt_ms(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return "n/A"


def status_label_from_payload(report_data: dict) -> str:
    return f"{report_data.get('status', 'ERROR')} ({report_data.get('solver_outcome') or 'N/A'})"


def replay_status_from_payload(report_data: dict) -> str:
    validation = report_data.get("details", {}).get("counterexample_validation")
    if not isinstance(validation, dict):
        if report_data.get("status") == "COUNTEREXAMPLE":
            return "No replay validation recorded"
        return "Not applicable"
    if validation.get("violation_reproduced") is True:
        return "Replay confirmed violation"
    return "Replay did not confirm violation"


def result_explanation(status: str) -> str:
    if status == "VERIFIED":
        return "The solver proved no input in the encoded fragment satisfies the precondition and violates the postcondition."
    if status == "COUNTEREXAMPLE":
        return "The solver found a violating input and the engine replayed it through the original models to confirm the violation."
    if status == "TIMEOUT":
        return "The solver did not finish within the time limit. This is inconclusive and is not a proof."
    if status == "UNKNOWN":
        return "The solver returned unknown. This is inconclusive and is not a proof."
    return "An error or validation mismatch occurred. The result is not a verification proof."


def presentation_page() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Presentation Mode</h1>
          <p>Guided demonstration: verified (UNSAT), violated (SAT) with replay-checked counterexample, and an inconclusive timeout.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown(
        """
        **How to present this demo**
        1. Explain the property shape: `precondition AND network assignments -> postcondition`.
        2. Run the verified agreement example: show UNSAT means no violation exists in the encoded fragment.
        3. Run the violated non-negativity example: show SAT gives a counterexample input and replay confirms it.
        4. Run the timeout example: show that a short solver budget is inconclusive, even though the property verifies with more time.
        5. Emphasize: UNKNOWN/TIMEOUT/ERROR are inconclusive, not proofs.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

    for example in EXAMPLES:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader(example.title)
        st.write(example.description)
        st.caption(f"Expected: {example.expected}")
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.markdown("**Explanation**")
            st.write(example.explanation)
        with col_b:
            if example.timeout_ms is not None:
                st.caption(f"Fixed demo timeout: {example.timeout_ms} ms")
            if st.button(
                f"Run {example.title}", key=f"pres_{example.id}", type="primary"
            ):
                loaded_example, networks, property_obj = load_example(example.id)
                with st.spinner("Running verification..."):
                    report = run_verification(
                        networks,
                        property_obj,
                        timeout_ms=loaded_example.timeout_ms,
                    )
                payload = report_payload(report)
                st.session_state[f"pres_report_{example.id}"] = payload
                st.session_state[f"pres_name_{example.id}"] = report_download(report)[0]
            payload = st.session_state.get(f"pres_report_{example.id}")
            if payload:
                status = payload.get("status", "ERROR")
                st.markdown(
                    f'<span class="status-pill {_status_class(status)}">{status_label_from_payload(payload)}</span>',
                    unsafe_allow_html=True,
                )
                st.write(payload.get("message", ""))
                st.write(
                    f"Solver: {payload.get('solver_name')} ({payload.get('solver_outcome')})"
                )
                st.write(
                    f"Time: solver={_fmt_ms(payload.get('solver_time_ms'))} ms, total={_fmt_ms(payload.get('total_time_ms'))} ms"
                )
                st.write(f"Replay: {replay_status_from_payload(payload)}")
                cx = payload.get("counterexample")
                if isinstance(cx, dict):
                    st.markdown("**Counterexample inputs**")
                    rows = []
                    for name, values in cx.get("inputs", {}).items():
                        for idx, value in enumerate(values):
                            rows.append({"input": name, "index": idx, "value": value})
                    if rows:
                        st.dataframe(
                            pd.DataFrame(rows), width="stretch", hide_index=True
                        )
                name = st.session_state.get(f"pres_name_{example.id}", "report.json")
                st.download_button(
                    "Download JSON report",
                    data=json.dumps(
                        payload, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8"),
                    file_name=name,
                    mime="application/json",
                    key=f"dl_{example.id}",
                )
        st.markdown("</div>", unsafe_allow_html=True)


def evaluation_page() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Evaluation & Research Demonstration</h1>
          <p>Reproducible benchmark suite for the supported dense linear/ReLU fragment. Runs locally and separately from normal verification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Methodology")
    st.markdown(
        """
        - **Cases**: small/medium/larger synthetic dense networks, verified and violated properties, and ReLU/non-ReLU configurations.
        - **Metrics**: encoding time (PropertyEncoder), solver time (Z3 backend), total wall-clock time, Python peak memory (`tracemalloc`), constraint count, network sizes, ReLU neuron count.
        - **Correctness**: each case has an expected status; UNKNOWN/TIMEOUT are reported separately as inconclusive.
        - **Limits**: synthetic small cases only (safe for 8 GB RAM), Python allocation peak is not process RSS, wall-clock varies by load.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

    controls, info = st.columns([1, 1.4])
    with controls:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Run benchmarks")
        timeout_ms = st.number_input(
            "Timeout per case (ms)",
            min_value=100,
            max_value=30000,
            value=5000,
            step=100,
        )
        repeat = st.number_input(
            "Repeated trials", min_value=1, max_value=5, value=1, step=1
        )
        run = st.button("Run benchmark suite", type="primary", width="stretch")
        st.caption(
            "Benchmark execution is separate from the interactive verification workspace."
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with info:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Hardware / environment")
        st.write(
            {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor() or platform.machine(),
                "target_hardware_note": "Designed for 8 GB RAM / Intel Core i5 6th-gen class machines (small synthetic cases).",
            }
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if run:
        with st.spinner("Running benchmark suite..."):
            payload = run_benchmark_suite(
                timeout_ms=int(timeout_ms), repeat=int(repeat)
            )
        st.session_state["benchmark_payload"] = payload

    payload = st.session_state.get("benchmark_payload")
    if not payload:
        st.info("Run the benchmark suite to see results.")
        return

    summary = payload.get("summary", {})
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Summary")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Cases", summary.get("total", 0))
    c2.metric("Passed", summary.get("passed", 0))
    c3.metric("Verified", summary.get("verified", 0))
    c4.metric("Counterexample", summary.get("counterexample", 0))
    c5.metric("Unknown", summary.get("unknown", 0))
    c6.metric("Timeout", summary.get("timeout", 0))
    st.markdown("</div>", unsafe_allow_html=True)

    results = payload.get("results", [])
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Benchmark results")
    if results:
        st.dataframe(pd.DataFrame(results), width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Charts")
    svgs = chart_svgs(results)
    for name, svg in svgs.items():
        st.markdown(f"**{name}**")
        st.iframe(svg, height=360, alt=f"{name} chart")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Downloads")
    json_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    csv_bytes = results_to_csv(results).encode("utf-8")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download evaluation JSON",
            data=json_bytes,
            file_name="benchmark-results.json",
            mime="application/json",
        )
    with d2:
        st.download_button(
            "Download evaluation CSV",
            data=csv_bytes,
            file_name="benchmark-results.csv",
            mime="text/csv",
        )
    with st.expander("Methodology / limitations (raw metadata)"):
        st.json(payload.get("metadata", {}))
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    _inject_style()
    with st.sidebar:
        st.title("NSV Demo")
        st.caption("Local, offline verification demo")
        page = st.radio(
            "Navigation",
            ["Dashboard", "Verification workspace", "Presentation mode", "Evaluation"],
        )
        st.markdown("---")
        st.markdown("**Presentation tip**")
        st.caption(
            "Run verified, violated, then timeout examples to show proof, replay, and inconclusive results."
        )
        st.markdown("**Limits**")
        st.caption(f"Upload size limit: {MAX_UPLOAD_BYTES // 1024} KB per JSON file.")

    if page == "Dashboard":
        dashboard_page()
    elif page == "Presentation mode":
        presentation_page()
    elif page == "Evaluation":
        evaluation_page()
    else:
        workspace_page()


if __name__ == "__main__":
    main()
