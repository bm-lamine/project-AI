# Evaluation (Milestone 7)

The evaluation package is a research demonstration of the supported verifier fragment.
It is separate from `project_ai.verification` and never changes engine semantics.

## Cases

`project_ai.evaluation.benchmark_cases()` provides six fixed cases:

| Case                               | Scale  | Family      | Expected status  |
| ---------------------------------- | ------ | ----------- | ---------------- |
| `small-verified-agreement`         | small  | agreement   | `VERIFIED`       |
| `small-violated-nonnegative`       | small  | safety      | `COUNTEREXAMPLE` |
| `medium-verified-agreement`        | medium | agreement   | `VERIFIED`       |
| `medium-violated-agreement`        | medium | agreement   | `COUNTEREXAMPLE` |
| `larger-verified-relu-nonnegative` | larger | relu-safety | `VERIFIED`       |
| `larger-violated-agreement`        | larger | agreement   | `COUNTEREXAMPLE` |

Networks are deterministic dense linear/ReLU models. Cases include one-network safety,
two-network agreement, bounded inputs, non-ReLU identity networks, and ReLU chains of
increasing width/depth. A smoke run is expected to report six passed cases, three
`VERIFIED`, and three `COUNTEREXAMPLE`, with no `UNKNOWN`, `TIMEOUT`, or `ERROR`.

## Run

```python
from project_ai.evaluation import run_benchmark_suite, save_results

payload = run_benchmark_suite(timeout_ms=5000, repeat=1)
print(payload["summary"])
print(save_results(payload, "artifacts/benchmarks"))
```

In Streamlit, open **Evaluation**, choose timeout/trials, and select **Run benchmark
suite**. The page shows the result table, three SVG charts, environment details, and
JSON/CSV download buttons.

## Metrics and methodology

Each case records:

- `encoding_time_ms`: a separate `PropertyEncoder.encode` pass (query build only).
- `solver_time_ms`: Z3 backend-reported check time.
- `total_time_ms`: wall-clock time of the full `verify()` call, including its own
  encoding, solve, replay, and report construction.
- `peak_memory_kb`: peak Python allocation during `verify()` from `tracemalloc`.
- `input_size`, `output_size`, `total_layers`, `total_neurons`, `relu_neurons`: case
  dimensions and ReLU count summed over the networks in the property.
- `constraint_count`: encoded assignment constraints plus precondition,
  postcondition, and violation-composition constraints.
- `actual_status`, `solver_outcome`, `expected_status`, and `passed`.

The suite repeats each case `repeat` times, averages timing fields, records raw runs,
and counts `VERIFIED`, `COUNTEREXAMPLE`, `UNKNOWN`, `TIMEOUT`, and `ERROR` separately.
`UNKNOWN`, `TIMEOUT`, and `ERROR` are never treated as successful verification.

Exports:

- `benchmark-results.json`: full payload with metadata, summary, averaged results, and
  raw runs.
- `benchmark-results.csv`: averaged result rows.
- SVG charts: total time, solver time, and peak Python memory by case
  (`generate_charts` or the Streamlit page).

Metadata includes UTC timestamp, Python version, platform, machine/processor, timeout,
repeat count, methodology text, and limitations.

## Hardware and reproducibility

The suite is designed for a local, offline 8 GB RAM / Intel Core i5 6th-generation class
machine. Keep the bundled cases small; do not scale them into memory-exhausting models.
Fixed weights, bounds, epsilon values, and expected statuses make correctness stable.
Wall-clock timings are environment-dependent and should be compared only on the same
machine with the same load and settings.

## Limitations

- These are synthetic micro-benchmarks, not paper-scale MNIST/GTSRB experiments or a
  full reproduction of the Xie et al. evaluation.
- `tracemalloc` measures Python allocations only, not Z3 native memory or total process
  RSS.
- Wall-clock time varies with system load, thermal state, and Z3 version.
- Encoding time is measured in a separate encoding pass; `verify()` performs its own
  encoding inside `total_time_ms`.
- Results apply only to dense linear/ReLU networks and scalar linear properties under
  real-arithmetic Z3 semantics. Floating-point replay uses a documented tolerance.
- `UNKNOWN` and `TIMEOUT` are inconclusive and never count as proof.
