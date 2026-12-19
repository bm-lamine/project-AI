# Demonstration guide (Milestone 8)

## Purpose

This guide presents the local Neuro-Symbolic Verifier as a compact research demo. The
objective is to show, end to end, how a typed NESAL-like property is combined with dense
linear/ReLU networks, encoded as a logical constraint system, checked with Z3, and turned
into a report that distinguishes proof, replay-validated counterexample, and inconclusive
results.

The demo is a small, auditable vertical slice inspired by Xie, Kersting, and Neider
(2022). It is not a reproduction of the paper's trained specification networks, Marabou
prototype, or MNIST/GTSRB experiments. See `docs/research-alignment.md` for the detailed
comparison.

## Architecture and responsibilities

| Component                    | Responsibility                                                                                                                                          |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `project_ai.models`          | Load ordered dense networks with finite real weights, separate biases, and `linear`/`relu` activations; reject unsupported models.                      |
| `project_ai.spec`            | Represent and validate the three property parts: `phi_pre`, network assignments (`phi_assign`), and `phi_post`; serialize them as tagged JSON.          |
| `project_ai.encoding`        | Create symbolic input/pre-activation/activation/output variables and emit affine equalities, exact ReLU, and the violation query.                       |
| `project_ai.solver`          | Translate solver-independent constraints to Z3 real arithmetic, normalize `SAT`/`UNSAT`/`UNKNOWN`/`TIMEOUT`/`ERROR`, and extract SAT input assignments. |
| `project_ai.counterexamples` | Execute extracted inputs through the original networks and property AST; confirm only replay-reproduced violations.                                     |
| `project_ai.reporting`       | Produce stable JSON reports with status, solver outcome, diagnostics, timings, model fingerprints, timeout, and counterexample details.                 |
| `project_ai.verification`    | Combine validation, encoding, solving, replay, and reporting in `verify()` / `verify_files()`.                                                          |
| `project_ai.ui`              | Provide a local Streamlit dashboard, verification workspace, presentation mode, and evaluation page without duplicating verification logic.             |
| `project_ai.evaluation`      | Run fixed benchmark cases separately, record metrics, export JSON/CSV, and generate dependency-free SVG charts.                                         |

The important semantic boundary is:

```text
phi_pre AND phi_assign AND NOT(phi_post)
```

`UNSAT` means no violation exists in the encoded fragment. `SAT` is reported as a
counterexample only after replay confirms the violation using the original network
evaluator and original property AST. `UNKNOWN`, `TIMEOUT`, and `ERROR` are inconclusive.

## Supported fragment

- Dense fully connected layers with fixed, finite real-valued parameters.
- Activations: `linear`/`identity` and `relu` (`max(0, z)`).
- Fixed-size scalar real input vectors and component-wise output references.
- Preconditions and postconditions using numeric constants, scalar linear arithmetic,
  comparisons, and Boolean AND/OR/NOT/implication.
- One or more named network assignments, with shared or independent named inputs.

Not supported: convolution, pooling, sigmoid, softmax, arbitrary graphs, quantifiers,
parsers, nonlinear arithmetic, vector arithmetic macros, training pipelines, or learned
specification networks.

## Install and start

```bash
uv sync --all-extras
uv run pytest -q
uv run project-ai-ui
```

Alternative UI command:

```bash
uv run streamlit run src/project_ai/ui/streamlit_app.py
```

The app is local and offline, with a default address of `http://localhost:8501`.

## Recommended presentation workflow

### 1. Frame the problem

Open **Dashboard**. Explain:

1. Load networks and a typed property.
2. Validate names, dimensions, and operators.
3. Encode network computations and the negated property.
4. Ask Z3 whether a violation exists.
5. Replay any SAT input against the original models.
6. Report proof, confirmed counterexample, or inconclusive result.

Point out that the same page lists all three bundled demonstrations and their expected
statuses.

### 2. Verified property: network agreement

Open **Verification workspace**, select **Verified: network agreement**, and run it.

Expected:

```text
VERIFIED (UNSAT)
```

The property requires two identical linear networks to agree on the same bounded input.
The solver proves that the violation formula is unsatisfiable. The report has no
counterexample and replay is not applicable.

Equivalent CLI command:

```bash
uv run project-ai verify \
  --model examples/models/agreement.json \
  --property examples/properties/agreement_verified.json \
  --timeout-ms 2000
```

### 3. Violated property: replay-validated counterexample

Select **Violated: nonnegative output** and run it.

Expected:

```text
COUNTEREXAMPLE (SAT)
```

The property requires an identity network to be non-negative for every input. Z3 finds a
violating input such as `x = -1`. Show the counterexample input table, the replay status
"Replay confirmed violation", and the JSON report download.

Equivalent CLI command:

```bash
uv run project-ai verify \
  --model examples/models/agreement.json \
  --property examples/properties/nonnegative_violated.json \
  --timeout-ms 2000
```

The CLI exits `1` for a confirmed counterexample.

### 4. Inconclusive result: deliberate timeout

Select **Timeout: nonnegative output** and run it. This bundled example fixes the solver
budget at `1 ms`; the workspace and presentation pages both honor that fixed value.

Expected:

```text
TIMEOUT (TIMEOUT)
```

The ReLU chain actually satisfies non-negativity on `[-1, 1]`, and it verifies when given
a longer budget. With `1 ms`, Z3 does not finish, so the result is inconclusive. This is
the key teaching point: a timeout is neither a proof nor a counterexample.

Delayed timeout command (exit code `2`):

```bash
uv run project-ai verify \
  --model examples/models/timeout_relu.json \
  --property examples/properties/timeout_nonnegative.json \
  --timeout-ms 1
```

Same property with enough time (exit code `0`):

```bash
uv run project-ai verify \
  --model examples/models/timeout_relu.json \
  --property examples/properties/timeout_nonnegative.json \
  --timeout-ms 2000
```

### 5. Guided mode and custom inputs

Open **Presentation mode** to run each example with its explanation and result summary.
The timeout example displays its fixed `1 ms` budget.

The **Verification workspace** also accepts JSON uploads up to 256 KB per file. A model
file may contain one network object or a `{"networks": [...]}` array. Property files must
use the tagged JSON schema described in `docs/property-language.md`.

### 6. Evaluation

Open **Evaluation** and select **Run benchmark suite**. The default settings are
`5000 ms` timeout and one trial per case. The page shows six cases, summary metrics,
a result table, three SVG charts, environment details, and JSON/CSV downloads.

Programmatic equivalent:

```bash
uv run python -c "from project_ai.evaluation import run_benchmark_suite, save_results; p=run_benchmark_suite(timeout_ms=5000,repeat=1); print(p['summary']); print(save_results(p,'artifacts/benchmarks'))"
```

## Benchmark cases and expected results

| Case                               | Expected status  | Encoded constraints |
| ---------------------------------- | ---------------- | ------------------- |
| `small-verified-agreement`         | `VERIFIED`       | 13                  |
| `small-violated-nonnegative`       | `COUNTEREXAMPLE` | 6                   |
| `medium-verified-agreement`        | `VERIFIED`       | 73                  |
| `medium-violated-agreement`        | `COUNTEREXAMPLE` | 73                  |
| `larger-verified-relu-nonnegative` | `VERIFIED`       | 78                  |
| `larger-violated-agreement`        | `COUNTEREXAMPLE` | 153                 |

A smoke run with `timeout_ms=5000` and `repeat=1` reports:

```text
total=6 passed=6 verified=3 counterexample=3 unknown=0 timeout=0 error=0
```

Timing varies by machine and load, so compare timings only on the same host with the
same settings. Constraint counts and statuses are stable because weights, bounds, and
epsilon values are fixed.

## Metrics and methodology

- `encoding_time_ms`: a separate `PropertyEncoder.encode` pass; it measures query build
  only.
- `solver_time_ms`: Z3 backend-reported check time.
- `total_time_ms`: wall-clock time of the whole `verify()` call, including its own
  encoding, solve, replay, and report construction.
- `peak_memory_kb`: Python allocation peak from `tracemalloc` during `verify()`; it is not
  process RSS and excludes native Z3 allocations.
- `input_size`, `output_size`, `total_layers`, `total_neurons`, `relu_neurons`: case
  dimensions and ReLU counts.
- `constraint_count`: encoded assignment constraints plus precondition, postcondition,
  and violation-composition constraints.
- `actual_status`, `solver_outcome`, `expected_status`, `passed`: correctness fields.
  `UNKNOWN`, `TIMEOUT`, and `ERROR` never count as successful verification.

See `docs/evaluation.md` for the full evaluation methodology and limitations.

## Limitations to state during presentation

- Results apply only to the encoded dense linear/ReLU fragment, fixed bounds, real
  arithmetic, and documented numeric semantics.
- Z3 uses real arithmetic while replay uses Python floats with tolerance `1e-9`; this is a
  documented semantic gap, not a bit-for-bit equivalence claim.
- `VERIFIED` is not a claim about unmodeled preprocessing, physical meaning, or real-world
  deployment.
- Learned specification networks, semantic image properties, convolution, softmax,
  quantifiers, and the paper's Marabou/MNIST/GTSRB evaluation are not implemented.
- Timeouts and timings are environment-dependent. The bundled timeout demo is deliberately
  configured with `1 ms` and 100 consecutive local runs produced `TIMEOUT`.
- Evaluation networks are synthetic and small, intended for an 8 GB RAM / Intel Core i5
  6th-generation class machine.

## Suggested closing structure

1. Show the property shape and encoded violation query.
2. Run the verified example and explain UNSAT as proof within the fragment.
3. Run the violated example and replay the counterexample.
4. Run the timeout example and stress that inconclusive is not success.
5. Show the evaluation table/charts and their measurement caveats.
6. Close with `docs/research-alignment.md`: what is implemented, what is simplified, and
   what remains outside the MVP.
