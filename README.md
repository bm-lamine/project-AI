# project-ai

Neuro-symbolic verification MVP inspired by Xie, Kersting, and Neider,
"Neuro-Symbolic Verification of Deep Neural Networks" (arXiv:2203.00938, 2022).

## Current status

Milestones 1–8 are implemented: deterministic loading/evaluation of the supported
network fragment, typed NESAL-like properties with solver-independent validation,
solver-independent symbolic encoding, a Z3 backend, replay-checked counterexamples,
structured JSON reports, a verification CLI, a local Streamlit UI, a reproducible
evaluation suite with CSV/JSON exports and charts, research-alignment documentation,
and a guided final demonstration with verified, violated, and inconclusive examples.

## Setup

```bash
uv sync --all-extras
```

## Tests

```bash
uv run pytest -q
```

## Supported model fragment

A network is a JSON object:

```json
{
    "name": "tiny",
    "layers": [
        {
            "weights": [
                [1.0, -2.0],
                [-0.5, 3.0]
            ],
            "biases": [0.5, -1.0],
            "activation": "relu"
        },
        { "weights": [[1.0, 1.0]], "biases": [0.0], "activation": "linear" }
    ]
}
```

Restrictions:

- dense layers only;
- `linear` and `relu` activations only;
- finite real-valued weights and biases;
- ordered inputs/outputs;
- each weight row represents one output neuron and contains one weight per input neuron.

Unsupported layer types, activations, and non-finite parameters raise
`UnsupportedModelError`.

## Property example

```python
from project_ai.spec.examples import agreement_property
from project_ai.spec import validate_property

property = agreement_property("nuv", "reference", input_size=4, output_size=2, epsilon=0.1)
validated = validate_property(property, networks)

print(validated.input_sizes)
print(property.name)
```

The property AST explicitly stores `phi_pre`, network assignments (`phi_assign`), and
`phi_post`. The verifier searches for:

```text
phi_pre AND phi_assign AND NOT(phi_post)
```

Unsupported variables, dimensions, types, and operators raise `PropertyValidationError`
or `UnsupportedOperatorError` before encoding.

## Encoding example

```python
from project_ai.encoding import NetworkEncoder, VariableRegistry

registry = VariableRegistry()
inputs = registry.input_vector("x", 4)
encoded = NetworkEncoder(registry).encode(networks["nuv"], "y_nuv", inputs)

print(len(encoded.constraints))
print(encoded.output_variables)
```

Encoding is solver-independent. Dense layers become affine equalities and ReLU becomes
exact `max(z, 0)`. Z3 translation happens only in the backend.

## End-to-end verification API

```python
from project_ai.verification import verify

report = verify(property, networks, timeout_ms=1000)

print(report.status)
print(report.message)
print(report.counterexample)
```

`verify` connects validation, symbolic encoding, solving, replay validation, and
structured reporting. `project_ai.solver.verify_property` remains the lower-level
encoding-and-solving API without replay or reports.

`UNSAT` means the encoded property is verified. `SAT` is reported as a counterexample
only after numeric replay proves that the original property is violated. `UNKNOWN`,
`TIMEOUT`, `ERROR`, and replay mismatches are inconclusive/internal errors and never map
to verification success.

## Property JSON and CLI

Property files use the tagged JSON schema produced by `property_to_json_dict`. Network
files contain one network object or `{"networks": [...]}`.

```bash
uv run project-ai verify \
  --model examples/models/agreement.json \
  --property examples/properties/agreement_verified.json

uv run project-ai verify \
  --model examples/models/agreement.json \
  --property examples/properties/nonnegative_violated.json \
  --json
```

The first example is verified. The second example is violated and prints a replay-checked
counterexample. Add `--json` to either command for a deterministic JSON report.

A deliberately inconclusive timeout demonstration is also bundled:

```bash
uv run project-ai verify \
  --model examples/models/timeout_relu.json \
  --property examples/properties/timeout_nonnegative.json \
  --timeout-ms 1
```

It reports `TIMEOUT` and exits `2`. The same property verifies with `--timeout-ms 2000`.

Exit codes are `0` for `VERIFIED`, `1` for `COUNTEREXAMPLE`, and `2` for `UNKNOWN`,
`TIMEOUT`, `ERROR`, or invalid inputs.

Documentation:

- `docs/architecture.md`
- `docs/decisions.md`
- `docs/property-language.md`
- `docs/encoding.md`
- `docs/evaluation.md`
- `docs/research-alignment.md`
- `docs/demo-guide.md`

## Frontend (Streamlit, Milestone 6)

The frontend is a local, offline Streamlit UI that reuses `project_ai.verification` and
reporting APIs (no duplicate verification logic, Z3 remains behind the existing backend).

### Install

```bash
uv sync --all-extras
```

### Start the UI

```bash
uv run project-ai-ui
# or
uv run streamlit run src/project_ai/ui/streamlit_app.py
```

The app runs locally (default `http://localhost:8501`). No internet access is required.

### Presentation workflow

1. Open **Dashboard** to explain the workflow and supported fragment.
2. Open **Verification workspace** or **Presentation mode**.
3. Run **Verified: network agreement** (expected `VERIFIED / UNSAT`).
4. Run **Violated: nonnegative output** (expected `COUNTEREXAMPLE / SAT`).
5. Show the counterexample input values, replay-validation status, solver diagnostics, and download the JSON report.
6. Run **Timeout: nonnegative output** (expected `TIMEOUT / TIMEOUT`) and explain that the fixed 1 ms budget is inconclusive.
7. Optional: upload custom model/property JSON files (max 256 KB each).

See `docs/demo-guide.md` for the full presentation script and `docs/research-alignment.md`
for the comparison with the source paper.

### Frontend limits

- Local demo only; no auth/database/external services.
- Uploads are JSON-only and size-limited (256 KB/file).
- Supports the same mathematical fragment as the engine (dense linear/ReLU, scalar linear properties).
- UNKNOWN/TIMEOUT/ERROR are shown as inconclusive, never as success.

## Evaluation (Milestone 7)

Benchmark suite (separate from normal verification): small/medium/larger dense linear/ReLU cases,
verified and violated properties, different ReLU configurations.

Run from Streamlit: **Evaluation** page -> "Run benchmark suite" (set timeout/trials), view table/charts,
download JSON/CSV.

Programmatic:

```bash
uv run python -c "from project_ai.evaluation import run_benchmark_suite, save_results; p=run_benchmark_suite(timeout_ms=5000,repeat=1); print(p['summary']); print(save_results(p,'artifacts/benchmarks'))"
```

Methodology: encoding time = separate `PropertyEncoder.encode` pass (constraint count); solver time =
Z3 backend-reported; total time = wall-clock `verify()` (encode+solve+replay/report); peak memory =
Python `tracemalloc` peak during `verify()` (not process RSS). UNKNOWN/TIMEOUT reported separately.

Limitations: synthetic small networks only (8 GB / i5-6th-gen safe); times vary by load; memory is
Python-only (excludes Z3 native RSS); supported fragment only (dense linear/ReLU, real arithmetic).
