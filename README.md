# project-ai

Neuro-symbolic verification MVP inspired by Xie, Kersting, and Neider,
"Neuro-Symbolic Verification of Deep Neural Networks" (arXiv:2203.00938, 2022).

## Current status

Milestones 1–5 are implemented: deterministic loading/evaluation of the supported
network fragment, typed NESAL-like properties with solver-independent validation,
solver-independent symbolic encoding, a Z3 backend, replay-checked counterexamples,
structured JSON reports, and a verification CLI.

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

Exit codes are `0` for `VERIFIED`, `1` for `COUNTEREXAMPLE`, and `2` for `UNKNOWN`,
`TIMEOUT`, `ERROR`, or invalid inputs.

Documentation:

- `docs/architecture.md`
- `docs/decisions.md`
- `docs/property-language.md`
- `docs/encoding.md`
