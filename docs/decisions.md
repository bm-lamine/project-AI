# Architectural and mathematical decisions

## Paper versus MVP

The paper proposes a general neuro-symbolic framework over quantifier-free first-order
logic, specification networks as learned semantic proxies, and deductive verification
by reducing network semantics to constraints solved by existing infrastructure. It
reports a Marabou-based implementation and MNIST/GTSRB experiments.

This project chooses a narrower, Z3-based MVP: small fully connected ReLU networks,
a typed NESAL-like property representation, and explicit SAT/UNSAT/UNKNOWN handling.
This is an engineering choice to establish a correct vertical slice before broader
architecture support. It is not a full reproduction of the paper's experiments.

## Milestone 1 decisions

- Weight matrix rows correspond to output neurons; columns correspond to inputs.
  This makes `z_j = sum_i(w[j][i] * x[i]) + b[j]` explicit.
- Biases are stored per layer, matching ordinary dense-layer semantics. The paper notes
  biases can be folded into activation functions; keeping them separate reduces the
  chance of encoder mistakes.
- `linear` maps to identity activation, and `relu` maps to exact `max(0, z)` semantics.
  No other activation is accepted in the supported fragment.
- All weights, biases, and inputs used by the loader/evaluator must be finite numbers.
- Network fingerprints use canonical JSON followed by SHA-256 so reports can identify
  exact model data.
- `VERIFIED`, `COUNTEREXAMPLE`, `UNKNOWN`, `TIMEOUT`, and `ERROR` are kept distinct.
  Only `VERIFIED` and replay-confirmed `COUNTEREXAMPLE` are conclusive; inconclusive
  solver states must never be presented as verification success.

## Milestone 2 decisions

- The typed AST mirrors NESAL's three components instead of embedding preconditions,
  assignments, or postconditions in opaque Python callbacks.
- Vector inputs and outputs are declared once; expressions reference scalar components.
  This avoids ambiguous vector arithmetic while preserving the paper's vector-variable
  semantics component-wise.
- Assignments are explicit and may share input variables. A network's output variable
  names are unique within a property so the future encoder can map solver variables back
  to each invocation.
- Validation is pure Python and solver-independent. It accepts only the linear fragment:
  addition, subtraction, negation, scalar multiplication, division by a nonzero numeric
  constant, comparisons, AND/OR, implication, and negation.
- Nonlinear and non-primitive operators are rejected explicitly. Enum members such as
  `POWER` and `XOR` exist so unsupported input is reported clearly rather than silently
  approximated.
- No text parser is introduced. Dataclasses and `property_to_dict` keep the MVP explicit,
  typed, and serializable.

## Milestone 3 decisions

- Symbolic encoding uses a tiny solver-independent AST rather than importing Z3. This
  keeps mathematical semantics testable and leaves backend translation to Milestone 4.
- Every neuron gets an explicit pre-activation variable and activation variable. This
  mirrors the paper's neuron-variable encoding and makes ReLU constraints auditable.
- Final outputs get separate output variables constrained equal to the final activation
  variables, so property output references have stable targets.
- ReLU is represented as exact `max(z, 0)`, not as a relaxation or bounds approximation.
- Shared inputs are expressed by passing the same registered input variables to multiple
  invocations; independent inputs use different registered vectors.
- Duplicate invocation ids and unregistered input variables are rejected to prevent
  accidental variable reuse.
- Numeric replay of symbolic equalities is only a test/debug aid. It is not a solver and
  does not establish a verification result.

## Milestone 4 decisions

- `PropertyEncoder` revalidates every property before encoding so the solver cannot consume
  unverified dimensions, names, or operators.
- Property constraints extend the solver-independent symbolic AST with boolean constants,
  comparisons, conjunction, disjunction, negation, and implication. The AST never imports Z3.
- One encoded violation query is built as `precondition AND assignment constraints AND
NOT(postcondition)`. Shared inputs arise naturally because assignments select variables
  from the same `VariableRegistry`.
- The Z3 backend uses real arithmetic and exact piecewise `max(z, 0)` for ReLU. It does not
  use relaxations, approximations, bit-vectors, or solver-specific property AST nodes.
- Raw solver results are normalized to `SAT`, `UNSAT`, `UNKNOWN`, `TIMEOUT`, and `ERROR`.
  `UNSAT` maps to `VERIFIED`; `SAT` maps to `COUNTEREXAMPLE` only when a structured
  counterexample was extracted. `UNKNOWN` and `TIMEOUT` never map to success.
- Counterexamples expose only property input assignments, keyed by declared input name.
  Tests replay them through the original `NeuralNetwork.evaluate` implementation.
- Z3 is imported only inside the backend. The timeout value is validated before a check,
  and Z3's `reason_unknown()` is preserved as diagnostics.

## Milestone 5 decisions

- The end-to-end API returns a `VerificationReport` rather than raising for expected
  validation, encoding, solving, or replay failures. This gives the CLI a single result
  shape and keeps unsupported input explicit.
- Property files use a tagged JSON schema. Untagged dataclass dictionaries remain available
  through `property_to_dict`, while `property_to_json_dict` adds node kinds so deserialization
  never depends on Python class names or evaluation.
- The verifier validates loaded properties before encoding and revalidates during encoding.
  This protects both the CLI path and direct Python callers.
- A solver `SAT` result is confirmed only after replay through `NeuralNetwork.evaluate` and
  evaluation of the original property AST. The replay uses relative/absolute tolerance
  `1e-9` by default.
- A replay mismatch becomes `VerificationStatus.ERROR`, not `COUNTEREXAMPLE`. Rejected inputs
  are stored in report details so the mismatch is auditable without presenting an unvalidated
  counterexample.
- Reports include status, property name, message, solver name/outcome/diagnostics, solver and
  total timing, model fingerprints, timeout, and validated counterexample data. JSON uses
  sorted keys and compact separators.
- CLI exit codes are `0` for verified, `1` for confirmed violation, and `2` for inconclusive
  or invalid results. Inconclusive results are never successful exits.

## Known semantic gap and limitations

The reference evaluator uses Python floating-point arithmetic. The Z3 backend currently
uses real arithmetic, so SAT counterexamples are replayed through the original evaluator
with tolerance `1e-9`. This is a narrow fragment: dense linear/ReLU networks, fixed finite
input dimensions, component-wise linear scalar properties, and no quantifiers, parser,
convolution, softmax, or arbitrary activation support. Results describe the encoded model,
property, and numeric semantics only.
