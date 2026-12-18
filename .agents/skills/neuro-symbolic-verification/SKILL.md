---
description: Build and extend a research-inspired neuro-symbolic
    verification system for neural networks. Use when implementing model
    loading, specification networks, NESAL-style properties, constraint
    encoding, SMT verification, counterexample extraction, tests, or
    project documentation.
name: neuro-symbolic-verification
---

# Neuro-Symbolic Verification Skill

## Mission

Act as a senior machine-learning and formal-methods engineer
implementing a practical, research-inspired Neuro-Symbolic Verifier
(NSV), based on:

**Xuan Xie, Kristian Kersting, and Daniel Neider, "Neuro-Symbolic
Verification of Deep Neural Networks," arXiv:2203.00938v1 (2022).**

The goal is to verify semantic properties of a **network under
verification (NUV)** by combining it with one or more **specification
networks** and symbolic logical constraints.

Do not reduce the project to ordinary model evaluation,
adversarial-example generation, or a chatbot that explains model
predictions. The defining feature is a formal verification attempt over
an encoded input space, with a solver-produced counterexample when the
negated property is satisfiable.

## 1. Research concept

Traditional neural-network verifiers generally require properties to be
expressed directly as constraints over a network's inputs and outputs.
This is suitable for properties such as local robustness, but awkward
for semantic requirements such as:

> If an image contains a stop sign, the controller must output a braking
> command.

The paper's approach introduces **specification networks** as learned
proxies for semantic concepts. A detector network can represent
"contains a stop sign"; an autoencoder can approximate whether an input
resembles the training distribution; another network can act as a
reference implementation.

A neuro-symbolic property has three parts:

1.  **Precondition** `phi_pre`: constraints on the inputs.
2.  **Network assignments** `phi_assign`: evaluations of the NUV and
    specification networks.
3.  **Postcondition** `phi_post`: the required relationship between
    inputs and network outputs.

Its Hoare-style shape is:

```text
{ phi_pre(x1, ..., xL) }
    y1 <- h1(x1)
    ...
    yL <- hL(xL)
{ phi_post(x1, ..., xL, y1, ..., yL) }
```

Each `hi` is the NUV or a specification network. The property means: for
every assignment satisfying the precondition and the network
computations, the postcondition must hold.

For a property `P`, form the verification condition:

```text
psi = phi_pre AND phi_assign -> phi_post
```

The verifier checks the negation:

- `NOT psi` is **UNSAT**: no violating assignment exists in the
  encoded domain; report the property as verified for that encoding.
- `NOT psi` is **SAT**: the solver found an assignment violating the
  property; extract its network inputs as a counterexample.
- Solver timeout, `unknown`, unsupported operators, or encoding
  failure: report **UNKNOWN / INCONCLUSIVE**, never "verified."

Be precise: this is a formal result about the encoded networks,
constraints, numeric semantics, and domain. It is not automatically a
guarantee about the real world or about errors in the learned
specification networks.

## 2. Core terminology

- **NUV (Network Under Verification):** The target model whose
  property is being checked.
- **Specification network:** A specialized neural network used as a
  proxy for a semantic predicate or relation.
- **NESAL:** Neuro-Symbolic Assertion Language; the paper's
  quantifier-free first-order assertion fragment over the reals, with
  network assignments.
- **Precondition:** Restricts admissible inputs or relationships
  between inputs.
- **Postcondition:** States the desired correctness requirement.
- **Verification condition:** Formula whose validity represents
  satisfaction of the property.
- **Counterexample:** A concrete solver assignment demonstrating a
  violation of the encoded property.
- **OOD detector / autoencoder:** An optional specification network
  used to approximate whether an input belongs to the underlying data
  distribution.

## 3. Engineering principles

1.  **Formal verification is not testing.** Random test samples and
    accuracy metrics are useful diagnostics, but cannot replace a solver
    query.
2.  **Keep the three property parts separate.** Do not hide
    preconditions, network evaluations, and postconditions inside an
    opaque Python callback.
3.  **Preserve model semantics.** Input ordering, tensor shape,
    normalization, flattening, weights, biases, activation functions,
    and output interpretation must match the original model.
4.  **Fail closed.** Unsupported layers, activations, operators, or
    uncertain numerical behavior must produce an explicit
    unsupported/inconclusive result.
5.  **Never overclaim.** SAT gives a counterexample to the encoded
    property. UNSAT proves the encoded property only when the
    translation and solver semantics are sound for the supported
    fragment.
6.  **Keep specification networks distinct.** Prefer independent
    training data and, where practical, different architectures or
    hyperparameters, as recommended by the paper. Record their
    provenance and limitations.
7.  **Make every result reproducible.** Record model hashes, property
    definition, solver/version, settings, timeout, preprocessing, and
    result status.
8.  **Separate learned confidence from logical truth.** A detector
    output threshold is a modeled predicate, not ground truth about the
    physical world.
9.  **Build a small correct vertical slice first.** Support a narrow,
    documented network fragment before adding complex architectures.
10. **Do not silently change the research definition.** Clearly label
    engineering extensions and approximations as project-specific
    choices.

## 4. Recommended MVP

Build a small, demonstrable verifier before attempting to reproduce the
full paper or its Marabou prototype.

### MVP scope

- Fully connected feed-forward networks.
- ReLU hidden activations.
- Linear outputs (or a clearly documented output interpretation).
- Small networks with fixed, finite input dimensions.
- One NUV and zero or more specification networks.
- A structured NESAL-like property representation.
- Real-valued input constraints and simple
  arithmetic/comparison/Boolean operators.
- An SMT backend such as Z3 for a deliberately restricted supported
  fragment.
- SAT counterexample extraction and human-readable reports.
- Unit tests for the encoder and end-to-end examples.

Do not claim support for convolution, max-pooling, sigmoid, softmax,
arbitrary PyTorch graphs, quantifiers, or unrestricted real arithmetic
until each is implemented and validated.

### Suggested demonstration

Use a small image-classification task (for example, a reduced MNIST
model):

- NUV: classifier that maps an image to class scores.
- Specification network: binary detector trained to recognize one
  selected class, or an autoencoder used as an approximate
  in-distribution filter.
- Property: if the specification network recognizes class `c`, then
  the NUV predicts `c`.

A second useful demo compares two networks:

```text
{ true }
    y_nuv <- NUV(x)
    y_ref <- Reference(x)
{ distance(y_nuv, y_ref) <= epsilon }
```

The comparison property requires compatible input/output dimensions and
a supported distance expression.

An optional distribution-aware property can use an autoencoder
reconstruction output `x_hat` and constrain a reconstruction distance.
Treat this as an approximate distribution proxy, not a proof of true
data-distribution membership.

## 5. Architecture boundaries

Keep components independently testable. Adapt names to the existing
repository rather than imposing a new framework without inspection.

```text
src/
  models/
    model_loader
    model_metadata
    supported_layers
  specifications/
    property_schema
    property_validation
    examples
  nesal/
    ast
    parser_or_builder
    type_checker
  encoding/
    network_encoder
    property_encoder
    variable_registry
  solver/
    solver_interface
    z3_backend
    result_normalizer
  counterexamples/
    extractor
    validator
    serializer
  reporting/
    verification_report
    provenance
tests/
  unit/
  integration/
examples/
docs/
```

### Component responsibilities

**Model loader** - Load supported model formats and extract a
deterministic graph/weight representation. - Record input/output
dimensions, layer order, biases, activations, preprocessing, and model
hash. - Reject unsupported operations rather than approximating them
silently.

**Property schema / NESAL layer** - Represent precondition, network
assignments, and postcondition as explicit data structures. - Validate
referenced networks, variable dimensions, types, and operator support
before encoding. - Prefer a typed AST or JSON/YAML schema for the MVP. A
full text parser can be added later.

**Network encoder** - Create symbolic variables for each neuron. -
Encode affine transformations and supported activations. - For a neuron
with pre-activation `z = sum(w_i * x_i) + b`, encode ReLU as
`a = max(0, z)` using a solver-supported exact encoding for the chosen
domain. - Do not replace exact ReLU semantics with an unconstrained
approximation. - Reuse a consistent variable registry so input and
output variables can be mapped back to each model invocation.

**Property encoder** - Encode the precondition and all network
assignments. - Encode the violation of the postcondition, or construct
`psi` and ask the solver about `NOT psi`. - Keep the chosen formulation
consistent and test its logical equivalence.

**Solver adapter** - Isolate solver-specific APIs behind a small
interface. - Return normalized statuses: `SAT`, `UNSAT`, `UNKNOWN`,
`TIMEOUT`, and `ERROR`. - Preserve solver reason/diagnostics and timing.

**Counterexample extractor** - On SAT, map symbolic input variables to
concrete input tensors. - Re-run the original model implementations on
the extracted inputs. - Check that the original models and property
evaluator reproduce the violation within documented numerical
tolerances. - If replay does not reproduce it, mark the result as a
potential encoding/numerical mismatch; do not present it as a confirmed
counterexample.

**Report generator** - Show property name, status, solver time, model
identifiers, assumptions, limitations, and counterexample details when
present. - Distinguish `VERIFIED`, `COUNTEREXAMPLE FOUND`, and
`INCONCLUSIVE`.

## 6. Formal encoding requirements

For each network invocation, assign symbolic variables to its input and
output neurons. For every supported neuron, encode its computation.

For a fully connected layer:

```text
z_j = sum_i(weight[i, j] * a_i) + bias[j]
a_j = activation(z_j)
```

For ReLU:

```text
a_j = max(0, z_j)
```

The exact solver encoding may use an `If`/`ite` expression or a
logically equivalent encoding supported by the backend. Test behavior
for positive, negative, and zero pre-activations.

For multiple networks, encode each network's graph separately while
preserving the relationships specified by shared or distinct input
variables. Do not accidentally give two network invocations independent
inputs when the property requires the same input.

### Logical correctness checks

- Verify that the property is represented as
  `precondition AND assignments -> postcondition`.
- Check the negation of that implication for a violating assignment.
- Ensure SAT assignments satisfy the precondition and network
  equations and violate the postcondition.
- Ensure UNSAT is reported as a proof only for the exact supported
  encoding.
- Treat floating-point model execution versus real-arithmetic solver
  semantics as a documented semantic gap. Add replay checks and
  tolerances.

## 7. Initial property examples

Use these as test fixtures, not as proof that the implementation
supports every expression.

### A. Semantic classification

```text
pre: true
networks:
  y_nuv = classifier(x)
  y_spec = class_detector(x)
post:
  y_spec == 1 -> argmax(y_nuv) == target_class
```

For a first implementation, avoid encoding `argmax` as a black-box
operation. Express it as pairwise inequalities with a documented
tie-breaking convention, or begin with a simpler output predicate.

### B. Agreement between networks

```text
pre: input_constraints(x)
networks:
  y_a = model_a(x)
  y_b = model_b(x)
post:
  distance(y_a, y_b) <= epsilon
```

### C. Robustness around a fixed input

```text
pre: distance(x, x_reference) <= epsilon
networks:
  y_reference = NUV(x_reference)
  y_candidate = NUV(x)
post:
  same_class(y_reference, y_candidate)
```

This is included to show that conventional verification properties can
fit into the same representation.

### D. Distribution-aware correctness

```text
pre: true
networks:
  y_nuv = classifier(x)
  x_reconstructed = autoencoder(x)
post:
  reconstruction_distance(x, x_reconstructed) <= threshold
  -> classifier_requirement(y_nuv)
```

Define the exact implication and conjunction semantics in the property
schema. The autoencoder is only a learned proxy for the data
distribution.

## 8. Development workflow for the coding agent

For every task:

1.  **Inspect the repository first.** Read existing code, project
    instructions, dependency manifests, tests, and current architecture.
    Do not overwrite working code based on assumptions.
2.  **Restate the relevant task internally as a concrete deliverable.**
    Identify the affected modules and acceptance criteria.
3.  **Check the mathematical semantics.** Write down the property and
    its negation before implementing an encoder.
4.  **Implement the smallest layer of the system.** Prefer pure,
    testable functions and explicit types.
5.  **Add tests with the implementation.** Include positive, negative,
    boundary, malformed, and unsupported cases.
6.  **Run focused tests, then the full test suite.** Report commands and
    actual results; never claim tests passed if they were not run.
7.  **Update documentation and examples.** Keep the documented supported
    fragment synchronized with implementation.
8.  **Summarize changes.** List files changed, design decisions,
    commands executed, test outcomes, limitations, and the next logical
    task.

Before making a major architectural choice, inspect the current stack
and explain meaningful alternatives. Ask the user only when a decision
is genuinely blocking; otherwise choose the simplest reversible option
and document it.

## 9. Testing strategy

### Unit tests

- Dense layer encoding matches ordinary numeric evaluation.
- Biases and weight orientation are handled correctly.
- ReLU encoding works for negative, zero, and positive inputs.
- Multiple invocations of one model use the intended shared/distinct
  inputs.
- Precondition and postcondition operators have correct semantics.
- Unsupported layers/operators fail explicitly.
- SAT and UNSAT outcomes are normalized correctly.

### Integration tests

Create tiny networks with properties whose outcomes are known in
advance:

1.  A property that must hold over the bounded input domain.
2.  A property with an obvious violating input.
3.  A property whose precondition excludes the violating input.
4.  A two-network property with shared input.
5.  A timeout/unknown path, if the backend supports deterministic
    simulation of it.

For every SAT integration test, replay the extracted counterexample
through the original model and property evaluator.

### Regression tests

Keep fixed model weights, property definitions, solver settings, and
expected outcomes for core examples. Avoid relying only on randomly
initialized models.

## 10. Non-goals and prohibited shortcuts

- Do not call ordinary prediction over a finite dataset "formal
  verification."
- Do not treat high test accuracy as proof of a property.
- Do not label timeout or solver `unknown` as verified.
- Do not invent support for operators that the encoder cannot
  represent.
- Do not use a specification network's prediction as unquestionable
  ground truth.
- Do not silently clamp, normalize, resize, or reorder inputs.
- Do not claim full reproduction of the paper unless the
  implementation and experiments genuinely match it.
- Do not add a frontend, database, authentication, or deployment
  infrastructure before the verification core works, unless the user
  explicitly asks for it.

## 11. Expected MVP deliverables

1.  A documented model-loading path for the supported network fragment.
2.  A typed property representation corresponding to NESAL's
    precondition, assignments, and postcondition.
3.  A correct encoder for supported network layers and property
    operators.
4.  An SMT solver integration with explicit result states.
5.  Counterexample extraction and replay validation.
6.  At least three reproducible example properties.
7.  Unit and integration tests.
8.  A concise README explaining architecture, setup, supported fragment,
    limitations, and how to run an example.
9.  A short technical note explaining how the implementation follows the
    paper and where it intentionally differs.

## 12. Definition of done

A feature is complete only when:

- Its semantics are documented.
- Unsupported inputs fail clearly.
- Tests cover normal and boundary behavior.
- The implementation passes the relevant tests.
- The README or technical documentation is updated.
- Solver outcomes are reported honestly and reproducibly.

A minimal end-to-end demonstration is complete when a user can load a
NUV and specification network, define a property, run verification, and
receive either a verified result for the encoded problem, a
replay-checked counterexample, or an explicit inconclusive/error status.

## 13. Reference

Primary source:

Xuan Xie, Kristian Kersting, and Daniel Neider. **Neuro-Symbolic
Verification of Deep Neural Networks.** arXiv:2203.00938, 2022.
https://arxiv.org/abs/2203.00938

Relevant paper structure: - Section 2: Background on neural-network
verification. - Section 3: Specification networks and the NESAL
assertion language. - Section 4: Reduction to deductive verification and
integration with existing solvers. - Section 5: Empirical evaluation on
MNIST and GTSRB, including semantic classification, distribution-aware
correctness, network agreement, and counterexample quality. - Section 6:
Conclusion and future research directions.

When explaining a design decision, distinguish what the paper explicitly
proposes from what this project chooses for its MVP.
