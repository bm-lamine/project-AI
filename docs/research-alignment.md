# Research alignment with Xie, Kersting, and Neider (2022)

This document compares the project with:

Xuan Xie, Kristian Kersting, Daniel Neider. **"Neuro-Symbolic Verification of
Deep Neural Networks."** arXiv:2203.00938v1, 2022.
<https://arxiv.org/abs/2203.00938>

The project is **research-inspired and conceptually aligned** with the paper. It is
**not** a reproduction of the paper's learned specification networks, Marabou prototype,
or MNIST/GTSRB experiments. The engine implements a deliberately small, auditable
vertical slice: dense linear/ReLU networks, typed NESAL-like properties, symbolic
encoding, a Z3 backend, replay-checked counterexamples, and structured reports.

## 1. Paper concepts

### Motivation (Sections 1–2)

Conventional neural-network verification asks whether a property holds for all inputs
or for inputs near a fixed point, usually expressed as constraints over the network's
inputs and outputs. The paper argues that many semantic requirements cannot be written
conveniently at that level. Its example is an autonomous controller that must decelerate
when its input contains a stop sign. It also observes that global verification can
produce out-of-distribution counterexamples that are formally valid but practically
uninformative.

The paper's response is to let additional networks represent semantic concepts and to
combine their evaluations with logical constraints before verification.

### Specification networks and NeSAL (Sections 3.1–3.2)

A **network under verification (NUV)** `f` is checked against zero or more
**specification networks** `g_i`. A specification network is a learned proxy for a
concept, such as:

- a detector for a class or object (for example, a stop-sign detector);
- an autoencoder or reconstruction network used to approximate in-distribution inputs;
- a second network acting as a reference implementation.

The paper calls its assertion language **NeSAL**, a quantifier-free fragment of
first-order logic over the reals. A property has the Hoare-style form:

```text
{ phi_pre(x1, ..., xL) }
    y1 <- h1(x1)
    ...
    yL <- hL(xL)
{ phi_post(x1, ..., xL, y1, ..., yL) }
```

Each `h_i` is the NUV or a specification network. `phi_pre` restricts admissible
inputs; `phi_post` states the required relationship between inputs and network outputs.
The project uses the spelling "NESAL-like" for its typed property representation; this
refers to the same three-part structure, not to full NeSAL syntax.

### Verification condition (Sections 3.2 and 4.2)

The property is valid when the following implication holds:

```text
psi := (phi_pre AND phi_assign) -> phi_post
```

The verifier checks the negation:

```text
NOT(psi) := phi_pre AND phi_assign AND NOT(phi_post)
```

- `UNSAT`: no violating assignment exists; the property holds for the encoded systems.
- `SAT`: the solver found an assignment violating the property; its input values form a
  counterexample.
- `UNKNOWN`, timeout, or encoding failure: inconclusive, not verification success.

Section 4.2 encodes each network as constraints over one variable per neuron. For a
fully connected layer, the pre-activation is the weighted sum plus bias and the
activation is applied with an exact equation. ReLU is represented in linear real
arithmetic with an auxiliary variable. Multiple networks are included by conjoining
their network formulas while substituting input and output variables according to the
property assignments.

### Solvers and prototype (Sections 4.1–4.3)

The reduction is deductive: translate the neuro-symbolic verification condition into a
formula supported by an existing solver. Section 4.3 names generic SMT solvers such as
dReal, CVC4, and Z3, and specialized fully connected ReLU verifiers such as Planet,
Reluplex, and Marabou. The paper's NSV prototype is built on Marabou. The authors extend
its input language for multiple networks and NeSAL, add bookkeeping and counterexample
handling, and report no substantial change to Marabou's core.

### Evaluation (Section 5)

The paper evaluates feasibility, adoptability, and counterexample quality rather than
raw solver performance. It uses MNIST and GTSRB, resized images, small fully connected
ReLU networks, and three property families:

- **P1:** a detector specification network implies a class decision by the NUV;
- **P2:** an autoencoder restricts attention to approximately in-distribution inputs;
- **P3:** two networks are functionally equivalent within an epsilon tolerance.

The evaluation trains five networks per setting, runs 2,200 verification tasks, uses a
1,800-second timeout per task, and runs on an Intel Core i5-5350U with 8 GB RAM. It
reports proofs and counterexamples, and shows that neuro-symbolic input restrictions
can produce more meaningful counterexamples than an unrestricted global query.

### Conclusion and future work (Section 6)

The paper presents a first neuro-symbolic verification framework for deep neural
networks. Future directions include applications beyond DNNs, algorithms that exploit
neuro-symbolic structure such as abstract interpretation, verification of multiple
interdependent DNNs, and scalability through neuro-symbolic concolic testing or symbolic
execution.

## 2. Concepts implemented in this project

| Paper concept                                     | Project implementation                                                                                                                 | Boundary of the claim                                                                                                              |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| NUV plus specification/reference networks         | A property may assign several named networks; bundled agreement examples evaluate a NUV and a reference network on the same input.     | The reference network is hand-written and deterministic. It is not a learned semantic detector or autoencoder.                     |
| Separate precondition, assignments, postcondition | `NeuroSymbolicProperty`, its typed AST, tagged JSON schema, validation, and CLI/UI summaries keep the three parts explicit.            | A tagged JSON/Dataclass representation is used instead of a NeSAL text parser.                                                     |
| Quantifier-free real constraints                  | Scalar comparisons, linear arithmetic, Boolean AND/OR/NOT/implication, and constants are validated before encoding.                    | No quantifiers, vector arithmetic expressions, nonlinear terms, or arbitrary first-order formulas.                                 |
| Neuron-variable encoding                          | `NetworkEncoder` emits explicit input, pre-activation, activation, and output variables for every dense layer invocation.              | Ordered dense layers only; no arbitrary graph, convolution, pooling, or other activations.                                         |
| Exact affine and ReLU semantics                   | Dense layers become affine equalities; ReLU becomes exact `max(z, 0)`, translated by Z3 as an exact `If` expression.                   | Real-arithmetic solver semantics; numeric replay uses Python floats with documented tolerance.                                     |
| Shared/independent network inputs                 | `VariableRegistry` reuses a named input vector when assignments share an input and creates distinct vectors when they do not.          | Inputs are fixed-size real vectors; no image preprocessing, normalization, or tensor reshaping.                                    |
| Negated verification query                        | `PropertyEncoder` builds `precondition AND assignments AND NOT(postcondition)`.                                                        | The proof applies only to the encoded fragment and bound assumptions.                                                              |
| Deductive reduction to an existing solver         | The symbolic AST is solver-independent; `Z3Backend` translates and checks it.                                                          | Z3 replaces the paper's Marabou prototype; no specialized ReLU solver is integrated.                                               |
| SAT counterexample extraction                     | SAT models yield declared input assignments; `verify()` replays them through original models and the original property AST.            | A replay mismatch becomes `ERROR`; only replay-confirmed SAT becomes `COUNTEREXAMPLE`.                                             |
| UNSAT as proof, inconclusive states kept distinct | `VERIFIED`, `COUNTEREXAMPLE`, `UNKNOWN`, `TIMEOUT`, and `ERROR` are separate report statuses and CLI exit codes.                       | `VERIFIED` means the encoded property is proved, not that a physical-world requirement is established.                             |
| Reproducible reporting                            | Reports include model fingerprints, property name, solver name/outcome/diagnostics, timeout, timings, and counterexample details.      | Model provenance is limited to a canonical JSON fingerprint; no training-data or specification-network provenance pipeline exists. |
| Research evaluation                               | `project_ai.evaluation` runs fixed dense linear/ReLU cases with timings, constraint counts, memory, raw repeats, CSV/JSON, and charts. | Synthetic micro-benchmarks only; not the paper's MNIST/GTSRB or 2,200-task evaluation.                                             |

Relevant source locations: `src/project_ai/spec`, `src/project_ai/encoding`,
`src/project_ai/solver`, `src/project_ai/counterexamples`, `src/project_ai/reporting`,
`src/project_ai/verification.py`, and `src/project_ai/evaluation`.

## 3. Simplifications and adaptations

1. **Ordered dense networks instead of arbitrary network graphs.** The paper describes
   neuron graphs generally. This project accepts ordered dense layers with finite real
   weights, biases, `linear`/`identity`, and `relu`. This is a strict special case chosen
   to make validation, encoding, and replay auditable.

2. **Typed NESAL-like AST instead of a full language parser.** Precondition, assignments,
   and postcondition are represented as checked dataclasses and tagged JSON. The JSON
   schema avoids Python class names and evaluation, but it is not NeSAL syntax and has no
   parser or quantifier support.

3. **Scalar linear fragment.** Inputs and outputs are fixed-size vectors, but property
   expressions reference scalar components. Addition, subtraction, negation, scalar
   multiplication/division, comparisons, and Boolean connectives are supported. Vector
   expressions and derived macros such as `distance`, `argmax`, or `softmax` are not.

4. **Z3 rather than Marabou.** The paper explicitly allows generic SMT solvers, including
   Z3. This project uses Z3 real arithmetic because it is a small dependency behind a
   solver adapter and supports the narrow fragment directly. It does not reproduce the
   Marabou NSV prototype or its specialized performance.

5. **Hand-written reference networks.** The bundled agreement examples instantiate the
   paper's P3-style functional-equivalence idea. They do not instantiate P1/P2 with
   trained detectors or autoencoders, and no claim is made about learned semantic
   concepts or data-distribution membership.

6. **Real arithmetic plus floating-point replay.** Z3 reasons over reals; the replay path
   evaluates original Python models with floats and a documented `1e-9` tolerance. This
   closes accidental encoding/extraction errors for small examples, but it does not make
   real and floating-point semantics identical.

7. **Engineering additions.** The CLI, local Streamlit UI, fixed benchmark suite, CSV/JSON
   exports, dependency-free SVG charts, and bundled timeout example are project-level
   demonstrations. They are not components described by the paper.

8. **Timeout demonstration.** The bundled 1 ms timeout example uses a deliberately short
   solver budget on a ReLU chain whose non-negativity verifies with a longer budget. Its
   purpose is to show that a timeout is inconclusive; it is not a paper result or evidence
   that the property is false.

## 4. What is omitted and why

The project deliberately omits:

- **Learned specification networks and training pipelines.** Training detectors or
  autoencoders would introduce datasets, model formats, preprocessing, and provenance
  requirements beyond the stated hardware and dependency constraints. Without trained
  semantic proxies, the project cannot reproduce the paper's semantic implication or
  in-distribution experiments.

- **Marabou, Planet, and Reluplex integrations.** The solver adapter currently exposes
  Z3 only. Adding a specialized verifier would require a second backend contract, solver-
  specific normalization, and backend-specific tests.

- **CNNs, image inputs, MNIST, and GTSRB.** The supported model fragment is small dense
  linear/ReLU networks with scalar real inputs. Image pipelines, convolutions, resizing,
  normalization, and trained classifiers are outside that fragment and impractical for
  the stated 8 GB / i5-6th-generation target.

- **Detector and autoencoder semantic properties.** P1 and P2 in the paper rely on
  learned proxies and thresholds. This project has no detector, reconstruction-distance,
  or distribution-membership semantics, so it makes no claim about image semantics or
  out-of-distribution counterexamples.

- **Full NeSAL expressiveness.** Quantifiers, arbitrary vector arithmetic, advanced
  first-order structure, and a text parser are absent. Only the validated scalar linear
  fragment is soundly encoded.

- **Other activations and architectures.** Sigmoid, softmax, max-pooling, residual
  connections, arbitrary graph models, and PyTorch graph import are rejected rather than
  approximated. Exact support requires a separate encoding and validation proof.

- **Paper-scale experiments and scalability results.** The benchmark suite is synthetic
  and small. It demonstrates local feasibility and instrumentation, not solver scaling
  or accuracy relative to the paper's 2,200-task evaluation.

- **Abstract interpretation, concolic testing, symbolic execution, and interdependent
  multi-network algorithms.** These are paper future-work topics, not implemented here.

## 5. What the project can and cannot claim

**Can claim:**

- It implements the paper's deductive pattern for a narrow fragment: encode networks and
  a three-part property into `phi_pre AND phi_assign AND NOT(phi_post)`, ask an SMT
  solver for satisfiability, and interpret UNSAT as proof for the encoded system.
- It supports multiple named network assignments and same-input agreement/reference
  properties.
- SAT counterexamples are extracted and replay-validated before being reported.
- Inconclusive solver states are never presented as successful verification.
- Reports and benchmarks record enough settings to reproduce small local runs.

**Cannot claim:**

- Reproduction of the paper's learned specification networks, semantic image properties,
  Marabou prototype, or empirical evaluation.
- Verification of real-world meanings such as "contains a stop sign" or "belongs to the
  training distribution."
- General NeSAL support, CNN support, quantifier support, or arbitrary nonlinear networks.
- Guarantees beyond the exact encoded dense linear/ReLU fragment, declared input
  constraints, real-arithmetic assumptions, and documented numeric replay tolerance.

In short: the shared core is the **neuro-symbolic property shape and deductive reduction
to satisfiability checking**. The engineering differences favor a small, testable, local
implementation over the paper's broader research framework and large learned setting.
