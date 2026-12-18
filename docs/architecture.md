# Architecture

The target design follows the paper's deduction pipeline:

1. `models`: a deterministic representation of the NUV and specification networks.
2. `spec`: NESAL-like typed properties with separate precondition, assignments, and postcondition.
3. `encoding`: symbolic variables for neurons plus network/property encodings.
4. `solver`: solver adapter, Z3 backend, normalized solver outcomes, timing, and SAT model extraction.
5. `counterexample`: replay against original models and original property semantics.
6. `reporting`: reproducible reports, JSON serialization, and status vocabulary.

Milestones 1–5 implement all six layers. `verification.verify` is the end-to-end API, and
`verification.verify_files` is the file-oriented entry point used by the CLI.

The paper represents each network as a graph with one variable per neuron and encodes
each neuron's weighted sum plus activation. Our MVP restricts networks to ordered,
fully connected layers, which is a special case of that graph model.

Property validation is solver-independent and runs before symbolic encoding. It checks
network references, input/output dimensions, declaration order, expression types, and
operator support. See `docs/property-language.md` for the typed AST and semantic mapping.

Network encoding creates explicit input, pre-activation, activation, and output variables.
Dense affine equations and exact ReLU equations are emitted as solver-independent symbolic
equalities. See `docs/encoding.md` for the supported semantics and solver mapping.

Property encoding builds one query per validated property:
`precondition AND assignment constraints AND NOT(postcondition)`. It reuses registered input
vectors, selects each assignment's input by name, uses `result_name` as the network
invocation id, and maps output references to the encoded output variables.

`SolverAdapter` isolates the Z3 backend from the ASTs and from reporting. `Z3Backend`
translates the symbolic query into Z3 real arithmetic, checks satisfiability, normalizes
the raw result to `SAT`, `UNSAT`, `UNKNOWN`, `TIMEOUT`, or `ERROR`, and extracts input
assignments from SAT models. `solver.verify_property` connects encoding and checking only.

Counterexample replay runs extracted inputs through `NeuralNetwork.evaluate`, evaluates the
original property AST numerically, and confirms a violation only when the precondition
holds and the postcondition fails. Rejected counterexamples are kept out of the confirmed
`counterexample` report field and recorded in report details.

`verification.verify` adds replay validation, error handling, model fingerprints, timing,
and a `VerificationReport`. `reporting.serialization` provides stable key ordering for
JSON output. `cli.py` exposes file loading, readable summaries, JSON output, and exit codes.
