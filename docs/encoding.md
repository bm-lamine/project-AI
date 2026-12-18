# Symbolic network encoding (MVP)

## Purpose

Milestone 3 introduced a solver-independent symbolic representation for the network
semantics, and Milestone 4 extends it with property constraints for Z3 translation. This
module still does not import a solver.

The representation is deliberately small:

- `SymbolicVariable`: a named real variable.
- `SymbolicConstant`: a finite numeric constant.
- `SymbolicVariableRef`: use of a variable in an expression.
- `SymbolicSum`: finite sum of real expressions.
- `SymbolicScaled`: multiplication by a numeric coefficient.
- `SymbolicMax`: exact maximum of two real expressions.
- `SymbolicEquality`: one equation `left = right`.
- `SymbolicBooleanConstant`, `SymbolicComparison`, `SymbolicConjunction`,
  `SymbolicDisjunction`, `SymbolicNegation`, and `SymbolicImplication`: the boolean layer
  used by property preconditions and postconditions.

This is not a general symbolic mathematics framework; it contains only the operators
needed for dense affine layers, exact ReLU, and the supported property fragment.

## Variable registry

`VariableRegistry` deterministically creates variables and records their role:

- `INPUT`: shared or independent input-vector components;
- `PRE_ACTIVATION`: affine result `z` before activation;
- `ACTIVATION`: layer output after identity/ReLU;
- `OUTPUT`: final output variable exposed to the property layer.

Input vectors are created explicitly with `input_vector(name, size)`. Passing the same
tuple to multiple `NetworkEncoder.encode` calls means shared inputs; passing different
tuples means independent inputs. The encoder also rejects duplicate invocation ids so
two invocations never accidentally reuse intermediate variables.

## Dense layer semantics

For layer `l`, neuron `j`, with input expressions `a_i`:

```text
z[l,j] = sum_i(w[l,j,i] * a_i) + b[l,j]
```

The encoder emits an equality for `z[l,j]`, preserving the existing weight orientation:
weight row `j` contains the incoming weights of output neuron `j`.

## Activation semantics

Supported activations are exact:

- identity: `a[l,j] = z[l,j]`
- ReLU: `a[l,j] = max(z[l,j], 0)`

`SymbolicMax` gives zero for negative and zero pre-activations and the pre-activation
value for positive ones. No relaxation or approximation is inserted.

For the final layer, an explicit output variable is constrained equal to the final
activation variable. This lets property output references map to invocation id and
neuron index.

## Numeric replay helper

`evaluate_encoded_network` deterministically evaluates emitted equalities in their
generation order using Python floats. It is a test/debug aid, not a solver. Tests use it
to compare encoded networks against `NeuralNetwork.evaluate`.

## Property query encoding

`PropertyEncoder` validates the property, registers each declared input vector, and encodes
every `NetworkAssignment` with `result_name` as its invocation id and `input_name` as its
input vector. Assignment equality constraints are collected alongside the translated
precondition and postcondition.

The final query is:

```text
precondition AND assignment constraints AND NOT(postcondition)
```

`EncodedQuery` keeps the solver-independent violation expression and enough variable
metadata for translation and counterexample extraction. The Z3 backend converts
`SymbolicMax` to an exact `If` expression and numeric constants to real literals.
