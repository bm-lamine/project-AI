# NESAL-like property representation (MVP)

## Paper formulation

Section 3.2 of Xie, Kersting, and Neider defines a neuro-symbolic property as:

```text
{ phi_pre(x1, ..., xl) }
y1 <- h1(x1) and ... and yl <- hl(xl)
{ phi_post(x1, ..., xl, y1, ..., yl) }
```

Here each `hi` is the network under verification or a specification network, `x_i`
are input vectors, and `y_i` are output vectors. Section 4 reduces this to a
verification condition `phi_pre and phi_assign -> phi_post` and checks its negation.

## Our typed representation

`NeuroSymbolicProperty` keeps the three components distinct:

- `precondition`: `phi_pre`
- `assignments`: `phi_assign`, represented as explicit `NetworkAssignment` records
- `postcondition`: `phi_post`

`InputVariable` declarations give fixed vector sizes. Assignments consume one declared
input variable and declare one output variable; output dimensions are inferred from the
registered `NeuralNetwork`. Multiple assignments may share the same input variable, which
is essential for comparing NUV and specification network outputs on the same image.

Expressions are typed as `REAL` or `BOOLEAN`:

- real: `NumericConstant`, `InputVariableRef`, `NetworkOutputVariableRef`,
  `ArithmeticExpression`
- boolean: `BooleanConstant`, `Comparison`, `BooleanOperation`, `Implication`, `Negation`

Variable references are scalar components of declared vectors, for example
`InputVariableRef("x", 3)`. This keeps arithmetic typed and makes the encoder's variable
mapping explicit.

## Intended verification semantics

For a validated property `P`:

```text
phi_pre = P.precondition
phi_assign = conjunction of the encoded network equations for P.assignments
phi_post = P.postcondition

verification condition: phi_pre and phi_assign -> phi_post
violation query:        phi_pre and phi_assign and not(phi_post)
```

`Negation` can represent `not(phi_post)` without changing the AST. The solver layer conjoins
`phi_assign` from the network encoder; property representation does not embed network
equations inside Python callbacks.

## MVP simplifications

These are project choices, not claims about the full paper:

- No text parser; properties are built with dataclasses or tagged JSON objects.
- No quantifiers, function symbols, or arbitrary first-order formulas.
- No vector arithmetic or broadcasting; expressions address scalar components.
- No network chaining: assignments consume declared input variables only.
- No `argmax`; classification examples use explicit score thresholds or pairwise
  inequalities.
- No nonlinear arithmetic. Variable-variable multiplication, variable division, power,
  and XOR are present in operator enums only to be rejected explicitly by validation.
  Validation accepts scalar multiplication by a numeric constant and division by a
  nonzero numeric constant because these remain linear over the reals.
- No solver dependency in this layer.

`property_to_dict` provides JSON-compatible serialization for reproducible property
records. `property_to_json_dict` and `load_property` use a tagged schema for file input;
each input declaration, assignment, and expression has an explicit `kind` field. See
`examples/properties` for verified and violated fixtures.
