class PropertyValidationError(ValueError):
    """Raised when a NESAL-like property is malformed or outside the MVP fragment."""


class UnsupportedOperatorError(PropertyValidationError):
    """Raised when an operator exists in the AST but is unsupported by the MVP."""
