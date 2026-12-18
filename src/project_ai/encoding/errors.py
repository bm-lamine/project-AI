class EncodingError(ValueError):
    """Raised when a supported model cannot be encoded in the MVP fragment."""


class RegistryError(EncodingError):
    """Raised when symbolic variables are declared inconsistently."""


class DimensionMismatchError(EncodingError):
    """Raised when layer or input dimensions do not match."""


class UnsupportedLayerError(EncodingError):
    """Raised when a layer type is outside the supported fragment."""


class UnsupportedActivationError(EncodingError):
    """Raised when an activation is outside the supported fragment."""


class PropertyEncodingError(EncodingError):
    """Raised when a validated property cannot be encoded."""


class UnsupportedExpressionError(PropertyEncodingError):
    """Raised when an expression is outside the supported symbolic fragment."""
