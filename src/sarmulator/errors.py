"""Public exception hierarchy for SARmulator."""


class SARmulatorError(Exception):
    """Base class for public SARmulator errors."""


class ConfigurationError(SARmulatorError, ValueError):
    """A physical or sampling configuration is invalid."""


class GeometryError(SARmulatorError, ValueError):
    """Scene geometry or coordinate frames are incompatible."""


class ProductTypeError(SARmulatorError, TypeError):
    """A processing algorithm received the wrong SAR product type."""


class UnsupportedPhysicsError(SARmulatorError, NotImplementedError):
    """The requested physical model is outside the implemented envelope."""


class ProcessingError(SARmulatorError, RuntimeError):
    """A signal-processing operation cannot produce a valid result."""
