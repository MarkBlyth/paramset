"""Exceptions raised by paramset. All are ValueErrors, so ``except ValueError``
catches every one of them."""

from __future__ import annotations


class ParameterError(ValueError):
    """Base class for paramset errors."""


class CycleError(ParameterError):
    """A parameter is (directly or indirectly) defined in terms of itself."""


class LayeringError(ParameterError):
    """A definition uses a parameter from a group its ``in_terms_of`` forbids."""


class DimensionError(ParameterError):
    """Units are inconsistent (only raised when unit handling is on)."""


class NotNumericError(ParameterError):
    """A number was asked for, but something still lacks a value."""

    def __init__(self, what, unknowns: dict[str, list[str]]):
        self.what = what
        self.unknowns = unknowns
        parts = []
        if unknowns.get("base_without_value"):
            parts.append("base parameters without values: " + ", ".join(unknowns["base_without_value"]))
        if unknowns.get("undefined"):
            parts.append("undefined names: " + ", ".join(unknowns["undefined"]))
        super().__init__(f"{what} is not numeric yet; it still needs " + "; ".join(parts))


class OffsetUnitWarning(UserWarning):
    """A value was given in degC/degF, which Pint treats as an absolute
    temperature. Pass absolute=True to say that's intended."""


class SingularityWarning(UserWarning):
    """A result is finite only because symbolic simplification cancelled a
    0/0 or division by zero that the definition as written contains."""


class UnprovenWarning(UserWarning):
    """equal() found two expressions equal at random exact points but
    couldn't prove it symbolically."""
