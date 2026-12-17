"""paramset -- track model parameters symbolically; substitute numbers when needed.

Core (needs only sympy)::

    from paramset import ParameterSet

    ps = ParameterSet()
    ps.add("L", 0.1)                 # base parameter with a value
    ps.add("h")                      # base parameter, no value yet
    ps.add("k", 15)
    ps.define("Bi", "h*L/k")         # derived parameter
    ps.evaluate("Bi")                # -> 0.00667*h   (symbolic until h has a value)
    ps.number("Bi", h=10)            # -> 0.0667      (float)

Optional extras, each costing nothing unless used:

* groups / layering  -- ``group=``, ``in_terms_of=`` on add/define
* units (Pint)       -- ``ParameterSet(units=True)``; paramset.units
* citations          -- ``source=`` on add/define; paramset.citations
* tables             -- ``ps.summary()``; paramset.report
* files              -- ``ps.save()``, ``ParameterSet.load()``; paramset.io
* anything else      -- extra keywords on add/define land in ``ps[name].meta``
"""

from .core import BASE, DERIVED, UNDEFINED, NumericFunction, Parameter, ParameterSet, Values
from .errors import (
    CycleError,
    DimensionError,
    LayeringError,
    NotNumericError,
    OffsetUnitWarning,
    ParameterError,
    SingularityWarning,
    UnprovenWarning,
)

__version__ = "0.1.0"

__all__ = [
    "ParameterSet",
    "Parameter",
    "Values",
    "NumericFunction",
    "BASE",
    "DERIVED",
    "UNDEFINED",
    "ParameterError",
    "CycleError",
    "LayeringError",
    "DimensionError",
    "NotNumericError",
    "OffsetUnitWarning",
    "SingularityWarning",
    "UnprovenWarning",
]
