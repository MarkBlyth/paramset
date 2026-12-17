"""Optional unit handling, built on Pint.

Switch it on with ``ParameterSet(units=True)`` (or pass a configured
``Units`` object). Only then is Pint imported. With it on:

* values given with units (``units="mm"`` or a Pint Quantity) are converted
  to coherent SI on entry, exactly;
* dimensions of derived parameters are inferred from their definitions and
  checked against any declared units;
* numbers can be pulled out in any units (``ps.number("L", "mm")``), or in a
  custom unit system (``{"[length]": "mm", "[time]": "h"}``).
"""

from __future__ import annotations

import warnings
from fractions import Fraction
from functools import lru_cache
from typing import Callable, Mapping

import pint
import sympy as sp

from .errors import DimensionError
from .expressions import exact

#: Unit sets tried, in order, when writing a dimension as units: the first
#: set that expresses it exactly with integer powers wins. A one-unit set
#: matches any integer power of that unit. Pass your own to Units(display=...)
#: to suit your field.
DEFAULT_DISPLAY: tuple[tuple[str, ...], ...] = (
    ("W",), ("J",), ("N",), ("Pa",), ("V",), ("C",), ("ohm",), ("S",),
    ("F",), ("H",), ("T",), ("Wb",),
    ("m",), ("s",), ("kg",), ("K",), ("A",), ("mol",), ("cd",),
    ("W", "m", "K"), ("J", "kg", "K"), ("J", "mol", "K"), ("J", "m", "K"),
    ("W", "K"), ("kg", "m"), ("m", "s"), ("mol", "m"), ("kg", "mol"),
    ("Pa", "s"), ("A", "m"), ("V", "m"), ("S", "m"), ("ohm", "m"),
    ("C", "m"), ("C", "kg"), ("A", "h"), ("J", "m"), ("W", "m"),
)  # fmt: skip

_SI_BASE = ("kg", "m", "s", "K", "A", "mol", "cd")
_BASE_UNIT_OF_DIM = {
    "[mass]": "kg",
    "[length]": "m",
    "[time]": "s",
    "[temperature]": "K",
    "[current]": "A",
    "[substance]": "mol",
    "[luminosity]": "cd",
}


@lru_cache(maxsize=None)
def _exact_registry():
    """A Pint registry computing in Fractions, for exact conversion factors."""
    return pint.UnitRegistry(non_int_type=Fraction)


def _with_exact_pi(f: Fraction, reg) -> sp.Expr:
    """Pint defines pi as a 50-digit decimal, so a factor such as degree ->
    radian comes out as a 50-digit rational instead of pi/180, and sin(180
    degrees) isn't exactly 0. Find the power k of Pint's pi that makes
    f / pi**k a short rational, and put sympy's exact pi in its place."""
    P = Fraction(reg.Quantity(Fraction(1), "pi").to_base_units().magnitude)
    size = lambda q: q.numerator.bit_length() + q.denominator.bit_length()  # noqa: E731
    best_k, best = 0, f
    for k in (-3, -2, -1, 1, 2, 3):
        q = f / P**k
        if size(q) < size(best) and size(q) < 64:  # short: pi really was a factor
            best_k, best = k, q
    return sp.Rational(best) * sp.pi**best_k


class Units:
    """Unit support for a ParameterSet.

    registry : a pint.UnitRegistry; defaults to Pint's application registry,
               so Quantities made with ``pint.get_application_registry()``
               (or ``paramset.ureg``) can be passed straight in.
    display  : unit sets used to write SI units nicely (see DEFAULT_DISPLAY).
    """

    def __init__(self, registry=None, display=DEFAULT_DISPLAY):
        self.ureg = registry if registry is not None else pint.get_application_registry()
        self.display = [tuple(s) for s in display]
        self.dimensionless = self.ureg.dimensionless.dimensionality
        self._format_cache: dict = {}
        self._linear_cache: dict = {}

    # ------------------------------------------------------------ parsing --
    def parse(self, units):
        """'W m^-1 K^-1' etc. -> pint Unit; '', '1' or '-' -> dimensionless."""
        if units is None:
            return None
        if not isinstance(units, str):
            return self.ureg.Unit(units)
        if units.strip() in ("", "1", "-"):
            return self.ureg.dimensionless
        try:
            return self.ureg.Unit(units)
        except (pint.errors.UndefinedUnitError, AttributeError, ValueError) as e:
            raise DimensionError(f"unknown units {units!r}: {e}") from None

    def dims(self, units):
        """Dimensionality of a units string (None if units is None)."""
        u = self.parse(units)
        return None if u is None else u.dimensionality

    @staticmethod
    def is_quantity(value) -> bool:
        return isinstance(value, pint.Quantity)

    def is_offset(self, units) -> bool:
        """Whether units have an offset (degC, degF): absolute temperatures."""
        u = self.parse(units) if isinstance(units, str) or units is None else units
        return u is not None and not self.ureg.Quantity(1, u)._is_multiplicative

    # --------------------------------------------------------- conversion --
    def linear(self, unit) -> tuple[sp.Expr, sp.Expr]:
        """Exact (factor, offset) with SI value = factor * value + offset.
        offset is 0 except for offset units such as degC.

        Pint's own float arithmetic is not exact (it makes g/cm^3 ->
        999.9999999999999 kg/m^3), so factors come from a twin registry that
        computes with Fractions from Pint's decimal definitions. A unit that
        registry doesn't know (a custom definition) falls back to the float
        factor read as its shortest decimal, with a warning."""
        u = self.parse(unit) if isinstance(unit, str) else unit
        key = str(u)
        if key not in self._linear_cache:
            self._linear_cache[key] = self._linear(u)
        return self._linear_cache[key]

    def _linear(self, u):
        def si(x, reg):
            return reg.Quantity(x, str(u)).to_base_units().magnitude

        f0, f1 = si(0.0, self.ureg), si(1.0, self.ureg)
        try:
            reg = _exact_registry()
            e0, e1 = si(Fraction(0), reg), si(Fraction(1), reg)
            offset, factor = sp.Rational(e0), _with_exact_pi(e1 - e0, reg)
            # the twin must agree with the registry actually in use
            if abs(float(factor) - (f1 - f0)) <= 1e-12 * abs(f1 - f0) and abs(float(offset) - f0) <= 1e-12 * max(1, abs(f0)):
                return factor, offset
        except Exception:  # noqa: BLE001 - unknown to the twin registry
            pass
        warnings.warn(
            f"no exact conversion factor for {u}; using Pint's float factor "
            "(read as its shortest decimal)",
            stacklevel=4,
        )
        return exact(f1 - f0), exact(f0)

    def to_si(self, value, units=None, declared=None, name="value"):
        """A number in ``units`` (or a Quantity) -> exact sympy number in
        coherent SI. Checks the dimensions against ``declared`` units."""
        if self.is_quantity(value):
            mag, u = value.magnitude, value.units
        else:
            mag, u = value, self.parse(units if units is not None else declared)
        if u is None:  # nothing known about units: a plain number
            return exact(mag)
        if declared is not None and u.dimensionality != self.dims(declared):
            raise DimensionError(f"'{name}' has units {declared}, so it can't be given in {u:~}")
        factor, offset = self.linear(u)
        return exact(mag) * factor + offset

    def si_unit(self, dims):
        """The coherent SI unit with the given dimensionality."""
        u = self.ureg.dimensionless
        for dim, power in dims.items():
            if dim not in _BASE_UNIT_OF_DIM:
                raise DimensionError(f"no SI base unit known for {dim}")
            u = u * self.ureg.Unit(_BASE_UNIT_OF_DIM[dim]) ** power
        return u

    def target_unit(self, dims, target):
        """Resolve a requested unit: a units string, or a unit system given
        as a mapping like {'[length]': 'mm', '[time]': 'h'} (dimensions not
        mentioned stay SI)."""
        if isinstance(target, Mapping):
            u = self.ureg.dimensionless
            for dim, power in dims.items():
                base = target.get(dim, _BASE_UNIT_OF_DIM.get(dim))
                if base is None:
                    raise DimensionError(f"no unit given or known for {dim}")
                if self.dims(base) != self.ureg.Unit(_BASE_UNIT_OF_DIM[dim]).dimensionality:
                    raise DimensionError(f"{base!r} is not a unit of {dim}")
                u = u * self.parse(base) ** power
            return u
        u = self.parse(target)
        if u.dimensionality != dims:
            raise DimensionError(f"can't express [{self.format(dims)}] in {target!r}")
        return u

    def from_si(self, value: sp.Expr, dims, target) -> sp.Expr:
        """Exact SI value with the given dimensionality -> exact value in
        ``target`` (a units string or a unit system)."""
        factor, offset = self.linear(self.target_unit(dims, target))
        return (value - offset) / factor

    def from_si_exact(self, value: sp.Expr, units: str) -> sp.Expr:
        """Exact inverse of to_si (used to write values back out as they
        were entered)."""
        factor, offset = self.linear(units)
        return (value - offset) / factor

    # ---------------------------------------------------------- display ----
    def format(self, dims) -> str:
        """A dimension -> readable coherent SI units, e.g. 'W m^-2 K^-1';
        '1' if dimensionless, '?' if unknown (None)."""
        if dims is None:
            return "?"
        if dims == self.dimensionless:
            return "1"
        key = tuple(sorted(dims.items()))
        if key not in self._format_cache:
            self._format_cache[key] = self._format(dims)
        return self._format_cache[key]

    def _format(self, dims) -> str:
        unit_dims = {t: self.ureg.Unit(t).dimensionality for s in self.display for t in s}
        unit_dims.update({t: self.ureg.Unit(t).dimensionality for t in _SI_BASE})
        names = sorted({d for ud in unit_dims.values() for d in ud} | set(dims))
        target = sp.Matrix([sp.nsimplify(dims.get(n, 0)) for n in names])
        for units in self.display + [_SI_BASE]:
            A = sp.Matrix([[sp.nsimplify(unit_dims[t].get(n, 0)) for t in units] for n in names])
            try:
                sol, free = A.gauss_jordan_solve(target)
            except ValueError:  # not expressible in these units
                continue
            if free.shape[0] or (units is not _SI_BASE and not all(p.is_integer for p in sol)):
                continue
            powers = [(t, p) for t, p in zip(units, sol) if p != 0]
            powers.sort(key=lambda tp: bool(tp[1] < 0))  # positive powers first, else set order
            return " ".join(
                t + ("" if p == 1 else f"^{p}" if p.is_integer else f"^{float(p):g}")
                for t, p in powers
            )
        raise DimensionError(f"can't write {dims} in SI units")  # pragma: no cover

    # ------------------------------------------------------- inference -----
    def infer(self, expr, dims_of: Callable[[str], object]):
        """Dimensionality of a sympy expression, given dims_of(name) for its
        symbols (which may return None for 'unknown'). None if unknown."""
        D = self.dimensionless
        if expr.is_Symbol:
            return dims_of(expr.name)
        if expr.is_number:
            return D
        if expr.is_Add or isinstance(expr, (sp.Min, sp.Max, sp.Abs, sp.sign, sp.floor, sp.ceiling)):
            ds = [self.infer(a, dims_of) for a in expr.args]
            known = [d for d in ds if d is not None]
            if any(d != known[0] for d in known):
                raise DimensionError(
                    f"unlike dimensions in {expr}: "
                    + ", ".join(f"{a} [{self.format(d)}]" for a, d in zip(expr.args, ds))
                )
            if isinstance(expr, sp.sign):
                return D
            return None if None in ds else ds[0]
        if expr.is_Mul:
            out = D
            for a in expr.args:
                d = self.infer(a, dims_of)
                if d is None:
                    return None
                out = out * d
            return out
        if expr.is_Pow:
            base, exp = expr.args
            if self.infer(exp, dims_of) not in (D, None):
                raise DimensionError(f"exponent {exp} in {expr} is not dimensionless")
            db = self.infer(base, dims_of)
            if db is None or db == D:
                return db
            if not exp.is_number:
                raise DimensionError(f"{base} has dimensions but a symbolic exponent in {expr}")
            return db ** (int(exp) if exp.is_Integer else float(exp))
        # any other function (exp, log, sin, Bessel, ...) needs dimensionless arguments
        for a in expr.args:
            if self.infer(a, dims_of) not in (D, None):
                raise DimensionError(f"argument {a} of {expr.func.__name__} is not dimensionless")
        return D
