"""The core: a set of named parameters, each either

* **base**      -- an input, with a number or (for now) without one;
* **derived**   -- defined by an expression in other parameters;
* **undefined** -- a name used in an expression but not defined (yet). It
                   stays symbolic.

Definitions are resolved lazily, so the order of definition doesn't matter
and changes propagate. Results are symbolic (sympy) until every base
parameter involved has a number, then plain floats.

Everything else -- groups, units, citations, reports, files -- is optional
and costs nothing if unused.
"""

from __future__ import annotations

import dataclasses
import random
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import sympy as sp
from sympy.core.evalf import PrecisionExhausted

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
from .expressions import check_name, exact, exact_floats, parse, tidy, to_float, to_text

BASE, DERIVED, UNDEFINED = "base", "derived", "undefined"

_ASSUMPTIONS = {
    "positive": {"positive": True},
    "nonnegative": {"nonnegative": True},
    "real": {"real": True},
    None: {},
}

@dataclass(frozen=True)
class Parameter:
    """Everything known about one name. ``value`` is stored exactly, and in
    coherent SI when unit handling is on.

    Read-only: change things through ParameterSet.set/define/declare, which
    keep values exact and checked. (``meta`` is a free-form dict and may be
    edited directly.)"""

    name: str
    symbol: sp.Symbol
    kind: str = UNDEFINED  # BASE, DERIVED or UNDEFINED
    value: sp.Expr | None = None  # base only
    expr: sp.Expr | None = None  # derived only
    definition: str | None = None  # derived: the expression as written
    group: str | None = None
    in_terms_of: tuple[str, ...] | None = None  # derived: allowed groups
    units: str | None = None  # as declared
    latex: str | None = None
    description: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)
    raw: sp.Expr | None = field(default=None, repr=False, compare=False)  # definition, unevaluated

    @property
    def is_base(self) -> bool:
        return self.kind == BASE

    @property
    def is_derived(self) -> bool:
        return self.kind == DERIVED

    @property
    def is_defined(self) -> bool:
        return self.kind != UNDEFINED

    def _copy(self) -> "Parameter":
        return dataclasses.replace(self, meta=dict(self.meta))


def _upd(p: Parameter, **changes) -> None:
    """The one place records are changed (they are frozen to users)."""
    for k, v in changes.items():
        object.__setattr__(p, k, v)


class Values(dict):
    """A dict of name -> float that also allows attribute access (v.L)."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __dir__(self):
        return list(self) + list(super().__dir__())


class _Symbols:
    """ps.symbols.L -> the sympy Symbol for L, for building expressions."""

    def __init__(self, ps: "ParameterSet"):
        object.__setattr__(self, "_ps", ps)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self._ps.sym(name)

    def __dir__(self):
        return list(self._ps._params)


class NumericFunction:
    """A compiled numerical function of a parameter set's remaining symbols.
    Call it positionally in the order of ``.args``, or by keyword. Arguments
    are in internal units (SI when unit handling is on)."""

    def __init__(self, expr: sp.Expr, args: list[str], symbols: list[sp.Symbol], assume=None):
        self.expr = expr
        self.args = list(args)
        self.assume = assume
        self._f = sp.lambdify(symbols, expr, modules="numpy")

    def __call__(self, *args, **kwargs):
        if kwargs:
            missing = [a for a in self.args[len(args):] if a not in kwargs]
            if missing:
                raise TypeError(f"missing arguments: {', '.join(missing)}")
            extra = set(kwargs) - set(self.args)
            if extra:
                raise TypeError(f"unexpected arguments: {', '.join(sorted(extra))}")
            args = list(args) + [kwargs[a] for a in self.args[len(args):]]
        if len(args) != len(self.args):
            raise TypeError(f"expected {len(self.args)} arguments ({', '.join(self.args)}), got {len(args)}")
        args = [np.asarray(a) if isinstance(a, (list, tuple)) else a for a in args]  # lists work too
        self._check_args(args)
        return self._f(*args)

    def _check_args(self, args):
        """The expression was simplified assuming every symbol is e.g.
        positive; values that break that could give wrong answers (sqrt(h^2)
        -> h), so they are refused."""
        test = {
            "positive": lambda a: np.all(a > 0),
            "nonnegative": lambda a: np.all(a >= 0),
            "real": lambda a: np.isrealobj(a) or np.all(np.imag(a) == 0),
        }.get(self.assume)
        if test is None:
            return
        for name, a in zip(self.args, args):
            a = np.asarray(a)
            if not test(a):
                raise ValueError(
                    f"{name}: values must be {self.assume} (the expression was simplified assuming so)"
                )

    def __repr__(self):
        return f"NumericFunction({', '.join(self.args)})"


class ParameterSet:
    """A registry of symbolic parameters.

    units    : False (default) -- unit strings are just labels.
               True            -- Pint unit handling (see paramset.units).
               a Units object  -- Pint unit handling, configured.
    assume   : sympy assumption given to every symbol: "positive" (default;
               physical parameters usually are, and it lets sympy simplify
               sqrt(x**2) -> x), "nonnegative", "real" or None. Values that
               break it are refused.
    simplifier : applied to fully expanded expressions before numbers go in.
               sp.cancel is a much faster choice for rational expressions.
    """

    def __init__(self, *, units=False, assume: str | None = "positive", simplifier=sp.simplify):
        if assume not in _ASSUMPTIONS:
            raise ValueError(f"assume must be one of {list(_ASSUMPTIONS)}")
        self.units = _make_units(units)
        self.assume = assume
        self.simplifier = simplifier
        self._params: dict[str, Parameter] = {}
        self._cache: dict[sp.Expr, sp.Expr] = {}
        self.symbols = _Symbols(self)

    # ================================================================ build
    def add(
        self,
        name: str,
        value=None,
        *,
        units: str | None = None,
        group: str | None = BASE,
        latex: str | None = None,
        description: str | None = None,
        source: str | None = None,
        **meta,
    ) -> sp.Symbol:
        """Add a base parameter (a model input), with or without a number.

        ``value`` is a number in ``units`` or, with unit handling on, a Pint
        Quantity. Anything in ``meta`` is stored in ``ps[name].meta``.
        """
        if units is None and self.units is not None and self.units.is_quantity(value):
            units = f"{value.units:~}"
        with self._rollback(name):
            p = self._get(name)
            if p.is_derived:
                raise ParameterError(f"'{name}' is already derived; it can't also be base")
            _upd(p, kind=BASE, group=group)
            self._annotate(p, units, latex, description, source, meta)
            self.set(name, value)
            self._check_dependents(name)
        return p.symbol

    def define(
        self,
        name: str,
        expr,
        *,
        units: str | None = None,
        group: str | None = DERIVED,
        in_terms_of: str | Iterable[str] | None = None,
        latex: str | None = None,
        description: str | None = None,
        source: str | None = None,
        **meta,
    ) -> sp.Symbol:
        """Define (or redefine) a derived parameter by an expression: a
        string like "h*L/k", a number, or a sympy expression (e.g. built from
        ``ps.symbols``).

        in_terms_of : group name(s) the expression may use (a parameter
                      passes if its group *or* kind is listed; undefined names
                      always pass). Keeps a clean hierarchy. None: anything.
        units       : declared units; with unit handling on, checked against
                      the units implied by the expression.
        """
        if isinstance(in_terms_of, str):
            in_terms_of = (in_terms_of,)
        elif in_terms_of is not None:
            in_terms_of = tuple(in_terms_of)
        with self._rollback(name):
            p = self._get(name)
            if p.is_base:
                raise ParameterError(f"'{name}' is a base parameter; change its value with set()")
            e = self._to_expr(expr)
            if p.symbol in e.free_symbols:
                raise CycleError(f"'{name}' is defined in terms of itself")
            if p.is_derived:
                warnings.warn(f"redefining '{name}'", stacklevel=2)
            self._cache.clear()
            raw = parse(expr, self.sym, evaluate=False) if isinstance(expr, str) else e
            definition = expr if isinstance(expr, str) else to_text(e)
            _upd(p, kind=DERIVED, expr=e, raw=raw, group=group, in_terms_of=in_terms_of, definition=definition)
            self._annotate(p, units, latex, description, source, meta)
            self._check(p)
            self._check_dependents(name)
        return p.symbol

    def declare(
        self,
        name: str,
        *,
        units: str | None = None,
        latex: str | None = None,
        description: str | None = None,
        source: str | None = None,
        **meta,
    ) -> sp.Symbol:
        """Add or change metadata for any name, defined or not. Declaring
        units for an undefined name lets unit checks pass through it."""
        with self._rollback(name):
            p = self._get(name)
            self._annotate(p, units, latex, description, source, meta)
            if units is not None and self.units is not None and p.is_base and p.value is not None:
                warnings.warn(f"units of '{name}' changed; its stored SI value is unchanged", stacklevel=2)
            if units is not None:
                self._check_dependents(name)
        return p.symbol

    def set(self, name: str, value, units: str | None = None) -> None:
        """Give, change or (with None) remove a base parameter's number.
        ``units`` defaults to the declared ones."""
        p = self._params.get(name)
        if p is None or not p.is_base:
            raise KeyError(f"'{name}' is not a base parameter")
        _upd(p, value=None if value is None else self._internal(p, value, units))

    def update(self, values: Mapping[str, Any] | None = None, /, **kwargs) -> None:
        """Set several base values at once: ps.update(h=10, L=0.1)."""
        for name, value in {**(values or {}), **kwargs}.items():
            self.set(name, value)

    def remove(self, name: str) -> None:
        """Forget a parameter's definition or value; it becomes undefined
        (it stays symbolic wherever it's used)."""
        p = self[name]
        self._cache.clear()
        _upd(p, kind=UNDEFINED, value=None, expr=None, raw=None, definition=None, group=None, in_terms_of=None)

    # =============================================================== lookup
    def sym(self, name: str) -> sp.Symbol:
        """The sympy Symbol for a name (created, undefined, on first use)."""
        return self._get(name).symbol

    def __getitem__(self, name: str) -> Parameter:
        return self._params[name]

    def __contains__(self, name) -> bool:
        return name in self._params and self._params[name].is_defined

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self.names())

    def names(self, group: str | None = None, kind: str | None = None) -> list[str]:
        """Defined names, optionally only those in a group and/or of a kind
        ("base" or "derived")."""
        return [
            n
            for n, p in self._params.items()
            if p.is_defined and group in (None, p.group) and kind in (None, p.kind)
        ]

    def groups(self) -> list[str]:
        """Groups in use, in order of first appearance."""
        return list(dict.fromkeys(p.group for p in self._params.values() if p.is_defined and p.group))

    def undefined(self) -> list[str]:
        """Names used in a definition, or declared, but not defined."""
        used = {s.name for p in self._params.values() if p.expr is not None for s in p.expr.free_symbols}
        return sorted(
            n
            for n, p in self._params.items()
            if not p.is_defined and (n in used or p.units or p.latex or p.description or p.meta)
        )

    def __repr__(self):
        counts = {k: sum(p.kind == k for p in self._params.values()) for k in (BASE, DERIVED)}
        return (
            f"<ParameterSet: {counts[BASE]} base, {counts[DERIVED]} derived, "
            f"{len(self.undefined())} undefined; units {'on' if self.units else 'off'}>"
        )

    # ============================================================== results
    def expand(self, x) -> sp.Expr:
        """Fully symbolic: derived parameters replaced by their definitions
        all the way down, leaving base parameters and undefined names."""
        return self._resolve(self._to_expr(x))

    def simplify(self, x) -> sp.Expr:
        """expand(x), simplified. Cached until a definition changes."""
        e = self._to_expr(x)
        if e not in self._cache:
            self._cache[e] = self.simplifier(self.expand(e))
        return self._cache[e]

    def evaluate(self, x, /, *, simplify: bool = True, **overrides):
        """Value of a name or expression: a float (SI when unit handling is on)
        if nothing symbolic is left, otherwise a sympy expression in whatever
        still lacks a number.

        overrides : temporary values for base or undefined names, e.g.
                    ps.evaluate("Bi", h=10). None makes a base value symbolic.

        Numerics: the expression is expanded and simplified symbolically
        *before* numbers go in; numbers go in as exact fractions; the result
        is cancelled/simplified again exactly; only then is it rounded, once,
        to a float. So nothing cancels "almost" -- a symbol either cancels
        exactly or is genuinely still there -- and a float result is the
        exact value correctly rounded (to within 1 ulp if irrational).
        simplify=False skips the symbolic steps for speed.
        """
        out = self._substituted(x, simplify, overrides)
        if not out.free_symbols:
            return to_float(out)
        return out.evalf()

    def exact(self, x, /, units=None, **overrides) -> sp.Expr:
        """Like number(), but the exact sympy value (a Rational, or an exact
        expression such as sqrt(2)/10), before any rounding."""
        out = self._substituted(x, True, overrides)
        if out.free_symbols:
            raise NotNumericError(x, self.unknowns(x, **overrides))
        return self._convert_out(x, out, units)

    def number(self, x, /, units=None, **overrides) -> float:
        """Value of x as a float, or NotNumericError saying what's missing.

        units : None -- internal units (SI when unit handling is on);
                "declared" -- the units x was declared with, if any;
                a units string, e.g. "mm";
                a unit system, e.g. {"[length]": "mm", "[time]": "h"}.
        """
        return to_float(self.exact(x, units, **overrides))

    def numbers(self, names=None, /, units=None, **overrides) -> Values:
        """Several numbers at once, as a Values dict (attribute access too).
        The usual way for model code to pull in its parameters.

        names : list of names; or a mapping name -> units (None for the
                default); or None for every parameter that has a number.
        units : default units for all (see number()); a mapping may mix
                parameter names and dimensions: {"L": "mm", "[time]": "h"}.
        """
        if names is None:
            names = [n for n in self.names() if isinstance(self.evaluate(n, **overrides), float)]
        elif isinstance(names, str):
            names = [names]
        per_name = dict(names) if isinstance(names, Mapping) else {n: None for n in names}
        out = Values()
        for n, u in per_name.items():
            out[n] = self.number(n, u if u is not None else _units_for(n, units), **overrides)
        return out

    def quantity(self, x, /, units=None, **overrides):
        """number(x) as a Pint Quantity (unit handling must be on)."""
        U = self._need_units("quantity()")
        d = self.dims(x)
        if d is None:
            raise DimensionError(f"units of {x} are unknown; declare them")
        if units == "declared":
            p = self._params.get(x) if isinstance(x, str) else None
            units = p.units if p is not None and p.units else None
        unit = U.parse(U.format(d)) if units is None else U.target_unit(d, units)
        # converted exactly here, not by Pint's float arithmetic
        return U.ureg.Quantity(self.number(x, units, **overrides), unit)

    def unknowns(self, x, /, **overrides) -> dict[str, list[str]]:
        """What stands between x and a number."""
        ps = [self._params[s.name] for s in self._substituted(x, True, overrides).free_symbols]
        return {
            "base_without_value": sorted(p.name for p in ps if p.is_base),
            "undefined": sorted(p.name for p in ps if not p.is_defined),
        }

    def function(self, x, /, args: Iterable[str] | None = None, **overrides) -> NumericFunction:
        """What's left of x as a fast numerical (numpy) function of its
        remaining symbols, e.g. for sweeps. Pass ``args`` to fix their order
        or to keep a parameter that has a value as an argument."""
        if args is not None:
            args = list(args)
            overrides = {**{a: None for a in args if a in self and self[a].is_base}, **overrides}
        out = self._substituted(x, True, overrides)  # exact: lambdify keeps rationals exact as int/int
        names = args if args is not None else sorted(s.name for s in out.free_symbols)
        left = {s.name for s in out.free_symbols} - set(names)
        if left:
            raise NotNumericError(x, self.unknowns(x, **overrides))
        return NumericFunction(out, names, [self.sym(n) for n in names], self.assume)

    def equal(self, a, b, points: int = 8) -> bool:
        """Whether two names/expressions are identical once expanded.

        True if the difference simplifies to 0. If simplification can't
        decide (it isn't a complete decision procedure), the difference is
        evaluated exactly at ``points`` random positive rational points: any
        nonzero value means False; zero at all of them means True, with an
        UnprovenWarning."""
        d = self.simplifier(self.expand(a) - self.expand(b))
        if d == 0:
            return True
        syms = sorted(d.free_symbols, key=str)
        if not syms:
            return False  # a nonzero constant (simplify leaves numbers evaluated)
        rng = random.Random(f"{a}|{b}")
        for _ in range(points):
            vals = {s: sp.Rational(rng.randint(1, 997), rng.randint(1, 997)) for s in syms}
            v = d.xreplace(vals)
            if v.free_symbols or v.has(sp.nan, sp.zoo):
                return False
            if v.is_Rational:  # decided exactly
                if v != 0:
                    return False
                continue
            try:  # strict: a nonzero value is found to full relative precision,
                if v.evalf(30, strict=True) != 0:  # however small it is
                    return False
            except PrecisionExhausted:  # zero beyond sympy's working precision
                continue
        warnings.warn(
            f"{a} = {b}: equal at {points} random exact points, but not proven symbolically",
            UnprovenWarning,
            stacklevel=2,
        )
        return True

    # ================================================================ units
    def dims(self, x):
        """Pint dimensionality of a name or expression (None if unknown)."""
        return self._need_units("dims()").infer(self._to_expr(x), self._dims_of)

    def units_of(self, x, declared: bool = False) -> str | None:
        """Units of what evaluate(x) returns, e.g. 'W m^-2 K^-1' ('?' if
        unknown). declared=True gives a name's declared units if it has any.
        With unit handling off: the declared label, or None."""
        p = self._params.get(x) if isinstance(x, str) else None
        if self.units is None or (declared and p is not None and p.units):
            return p.units if p is not None else None
        return self.units.format(self.dims(x))

    # =============================================================== checks
    def check(self) -> None:
        """Re-check every definition: cycles, in_terms_of and (with unit
        handling) dimensions. Definitions are checked when made, but one made
        before the names it uses were defined is only fully checked here."""
        errors = []
        for p in self._params.values():
            if p.is_derived:
                try:
                    self._check(p)
                except ParameterError as e:
                    errors.append(e)
        _raise_all(errors)

    # ================================================================ other
    def latex(self, x, mode: str = "definition", **overrides) -> str:
        """LaTeX for a name or expression, using each parameter's latex=
        symbol. mode: 'definition' (as defined), 'expanded' (in base
        parameters), 'simplified' (in base parameters, simplified) or
        'numeric' (numbers substituted; overrides allowed)."""
        names = {p.symbol: p.latex for p in self._params.values() if p.latex}
        return sp.latex(self._shown(x, mode, overrides), symbol_names=names)

    def pretty(self, x, mode: str = "definition", unicode: bool = True, **overrides) -> str:
        """A name or expression drawn in 2-D text for terminals and logs
        (fractions stacked, powers raised, Greek names as letters), with the
        same modes as latex(). unicode=False gives plain ASCII."""
        e = self._shown(x, mode, overrides)
        if isinstance(x, str) and x.isidentifier() and e != self.sym(x):
            e = sp.Eq(self.sym(x), e, evaluate=False)  # label it: "R = ..."
        return sp.pretty(e, use_unicode=unicode, wrap_line=False)

    def pprint(self, x, mode: str = "definition", unicode: bool = True, **overrides) -> None:
        """Print pretty(x, ...)."""
        print(self.pretty(x, mode, unicode, **overrides))

    def _shown(self, x, mode, overrides):
        """The expression latex() and pretty() display."""
        if overrides and mode != "numeric":
            raise ValueError("values can only be substituted in mode='numeric'")
        if mode == "definition":
            p = self._params.get(x) if isinstance(x, str) else None
            return p.expr if p is not None and p.expr is not None else self._to_expr(x)
        if mode == "expanded":
            return self.expand(x)
        if mode == "simplified":
            return self.simplify(x)
        if mode == "numeric":
            e = self.evaluate(x, **overrides)
            return sp.Float(e) if isinstance(e, float) else e
        raise ValueError(f"unknown mode {mode!r}")

    def summary(self, group: str | None = None, units: str = "declared") -> str:
        """Plain-text table of the parameters (see paramset.report)."""
        from .report import table

        return table(self, "text", group=group, units=units)

    def copy(self) -> "ParameterSet":
        new = ParameterSet(units=self.units or False, assume=self.assume, simplifier=self.simplifier)
        new._params = {n: p._copy() for n, p in self._params.items()}
        return new

    def with_values(self, values: Mapping[str, Any] | None = None, /, **kwargs) -> "ParameterSet":
        """A copy with some base values changed."""
        new = self.copy()
        new.update(values, **kwargs)
        return new

    # files (see paramset.io)
    def to_dict(self) -> dict:
        from .io import to_dict

        return to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping, **options) -> "ParameterSet":
        from .io import from_dict

        return from_dict(data, **options)

    def save(self, path) -> None:
        from .io import save

        save(self, path)

    @classmethod
    def load(cls, path, **options) -> "ParameterSet":
        from .io import load

        return load(path, **options)

    # ============================================================ internals
    def _get(self, name: str) -> Parameter:
        p = self._params.get(name)
        if p is None:
            check_name(name)
            p = self._params[name] = Parameter(name, sp.Symbol(name, **_ASSUMPTIONS[self.assume]))
        return p

    @contextmanager
    def _rollback(self, name):
        """Restore a record (and forget a new one) if the block fails."""
        before = self._params[name]._copy() if name in self._params else None
        try:
            yield
        except BaseException:
            if before is None:
                self._params.pop(name, None)
            else:
                self._params[name] = before
            self._cache.clear()
            raise

    def _annotate(self, p, units, latex, description, source, meta):
        p.meta.update(meta)
        if units is not None:
            if self.units is not None:
                self.units.parse(units)  # fail early on a bad string
                if self.units.is_offset(units):
                    if p.is_derived:
                        raise DimensionError(
                            f"'{p.name}' is derived, so it can't be declared in {units} (a temperature "
                            "scale with an offset): a derived temperature is almost always a "
                            "difference; use K or delta_degC"
                        )
                    if not p.meta.get("absolute"):
                        warnings.warn(
                            f"'{p.name}' is in {units}, which means an absolute temperature "
                            f"(e.g. 5 {units} is stored as {float(self.units.to_si(5, units)):g} K). For a "
                            "temperature difference use K or delta_degC; if it is absolute, pass "
                            "absolute=True to say so.",
                            OffsetUnitWarning,
                            stacklevel=3,
                        )
            _upd(p, units=units)
        if latex is not None:
            _upd(p, latex=latex)
        if description is not None:
            _upd(p, description=description)
        if source is not None:
            _upd(p, source=source)

    def _internal(self, p: Parameter, value, units=None) -> sp.Expr:
        """A user-supplied value -> exact internal number."""
        if self.units is not None:
            v = self.units.to_si(value, units, declared=p.units, name=p.name)
        else:
            if units is not None and units != p.units:
                raise ParameterError(
                    f"can't convert '{p.name}' to {units!r}: unit handling is off "
                    "(use ParameterSet(units=True))"
                )
            if hasattr(value, "magnitude") and hasattr(value, "units"):
                raise ParameterError("got a Quantity, but unit handling is off (use ParameterSet(units=True))")
            v = exact(value)
        if not v.is_number:
            raise TypeError(f"value of '{p.name}' must be a number, not {value!r}")
        if v is sp.nan or v.has(sp.nan, sp.zoo):
            raise ValueError(f"value of '{p.name}' is undefined ({value!r})")
        bad = {
            "positive": lambda: not v.is_positive,
            "nonnegative": lambda: v.is_negative,
            "real": lambda: v.is_real is False,
        }.get(self.assume, lambda: False)()
        if bad:
            raise ValueError(
                f"'{p.name}' = {value} breaks the assumption '{self.assume}' this set "
                "gives its symbols; use ParameterSet(assume='nonnegative' | 'real' | None)"
            )
        return v

    def _to_expr(self, x) -> sp.Expr:
        if isinstance(x, Parameter):
            return x.symbol
        if isinstance(x, str):
            return self.sym(x) if x.isidentifier() else parse(x, self.sym)
        e = exact_floats(sp.sympify(x))
        # map foreign symbols (e.g. a plain sp.Symbol('x')) onto ours by name
        return e.xreplace({s: self.sym(s.name) for s in e.free_symbols})

    def _resolve(self, expr, stack=()):
        reps = {}
        for s in expr.free_symbols:
            p = self._params[s.name]
            if p.is_derived:
                if p.name in stack:
                    raise CycleError(" -> ".join(stack + (p.name,)))
                reps[s] = self._resolve(p.expr, stack + (p.name,))
        return expr.xreplace(reps)

    def _values(self, overrides) -> dict:
        vals = {p.symbol: p.value for p in self._params.values() if p.is_base}
        for name, v in overrides.items():
            p = self._params.get(name)
            if p is None:
                raise KeyError(f"unknown parameter '{name}'")
            if p.is_derived:
                raise ParameterError(
                    f"'{name}' is derived; override the base parameters it depends on, or redefine it"
                )
            vals[p.symbol] = None if v is None else self._internal(p, v)
        return {s: v for s, v in vals.items() if v is not None}

    def _substituted(self, x, simplify, overrides):
        e = self.simplify(x) if simplify else self.expand(x)
        vals = self._values(overrides)
        out = e.xreplace(vals)  # exact numbers only
        syms = out.free_symbols
        if not syms:
            if simplify:
                self._check_singular(x, vals, out)
            return out
        if out.is_rational_function(*syms):
            return tidy(out)  # exact cancellation of anything the numbers reveal
        return self.simplifier(out) if simplify else out

    def _raw(self, x):
        """x as written, derived parameters replaced by their definitions as
        written, with no automatic cancellation (so (h*a)/(h*b) keeps its h)."""
        if isinstance(x, str):
            e = self.sym(x) if x.isidentifier() else parse(x, self.sym, evaluate=False)
        else:
            e = self._to_expr(x)

        def resolve(expr):
            reps = {}
            for s in expr.free_symbols:
                p = self._params[s.name]
                if p.is_derived:
                    reps[s] = resolve(p.raw if p.raw is not None else p.expr)
            with sp.evaluate(False):
                return expr.xreplace(reps)

        return resolve(e)

    def _check_singular(self, x, vals, out):
        """Warn if the definition as written is undefined at these values
        (0/0, division by zero) although the simplified result is finite."""
        if out.has(sp.nan, sp.zoo):
            return  # undefined anyway; to_float reports it
        try:
            raw = self._raw(x).xreplace(vals)  # evaluates bottom-up, as written
        except (ZeroDivisionError, ValueError, TypeError):  # pragma: no cover
            return
        if raw.has(sp.nan, sp.zoo):
            warnings.warn(
                f"{x} is undefined at these values as written (0/0 or division by zero); "
                f"the result is its limit after symbolic cancellation, {out}",
                SingularityWarning,
                stacklevel=4,
            )

    def _dependents(self, name) -> list[Parameter]:
        """Derived parameters whose definitions use `name`, directly or not."""
        users: dict[str, set[str]] = {}
        for p in self._params.values():
            if p.is_derived:
                for s in p.expr.free_symbols:
                    users.setdefault(s.name, set()).add(p.name)
        seen, todo = [], [name]
        while todo:
            for u in sorted(users.get(todo.pop(), ())):
                if u not in seen and u != name:
                    seen.append(u)
                    todo.append(u)
        return [self._params[n] for n in seen]

    def _check_dependents(self, name) -> None:
        """Re-check everything downstream of `name` after it changed."""
        errors = []
        for q in self._dependents(name):
            try:
                self._check(q)
            except ParameterError as e:
                errors.append(type(e)(f"changing '{name}' breaks '{q.name}': {e}"))
        _raise_all(errors)

    def _need_units(self, what):
        if self.units is None:
            raise ParameterError(f"{what} needs unit handling: use ParameterSet(units=True)")
        return self.units

    def _dims_of(self, name, stack=()):
        p = self._params[name]
        if p.units is not None or not p.is_derived:
            return None if p.units is None else self.units.dims(p.units)
        if name in stack:
            raise CycleError(" -> ".join(stack + (name,)))
        return self.units.infer(p.expr, lambda n: self._dims_of(n, stack + (name,)))

    def _check(self, p: Parameter) -> None:
        if p.in_terms_of is not None:
            allowed = set(p.in_terms_of)
            bad = [
                q
                for s in p.expr.free_symbols
                if (q := self._params[s.name]).is_defined and q.group not in allowed and q.kind not in allowed
            ]
            if bad:
                raise LayeringError(
                    f"'{p.name}' may only use {sorted(allowed)} parameters, but uses "
                    + ", ".join(f"{b.name} ({b.group or b.kind})" for b in bad)
                )
        self._resolve(p.expr, stack=(p.name,))  # cycles
        if self.units is not None:
            inferred = self.units.infer(p.expr, lambda n: self._dims_of(n, (p.name,)))
            declared = self.units.dims(p.units)
            if None not in (inferred, declared) and inferred != declared:
                raise DimensionError(
                    f"'{p.name}' is declared as {p.units} but its definition "
                    f"has units {self.units.format(inferred)}"
                )

    def _convert_out(self, x, v: sp.Expr, units) -> sp.Expr:
        if units is None:
            return v
        p = self._params.get(x) if isinstance(x, str) else None
        if units == "declared":
            if p is None or p.units is None or self.units is None:
                return v
            units = p.units
        U = self._need_units("converting units")
        d = self.dims(x)
        if d is None:
            raise DimensionError(f"units of {x} are unknown, so it can't be converted; declare them")
        if U.is_offset(U.target_unit(d, units)) and (p is None or p.is_derived):
            raise DimensionError(
                f"{x} is derived, so it can't be given in {units} (a temperature scale with an "
                "offset): a derived temperature is almost always a difference; use K or delta_degC"
            )
        return U.from_si(v, d, units)


def _raise_all(errors):
    if len(errors) == 1:
        raise errors[0]
    if errors:
        types = {type(e) for e in errors}
        if len(types) == 1:  # keep the specific type when they agree
            raise types.pop()("; ".join(str(e) for e in errors))
        raise ParameterError("; ".join(f"{type(e).__name__}: {e}" for e in errors))


def _units_for(name, units):
    """The units to use for `name`, from numbers()'s `units` argument."""
    if not isinstance(units, Mapping):
        return units
    if name in units:
        return units[name]
    system = {k: v for k, v in units.items() if k.startswith("[")}
    return system or None


def _make_units(units):
    if units is False or units is None:
        return None
    from .units import Units  # Pint only imported when asked for

    if units is True:
        return Units()
    if isinstance(units, Units):
        return units
    raise TypeError("units must be True, False, or a paramset.units.Units")
