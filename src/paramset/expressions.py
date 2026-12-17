"""Parsing strings into sympy expressions, and small exact-arithmetic helpers.
Nothing here knows about parameter sets."""

from __future__ import annotations

import io
import math
import keyword
import tokenize
from fractions import Fraction
from typing import Callable

import sympy as sp
from sympy.core.evalf import PrecisionExhausted
from sympy.printing.str import StrPrinter
from sympy.parsing.sympy_parser import (
    convert_xor,
    parse_expr,
    standard_transformations,
)

#: Functions usable in definition strings. A name is treated as one of these
#: only when it is called, e.g. gamma(x); otherwise it is a parameter, so
#: "gamma", "beta", "exp" etc. are fine as parameter names.
FUNCTIONS: dict[str, object] = {
    name: getattr(sp, name)
    for name in (
        "sqrt", "exp", "log",
        "sin", "cos", "tan", "cot", "sec", "csc",
        "sinh", "cosh", "tanh", "coth",
        "asin", "acos", "atan", "atan2", "asinh", "acosh", "atanh",
        "Abs", "sign", "Min", "Max", "floor", "ceiling", "Heaviside",
        "Rational", "erf", "erfc", "gamma",
        "besselj", "bessely", "besseli", "besselk",
    )
}  # fmt: skip
FUNCTIONS["ln"] = sp.log

#: Constants: always constants, so not usable as parameter names.
CONSTANTS: dict[str, object] = {"pi": sp.pi, "oo": sp.oo}

#: Keyword options of ParameterSet methods that also take parameter values as
#: keywords (evaluate(x, simplify=...), number(x, units=...), ...). A
#: parameter with one of these names couldn't be overridden by keyword.
OPTION_NAMES = frozenset({"simplify", "units", "args"})

_TRANSFORMS = standard_transformations + (convert_xor,)  # allow ^ for powers
_OPS = {"+", "-", "*", "/", "**", "^", "(", ")", ","}
_PREFIX = "ps__"  # internal names for symbols while parsing
_GLOBALS = {
    "Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational, "Symbol": sp.Symbol,
    "Add": sp.Add, "Mul": sp.Mul, "Pow": sp.Pow,
}  # fmt: skip


def check_name(name: str) -> None:
    """Raise ValueError unless ``name`` is usable as a parameter name."""
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"{name!r} is not a valid parameter name (use a Python identifier)")
    if keyword.iskeyword(name) or name in CONSTANTS:
        raise ValueError(f"'{name}' is reserved (a Python keyword or a constant)")
    if name in OPTION_NAMES:
        raise ValueError(f"'{name}' is reserved: it is a keyword option of ParameterSet methods")
    if name.startswith(_PREFIX):
        raise ValueError(f"names starting with {_PREFIX!r} are reserved")


def _no_names(name):
    raise ValueError(f"a value can't contain names ({name!r})")


def exact(value) -> sp.Expr:
    """An exact sympy number from a user-supplied value.

    * float           -> the exact fraction of its shortest decimal form
                         (0.916 -> 229/250), so later cancellation is exact;
    * numpy float32/16 -> likewise, at its own precision (float32 0.1 -> 1/10);
    * str             -> parsed safely: "1/3", "2.5e-3", "pi/180";
    * int, Fraction, sympy numbers -> as they are.
    """
    if isinstance(value, str):
        v = parse(value, _no_names)
        if not v.is_number:
            raise ValueError(f"{value!r} is not a number")
        return v
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(value, "ndim", 1) == 0 and dtype.kind == "f" and dtype.itemsize < 8:
        return sp.Rational(str(value))  # numpy prints the shortest repr at its precision
    try:
        v = sp.sympify(value, strict=True)  # strict: never eval a string form
    except sp.SympifyError:
        raise TypeError(f"not a number: {value!r}") from None
    if isinstance(v, sp.Float):
        return sp.Rational(repr(float(v)))
    return v


def exact_floats(expr: sp.Expr) -> sp.Expr:
    """Replace every Float inside an expression by its exact fraction."""
    floats = expr.atoms(sp.Float)
    return expr.xreplace({f: exact(f) for f in floats}) if floats else expr


def parse(text: str, symbol: Callable[[str], sp.Symbol], evaluate: bool = True) -> sp.Expr:
    """Parse an expression string: numbers, names, + - * / ^ ** ( ) and
    commas only (so loading a file can't run code). A name followed by "(" is
    a function from FUNCTIONS; pi and oo are constants; any other name
    becomes ``symbol(name)``. evaluate=False keeps the expression as written
    (no automatic cancellation)."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError) as e:
        raise ValueError(f"cannot parse {text!r}: {e}") from None
    toks = [t for t in toks if t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER)]
    out, local = [], {}
    for i, t in enumerate(toks):
        s = t.string
        if t.type == tokenize.NAME:
            if keyword.iskeyword(s):
                raise ValueError(f"cannot parse {text!r}: {s!r} is not allowed")
            called = i + 1 < len(toks) and toks[i + 1].string == "("
            if s in CONSTANTS:
                local[s] = CONSTANTS[s]
            elif called:
                if s not in FUNCTIONS:
                    raise ValueError(f"cannot parse {text!r}: unknown function {s!r}")
                local[s] = FUNCTIONS[s]
            else:
                local[_PREFIX + s] = symbol(s)
                s = _PREFIX + s
        elif t.type == tokenize.NUMBER:
            if s[-1] in "jJ":
                raise ValueError(f"cannot parse {text!r}: imaginary numbers are not allowed")
        elif not (t.type == tokenize.OP and s in _OPS):
            raise ValueError(f"cannot parse {text!r}: {s!r} is not allowed in an expression")
        out.append((t.type, s))
    if not out:
        raise ValueError("empty expression")
    code = tokenize.untokenize(out)
    try:
        expr = parse_expr(
            code, local_dict=local, global_dict=dict(_GLOBALS), transformations=_TRANSFORMS, evaluate=evaluate
        )
    except (SyntaxError, TypeError, NameError, tokenize.TokenError, AttributeError) as e:
        raise ValueError(f"cannot parse {text!r}: {e}") from None
    if evaluate:
        return exact_floats(sp.sympify(expr))
    with sp.evaluate(False):
        return exact_floats(expr)


class _Printer(StrPrinter):
    """str() that our parser reads back to the same expression: exp(1)
    instead of E, and no other sympy-only names."""

    def _print_Exp1(self, expr):
        return "exp(1)"

    def _print_ImaginaryUnit(self, expr):
        return "sqrt(-1)"


def to_text(expr: sp.Expr) -> str:
    """An expression as text that parse() reads back exactly."""
    return _Printer().doprint(expr)


def to_float(value: sp.Expr) -> float:
    """An exact sympy number -> the nearest float.

    Rationals are rounded correctly (via Fraction). Anything else is
    evaluated to 30 significant digits with sympy's strict mode, which raises
    rather than return digits it can't vouch for, then rounded to a float
    (within 1 ulp). A complex result raises ValueError."""
    if value.is_Rational:
        try:
            return float(Fraction(int(value.p), int(value.q)))
        except OverflowError:  # beyond the float range: rounds to +-inf
            return math.inf if value.p > 0 else -math.inf
    if value in (sp.oo, -sp.oo):
        return float(value)
    if value is sp.nan or value is sp.zoo:
        raise ValueError(f"result is undefined ({value})")
    try:
        v = value.evalf(30, strict=True)
    except PrecisionExhausted:
        raise ValueError(
            f"can't evaluate {value} reliably (probably an exact zero sympy can't "
            "prove); simplify the definition"
        ) from None
    re, im = v.as_real_imag()
    if im != 0:
        raise ValueError(f"result is complex: {v}")
    return float(re)


def tidy(expr: sp.Expr) -> sp.Expr:
    """Exact cancellation of a rational function, then numerator and
    denominator scaled so the denominator's constant term (or else its leading
    coefficient) is 1. Avoids huge integer coefficients once numbers are in."""
    n, d = sp.fraction(sp.cancel(expr))
    if d.is_number:
        return sp.expand(n / d)
    try:
        poly = sp.Poly(d, *sorted(d.free_symbols, key=str))
        c = poly.coeff_monomial(1) or poly.LC()
    except sp.PolynomialError:
        c = 1
    return sp.expand(n / c) / sp.expand(d / c)
