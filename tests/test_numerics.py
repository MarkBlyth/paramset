"""Numerical trustworthiness.

The guarantees, each tested below:

1. Nothing inexact ever enters: values, definitions and substituted results
   hold only exact numbers (Rationals, or exact expressions like sqrt(2)).
2. Cancellation is exact. A symbol that cancels -- symbolically, or only once
   numbers are in (including numbers that are equal only after unit
   conversion) -- disappears completely; it is never left behind with a
   1e-13 coefficient, and a genuinely tiny difference is never lost.
3. Rounding happens once, at the end: a rational result is the correctly
   rounded float, bit for bit; an irrational one is within 1 ulp.
4. Unit conversions are exact, in and out.
5. Every route to a number (simplified or not, number/numbers/quantity,
   files, function()) agrees.
"""

import math
import random
import warnings
from fractions import Fraction as Fr

import mpmath
import numpy as np
import pytest
import sympy as sp

from paramset import NotNumericError, ParameterSet
from paramset.expressions import to_float

pint = pytest.importorskip("pint")
ureg = pint.get_application_registry()


def assert_exact(e):
    """No floating-point numbers anywhere inside a sympy expression."""
    e = sp.sympify(e)
    assert not e.atoms(sp.Float), f"inexact number in {e}"


def assert_set_exact(ps):
    for p in ps._params.values():
        if p.value is not None:
            assert p.value.is_number, f"{p.name} = {p.value!r}"
            assert_exact(p.value)
        if p.expr is not None:
            assert_exact(p.expr)


# ===================================================== 1. nothing inexact
def test_float_inputs_become_exact_decimals():
    ps = ParameterSet()
    ps.add("a", 0.1)
    ps.add("b", 2.682)
    ps.add("c", 3.4e-4)
    ps.add("d", np.float64(0.916))
    ps.add("e", "1/3")  # strings give any exact rational
    ps.add("f", Fr(2, 7))
    assert [ps[n].value for n in "abcdef"] == [
        sp.Rational(1, 10), sp.Rational(2682, 1000), sp.Rational(34, 100000),
        sp.Rational(916, 1000), sp.Rational(1, 3), sp.Rational(2, 7),
    ]  # fmt: skip


def test_float_literals_in_definitions_become_exact():
    ps = ParameterSet()
    ps.define("y", "0.1*x + 1e-3")
    ps.define("z", 0.3 * sp.Symbol("x"))
    ps.define("w", sp.Float("0.7"))
    assert_set_exact(ps)
    assert ps["y"].expr == sp.Rational(1, 10) * ps.sym("x") + sp.Rational(1, 1000)


def test_showcase_is_exact_throughout():
    ps = _showcase()
    assert_set_exact(ps)
    for n in ps.names():
        assert_exact(ps._substituted(n, True, {}))
        assert_exact(ps._substituted(n, False, {}))


def test_unit_converted_values_are_exact():
    ps = ParameterSet(units=True)
    ps.add("rho", 2.682, units="g/cm^3")
    ps.add("m", 1.5, units="lb")
    ps.add("T", 25, units="degC", absolute=True)
    ps.add("E", 2, units="kWh")
    assert ps["rho"].value == 2682
    assert ps["m"].value == sp.Rational(3, 2) * sp.Rational(45359237, 10**8)
    assert ps["T"].value == sp.Rational(29815, 100)
    assert ps["E"].value == 7200000


# ================================================== 2. exact cancellation
def test_classic_decimal_cancellation():
    # 0.1 + 0.2 - 0.3 is 5.6e-17 in floats, so h would survive
    ps = ParameterSet()
    for n, v in [("a", 0.1), ("b", 0.2), ("c", 0.3)]:
        ps.add(n, v)
    ps.add("h")
    ps.define("z", "h*(a + b - c) + 1")
    assert ps.evaluate("z") == 1.0
    assert ps.unknowns("z") == {"base_without_value": [], "undefined": []}
    assert ps.evaluate("z", simplify=False) == 1.0


SAME_QUANTITY = [  # (value, units) pairs that are exactly equal
    ((2.682, "g/cm^3"), (2682, "kg/m^3")),
    ((113, "mm"), (0.113, "m")),
    ((2, "min"), (120, "s")),
    ((1.5, "kW"), (1500, "W")),
    ((1, "inch"), (2.54, "cm")),
    ((1, "lb"), (0.45359237, "kg")),
    ((25, "degC"), (298.15, "K")),
    ((32, "degF"), (0, "degC")),
    ((1, "mile/hour"), (0.44704, "m/s")),
    ((1, "kWh"), (3.6e6, "J")),
    ((1, "bar"), (1e5, "Pa")),
    ((1, "atm"), (101325, "Pa")),
    ((1, "nm"), (1e-9, "m")),
    ((1, "mA*h"), (3.6, "C")),
    ((1, "L"), (0.001, "m^3")),
    ((1, "g/L"), (1, "kg/m^3")),
    ((3.6, "km/h"), (1, "m/s")),
    ((0.916, "W/m/K"), (0.916, "W m^-1 K^-1")),
    ((1, "kcal"), (4184, "J")),
]


@pytest.mark.parametrize("a, b", SAME_QUANTITY, ids=lambda x: str(x))
def test_values_equal_after_unit_conversion_cancel_exactly(a, b):
    ps = ParameterSet(units=True, assume=None)
    ps.add("a", a[0], units=a[1], absolute=True)
    ps.add("b", b[0], units=b[1], absolute=True)
    ps.add("h", units=f"({b[1]})^-1" if "deg" not in b[1] and b[1] != "K" else "K^-1")
    assert ps.exact("a - b") == 0
    for expr, want in [
        ("h*(a - b) + 1", 1.0),
        ("exp(h*(a - b))", 1.0),
        ("sqrt(h^2*(a - b)^2 + 4)", 2.0),
        ("(h*a + 1)/(h*b + 1)", 1.0),
    ]:
        assert ps.evaluate(expr) == want, expr
        assert ps.unknowns(expr)["base_without_value"] == []
    # and as Quantities
    ps.update(a=ureg.Quantity(a[0], a[1]), b=ureg.Quantity(b[0], b[1]))
    assert ps.exact("a - b") == 0


def test_quantity_inputs_cancel_with_plain_inputs():
    ps = ParameterSet(units=True)
    ps.add("a", 1 * ureg.inch)
    ps.add("b", 2.54, units="cm")
    ps.add("h", units="m^-1")
    assert ps.evaluate("h*(a - b) + 1") == 1.0


def test_symbolic_cancellation_needs_no_value():
    ps = _showcase()
    # the temperature excess cancels from eps_f exactly, so it isn't needed
    no_temps = dict(T_b=None, T_inf=None)
    assert ps.unknowns("eps_f", **no_temps) == {"base_without_value": ["h"], "undefined": []}
    assert isinstance(ps.evaluate("eps_f", h=10, **no_temps), float)


def test_genuinely_tiny_differences_survive():
    ps = ParameterSet()
    ps.add("a", 10**20 + 1)
    ps.add("b", 10**20)
    ps.add("c", "100000000000000000001/1000000000000000000000")  # 0.1 + 1e-21
    ps.add("d", 0.1)
    ps.add("h")
    # in floats both differences are exactly 0
    assert ps.evaluate("a - b") == 1.0
    assert ps.exact("c - d") == sp.Rational(1, 10**21)
    assert ps.number("(c - d)*1e21") == 1.0
    # so h genuinely remains
    assert ps.unknowns("h*(c - d) + 1")["base_without_value"] == ["h"]


def test_cancellation_with_overrides():
    ps = ParameterSet(units=True)
    ps.add("a", 2.682, units="g/cm^3")
    ps.add("b", units="kg/m^3")
    ps.add("h", units="m^3/kg")
    assert ps.evaluate("h*(a - b) + 1", b=2682) == 1.0
    assert ps.evaluate("h*(a - b) + 1", b=2682 * ureg("kg/m^3")) == 1.0


def test_numbers_that_only_cancel_inside_a_function():
    ps = ParameterSet(assume="real")
    ps.add("a", 0.1)
    ps.add("b", 0.2)
    ps.add("c", 0.3)
    ps.add("h")
    assert ps.evaluate("log(exp(h*(a + b - c)))") == 0.0
    assert ps.evaluate("sin(h*(a + b - c))^2 + cos(h*(c - a - b))^2") == 1.0
    assert ps.evaluate("Max(h*(a + b - c), 0) + 1") == 1.0


def test_cancellation_only_polynomial_division_reveals():
    # (a h^2 + b h)/(c h^2 + d h) is generically a function of h, but with
    # a = 2c and b = 2d (true only of the numbers) it is exactly 2
    ps = ParameterSet()
    for n, v in dict(a=0.6, b=1.4, c=0.3, d=0.7).items():
        ps.add(n, v)
    ps.add("h")
    ps.define("r", "(a*h^2 + b*h)/(c*h^2 + d*h)")
    assert ps.unknowns("r")["base_without_value"] == []
    assert ps.evaluate("r") == 2.0
    assert ps.evaluate("r", simplify=False) == 2.0
    # and when it isn't exact, h stays
    assert ps.unknowns("r", b=1.4000000001)["base_without_value"] == ["h"]


def test_large_rational_function_cancels_exactly():
    # a resistance network: the same total written two ways, with values that
    # make several terms cancel only numerically
    ps = ParameterSet()
    vals = dict(R1=0.1, R2=0.2, R3=0.3, k=0.7)
    for n, v in vals.items():
        ps.add(n, v)
    for n in ("h", "g", "x"):
        ps.add(n)
    ps.define("Rs", "R1 + R2 + 1/h")
    ps.define("Rp", "1/(1/(R3 + 1/h))")
    ps.define("ratio", "(Rs - 1/h)*(g + x)/((R3)*(g + x)) + k*h*(R1 + R2 - R3)")
    assert ps.evaluate("ratio") == 1.0
    assert ps.evaluate("Rs - Rp") == 0.0


# ======================================================== 3. correct rounding
def _rand_decimal(rng):
    """A random decimal string with up to 12 significant digits."""
    digits = rng.randint(1, 10**rng.randint(1, 12))
    return f"{digits}e{rng.randint(-15, 15)}"


def test_rational_results_are_correctly_rounded():
    rng = random.Random(20261217)
    ps = ParameterSet()
    names = "abcde"
    for n in names:
        ps.add(n)
    ps.define("r", "(a*b + c)/(d + e) - a/d")
    for _ in range(200):
        vals = {n: _rand_decimal(rng) for n in names}
        F = {n: Fr(v) for n, v in vals.items()}
        want = float((F["a"] * F["b"] + F["c"]) / (F["d"] + F["e"]) - F["a"] / F["d"])
        got = ps.number("r", **{n: float(v) for n, v in vals.items()})
        assert got == want, vals  # bit for bit


def test_catastrophic_cancellation_in_floats_is_avoided():
    ps = ParameterSet()
    ps.add("a", 10**16 + 1)
    ps.add("b", 10**16)
    ps.add("c", 0.1)
    assert (float(10**16 + 1) - float(10**16)) * 0.1 != 0.1  # floats get this wrong
    assert ps.number("(a - b)*c") == 0.1
    ps.add("big", 1e300)
    ps.add("one", 1)
    assert ps.number("(big + one - big)") == 1.0


def test_extreme_magnitudes():
    ps = ParameterSet()
    ps.add("x", 1e-300)
    ps.add("y", 1e300)
    assert ps.number("x*x*y*y") == 1.0  # intermediate 1e-600 would underflow
    assert ps.number("y*y/(y*y)") == 1.0  # intermediate 1e600 would overflow
    assert ps.number("x*x") == 0.0  # underflows only in the final rounding
    assert ps.number("y*y") == math.inf


IRRATIONAL = [
    ("sqrt(a) - sqrt(b)", lambda a, b: mpmath.sqrt(a) - mpmath.sqrt(b)),
    ("exp(a/b) - 1", lambda a, b: mpmath.exp(a / b) - 1),
    ("log(a/b)", lambda a, b: mpmath.log(a / b)),
    ("sin(pi*a/b)", lambda a, b: mpmath.sin(mpmath.pi * a / b)),
    ("besselj(0, a/b)", lambda a, b: mpmath.besselj(0, a / b)),
    ("erf(a/b - 1)", lambda a, b: mpmath.erf(a / b - 1)),
    ("atan(a) - atan(b)", lambda a, b: mpmath.atan(a) - mpmath.atan(b)),
]


@pytest.mark.parametrize("expr, ref", IRRATIONAL, ids=[e for e, _ in IRRATIONAL])
def test_irrational_results_within_one_ulp(expr, ref):
    rng = random.Random(expr)
    ps = ParameterSet()
    ps.add("a")
    ps.add("b")
    mpmath.mp.dps = 60
    for _ in range(25):
        b = Fr(rng.randint(1, 10**9), rng.randint(1, 10**6))
        a = b * (1 + Fr(rng.randint(-1000, 1000), 10**rng.randint(3, 12)))  # often a ~ b
        want = ref(mpmath.mpf(a.numerator) / a.denominator, mpmath.mpf(b.numerator) / b.denominator)
        got = ps.number(expr, a=str(a), b=str(b))
        assert abs(got - float(want)) <= math.ulp(float(want)), (expr, a, b, got, want)


def test_to_float_refuses_what_it_cannot_vouch_for():
    with pytest.raises(ValueError, match="complex"):
        to_float(sp.sqrt(-2))
    with pytest.raises(ValueError, match="undefined"):
        to_float(sp.nan)
    assert to_float(sp.Rational(1, 3)) == 1 / 3
    assert to_float(-sp.oo) == -math.inf


def test_complex_results_raise():
    ps = ParameterSet(assume="real")
    ps.add("x", -4)
    with pytest.raises(ValueError, match="complex"):
        ps.number("sqrt(x)")


# ============================================================= 4. units
ROUND_TRIP = ["mm", "g/cm^3", "lb", "inch", "degC", "degF", "kWh", "mA*h", "mile/hour", "bar", "min", "um"]


@pytest.mark.parametrize("unit", ROUND_TRIP)
def test_unit_round_trip_is_bit_exact(unit):
    rng = random.Random(unit)
    ps = ParameterSet(units=True, assume=None)
    ps.add("v", units=unit, absolute=True)
    for _ in range(50):
        x = float(_rand_decimal(rng))
        ps.set("v", x)
        assert ps.number("v", "declared") == x
        assert ps.number("v", unit) == x
        assert ps.quantity("v", unit).magnitude == x


def test_conversion_out_is_correctly_rounded():
    ps = ParameterSet(units=True)
    ps.add("L", 113, units="mm")
    ps.add("t", 7, units="min")
    assert ps.number("L", "inch") == float(Fr(113, 1000) / Fr(254, 10000))
    assert ps.number("L", "ft") == float(Fr(113, 1000) / Fr(3048, 10000))
    assert ps.number("t", "h") == float(Fr(7, 60))
    v = ps.numbers(["L", "t"], units={"[length]": "inch", "[time]": "h"})
    assert v == {"L": float(Fr(113, 1000) / Fr(254, 10000)), "t": float(Fr(7, 60))}
    assert ps.exact("L", "inch") == sp.Rational(113, 1000) / sp.Rational(254, 10000)


def test_offset_temperatures_exact():
    ps = ParameterSet(units=True)
    ps.add("T", 98.6, units="degF", absolute=True)
    assert ps.exact("T", "degC") == 37
    assert ps.number("T", "degC") == 37.0


def test_unknown_custom_unit_falls_back_with_warning():
    reg = pint.UnitRegistry()
    reg.define("smoot = 1.7018 * meter")
    from paramset.units import Units

    ps = ParameterSet(units=Units(registry=reg))
    with pytest.warns(UserWarning, match="no exact conversion"):
        ps.add("bridge", 364.4, units="smoot")
    assert ps["bridge"].value == sp.Rational("364.4") * sp.Rational("1.7018")


def test_no_warnings_for_standard_units():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ps = ParameterSet(units=True)
        for i, (_, (v, u)) in enumerate(SAME_QUANTITY):
            ps.add(f"p{i}", v, units=u, absolute=True)


# ================================================= 5. all routes agree
def test_simplified_and_unsimplified_routes_agree_bit_for_bit():
    ps = _showcase()
    vals = dict(h=10)
    for n in ps.names():
        a = ps.evaluate(n, **vals)
        b = ps.evaluate(n, simplify=False, **vals)
        assert isinstance(a, float) and a == b, n


def test_definition_order_does_not_change_results():
    rows = [("a", "b*c"), ("b", "c + d"), ("c", "d/e")]
    exact_results = []
    for order in (rows, rows[::-1]):
        ps = ParameterSet()
        for n, e in order:
            ps.define(n, e)
        ps.add("d", 0.3)
        ps.add("e", 0.7)
        exact_results.append(ps.exact("a"))
    assert exact_results[0] == exact_results[1] == sp.Rational(3, 7) * (sp.Rational(3, 7) + sp.Rational(3, 10))


def test_function_agrees_with_number():
    ps = _showcase()
    f = ps.function("q_fin")
    assert f.args == ["h"]
    assert_exact(f.expr)
    for h in [1.0, 37.5, 1000.0, 1e6]:
        assert f(h) == pytest.approx(ps.number("q_fin", h=h), rel=4e-16)


def test_files_preserve_exact_values(tmp_path):
    ps = ParameterSet(units=True)
    for i, (_, (v, u)) in enumerate(SAME_QUANTITY):
        ps.add(f"p{i}", v, units=u, absolute=True)
    for ext in (".json", ".toml"):
        ps.save(tmp_path / f"p{ext}")
        back = ParameterSet.load(tmp_path / f"p{ext}")
        for n in ps.names():
            assert back[n].value == ps[n].value, (ext, n)


def test_not_numeric_is_an_error_not_a_guess():
    ps = ParameterSet()
    ps.add("h")
    ps.add("a", 1)
    with pytest.raises(NotNumericError):
        ps.number("a + 1e-30*h")
    with pytest.raises(NotNumericError):
        ps.exact("a + 1e-30*h")


# ----------------------------------------------------------------- helpers
def _showcase():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "examples" / "04_showcase.py"
    spec = importlib.util.spec_from_file_location("showcase_numerics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build()
