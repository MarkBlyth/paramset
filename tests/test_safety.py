"""Guards against silent wrong answers: each test pins one edge case that
used to give a plausible but wrong result (or could have)."""

import dataclasses
import math
import random
import warnings

import mpmath
import numpy as np
import pytest
import sympy as sp

from paramset import (
    DimensionError,
    LayeringError,
    OffsetUnitWarning,
    ParameterError,
    ParameterSet,
    SingularityWarning,
    UnprovenWarning,
)
from paramset.expressions import exact, parse

pint = pytest.importorskip("pint")
ureg = pint.get_application_registry()


# ============================================= 1. angles: pi is exact
def test_degrees_are_exact_multiples_of_pi():
    ps = ParameterSet(units=True)
    ps.add("th", 180, units="degree")
    ps.add("w", 60, units="rpm")
    ps.add("A", 1, units="deg^2")
    assert ps["th"].value == sp.pi
    assert ps["w"].value == 2 * sp.pi
    assert ps["A"].value == sp.pi**2 / 32400
    assert ps.exact("sin(th)") == 0


def test_angle_cancellation_is_exact():
    ps = ParameterSet(units=True)
    ps.add("th", 180, units="degree")
    ps.add("h", units="1")
    assert ps.evaluate("h*sin(th) + 1") == 1.0
    ps.add("a", 90, units="degree")
    ps.add("b", 0.25, units="turn")
    assert ps.exact("a - b") == 0


def test_angle_round_trip_bit_exact():
    rng = random.Random(1)
    ps = ParameterSet(units=True, assume=None)
    ps.add("th", units="degree")
    for _ in range(50):
        x = float(f"{rng.randint(-10**6, 10**6)}e-3")
        ps.set("th", x)
        assert ps.number("th", "degree") == x
        mpmath.mp.dps = 60
        want = float(mpmath.mpf(repr(x)) * mpmath.pi / 180)
        assert ps.number("th") == want  # correctly rounded


# ============================== 2. offset temperatures (degC, degF)
def test_offset_units_warn_unless_marked_absolute():
    ps = ParameterSet(units=True)
    with pytest.warns(OffsetUnitWarning, match="278.15 K"):
        ps.add("dT", 5, units="degC")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ps.add("T_amb", 25, units="degC", absolute=True)
    assert ps.number("T_amb", "degC") == 25.0


def test_temperature_differences_in_delta_units():
    ps = ParameterSet(units=True)
    ps.add("dT", 5, units="delta_degC")
    ps.add("dF", 9, units="delta_degF")
    assert ps.exact("dT") == 5 and ps.exact("dF") == 5
    ps.define("rise", "dT + dF", units="K")
    assert ps.number("rise", "delta_degC") == 10.0


def test_derived_parameters_cannot_be_offset_temperatures():
    ps = ParameterSet(units=True)
    ps.add("T1", 30, units="degC", absolute=True)
    ps.add("T2", 20, units="degC", absolute=True)
    with pytest.raises(DimensionError, match="difference"):
        ps.define("dT", "T1 - T2", units="degC")
    ps.define("dT", "T1 - T2")
    assert ps.number("dT") == pytest.approx(10)
    with pytest.raises(DimensionError, match="difference"):
        ps.number("dT", "degC")  # would report 10 K as -263.15 degC
    with pytest.raises(DimensionError):
        ps.numbers(["dT"], units={"[temperature]": "degC"})
    assert ps.number("dT", "delta_degC") == 10.0
    assert ps.number("T1", "degC") == 30.0  # absolute base values are fine


def test_absolute_survives_files(tmp_path):
    ps = ParameterSet(units=True)
    ps.add("T", 25, units="degC", absolute=True)
    ps.save(tmp_path / "t.toml")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = ParameterSet.load(tmp_path / "t.toml")
    assert back.exact("T") == ps.exact("T")


# ===================== 3. changes re-check everything downstream
def test_redefinition_rechecks_dependents():
    ps = ParameterSet(units=True)
    ps.add("L", 1, units="m")
    ps.define("A", "L")
    ps.define("B", "A + L")
    ps.define("C", "2*B")
    with pytest.warns(UserWarning, match="redefining"), pytest.raises(DimensionError, match="breaks 'B'"):
        ps.define("A", "sqrt(L)")
    assert ps["A"].expr == ps.sym("L")  # rolled back
    ps.check()


def test_transitive_dependents_rechecked():
    ps = ParameterSet(units=True)
    ps.add("L", 1, units="m")
    ps.define("A", "L")
    ps.define("B", "2*A")
    ps.define("C", "B", units="m")  # C depends on A only through B
    with pytest.warns(UserWarning), pytest.raises(DimensionError, match="breaks 'C'"):
        ps.define("A", "L^2")


def test_declaring_units_rechecks_dependents():
    ps = ParameterSet(units=True)
    ps.add("L", 1, units="m")
    ps.define("y", "L + z")
    with pytest.raises(DimensionError, match="breaks 'y'"):
        ps.declare("z", units="s")
    assert ps["z"].units is None
    ps.declare("z", units="mm")


def test_adding_rechecks_layering_of_dependents():
    ps = ParameterSet()
    ps.define("y", "x", in_terms_of="grouped")  # x undefined: allowed for now
    with pytest.raises(LayeringError, match="breaks 'y'"):
        ps.add("x", 1)  # a base parameter, not in "grouped"


# ========================================== 4. files are faithful
def _round_trip(ps, tmp_path, ext=".toml"):
    path = tmp_path / f"p{ext}"
    ps.save(path)
    return ParameterSet.load(path)


@pytest.mark.parametrize("ext", [".toml", ".json"])
def test_non_decimal_values_round_trip_exactly(tmp_path, ext):
    ps = ParameterSet(units=True)
    ps.add("a", "1/3")
    ps.add("b", "2/7", units="mm")
    ps.add("c", 0.1)
    ps.add("d", 30, units="degree")
    ps.add("e", "pi/7")  # no units, value involving pi
    back = _round_trip(ps, tmp_path, ext)
    for n in "abcde":
        assert back[n].value == ps[n].value, n


def test_sympy_built_definitions_round_trip(tmp_path):
    ps = ParameterSet()
    x = ps.sym("x")
    ps.define("y", sp.E * x + sp.Heaviside(x - 1) + sp.gamma(x))
    ps.define("z", sp.exp(2) / x)
    back = _round_trip(ps, tmp_path)
    assert back["y"].expr == ps["y"].expr
    assert back["z"].expr == ps["z"].expr


def test_unsaveable_definition_refused_not_corrupted(tmp_path):
    ps = ParameterSet()
    ps.define("y", sp.zeta(ps.sym("x")))  # not a function the parser knows
    with pytest.raises(ParameterError, match="can't be saved faithfully"):
        ps.save(tmp_path / "p.toml")


@pytest.mark.parametrize(
    "text",
    [
        "x.__class__",
        "__import__('os').system('echo pwned')",
        "x[0]",
        "lambda: 1",
        "(lambda: 1)()",
        "x if x else 1",
        "open('f')",
        "2j",
        "x; y",
    ],
)
def test_loading_can_not_run_code(tmp_path, text):
    path = tmp_path / "evil.toml"
    path.write_text(f'[parameters]\ny = {{expr = "{text}"}}\n'.replace("'", "\\u0027"))
    with pytest.raises(ValueError):
        ParameterSet.load(path)
    path.write_text(f'[parameters]\ny = {{value = "{text}"}}\n'.replace("'", "\\u0027"))
    with pytest.raises((ValueError, TypeError)):
        ParameterSet.load(path)


@pytest.mark.parametrize("text", ["[1, 2][0]", "x % 3", "x < 1", "x == 1", "{}", "x @ y", "~x", "x // 2", "x & y"])
def test_only_arithmetic_grammar_accepted(text):
    with pytest.raises(ValueError, match="not allowed"):
        ParameterSet().define("z", text)


def test_string_values_are_numbers_only():
    assert exact("1/3") == sp.Rational(1, 3)
    assert exact("2.5e-3") == sp.Rational(1, 400)
    assert exact("pi/180") == sp.pi / 180
    with pytest.raises(ValueError):
        exact("x + 1")
    with pytest.raises(TypeError):
        exact(np.array([1.0, 2.0]))
    with pytest.raises(TypeError):
        exact(object())


# ===================================== 5. records can't be bypassed
def test_records_are_read_only():
    ps = ParameterSet()
    ps.add("L", 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ps["L"].value = 0.1
    with pytest.raises(dataclasses.FrozenInstanceError):
        ps["L"].kind = "derived"
    ps["L"].meta["note"] = "free-form metadata is still editable"
    assert ps.exact("L") == 1


# =========================== 6. option names can't shadow parameters
@pytest.mark.parametrize("name", ["simplify", "units", "args"])
def test_option_names_reserved(name):
    with pytest.raises(ValueError, match="reserved"):
        ParameterSet().add(name, 1)
    with pytest.raises(ValueError, match="reserved"):
        ParameterSet().define("y", f"2*{name}")


# ============================= 7. function() checks its arguments
def test_function_refuses_arguments_breaking_assumptions():
    ps = ParameterSet()
    ps.add("h")
    ps.define("y", "sqrt(h^2)")  # simplified to h, valid only for h > 0
    f = ps.function("y")
    assert f(2.0) == 2.0
    with pytest.raises(ValueError, match="positive"):
        f(-2.0)
    with pytest.raises(ValueError, match="positive"):
        f(np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="positive"):
        f(np.nan)


def test_function_checks_follow_the_assumption():
    ps = ParameterSet(assume="nonnegative")
    ps.add("h")
    assert ps.function("h + 1")(0.0) == 1.0
    ps = ParameterSet(assume="real")
    ps.add("h")
    assert ps.function("h + 1")(-1.0) == 0.0
    with pytest.raises(ValueError, match="real"):
        ps.function("h + 1")(1j)
    ps = ParameterSet(assume=None)
    ps.add("h")
    assert ps.function("sqrt(h^2)")(-2.0) == 2.0  # nothing assumed: Abs kept


def test_function_wrong_argument_count():
    ps = ParameterSet()
    ps.add("a")
    ps.add("b")
    with pytest.raises(TypeError, match="expected 2"):
        ps.function("a*b")(1.0)


# ============================= 8. cancelled singularities are flagged
def test_cancelled_zero_over_zero_warns():
    ps = ParameterSet(assume="nonnegative")
    ps.add("h", 0)
    ps.add("a", 2)
    ps.add("b", 3)
    with pytest.warns(SingularityWarning, match="limit"):
        assert ps.number("(h*a)/(h*b)") == pytest.approx(2 / 3)
    with pytest.warns(SingularityWarning):
        assert ps.number("(h^2 + h)/h") == 1.0
    with pytest.raises(ValueError, match="undefined"):
        ps.number("a/h")  # a genuine division by zero is an error


def test_singularity_through_derived_parameters():
    ps = ParameterSet(assume="nonnegative")
    ps.add("h", 0)
    ps.add("a", 2)
    ps.define("y", "h*a")
    ps.define("z", "y/h")
    with pytest.warns(SingularityWarning):
        assert ps.number("z") == 2.0


def test_singularity_at_nonzero_values():
    ps = ParameterSet()
    ps.add("a", 0.3)
    ps.add("b", 0.3)
    with pytest.warns(SingularityWarning):
        assert ps.number("(a^2 - b^2)/(a - b)") == 0.6


def test_no_singularity_warning_normally():
    ps = ParameterSet(assume="nonnegative")
    ps.add("h", 1)
    ps.add("a", 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ps.number("(h*a)/h") == 2.0
        ps.number("h - h")


# ========================== 9. equal() never claims more than it knows
def test_equal_proven():
    ps = ParameterSet()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ps.equal("sin(x)^2", "(1 - cos(2*x))/2")


def test_equal_unproven_but_true_warns():
    ps = ParameterSet()
    for a, b in [("erf(x) + erfc(x)", "1"), ("atan(x) + atan(1/x)", "pi/2")]:
        with pytest.warns(UnprovenWarning):
            assert ps.equal(a, b)


def test_equal_detects_tiny_differences():
    ps = ParameterSet()
    assert not ps.equal("x", "x*(1 + 10^-40)")
    assert not ps.equal("erf(x) + erfc(x)", "1 + 10^-40")
    assert not ps.equal("atan(x) + atan(1/x)", "pi/2 + 10^-50*x")
    assert not ps.equal("x", "y")


# ======================== 12. function names usable as parameter names
def test_function_names_as_parameters():
    ps = ParameterSet()
    ps.add("gamma", 1.4)
    ps.add("beta", 2)
    ps.add("exp", 3)
    ps.define("y", "gamma*gamma(beta) + exp*exp(0)")
    assert ps.exact("y") == sp.Rational(7, 5) + 3
    assert ps.latex("gamma") == r"\gamma"
    with pytest.raises(ValueError, match="unknown function"):
        ps.define("z", "nosuch(beta)")


def test_constants_stay_constants():
    ps = ParameterSet()
    assert parse("pi", ps.sym) == sp.pi
    with pytest.raises(ValueError):
        ps.add("pi", 3)


# ================================== 13. reduced-precision numpy floats
def test_numpy_float_precisions():
    assert exact(np.float32(0.1)) == sp.Rational(1, 10)
    assert exact(np.float16(0.1)) == sp.Rational(1, 10)
    assert exact(np.float64(0.1)) == sp.Rational(1, 10)
    assert exact(np.int64(3)) == 3
    ps = ParameterSet()
    ps.add("a", np.float32(0.3))
    ps.add("b", 0.3)
    assert ps.exact("a - b") == 0


def test_inf_and_nan_values():
    ps = ParameterSet(assume=None)
    ps.add("a", math.inf)
    assert ps.number("a") == math.inf
    with pytest.raises(ValueError):
        ps.add("b", math.nan)
