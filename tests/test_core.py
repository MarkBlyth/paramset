"""Core behaviour: no units, no files -- only sympy."""

import math

import numpy as np
import pytest
import sympy as sp

from paramset import (
    CycleError,
    LayeringError,
    NotNumericError,
    ParameterError,
    ParameterSet,
)


@pytest.fixture
def ps():
    ps = ParameterSet()
    ps.add("L", 0.1)
    ps.add("k", 15)
    ps.add("h")
    ps.define("Bi", "h*L/k")
    return ps


# ---------------------------------------------------------------- building
def test_add_and_define_return_symbols(ps):
    assert ps.sym("L") == sp.Symbol("L", positive=True)
    assert ps.add("x", 1) == ps.sym("x")
    assert ps.define("y", "2*x") == ps.sym("y")


def test_kinds_and_names(ps):
    assert ps["L"].is_base and ps["Bi"].is_derived
    assert ps.names() == ["L", "k", "h", "Bi"]
    assert ps.names(kind="derived") == ["Bi"]
    assert "Bi" in ps and "nope" not in ps
    assert len(ps) == 4 and list(ps) == ps.names()


def test_values_are_stored_exactly(ps):
    assert ps["L"].value == sp.Rational(1, 10)


def test_define_from_sympy_expression_and_symbols_namespace(ps):
    S = ps.symbols
    ps.define("R", 1 / (S.h * S.L))
    assert ps.equal("R", "1/(h*L)")
    # foreign symbols are mapped onto ours by name
    ps.define("R2", sp.Symbol("L") * 2)
    assert ps.number("R2") == pytest.approx(0.2)


def test_define_a_number(ps):
    ps.define("c", 3)
    assert ps.number("c") == 3.0


def test_order_of_definition_does_not_matter():
    ps = ParameterSet()
    ps.define("y", "2*x")  # x not yet defined
    assert ps.undefined() == ["x"]
    ps.add("x", 4)
    assert ps.number("y") == 8.0
    assert ps.undefined() == []


def test_changes_propagate(ps):
    ps.set("L", 0.2)
    assert ps.number("Bi", h=15) == pytest.approx(0.2)
    ps.define("Bi2", "2*Bi")
    with pytest.warns(UserWarning):
        ps.define("Bi", "h*L/(2*k)")
    assert ps.number("Bi2", h=15) == pytest.approx(0.2)  # cache cleared


def test_redefine_warns(ps):
    with pytest.warns(UserWarning, match="redefining"):
        ps.define("Bi", "h/k")


def test_cannot_mix_base_and_derived(ps):
    with pytest.raises(ParameterError):
        ps.define("L", "2")
    with pytest.raises(ParameterError):
        ps.add("Bi", 1)
    with pytest.raises(KeyError):
        ps.set("Bi", 1)


def test_cycles_are_rejected_and_rolled_back(ps):
    with pytest.raises(CycleError):
        ps.define("a", "a + 1")
    ps.define("a", "b")
    with pytest.raises(CycleError):
        ps.define("b", "2*a")
    assert "b" not in ps  # failed definition left no trace
    assert ps.number("a", b=3) == 3.0


@pytest.mark.parametrize("name", ["2x", "lambda", "pi", "a b", "", "simplify", "units", "args", "ps__x"])
def test_bad_names(name):
    with pytest.raises(ValueError):
        ParameterSet().add(name, 1)


def test_bad_expression():
    with pytest.raises(ValueError, match="cannot parse"):
        ParameterSet().define("y", "x +* 2")


def test_parsing_functions_and_caret():
    ps = ParameterSet()
    ps.add("x", 2)
    ps.define("y", "x^2 + sqrt(x^2) + ln(exp(x)) + Max(x, 1) + pi")
    assert ps.number("y") == pytest.approx(4 + 2 + 2 + 2 + math.pi)


def test_float_literals_in_expressions_are_exact():
    ps = ParameterSet()
    ps.define("y", "0.1*x")
    assert ps["y"].expr == sp.Rational(1, 10) * ps.sym("x")


# -------------------------------------------------------------- results
def test_evaluate_partial_and_full(ps):
    out = ps.evaluate("Bi")
    assert isinstance(out, sp.Expr) and out.free_symbols == {ps.sym("h")}
    assert ps.evaluate("Bi", h=30) == pytest.approx(0.2)
    assert isinstance(ps.evaluate("Bi", h=30), float)


def test_evaluate_expression_strings(ps):
    assert ps.evaluate("2*Bi + 1", h=15) == pytest.approx(1.2)


def test_overrides_do_not_stick(ps):
    ps.number("Bi", h=1, L=1)
    assert ps["h"].value is None and ps["L"].value == sp.Rational(1, 10)


def test_override_none_makes_value_symbolic(ps):
    out = ps.evaluate("Bi", h=30, L=None)
    assert out.free_symbols == {ps.sym("L")}


def test_override_errors(ps):
    with pytest.raises(KeyError):
        ps.evaluate("Bi", nope=1)
    with pytest.raises(ParameterError, match="derived"):
        ps.evaluate("Bi", Bi=1)


def test_override_undefined_names():
    ps = ParameterSet()
    ps.define("y", "2*x")
    assert ps.number("y", x=3) == 6.0


def test_number_raises_with_what_is_missing(ps):
    ps.define("z", "Bi * w")
    with pytest.raises(NotNumericError) as e:
        ps.number("z")
    assert e.value.unknowns == {"base_without_value": ["h"], "undefined": ["w"]}
    assert "h" in str(e.value) and "w" in str(e.value)


def test_unknowns(ps):
    assert ps.unknowns("Bi") == {"base_without_value": ["h"], "undefined": []}
    assert ps.unknowns("Bi", h=1) == {"base_without_value": [], "undefined": []}


def test_exact_cancellation_before_numbers():
    # h cancels symbolically, so a number comes out although h has none
    ps = ParameterSet()
    ps.add("h")
    ps.add("a", 3)
    ps.define("r", "(h*a + h)/h")
    assert ps.number("r") == 4.0


def test_numbers_returns_values_dict(ps):
    v = ps.numbers(["L", "k"])
    assert v == {"L": 0.1, "k": 15.0} and v.L == 0.1
    L, k = v.values()
    assert (L, k) == (0.1, 15.0)
    assert ps.numbers("L") == {"L": 0.1}


def test_numbers_default_is_everything_numeric(ps):
    assert set(ps.numbers()) == {"L", "k"}
    assert set(ps.numbers(h=1)) == {"L", "k", "h", "Bi"}


def test_numbers_unit_conversion_needs_units(ps):
    with pytest.raises(ParameterError, match="unit handling"):
        ps.number("L", "mm")
    assert ps.number("L", "declared") == 0.1  # harmless without units


def test_expand_and_simplify(ps):
    ps.define("Bi2", "Bi**2")
    L, h, k = ps.sym("L"), ps.sym("h"), ps.sym("k")
    assert ps.expand("Bi2") == (h * L / k) ** 2
    assert ps.simplify("sqrt(Bi2)") == h * L / k  # needs positivity


def test_equal(ps):
    assert ps.equal("Bi", "L*h/k")
    assert not ps.equal("Bi", "L/k")


def test_function_for_sweeps(ps):
    f = ps.function("Bi")
    assert f.args == ["h"]
    hs = np.array([15.0, 30.0])
    np.testing.assert_allclose(f(hs), [0.1, 0.2])
    np.testing.assert_allclose(f(h=hs), [0.1, 0.2])
    np.testing.assert_allclose(f([15.0, 30.0]), [0.1, 0.2])  # plain lists too
    np.testing.assert_allclose(f(h=(15.0, 30.0)), [0.1, 0.2])
    # keep a parameter with a value as an argument
    g = ps.function("Bi", args=["h", "L"])
    assert g(15, 0.2) == pytest.approx(0.2)
    with pytest.raises(NotNumericError):
        ps.function("Bi", args=["L"])


def test_assumptions():
    with pytest.raises(ValueError, match="assumption"):
        ParameterSet().add("x", -1)
    with pytest.raises(ValueError):
        ParameterSet().add("x", 0)
    ParameterSet(assume="nonnegative").add("x", 0)
    ps = ParameterSet(assume="real")
    ps.add("x", -2)
    assert ps.number("x") == -2.0
    assert ps.sym("x").is_real and ps.sym("x").is_positive is None


def test_assumption_violation_leaves_nothing_behind():
    ps = ParameterSet()
    with pytest.raises(ValueError):
        ps.add("x", -1)
    assert "x" not in ps


def test_update_and_with_values(ps):
    other = ps.with_values(h=30)
    assert other.number("Bi") == pytest.approx(0.2)
    assert ps["h"].value is None  # original untouched
    ps.update({"h": 30}, k=30)
    assert ps.number("Bi") == pytest.approx(0.1)


def test_copy_is_independent(ps):
    c = ps.copy()
    c.define("new", "2*L")
    c["L"].meta["x"] = 1
    assert "new" not in ps and ps["L"].meta == {}


def test_remove(ps):
    ps.remove("h")
    assert "h" in ps.undefined()
    assert ps.evaluate("Bi").free_symbols == {ps.sym("h")}


def test_declare_and_meta(ps):
    ps.declare("w", description="a width", latex="w_0")
    assert ps.undefined() == ["w"]
    ps.add("m", 2, bounds=(0, 5), uncertainty=0.1)
    assert ps["m"].meta == {"bounds": (0, 5), "uncertainty": 0.1}


def test_latex(ps):
    ps.declare("h", latex=r"h_\mathrm{s}")
    assert ps.latex("Bi") == r"\frac{L h_\mathrm{s}}{k}"
    assert "0.0" in ps.latex("Bi", "numeric")
    with pytest.raises(ValueError):
        ps.latex("Bi", "nope")


def test_repr(ps):
    assert "2 base" not in repr(ps) and "3 base, 1 derived" in repr(ps)


def _lines(text):
    return [line.rstrip() for line in text.splitlines()]


def test_pretty(ps):
    ps.define("R", "1/(h*L)")
    assert _lines(ps.pretty("R")) == ["     1", "R = ───", "    L⋅h"]
    assert _lines(ps.pretty("R", unicode=False)) == ["     1", "R = ---", "    L*h"]
    assert _lines(ps.pretty("Bi", "expanded")) == ["     L⋅h", "Bi = ───", "      k"]
    assert "0.333" in ps.pretty("R", "numeric", h=30)
    assert ps.pretty("L") == "L"  # a base name in definition mode is just itself
    assert ps.pretty("L", "numeric") == "L = 0.1"


def test_pretty_greek_and_modes():
    ps = ParameterSet()
    ps.add("gamma", 1.4)
    ps.define("c", "sqrt(gamma)")
    assert ps.pretty("c") == "c = √γ"
    assert ps.pretty("c", "numeric").startswith("c = 1.18")
    with pytest.raises(ValueError, match="numeric"):
        ps.pretty("c", "definition", gamma=2)
    with pytest.raises(ValueError, match="unknown mode"):
        ps.pretty("c", "nope")


def test_pprint(ps, capsys):
    ps.pprint("Bi")
    assert "Bi = " in capsys.readouterr().out


def test_latex_numeric_with_overrides(ps):
    assert ps.latex("Bi", "numeric", h=30) == "0.2"
