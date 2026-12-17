"""Optional unit handling (Pint)."""

import pytest
import sympy as sp

pint = pytest.importorskip("pint")

from paramset import DimensionError, ParameterError, ParameterSet  # noqa: E402
from paramset.units import Units  # noqa: E402

ureg = pint.get_application_registry()


@pytest.fixture
def ps():
    ps = ParameterSet(units=True)
    ps.add("L", 113, units="mm")
    ps.add("k", 15, units="W m^-1 K^-1")
    ps.add("h", units="W m^-2 K^-1")
    ps.add("rho", 2.682, units="g/cm^3")
    ps.add("cp", 887, units="J kg^-1 K^-1")
    ps.add("t", 2, units="min")
    ps.define("Bi", "h*L/k", units="1")
    ps.define("alpha", "k/(rho*cp)")
    return ps


def test_values_converted_to_si_exactly(ps):
    assert ps["L"].value == sp.Rational(113, 1000)
    assert ps.number("L") == 0.113
    assert ps.number("rho") == pytest.approx(2682)
    assert ps.number("t") == 120.0


def test_number_in_requested_units(ps):
    assert ps.number("L", "mm") == pytest.approx(113)
    assert ps.number("L", "declared") == pytest.approx(113)
    assert ps.number("alpha", "mm^2/s") == pytest.approx(15 / (2682 * 887) * 1e6)
    assert ps.number("Bi", h=10) == pytest.approx(10 * 0.113 / 15)
    with pytest.raises(DimensionError):
        ps.number("L", "s")


def test_unit_system(ps):
    v = ps.numbers(["L", "alpha", "t"], units={"[length]": "mm", "[time]": "h"})
    assert v.L == pytest.approx(113)
    assert v.t == pytest.approx(2 / 60)
    assert v.alpha == pytest.approx(15 / (2682 * 887) * 1e6 * 3600)


def test_numbers_mapping_mixes_names_and_dims(ps):
    v = ps.numbers(["L", "t"], units={"L": "cm", "[time]": "s"})
    assert v == pytest.approx({"L": 11.3, "t": 120.0})
    v = ps.numbers({"L": "m", "t": "min", "k": None})
    assert v == pytest.approx({"L": 0.113, "t": 2.0, "k": 15.0})


def test_quantity(ps):
    q = ps.quantity("alpha")
    assert q.units == ureg.Unit("m^2/s")
    assert ps.quantity("L", "declared").to("mm").magnitude == pytest.approx(113)
    assert ps.quantity("t", "s").magnitude == pytest.approx(120)


def test_quantities_as_input(ps):
    ps.set("h", 0.01 * ureg.kW / ureg.m**2 / ureg.K)
    assert ps.number("h") == pytest.approx(10)
    ps.add("w", 5 * ureg.cm)
    assert ps["w"].units == "cm" and ps.number("w") == pytest.approx(0.05)
    assert ps.number("Bi", h=20 * ureg.W / ureg.m**2 / ureg.K) == pytest.approx(20 * 0.113 / 15)


def test_set_in_other_units(ps):
    ps.set("L", 0.2, units="m")
    assert ps.number("L", "mm") == pytest.approx(200)
    with pytest.raises(DimensionError):
        ps.set("L", 1, units="s")


def test_override_values_are_in_declared_units(ps):
    assert ps.number("L", L=100) == pytest.approx(0.1)


def test_units_display(ps):
    assert ps.units_of("k") == "W m^-1 K^-1"
    assert ps.units_of("h") == "W m^-2 K^-1"
    assert ps.units_of("alpha") == "m^2 s^-1"
    assert ps.units_of("rho") == "kg m^-3"
    assert ps.units_of("cp") == "J kg^-1 K^-1"
    assert ps.units_of("L/k") == "m^2 K W^-1"
    assert ps.units_of("Bi") == "1"
    assert ps.units_of("rho", declared=True) == "g/cm^3"


def test_custom_display_sets():
    ps = ParameterSet(units=Units(display=[("N",), ("kg", "m", "s")]))
    ps.add("F", 1, units="N")
    ps.add("E", 1, units="J")
    assert ps.units_of("F") == "N"
    assert ps.units_of("E") == "kg m^2 s^-2"


def test_dimension_checks_on_define(ps):
    with pytest.raises(DimensionError, match="declared"):
        ps.define("bad", "h*L", units="1")
    with pytest.raises(DimensionError, match="unlike"):
        ps.define("bad", "h + k")
    with pytest.raises(DimensionError, match="not dimensionless"):
        ps.define("bad", "exp(L)")
    assert "bad" not in ps
    ps.define("ok", "exp(Bi)")


def test_undefined_names_with_declared_units(ps):
    ps.declare("l_t", units="1")
    ps.define("d", "Bi / l_t^2", units="1")
    ps.declare("m", units="kg")
    with pytest.raises(DimensionError):
        ps.define("bad", "Bi + m")


def test_unknown_units_checked_once_known():
    ps = ParameterSet(units=True)
    ps.add("L", 1, units="m")
    ps.define("y", "L + z")  # z: units unknown, so can't check yet
    assert ps.dims("y") is None and ps.units_of("y") == "?"
    with pytest.raises(DimensionError, match="changing 'z' breaks 'y'"):
        ps.add("z", 1, units="s")
    assert "z" not in ps  # rolled back
    ps.add("z", 1, units="m")


def test_bad_units_string():
    with pytest.raises(DimensionError, match="unknown units"):
        ParameterSet(units=True).add("x", 1, units="furlongz")


def test_offset_temperature():
    ps = ParameterSet(units=True)
    ps.add("T0", 25, units="degC", absolute=True)
    assert ps.number("T0") == pytest.approx(298.15)
    assert ps.number("T0", "degC") == pytest.approx(25)


def test_units_off_needs_units_for_conversion():
    ps = ParameterSet()
    ps.add("L", 113, units="mm")  # just a label
    assert ps.number("L") == 113.0 and ps.units_of("L") == "mm"
    with pytest.raises(ParameterError, match="unit handling"):
        ps.dims("L")
    with pytest.raises(ParameterError):
        ps.set("L", 1, units="m")
    with pytest.raises(ParameterError, match="Quantity"):
        ps.set("L", 1 * ureg.m)


def test_copy_keeps_units(ps):
    c = ps.copy()
    assert c.units is ps.units and c.number("L", "mm") == pytest.approx(113)
