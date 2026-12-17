"""Bolt-on units: give values in whatever units are convenient; get them back
in whatever units you need. Everything is held exactly in SI internally."""

import pint

from paramset import DimensionError, ParameterSet

ureg = pint.get_application_registry()

ps = ParameterSet(units=True)
ps.add("L", 113, units="mm")
ps.add("rho", 2.682, units="g/cm^3")
ps.add("cp", 887, units="J kg^-1 K^-1")
ps.add("k", 15, units="W m^-1 K^-1")
ps.add("h", units="W m^-2 K^-1")
ps.add("T0", 25, units="degC", absolute=True)  # absolute, not a difference

ps.define("alpha", "k/(rho*cp)")  # units inferred: m^2 s^-1
ps.define("t_diff", "L^2/alpha", units="s")  # declared units are checked
ps.define("Bi", "h*L/k", units="1")

print(ps.units_of("alpha"), ps.number("alpha"))
print(ps.number("alpha", "mm^2/s"))  # any compatible units
print(ps.quantity("t_diff").to("min"))  # as a Pint Quantity
print(ps.number("T0"), ps.number("T0", "degC"))

# Values can be Pint Quantities, in any compatible units.
ps.set("h", 0.01 * ureg.kW / ureg.m**2 / ureg.K)
print("Bi =", ps.number("Bi"))
# Overrides use the declared units (here W m^-2 K^-1) unless given as Quantities.
print("Bi =", ps.number("Bi", h=20))

# Unit mistakes are caught when a definition is made.
try:
    ps.define("oops", "L + alpha")
except DimensionError as e:
    print("DimensionError:", e)

print()
print(ps.summary())  # values in the units they were declared in
print()
print(ps.summary(units="si"))
