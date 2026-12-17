"""Using a parameter set from model code.

The model doesn't care how the parameters were defined: it states which
numbers it needs and in what units, and gets plain floats. Here the model
works in minutes and degrees Celsius, so it asks for those."""

from pathlib import Path

import numpy as np

from paramset import ParameterSet


class LumpedThermalModel:
    """m cp dT/dt = Q - h A (T - T_amb), solved exactly."""

    # what the model needs, and the units it works in
    NEEDS = {"tau": "min", "dT_ss": "K", "T_amb": "degC"}

    def __init__(self, params: ParameterSet, **overrides):
        p = params.numbers(self.NEEDS, **overrides)
        self.tau, self.dT_ss, self.T_amb = p.tau, p.dT_ss, p.T_amb

    def temperature(self, t_min):
        """Temperature (degC) at times in minutes, starting from ambient."""
        return self.T_amb + self.dT_ss * (1 - np.exp(-np.asarray(t_min) / self.tau))


params = ParameterSet.load(Path(__file__).with_name("cell.toml"))
model = LumpedThermalModel(params)
print(f"tau = {model.tau:.1f} min, steady rise = {model.dT_ss:.2f} K")
print(model.temperature([0, 10, 30, 60, 120]).round(2))

# The same model with a different cooling coefficient: just override it
# (in its declared units, W m^-2 K^-1) -- the derived tau and dT_ss follow.
forced = LumpedThermalModel(params, h=50)
print(f"forced convection: tau = {forced.tau:.1f} min, rise = {forced.dT_ss:.2f} K")

# Another code might work in a whole different unit system.
print(params.numbers(["D", "H", "A", "tau"], units={"[length]": "mm", "[time]": "h"}))

# If something is missing, the error says what.
params.set("h", None)
try:
    LumpedThermalModel(params)
except ValueError as e:
    print(type(e).__name__ + ":", e)
