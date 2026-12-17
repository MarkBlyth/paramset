"""The examples run, and the showcase example is self-consistent."""

import importlib.util
import math
import runpy
import sys
from pathlib import Path

import pytest

pytest.importorskip("pint")

EXAMPLES = Path(__file__).parents[1] / "examples"


def load_showcase():
    spec = importlib.util.spec_from_file_location("showcase", EXAMPLES / "04_showcase.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["showcase"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["01_quickstart.py", "02_units.py", "03_model_code.py", "04_showcase.py"])
def test_example_runs(name, capsys):
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    assert capsys.readouterr().out


def test_showcase_against_hand_calculation():
    mod = load_showcase()
    ps = mod.build()
    assert all(ps.equal(a, b) for a, b in mod.IDENTITIES.values())
    assert ps.exact("n_fins") == 12
    # the temperature excess cancels exactly from the effectiveness
    assert ps.unknowns("eps_f", T_b=None, T_inf=None) == {"base_without_value": ["h"], "undefined": []}
    # independent float calculation of the textbook formula
    k, D, L, h, theta = 237.0, 5e-3, 50e-3, 10.0, 60.0
    P, A = math.pi * D, math.pi * D**2 / 4
    mL = math.sqrt(h * P / (k * A)) * L
    q = math.sqrt(h * P * k * A) * theta * math.tanh(mL)
    assert ps.number("q_fin", h=h) == pytest.approx(q, rel=1e-14)
    assert ps.number("q_total", "mW", h=h) == pytest.approx(12 * q * 1e3, rel=1e-14)
    assert ps.number("eps_f", h=h) == pytest.approx(q / (h * A * theta), rel=1e-14)
