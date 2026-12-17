"""Every feature at once, on a classic textbook problem: heat loss from a ring
of aluminium pin fins (adiabatic tips) around a hot hub.

* groups + layering : base -> geometry -> dimensionless -> derived
* units             : mm, degC, degrees in; anything out; dimensions checked
* exactness         : fins spaced 30 degrees apart -> exactly 12 fins; the
                      base temperature excess cancels exactly from the fin
                      effectiveness, so it isn't needed to compute it
* citations         : BibTeX keys -> \\cite{} in a LaTeX table; a .bib of
                      only the cited entries
* identities        : equal() checks two textbook forms agree
* sweeps            : function() for fast numpy evaluation
* model code        : numbers() in the units a model wants
* files             : save to TOML, load back identically
* metadata          : free-form extras (here, uncertainties)
"""

import tempfile
from pathlib import Path

import numpy as np

from paramset import DimensionError, LayeringError, ParameterSet
from paramset import citations, report

HERE = Path(__file__).parent
GEOMETRY, DIMENSIONLESS = "geometry", "dimensionless"


def build() -> ParameterSet:
    ps = ParameterSet(units=True)

    # --- base parameters: the inputs --------------------------------------
    ps.add("k", 237, units="W m^-1 K^-1", latex="k", description="Fin thermal conductivity (aluminium)",
           source="exampledata2021", uncertainty=5)
    ps.add("D", 5, units="mm", latex="D", description="Fin diameter", source="chosen for illustration")
    ps.add("L", 50, units="mm", latex="L", description="Fin length", source="chosen for illustration")
    ps.add("phi", 30, units="degree", latex=r"\phi", description="Angular spacing of fins around the hub",
           source="chosen for illustration")
    ps.add("h", units="W m^-2 K^-1", latex="h", description="Convection coefficient (to be swept)",
           source="examplebook2020")
    ps.add("T_b", 80, units="degC", absolute=True, latex="T_b", description="Fin base temperature",
           source="chosen for illustration")
    ps.add("T_inf", 20, units="degC", absolute=True, latex=r"T_\infty", description="Ambient temperature",
           source="chosen for illustration")

    # --- geometry, from base parameters only ------------------------------
    def geometry(name, expr, units, latex, description):
        ps.define(name, expr, group=GEOMETRY, in_terms_of="base", units=units, latex=latex,
                  description=description)  # fmt: skip

    geometry("P", "pi*D", "m", "P", "Fin perimeter")
    geometry("A_c", "pi*D^2/4", "m^2", "A_c", "Fin cross-sectional area")
    geometry("A_f", "pi*D*L", "m^2", "A_f", "Fin surface area (sides)")
    geometry("n_fins", "2*pi/phi", "1", "n", "Number of fins around the hub")

    # --- dimensionless groups ---------------------------------------------
    def group(name, expr, latex, description, uses=("base", GEOMETRY)):
        ps.define(name, expr, group=DIMENSIONLESS, in_terms_of=uses, units="1", latex=latex,
                  description=description)  # fmt: skip

    group("Bi", "h*(A_c/P)/k", r"\mathrm{Bi}", "Fin Biot number (1D conduction needs Bi << 1)")
    group("mL", "sqrt(h*P/(k*A_c))*L", "mL", "Fin parameter")
    group("eta", "tanh(mL)/mL", r"\eta_f", "Fin efficiency", uses=DIMENSIONLESS)

    # --- results ----------------------------------------------------------
    ps.define("theta_b", "T_b - T_inf", units="K", latex=r"\theta_b", description="Base temperature excess")
    ps.define("q_fin", "eta*h*A_f*theta_b", units="W", latex="q_f", description="Heat loss per fin")
    ps.define("eps_f", "q_fin/(h*A_c*theta_b)", units="1", latex=r"\varepsilon_f",
              description="Fin effectiveness (heat loss with fin / without)")  # fmt: skip
    ps.define("q_total", "n_fins*q_fin", units="W", latex="q", description="Heat loss, all fins")
    return ps


IDENTITIES = {  # the same results in their other textbook forms
    "q_fin = sqrt(hPkA_c) theta_b tanh(mL)": ("q_fin", "sqrt(h*P*k*A_c)*theta_b*tanh(mL)"),
    "eps_f = sqrt(kP/(hA_c)) tanh(mL)": ("eps_f", "sqrt(k*P/(h*A_c))*tanh(mL)"),
    "Bi = hD/(4k)": ("Bi", "h*D/(4*k)"),
}


def main():
    ps = build()
    print(ps)

    # Identities hold exactly.
    for label, (a, b) in IDENTITIES.items():
        assert ps.equal(a, b), label
    print(f"{len(IDENTITIES)} identities hold")

    # Exact: 30-degree spacing gives exactly 12 fins (pi is exact, not 3.14159...).
    print("n_fins =", ps.exact("n_fins"))

    # Symbolic until h is known; the temperature excess cancels exactly from
    # the effectiveness, so it doesn't need T_b or T_inf at all.
    print("q_fin   =", ps.evaluate("q_fin"))
    print("eps_f needs:", ps.unknowns("eps_f", T_b=None, T_inf=None))
    print("eps_f   =", ps.latex("eps_f", "simplified"))

    # Numbers, in whatever units are convenient.
    print("q_total =", ps.quantity("q_total", "W", h=10))
    print("theta_b =", ps.number("theta_b", "delta_degC"), "delta_degC")
    try:
        ps.number("theta_b", "degC")  # a difference, so degC would add 273.15
    except DimensionError as e:
        print("refused:", e)

    # Model code: pull the numbers a model needs, in its own units.
    model_inputs = ps.numbers({"D": "mm", "L": "mm", "q_fin": "mW", "eta": None}, h=10)
    print("model inputs:", {k: round(v, 4) for k, v in model_inputs.items()})

    # A sweep: fast numpy function of h.
    eps = ps.function("eps_f")
    hs = np.array([5.0, 10.0, 25.0, 100.0])
    print("h:", hs, "-> eps_f:", eps(hs).round(2))

    # Layering is enforced: geometry may only use base parameters.
    try:
        ps.define("bad", "Bi*D", group=GEOMETRY, in_terms_of="base")
    except LayeringError as e:
        print("refused:", e)

    # Metadata travels with each parameter.
    print("k =", ps.number("k"), "+/-", ps["k"].meta["uncertainty"], ps.units_of("k"))

    # Tables: text for the terminal, LaTeX (with \cite) for a paper.
    print()
    print(ps.summary(group=DIMENSIONLESS))
    print()
    print(report.table(ps, "latex", group="base"))

    # Citations: check them against the bibliography; keep only what's cited.
    bib = HERE / "refs.bib"
    print("\ncited:", citations.cited_keys(ps), "| missing from refs.bib:", citations.missing_keys(ps, bib))

    with tempfile.TemporaryDirectory() as tmp:
        citations.write_bib(ps, bib, Path(tmp) / "used.bib")
        path = Path(tmp) / "pin_fins.toml"
        ps.save(path)
        back = ParameterSet.load(path)
        print("saved and reloaded identically:", back.to_dict() == ps.to_dict())


if __name__ == "__main__":
    main()
