"""Optional tables of a parameter set: plain text, Markdown or LaTeX."""

from __future__ import annotations

import math
import re

from .core import ParameterSet
from .errors import ParameterError

DEFAULT_COLUMNS = {
    "text": ("name", "group", "definition", "value", "units"),
    "markdown": ("name", "description", "definition", "value", "units", "source"),
    "latex": ("symbol", "description", "value", "units", "source"),
}
HEADINGS = {
    "name": "Name",
    "symbol": "Symbol",
    "kind": "Kind",
    "group": "Group",
    "definition": "Definition",
    "value": "Value",
    "units": "Units",
    "description": "Description",
    "source": "Source",
}


def table(
    ps: ParameterSet,
    fmt: str = "text",
    *,
    names=None,
    group: str | None = None,
    columns=None,
    units: str = "declared",
    digits: int = 4,
    include_undefined: bool = True,
    cite_command: str = "cite",
) -> str:
    """A table of parameters.

    fmt     : "text", "markdown" or "latex" (a tabular body + header; wrap
              it in your own table environment).
    names   : which parameters (default: all, or those in ``group``).
    columns : any of name, symbol, kind, group, definition, value, units,
              description, source.
    units   : "declared" shows values in the units they were declared in
              (SI for those without); "si" shows everything in SI.
    """
    if fmt not in DEFAULT_COLUMNS:
        raise ValueError(f"fmt must be one of {list(DEFAULT_COLUMNS)}")
    columns = tuple(columns or DEFAULT_COLUMNS[fmt])
    if names is None:
        names = ps.names(group=group)
        if group is None and include_undefined:
            names += ps.undefined()
    rows = [_row(ps, n, columns, units, digits, fmt, cite_command) for n in names]
    head = [HEADINGS[c] for c in columns]
    if fmt == "text":
        w = [max(len(r[i]) for r in rows + [head]) for i in range(len(columns))]
        line = lambda r: "  ".join(f"{c:<{w[i]}}" for i, c in enumerate(r)).rstrip()  # noqa: E731
        return "\n".join([line(head), line(["-" * x for x in w])] + [line(r) for r in rows])
    if fmt == "markdown":
        line = lambda r: "| " + " | ".join(c.replace("|", "\\|") for c in r) + " |"  # noqa: E731
        return "\n".join([line(head), line(["---"] * len(columns))] + [line(r) for r in rows])
    body = [" & ".join(r) + r" \\" for r in rows]
    return "\n".join(
        [r"\begin{tabular}{" + "l" * len(columns) + "}", r"\hline", " & ".join(head) + r" \\", r"\hline"]
        + body
        + [r"\hline", r"\end{tabular}"]
    )


def _row(ps, name, columns, units_mode, digits, fmt, cite_command):
    p = ps[name]
    value, unit = _value_and_units(ps, name, units_mode)
    latex = fmt == "latex"
    out = []
    for c in columns:
        if c == "name":
            s = f"\\texttt{{{latex_escape(name)}}}" if latex else name
        elif c == "symbol":
            s = f"${p.latex or ps.latex(name)}$" if latex else (p.latex or name)
        elif c == "kind":
            s = p.kind
        elif c == "group":
            s = p.group or ""
        elif c == "definition":
            if p.expr is None:
                s = ""
            else:
                s = f"${ps.latex(name)}$" if latex else (p.definition or str(p.expr))
        elif c == "value":
            s = _format_value(value, digits, latex)
        elif c == "units":
            s = latex_units(unit) if latex else ("" if unit in (None, "1") else unit)
        elif c == "description":
            s = latex_escape(p.description) if latex else p.description
        elif c == "source":
            if latex:
                from .citations import cite

                s = cite(p.source, cite_command)
            else:
                s = p.source
        else:
            raise ValueError(f"unknown column {c!r}")
        out.append(s)
    return out


def _value_and_units(ps, name, mode):
    """(value or None, units string or None) for display."""
    p = ps[name]
    has = p.value is not None or p.expr is not None
    v = ps.evaluate(name) if has else None
    if ps.units is None:
        return v, p.units
    declared = mode == "declared" and bool(p.units)
    try:
        unit = p.units if declared else ps.units_of(name)
    except ParameterError:
        unit = "?"
    if isinstance(v, float) and declared:
        v = ps.number(name, "declared")
    return v, unit


def _format_value(v, digits, latex):
    if v is None:
        return "--" if latex else "-"
    if not isinstance(v, float):
        return f"${_sympy_latex(v)}$" if latex else str(v)
    if not latex:
        return f"{v:.{digits}g}"
    if v == 0 or not math.isfinite(v):
        return f"${v:g}$"
    s = f"{v:.{digits}g}"
    if "e" in s:
        mant, exp = s.split("e")
        return f"${mant}\\times10^{{{int(exp)}}}$"
    return f"${s}$"


def _sympy_latex(e):
    import sympy as sp

    return sp.latex(e)


def latex_escape(s: str) -> str:
    """Escape LaTeX special characters in plain text."""
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}  # fmt: skip
    return "".join(rep.get(c, c) for c in s)


def latex_units(units: str | None) -> str:
    """'W m^-1 K^-1' -> '$\\mathrm{W\\,m^{-1}\\,K^{-1}}$'; '' for none or '1'.
    Handles space-separated units with ^powers (as paramset writes them);
    anything else (e.g. 'kg/m^3') is set upright as is."""
    if units is None or units.strip() in ("", "1", "-"):
        return ""
    toks = units.split()
    if all(re.fullmatch(r"[A-Za-z]+(\^[-+]?[\d.]+)?", t) for t in toks):
        parts = [
            t if "^" not in t else "{}^{{{}}}".format(*t.split("^"))
            for t in toks
        ]
        return "$\\mathrm{" + "\\,".join(parts) + "}$"
    return "$\\mathrm{" + latex_escape(units) + "}$"
