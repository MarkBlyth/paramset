"""Optional reading and writing of parameter sets as dicts, JSON or TOML.

File format (TOML shown; JSON is the same structure)::

    [options]            # optional; keyword arguments for ParameterSet()
    units = true

    [parameters]
    L = 0.113                          # bare number   -> base parameter
    eps = "H/L"                        # bare string   -> derived parameter
    k = {value = 15, units = "W m^-1 K^-1", source = "smith2020"}
    h = {units = "W m^-2 K^-1"}        # base without a value
    Bi = {expr = "h*L/k", group = "groups", in_terms_of = ["base"]}
    l_t = {kind = "undefined", units = "1"}   # declared only

Entries are applied in order; check() runs once all are in. Values are
written back in the units they were declared in.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import sympy as sp

from .core import BASE, DERIVED, UNDEFINED, ParameterSet
from .errors import ParameterError
from .expressions import exact, parse, to_text

_FIELDS = ("units", "group", "latex", "description", "source")


def to_dict(ps: ParameterSet) -> dict:
    """A plain, JSON/TOML-friendly dict that from_dict() turns back into an
    equivalent set (numbers in declared units)."""
    params = {}
    for name, p in ps._params.items():
        if not p.is_defined and name not in ps.undefined():
            continue
        d: dict = {}
        if p.is_base:
            if p.value is not None:
                v = p.value
                if ps.units is not None and p.units is not None:
                    v = ps.units.from_si_exact(v, p.units)
                d["value"] = _plain_number(v)
        elif p.is_derived:
            d["expr"] = p.definition or to_text(p.expr)
            try:
                faithful = parse(d["expr"], ps.sym) == p.expr
            except ValueError:
                faithful = False
            if not faithful:
                raise ParameterError(
                    f"'{name}' can't be saved faithfully: its definition {p.expr} doesn't read back "
                    "the same (it uses something the expression parser doesn't know); define it "
                    "with a string instead"
                )
            if p.in_terms_of is not None:
                d["in_terms_of"] = list(p.in_terms_of)
        else:
            d["kind"] = UNDEFINED
        default_group = {BASE: BASE, DERIVED: DERIVED}.get(p.kind)
        for f in _FIELDS:
            val = getattr(p, f)
            if val not in (None, "") and not (f == "group" and val == default_group):
                d[f] = val
        if p.is_defined and p.group is None:
            d["group"] = None
        meta = dict(p.meta)
        if meta.pop("absolute", False):
            d["absolute"] = True
        if meta:
            d["meta"] = meta
        params[name] = d
    options = {}
    if ps.units is not None:
        options["units"] = True
    if ps.assume != "positive":
        options["assume"] = ps.assume
    return {"options": options, "parameters": params}


def from_dict(data: Mapping, **options) -> ParameterSet:
    """Build a ParameterSet from to_dict()'s structure (or a hand-written
    one). Keyword arguments override the stored options."""
    opts = {**data.get("options", {}), **options}
    ps = ParameterSet(**opts)
    for name, entry in data.get("parameters", {}).items():
        if not isinstance(entry, Mapping):
            entry = {"expr": entry} if isinstance(entry, str) else {"value": entry}
        entry = dict(entry)
        meta = entry.pop("meta", {}) or {}
        kind = entry.pop("kind", DERIVED if "expr" in entry else BASE)
        kw = {f: entry.pop(f) for f in _FIELDS if f in entry}
        if "absolute" in entry:
            meta = {**meta, "absolute": entry.pop("absolute")}
        if "group" in kw and kw["group"] in ("", None):
            kw["group"] = None
        if kind == DERIVED:
            ps.define(name, entry.pop("expr"), in_terms_of=entry.pop("in_terms_of", None), **kw, **meta)
        elif kind == BASE:
            ps.add(name, entry.pop("value", None), **kw, **meta)
        elif kind == UNDEFINED:
            kw.pop("group", None)
            ps.declare(name, **kw, **meta)
        else:
            raise ValueError(f"'{name}': unknown kind {kind!r}")
        if entry:
            raise ValueError(f"'{name}': unknown fields {sorted(entry)}")
    ps.check()
    return ps


def save(ps: ParameterSet, path) -> None:
    """Write to .json or .toml (by extension)."""
    path = Path(path)
    data = to_dict(ps)
    if path.suffix == ".json":
        path.write_text(json.dumps(data, indent=2) + "\n")
    elif path.suffix == ".toml":
        path.write_text(_to_toml(data))
    else:
        raise ValueError("use a .json or .toml file")


def load(path, **options) -> ParameterSet:
    """Read a .json or .toml file written by save() or by hand."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text())
    elif path.suffix == ".toml":
        import tomllib

        data = tomllib.loads(path.read_text())
    else:
        raise ValueError("use a .json or .toml file")
    return from_dict(data, **options)


# ------------------------------------------------------------------ helpers
def _plain_number(v: sp.Expr):
    """Exact sympy number -> int if integral, a float if that float reads
    back exactly (it's a short decimal), else exact text such as "1/3" or
    "pi/180" (read back safely by paramset.expressions.exact)."""
    if v.is_Integer:
        return int(v)
    if v.is_Rational and exact(float(v)) == v:
        return float(v)
    return to_text(v)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)  # JSON string escapes are valid TOML
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items() if x is not None) + "}"
    raise TypeError(f"can't write {v!r} to TOML")


def _toml_key(k: str) -> str:
    return k if k.replace("_", "").replace("-", "").isalnum() else json.dumps(k)


def _to_toml(data) -> str:
    lines = []
    if data["options"]:
        lines.append("[options]")
        lines += [f"{k} = {_toml_value(v)}" for k, v in data["options"].items()]
        lines.append("")
    for name, entry in data["parameters"].items():
        lines.append(f"[parameters.{name}]")
        for k, v in entry.items():
            if v is None:
                # TOML has no null; 'group = None' is written as an empty
                # string and read back as no group
                v = ""
            lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
        lines.append("")
    return "\n".join(lines)
