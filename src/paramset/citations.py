"""Optional citation handling.

A parameter's ``source`` is free text. If it is one or more citation keys
(``"smith2020"`` or ``"smith2020, jones2021"``) this module can collect them,
check them against a .bib file, write a .bib with only the cited entries, and
turn sources into ``\\cite{...}`` for LaTeX tables. A source with spaces or
other prose (``"measured, lab book 3 p.12"``) is treated as a note.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

from .core import ParameterSet

_KEY = re.compile(r"^[A-Za-z][\w:./+-]*$")


def split_keys(source: str) -> list[str]:
    """Citation keys in a source string; [] if it is a note, not keys."""
    parts = [s.strip() for s in re.split(r"[,;]", source or "") if s.strip()]
    return parts if parts and all(_KEY.match(s) for s in parts) else []


def cited_keys(ps: ParameterSet, names=None) -> list[str]:
    """Every citation key used (in order of first use)."""
    names = ps.names() + ps.undefined() if names is None else names
    return list(dict.fromkeys(k for n in names for k in split_keys(ps[n].source)))


def read_bib(path) -> dict[str, str]:
    """A .bib file -> {key: raw entry text}. A light parser: enough to
    filter entries, not to interpret them."""
    text = Path(path).read_text()
    entries = {}
    for m in re.finditer(r"@(\w+)\s*([{(])\s*([^,\s]+)\s*,", text):
        if m.group(1).lower() in ("comment", "string", "preamble"):
            continue
        open_, close = m.group(2), "}" if m.group(2) == "{" else ")"
        depth, i = 0, m.start(2)
        while i < len(text):
            depth += (text[i] == open_) - (text[i] == close)
            if depth == 0:
                break
            i += 1
        entries[m.group(3)] = text[m.start() : i + 1]
    return entries


def missing_keys(ps: ParameterSet, bib) -> list[str]:
    """Cited keys absent from a bibliography (a path or read_bib() dict)."""
    bib = bib if isinstance(bib, Mapping) else read_bib(bib)
    return [k for k in cited_keys(ps) if k not in bib]


def write_bib(ps: ParameterSet, bib, path) -> list[str]:
    """Write a .bib with only the entries ``ps`` cites. Returns the keys
    written; cited keys missing from ``bib`` are skipped (see missing_keys)."""
    bib = bib if isinstance(bib, Mapping) else read_bib(bib)
    keys = [k for k in cited_keys(ps) if k in bib]
    Path(path).write_text("\n\n".join(bib[k] for k in keys) + "\n")
    return keys


def cite(source: str, command: str = "cite", bib: Mapping | None = None) -> str:
    """A source as LaTeX: keys -> \\cite{a,b}; a note -> escaped text.
    With ``bib``, only keys found in it count as keys."""
    keys = split_keys(source)
    if keys and (bib is None or all(k in bib for k in keys)):
        return f"\\{command}{{{','.join(keys)}}}"
    from .report import latex_escape

    return latex_escape(source or "")
