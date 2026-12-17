"""Optional extras: files, citations, reports."""

import json

import pytest

from paramset import ParameterSet
from paramset import citations, report

BIB = """
@article{smith2020,
  title = {A {nested} title},
  year = {2020},
}

@comment{ignored}

@book{jones2021,
  title = {Another},
}
"""


@pytest.fixture
def ps():
    ps = ParameterSet(units=True)
    ps.add("L", 113, units="mm", latex=r"L", description="Length", source="smith2020")
    ps.add("k", 15, units="W m^-1 K^-1", description="Conductivity", source="smith2020, jones2021")
    ps.add("h", units="W m^-2 K^-1", source="measured on rig 3")
    ps.define("Bi", "h*L/k", units="1", group="groups", in_terms_of="base", latex=r"\mathrm{Bi}")
    ps.declare("l_t", units="1", description="not defined yet")
    ps.define("d", "Bi/l_t")
    ps.add("x", 2, bounds=[0, 5])
    return ps


# ------------------------------------------------------------------ files
@pytest.mark.parametrize("ext", [".json", ".toml"])
def test_round_trip(ps, tmp_path, ext):
    path = tmp_path / f"params{ext}"
    ps.save(path)
    back = ParameterSet.load(path)
    assert back.to_dict() == ps.to_dict()
    assert back.number("L", "mm") == pytest.approx(113)
    assert back["L"].units == "mm"  # written in declared units, not SI
    assert back["Bi"].in_terms_of == ("base",) and back["Bi"].group == "groups"
    assert back.undefined() == ["l_t"]
    assert back["x"].meta == {"bounds": [0, 5]}


def test_hand_written_toml(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(
        """
[options]
units = true

[parameters]
L = {value = 113, units = "mm"}
k = 15
eps = "L/k"
h = {units = "W m^-2 K^-1"}
"""
    )
    ps = ParameterSet.load(path)
    assert ps.number("L") == pytest.approx(0.113)
    assert ps["eps"].is_derived and ps["h"].value is None


def test_from_dict_without_units_option():
    ps = ParameterSet.from_dict({"parameters": {"a": 1, "b": "2*a"}})
    assert ps.units is None and ps.number("b") == 2.0
    with pytest.raises(ValueError, match="unknown fields"):
        ParameterSet.from_dict({"parameters": {"a": {"value": 1, "colour": "red"}}})


def test_json_is_plain(ps, tmp_path):
    ps.save(tmp_path / "p.json")
    data = json.loads((tmp_path / "p.json").read_text())
    assert data["parameters"]["L"] == {
        "value": 113, "units": "mm", "latex": "L", "description": "Length", "source": "smith2020"
    }  # fmt: skip


# -------------------------------------------------------------- citations
def test_split_keys():
    assert citations.split_keys("a2020, b2021") == ["a2020", "b2021"]
    assert citations.split_keys("measured on rig 3") == []
    assert citations.split_keys("") == []


def test_cited_keys_and_bib(ps, tmp_path):
    assert citations.cited_keys(ps) == ["smith2020", "jones2021"]
    bibfile = tmp_path / "refs.bib"
    bibfile.write_text(BIB)
    bib = citations.read_bib(bibfile)
    assert set(bib) == {"smith2020", "jones2021"}
    assert bib["smith2020"].endswith("}") and "{nested}" in bib["smith2020"]
    ps.add("z", 1, source="nobody1999")
    assert citations.missing_keys(ps, bibfile) == ["nobody1999"]
    out = tmp_path / "used.bib"
    assert citations.write_bib(ps, bib, out) == ["smith2020", "jones2021"]
    assert "jones2021" in out.read_text()


def test_cite():
    assert citations.cite("a2020, b2021") == r"\cite{a2020,b2021}"
    assert citations.cite("a2020", command="citep") == r"\citep{a2020}"
    assert citations.cite("lab book, p_3") == r"lab book, p\_3"
    assert citations.cite("a2020", bib={}) == "a2020"


# ---------------------------------------------------------------- reports
def test_text_table(ps):
    s = report.table(ps)
    lines = s.splitlines()
    assert lines[0].split() == ["Name", "Group", "Definition", "Value", "Units"]
    assert any(line.split()[:2] == ["L", "base"] and "mm" in line for line in lines)
    assert "l_t" in s  # undefined names listed too


def test_si_table(ps):
    s = report.table(ps, units="si", names=["L"])
    assert "0.113" in s and " m" in s


def test_markdown_table(ps):
    s = report.table(ps, "markdown", names=["L", "k"])
    assert s.splitlines()[1].startswith("| ---")
    assert "smith2020, jones2021" in s


def test_latex_table(ps):
    s = report.table(ps, "latex", names=["L", "k", "h", "Bi"])
    assert r"\cite{smith2020,jones2021}" in s
    assert r"$\mathrm{W\,m^{-1}\,K^{-1}}$" in s
    assert r"$\mathrm{Bi}$" in s
    assert "measured on rig 3" in s
    assert s.startswith(r"\begin{tabular}") and s.endswith(r"\end{tabular}")


def test_latex_helpers():
    assert report.latex_units("m^2 s^-1") == r"$\mathrm{m^{2}\,s^{-1}}$"
    assert report.latex_units("1") == ""
    assert report.latex_escape("a_b & 50%") == r"a\_b \& 50\%"


def test_report_without_units():
    ps = ParameterSet()
    ps.add("q", 5e4, units="W m^-3")
    s = ps.summary()
    assert "5e+04" in s and "W m^-3" in s
