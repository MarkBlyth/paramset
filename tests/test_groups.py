"""Optional grouping and layering (group=, in_terms_of=)."""

import pytest

from paramset import LayeringError, ParameterError, ParameterSet


@pytest.fixture
def ps():
    ps = ParameterSet()
    ps.add("H", 0.01)
    ps.add("L", 0.1)
    ps.add("k", 1, group="material")
    ps.define("eps", "H/L", group="grouped", in_terms_of="base")
    ps.define("eps2", "eps**2", in_terms_of="grouped")
    return ps


def test_default_groups_are_kinds(ps):
    assert ps["H"].group == "base"
    assert ps["eps2"].group == "derived"
    assert ps.groups() == ["base", "material", "grouped", "derived"]
    assert ps.names(group="grouped") == ["eps"]


def test_layering_enforced(ps):
    with pytest.raises(LayeringError, match="eps2"):
        ps.define("bad", "eps2 * H", in_terms_of="grouped")
    assert "bad" not in ps


def test_kind_or_group_satisfies_in_terms_of(ps):
    # k is in group "material" but of kind "base"
    ps.define("a", "k*H", in_terms_of="base")
    ps.define("b", "k*H", in_terms_of=("material", "base"))


def test_undefined_names_always_allowed(ps):
    ps.define("c", "eps * z", in_terms_of="grouped")
    assert "z" in ps.undefined()


def test_late_layering_violations_caught_when_made():
    ps = ParameterSet()
    ps.define("y", "x", in_terms_of="base")  # x undefined: passes for now
    with pytest.raises(LayeringError, match="changing 'x' breaks 'y'"):
        ps.define("x", "1")  # x would be derived, breaking y's layering
    assert "x" not in ps
    ps.add("x", 1)  # fine as a base parameter
    ps.check()


def test_several_broken_dependents_all_reported():
    ps = ParameterSet()
    ps.define("y", "x", in_terms_of="base")
    ps.define("z", "x", in_terms_of="base")
    with pytest.raises(ParameterError, match="'y'.*'z'"):
        ps.define("x", "1")


def test_summary_by_group(ps):
    s = ps.summary(group="grouped")
    assert "eps" in s and "eps2" not in s
