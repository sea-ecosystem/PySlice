"""What another computer lacks for a molecular-dynamics step."""
from importlib.metadata import entry_points

import pytest

from pyslice.md import automatic


@pytest.mark.parametrize(("installed", "force_field", "missing"), [
    ((), "automatic", "a force field"),
    ((), None, "ORB"),
    (("fairchem",), "automatic", ""),
    (("fairchem",), "orb-v3-direct-inf-omat", "ORB"),
    (("orb_models",), "uma-s-1p1", "FAIRChem"),
    (("orb_models",), "orb-v3-direct-inf-omat", ""),
    ((), "lennard-jones", ""),
])
def test_a_missing_force_field_is_named(monkeypatch, installed, force_field, missing):
    monkeypatch.setattr(automatic, "find_spec", lambda name: name if name in installed else None)
    settings = {} if force_field is None else {"force_field": force_field}
    found = automatic.missing_requirements("run_molecular_dynamics", settings)
    assert (len(found) == 1 and missing in found[0]) if missing else found == []


def test_steps_without_a_force_field_need_nothing(monkeypatch):
    monkeypatch.setattr(automatic, "find_spec", lambda name: None)
    assert automatic.missing_requirements("propagate_multislice", {}) == []


def test_it_is_published_under_the_package_name():
    found = [entry for entry in entry_points(group="pysea.sea_flow.step_requirements") if entry.name == "pyslice"]
    assert found and found[0].load() is automatic.missing_requirements
