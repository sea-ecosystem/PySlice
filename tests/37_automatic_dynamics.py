"""The settings PySlice chooses for molecular dynamics from the atoms.

Runs on argon with a Lennard-Jones force field, on the CPU.
"""
import numpy as np
import pytest

pytest.importorskip("pySEA.sea_eco")

from ase import Atoms  # noqa: E402
from ase.build import bulk, mx2  # noqa: E402

from pyslice import pipeline_factories, pipeline_steps as steps  # noqa: E402
from pyslice.data.atomic_structure import atomic_structure_to_trajectory  # noqa: E402
from pyslice.io.loader import Loader  # noqa: E402
from pyslice.md import automatic  # noqa: E402
from pySEA.sea_eco import pipeline as eco  # noqa: E402

SRTIO3 = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
               cell=[3.905] * 3, pbc=True)


def _structure(atoms):
    """Return ASE atoms as an ``atomic-structure`` collection."""
    return Loader(atoms=atoms).load().sea


@pytest.mark.parametrize(("atoms", "temperature", "timestep"), [
    (Atoms("H2O", positions=np.eye(3)), 300, 0.5),
    (SRTIO3, 300, 1.0),
    (bulk("Au"), 300, 2.0),
    (bulk("Au"), 1200, 1.0),
])
def test_light_or_hot_atoms_get_a_shorter_timestep(atoms, temperature, timestep):
    chosen, reason = automatic.choose_timestep(atoms, temperature)
    assert chosen == timestep
    assert atoms[int(np.argmin(atoms.get_masses()))].symbol in reason


@pytest.mark.parametrize("atoms", [Atoms("H2O", positions=np.eye(3)), SRTIO3, bulk("Au")])
@pytest.mark.parametrize("thoroughness", ["quick", "standard", "careful"])
def test_a_vibrational_recording_reaches_the_frequency_and_resolution_it_claims(atoms, thoroughness):
    chosen, _reasons = automatic.production_settings(atoms, 300, "vibrational EELS", thoroughness)
    spacing_ps = chosen["save_every"] * chosen["timestep_fs"] / 1000
    highest = {"H": 130, "O": 60, "Au": 30}[atoms[int(np.argmin(atoms.get_masses()))].symbol]
    assert 1 / (2 * spacing_ps) >= highest - 1e-9
    frames = chosen["steps"] // chosen["save_every"]
    assert 1 / (frames * spacing_ps) <= {"quick": 1, "standard": 0.5, "careful": 0.25}[thoroughness] + 1e-9
    assert chosen["ensemble"] == "nve"


def test_equilibration_limits_follow_the_size_of_the_cell():
    small = automatic.equilibration_settings(SRTIO3 * (2, 2, 2), 300)[0]
    large = automatic.equilibration_settings(SRTIO3 * (8, 8, 8), 300)[0]
    assert small["temperature_spread_K"] > 300 * np.sqrt(2 / (3 * 40)) > large["temperature_spread_K"]


def test_only_small_sides_without_vacuum_are_repeated():
    layer = mx2("MoS2", a=3.18, thickness=3.19, size=(1, 1, 1), vacuum=10.0)
    repeated = atomic_structure_to_trajectory(steps.repeat_small_cell(_structure(layer), 15.0))
    assert repeated.n_atoms == 3 * 6 * 6  # 2.75 Å between opposite sides of the hexagonal cell
    assert repeated.box_matrix[2, 2] == pytest.approx(layer.cell[2, 2])
    wide = _structure(SRTIO3 * (4, 4, 4))
    assert steps.repeat_small_cell(wide, 15.0) is wide


def test_repeating_keeps_the_crystal():
    crystal = atomic_structure_to_trajectory(steps.repeat_small_cell(_structure(SRTIO3), 7.0)).to_ase()
    expected = (SRTIO3 * (2, 2, 2)).get_all_distances(mic=True)
    assert np.allclose(np.sort(crystal.get_all_distances(mic=True), axis=None), np.sort(expected, axis=None))


@pytest.mark.parametrize("target", ["molecular_dynamics", "vibrational_eels_from_md"])
def test_a_unit_cell_and_a_temperature_are_enough(target):
    pipeline = getattr(pipeline_factories, target)()
    pipeline.parameters = {
        **pipeline.parameters, "force_field": "lennard-jones", "temperature_K": 20.0, "thoroughness": "quick",
    }
    if target == "vibrational_eels_from_md":
        node = pipeline._resolve_node("propagate_multislice")
        node.set_attributes(default_kwargs={
            **node.default_kwargs, "voltage_eV": 1e5, "sampling_angstrom": 0.2, "slice_thickness_angstrom": 4.0,
        })
    heard = []
    previous = eco.set_readings_handler(heard.append)
    try:
        result = pipeline.execute({"structure": _structure(bulk("Ar", "fcc", a=5.26, cubic=True))})
    finally:
        eco.set_readings_handler(previous)
    trajectory = result[0] if isinstance(result, list) else result
    build = trajectory.metadata.build.to_dict()
    assert build["equilibrate_structure"]["converged"]
    assert build["run_molecular_dynamics"]["timestep_fs"] == 2.0
    assert "Ar" in build["run_molecular_dynamics"]["reasons"]
    assert build["run_molecular_dynamics"]["ensemble"] == ("nvt" if target == "molecular_dynamics" else "nve")
    said = " ".join(report["message"] for report in heard if report["phase"] == "settings")
    assert "Repeated the cell" in said and "Timestep 2 fs" in said


def test_custom_settings_are_used_as_given():
    structure = _structure(bulk("Ar", "fcc", a=5.26, cubic=True) * (2, 2, 2))
    kept = steps.run_molecular_dynamics(
        structure, force_field="lennard-jones", temperature_K=20.0, timestep_fs=3.0, steps=20, save_every=5,
    )
    record = kept.metadata.build.to_dict()["run_molecular_dynamics"]
    assert (record["timestep_fs"], record["steps"], record["save_every"]) == (3.0, 20, 5)
    assert "reasons" not in record


def test_an_automatic_force_field_says_what_to_install(monkeypatch):
    monkeypatch.setattr(automatic, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match=r"pip install"):
        automatic.choose_force_field()
    monkeypatch.setattr(automatic, "find_spec", lambda name: object() if name == "orb_models" else None)
    assert "conservative" in automatic.choose_force_field("vibrational EELS")


def test_a_simple_panel_asks_only_what_the_operator_knows():
    panel = eco.list_step_frontends()["molecular_dynamics"]
    values = {"settings": "automatic", "force_field": "automatic", "equilibrate": True,
              "equilibrate_structure.ensemble": "nvt", "run_molecular_dynamics.ensemble": "nvt"}
    asked = [
        setting["binding"] or setting["keyword"] for section in panel["sections"] for setting in section["inputs"]
        if all(values[condition["binding"]] in condition["values"] for condition in setting["when"])
    ]
    assert asked == ["temperature_K", "purpose", "thoroughness", "force_field"]
    assert panel["views"]["binding"] == "settings"
    assert [(view["value"], view["label"]) for view in panel["views"]["choices"]] == [
        ("automatic", "For microscopy"), ("custom", "For theory")]
