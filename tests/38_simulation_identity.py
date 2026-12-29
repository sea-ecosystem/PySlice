"""Simulated results say so in their SEA ID, and keep their history."""
import pytest

pytest.importorskip("pySEA.sea_eco")

from ase import Atoms  # noqa: E402

from pySEA.sea_eco.io import load  # noqa: E402
from pyslice import nodes  # noqa: E402
from pyslice.io.loader import Loader  # noqa: E402
from pyslice.multislice.calculators import MultisliceCalculator  # noqa: E402

BEAM = {"voltage_eV": 2e5, "aperture_mrad": 30.0, "sampling_angstrom": 0.2}


def _role(item):
    """Return the class prefix of an item's own SEA ID."""
    return str(getattr(item.Provenance, "Self", item.Provenance)).split("-")[1][:3]


@pytest.fixture
def structure():
    """Return one atom in a cell, as read from a file."""
    return Loader(atoms=Atoms("Sr", positions=[(3, 3, 1)], cell=(6, 7, 6), pbc=True)).load().sea


def test_the_atoms_given_keep_their_role(structure):
    before = str(structure.Provenance)
    nodes.catalog_nodes()["simulate_fast_stem"](structure, **BEAM)
    assert _role(structure) == "0SC" and str(structure.Provenance) == before


def test_every_result_of_a_chain_is_a_simulation(structure, tmp_path):
    catalog = nodes.catalog_nodes()
    frozen = catalog["frozen_phonon_configurations"](structure, count=2)
    assert _role(frozen) == "SSC"
    assert {_role(member) for member in frozen.datasets} == {"SSS"}
    waves = catalog["propagate_multislice"](frozen, **BEAM, scan_pixels=2)
    image = catalog["annular_dark_field"](waves, 15.0, 38.0)
    assert _role(waves) == _role(image) == "SS1"
    assert _role(catalog["simulate_fast_stem"](frozen, **BEAM)) == "SS1"
    names = [getattr(item, "name", "") for item in image.Analysis.ancestors(image)]
    assert "exit_waves" in names and len(names) == 3

    image.to_sea(str(tmp_path / "image.sea"))
    again = load(str(tmp_path / "image.sea"))
    assert str(again.Provenance.Self) == str(image.Provenance.Self)
    assert "exit_waves" in [getattr(item, "name", "") for item in again.Analysis.ancestors(again)]


def test_the_calculators_own_results_are_simulations(tmp_path):
    trajectory = Loader(atoms=Atoms("Sr", positions=[(3, 3, 1)], cell=(6, 7, 6), pbc=True)).load()
    calculator = MultisliceCalculator()
    calculator.setup(trajectory, aperture=30, voltage_eV=2e5, sampling=0.2, slice_thickness=2.0,
                     cache_wavefunctions=False, save_path=tmp_path)
    assert _role(calculator.run()) == "SS1"
