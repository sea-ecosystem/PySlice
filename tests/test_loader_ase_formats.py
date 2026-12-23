"""Loader reads LAMMPS, XYZ, ASE and VASP files with ASE; OVITO is optional."""
import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms, units
from ase.io import write

from pyslice.io.loader import Loader

INPUTS = Path(__file__).parent / "inputs"


@pytest.fixture(autouse=True)
def without_ovito(monkeypatch):
    """Make OVITO look uninstalled, so these tests cannot fall back to it.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores ``find_spec`` after each test.
    """
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *args: None if name == "ovito" else real(name, *args))


def _dump(path, columns, frames, bounds=("-1 9", "0 10", "0 10"), tilt=""):
    """Write a small LAMMPS text dump and return its path.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    columns : str
        Column names of the ``ITEM: ATOMS`` line.
    frames : Sequence of Sequence of str
        Atom lines of each frame.
    bounds : Sequence of str, optional
        The three box-bound lines.
    tilt : str, optional
        Tilt labels put before the boundary flags.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    text = ""
    for step, rows in enumerate(frames):
        text += "\n".join([
            "ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(rows)),
            f"ITEM: BOX BOUNDS {tilt}pp pp pp", *bounds,
            f"ITEM: ATOMS {columns}", *rows]) + "\n"
    path.write_text(text)
    return path


def test_dump_is_sorted_shifted_to_the_origin_and_unwrapped(tmp_path):
    source = _dump(tmp_path / "a.lammpstrj", "id type x y z vx vy vz", [
        ["2 1 5 5 5 0 0 0", "1 2 8.5 1 1 1 2 3"],
        ["1 2 -0.5 1 1 4 5 6", "2 1 5 5 5.5 0 0 0"],
        ["2 1 5 5 5 0 0 0", "1 2 8.5 1 1 1 2 3"]])
    result = Loader(source, atom_mapping={1: "B", 2: "N"}).load()
    assert result.atom_types.tolist() == [7, 5]
    np.testing.assert_allclose(result.box_matrix, np.eye(3) * 10)
    np.testing.assert_allclose(result.positions[:, 0, 0], [9.5, 10.5, 9.5])
    np.testing.assert_allclose(result.positions[:, 1, 2], [5, 5.5, 5])
    # Velocities stay in the file's units (Angstrom per picosecond).
    np.testing.assert_allclose(result.velocities[:2, 0], [[1, 2, 3], [4, 5, 6]], rtol=1e-6)


def test_dump_image_flags_are_applied(tmp_path):
    source = _dump(tmp_path / "a.dump", "id type x y z ix iy iz",
                   [["1 1 8.5 1 1 2 0 0"], ["1 1 -0.5 1 1 3 0 -1"]])
    result = Loader(source, atom_mapping={1: "Si"}).load()
    np.testing.assert_allclose(result.positions[:, 0], [[29.5, 1, 1], [30.5, 1, -9]])


@pytest.mark.parametrize("columns, row", [
    ("id type xs ys zs", "1 1 0.5 0.5 0.1"), ("id type x y z", "1 1 5 6 1")])
def test_dump_triclinic_cell_and_scaled_positions(tmp_path, columns, row):
    source = _dump(tmp_path / "a.lammpstrj", columns, [[row]],
                   bounds=("-1 11 2", "1 11 0", "0 10 0"), tilt="xy xz yz ")
    result = Loader(source, atom_mapping={1: "Si"}).load()
    np.testing.assert_allclose(result.box_matrix, [[10, 0, 0], [2, 10, 0], [0, 0, 10]])
    np.testing.assert_allclose(result.positions[0, 0], [6, 5, 1])


def test_dump_types_are_never_atomic_numbers(tmp_path):
    source = _dump(tmp_path / "a.lammpstrj", "id type x y z", [["1 1 1 1 1"]])
    with pytest.raises(ValueError, match="atom_mapping"):
        Loader(source).load()
    named = _dump(tmp_path / "b.lammpstrj", "id type x y z element", [["1 1 1 1 1 Si"]])
    assert Loader(named).load().atom_types.tolist() == ["Si"]


def test_dump_with_a_changing_cell_is_rejected(tmp_path):
    source = _dump(tmp_path / "a.lammpstrj", "id type x y z", [["1 1 1 1 1"]])
    other = _dump(tmp_path / "b.lammpstrj", "id type x y z", [["1 1 1 1 1"]],
                  bounds=("0 11", "0 10", "0 10"))
    source.write_text(source.read_text() + other.read_text())
    with pytest.raises(ValueError, match="Variable-cell"):
        Loader(source, atom_mapping={1: "Si"}).load()


def test_lammps_data_file_origin_masses_and_style(tmp_path):
    source = tmp_path / "cell.positions"
    source.write_text(
        "made by hand\n\n2 atoms\n2 atom types\n-1 9 xlo xhi\n2 12 ylo yhi\n"
        "0 10 zlo zhi\n\nMasses\n\n1 10.81\n2 14.007\n\nAtoms\n\n"
        "1 1 1 1 3 1\n2 1 2 5 5 5\n\nVelocities\n\n1 1 2 3\n2 4 5 6\n")
    result = Loader(source, ovitokwargs={"atom_style": "molecular"}).load()
    assert result.atom_types.tolist() == ["B", "N"]
    np.testing.assert_allclose(result.positions[0], [[2, 1, 1], [6, 3, 5]])
    np.testing.assert_allclose(result.velocities[0], [[1, 2, 3], [4, 5, 6]], rtol=1e-6)


def test_lammps_data_mass_that_is_no_element_needs_a_mapping(tmp_path):
    source = tmp_path / "lj.data"
    source.write_text(
        "reduced units\n\n1 atoms\n1 atom types\n0 9 xlo xhi\n0 9 ylo yhi\n"
        "0 9 zlo zhi\n\nMasses\n\n1 2.5\n\nAtoms # atomic\n\n1 1 1 3 1\n")
    with pytest.raises(ValueError, match="atom_mapping"):
        Loader(source).load()
    assert Loader(source, atom_mapping={1: "Ar"}).load().atom_types.tolist() == [18]


def test_plain_xyz_gets_its_bounding_box_as_cell(tmp_path):
    source = tmp_path / "a.xyz"
    source.write_text("3\n\nN 1 1 1\nB 2 3 4\nN 5 5 5\n")
    result = Loader(source).load()
    np.testing.assert_allclose(result.box_matrix, np.eye(3) * 4)
    np.testing.assert_allclose(result.positions[0], [[0, 0, 0], [1, 2, 3], [4, 4, 4]])
    assert result.atom_types.tolist() == ["N", "B", "N"]
    # A mapping counts an XYZ file's elements in order of appearance.
    assert Loader(source, atom_mapping={1: "C", 2: "O"}).load().atom_types.tolist() == [6, 8, 6]


def test_extended_xyz_lattice_origin_and_velocities(tmp_path):
    source = tmp_path / "a.xyz"
    source.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Origin="1 0 0" '
        "Properties=species:S:1:pos:R:3:velo:R:3\nSi 1.5 1 1 1 2 3\n")
    result = Loader(source).load()
    np.testing.assert_allclose(result.positions[0, 0], [0.5, 1, 1])
    np.testing.assert_allclose(result.velocities[0, 0], [1, 2, 3])


@pytest.mark.parametrize("name, ase_format", [
    ("a.traj", "traj"), ("POSCAR", "vasp"), ("XDATCAR", "vasp-xdatcar")])
def test_ase_trajectory_and_vasp_files(tmp_path, name, ase_format):
    atoms = Atoms("NaCl", positions=[[0, 0, 0], [2, 1, 1]], cell=[4, 5, 6], pbc=True)
    if ase_format == "traj":
        atoms.set_velocities(np.full((2, 3), 0.5) / (1000 * units.fs))
    write(tmp_path / name, atoms, format=ase_format)
    result = Loader(tmp_path / name).load()
    assert result.atom_types.tolist() == ["Na", "Cl"]
    np.testing.assert_allclose(result.positions[0], atoms.positions, atol=1e-6)
    np.testing.assert_allclose(
        result.velocities, 0.5 if ase_format == "traj" else 0, rtol=1e-5)


@pytest.mark.parametrize("name, text, kwargs", [
    ("a.gsd", "unknown format", {}),
    ("typed.xyz", "1\n\n1 0 0 0\n", {"atom_mapping": {1: "Si"}}),
    ("asked.xyz", "2\n\nSi 0 0 0\nSi 1 1 1\n", {"ovitokwargs": {}})])
def test_other_files_name_the_ovito_add_on(tmp_path, name, text, kwargs):
    source = tmp_path / name
    source.write_text(text)
    with pytest.raises(ImportError, match=r"pyslice\[ovito\]"):
        Loader(source, **kwargs).load()


def test_ovito_is_an_extra_not_a_requirement():
    project = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert "ovito" not in project["dependencies"]
    assert project["optional-dependencies"]["ovito"] == ["ovito"]


@pytest.mark.parametrize("name, kwargs", [
    ("hBN_truncated.lammpstrj", {"atom_mapping": {1: "B", 2: "N"}}),
    ("silicon_xyz.xyz", {}),
    ("silicon_pos.positions", {"ovitokwargs": {"atom_style": "molecular"}})])
def test_ase_and_ovito_agree_on_the_sample_files(name, kwargs):
    pytest.importorskip("ovito")
    loader = Loader(INPUTS / name, **kwargs)
    ase_result = loader._load_frames_via_ase(loader._detect_ase_format())
    ovito_result = loader._load_via_ovito_direct()
    for field in ("positions", "velocities", "box_matrix"):
        np.testing.assert_allclose(getattr(ase_result, field),
                                   getattr(ovito_result, field), atol=1e-5)
    assert ase_result.atom_types.tolist() == ovito_result.atom_types.tolist()
