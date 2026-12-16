"""PySlice's sea-eco pipeline nodes (pyslice.nodes).

A simulation is an ordinary pipeline step: registered with sea-eco, reading a
marked atomic-structure collection, returning a plain calibrated Signal, and
stored and reloaded by reference like any other node.
"""
import numpy as np
import pytest
from ase.build import bulk

from pyslice.data import seashell
from pyslice.io.build import centered_scan_grid, orthogonalize_trajectory
from pyslice.io.loader import Loader

sea_only = pytest.mark.skipif(not seashell.sea_available, reason="sea-eco not installed")

#: Small and fast on a CPU: 2x2 probes, coarse sampling, detector inside its band.
FAST = {"scan_pixels": 2, "sampling_angstrom": 0.1, "adf_inner_mrad": 40.0, "adf_outer_mrad": 75.0}


@pytest.fixture()
def gold():
    """Cubic gold cell as a marked atomic-structure collection."""
    return Loader(atoms=bulk("Au", "fcc", a=4.08, cubic=True)).load().sea


def test_centered_scan_grid_covers_the_cell_without_its_edge():
    """Probes sit a half step in from each edge."""
    xs, ys = centered_scan_grid(np.diag([4.0, 2.0, 3.0]), 2)
    assert xs == [1.0, 3.0] and ys == [0.5, 1.5]
    with pytest.raises(ValueError, match="scan_pixels"):
        centered_scan_grid(np.eye(3), 0)


def test_orthogonalize_trajectory_expands_a_hexagonal_cell():
    """A hexagonal cell becomes an axis-aligned orthorhombic supercell."""
    trajectory = Loader(atoms=bulk("Mg", "hcp", a=3.21, c=5.21)).load()
    ortho, transformed = orthogonalize_trajectory(trajectory)
    assert transformed
    assert np.allclose(ortho.box_matrix, np.diag(np.diag(ortho.box_matrix)))
    assert len(ortho.atom_types) == 2 * len(trajectory.atom_types)
    same, untouched = orthogonalize_trajectory(ortho)
    assert same is ortho and not untouched


@sea_only
def test_atomic_structure_reads_back_as_the_trajectory(gold):
    """The collection resolves back to the positions and cell in Å."""
    from pyslice.data.atomic_structure import atomic_structure_to_trajectory

    trajectory = atomic_structure_to_trajectory(gold)
    assert trajectory.positions.shape == (1, 4, 3)
    assert np.allclose(np.diag(trajectory.box_matrix), 4.08)
    assert set(trajectory.atom_types.tolist()) == {"Au"}


@sea_only
def test_node_is_registered_in_the_simulation_category():
    """sea-eco's registry finds the node through PySlice's entry point."""
    from pySEA.sea_eco.pipeline.node_registry import node_registry

    simulation = node_registry().categories().get("simulation", {})
    assert simulation["stem_haadf"].name == "simulate_stem_haadf"


@sea_only
def test_node_simulates_a_calibrated_haadf_signal(gold):
    """Executing the node gives a plain Signal over the scan in Å."""
    from pyslice.nodes import catalog_nodes

    node = catalog_nodes()["simulate_stem_haadf"]
    image = node.execute(gold, **FAST)
    assert type(image) is seashell.Signal
    assert np.asarray(image.data).shape == (2, 2)
    assert image.dimensions.get_names() == ["x", "y"]
    assert [d.units for d in image.dimensions] == ["Å", "Å"]
    assert np.all(np.isfinite(np.asarray(image.data)))


@sea_only
def test_node_refuses_a_detector_outside_its_angles(gold):
    """An outer angle at or below the inner one names the fix."""
    from pyslice.nodes import simulate_stem_haadf

    with pytest.raises(ValueError, match="outer angle"):
        simulate_stem_haadf(gold, adf_inner_mrad=80.0, adf_outer_mrad=60.0)


@sea_only
def test_node_round_trips_by_reference():
    """A stored node names its callable, so a Pipeline file reloads it."""
    from pySEA.sea_eco.pipeline import PipelineNode

    from pyslice.nodes import catalog_nodes

    node = catalog_nodes()["simulate_stem_haadf"]
    reloaded = PipelineNode.from_json(node.to_json())
    assert reloaded.name == "simulate_stem_haadf"
    assert reloaded.category == "simulation"


@sea_only
def test_node_propagates_each_probe_in_a_window(gold):
    """A probe window is recorded in the result's metadata and gives a finite image."""
    from pyslice.nodes import simulate_stem_haadf

    tiled = Loader(atoms=bulk("Au", "fcc", a=4.08, cubic=True).repeat((4, 4, 1))).load().sea
    image = simulate_stem_haadf(tiled, probe_window_angstrom=8.0, **FAST)
    assert np.asarray(image.data).shape == (2, 2)
    assert np.all(np.isfinite(np.asarray(image.data)))
    assert image.metadata.Simulation.probe_window_angstrom == 8.0


@sea_only
def test_node_refuses_a_negative_probe_window(gold):
    """A negative window names the two values it may take."""
    from pyslice.nodes import simulate_stem_haadf

    with pytest.raises(ValueError, match="probe_window_angstrom"):
        simulate_stem_haadf(gold, probe_window_angstrom=-1.0)
