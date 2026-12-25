"""Fast-STEM: the approximation itself, its pipeline and its panel."""
import inspect

import numpy as np
import pytest

pytest.importorskip("pySEA.sea_eco")

from ase import Atoms  # noqa: E402

from pyslice import pipeline_factories, pipeline_steps as steps  # noqa: E402
from pyslice.io.loader import Loader  # noqa: E402
from pySEA.sea_eco import pipeline as eco  # noqa: E402

BEAM = {"voltage_eV": 2e5, "aperture_mrad": 30.0, "sampling_angstrom": 0.1}


def _structure(symbols, positions, cell=(6.0, 7.0, 10.0)):
    """Return atoms in an orthogonal cell as an ``atomic-structure`` collection."""
    return Loader(atoms=Atoms(symbols, positions=positions, cell=cell, pbc=True)).load().sea


def _image(structure, **settings):
    """Return the Fast-STEM image and its two axes."""
    signal = steps.simulate_fast_stem(structure, **{**BEAM, **settings})
    return np.asarray(signal.data), *(np.asarray(axis.values) for axis in signal.dimensions), signal


def test_a_column_is_as_bright_as_the_sum_of_its_atoms():
    one, *_ = _image(_structure("Sr", [(3, 3, 1)]))
    four, *_ = _image(_structure("Sr4", [(3, 3, z) for z in (1, 3, 5, 7)]))
    np.testing.assert_allclose(four, 4 * one, rtol=1e-6, atol=1e-6 * one.max())


@pytest.mark.parametrize("cell", [(6.0, 7.0, 10.0), (6.05, 6.95, 10.0)])
def test_the_brightest_pixel_is_the_atom(cell):
    image, xs, ys, _signal = _image(_structure("Au", [(2.4, 4.3, 5)], cell))
    row, column = np.unravel_index(image.argmax(), image.shape)
    assert abs(xs[row] - 2.4) <= 0.1 and abs(ys[column] - 4.3) <= 0.1


def test_heavier_atoms_are_brighter_and_defocus_blurs():
    image, xs, ys, _signal = _image(_structure("AuO", [(1.5, 3.5, 5), (4.5, 3.5, 5)]))
    column = np.abs(ys - 3.5).argmin()
    assert image[np.abs(xs - 1.5).argmin(), column] > 5 * image[np.abs(xs - 4.5).argmin(), column]
    blurred, *_ = _image(_structure("AuO", [(1.5, 3.5, 5), (4.5, 3.5, 5)]), defocus_angstrom=150.0)
    assert blurred.max() < 0.8 * image.max()
    assert blurred.sum() == pytest.approx(image.sum(), rel=1e-6)


def test_the_pattern_follows_full_multislice():
    atoms = [(1.5, 1.75, 1), (4.5, 1.75, 1), (1.5, 5.25, 1), (4.5, 5.25, 1)]
    structure = _structure(["Mo", "S", "S", "Mo"], atoms, (6.0, 7.0, 2.0))
    waves = steps.propagate_multislice(structure, **{**BEAM, "sampling_angstrom": 0.05}, scan_pixels=12)
    full = steps.annular_dark_field(waves, 80.0, 150.0)
    image, xs, ys, _signal = _image(structure, sampling_angstrom=0.05)
    rows, columns = ([np.abs(axis - value).argmin() for value in np.asarray(scan.values)]
                     for axis, scan in zip((xs, ys), full.dimensions))
    assert np.corrcoef(image[np.ix_(rows, columns)].ravel(), np.asarray(full.data).ravel())[0, 1] > 0.9


def test_a_stopped_run_keeps_the_frames_done():
    frozen = steps.frozen_phonon_configurations(_structure("Sr", [(3, 3, 1)]), count=5)
    reports = []
    previous = eco.set_readings_handler(reports.append)
    stop = eco.set_stop_check(lambda: len(reports) >= 2)
    try:
        signal = steps.simulate_fast_stem(frozen, **BEAM)
    finally:
        eco.set_readings_handler(previous)
        eco.set_stop_check(stop)
    record = signal.metadata.Simulation.to_dict()
    assert record["frames"] == 2 and record["stopped_early"]
    assert reports[1]["values"]["image_change"] > 0 and reports[1]["images"]["image"].shape == signal.data.shape


def test_a_parallel_beam_is_refused():
    with pytest.raises(ValueError, match="focused probe"):
        steps.simulate_fast_stem(_structure("Sr", [(3, 3, 1)]), aperture_mrad=0.0)


def test_the_pipeline_and_its_panel():
    pipeline = pipeline_factories.fast_stem()
    image = pipeline.execute({"structure": _structure("Sr", [(3, 3, 1)]), "atoms": "frozen phonons"})
    image = image[0] if isinstance(image, (tuple, list)) else image
    assert image.metadata.Simulation.to_dict()["frames"] == 20
    panel = eco.list_step_frontends()["multislice"]
    settings = {setting["binding"] or setting["keyword"]: setting for section in panel["sections"] for setting in section["inputs"]
                if setting["binding"] or setting["node"] == pipeline_factories.CALCULATION_FAST_STEM}
    assert "calculation" in settings
    assert set(inspect.signature(steps.simulate_fast_stem).parameters) - {"structure"} <= set(settings)


def test_the_multislice_pipeline_offers_the_same_image():
    structure = _structure("Sr", [(3, 3, 1)])
    alone = pipeline_factories.fast_stem()
    alone._resolve_node("simulate_fast_stem").set_attributes(default_kwargs={"sampling_angstrom": 0.1})
    chosen = pipeline_factories.multislice()
    fast = chosen._resolve_node(pipeline_factories.CALCULATION_FAST_STEM)
    fast.set_attributes(default_kwargs={**fast.default_kwargs, "sampling_angstrom": 0.1})
    images = [pipeline.execute({"structure": structure, **choice}) for pipeline, choice in (
        (alone, {}), (chosen, {"calculation": pipeline_factories.CALCULATION_FAST_STEM}),
    )]
    images = [image[0] if isinstance(image, (tuple, list)) else image for image in images]
    np.testing.assert_allclose(images[0].data, images[1].data)
