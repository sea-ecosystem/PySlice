"""The simulation steps, ready-made pipelines and panel declarations.

Runs on 16 argon atoms with a Lennard-Jones force field, on the CPU.
"""
import inspect
from typing import get_args

import numpy as np
import pytest

pytest.importorskip("pySEA.sea_eco")

from ase.build import bulk  # noqa: E402

from pyslice import pipeline_factories, pipeline_steps as steps  # noqa: E402
from pyslice.data.atomic_structure import atomic_structure_to_trajectory  # noqa: E402
from pyslice.io.loader import Loader  # noqa: E402
from pySEA.sea_eco import pipeline as eco  # noqa: E402

LENNARD_JONES = {"force_field": "lennard-jones"}
BEAM = {
    "voltage_eV": 1e5, "sampling_angstrom": 0.15, "slice_thickness_angstrom": 2.0, "scan_pixels": 2,
    "preview_inner_mrad": 30.0, "preview_outer_mrad": 45.0,
}


def _data(signal):
    """Return a Signal's data as an array."""
    return np.asarray(signal.data)


@pytest.fixture(scope="module")
def argon():
    """Return a static argon slab as an ``atomic-structure`` collection."""
    return Loader(atoms=bulk("Ar", "fcc", a=5.26, cubic=True) * (2, 2, 1)).load().sea


@pytest.fixture(scope="module")
def equilibrated(argon):
    """Return argon equilibrated at 20 K."""
    return steps.equilibrate_structure(
        argon, temperature_K=20.0, timestep_fs=5.0, temperature_spread_K=8.0, max_steps=2000, **LENNARD_JONES,
    )


@pytest.fixture(scope="module")
def trajectory(equilibrated):
    """Return six evenly spaced frames of argon at 20 K."""
    return steps.run_molecular_dynamics(
        equilibrated, temperature_K=20.0, timestep_fs=5.0, steps=60, save_every=10, ensemble="nve", **LENNARD_JONES,
    )


@pytest.fixture(scope="module")
def waves(trajectory):
    """Return the exit waves of every trajectory frame."""
    return steps.propagate_multislice(trajectory, **BEAM)


def test_production_starts_from_the_equilibrated_velocities(equilibrated):
    first = steps.run_molecular_dynamics(
        equilibrated, temperature_K=20.0, timestep_fs=0.001, steps=1, save_every=1, ensemble="nve", **LENNARD_JONES,
    )
    before = atomic_structure_to_trajectory(equilibrated).velocities[-1]
    after = atomic_structure_to_trajectory(first).velocities[0]
    assert np.any(before)
    assert np.allclose(after, before, rtol=1e-3, atol=1e-6)


def test_a_stopped_run_keeps_the_frames_it_saved(equilibrated):
    frames = []

    def listen(report):
        """Count the frames saved so far."""
        if report.get("phase") == "production":
            frames.append(report["values"]["frames_saved"])

    previous = eco.set_readings_handler(listen)
    previous_stop = eco.set_stop_check(lambda: bool(frames) and frames[-1] >= 3)
    try:
        kept = steps.run_molecular_dynamics(
            equilibrated, temperature_K=20.0, timestep_fs=5.0, steps=1000, save_every=10, **LENNARD_JONES,
        )
    finally:
        eco.set_readings_handler(previous)
        eco.set_stop_check(previous_stop)
    assert 3 <= atomic_structure_to_trajectory(kept).n_frames < 20


def test_frozen_phonons_without_displacement_equal_the_static_image(argon):
    still = steps.frozen_phonon_configurations(argon, count=2, rms_displacement_angstrom=0.0)
    images = [
        _data(steps.annular_dark_field(steps.propagate_multislice(atoms, **BEAM), 30.0, 45.0)) for atoms in (argon, still)
    ]
    assert np.allclose(images[0], images[1], rtol=1e-9)


def test_frozen_phonons_have_the_displacement_and_seed_asked_for(argon):
    make = lambda seed: atomic_structure_to_trajectory(  # noqa: E731
        steps.frozen_phonon_configurations(argon, count=200, rms_displacement_angstrom=0.1, seed=seed)
    ).positions
    moved = make(1)
    assert np.array_equal(moved, make(1)) and not np.array_equal(moved, make(2))
    moves = moved - atomic_structure_to_trajectory(argon).positions
    assert np.sqrt(np.mean(np.sum(moves**2, axis=-1))) == pytest.approx(0.1, rel=0.05)


@pytest.mark.parametrize("scan_pixels", [2, 5])
def test_prism_gives_the_waves_of_multislice(argon, scan_pixels):
    # 70 pixels per side: on an odd grid the ordinary probe sits half a pixel off the position asked for.
    beam = {**BEAM, "sampling_angstrom": 0.1503, "scan_pixels": scan_pixels}
    waves = [_data(steps.propagate_multislice(argon, **beam, method=method)) for method in ("multislice", "prism")]
    assert np.allclose(waves[0], waves[1], rtol=1e-6, atol=1e-6 * np.abs(waves[0]).max())


def test_every_measurement_keeps_calibrated_axes(waves):
    names = lambda signal: [axis.name for axis in signal.dimensions]  # noqa: E731
    assert names(steps.annular_dark_field(waves, 30.0, 45.0)) == ["x", "y"]
    assert names(steps.diffraction_4dstem(waves)) == ["x", "y", "kx", "ky"]
    assert names(steps.vibrational_eels(waves)) == ["x", "y", "frequency", "kx", "ky"]
    assert np.iscomplexobj(_data(steps.exit_wave(waves)))


def test_vibrational_eels_refuses_frames_that_are_not_a_time_series(argon):
    shaken = steps.propagate_multislice(steps.frozen_phonon_configurations(argon, count=3), **BEAM)
    with pytest.raises(ValueError, match="molecular dynamics in time order"):
        steps.vibrational_eels(shaken)


def test_listening_does_not_change_the_result(argon):
    shaken = steps.frozen_phonon_configurations(argon, count=3)
    alone = _data(steps.propagate_multislice(shaken, **BEAM))
    with eco.record_readings() as record:
        heard = _data(steps.propagate_multislice(shaken, **BEAM))
    assert np.array_equal(alone, heard)
    assert record.to_signals()


def test_a_detector_beyond_the_kept_angles_is_said_at_the_start(argon):
    heard = []
    previous = eco.set_readings_handler(heard.append)
    try:
        steps.propagate_multislice(argon, **{**BEAM, "preview_inner_mrad": 90.0, "preview_outer_mrad": 150.0})
    finally:
        eco.set_readings_handler(previous)
    assert "starts at 90 mrad" in heard[0]["message"]
    assert "sampling below" in heard[0]["message"]


def _set(pipeline, alias, **settings):
    """Set keywords of one step of a pipeline."""
    node = pipeline._resolve_node(alias)
    node.set_attributes(default_kwargs={**node.default_kwargs, **settings})


def _quick_dynamics(pipeline):
    """Make a dynamics pipeline run on argon in a second."""
    pipeline.parameters = {
        **pipeline.parameters, **LENNARD_JONES, "settings": "custom", "temperature_K": 20.0, "timestep_fs": 5.0,
    }
    _set(pipeline, "repeat_small_cell", smallest_width_angstrom=5.0)
    _set(pipeline, "equilibrate_structure", temperature_spread_K=8.0, max_steps=2000)
    _set(pipeline, "run_molecular_dynamics", steps=60, save_every=10)
    return pipeline


def test_molecular_dynamics_pipeline_runs_after_a_round_trip_and_switches_off(argon):
    pipeline = _quick_dynamics(eco.Pipeline.from_json(pipeline_factories.molecular_dynamics().to_json()))
    frames = lambda **switches: atomic_structure_to_trajectory(  # noqa: E731
        pipeline.execute({"structure": argon, **switches})
    ).n_frames
    assert frames() == 6
    assert frames(relax=False, equilibrate=False) == 6


@pytest.mark.parametrize(("choices", "names"), [
    ({}, ["annular_dark_field"]),
    ({"atoms": "frozen phonons", "haadf": False, "exit_wave": True}, ["exit_wave"]),
    ({"atoms": "MD trajectory", "diffraction_4dstem": True, "vibrational_eels": True},
     ["annular_dark_field", "diffraction_4dstem", "vibrational_eels", "sum"]),
])
def test_multislice_pipeline_returns_only_what_is_switched_on(trajectory, choices, names):
    pipeline = pipeline_factories.multislice()
    pipeline.parameters = {"adf_inner_mrad": 30.0, "adf_outer_mrad": 45.0}
    _set(pipeline, "propagate_multislice", voltage_eV=1e5, sampling_angstrom=0.15, slice_thickness_angstrom=2.0, scan_pixels=1)
    _set(pipeline, "frozen phonons", count=2)
    results = pipeline.execute({"structure": trajectory, **choices})
    results = results if isinstance(results, list) else [results]
    assert [result.name.split(" of ")[0] for result in results] == names


def test_vibrational_eels_from_md_ends_in_a_spectrum(argon):
    pipeline = _quick_dynamics(pipeline_factories.vibrational_eels_from_md())
    _set(pipeline, "propagate_multislice", voltage_eV=1e5, sampling_angstrom=0.15, slice_thickness_angstrom=2.0)
    _trajectory, _resolved, spectrum = pipeline.execute({"structure": argon})
    assert [axis.name for axis in spectrum.dimensions] == ["frequency"]


def _panels():
    """Return PySlice's declared panels, by target."""
    return {
        target: entry for target, entry in eco.list_step_frontends().items()
        if entry["kind"] == "run-panel" and hasattr(pipeline_factories, target)
    }


def test_every_panel_setting_exists_in_the_pipeline_it_runs():
    panels = _panels()
    assert set(panels) == {"molecular_dynamics", "multislice", "fast_stem", "vibrational_eels_from_md"}
    for target, panel in panels.items():
        pipeline = getattr(pipeline_factories, target)()
        bindings = set(pipeline._input_binding_names()) | set(pipeline.parameters)
        assert {entry["binding"] for entry in panel["data"]} <= bindings
        assert panel["views"] is None or panel["views"]["binding"] in bindings
        settings = [setting for section in panel["sections"] for setting in section["inputs"]]
        conditions = [condition for part in [*settings, *panel["sections"]] for condition in part["when"]]
        assert {section["switch"] for section in panel["sections"] if section["switch"]} <= bindings
        for address in [setting["binding"] or (setting["node"], setting["keyword"]) for setting in settings] + [
            tuple(condition["binding"].split(".")) if "." in condition["binding"] else condition["binding"]
            for condition in conditions
        ]:
            if isinstance(address, str):
                assert address in bindings, address
            else:
                assert address[1] in inspect.signature(getattr(steps, pipeline._resolve_node(address[0]).name)).parameters, address


def test_every_plotted_reading_is_reported():
    squeezed = Loader(atoms=bulk("Ar", "fcc", a=5.0, cubic=True) * (2, 2, 1)).load().sea
    pipeline = _quick_dynamics(pipeline_factories.vibrational_eels_from_md())
    _set(pipeline, "propagate_multislice", voltage_eV=1e5, sampling_angstrom=0.15, slice_thickness_angstrom=2.0,
         scan_pixels=2, preview_inner_mrad=30.0, preview_outer_mrad=45.0)
    heard, images = {}, set()

    def listen(report):
        """Remember every reading and image by step and phase."""
        heard.setdefault(report["phase"], set()).update(report["values"])
        images.update(report.get("images") or {})

    previous = eco.set_readings_handler(listen)
    try:
        pipeline.execute({"structure": squeezed})
        pipeline_factories.fast_stem().execute({"structure": squeezed, "atoms": "frozen phonons"})
    finally:
        eco.set_readings_handler(previous)
    for panel in _panels().values():
        for plot in panel["plots"]:
            if plot["image"]:
                assert plot["image"] in images
            else:
                assert {plot["x"], *(line["reading"] for line in plot["series"])} <= heard[plot["phase"]], plot["title"]


def test_force_fields_offered_are_the_ones_the_steps_accept():
    sections = _panels()["molecular_dynamics"]["sections"]
    device = next(setting for section in sections for setting in section["inputs"] if setting["binding"] == "device")
    assert set(device["when"][0]["values"]) == set(get_args(steps.ForceField)) - {"lennard-jones"}
