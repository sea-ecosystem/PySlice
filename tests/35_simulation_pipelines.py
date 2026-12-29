"""The simulation steps, ready-made pipelines and panel declarations.

Runs on 16 argon atoms with a Lennard-Jones force field, on the CPU.
"""
import inspect
from typing import get_args

import numpy as np
import pytest

pytest.importorskip("pySEA.sea_eco")

from ase import Atoms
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
    ({}, ["ADF 30 to 45 mrad", "BF 0 to 15 mrad"]),
    ({"bf": False}, ["ADF 30 to 45 mrad"]),
    ({"atoms": "frozen phonons", "adf": False, "bf": False, "exit_wave": True}, ["Exit wave"]),
    ({"atoms": "MD trajectory", "camera": True, "camera_energy": "resolved", "exit_wave": True},
     ["ADF 30 to 45 mrad", "BF 0 to 15 mrad", "Exit wave", "Vibrational EELS", "sum"]),
    ({"camera": True, "segmented": True}, ["ADF 30 to 45 mrad", "BF 0 to 15 mrad", "Segmented 0 to 30 mrad", "4D-STEM"]),
    ({"calculation": "Fast-STEM", "adf": False}, ["simulate_fast_stem"]),
    ({"atoms": "MD trajectory", "adf": False, "bf": False, "beam": "tem", "image_camera": True,
      "image_camera_energy": "resolved"}, ["Vibrational EELS", "sum"]),
    ({"beam": "tem", "adf": False, "bf": False, "camera": True, "image_camera": True}, ["Diffraction", "TEM image"]),
])
def test_multislice_pipeline_returns_only_what_is_switched_on(trajectory, choices, names):
    choices = dict(choices)
    pipeline = pipeline_factories.multislice()
    pipeline.parameters = {**pipeline.parameters, "adf_inner_mrad": 30.0, "adf_outer_mrad": 45.0, "beam": choices.pop("beam", "stem"),
                           "voltage_eV": 1e5, "sampling_angstrom": 0.15}
    _set(pipeline, "propagate_multislice", slice_thickness_angstrom=2.0, scan_pixels=1)
    _set(pipeline, "frozen phonons", count=2)
    results = pipeline.execute({"structure": trajectory, **choices})
    results = results if isinstance(results, list) else [results]
    assert [result.name.split(" of ")[0] for result in results] == names


def _raised(structure, **settings):
    """Return the exit waves of a probe focused below the sample."""
    return steps.propagate_multislice(structure, **{
        "scan_pixels": 1, "voltage_eV": 2e5, "sampling_angstrom": 0.15, "slice_thickness_angstrom": 2.0, "aperture_mrad": 10.0,
        "defocus_angstrom": -1000.0, **settings,
    })


@pytest.fixture(scope="module")
def wide_argon():
    """Return a sheet of argon wide enough for a raised probe."""
    return Loader(atoms=bulk("Ar", "fcc", a=5.0, cubic=True) * (8, 8, 1)).load().sea


def test_the_midgley_geometry_puts_each_bragg_angle_at_its_own_place(wide_argon):
    waves = _raised(wide_argon)
    pattern = steps.camera_frames(steps.waves_in_image_plane(waves))
    assert pattern.name.startswith("Image plane")
    kx, ky = (np.asarray(axis.values) for axis in pattern.dimensions)
    centre = np.unravel_index(np.argmax(pattern.data), pattern.data.shape)
    assert abs(kx[centre[0]]) < 0.02 and abs(ky[centre[1]]) < 0.02
    # The (200) spot at 2/a = 0.4 1/Å, against the empty place halfway to it.
    row = np.asarray(pattern.data)[:, centre[1]]
    near = np.abs(kx - 0.4) < 0.08
    assert kx[near][np.argmax(row[near])] == pytest.approx(0.4, abs=0.03)
    assert row[near].max() > 1.5 * row[np.abs(kx - 0.27) < 0.03].max()
    assert np.sum(pattern.data) == pytest.approx(np.sum(steps.camera_frames(waves).data), rel=1e-3)


def test_a_lacbed_aperture_passes_the_direct_beam_only(wide_argon):
    waves = _raised(wide_argon)
    whole = steps.camera_frames(waves)
    passed = steps.camera_frames(steps.select_in_crossover_plane(waves, aperture_radius_angstrom=5.0))
    # The first Bragg focus is 10 Å away: 0.4 1/Å times the wavelength times 1000 Å.
    beams = steps.select_in_crossover_plane(waves, aperture_radius_angstrom=5.0)
    there = steps.waves_in_image_plane(beams)
    focused = np.abs(np.asarray(there.data)[0, 0, 0]) ** 2
    distance = 0.02508 * there.metadata.Simulation.sample_to_crossover_angstrom
    x, y = (distance * np.asarray(axis.values) for axis in list(there.dimensions)[3:])
    pixel = x[1] - x[0]
    assert focused[np.hypot(x[:, None], y[None, :]) > 5.0 + pixel].sum() < 1e-6 * focused.sum()
    assert 0.5 * whole.data.sum() < passed.data.sum() < whole.data.sum()
    open_aperture = steps.camera_frames(steps.select_in_crossover_plane(waves, aperture_radius_angstrom=1000.0))
    np.testing.assert_allclose(open_aperture.data, whole.data, atol=1e-6 * whole.data.max())
    # What passes is an exit wave again, so every detector reads it at its own place.
    passed_all = steps.select_in_crossover_plane(waves, aperture_radius_angstrom=1000.0)
    np.testing.assert_allclose(passed_all.data, waves.data, atol=1e-5 * np.abs(waves.data).max())


def test_a_lacbed_aperture_can_pass_a_bragg_beam():
    # Thick enough that the Bragg beams outshine the rings around the direct beam's focus.
    waves = _raised(Loader(atoms=bulk("Ar", "fcc", a=5.0, cubic=True) * (8, 8, 8)).load().sea)
    bragg = 0.4 * 0.02508 * 1e3
    direct, diffracted, empty = (
        steps.camera_frames(steps.select_in_crossover_plane(waves, 2.0, *angles))
        for angles in ((0.0, 0.0), (bragg, 0.0), (bragg * np.cos(np.pi / 6), bragg / 2))
    )
    # The last is a place between the foci, as far from the direct beam as the Bragg beam.
    assert direct.data.sum() > diffracted.data.sum() > 1.5 * empty.data.sum()
    # The disc of the Bragg beam is centred on its own scattering vector.
    kx = np.asarray(diffracted.dimensions[0].values)
    assert np.sum(diffracted.data * kx[:, None]) / diffracted.data.sum() == pytest.approx(0.4, abs=0.1)
    with pytest.raises(ValueError, match="outside the cell"):
        steps.select_in_crossover_plane(waves, 3.0, beam_angle_x_mrad=500.0)


def test_a_scan_does_not_move_the_crossover_plane(wide_argon):
    waves = _raised(wide_argon, scan_pixels=2)
    each = np.asarray(steps.annular_dark_field(steps.waves_in_image_plane(waves), 0.0, 3.0).data)
    np.testing.assert_allclose(each, each.mean(), rtol=0.05)


@pytest.mark.parametrize("settings", [{"defocus_angstrom": 0.0}, {"defocus_angstrom": 1000.0}])
def test_the_crossover_must_be_below_the_sample(argon, settings):
    with pytest.raises(ValueError, match="focused below the sample"):
        steps.waves_in_image_plane(_raised(argon, **settings))


def test_a_parallel_beam_has_no_crossover_to_select_in(argon):
    with pytest.raises(ValueError, match="focused below the sample"):
        steps.select_in_crossover_plane(_raised(argon, beam="tem"))


def test_widening_repeats_across_the_beam_and_keeps_the_frames(trajectory):
    widened = steps.widen_cell(trajectory, smallest_width_angstrom=12.0)
    before, after = (atomic_structure_to_trajectory(item) for item in (trajectory, widened))
    assert after.n_frames == before.n_frames
    assert after.box_matrix[2, 2] == pytest.approx(before.box_matrix[2, 2])
    assert min(after.box_matrix[0, 0], after.box_matrix[1, 1]) >= 12.0
    assert steps.widen_cell(trajectory, smallest_width_angstrom=1.0) is trajectory


def test_a_probe_wider_than_the_cell_is_reported(argon):
    reports = []
    previous = eco.set_readings_handler(reports.append)
    try:
        _raised(argon)
    finally:
        eco.set_readings_handler(previous)
    assert any("overlaps its neighbours" in (report.get("message") or "") for report in reports)


def test_every_technique_runs_on_what_its_panel_offers():
    templates = _panels()["multislice"]["templates"]["choices"]
    assert [(entry["view"], entry["label"]) for entry in templates] == [
        *(("stem", label) for label in ("Imaging", "SCBED", "SNBED", "Midgley", "LACBED", "Exit wave")),
        *(("tem", label) for label in ("High-resolution image", "Diffraction", "Exit wave", "Vibrational EELS")),
    ]
    settings = {
        f"{item['node']}.{item['keyword']}" if item.get("node") else item["binding"]
        for section in _panels()["multislice"]["sections"] for item in section["inputs"]
    }
    switches = {section["switch"]: section for section in _panels()["multislice"]["sections"] if section["group"]}
    for entry in templates:
        on = [name for name, value in entry["values"].items() if name in switches and value is True]
        assert on, entry["label"]
        assert {name for name in entry["values"] if name not in switches} <= settings | {"atoms", "widen_cell", "calculation", "selected_area_aperture"}
        for name in on:
            for condition in switches[name]["when"]:
                value = entry["view"] if condition["binding"] == "beam" else entry["values"].get(condition["binding"])
                assert value is None or value in condition["values"], (entry["label"], condition)


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("beam", ["tem", "stem"])
def test_a_camera_resolves_the_energy_in_either_space(trajectory, beam, image):
    waves = _parallel(trajectory) if beam == "tem" else _raised(trajectory)
    waves = steps.waves_in_image_plane(waves) if image else waves
    camera = {"camera_pixels": 20, "camera_pixel_size": 0.5}
    resolved, whole = steps.vibrational_eels(waves, **camera), steps.camera_frames(waves, **camera)
    assert [axis.name for axis in resolved.dimensions] == ["frequency", *(axis.name for axis in whole.dimensions)]
    for mine, other in zip(list(resolved.dimensions)[1:], whole.dimensions):
        np.testing.assert_allclose(mine.values, other.values)
    assert resolved.data.shape[1:] == (20, 20) and np.max(resolved.data) > 0


def _parallel(structure, **settings):
    """Return the exit waves of a parallel beam."""
    return steps.propagate_multislice(
        structure, beam="tem", scan_pixels=4, voltage_eV=2e5, sampling_angstrom=0.15, slice_thickness_angstrom=2.0, **settings,
    )


def _image(waves, **lens):
    """Return the TEM image of the waves of a parallel beam."""
    return steps.camera_frames(steps.waves_in_image_plane(waves, **lens))


def test_tem_is_one_beam_whatever_the_probe_settings_say(argon):
    reports = []
    previous = eco.set_readings_handler(reports.append)
    try:
        waves = _parallel(argon, aperture_mrad=30.0, defocus_angstrom=500.0, probe_window_angstrom=5.0)
    finally:
        eco.set_readings_handler(previous)
    record = waves.metadata.Simulation
    assert waves.data.shape[:3] == (1, 1, 1)
    assert (record.beam, record.aperture_mrad, record.defocus_angstrom, record.probe_window_angstrom) == ("tem", 0, 0, 0)
    image = _image(waves)
    assert [(axis.name, axis.units) for axis in image.dimensions] == [("x", "Å"), ("y", "Å")]
    assert np.mean(image.data) == pytest.approx(1.0, abs=0.02)  # the beam's own intensity
    previews = [report["images"]["image"] for report in reports if report.get("images")]
    np.testing.assert_allclose(previews[-1], image.data, rtol=1e-4)


def test_underfocus_with_spherical_aberration_makes_atoms_dark(argon):
    waves = _parallel(argon)
    wavelength_A, cs_mm = 0.02508, 1.0
    scherzer = 1.2 * np.sqrt(cs_mm * 1e7 * wavelength_A)
    aperture = 1e3 * 1.5 * (cs_mm * 1e7) ** -0.25 * wavelength_A ** 0.25
    phase = np.angle(steps.exit_wave(waves).data[0, 0, 0])
    settings = {"spherical_aberration_mm": cs_mm, "objective_aperture_mrad": aperture}
    under = _image(waves, defocus_angstrom=scherzer, **settings).data
    assert np.corrcoef(phase.ravel(), under.ravel())[0, 1] < -0.3


def test_a_camera_wider_than_the_cell_sees_it_repeat(argon):
    waves = steps.waves_in_image_plane(_parallel(argon), defocus_angstrom=300.0)
    cell = float(np.ptp(np.asarray(steps.camera_frames(waves).dimensions[0].values))) * (1 + 1 / (waves.data.shape[3] - 1))
    count = 60
    image = np.asarray(steps.camera_frames(waves, 2 * count, cell / count).data)
    assert image.mean() == pytest.approx(1.0, abs=0.02)
    np.testing.assert_allclose(image[:count], image[count:], rtol=1e-5)


def test_scattering_detectors_refuse_a_tem_image(argon):
    waves = steps.waves_in_image_plane(_parallel(argon))
    with pytest.raises(ValueError, match="already in the image plane"):
        steps.annular_dark_field(waves, 0.0, 30.0)


def test_the_segments_add_up_to_the_annular_detector(waves):
    ring = steps.annular_dark_field(waves, 10.0, 30.0)
    segmented = steps.segmented_detector(waves, 10.0, 30.0, segments=4, rings=2, rotation_deg=45.0)
    assert [axis.name for axis in segmented.dimensions] == ["segment", "x", "y"] and len(segmented.data) == 8
    np.testing.assert_allclose(np.sum(segmented.data, axis=0), ring.data, rtol=1e-5)
    inner = steps.annular_dark_field(waves, 10.0, 20.0)
    np.testing.assert_allclose(np.sum(segmented.data[:4], axis=0), inner.data, rtol=1e-5)


def test_a_segment_sees_the_beam_deflected_towards_it():
    # A probe 0.5 Å to the +x side of a lone atom is pulled towards -x: the third of four segments, turned by -45 degrees.
    atom = Loader(atoms=Atoms("Au", positions=[(8.0, 8.0, 1.0)], cell=(16.0, 16.0, 2.0), pbc=True)).load().sea
    wave = steps.propagate_multislice(atom, voltage_eV=1e5, aperture_mrad=20.0, scan_pixels=2, scan_pixels_y=1,
                                      scan_field_of_view_angstrom=2.0, sampling_angstrom=0.1, slice_thickness_angstrom=1.0)
    x = np.asarray(wave.dimensions[0].values)
    segments = np.asarray(steps.segmented_detector(wave, 0.0, 40.0, rotation_deg=-45.0).data)
    difference = segments[0] - segments[2]
    for column, position in enumerate(x):
        assert np.sign(difference[column, 0]) == -np.sign(position - 8.0), (x, difference)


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
    assert set(panels) == {"molecular_dynamics", "multislice", "vibrational_eels_from_md"}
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


def _adf(argon, **scan):
    """Return a dark-field image of argon over a scan."""
    return steps.annular_dark_field(steps.propagate_multislice(argon, **{**BEAM, **scan}), 30.0, 45.0)


def test_a_scan_has_a_field_of_view_and_square_pixels(argon):
    image = _adf(argon, scan_pixels=4, scan_pixels_y=2, scan_field_of_view_angstrom=4.0)
    x, y = (np.asarray(axis.values) for axis in image.dimensions)
    middle = atomic_structure_to_trajectory(argon).box_matrix[0, 0] / 2
    np.testing.assert_allclose(x - middle, [-1.5, -0.5, 0.5, 1.5], atol=1e-6)
    np.testing.assert_allclose(y - middle, [-0.5, 0.5], atol=1e-6)
    with pytest.raises(ValueError, match="scan must not be negative"):
        _adf(argon, scan_field_of_view_angstrom=-1.0)


def test_a_turned_scan_turns_the_image(argon):
    scan = {"scan_pixels": 3, "scan_field_of_view_angstrom": 4.0}
    # Off the atoms' symmetry: tilt the comparison by moving the atoms, not the scan.
    trajectory = atomic_structure_to_trajectory(argon)
    trajectory.positions[:, 0, :2] += (0.7, 0.3)
    plain, turned = (np.asarray(_adf(trajectory.sea, **scan, scan_rotation_deg=angle).data) for angle in (0.0, 90.0))
    assert np.ptp(plain) > 0.05 * plain.max()
    np.testing.assert_allclose(turned, plain[::-1].T, rtol=1e-2)


def test_a_turned_scan_does_not_move_the_crossover_plane(wide_argon):
    waves = _raised(wide_argon, scan_pixels=2, scan_field_of_view_angstrom=6.0, scan_rotation_deg=30.0)
    each = np.asarray(steps.annular_dark_field(steps.waves_in_image_plane(waves), 0.0, 3.0).data)
    np.testing.assert_allclose(each, each.mean(), rtol=0.05)


@pytest.mark.parametrize("pixel_mrad", [1.0, 7.0])
def test_a_camera_keeps_the_intensity_it_covers(waves, pixel_mrad):
    whole = steps.camera_frames(waves)
    np.testing.assert_allclose(whole.data, steps.diffraction_4dstem(waves).data)
    pixels = int(2 * 130 / pixel_mrad)  # wider than the waves
    seen = steps.camera_frames(waves, camera_pixels=pixels, camera_pixel_size=pixel_mrad)
    assert np.asarray(seen.data).shape == (2, 2, pixels, pixels)
    np.testing.assert_allclose(np.sum(seen.data, axis=(2, 3)), np.sum(whole.data, axis=(2, 3)), rtol=1e-6)
    wavelength = 0.03701  # Å at 100 kV
    k = np.asarray(seen.dimensions[2].values)
    assert k[pixels // 2] == 0 and (k[1] - k[0]) * wavelength * 1e3 == pytest.approx(pixel_mrad, rel=1e-3)
    assert seen.metadata.Simulation.to_dict()["camera_largest_angle_mrad"] == pytest.approx(pixels * pixel_mrad / 2)


def test_a_camera_needs_pixels_and_their_size(waves):
    with pytest.raises(ValueError, match="both"):
        steps.camera_frames(waves, camera_pixels=16)


def test_a_parallel_beam_makes_spots_on_the_camera(argon):
    waves = steps.propagate_multislice(argon, beam="tem", voltage_eV=1e5, sampling_angstrom=0.15, slice_thickness_angstrom=2.0)
    seen = np.asarray(steps.camera_frames(waves, camera_pixels=200, camera_pixel_size=0.5).data)
    whole = np.asarray(steps.camera_frames(waves).data)
    assert seen.max() == pytest.approx(whole.max())  # the direct beam stays in one pixel
    assert seen[100, 100] == seen.max()


@pytest.mark.parametrize(("angles", "cameras", "expected"), [
    ([20.0], [], 0.05), ([400.0], [], 0.03701 / (3 * 1.2 * 0.4)), ([], [(100, 8.0)], 0.03701 / (3 * 1.2 * 0.4)),
])
def test_the_wave_pixel_holds_every_angle_measured(argon, angles, cameras, expected):
    waves = steps.propagate_multislice(
        argon, **{**BEAM, "sampling_angstrom": 0.0, "scan_pixels": 1, "slice_thickness_angstrom": 6.0},
        measured_angles_mrad=angles, cameras=cameras,
    )
    assert waves.metadata.Simulation.sampling_angstrom == pytest.approx(expected, rel=1e-3)


def test_the_multislice_pipeline_measures_with_its_camera(argon):
    pipeline = eco.Pipeline.from_json(pipeline_factories.multislice().to_json())
    pipeline.parameters = {**pipeline.parameters, "camera_pixels": 20, "camera_pixel_mrad": 40.0, "aperture_mrad": 20.0}
    _set(pipeline, "propagate_multislice", scan_pixels=2, scan_pixels_y=1, slice_thickness_angstrom=6.0)
    result = pipeline.execute({"structure": argon, "adf": False, "bf": False, "camera": True})
    result = result[0] if isinstance(result, (tuple, list)) else result
    assert np.asarray(result.data).shape == (2, 1, 20, 20)
    simulation = result.metadata.Simulation.to_dict()
    assert simulation["sampling_angstrom"] == pytest.approx(0.02508 / (3 * 1.2 * 0.4), rel=1e-3)
