"""Ready-made simulation pipelines, for sea-eco's pipeline catalog.

Each function builds one ordinary, editable sea-eco Pipeline from the nodes of
:mod:`pyslice.nodes`:

``molecular_dynamics``
    repeat a small cell -> relax -> equilibrate -> run, each step behind a switch.
``multislice``
    static atoms, frozen phonons or trajectory frames -> propagate -> HAADF,
    4D-STEM, exit wave and vibrational EELS, each behind a switch.
``fast_stem``
    the same choice of atoms -> an approximate dark-field image in seconds.
``vibrational_eels_from_md``
    a structure to its vibrational spectrum in one run.

Registered under sea-eco's ``pysea.sea_eco.pipeline_factories`` entry-point
group. The GUI a host draws for them is declared in
:mod:`pyslice.step_frontends`.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

from .data import seashell

#: What the atoms choice of the multislice pipeline offers, in its order.
ATOMS_STATIC = "static"
ATOMS_FROZEN_PHONONS = "frozen phonons"
ATOMS_TRAJECTORY = "MD trajectory"

#: Settings the three molecular-dynamics steps share, with their defaults: one
#: force field and one temperature run the whole pipeline (PIPE-25).
_FORCE_FIELD_PARAMETERS: Dict[str, Any] = {
    "force_field": "automatic",
    "device": "automatic",
    "orb_precision": "float32-high",
    "orb_weights_file": "",
    "fairchem_task": "omat",
    "lj_epsilon_eV": 0.0104,
    "lj_sigma_angstrom": 3.4,
    "lj_cutoff_angstrom": 0.0,
}
_DYNAMICS_PARAMETERS: Dict[str, Any] = {"temperature_K": 300.0, "timestep_fs": 1.0, "seed": 0}
#: How the steps choose what is not given (:mod:`pyslice.md.automatic`).
_CHOICE_PARAMETERS: Dict[str, Any] = {"settings": "automatic", "purpose": "images", "thoroughness": "standard"}

#: What the calculation choice of the multislice pipeline offers, in its order.
CALCULATION_FULL = "full"
CALCULATION_FAST_STEM = "Fast-STEM"

#: The beam, shared by the full calculation and Fast-STEM.
_BEAM_PARAMETERS: Dict[str, Any] = {
    "beam": "stem", "voltage_eV": 200_000.0, "aperture_mrad": 30.0, "defocus_angstrom": 0.0,
}

#: The detector, shared by the running preview and the final image.
_DETECTOR_PARAMETERS: Dict[str, Any] = {"adf_inner_mrad": 60.0, "adf_outer_mrad": 150.0}

#: The bright-field detector, on like the ADF, and the segmented one.
_MORE_ANNULAR_DETECTORS: Dict[str, Any] = {
    "bf_inner_mrad": 0.0, "bf_outer_mrad": 15.0, "segmented_inner_mrad": 0.0, "segmented_outer_mrad": 30.0,
}

#: The camera in reciprocal space, and in real space. Shared, like every angle, so that the
#: propagation can choose pixels that hold them, and each has the same pixels with and without energy resolution.
_CAMERA_PARAMETERS: Dict[str, Any] = {
    "camera_pixels": 64, "camera_pixel_mrad": 2.0, "image_camera_pixels": 256, "image_camera_pixel_angstrom": 0.1,
}

#: What a camera's energy choice offers, in its order.
ENERGY_ALL = "not resolved"
ENERGY_RESOLVED = "resolved"


def _step(name: str, *, alias: str | None = None, output: bool = False, switch: Dict[str, Any] | None = None,
          parameters: Dict[str, str] | None = None, **settings: Any) -> Any:
    """Return a fresh node of one simulation step, set up for its pipeline.

    Parameters
    ----------
    name : str
        A node of :func:`pyslice.nodes.catalog_nodes`.
    alias : str, optional
        Name inside the pipeline, by default the node's own.
    output : bool, optional
        Whether the run returns and stores this result, by default False.
    switch : dict, optional
        On/off switch, ``{"variable": ..., "default": ...}`` (PIPE-22).
    parameters : dict[str, str], optional
        Keywords that read a shared pipeline parameter, keyword to parameter.
    **settings : Any
        Keywords that differ from the function's own defaults.

    Returns
    -------
    PipelineNode
        The node, not yet in a pipeline.
    """
    from .nodes import catalog_nodes

    node = catalog_nodes()[name]
    node.alias = alias or name
    shared = {keyword: seashell.pipeline_parameter(parameter) for keyword, parameter in (parameters or {}).items()}
    node.set_attributes(
        default_kwargs={**(node.default_kwargs or {}), **settings, **shared}, return_output=output,
    )
    if switch:
        node.switch = dict(switch)
    return node


def _pipeline(name: str, nodes: Sequence[Any], short: str, long: str, use: Sequence[str], avoid: Sequence[str]) -> Any:
    """Return a pipeline of ``nodes`` with its catalog description.

    Parameters
    ----------
    name, short, long : str
        Catalog name and descriptions.
    nodes : Sequence[PipelineNode or Pipeline]
        Its steps, not yet connected.
    use, avoid : Sequence[str]
        When it is, and is not, the right pipeline (PIPE-27).

    Returns
    -------
    Pipeline
        The pipeline, in category ``simulation``.
    """
    return seashell.build_pipeline(
        nodes=list(nodes), name=name, origin="pyslice", category="simulation", short_description=short,
        long_description=long, use_cases=list(use), use_cases_avoid=list(avoid),
    )


def _dynamics_steps() -> list:
    """Return repeat, relax, equilibrate and run, sharing one force field.

    Returns
    -------
    list[PipelineNode]
        The four nodes, in order. All but the last have switches.
    """
    choices = {name: name for name in _CHOICE_PARAMETERS}
    force_field = {**choices, **{name: name for name in _FORCE_FIELD_PARAMETERS}}
    dynamics = {**force_field, **{name: name for name in _DYNAMICS_PARAMETERS}}
    return [
        _step("repeat_small_cell", switch={"variable": "repeat_cell", "default": True}, parameters=choices),
        _step("relax_structure", switch={"variable": "relax", "default": True}, parameters=force_field),
        _step("equilibrate_structure", switch={"variable": "equilibrate", "default": True}, parameters=dynamics),
        _step("run_molecular_dynamics", parameters=dynamics),
    ]


def molecular_dynamics() -> Any:
    """Build structure -> repeat -> relax -> equilibrate -> molecular dynamics.

    ::

        structure -> repeat_small_cell [repeat_cell=true] -> relax_structure [relax=true]
                  -> equilibrate_structure [equilibrate=true] -> run_molecular_dynamics [production=true]

    Returns
    -------
    Pipeline
        Bound to ``"structure"``. With ``production`` off it returns the
        equilibrated, or only relaxed, structure. With ``settings`` at
        ``"automatic"`` the steps choose their own settings from the atoms, for
        ``purpose`` and ``thoroughness``; ``"custom"`` uses the ones given.

    Raises
    ------
    ImportError
        If sea-eco is not installed.

    See Also
    --------
    multislice : What the trajectory is for.
    """
    repeat, relax, equilibrate, production = nodes = _dynamics_steps()
    production.switch = {"variable": "production", "default": True}
    production.set_attributes(return_output=True)
    pipeline = _pipeline(
        "molecular_dynamics", nodes,
        "Relax a structure, bring it to temperature, and record a trajectory (PySlice).",
        "Repeats a small cell, relaxes the atoms, equilibrates until temperature and energy are steady, then records "
        "a trajectory that continues from the equilibrated velocities. Chooses its settings from the atoms unless "
        "they are set to custom. One force field and temperature serve every step, and each step can be switched off.",
        ["Thermal motion for multislice, 4D-STEM or vibrational EELS."],
        ["An image with thermal scattering only: frozen phonons in the multislice pipeline are much faster."],
    )
    pipeline.bind_input(repeat, name="structure")
    pipeline.connect(repeat, relax)
    pipeline.connect(relax, equilibrate)
    pipeline.connect(equilibrate, production)
    pipeline.parameters = {**_CHOICE_PARAMETERS, **_FORCE_FIELD_PARAMETERS, **_DYNAMICS_PARAMETERS}
    pipeline.set_output_policy(production, store_output=True)
    return pipeline


def _camera(name: str, short: str, switch: str, pixel: str, *before: Any) -> Tuple[Any, Sequence[Any]]:
    """Return a camera, with or without energy resolution, as one switched part, off by default.

    Parameters
    ----------
    name, short : str
        Its name and one-line description.
    switch : str
        The variable that turns it on, and the start of its parameters.
        ``<switch>_energy`` chooses whether energies are told apart.
    pixel : str
        The shared parameter that holds its pixel size.
    *before : PipelineNode
        Steps the waves pass first, in order.

    Returns
    -------
    tuple[Pipeline, Sequence[PipelineNode]]
        The part, and those of its steps that read the waves. The pipeline that
        holds it connects them.
    """
    shared = {"camera_pixels": f"{switch}_pixels", "camera_pixel_size": pixel}
    frames = _step("camera_frames", alias=ENERGY_ALL, output=True, parameters=shared)
    transform = _step("vibrational_eels", alias=f"{switch}_eels", output=True, parameters=shared)
    total = seashell.eco_node("sum")
    total.alias = f"{switch}_spectrum"
    # Over the camera, the last two axes, with or without a scan.
    total.set_attributes(default_kwargs={**(total.default_kwargs or {}), "dims": [-2, -1]}, return_output=True)
    total.short_description = "Sum over the camera: one spectrum at each probe position."
    resolved = seashell.build_pipeline(nodes=[transform, total], name=ENERGY_RESOLVED)
    resolved.short_description = "Vibrational EELS in every camera pixel, and its summed spectrum. Needs MD frames in time order."
    resolved.connect(transform, total)
    readers = [frames, transform]
    energy = seashell.build_pipeline(
        nodes=[frames, resolved], name=f"{name}, energy", choose={"variable": f"{switch}_energy", "default": ENERGY_ALL},
    )
    energy.short_description = "All energies in one frame, or a frame at each energy."
    for step in (transform, total):
        resolved.set_output_policy(step, store_output=True)
    energy.set_output_policy(frames, store_output=True)
    part = seashell.build_pipeline(nodes=[*before, energy], name=name)
    part.short_description = short
    for source, target in zip(before, before[1:]):
        part.connect(source, target)
    for reader in readers if before else []:
        part.connect(before[-1], reader)
    part.switch = {"variable": switch, "default": False}
    return part, before[:1] or readers


def _atoms_choice() -> Any:
    """Return the choice of what the beam passes through.

    Returns
    -------
    Pipeline
        ``atoms``: static, frozen phonons or MD trajectory (PIPE-17), read from
        ``"structure"`` and passed on as ``"chosen_atoms"``.
    """
    static = _step("select_trajectory_frames", alias=ATOMS_STATIC, start=0, stop=1)
    static.short_description = "The first frame alone, without thermal motion."
    frozen = _step("frozen_phonon_configurations", alias=ATOMS_FROZEN_PHONONS)
    frames = _step("select_trajectory_frames", alias=ATOMS_TRAJECTORY)
    alternatives = [static, frozen, frames]
    for alternative in alternatives:
        alternative.input_refs = ["structure"]
    atoms = seashell.build_pipeline(
        nodes=alternatives, name="Atoms", choose={"variable": "atoms", "default": ATOMS_STATIC, "result": "chosen_atoms"},
    )
    atoms.short_description = "What the beam passes through: one static structure, frozen phonons, or MD frames."
    return atoms


def _full_calculation() -> Any:
    """Return the propagation and every detector on its exit waves.

    Returns
    -------
    Pipeline
        The alternative ``"full"`` of :func:`multislice`, reading
        ``"chosen_atoms"``.
    """
    beam = {name: name for name in _BEAM_PARAMETERS}
    propagate = _step(
        "propagate_multislice", sampling_angstrom=0.0, scan_pixels=16, scan_pixels_y=16, scan_field_of_view_angstrom=10.0,
        measured_angles_mrad=[
            seashell.pipeline_parameter(name) for name in (*_DETECTOR_PARAMETERS, *_MORE_ANNULAR_DETECTORS) if "outer" in name
        ],
        cameras=[
            [seashell.pipeline_parameter(name) for name in ("camera_pixels", "camera_pixel_mrad")],
        ],
        parameters={**beam, "preview_inner_mrad": "adf_inner_mrad", "preview_outer_mrad": "adf_outer_mrad"},
    )
    propagate.input_refs = ["chosen_atoms"]
    aperture = _step("select_in_crossover_plane", alias="selected_area_aperture",
                     switch={"variable": "selected_area_aperture", "default": False})
    detectors = [
        _step("annular_dark_field", output=True, switch={"variable": "adf", "default": True},
              parameters={"inner_mrad": "adf_inner_mrad", "outer_mrad": "adf_outer_mrad"}),
        _step("annular_dark_field", alias="bright_field", output=True, switch={"variable": "bf", "default": True},
              parameters={"inner_mrad": "bf_inner_mrad", "outer_mrad": "bf_outer_mrad"}),
        _step("segmented_detector", output=True, switch={"variable": "segmented", "default": False},
              parameters={"inner_mrad": "segmented_inner_mrad", "outer_mrad": "segmented_outer_mrad"}),
        _step("exit_wave", output=True, switch={"variable": "exit_wave", "default": False}),
    ]
    reciprocal, diffraction = _camera(
        "Camera, reciprocal space", "Diffraction at every probe position.", "camera", "camera_pixel_mrad",
    )
    real, image = _camera(
        "Camera, real space", "The image plane: the TEM image, or Midgley's plane under a raised probe.", "image_camera",
        "image_camera_pixel_angstrom", _step("waves_in_image_plane"),
    )
    full = seashell.build_pipeline(nodes=[propagate, aperture, *detectors, reciprocal, real], name=CALCULATION_FULL)
    full.short_description = "Propagates through the atoms slice by slice, and measures the exit waves."
    full.connect(propagate, aperture)
    for first in (*detectors, *diffraction, *image):
        full.connect(aperture, first)
    for measured in detectors:
        full.set_output_policy(measured, store_output=True)
    return full


def multislice() -> Any:
    """Build atoms -> propagate -> images, diffraction and spectra.

    ::

        structure -> widen_cell [widen_cell=false] -> atoms: static | frozen phonons | MD trajectory
                  -> calculation: full | Fast-STEM

        full: propagate_multislice -> select_in_crossover_plane [selected_area_aperture=false]
                -> annular_dark_field       [adf=true]
                -> bright_field             [bf=true]
                -> segmented_detector       [segmented=false]
                -> camera, reciprocal space [camera=false]        camera_energy: not resolved | resolved
                -> waves_in_image_plane
                     -> camera, real space  [image_camera=false]  image_camera_energy: not resolved | resolved
                -> exit_wave                [exit_wave=false]

    The detectors are those of an instrument, and a technique is a beam with some
    of them: SCBED, SNBED and LACBED use the camera in reciprocal space,
    LACBED behind the selected-area aperture, and Midgley's geometry the camera in
    real space. One propagation serves every detector, scanning 10 Å with
    16 x 16 pixels. Its own pixel follows from the largest angle among the
    detectors. The parameter ``beam`` is ``"stem"`` or ``"tem"``; the annular and
    segmented detectors and the aperture belong to a focused probe. Fast-STEM
    gives its own image and no detector.

    Returns
    -------
    Pipeline
        Bound to ``"structure"``, with the choices ``atoms`` and
        ``calculation`` (PIPE-17) and one switch per detector.

    Raises
    ------
    ImportError
        If sea-eco is not installed.

    Notes
    -----
    ``static`` is the first frame of the structure, so a trajectory can also be
    imaged without its motion.
    """
    widen = _step("widen_cell", switch={"variable": "widen_cell", "default": False})
    atoms = _atoms_choice()
    shared = ("voltage_eV", "aperture_mrad", "defocus_angstrom")
    fast = _step("simulate_fast_stem", alias=CALCULATION_FAST_STEM, output=True, parameters={name: name for name in shared})
    fast.input_refs = ["chosen_atoms"]
    calculation = seashell.build_pipeline(
        nodes=[_full_calculation(), fast], name="Calculation", choose={"variable": "calculation", "default": CALCULATION_FULL},
    )
    calculation.short_description = "Full multislice with its detectors, or the quick Fast-STEM image."
    calculation.set_output_policy(fast, store_output=True)
    pipeline = _pipeline(
        "multislice", [widen, atoms, calculation],
        "Send a probe or a parallel beam through static atoms, frozen phonons or MD frames, and measure (PySlice).",
        "Chooses the atoms, propagates every frame as STEM or TEM, and measures with ADF, bright-field and "
        "segmented detectors, a camera in reciprocal or real space, with or without energy resolution, and the exit "
        "wave. A detector that is off is not computed. Fast-STEM approximates a dark-field image instead.",
        ["ADF, 4D-STEM, HRTEM, diffraction, LACBED or vibrational EELS of a known structure.",
         "Several measurements that must come from the same simulation."],
        ["HAADF over a large scan: simulate_stem_haadf keeps no exit waves."],
    )
    pipeline.bind_input(widen, name="structure")
    for alternative in atoms.nodes:
        alternative.input_refs = []
        pipeline.connect(widen, alternative)
    pipeline.parameters = {
        **_BEAM_PARAMETERS, **_DETECTOR_PARAMETERS, **_MORE_ANNULAR_DETECTORS, **_CAMERA_PARAMETERS,
    }
    return pipeline


def fast_stem() -> Any:
    """Build atoms -> Fast-STEM image.

    ::

        structure -> atoms: static | frozen phonons | MD trajectory -> simulate_fast_stem

    Returns
    -------
    Pipeline
        Bound to ``"structure"``, with the choice ``atoms`` (PIPE-17).

    Raises
    ------
    ImportError
        If sea-eco is not installed.

    See Also
    --------
    multislice : The full calculation, from the same atoms.
    """
    atoms, image = _atoms_choice(), _step("simulate_fast_stem", output=True)
    pipeline = _pipeline(
        "fast_stem", [atoms, image],
        "Approximate a dark-field image in seconds with Fast-STEM (PySlice).",
        "Chooses the atoms, then blurs their squared projected potential with the focused probe. One slice, no "
        "propagation.",
        ["A first look before a multislice run, or many images quickly."],
        ["Quantitative intensities, thick samples or a chosen detector: use the multislice pipeline."],
    )
    pipeline.bind_input(image, name="chosen_atoms")
    pipeline.set_output_policy(image, store_output=True)
    return pipeline


def vibrational_eels_from_md() -> Any:
    """Build a structure -> molecular dynamics -> vibrational EELS.

    ::

        structure -> repeat -> relax -> equilibrate -> run -> propagate -> vibrational_eels -> spectrum

    Returns
    -------
    Pipeline
        Bound to ``"structure"``. Returns the trajectory, the spectrum at
        every position and angle, and the summed spectrum.

    Raises
    ------
    ImportError
        If sea-eco is not installed.

    See Also
    --------
    multislice : Reuses a trajectory that already exists.
    """
    dynamics = _dynamics_steps()
    production = dynamics[-1]
    production.set_attributes(return_output=True)
    propagate = _step("propagate_multislice", scan_pixels=1)
    transform = _step("vibrational_eels", output=True)
    total = seashell.eco_node("sum")
    total.alias = "spectrum"
    total.set_attributes(default_kwargs={**(total.default_kwargs or {}), "dims": [-2, -1]}, return_output=True)
    pipeline = _pipeline(
        "vibrational_eels_from_md", [*dynamics, propagate, transform, total],
        "From a structure to its vibrational EELS spectrum in one run (PySlice).",
        "Relaxes and equilibrates the structure, records a trajectory, propagates every saved frame and Fourier "
        "transforms the exit waves along time (TACAW).",
        ["A first phonon spectrum of a structure that has no trajectory yet."],
        ["Several spectra from one trajectory: record it once, then use the multislice pipeline."],
    )
    pipeline.bind_input(dynamics[0], name="structure")
    for source, target in zip([*dynamics, propagate, transform], [*dynamics[1:], propagate, transform, total]):
        pipeline.connect(source, target)
    for kept in (production, transform, total):
        pipeline.set_output_policy(kept, store_output=True)
    pipeline.parameters = {
        **_CHOICE_PARAMETERS, "purpose": "vibrational EELS", **_FORCE_FIELD_PARAMETERS, **_DYNAMICS_PARAMETERS,
    }
    return pipeline
