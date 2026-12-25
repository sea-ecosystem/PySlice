"""The simulation panels PySlice asks a host to draw, declared as data.

sea-eco's pipeline-editor schema (PIPE-29, kind ``run-panel``) defines the
declaration. A host such as Poseidon draws one panel per ``panel`` name, shows
the settings listed here, runs the target pipeline, and plots the readings the
steps report while they run. Nothing here is a user interface: each entry names
a pipeline of :mod:`pyslice.pipeline_factories`, its settings, and the readings
of :mod:`pyslice.md.molecular_dynamics` and
:mod:`pyslice.multislice.calculators`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, get_args

from .pipeline_factories import (
    ATOMS_FROZEN_PHONONS, ATOMS_TRAJECTORY, CALCULATION_FAST_STEM, CALCULATION_FULL, ENERGY_ALL, ENERGY_RESOLVED,
)
from .pipeline_steps import ForceField

_ORB_MODELS = tuple(name for name in get_args(ForceField) if name.startswith("orb-"))
_FAIRCHEM_MODELS = tuple(name for name in get_args(ForceField) if name.startswith("uma-"))


def _setting(keyword: str, label: str, unit: str | None = None, *, node: str | None = None,
             **options: Any) -> Dict[str, Any]:
    """Return one setting of a panel.

    Parameters
    ----------
    keyword : str
        A shared pipeline parameter or choice, or a keyword of ``node``.
    label : str
        What the panel calls it.
    unit : str, optional
        Unit shown beside the value.
    node : str, optional
        The step whose keyword it is. ``None`` for a shared setting.
    **options : Any
        ``help``, ``minimum``, ``maximum``, ``when``.

    Returns
    -------
    dict
        The setting, as PIPE-29 writes it.
    """
    address = {"binding": keyword} if node is None else {"node": node, "keyword": keyword}
    return {**address, "label": label, **({"unit": unit} if unit else {}), **options}


def _only(binding: str, *values: Any, reason: str) -> List[Dict[str, Any]]:
    """Return the condition under which a setting applies.

    Parameters
    ----------
    binding : str
        The setting it depends on, a name or ``"node.keyword"``.
    *values : Any
        The values for which it applies.
    reason : str
        What the panel says while it does not.

    Returns
    -------
    list[dict]
        One condition, for ``when``.
    """
    return [{"binding": binding, "values": list(values), "reason": reason}]


def _lines(title: str, node: str, phase: str, unit: str, lines: Sequence[Sequence[str]],
           limits: Sequence[Sequence[str]] = (), x: str = "time") -> Dict[str, Any]:
    """Return a live line plot.

    Parameters
    ----------
    title, node, phase, unit : str
        Its heading, the step and phase it follows, and the unit of its values,
        empty for a plain number.
    lines, limits : Sequence[tuple[str, str]]
        Readings and their labels: measured values, and the limits or targets
        drawn with them.
    x : str, optional
        The reading along the axis, by default ``"time"``.

    Returns
    -------
    dict
        The plot, as PIPE-29 writes it.
    """
    series = [{"reading": reading, "label": label} for reading, label in lines]
    series += [{"reading": reading, "label": label, "style": "limit"} for reading, label in limits]
    return {"title": title, "node": node, "phase": phase, "x": x, "series": series,
            **({"unit": unit} if unit else {})}


#: The switch at the top of every dynamics panel: what PySlice chooses, or everything.
_VIEWS: Dict[str, Any] = {"binding": "settings", "choices": [
    {"value": "automatic", "label": "For microscopy",
     "help": "Asks only what the experiment needs. PySlice chooses the rest from the atoms and says why."},
    {"value": "custom", "label": "For theory", "help": "Shows every setting of every step, used as you give it."},
]}

#: A setting the steps choose themselves unless the operator takes over.
_CUSTOM = _only("settings", "custom", reason="PySlice chooses this from the atoms. Switch to For theory to change it.")


def _simple_section(purpose: bool) -> Dict[str, Any]:
    """Return the few choices only the operator can make.

    Parameters
    ----------
    purpose : bool
        Whether to ask what the trajectory is for; a panel that ends in a
        spectrum already knows.

    Returns
    -------
    dict
        The first section of every dynamics panel.
    """
    automatic = _only("settings", "automatic", reason="For theory, every setting is given instead.")
    return {"title": "Basics", "inputs": [
        _setting("temperature_K", "Temperature", "K", minimum=0),
        *([_setting("purpose", "Trajectory is for", when=automatic,
                    help="Images need snapshots far apart. Vibrational EELS needs many close together.")] if purpose else []),
        _setting("thoroughness", "Accuracy", when=automatic,
                 help="Quick is for a first look. Careful takes many times longer."),
        _setting("force_field", "Force field",
                 help="Automatic uses ORB or FAIRChem, trained on materials data. Lennard-Jones is a demo for noble gases."),
    ]}


def _force_field_sections() -> List[Dict[str, Any]]:
    """Return the force field's own settings.

    Returns
    -------
    list[dict]
        The Lennard-Jones potential, and where and how a learned model runs.
    """
    learned = ["automatic", *_ORB_MODELS, *_FAIRCHEM_MODELS]
    demo = _only("force_field", "lennard-jones", reason="Only the Lennard-Jones demo uses this.")
    orb = _only("force_field", "automatic", *_ORB_MODELS, reason="Only ORB uses this.")
    fairchem = _only("force_field", "automatic", *_FAIRCHEM_MODELS, reason="Only FAIRChem uses this.")
    return [{
        "title": "Lennard-Jones",
        "inputs": [
            _setting("lj_epsilon_eV", "Well depth", "eV", when=demo),
            _setting("lj_sigma_angstrom", "Atom size", "Å", when=demo),
            _setting("lj_cutoff_angstrom", "Cutoff", "Å", help="0 uses three times the atom size.", when=[*demo, *_CUSTOM]),
        ],
    }, {
        "title": "Force field, advanced",
        "advanced": True,
        "inputs": [
            _setting("device", "Run on", help="Automatic uses a graphics card when there is one.",
                     when=[*_only("force_field", *learned, reason="Lennard-Jones runs on the CPU."), *_CUSTOM]),
            _setting("orb_precision", "ORB precision", when=[*orb, *_CUSTOM]),
            _setting("orb_weights_file", "ORB weights file", help="Leave empty to download the weights once.",
                     when=[*orb, *_CUSTOM]),
            _setting("fairchem_task", "FAIRChem task", when=[*fairchem, *_CUSTOM]),
        ],
    }]


def _dynamics_sections() -> List[Dict[str, Any]]:
    """Return the steps, with their settings for whoever wants to set them.

    Returns
    -------
    list[dict]
        One section per step. With automatic settings a step is only its
        on/off switch.
    """
    repeat, relax = "repeat_small_cell", "relax_structure"
    equilibrate, production = "equilibrate_structure", "run_molecular_dynamics"
    npt = _only(f"{equilibrate}.ensemble", "npt", reason="Only NPT controls the pressure.")

    def custom(keyword: str, label: str, unit: str | None = None, *, when: Sequence[Dict[str, Any]] = (),
               **options: Any) -> Dict[str, Any]:
        """Return a setting that applies only with custom settings."""
        return _setting(keyword, label, unit, when=[*_CUSTOM, *when], **options)

    return [
        {"title": "Time", "help": "Shared by equilibration and production.", "inputs": [
            custom("timestep_fs", "Timestep", "fs", minimum=0, help="1 fs suits most crystals; use 0.5 fs with hydrogen."),
            custom("seed", "Random seed", minimum=0),
        ]},
        {"title": "Repeat a small cell", "switch": "repeat_cell",
         "help": "Repeats a unit cell until its atoms can move independently. Vacuum is never repeated.", "inputs": [
             custom("smallest_width_angstrom", "Smallest width", "Å", node=repeat, minimum=0),
         ]},
        {"title": "Relax", "switch": "relax", "help": "Moves the atoms until the forces on them are small.", "inputs": [
            custom("max_force_eV_per_angstrom", "Largest force allowed", "eV/Å", node=relax, minimum=0),
            custom("max_steps", "Most steps", node=relax, minimum=1),
            custom("optimizer", "Optimizer", node=relax),
            custom("relax_cell", "Relax the cell too", node=relax),
        ]},
        {"title": "Equilibrate", "switch": "equilibrate",
         "help": "Runs at the temperature until temperature and energy are steady.", "inputs": [
             custom("ensemble", "Ensemble", node=equilibrate),
             custom("max_steps", "Most steps", node=equilibrate, minimum=1),
             custom("if_not_converged", "If it is not steady by then", node=equilibrate),
             custom("pressure_bar", "Pressure", "bar", node=equilibrate, when=npt),
             custom("bulk_modulus_GPa", "Bulk modulus", "GPa", node=equilibrate, minimum=0, when=npt,
                    help="Of this material; NPT cannot run without it."),
         ]},
        {"title": "Equilibrate, advanced", "advanced": True, "inputs": [
            custom(keyword, label, unit, node=equilibrate, minimum=low,
                   when=[*_only("equilibrate", True, reason="Equilibration is off."), *more])
            for keyword, label, unit, low, more in (
                ("temperature_spread_K", "Temperature spread allowed", "K", 0, ()),
                ("temperature_offset_K", "Distance from target allowed", "K", 0, ()),
                ("energy_spread", "Relative energy spread allowed", None, 0, ()),
                ("min_steps", "Fewest steps", None, 1, ()),
                ("check_interval", "Steps between checks", None, 1, ()),
                ("friction_per_fs", "Friction", "1/fs", 0, ()),
                ("thermostat_time_fs", "Thermostat time", "fs", 0, npt),
                ("barostat_time_fs", "Barostat time", "fs", 0, npt),
            )
        ]},
        {"title": "Record the trajectory", "help": "Production: the frames that are kept.", "inputs": [
            custom("steps", "Steps", node=production, minimum=1),
            custom("save_every", "Save every", "steps", node=production, minimum=1,
                   help="Frame spacing sets the highest frequency vibrational EELS can show."),
            custom("ensemble", "Ensemble", node=production,
                   help="NVE leaves the vibrations undisturbed; NVT holds the temperature."),
            custom("settling_steps", "Steps before the first frame", node=production, minimum=0),
            custom("friction_per_fs", "Friction", "1/fs", node=production, minimum=0,
                   when=_only(f"{production}.ensemble", "nvt", reason="NVE has no friction.")),
        ]},
    ]


def _dynamics_plots() -> List[Dict[str, Any]]:
    """Return the live plots of relaxation, equilibration and production.

    Returns
    -------
    list[dict]
        The equilibration plots draw the same numbers, and the same limits,
        that decide whether equilibration has converged.
    """
    relax, equilibrate, production = "relax_structure", "equilibrate_structure", "run_molecular_dynamics"
    return [
        _lines("Largest force", relax, "relaxation", "eV/Å", [("max_force", "Largest force")],
               [("force_target", "Target")], x="step"),
        _lines("Energy while relaxing", relax, "relaxation", "eV/atom", [("energy_per_atom", "Energy")], x="step"),
        _lines("Temperature while equilibrating", equilibrate, "equilibration", "K", [("temperature", "Temperature")],
               [("temperature_target", "Target"), ("temperature_low", "Lowest allowed"),
                ("temperature_high", "Highest allowed")]),
        _lines("Energy while equilibrating", equilibrate, "equilibration", "eV/atom", [("energy_per_atom", "Energy")]),
        _lines("Temperature spread", equilibrate, "equilibration", "K", [("temperature_spread", "Spread")],
               [("temperature_spread_limit", "Limit")]),
        _lines("Relative energy spread", equilibrate, "equilibration", "", [("energy_spread", "Spread")],
               [("energy_spread_limit", "Limit")]),
        _lines("Temperature", production, "production", "K", [("temperature", "Temperature")],
               [("temperature_target", "Target")]),
        _lines("Energy", production, "production", "eV/atom", [("energy_per_atom", "Energy")]),
        _lines("Energy drift", production, "production", "meV/atom", [("energy_drift", "Drift")]),
        _lines("Frames saved", production, "production", "", [("frames_saved", "Frames")]),
    ]


def _multislice_plots() -> List[Dict[str, Any]]:
    """Return the live image and its convergence with the number of frames.

    Returns
    -------
    list[dict]
        Two plots of ``propagate_multislice``.
    """
    return [
        {"title": "Image averaged so far", "node": "propagate_multislice", "phase": "multislice", "image": "image"},
        _lines("Change of the image with each frame", "propagate_multislice", "multislice", "%",
               [("image_change", "Change")], x="frame"),
    ]


def _fast_stem_plots() -> List[Dict[str, Any]]:
    """Return the live image of Fast-STEM and its convergence.

    Returns
    -------
    list[dict]
        Two plots of the ``Fast-STEM`` alternative.
    """
    return [
        {"title": "Fast-STEM image averaged so far", "node": CALCULATION_FAST_STEM, "phase": "fast_stem", "image": "image"},
        _lines("Change of the Fast-STEM image with each frame", CALCULATION_FAST_STEM, "fast_stem", "%",
               [("image_change", "Change")], x="frame"),
    ]


def _atoms_section() -> Dict[str, Any]:
    """Return the choice of static atoms, frozen phonons or MD frames.

    Returns
    -------
    dict
        The ``Atoms`` section of every beam panel.
    """
    frozen, frames = ATOMS_FROZEN_PHONONS, ATOMS_TRAJECTORY
    return {"title": "Atoms", "inputs": [
        _setting("atoms", "Motion", help="Frozen phonons shake the atoms at random. MD frames move them as they really would."),
        _setting("count", "Configurations", node=frozen, minimum=1,
                 when=_only("atoms", frozen, reason="Only frozen phonons use this.")),
        _setting("rms_displacement_angstrom", "RMS displacement", "Å", node=frozen, minimum=0,
                 help="Length in three dimensions; along one axis it is this over the square root of 3.",
                 when=_only("atoms", frozen, reason="Only frozen phonons use this.")),
        _setting("seed", "Random seed", node=frozen, minimum=0,
                 when=_only("atoms", frozen, reason="Only frozen phonons use this.")),
        *(_setting(keyword, label, node=frames, minimum=low, help=text,
                   when=_only("atoms", frames, reason="Only an MD trajectory has these frames."))
          for keyword, label, low, text in (
              ("start", "First frame", 0, "Counted from 0."),
              ("stop", "Stop before frame", 0, "0 uses every frame to the end."),
              ("every", "Use every", 1, "1 uses every frame, 2 every second one."),
          )),
    ]}


#: The TEM or STEM switch of the Multislice panel.
_BEAMS: Dict[str, Any] = {"binding": "beam", "section": "Beam", "choices": [
    {"value": "tem", "label": "TEM", "help": "One parallel beam through the whole cell."},
    {"value": "stem", "label": "STEM", "help": "A focused probe at every scan position."},
]}

#: What belongs to a scanned probe, to a parallel beam, and to the full calculation.
_SCANNED = _only("beam", "stem", reason="A parallel beam is not scanned.")
_PARALLEL = _only("beam", "tem", reason="Needs a parallel beam.")
_FULL = _only("calculation", CALCULATION_FULL, reason="Fast-STEM makes one image, without detectors, scan or slices.")
_EACH_PROBE = [*_SCANNED, *_FULL,
               *_only("propagate_multislice.method", "multislice", reason="PRISM has no defocus and no probe window.")]
_CROSSOVER = [*_SCANNED, *_FULL,
              *_only("propagate_multislice.method", "multislice", reason="Needs a defocus, which PRISM does not support yet.")]
_MOVING = _only("atoms", ATOMS_TRAJECTORY, reason="Needs MD frames in time order; frozen phonons have no time axis.")


def _techniques() -> Dict[str, Any]:
    """Return the ready-made settings of the Multislice panel.

    Each sets the beam and the detectors a technique is known for, and leaves
    the structure and the voltage to the operator.

    Returns
    -------
    dict
        The ``templates`` of the declaration.
    """
    propagate = "propagate_multislice"
    pixels = {f"{propagate}.{axis}": 16 for axis in ("scan_pixels", "scan_pixels_y")}
    one = dict.fromkeys(pixels, 1)
    probe = {
        "calculation": CALCULATION_FULL, f"{propagate}.method": "multislice", "defocus_angstrom": 0.0, "widen_cell": False,
        "selected_area_aperture": False,
        f"{propagate}.probe_window_angstrom": 0.0, f"{propagate}.max_angle_mrad": 0.0,
    }
    scan = {**probe, **pixels, f"{propagate}.scan_field_of_view_angstrom": 10.0}
    raised = {**probe, **one, "widen_cell": True}

    def camera(count: int, size: float) -> Dict[str, Any]:
        """Return a camera in reciprocal space: its pixels per side and their size in mrad."""
        return {"camera": True, "camera_pixels": count, "camera_pixel_mrad": size, "camera_energy": ENERGY_ALL}

    def image(count: int, size: float) -> Dict[str, Any]:
        """Return a camera in real space: its pixels per side and their size in Å."""
        return {"image_camera": True, "image_camera_pixels": count, "image_camera_pixel_angstrom": size,
                "image_camera_energy": ENERGY_ALL}

    return {"label": "Technique", "section": "Beam", "choices": [
        {"label": "Imaging", "view": "stem", "help": "HAADF and bright-field images from one scan.",
         "values": {**scan, "aperture_mrad": 30.0, "adf": True, "adf_inner_mrad": 60.0, "adf_outer_mrad": 150.0,
                    "bf": True, "bf_inner_mrad": 0.0, "bf_outer_mrad": 15.0}},
        {"label": "SCBED", "view": "stem",
         "help": "Scanning convergent-beam electron diffraction: 4D-STEM with a 30 mrad probe, finer than the atom spacing.",
         "values": {**scan, "aperture_mrad": 30.0, **camera(64, 2.0)}},
        {"label": "SNBED", "view": "stem",
         "help": "Scanning nanobeam electron diffraction: 4D-STEM with a 1 mrad probe, about 30 Å wide, so that spots stay "
                 "apart. The cell is repeated to hold it.",
         "values": {**scan, **dict.fromkeys(pixels, 4), f"{propagate}.scan_field_of_view_angstrom": 20.0,
                    f"{propagate}.max_angle_mrad": 48.0, "aperture_mrad": 1.0,
                    "widen_cell": True, "widen_cell.smallest_width_angstrom": 60.0,
                    **camera(128, 0.5)}},
        # 35 mrad: the camera's half width, 60 Å over 2000 Å, and the probe's 5 mrad. A wider beam would fold onto it.
        {"label": "Midgley", "view": "stem",
         "help": "A 5 mrad probe with the sample 2000 Å above its focus, and a camera in real space there: position reads as "
                 "scattering angle. Resolved in energy, it is the vibrational spectrum against angle, so it needs MD frames.",
         "values": {**raised, "aperture_mrad": 5.0, "defocus_angstrom": -2000.0, "widen_cell.smallest_width_angstrom": 120.0,
                    f"{propagate}.max_angle_mrad": 35.0, **image(240, 0.5), "atoms": ATOMS_TRAJECTORY, "image_camera_energy": ENERGY_RESOLVED}},
        {"label": "LACBED", "view": "stem",
         "help": "Large-angle convergent-beam electron diffraction: a 20 mrad probe focused 2000 Å below the entrance "
                 "surface, where an aperture passes one Bragg beam to a camera in reciprocal space.",
         "values": {**raised, "aperture_mrad": 20.0, "defocus_angstrom": -2000.0, "widen_cell.smallest_width_angstrom": 100.0,
                    **camera(128, 1.0), "selected_area_aperture": True,
                    "selected_area_aperture.aperture_radius_angstrom": 5.0,
                    "selected_area_aperture.beam_angle_x_mrad": 0.0, "selected_area_aperture.beam_angle_y_mrad": 0.0}},
        {"label": "Exit wave", "view": "stem", "help": "The complex wave leaving the sample, for one probe position.",
         "values": {**probe, **one, "aperture_mrad": 30.0, "exit_wave": True}},
        {"label": "High-resolution image", "view": "tem",
         "help": "An uncorrected lens at 200 kV and Scherzer defocus: atoms are dark in a thin sample.",
         "values": {"voltage_eV": 200_000.0, "widen_cell": False, **image(256, 0.1), "waves_in_image_plane.defocus_angstrom": 600.0,
                    "waves_in_image_plane.spherical_aberration_mm": 1.0,
                    "waves_in_image_plane.objective_aperture_mrad": 0.0}},
        {"label": "Diffraction", "view": "tem", "help": "The spot pattern of a parallel beam.",
         "values": {"widen_cell": False, **camera(256, 0.5)}},
        {"label": "Exit wave", "view": "tem", "help": "The complex wave leaving the sample.",
         "values": {"widen_cell": False, "exit_wave": True}},
        {"label": "Vibrational EELS", "view": "tem", "help": "A parallel beam on MD frames, against momentum (TACAW).",
         "values": {"atoms": ATOMS_TRAJECTORY, "widen_cell": False, **camera(128, 1.0), "camera_energy": ENERGY_RESOLVED}},
    ]}


def _camera(prefix: str, pixel: str, unit: str, help_text: str) -> Dict[str, Any]:
    """Return a camera's settings, and that they form a camera.

    Parameters
    ----------
    prefix : str
        Its switch, and the start of its parameters.
    pixel : str
        The shared parameter that holds its pixel size.
    unit : str
        Unit of that size: ``"mrad"`` in reciprocal space, ``"Å"`` in real space.
    help_text : str
        What to know when choosing the size.

    Returns
    -------
    dict
        ``inputs`` and ``layout`` of its section.
    """
    pixels, energy = f"{prefix}_pixels", f"{prefix}_energy"
    resolved = [*_MOVING, {"binding": energy, "values": [ENERGY_RESOLVED]}]
    return {
        "inputs": [
            _setting(pixels, "Pixels per side", minimum=1),
            _setting(pixel, "Pixel size", unit, minimum=0, help=help_text),
            _setting(energy, "Energy", when=_MOVING,
                     help="Resolved records a frame at every energy: vibrational EELS from MD frames (TACAW)."),
            _setting("temperature_K", "Bose correction temperature", "K", node=f"{prefix}_eels", minimum=0, when=resolved,
                     help="0 leaves the classical intensities."),
            _setting("fold_gain_loss", "Fold gain onto loss", node=f"{prefix}_eels", when=resolved),
        ],
        "layout": {"kind": "camera", "pixels": pixels, "pixel_size": pixel},
    }


def _aperture_section() -> Dict[str, Any]:
    """Return the selected-area aperture, which every detector sits behind.

    Returns
    -------
    dict
        Its section.
    """
    node = "selected_area_aperture"
    return {
        "title": "Selected-area aperture", "switch": node, "when": _CROSSOVER,
        "help": "In the plane of a probe focused below the sample, passes one beam to every detector, as in LACBED.",
        "inputs": [
            *(_setting(f"beam_angle_{axis}_mrad", f"Selected beam, angle in {axis}", "mrad", node=node,
                       help="0 in x and y is the direct beam; a Bragg beam is at the wavelength over its plane spacing.")
              for axis in "xy"),
            _setting("aperture_radius_angstrom", "Radius", "Å", node=node, minimum=0,
                     help="Smaller than the spacing of the foci there: the Bragg angle times the defocus."),
        ],
    }


def _detector_sections() -> List[Dict[str, Any]]:
    """Return the detectors of the Multislice panel, one section each.

    They are those of an instrument; a technique is a beam with some of them.
    They share the group ``"Detection"``, so a host lists them in one table that
    the operator adds to and removes from.

    Returns
    -------
    list[dict]
        ADF, bright field and segmented for a scanned probe; a camera in
        reciprocal space, one in real space and the exit wave for both beams.
    """
    scanned = [*_SCANNED, *_FULL]
    limits = (("inner", "Inner angle"), ("outer", "Outer angle"))

    def ring(switch: str) -> List[Dict[str, Any]]:
        """Return the two angles of an annular detector."""
        return [_setting(f"{switch}_{side}_mrad", label, "mrad", minimum=0) for side, label in limits]

    lens = "waves_in_image_plane"
    space = _camera("image_camera", "image_camera_pixel_angstrom", "Å",
                    "Under a raised probe, a position is the scattering angle times the distance to the focus.")
    detectors = [
        {"title": "ADF", "switch": "adf", "when": scanned, "inputs": ring("adf"),
         "help": "Annular dark field: one image from the angles outside the probe's own."},
        {"title": "BF", "switch": "bf", "when": scanned, "inputs": ring("bf"),
         "help": "Bright field from 0 mrad; annular bright field from an inner angle inside the convergence angle."},
        {"title": "Segmented", "switch": "segmented", "when": scanned,
         "help": "One image from each segment. Opposite segments differ where the beam is deflected.", "inputs": [
             *ring("segmented"),
             _setting("segments", "Segments per ring", node="segmented_detector", minimum=1),
             _setting("rings", "Rings", node="segmented_detector", minimum=1),
             _setting("rotation_deg", "Rotation", "deg", node="segmented_detector"),
         ]},
        {"title": "Camera (reciprocal)", "switch": "camera", "when": _FULL,
         "help": "The diffraction pattern, at every position of a scan.",
         **_camera("camera", "camera_pixel_mrad", "mrad",
                   "A pixel finer than the wavelength over the cell's width shows no more detail.")},
        {"title": "Camera (real)", "switch": "image_camera", "when": _FULL,
         "help": "The image plane: the TEM image of a parallel beam, or the focal plane of a probe focused below the sample.",
         **space, "inputs": [
             *space["inputs"],
             _setting("defocus_angstrom", "Objective defocus", "Å", node=lens, when=_PARALLEL,
                      help="Positive is underfocus. A thin sample shows almost no contrast at 0."),
             _setting("spherical_aberration_mm", "Spherical aberration", "mm", node=lens, when=_PARALLEL,
                      help="0 is a corrected lens."),
             _setting("objective_aperture_mrad", "Objective aperture", "mrad", node=lens, minimum=0, when=_PARALLEL,
                      help="0 is no aperture."),
         ]},
        {"title": "Exit wave", "switch": "exit_wave", "help": "The complex wave leaving the sample.", "when": _FULL,
         "inputs": []},
    ]
    return [{**detector, "group": "Detection"} for detector in detectors]


def _multislice_panel() -> Dict[str, Any]:
    """Return the Multislice panel.

    Returns
    -------
    dict
        The declaration for :func:`pyslice.pipeline_factories.multislice`.
    """
    propagate, atoms = "propagate_multislice", _atoms_section()
    return {
        "target": "multislice", "kind": "run-panel", "title": "Multislice", "panel": "Multislice", "order": 0,
        "help": "Sends the electron beam through the atoms slice by slice, and measures what comes out.",
        "views": _BEAMS,
        "templates": _techniques(),
        "data": [{"binding": "structure", "label": "Structure or trajectory", "profile": "atomic-structure", "section": "Atoms"}],
        "sections": [
            {**atoms, "inputs": [
                *atoms["inputs"],
                _setting("widen_cell", "Repeat the cell sideways",
                         help="A defocused probe is wide, and overlaps its neighbours in a narrower cell."),
                _setting("smallest_width_angstrom", "Smallest width", "Å", node="widen_cell", minimum=1,
                         when=[{"binding": "widen_cell", "values": [True]}]),
                _setting("slice_thickness_angstrom", "Slice thickness", "Å", node=propagate, minimum=0, when=_FULL),
            ]},
            {"title": "Beam", "inputs": [
                _setting("calculation", "Calculation", when=_SCANNED,
                         help="Fast-STEM makes an approximate dark-field image in seconds: the whole sample is one slice, so "
                              "brightness is only a guide."),
                _setting("method", "Method", node=propagate, when=[*_SCANNED, *_FULL],
                         help="PRISM gives the same answer from shared plane waves: faster for many probe positions."),
                _setting("voltage_eV", "Voltage", "eV", minimum=0),
                _setting("aperture_mrad", "Convergence angle", "mrad", minimum=0, when=_SCANNED),
                _setting("defocus_angstrom", "Defocus", "Å", help="Negative focuses below the entrance surface.", when=[
                    *_SCANNED, *_only("propagate_multislice.method", "multislice", reason="PRISM does not support defocus yet."),
                ]),
                *(_setting(keyword, label, unit, node=propagate, minimum=minimum, when=[*_SCANNED, *_FULL], help=text)
                  for keyword, label, unit, minimum, text in (
                      ("scan_field_of_view_angstrom", "Field of view", "Å", 0, "Centred in the cell. 0 scans the full cell."),
                      ("scan_pixels", "Pixels X", None, 1, None), ("scan_pixels_y", "Pixels Y", None, 1, None),
                      ("scan_rotation_deg", "Rotation", "deg", None, None),
                  )),
                _setting("sampling_angstrom", "Image pixel size", "Å", node=CALCULATION_FAST_STEM, minimum=0,
                         when=[*_SCANNED, *_only("calculation", CALCULATION_FAST_STEM, reason="Fast-STEM only.")]),
            ], "layout": {
                "kind": "scan", "field_of_view": f"{propagate}.scan_field_of_view_angstrom",
                "pixels_x": f"{propagate}.scan_pixels", "pixels_y": f"{propagate}.scan_pixels_y",
                "rotation": f"{propagate}.scan_rotation_deg",
            }},
            _aperture_section(),
            {"title": "Detection", "inputs": [
                _setting("max_angle_mrad", "Largest angle kept", "mrad", node=propagate, minimum=0,
                         help="0 keeps every angle. A smaller one saves memory.", when=_FULL),
            ]},
            *_detector_sections(),
            {"title": "Advanced", "advanced": True, "when": _EACH_PROBE, "inputs": [
                _setting("probe_window_angstrom", "Calculation area per probe", "Å", node=propagate, minimum=0,
                         help="Propagates each probe through a square of this width around it, which is faster in a large "
                              "cell. It must hold the whole probe. 0 uses the whole cell."),
            ]},
        ],
        "plots": [*_multislice_plots(), *_fast_stem_plots()],
    }


def step_frontends() -> List[Dict[str, Any]]:
    """Return PySlice's panel declarations.

    Registered under the ``pysea.sea_eco.step_frontends`` entry-point group.

    Returns
    -------
    list[dict]
        The Molecular dynamics and Multislice panels, and the one-run
        vibrational EELS calculation inside the Molecular dynamics panel.

    See Also
    --------
    pyslice.pipeline_factories : The pipelines they run.

    Examples
    --------
    >>> [entry["target"] for entry in step_frontends()]
    ['molecular_dynamics', 'multislice', 'vibrational_eels_from_md']
    """
    structure = [{"binding": "structure", "label": "Structure", "profile": "atomic-structure"}]
    dynamics = [*_force_field_sections(), *_dynamics_sections()]
    production = dynamics[-1]
    propagate = "propagate_multislice"
    return [
        {
            "target": "molecular_dynamics", "kind": "run-panel", "title": "MD trajectory",
            "panel": "Molecular dynamics", "order": 0,
            "help": "Relaxes the atoms, brings them to temperature, and records a trajectory.",
            "views": _VIEWS,
            "data": structure,
            "sections": [_simple_section(purpose=True), *dynamics[:-1], {**production, "switch": "production"}],
            "plots": _dynamics_plots(),
        },
        _multislice_panel(),
        {
            "target": "vibrational_eels_from_md", "kind": "run-panel", "title": "Vibrational EELS in one run",
            "panel": "Molecular dynamics", "order": 1,
            "help": "Runs MD, then propagates every saved frame and Fourier transforms along time (TACAW).",
            "views": _VIEWS,
            "data": structure,
            "sections": [
                _simple_section(purpose=False),
                *dynamics,
                {"title": "Beam and grid", "inputs": [
                    _setting("voltage_eV", "Voltage", "eV", node=propagate, minimum=0),
                    _setting("aperture_mrad", "Convergence angle", "mrad", node=propagate, minimum=0),
                    _setting("scan_pixels", "Probe positions per side", node=propagate, minimum=1),
                    _setting("sampling_angstrom", "Pixel size of the wave", "Å", node=propagate, minimum=0),
                    _setting("slice_thickness_angstrom", "Slice thickness", "Å", node=propagate, minimum=0),
                ]},
                {"title": "Spectrum", "inputs": [
                    _setting("temperature_K", "Bose correction temperature", "K", node="vibrational_eels", minimum=0,
                             help="0 leaves the classical intensities."),
                    _setting("fold_gain_loss", "Fold gain onto loss", node="vibrational_eels"),
                ]},
            ],
            "plots": [*_dynamics_plots(), *_multislice_plots()],
        },
    ]
