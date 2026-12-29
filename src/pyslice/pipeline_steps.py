"""The steps of a PySlice simulation, one function each, for pipelines and scripts.

Molecular dynamics (relax, equilibrate, run), the atoms a beam sees (frozen
phonons or chosen trajectory frames), propagation, and what is measured from
the exit wave. :mod:`pyslice.nodes` registers each as a sea-eco pipeline node
and :mod:`pyslice.pipeline_factories` connects them into ready-made pipelines.

Every step reads and returns sea-eco objects: atoms as a marked
``atomic-structure`` collection, everything else as a plain calibrated Signal
that opens without PySlice. The physics stays in the modules these functions
call. The long ones report readings while they run and end early, keeping what
they have, when their host asks (sea-eco pipeline-editor PIPE-31).
"""
from __future__ import annotations

import os
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Literal, Sequence, Tuple

import numpy as np

from .data import seashell
from .md import automatic
from .md.automatic import Purpose, Thoroughness

#: Every force field a molecular-dynamics step can use. The ORB and FAIRChem
#: names are the packages' own model names; ``"automatic"`` takes the best installed.
ForceField = Literal[
    "automatic",
    "orb-v3-direct-inf-omat",
    "orb-v3-conservative-inf-omat",
    "orb-v3-direct-20-omat",
    "orb-v3-conservative-20-omat",
    "orb-v3-direct-omol",
    "orb-v3-conservative-omol",
    "uma-s-1p1",
    "lennard-jones",
]
Device = Literal["automatic", "cpu", "cuda", "mps"]
#: Whether a dynamics step chooses its own settings (:mod:`pyslice.md.automatic`).
SettingsMode = Literal["custom", "automatic"]
OrbPrecision = Literal["float32-high", "float32-highest", "float64"]
FairchemTask = Literal["omat", "omol", "oc20", "odac", "omc"]

#: Probes propagated together; changes no result, only the memory needed.
_PROBES_PER_CHUNK = 256


@lru_cache(maxsize=1)
def _md_calculator(
    force_field: str,
    device: str,
    orb_precision: str,
    orb_weights_file: str,
    fairchem_task: str,
    lj_epsilon_eV: float,
    lj_sigma_angstrom: float,
    lj_cutoff_angstrom: float,
) -> Any:
    """Return the MD calculator for one force field, loaded once.

    Relaxation, equilibration and production of one pipeline share it, so a
    model's weights are read once and not three times.

    Parameters
    ----------
    force_field : str
        One of :data:`ForceField`.
    device, orb_precision, orb_weights_file, fairchem_task : str
        Settings of the machine-learned models.
    lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom : float
        The Lennard-Jones pair potential.

    Returns
    -------
    MDCalculator
        The calculator, not yet set up for any structure.

    Raises
    ------
    ValueError
        If ``force_field`` is unknown.
    ModuleNotFoundError
        If a FAIRChem model is asked for and ``fairchem-core`` is missing.
    """
    from .md.molecular_dynamics import FAIRChemMDCalculator, LennardJonesMDCalculator, ORBMDCalculator

    if force_field == "lennard-jones":
        return LennardJonesMDCalculator(lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom or None)
    if force_field.startswith("orb-"):
        return ORBMDCalculator(force_field, device=device, precision=orb_precision,
                               weights_path=orb_weights_file or None)
    if force_field.startswith("uma-"):
        return FAIRChemMDCalculator(force_field, task_name=fairchem_task, device=device)
    raise ValueError(f"Unknown force field {force_field!r}; choose one of {list(ForceField.__args__)}.")


def _force_field_and_device(force_field: str, device: str, purpose: Purpose) -> Tuple[str, str]:
    """Return the force field and device to use, choosing those left automatic.

    Parameters
    ----------
    force_field, device : str
        As given to a step.
    purpose : {"images", "vibrational EELS"}
        What the trajectory is for.

    Returns
    -------
    tuple[str, str]
        A model name and a device, neither ``"automatic"``.

    Raises
    ------
    RuntimeError
        If the force field is automatic and none is installed.
    """
    if force_field == "automatic":
        force_field = automatic.choose_force_field(purpose)
    return force_field, automatic.choose_device(force_field) if device == "automatic" else device


def _announced(settings: SettingsMode, purpose: Purpose, thoroughness: Thoroughness,
               reasons: Sequence[str]) -> Dict[str, Any]:
    """Tell the host what a step chose by itself, and return it for the record.

    Parameters
    ----------
    settings, purpose, thoroughness : str
        The step's own keywords.
    reasons : Sequence[str]
        One sentence per choice.

    Returns
    -------
    dict[str, Any]
        Entries for ``metadata.build``; empty for custom settings.
    """
    if settings != "automatic":
        return {}
    for reason in reasons:
        seashell.report_readings(phase="settings", message=reason)
    return {"settings": settings, "purpose": purpose, "thoroughness": thoroughness, "reasons": " ".join(reasons)}


def _last_frame_atoms(structure: Any) -> Any:
    """Return the last frame of an atomic structure as ASE atoms.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection.

    Returns
    -------
    ase.Atoms
        Positions, cell and velocities of the last frame, fully periodic.

    Raises
    ------
    ValueError
        If the structure is not a valid atomic structure.
    """
    from .data.atomic_structure import atomic_structure_to_trajectory
    from .io.build import trajectory_to_ase

    trajectory = atomic_structure_to_trajectory(structure)
    return trajectory_to_ase(trajectory, frame=trajectory.n_frames - 1)


def _atoms_to_trajectory(atoms: Any) -> Any:
    """Return ASE atoms as a one-frame trajectory in Å and Å/ps.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure, with or without velocities.

    Returns
    -------
    Trajectory
        One frame with timestep 0.
    """
    from ase import units

    from .multislice.trajectory import Trajectory

    return Trajectory(
        atom_types=np.asarray(atoms.get_chemical_symbols()),
        positions=np.asarray(atoms.get_positions(), dtype=float)[None],
        velocities=np.asarray(atoms.get_velocities(), dtype=float)[None] * (1000 * units.fs),
        box_matrix=np.asarray(atoms.cell.array, dtype=float),
        timestep=0.0,
    )


def _derived_structure(
    trajectory: Any,
    source: Any,
    step: str,
    record: Dict[str, Any],
    context: Literal["time", "configuration"] = "time",
) -> Any:
    """Return a trajectory as an atomic structure that says how it was made.

    Parameters
    ----------
    trajectory : Trajectory
        The new atoms.
    source : SignalCollection
        The structure the step read; its name, database record and earlier
        steps are carried over.
    step : str
        This step's name, the key of its entry in ``metadata.build``.
    record : dict[str, Any]
        The settings and outcome to record.
    context : {"time", "configuration"}, optional
        What several frames are, by default ``"time"``.

    Returns
    -------
    SignalCollection
        A marked ``atomic-structure`` collection.

    See Also
    --------
    pyslice.data.atomic_structure.trajectory_to_atomic_structure : Builds it.
    """
    from .data.atomic_structure import trajectory_to_atomic_structure

    metadata = getattr(source, "metadata", None)
    database = getattr(metadata, "Database", None)
    earlier = getattr(metadata, "build", None)
    build = dict(earlier.to_dict()) if earlier is not None else {}
    build.pop(step, None)  # a repeated step is recorded once, at its last place
    build[step] = record
    return seashell.simulated(trajectory_to_atomic_structure(
        trajectory,
        name=str(getattr(source, "name", None) or "structure"),
        source=database.to_dict() if database is not None else None,
        build=build,
        context=context,
    ))


def _force_field_record(force_field: str, lj: Tuple[float, float, float]) -> Dict[str, Any]:
    """Return what metadata records about the force field.

    Parameters
    ----------
    force_field : str
        The model's name.
    lj : tuple[float, float, float]
        Lennard-Jones epsilon, sigma and cutoff, recorded only for it.

    Returns
    -------
    dict[str, Any]
        ``force_field``, with the pair parameters for Lennard-Jones.
    """
    if force_field != "lennard-jones":
        return {"force_field": force_field}
    return {"force_field": force_field, "lj_epsilon_eV": lj[0], "lj_sigma_angstrom": lj[1],
            "lj_cutoff_angstrom": lj[2] or 3 * lj[1]}


#: An empty stretch along a cell side wider than this, in Å, is vacuum and not layer spacing.
_VACUUM_ANGSTROM = 6.0


def _has_vacuum(fractions: np.ndarray, height: float) -> bool:
    """Return whether atoms leave an empty stretch along one cell side.

    Parameters
    ----------
    fractions : ndarray
        Fractional coordinates of every atom along that side.
    height : float
        Distance between the side's two faces in Å.

    Returns
    -------
    bool
        True when the widest gap, counted across the boundary, is over 6 Å.
    """
    ordered = np.sort(fractions % 1.0)
    gaps = np.diff(np.append(ordered, ordered[0] + 1.0))
    return bool(len(ordered) > 1 and gaps.max() * height > _VACUUM_ANGSTROM)


def repeat_small_cell(
    structure: Any,
    smallest_width_angstrom: float = 15.0,
    settings: SettingsMode = "custom",
    purpose: Purpose = "images",
    thoroughness: Thoroughness = "standard",
) -> Any:
    """Repeat a cell that is too small for its atoms to move independently.

    In a periodic cell every copy of an atom moves the same way, so one unit
    cell has hardly any vibrations of its own. Each side is repeated until it
    is wide enough, except a side with vacuum in it: a slab stays one slab.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection; of several frames the last.
    smallest_width_angstrom : float, optional
        Width every side must reach, by default 15 Å.
    settings, purpose, thoroughness : str, optional
        See :func:`relax_structure`. ``"automatic"`` chooses the width.

    Returns
    -------
    SignalCollection
        The repeated structure, or ``structure`` itself when it is wide enough.

    Raises
    ------
    ValueError
        If the width is not positive or the structure is invalid.

    See Also
    --------
    pyslice.multislice.trajectory.Trajectory.tile_positions : Repeats the atoms.

    Notes
    -----
    A side without vacuum along the beam is repeated too, which makes the
    sample thicker. Build the thickness you want first; it is kept when it is
    already wide enough.
    """
    from .data.atomic_structure import atomic_structure_to_trajectory

    if settings == "automatic":
        smallest_width_angstrom = automatic.smallest_cell_width(purpose, thoroughness)
    if smallest_width_angstrom <= 0:
        raise ValueError("smallest_width_angstrom must be positive.")
    trajectory = atomic_structure_to_trajectory(structure)
    cell = np.asarray(trajectory.box_matrix, dtype=float)
    inverse = np.linalg.inv(cell)
    heights = 1.0 / np.linalg.norm(inverse, axis=0)
    fractions = np.asarray(trajectory.positions[-1]) @ inverse
    repeats = tuple(
        1 if _has_vacuum(fractions[:, side], heights[side])
        else max(1, int(np.ceil(smallest_width_angstrom / heights[side] - 1e-6)))
        for side in range(3)
    )
    if repeats == (1, 1, 1):
        return structure
    last = trajectory.n_frames - 1
    repeated = trajectory.slice_timesteps(last, last + 1).tile_positions(repeats)
    seashell.report_readings(phase="settings", message=(
        f"Repeated the cell {repeats[0]} x {repeats[1]} x {repeats[2]} times, to at least {smallest_width_angstrom:g} Å "
        f"wide: {repeated.n_atoms} atoms."
    ))
    record = {"repeats": list(repeats), "smallest_width_angstrom": float(smallest_width_angstrom), "settings": settings}
    return _derived_structure(repeated, structure, "repeat_small_cell", record)


def widen_cell(structure: Any, smallest_width_angstrom: float = 80.0) -> Any:
    """Repeat a cell across the beam until it is wide enough for the probe.

    A defocused probe lights a wide area, and in a cell narrower than that it
    overlaps its own periodic copies. The thickness is left alone, and every
    frame is kept.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection.
    smallest_width_angstrom : float, optional
        Width both sides across the beam must reach, by default 80 Å.

    Returns
    -------
    SignalCollection
        The wider structure, or ``structure`` itself when it is wide enough.

    Raises
    ------
    ValueError
        If the width is not positive or the structure is invalid.

    See Also
    --------
    repeat_small_cell : Repeats a cell for molecular dynamics.

    Notes
    -----
    Every copy of an MD frame moves the same way. Widen before frozen phonons,
    so that each copy is shaken by itself.
    """
    from .data.atomic_structure import atomic_structure_to_trajectory

    if smallest_width_angstrom <= 0:
        raise ValueError("smallest_width_angstrom must be positive.")
    trajectory = atomic_structure_to_trajectory(structure)
    heights = 1.0 / np.linalg.norm(np.linalg.inv(np.asarray(trajectory.box_matrix, dtype=float)), axis=0)
    repeats = tuple(max(1, int(np.ceil(smallest_width_angstrom / height - 1e-6))) for height in heights[:2])
    if repeats == (1, 1):
        return structure
    widened = trajectory.tile_positions((*repeats, 1))
    seashell.report_readings(phase="settings", message=(
        f"Repeated the cell {repeats[0]} x {repeats[1]} times across the beam: {widened.n_atoms} atoms."
    ))
    record = {"repeats": [*repeats, 1], "smallest_width_angstrom": float(smallest_width_angstrom)}
    return _derived_structure(widened, structure, "widen_cell", record)


def relax_structure(
    structure: Any,
    force_field: ForceField = "orb-v3-direct-inf-omat",
    max_force_eV_per_angstrom: float = 0.05,
    max_steps: int = 200,
    optimizer: Literal["FIRE", "BFGS", "LBFGS"] = "FIRE",
    relax_cell: bool = False,
    device: Device = "cpu",
    orb_precision: OrbPrecision = "float32-high",
    orb_weights_file: str = "",
    fairchem_task: FairchemTask = "omat",
    lj_epsilon_eV: float = 0.0104,
    lj_sigma_angstrom: float = 3.4,
    lj_cutoff_angstrom: float = 0.0,
    settings: SettingsMode = "custom",
    purpose: Purpose = "images",
    thoroughness: Thoroughness = "standard",
) -> Any:
    """Move the atoms to the nearest energy minimum of a force field.

    Run it before dynamics on any structure that was built or downloaded: a
    structure off the force field's own minimum heats up as it relaxes.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection. Of several frames the last
        is relaxed.
    force_field : str, optional
        An ORB or FAIRChem model, ``"automatic"`` for the best one installed,
        or ``"lennard-jones"``, a demonstration that describes no real material.
    max_force_eV_per_angstrom : float, optional
        Finished when no atom feels more than this, by default 0.05 eV/Å.
    max_steps : int, optional
        Most optimizer steps, by default 200.
    optimizer : {"FIRE", "BFGS", "LBFGS"}, optional
        ASE optimizer, by default FIRE.
    relax_cell : bool, optional
        Relax the cell too, by default False.
    device : {"automatic", "cpu", "cuda", "mps"}, optional
        Where an ORB or FAIRChem model runs. ``"automatic"`` uses a graphics
        card when there is one.
    orb_precision : {"float32-high", "float32-highest", "float64"}, optional
        ORB's precision.
    orb_weights_file : str, optional
        ORB weights on disk; empty downloads them.
    fairchem_task : {"omat", "omol", "oc20", "odac", "omc"}, optional
        What the FAIRChem model is used for, by default inorganic materials.
    lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom : float, optional
        The Lennard-Jones pair potential, argon by default. Cutoff 0 is three
        times sigma.
    settings : {"custom", "automatic"}, optional
        ``"custom"`` (default) uses the keywords as given. ``"automatic"``
        chooses them from the atoms by the rules of
        :mod:`pyslice.md.automatic`, ignores the ones given, and records what
        it chose and why. The force field, its own settings, the temperature
        and the seed are always as given.
    purpose : {"images", "vibrational EELS"}, optional
        What the trajectory is for; read by the automatic choices.
    thoroughness : {"quick", "standard", "careful"}, optional
        How careful the automatic choices are, by default ``"standard"``.

    Returns
    -------
    SignalCollection
        The relaxed structure, at rest. ``metadata.build.relax_structure``
        records the settings and whether the force target was met.

    Raises
    ------
    RuntimeError
        If the force field cannot be loaded, or ``relax_cell`` is asked of one
        that gives no stress.
    ValueError
        If the structure or a setting is invalid.

    Warns
    -----
    RuntimeWarning
        If ``max_steps`` ran out before the force target was met.

    See Also
    --------
    equilibrate_structure : The next step.
    """
    reasons: Sequence[str] = ()
    if settings == "automatic":
        chosen, reasons = automatic.relaxation_settings(thoroughness)
        max_force_eV_per_angstrom, max_steps = chosen["max_force_eV_per_angstrom"], chosen["max_steps"]
        optimizer, relax_cell = chosen["optimizer"], chosen["relax_cell"]
    if max_force_eV_per_angstrom <= 0 or max_steps < 1:
        raise ValueError("The force target must be positive and max_steps at least 1.")
    lj = (lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom)
    force_field, device = _force_field_and_device(force_field, device, purpose)
    choices = _announced(settings, purpose, thoroughness, reasons)
    calculator = _md_calculator(force_field, device, orb_precision, orb_weights_file, fairchem_task, *lj)
    atoms = _last_frame_atoms(structure)
    atoms.set_velocities(np.zeros((len(atoms), 3)))
    with tempfile.TemporaryDirectory(prefix="pyslice-relax-") as scratch:
        calculator.relax_structure(
            atoms, fmax=max_force_eV_per_angstrom, steps=max_steps, optimizer=optimizer, output_dir=Path(scratch),
            trajectory_file=None, logfile=None, final_file=None, relax_cell=relax_cell,
        )
    if not calculator.relaxed and not calculator.stopped:
        warnings.warn(
            f"Relaxation used all {max_steps} steps without reaching {max_force_eV_per_angstrom:g} eV/Å; "
            "raise max_steps or the force target.", RuntimeWarning, stacklevel=2,
        )
    record = {
        **_force_field_record(force_field, lj),
        "max_force_eV_per_angstrom": max_force_eV_per_angstrom, "max_steps": max_steps,
        "optimizer": optimizer, "relax_cell": relax_cell,
        "converged": bool(calculator.relaxed), "stopped_early": bool(calculator.stopped), **choices,
    }
    return _derived_structure(_atoms_to_trajectory(atoms), structure, "relax_structure", record)


def equilibrate_structure(
    structure: Any,
    force_field: ForceField = "orb-v3-direct-inf-omat",
    temperature_K: float = 300.0,
    timestep_fs: float = 1.0,
    ensemble: Literal["nvt", "npt", "nve"] = "nvt",
    friction_per_fs: float = 0.02,
    min_steps: int = 100,
    max_steps: int = 20_000,
    check_interval: int = 100,
    temperature_spread_K: float = 5.0,
    temperature_offset_K: float = 20.0,
    energy_spread: float = 0.01,
    if_not_converged: Literal["stop", "continue"] = "stop",
    pressure_bar: float = 1.01325,
    bulk_modulus_GPa: float = 0.0,
    thermostat_time_fs: float = 25.0,
    barostat_time_fs: float = 75.0,
    seed: int = 0,
    device: Device = "cpu",
    orb_precision: OrbPrecision = "float32-high",
    orb_weights_file: str = "",
    fairchem_task: FairchemTask = "omat",
    lj_epsilon_eV: float = 0.0104,
    lj_sigma_angstrom: float = 3.4,
    lj_cutoff_angstrom: float = 0.0,
    settings: SettingsMode = "custom",
    purpose: Purpose = "images",
    thoroughness: Thoroughness = "standard",
) -> Any:
    """Bring a structure to a temperature and hold it until it is steady.

    Atoms start with random thermal velocities. The run ends as soon as the
    temperature and the energy are steady over the last 100 steps, tested
    every ``check_interval`` steps.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection; of several frames the last.
    force_field : str, optional
        See :func:`relax_structure`.
    temperature_K : float, optional
        Target temperature, by default 300 K.
    timestep_fs : float, optional
        Integration timestep, by default 1 fs. Light atoms need less.
    ensemble : {"nvt", "npt", "nve"}, optional
        Fixed cell with a thermostat (default), changing cell at a pressure,
        or no thermostat.
    friction_per_fs : float, optional
        Langevin friction for NVT, by default 0.02 per fs.
    min_steps, max_steps : int, optional
        Fewest and most steps, by default 100 and 20,000.
    check_interval : int, optional
        Steps between two tests, by default 100.
    temperature_spread_K : float, optional
        Largest standard deviation of the temperature, by default 5 K. A cell
        of ``N`` atoms fluctuates by about ``T * sqrt(2 / 3N)``, so a small
        cell needs a larger limit.
    temperature_offset_K : float, optional
        Largest difference of the mean from the target, by default 20 K.
    energy_spread : float, optional
        Largest relative standard deviation of the energy, by default 0.01.
    if_not_converged : {"stop", "continue"}, optional
        At ``max_steps``: raise (default), or hand on the structure as it is.
    pressure_bar : float, optional
        NPT target pressure, by default one atmosphere.
    bulk_modulus_GPa : float, optional
        The material's bulk modulus. NPT needs it; the others ignore it.
    thermostat_time_fs, barostat_time_fs : float, optional
        NPT coupling times, by default 25 and 75 fs.
    seed : int, optional
        Seed of the velocities and the thermostat, by default 0.
    device, orb_precision, orb_weights_file, fairchem_task : str, optional
        See :func:`relax_structure`.
    lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom : float, optional
        See :func:`relax_structure`.
    settings, purpose, thoroughness : str, optional
        See :func:`relax_structure`.

    Returns
    -------
    SignalCollection
        One frame with its velocities, which
        :func:`run_molecular_dynamics` continues from.

    Raises
    ------
    RuntimeError
        If it did not become steady and ``if_not_converged`` is ``"stop"``, or
        the force field cannot be loaded.
    ValueError
        If the structure or a setting is invalid, NPT without a bulk modulus
        among them.

    See Also
    --------
    pyslice.md.molecular_dynamics.MDConvergenceChecker : The test.
    """
    lj = (lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom)
    atoms = _last_frame_atoms(structure)
    reasons: Sequence[str] = ()
    if settings == "automatic" and temperature_K > 0:
        chosen, reasons = automatic.equilibration_settings(atoms, temperature_K, thoroughness)
        timestep_fs, ensemble, friction_per_fs = chosen["timestep_fs"], chosen["ensemble"], chosen["friction_per_fs"]
        min_steps, max_steps, check_interval = chosen["min_steps"], chosen["max_steps"], chosen["check_interval"]
        temperature_spread_K, temperature_offset_K = chosen["temperature_spread_K"], chosen["temperature_offset_K"]
        energy_spread = chosen["energy_spread"]
    if temperature_K <= 0 or timestep_fs <= 0 or not 1 <= min_steps <= max_steps or check_interval < 1:
        raise ValueError(
            "Temperature, timestep and check_interval must be positive, and min_steps between 1 and max_steps."
        )
    force_field, device = _force_field_and_device(force_field, device, purpose)
    choices = _announced(settings, purpose, thoroughness, reasons)
    calculator = _md_calculator(force_field, device, orb_precision, orb_weights_file, fairchem_task, *lj)
    with tempfile.TemporaryDirectory(prefix="pyslice-equilibrate-") as scratch:
        calculator.setup(
            atoms, temperature=temperature_K, timestep=timestep_fs, ensemble=ensemble, pressure=pressure_bar,
            bulk_modulus_GPa=bulk_modulus_GPa or None, thermostat_timescale=thermostat_time_fs,
            barostat_timescale=barostat_time_fs, friction=friction_per_fs, temp_threshold=temperature_spread_K,
            temp_tolerance=temperature_offset_K, energy_threshold=energy_spread, min_equilibration_steps=min_steps,
            max_equilibration_steps=max_steps, check_interval=check_interval, save_interval=max_steps,
            output_dir=Path(scratch), save_xyz=False, rng=np.random.default_rng(seed),
        )
        steady = bool(calculator.run_equilibration())
    if not steady and not calculator.stopped:
        message = (
            f"The structure was not steady after {max_steps} steps at {temperature_K:g} K. Raise max_steps, or the "
            f"temperature spread limit: {len(atoms)} atoms fluctuate by about "
            f"{temperature_K * np.sqrt(2 / (3 * len(atoms))):.0f} K."
        )
        if if_not_converged == "stop":
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    record = {
        **_force_field_record(force_field, lj),
        "temperature_K": temperature_K, "timestep_fs": timestep_fs, "ensemble": ensemble, "seed": seed,
        "steps": int(calculator.dyn.nsteps), "converged": steady, "stopped_early": bool(calculator.stopped),
        **choices,
    }
    if ensemble == "nvt":
        record["friction_per_fs"] = friction_per_fs
    if ensemble == "npt":
        record.update(pressure_bar=pressure_bar, bulk_modulus_GPa=bulk_modulus_GPa)
    return _derived_structure(_atoms_to_trajectory(atoms), structure, "equilibrate_structure", record)


def run_molecular_dynamics(
    structure: Any,
    force_field: ForceField = "orb-v3-direct-inf-omat",
    temperature_K: float = 300.0,
    timestep_fs: float = 1.0,
    steps: int = 10_000,
    save_every: int = 10,
    ensemble: Literal["nvt", "nve"] = "nvt",
    friction_per_fs: float = 0.02,
    settling_steps: int = 0,
    seed: int = 0,
    device: Device = "cpu",
    orb_precision: OrbPrecision = "float32-high",
    orb_weights_file: str = "",
    fairchem_task: FairchemTask = "omat",
    lj_epsilon_eV: float = 0.0104,
    lj_sigma_angstrom: float = 3.4,
    lj_cutoff_angstrom: float = 0.0,
    settings: SettingsMode = "custom",
    purpose: Purpose = "images",
    thoroughness: Thoroughness = "standard",
) -> Any:
    """Run molecular dynamics and keep every nth step as a trajectory.

    The run continues from the velocities the structure carries, as an
    equilibrated one does. A structure at rest gets random thermal velocities.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection; of several frames the last.
    force_field : str, optional
        See :func:`relax_structure`.
    temperature_K : float, optional
        Thermostat temperature, and that of drawn velocities, by default 300 K.
    timestep_fs : float, optional
        Integration timestep, by default 1 fs.
    steps : int, optional
        Recorded steps, by default 10,000.
    save_every : int, optional
        Keep a frame every this many steps, by default 10. The frame spacing
        sets the highest frequency vibrational EELS can show: 10 fs reaches
        50 THz.
    ensemble : {"nvt", "nve"}, optional
        With a thermostat (default) or without. The cell is fixed.
    friction_per_fs : float, optional
        Langevin friction for NVT, by default 0.02 per fs.
    settling_steps : int, optional
        Steps run before recording starts, by default 0.
    seed : int, optional
        Seed of the thermostat, and of drawn velocities, by default 0.
    device, orb_precision, orb_weights_file, fairchem_task : str, optional
        See :func:`relax_structure`.
    lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom : float, optional
        See :func:`relax_structure`.
    settings, purpose, thoroughness : str, optional
        See :func:`relax_structure`.

    Returns
    -------
    SignalCollection
        Positions and velocities over a ``time`` axis in ps. A run stopped
        early holds the frames saved so far.

    Raises
    ------
    RuntimeError
        If the force field cannot be loaded.
    ValueError
        If the structure or a setting is invalid.

    See Also
    --------
    select_trajectory_frames : Choose the frames a beam passes through.
    """
    lj = (lj_epsilon_eV, lj_sigma_angstrom, lj_cutoff_angstrom)
    atoms = _last_frame_atoms(structure)
    reasons: Sequence[str] = ()
    if settings == "automatic" and temperature_K > 0:
        chosen, reasons = automatic.production_settings(atoms, temperature_K, purpose, thoroughness)
        timestep_fs, ensemble, friction_per_fs = chosen["timestep_fs"], chosen["ensemble"], chosen["friction_per_fs"]
        steps, save_every, settling_steps = chosen["steps"], chosen["save_every"], chosen["settling_steps"]
    if temperature_K <= 0 or timestep_fs <= 0 or settling_steps < 0 or not 1 <= save_every <= steps:
        raise ValueError(
            "Temperature and timestep must be positive, settling_steps not negative, and save_every between 1 and steps."
        )
    force_field, device = _force_field_and_device(force_field, device, purpose)
    choices = _announced(settings, purpose, thoroughness, reasons)
    calculator = _md_calculator(force_field, device, orb_precision, orb_weights_file, fairchem_task, *lj)
    moving = bool(np.any(atoms.get_velocities()))
    with tempfile.TemporaryDirectory(prefix="pyslice-dynamics-") as scratch:
        calculator.setup(
            atoms, temperature=temperature_K, timestep=timestep_fs, ensemble=ensemble, friction=friction_per_fs,
            production_relaxation_steps=settling_steps, production_steps=steps, save_interval=save_every,
            output_dir=Path(scratch), save_xyz=False, rng=np.random.default_rng(seed),
            initialize_velocities=not moving,
        )
        trajectory = calculator.run_production()
    record = {
        **_force_field_record(force_field, lj),
        "temperature_K": temperature_K, "timestep_fs": timestep_fs, "ensemble": ensemble, "steps": steps,
        "save_every": save_every, "settling_steps": settling_steps, "seed": seed,
        "initial_velocities": "incoming" if moving else "Maxwell-Boltzmann",
        "stopped_early": bool(calculator.stopped), **choices,
    }
    if ensemble == "nvt":
        record["friction_per_fs"] = friction_per_fs
    return _derived_structure(trajectory, structure, "run_molecular_dynamics", record)


def frozen_phonon_configurations(
    structure: Any, count: int = 20, rms_displacement_angstrom: float = 0.1, seed: int = 0,
) -> Any:
    """Displace every atom at random, several times: the frozen-phonon model.

    Each configuration is an independent snapshot of an Einstein solid: every
    atom moves alone and every element by the same amount. Correlated motion,
    and different amounts per element, come from molecular dynamics.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection; of several frames the first.
    count : int, optional
        Configurations, by default 20. The multislice step reports how much
        each one still changes the image.
    rms_displacement_angstrom : float, optional
        Root-mean-square length of the displacement in three dimensions, by
        default 0.1 Å. Along one axis it is this over the square root of 3.
    seed : int, optional
        Random seed, by default 0.

    Returns
    -------
    SignalCollection
        The configurations over a ``configuration`` axis. They have no order
        in time, so vibrational EELS cannot be computed from them.

    Raises
    ------
    ValueError
        If the structure is invalid, ``count`` is below 1, or the displacement
        is negative.

    See Also
    --------
    select_trajectory_frames : Snapshots of real dynamics instead.
    """
    from .data.atomic_structure import atomic_structure_to_trajectory
    from .multislice.trajectory import Trajectory

    trajectory = atomic_structure_to_trajectory(structure)
    displaced = trajectory.generate_random_displacements(int(count), float(rms_displacement_angstrom), seed=int(seed))
    frozen = Trajectory(
        atom_types=displaced.atom_types, positions=displaced.positions, velocities=np.zeros_like(displaced.velocities),
        box_matrix=displaced.box_matrix, timestep=0.0,
    )
    record = {"count": int(count), "rms_displacement_angstrom": float(rms_displacement_angstrom), "seed": int(seed)}
    return _derived_structure(frozen, structure, "frozen_phonon_configurations", record, context="configuration")


def select_trajectory_frames(structure: Any, start: int = 0, stop: int = 0, every: int = 1) -> Any:
    """Keep every nth frame of a trajectory, in order.

    The frames stay evenly spaced in time, so vibrational EELS can still be
    computed from them; its highest frequency falls by the factor ``every``.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection.
    start : int, optional
        First frame, by default 0.
    stop : int, optional
        End before this frame. ``0``, the default, keeps the rest.
    every : int, optional
        Keep one frame in this many, by default 1.

    Returns
    -------
    SignalCollection
        The chosen frames, on the input's own kind of frame axis.

    Raises
    ------
    ValueError
        If the structure is invalid or no frame is left.
    """
    from .data.atomic_structure import atomic_structure_to_trajectory

    trajectory = atomic_structure_to_trajectory(structure)
    total = trajectory.n_frames
    end = min(int(stop), total) if stop else total
    if every < 1 or not 0 <= start < end:
        raise ValueError(f"start={start}, stop={stop}, every={every} keep no frame of {total}.")
    chosen = trajectory.slice_timesteps(int(start), end, int(every))
    record = {"start": int(start), "stop": end, "every": int(every), "frames": int(chosen.n_frames)}
    context = "time" if trajectory.timestep else "configuration"
    return _derived_structure(chosen, structure, "select_trajectory_frames", record, context=context)


def _angle_limit_mrad(voltage_eV: float, sampling_angstrom: float) -> float:
    """Return the largest scattering angle a sampled wave holds.

    Parameters
    ----------
    voltage_eV : float
        Accelerating voltage in eV.
    sampling_angstrom : float
        Real-space pixel in Å.

    Returns
    -------
    float
        Angle in mrad where multislice's anti-aliasing aperture ends, two
        thirds of the wave's own limit.
    """
    from .backend import make_backend
    from .multislice.multislice import wavelength

    return 1e3 * float(wavelength(float(voltage_eV), make_backend())) * (2 / 3) / (2 * float(sampling_angstrom))


#: The coarsest pixel chosen for a wave, in Å. Beside a heavy column a coarser one changes even the
#: small angles: on a strontium column of 100 Å SrTiO3 at 200 kV, 0.075 Å loses 15 % of the electrons.
_COARSEST_WAVE_PIXEL = 0.05


def _wave_pixel(voltage_eV: float, angles_mrad: Sequence[float]) -> float:
    """Return the wave's pixel that holds every angle measured, with room to spare.

    Parameters
    ----------
    voltage_eV : float
        Accelerating voltage in eV.
    angles_mrad : Sequence[float]
        The largest angle of each detector, and of the probe, in mrad.

    Returns
    -------
    float
        Pixel in Å: 1.2 times the largest angle fits, and it is at most 0.05.

    Notes
    -----
    The rule is the one of ``skills/simulation-parameter-selection``.
    """
    largest = 1.2 * max([0.0, *map(float, angles_mrad)])
    # The limit falls as one over the pixel.
    return min(_COARSEST_WAVE_PIXEL, _angle_limit_mrad(voltage_eV, 1.0) / largest) if largest else _COARSEST_WAVE_PIXEL


def _plane_waves_per_axis(aperture: float, cell: np.ndarray, sampling_angstrom: float) -> int:
    """Return how many plane waves per axis hold the whole probe aperture.

    Fewer would cut the aperture off, silently: PySlice's PRISM propagates the
    central block of the reciprocal grid, not an interpolated set.

    Parameters
    ----------
    aperture : float
        Aperture radius in 1/Å.
    cell : numpy.ndarray
        Orthogonal cell matrix in Å; plane waves are ``1 / length`` apart.
    sampling_angstrom : float
        Real-space pixel in Å, which bounds the grid.

    Returns
    -------
    int
        Plane waves per axis, both axes alike.
    """
    lengths = (float(cell[0, 0]), float(cell[1, 1]))
    needed = 2 * int(np.ceil(aperture * max(lengths))) + 2
    return min(needed, *(int(length / sampling_angstrom) + 1 for length in lengths))


def _refuse_waves_beyond_memory(shape: Sequence[int]) -> None:
    """Refuse a set of exit waves this machine's memory cannot hold.

    Linux hands out memory it does not have and then kills the process, which
    tells the user nothing. Where the memory size is unknown this does nothing.

    Parameters
    ----------
    shape : Sequence[int]
        Shape of the complex wave array.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the waves need more than the physical memory.
    """
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return
    needed = 16 * int(np.prod([int(size) for size in shape], dtype=object))
    if needed > memory:
        raise ValueError(
            f"The exit waves need {needed / 1e9:.0f} GB and this machine has {memory / 1e9:.0f} GB. Use fewer probe "
            "positions or frames, set max_angle_mrad to keep only the angles you need, or use simulate_stem_haadf, "
            "which keeps no waves."
        )


def propagate_multislice(
    structure: Any,
    voltage_eV: float = 200_000.0,
    aperture_mrad: float = 30.0,
    defocus_angstrom: float = 0.0,
    slice_thickness_angstrom: float = 1.0,
    sampling_angstrom: float = 0.05,
    scan_pixels: int = 8,
    probe_window_angstrom: float = 0.0,
    max_angle_mrad: float = 0.0,
    method: Literal["multislice", "prism"] = "multislice",
    preview_inner_mrad: float = 60.0,
    preview_outer_mrad: float = 150.0,
    beam: Literal["stem", "tem"] = "stem",
    scan_pixels_y: int = 0,
    scan_field_of_view_angstrom: float = 0.0,
    scan_rotation_deg: float = 0.0,
    measured_angles_mrad: Sequence[float] = (),
    cameras: Sequence[Sequence[float]] = (),
) -> Any:
    """Propagate the beam through every frame and keep the exit waves.

    The cell is made axis-aligned and periodic when it is not, and scanned as
    a whole or over a field of view in its middle. What is measured (an image, a diffraction pattern, a
    vibrational spectrum) is a step of its own on these waves, so one
    propagation serves them all.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection. Every frame is propagated:
        frozen phonons, MD frames, or one static structure.
    voltage_eV : float, optional
        Accelerating voltage in eV, by default 200 kV.
    aperture_mrad : float, optional
        Probe semi-angle in mrad, by default 30. ``0`` is a parallel beam,
        which has one position whatever ``scan_pixels`` says.
    defocus_angstrom : float, optional
        Probe defocus in Å, by default 0. PRISM accepts only 0.
    slice_thickness_angstrom : float, optional
        Slice thickness in Å, by default 1.
    sampling_angstrom : float, optional
        Real-space pixel in Å, by default 0.05. Finer pixels hold larger
        angles, and the detector must lie inside them. ``0`` chooses it from
        the probe and what ``measured_angles_mrad`` and ``cameras`` need, never
        coarser than 0.05.
    scan_pixels : int, optional
        Probe positions along x, by default 8, and along y unless
        ``scan_pixels_y`` differs.
    probe_window_angstrom : float, optional
        Side of the window each probe is propagated in, in Å. ``0``, the
        default, is the whole cell. PRISM ignores it.
    max_angle_mrad : float, optional
        Keep the wave only to this angle, to save memory. ``0``, the default,
        keeps everything.
    method : {"multislice", "prism"}, optional
        Propagate each probe (default), or propagate every plane wave of the
        aperture once and assemble the probes from them (PRISM). The answer is
        the same; PRISM is faster when the scan has more positions than the
        aperture has plane waves.
    preview_inner_mrad, preview_outer_mrad : float, optional
        Annulus of the image reported while the run goes on. It changes
        nothing in the result; an outer angle of 0 turns it off. An annulus
        beyond the angles kept is reported as a message when the run starts.
    beam : {"stem", "tem"}, optional
        A focused probe that is scanned (default), or one parallel beam through
        the whole cell. The convergence angle, defocus, scan, probe window and
        ``method`` belong to a probe and are not used with ``"tem"``.
    scan_pixels_y : int, optional
        Probe positions along y. ``0``, the default, is as many as along x.
    scan_field_of_view_angstrom : float, optional
        Width of the scan along x in Å, centred in the cell; along y it follows
        from square pixels. ``0``, the default, scans the whole cell. A scan
        wider than the cell sees it repeat.
    scan_rotation_deg : float, optional
        Turn the scan about its centre, from x to y, by default 0. The result's
        x and y stay the scan's own.
    measured_angles_mrad : Sequence[float], optional
        The largest angle of each detector that will measure the waves. Used
        only to choose the pixel when ``sampling_angstrom`` is 0.
    cameras : Sequence[Sequence[float]], optional
        ``(pixels, pixel in mrad)`` of each camera that will measure them, as in
        :func:`camera_frames`. Used likewise.

    Returns
    -------
    Signal
        Complex exit waves named ``exit_waves`` over the scan (x, y in Å), the
        frames (``time`` in ps, or ``configuration``) and the scattering
        vector (kx, ky in 1/Å). A run stopped early holds the frames finished.

    Raises
    ------
    NotImplementedError
        If PRISM is asked for with a defocus.
    ValueError
        If the structure or a setting is invalid, or the waves would not fit
        in memory.

    See Also
    --------
    annular_dark_field, segmented_detector, camera_frames, exit_wave, vibrational_eels : What to measure from it.
    pyslice.nodes.simulate_stem_haadf : HAADF without keeping the waves.
    """
    from .data.atomic_structure import atomic_structure_to_trajectory
    from .io.build import centered_scan_grid, field_of_view_scan, orthogonalize_trajectory
    from .multislice.calculators import MultisliceCalculator

    if min(voltage_eV, slice_thickness_angstrom) <= 0:
        raise ValueError("Voltage and slice thickness must be positive.")
    if min(aperture_mrad, probe_window_angstrom, max_angle_mrad, sampling_angstrom, scan_field_of_view_angstrom, scan_pixels_y) < 0:
        raise ValueError("Aperture, probe window, max_angle_mrad, sampling and the scan must not be negative.")
    if beam not in ("stem", "tem"):
        raise ValueError(f"beam must be 'stem' or 'tem'; got {beam!r}.")
    if beam == "tem":
        aperture_mrad = defocus_angstrom = probe_window_angstrom = 0.0
        method = "multislice"
    prism = method == "prism"
    if prism and aperture_mrad == 0:
        raise ValueError("PRISM needs a convergent beam: set aperture_mrad above 0, or use method='multislice'.")
    trajectory, transformed = orthogonalize_trajectory(atomic_structure_to_trajectory(structure))
    if not sampling_angstrom:
        sampling_angstrom = _wave_pixel(
            voltage_eV, [aperture_mrad, *measured_angles_mrad, *(pixels * pixel / 2 for pixels, pixel in cameras)],
        )
        seashell.report_readings(message=(
            f"The wave has {sampling_angstrom:.3g} Å pixels, which hold {_angle_limit_mrad(voltage_eV, sampling_angstrom):.0f} mrad."
        ))
    pixels_x, pixels_y = (int(scan_pixels), int(scan_pixels_y or scan_pixels)) if aperture_mrad > 0 else (1, 1)
    if scan_field_of_view_angstrom and aperture_mrad > 0:
        probe_xs, probe_ys = field_of_view_scan(trajectory.box_matrix, scan_field_of_view_angstrom, pixels_x, pixels_y)
    else:
        probe_xs, probe_ys = (
            centered_scan_grid(trajectory.box_matrix, count)[axis] for axis, count in enumerate((pixels_x, pixels_y))
        )
    positions = pixels_x * pixels_y
    illuminated = 2e-3 * aperture_mrad * abs(defocus_angstrom)
    narrowest = float(min(trajectory.box_matrix[0, 0], trajectory.box_matrix[1, 1]))
    if illuminated > narrowest:
        # The cell repeats, so a wider probe overlaps its own copies.
        seashell.report_readings(message=(
            f"The defocused probe is {illuminated:.0f} Å wide and the cell only {narrowest:.0f} Å: it overlaps its "
            "neighbours. Repeat the cell sideways until it is wider, or defocus less."
        ))
    limit = _angle_limit_mrad(voltage_eV, sampling_angstrom)
    largest = min(limit, max_angle_mrad) if max_angle_mrad else limit
    preview = positions > 1 and 0 <= preview_inner_mrad < min(preview_outer_mrad, 0.9 * largest)
    if positions > 1 and preview_outer_mrad > 0 and preview_inner_mrad >= largest:
        # Said before the hours of propagation, not by the measuring step after them.
        remedy = (
            f"Use a sampling below {sampling_angstrom * limit / preview_inner_mrad:.3g} Å."
            if preview_inner_mrad >= limit
            else "Raise max_angle_mrad."
        )
        seashell.report_readings(message=(
            f"No annular image can be measured from this run: the detector starts at {preview_inner_mrad:g} mrad "
            f"and the waves are kept to {largest:.3g} mrad. {remedy}"
        ))
    if preview and (max_angle_mrad or prism):
        preview_outer_mrad = min(preview_outer_mrad, 0.9 * largest)
    wavelength = limit * 1e-3 * 3 * sampling_angstrom  # the limit is wavelength / (3 * sampling)
    k_limit = max_angle_mrad * 1e-3 / wavelength if max_angle_mrad else np.inf
    plane_waves = _plane_waves_per_axis(aperture_mrad * 1e-3 / wavelength, trajectory.box_matrix, sampling_angstrom) if prism else 0
    with tempfile.TemporaryDirectory(prefix="pyslice-propagate-") as scratch, warnings.catch_warnings():
        # The preview's annulus may pass the angles kept; the measuring step warns about its own.
        warnings.filterwarnings("ignore", message="ADF outer angle", category=RuntimeWarning)
        calculator = MultisliceCalculator()
        calculator.setup(
            trajectory,
            aperture=float(aperture_mrad),
            voltage_eV=float(voltage_eV),
            defocus=float(defocus_angstrom),
            slice_thickness=float(slice_thickness_angstrom),
            sampling=float(sampling_angstrom),
            probe_xs=probe_xs,
            probe_ys=probe_ys,
            scan_rotation=float(scan_rotation_deg) if aperture_mrad > 0 else 0.0,
            save_path=Path(scratch),
            cleanup_temp_files=True,
            return_layers=-1,
            cache_wavefunctions=False,
            cache_potentials=False,
            max_kx=k_limit,
            max_ky=k_limit,
            ADF=(float(preview_inner_mrad), float(preview_outer_mrad)) if preview else False,
            min_dk=1.0 / float(probe_window_angstrom) if probe_window_angstrom > 0 and not prism else 0,
            loop_probes=_PROBES_PER_CHUNK,
            prism=plane_waves if prism else False,
        )
        pixels = len(calculator.keep_kxs_indices) * len(calculator.keep_kys_indices)
        _refuse_waves_beyond_memory((positions * trajectory.n_frames + plane_waves**2, pixels))
        result = calculator.run()
        waves = result[0] if isinstance(result, tuple) else result
        data = np.asarray(_to_numpy(waves.reshaped()))[0, ..., -1]
        if prism:
            # Its plane waves have amplitude 1; a probe is their mean over the grid (inverse FFT).
            data = data / (len(waves.xs) * len(waves.ys))
        xs, ys = np.asarray(waves.xs), np.asarray(waves.ys)
        kxs, kys, times = np.asarray(waves.kxs, dtype=float), np.asarray(waves.kys, dtype=float), waves.time
    simulation = {
        "beam": beam,
        "method": method,
        "voltage_eV": float(voltage_eV),
        "aperture_mrad": float(aperture_mrad),
        "defocus_angstrom": float(defocus_angstrom),
        "slice_thickness_angstrom": float(slice_thickness_angstrom),
        "sampling_angstrom": float(sampling_angstrom),
        "scan_rotation_deg": float(scan_rotation_deg) if aperture_mrad > 0 else 0.0,
        "probe_window_angstrom": 0.0 if prism else float(probe_window_angstrom),
        "max_angle_mrad": float(max_angle_mrad),
        "thickness_angstrom": float(trajectory.box_matrix[2, 2]),
        "frames": int(data.shape[2]),
        "stopped_early": bool(data.shape[2] < trajectory.n_frames),
        # The grid the waves were propagated on: the measuring steps need it.
        "grid": {"nx": len(xs), "ny": len(ys), "dx_angstrom": float(xs[1] - xs[0]),
                 "dy_angstrom": float(ys[1] - ys[0])},
    }
    if prism:
        simulation["prism_plane_waves_per_axis"] = plane_waves
    if transformed:
        simulation["input_cell_transform"] = "minimal periodic orthogonal supercell"
    Dimension = seashell.Dimension
    if trajectory.n_frames > 1 and trajectory.timestep:
        frames = Dimension(name="time", space="temporal", units="ps", values=np.asarray(times, dtype=float))
    else:
        frames = Dimension(name="configuration", size=data.shape[2], scale=1, offset=0)
    return seashell.simulated(seashell.Signal(
        data,
        name="exit_waves",
        dimensions=seashell.Dimensions(
            [*_scan_axes(probe_xs, probe_ys), frames, *_scattering_axes(kxs, kys)],
            nav_dimensions=[0, 1, 2], det_dimensions=[3, 4],
        ),
        signal_quantities=seashell.SignalQuantities([Dimension(name="amplitude", units="a.u.")]),
        signal_type="Wavefunction",
        metadata=seashell.Metadata({
            "General": {"title": "Multislice exit waves", "signal_type": "Wavefunction"},
            "Simulation": simulation,
        }),
    ))


def simulate_fast_stem(
    structure: Any,
    voltage_eV: float = 200_000.0,
    aperture_mrad: float = 30.0,
    defocus_angstrom: float = 0.0,
    sampling_angstrom: float = 0.05,
) -> Any:
    """Approximate a dark-field image in seconds: Fast-STEM.

    Treats the whole structure as one slice. Each atom's squared projected
    potential is blurred by the focused probe, and frames are averaged. It
    shows where columns are and roughly how bright, for a high-angle detector.

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection. Every frame is averaged:
        frozen phonons, MD frames, or one static structure.
    voltage_eV : float, optional
        Accelerating voltage in eV, by default 200 kV.
    aperture_mrad : float, optional
        Probe semi-angle in mrad, by default 30.
    defocus_angstrom : float, optional
        Probe defocus in Å, by default 0. All atoms are at one focus.
    sampling_angstrom : float, optional
        Image pixel in Å, by default 0.05. The probe and the potential are
        computed on the same pixels.

    Returns
    -------
    Signal
        Image named ``fast_stem`` over the whole cell (x, y in Å), in arbitrary
        units. A run stopped early averages the frames finished.

    Raises
    ------
    ValueError
        If the structure or a setting is invalid.

    See Also
    --------
    propagate_multislice : The full calculation.
    pyslice.multislice.fast_stem.fast_stem_image : The calculation.

    Notes
    -----
    Against multislice (200 kV, 30 mrad, detector 80 to 160 mrad), SrTiO3
    [001] images correlate at 0.98 or better from 4 to 156 Å. The Ti-O column,
    relative to Sr, is 6 to 37 % off, and brightness grows 42 times where
    multislice gives 53. For one MoS2 layer the S2 column is a third too
    bright. There are no detector angles, no channelling and no diffraction.
    """
    from .data.atomic_structure import atomic_structure_to_trajectory
    from .io.build import orthogonalize_trajectory
    from .multislice.fast_stem import fast_stem_image
    from .multislice.potentials import grid_from_trajectory

    if min(voltage_eV, aperture_mrad, sampling_angstrom) <= 0:
        raise ValueError("Voltage, aperture and sampling must be positive: Fast-STEM needs a focused probe.")
    trajectory, transformed = orthogonalize_trajectory(atomic_structure_to_trajectory(structure))
    xs, ys, *_ = grid_from_trajectory(trajectory, sampling=float(sampling_angstrom))
    image, done = fast_stem_image(
        np.asarray(trajectory.positions, dtype=float), list(trajectory.atom_types), xs, ys, float(aperture_mrad),
        float(voltage_eV), float(defocus_angstrom),
    )
    simulation = {
        "method": "fast-stem",
        "voltage_eV": float(voltage_eV),
        "aperture_mrad": float(aperture_mrad),
        "defocus_angstrom": float(defocus_angstrom),
        "sampling_angstrom": float(sampling_angstrom),
        "thickness_angstrom": float(trajectory.box_matrix[2, 2]),
        "frames": done,
        "stopped_early": done < trajectory.n_frames,
    }
    if transformed:
        simulation["input_cell_transform"] = "minimal periodic orthogonal supercell"
    return seashell.simulated(seashell.Signal(
        image,
        name="fast_stem",
        dimensions=seashell.Dimensions(_scan_axes(xs, ys), nav_dimensions=[], det_dimensions=[0, 1]),
        signal_quantities=seashell.SignalQuantities([seashell.Dimension(name="intensity", units="a.u.")]),
        signal_type="HAADF",
        metadata=seashell.Metadata({
            "General": {"title": "Fast-STEM image", "signal_type": "HAADF"},
            "Simulation": simulation,
        }),
    ))


def _to_numpy(array: Any) -> np.ndarray:
    """Return a backend array as numpy.

    Parameters
    ----------
    array : numpy.ndarray or torch.Tensor
        Any PySlice backend's array.

    Returns
    -------
    numpy.ndarray
        The same values in host memory.
    """
    from .backend import to_numpy

    return to_numpy(array)


def _scan_axes(xs: Sequence[float], ys: Sequence[float]) -> list:
    """Return the two scan axes in Å.

    Parameters
    ----------
    xs, ys : Sequence[float]
        Probe positions along each axis.

    Returns
    -------
    list[Dimension]
        ``x`` and ``y``.
    """
    return [
        seashell.Dimension(name=name, space="position", units="Å", values=np.asarray(values, dtype=float))
        for name, values in (("x", xs), ("y", ys))
    ]


def _scattering_axes(kxs: np.ndarray, kys: np.ndarray) -> list:
    """Return the two scattering-vector axes in 1/Å.

    Parameters
    ----------
    kxs, kys : numpy.ndarray
        Scattering vectors along each axis.

    Returns
    -------
    list[Dimension]
        ``kx`` and ``ky``.
    """
    return [
        seashell.Dimension(name=name, space="scattering", units="Å⁻¹", values=np.asarray(values, dtype=float))
        for name, values in (("kx", kxs), ("ky", kys))
    ]


def _read_exit_waves(exit_waves: Any, image_plane: bool = False) -> Any:
    """Return the Signal :func:`propagate_multislice` made as PySlice's ``WFData``.

    PySlice's own analysis classes then measure from it unchanged.

    Parameters
    ----------
    exit_waves : Signal
        Complex waves over (x, y, time or configuration, kx, ky).
    image_plane : bool, optional
        Also accept waves over the positions of a TEM image, for a step that
        only needs their intensity. By default False.

    Returns
    -------
    WFData
        The waves, with a probe rebuilt on the recorded grid.

    Raises
    ------
    ValueError
        If the Signal is not a set of exit waves from that step.
    """
    from .backend import make_backend
    from .io.build import rotated_scan
    from .multislice.multislice import Probe
    from .postprocessing.wf_data import WFData

    try:
        names = list(exit_waves.dimensions.get_names())
        simulation = exit_waves.metadata.Simulation
        grid = simulation.grid
        voltage, aperture = float(simulation.voltage_eV), float(simulation.aperture_mrad)
        shape = int(grid.nx), int(grid.ny)
        step = float(grid.dx_angstrom), float(grid.dy_angstrom)
    except (AttributeError, TypeError) as error:
        raise ValueError("This step reads the exit waves of propagate_multislice.") from error
    if names[3:] == ["image_x", "image_y"] and not image_plane:
        raise ValueError("This step measures scattering angles; these waves are already in the image plane.")
    if len(names) != 5 or names[:2] != ["x", "y"] or names[2] not in ("time", "configuration"):
        raise ValueError(
            f"Exit waves have axes x, y, time or configuration, kx, ky; this Signal has {', '.join(names)}."
        )
    backend = make_backend()
    probe_xs, probe_ys, frames, kxs, kys = (np.asarray(axis.values, dtype=float) for axis in exit_waves.dimensions)
    xs, ys = (np.arange(count) * size for count, size in zip(shape, step))
    # PySlice stores x fastest.
    positions = rotated_scan(probe_xs, probe_ys, float(simulation.to_dict().get("scan_rotation_deg", 0.0)))
    waves = np.asarray(exit_waves.data).swapaxes(0, 1)
    array = backend.asarray(waves.reshape(len(positions), *waves.shape[2:])[..., None], dtype=backend.complex_dtype)
    return WFData(
        probe_positions=[tuple(position) for position in positions.tolist()],
        probe_xs=probe_xs.tolist(),
        probe_ys=probe_ys.tolist(),
        time=frames if names[2] == "time" else np.zeros(len(frames)),
        kxs=backend.asarray(kxs, dtype=backend.float_dtype),
        kys=backend.asarray(kys, dtype=backend.float_dtype),
        xs=xs,
        ys=ys,
        layer=np.array([0]),
        array=array,
        probe=Probe(xs, ys, aperture, voltage, backend=backend, defer_shifts=True),
        backend=backend,
    )


def _measured_signal(
    data: np.ndarray, exit_waves: Any, name: str, title: str, signal_type: str, axes: Sequence[Any],
    navigation: int, record: Dict[str, Any], quantity: Tuple[str, str] = ("intensity", "a.u."),
) -> Any:
    """Return a measurement as a calibrated Signal carrying its simulation.

    Parameters
    ----------
    data : numpy.ndarray
        The measured values.
    exit_waves : Signal
        The waves measured; their simulation settings are copied.
    name, title, signal_type : str
        How the result is labelled.
    axes : Sequence[Dimension]
        One axis per dimension of ``data``.
    navigation : int
        How many leading axes are navigated.
    record : dict[str, Any]
        This measurement's own settings, kept beside the simulation's.
    quantity : tuple[str, str], optional
        Name and unit of the values, by default intensity in arbitrary units.

    Returns
    -------
    Signal
        The measurement.
    """
    Dimension = seashell.Dimension
    return seashell.simulated(seashell.Signal(
        data,
        name=name,
        dimensions=seashell.Dimensions(
            list(axes), nav_dimensions=list(range(navigation)), det_dimensions=list(range(navigation, len(axes))),
        ),
        signal_quantities=seashell.SignalQuantities([Dimension(name=quantity[0], units=quantity[1])]),
        signal_type=signal_type,
        metadata=seashell.Metadata({
            "General": {"title": title, "signal_type": signal_type},
            "Simulation": {**exit_waves.metadata.Simulation.to_dict(), **record},
        }),
    ))


def annular_dark_field(exit_waves: Any, inner_mrad: float = 60.0, outer_mrad: float = 150.0) -> Any:
    """Sum the exit waves' intensity over an annular detector: an ADF image.

    The angles decide the kind: an inner angle of 0 gives bright field
    (BF), an annulus inside the convergence angle annular bright field (ABF),
    and any other annular dark field (ADF); high angles give HAADF.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice`.
    inner_mrad, outer_mrad : float, optional
        The detector's angles in mrad, by default 60 and 150.

    Returns
    -------
    Signal
        Image over the scan (x, y in Å), averaged over the frames, named
        by its kind and angles, such as ``ADF 60 to 150 mrad``.

    Raises
    ------
    ValueError
        If the angles are not an annulus, or begin beyond the angles the waves
        hold.

    Warns
    -----
    RuntimeWarning
        If the outer angle passes the largest angle the waves hold.

    See Also
    --------
    pyslice.postprocessing.haadf_data.HAADFData.calculateADF : The measurement.
    """
    from .postprocessing.haadf_data import HAADFData

    waves = _read_exit_waves(exit_waves)
    image = np.real(_to_numpy(HAADFData(waves).calculateADF(float(inner_mrad), float(outer_mrad)))).astype(float)
    convergence = float(exit_waves.metadata.Simulation.to_dict().get("aperture_mrad") or 0.0)
    kind = "BF" if inner_mrad == 0 else "ABF" if outer_mrad <= convergence else "ADF"
    return _measured_signal(
        image, exit_waves, f"{kind} {inner_mrad:g} to {outer_mrad:g} mrad",
        f"{kind} image, {inner_mrad:g} to {outer_mrad:g} mrad", "ADF", _scan_axes(waves.probe_xs, waves.probe_ys), 0,
        {"adf_inner_mrad": float(inner_mrad), "adf_outer_mrad": float(outer_mrad)},
    )


def _shares_of_pixels(ks: np.ndarray, pixels: int, pixel: float, spots: bool = False) -> np.ndarray:
    """Return how much of each calculated sample falls on each camera pixel.

    Parameters
    ----------
    ks : numpy.ndarray
        Evenly spaced scattering vectors in 1/Å.
    pixels : int
        Camera pixels along this axis. Number ``pixels // 2`` is centred on the
        beam.
    pixel : float
        Camera pixel in 1/Å.
    spots : bool, optional
        Whether a sample is a spot, as for a parallel beam on a cell that
        repeats. By default it stands for the interval around it.

    Returns
    -------
    numpy.ndarray
        Shares, camera pixels by samples. A column adds up to 1 where the
        camera covers the sample, so intensity is kept whatever the pixels.
    """
    step = float(ks[1] - ks[0]) if len(ks) > 1 else pixel
    edges = (np.arange(pixels + 1) - pixels // 2 - 0.5) * pixel
    if spots:
        below = (edges[:, None] > ks[None, :] + 1e-9 * step).astype(float)
    else:
        below = np.clip((edges[:, None] - (ks[None, :] - step / 2)) / step, 0.0, 1.0)
    return np.diff(below, axis=0)


def _camera(exit_waves: Any, pixels: int, pixel_size: float) -> Tuple[Any, list, Dict[str, Any]]:
    """Return how a camera reads calculated intensities, and its axes.

    Parameters
    ----------
    exit_waves : Signal
        The waves it measures: from the propagation, or from
        :func:`waves_in_image_plane`.
    pixels : int
        Camera pixels per side. ``0`` returns the calculated samples.
    pixel_size : float
        Camera pixel: in mrad for scattering angles, in Å in the image plane.

    Returns
    -------
    tuple
        A function from intensities over the last two axes to camera frames,
        the camera's two axes, and its settings for the record.

    Raises
    ------
    ValueError
        If there are pixels without a size, or one of the two is negative.
    """
    if pixels < 0 or pixel_size < 0 or (pixels and not pixel_size):
        raise ValueError("A camera needs both its pixels per side and its pixel size; 0 pixels keep the calculated samples.")
    pixels = int(pixels)
    simulation = exit_waves.metadata.Simulation
    settings = simulation.to_dict()
    samples = [np.asarray(axis.values, dtype=float) for axis in list(exit_waves.dimensions)[3:]]
    if exit_waves.dimensions.get_names()[3] == "image_x":
        def image_axes(values: Sequence[np.ndarray]) -> list:
            return [seashell.Dimension(name=name, space="position", units="Å", values=v) for name, v in zip("xy", values)]

        if not pixels:
            return (lambda images: images), image_axes(samples), {}
        # The cell repeats, so a camera wider than it sees its neighbours. A pixel holds the mean: vacuum stays 1.
        shares, axes = [], []
        for values in samples:
            step = float(values[1] - values[0])
            width, middle = step * len(values), step * (len(values) // 2)
            repeats = int(np.ceil(pixels * pixel_size / width)) + 1
            tiled = [_shares_of_pixels(values - middle + n * width, pixels, pixel_size) for n in range(-repeats, repeats + 1)]
            shares.append(sum(tiled) * step / pixel_size)
            axes.append((np.arange(pixels) - pixels // 2) * pixel_size)
        return (
            (lambda images: shares[0] @ images @ shares[1].T), image_axes(axes),
            {"camera_pixels": pixels, "camera_pixel_angstrom": float(pixel_size)},
        )
    if not pixels:
        return (lambda patterns: patterns), _scattering_axes(*samples), {}
    wavelength = _angle_limit_mrad(simulation.voltage_eV, 1.0) * 3e-3
    spacing = max(float(ks[1] - ks[0]) if len(ks) > 1 else 0.0 for ks in samples)
    record: Dict[str, Any] = {"camera_pixels": pixels}
    parallel = not float(simulation.aperture_mrad)
    distance = settings.get("sample_to_crossover_angstrom")
    if distance:
        # In the plane of the probe's focus a position is an angle times the distance.
        pixel = pixel_size / (wavelength * float(distance))
        record.update(camera_pixel_angstrom=float(pixel_size))
        pixel_mrad = pixel * wavelength * 1e3
    else:
        pixel_mrad, pixel = float(pixel_size), pixel_size * 1e-3 / wavelength
        held = _angle_limit_mrad(simulation.voltage_eV, simulation.sampling_angstrom)
        if float(simulation.max_angle_mrad):
            held = min(held, float(simulation.max_angle_mrad))
        if pixels * pixel_mrad / 2 > 1.001 * held:
            seashell.report_readings(message=(
                f"The camera reaches {pixels * pixel_mrad / 2:.4g} mrad and the waves {held:.4g} mrad: its rim stays dark."
            ))
        calculated = spacing * wavelength * 1e3
        if pixel_mrad < 0.999 * calculated and not parallel:
            seashell.report_readings(message=(
                f"The camera's {pixel_mrad:g} mrad pixels are finer than the {calculated:.2g} mrad the cell resolves: neighbours "
                f"share a value. Repeat the cell sideways to {wavelength * 1e3 / pixel_mrad:.0f} Å to resolve them."
            ))
    record.update(camera_pixel_mrad=float(pixel_mrad), camera_largest_angle_mrad=float(pixels * pixel_mrad / 2))
    shares_x, shares_y = (_shares_of_pixels(ks, pixels, pixel, spots=parallel) for ks in samples)
    axis = (np.arange(pixels) - pixels // 2) * pixel
    return (lambda patterns: shares_x @ patterns @ shares_y.T), _scattering_axes(axis, axis), record


def diffraction_4dstem(exit_waves: Any) -> Any:
    """Return the diffraction pattern at every probe position: 4D-STEM data.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice`.

    Returns
    -------
    Signal
        Intensity named ``4D-STEM`` over the scan (x, y in Å) and the
        scattering vector (kx, ky in 1/Å), averaged over the frames, at the
        calculated samples: one over the cell's width apart.

    Raises
    ------
    ValueError
        If the Signal is not a set of exit waves.

    See Also
    --------
    camera_frames : The same with a camera's own pixels, in either plane.
    """
    waves = _read_exit_waves(exit_waves)
    axes = [*_scan_axes(waves.probe_xs, waves.probe_ys), *_scattering_axes(_to_numpy(waves.kxs), _to_numpy(waves.kys))]
    return _measured_signal(
        _mean_intensity(exit_waves), exit_waves, "4D-STEM", "4D-STEM diffraction intensity", "4D-STEM", axes, 2,
        {"frame_reduction": "mean"},
    )


def _mean_intensity(exit_waves: Any, read: Any = None) -> np.ndarray:
    """Return the intensity at every probe position, averaged over the frames.

    Parameters
    ----------
    exit_waves : Signal
        The waves.
    read : callable, optional
        What a camera makes of an intensity over the last two axes.

    Returns
    -------
    numpy.ndarray
        Scan x, scan y and the two axes of the plane.
    """
    data = np.asarray(exit_waves.data)
    rows = []
    for row in data:  # row by row: a second copy of every wave may not fit
        mean = sum(np.abs(row[:, frame]) ** 2 for frame in range(data.shape[2])) / data.shape[2]
        rows.append(mean if read is None else read(mean))
    return np.stack(rows)


def camera_frames(exit_waves: Any, camera_pixels: int = 0, camera_pixel_size: float = 0.0) -> Any:
    """Record what a camera sees at every probe position.

    The plane of the waves decides what that is. Exit waves give diffraction
    patterns (reciprocal space), so a scan gives 4D-STEM data: SCBED with a wide
    probe angle, SNBED with a small one, and LACBED behind a selected-area
    aperture. Waves from :func:`waves_in_image_plane` give images (real space):
    the TEM image of a parallel beam, and Midgley's plane for a scanned probe.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice`,
        :func:`select_in_crossover_plane` or :func:`waves_in_image_plane`.
    camera_pixels : int, optional
        Camera pixels per side, centred on the beam. ``0``, the default, keeps
        the calculated samples.
    camera_pixel_size : float, optional
        Camera pixel: in mrad in reciprocal space, in Å in the image plane.

    Returns
    -------
    Signal
        Intensity averaged over the frames, over the scan (x, y in Å) when it
        has more than one position, and the camera: the scattering vector (kx,
        ky in 1/Å), or the position (x, y in Å) in a TEM image, where vacuum has
        intensity 1.

    Raises
    ------
    ValueError
        If the Signal is not a set of waves, or only half of the camera is
        given.

    See Also
    --------
    vibrational_eels : The same camera with energy resolution.

    Notes
    -----
    A pixel of a diffraction pattern adds up the intensity it covers, and a
    pixel of a TEM image averages it. Pixels finer than the calculated samples
    share one: only a wider cell (:func:`widen_cell`) resolves more angles.
    """
    waves = _read_exit_waves(exit_waves, image_plane=True)
    read, plane, camera = _camera(exit_waves, camera_pixels, camera_pixel_size)
    intensity = _mean_intensity(exit_waves, read)
    scan = _scan_axes(waves.probe_xs, waves.probe_ys)
    if intensity.shape[:2] == (1, 1):
        intensity, scan = intensity[0, 0], []
    name, kind = _camera_name(exit_waves, bool(scan))
    return _measured_signal(
        intensity, exit_waves, name, name, kind, [*scan, *plane], len(scan), {"frame_reduction": "mean", **camera},
    )


def _camera_name(exit_waves: Any, scanned: bool) -> Tuple[str, str]:
    """Return what a camera's frames are called, and their signal type.

    Parameters
    ----------
    exit_waves : Signal
        The waves recorded.
    scanned : bool
        Whether there is a frame at each of several positions.

    Returns
    -------
    tuple[str, str]
        Such as ``("4D-STEM", "4D-STEM")`` or ``("TEM image", "TEM")``.
    """
    if exit_waves.dimensions.get_names()[3] == "image_x":
        return "TEM image", "TEM"
    if exit_waves.metadata.Simulation.to_dict().get("sample_to_crossover_angstrom"):
        return "Image plane", "4D-STEM" if scanned else "Diffraction"
    return ("4D-STEM", "4D-STEM") if scanned else ("Diffraction", "Diffraction")


def segmented_detector(
    exit_waves: Any, inner_mrad: float = 0.0, outer_mrad: float = 30.0, segments: int = 4, rings: int = 1,
    rotation_deg: float = 0.0,
) -> Any:
    """Sum the exit waves' intensity over each segment of a divided detector.

    Differences between opposite segments show the beam's deflection, as in
    differential phase contrast (DPC).

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice` for a scanned probe.
    inner_mrad, outer_mrad : float, optional
        The detector's angles in mrad, by default 0 and 30.
    segments : int, optional
        Equal sectors of each ring, by default 4.
    rings : int, optional
        Rings of equal width between the two angles, by default 1.
    rotation_deg : float, optional
        Angle from x, towards y, at which the first sector starts, by default 0.

    Returns
    -------
    Signal
        One image over the scan (x, y in Å) per segment, averaged over the
        frames. ``segment`` counts from 1, around each ring from ``rotation_deg``
        and from the innermost ring outwards.

    Raises
    ------
    ValueError
        If the angles are not an annulus, begin beyond the angles the waves
        hold, or there is no segment.

    See Also
    --------
    annular_dark_field : The whole ring as one detector.

    Notes
    -----
    The sum over the segments of one ring is the image of
    :func:`annular_dark_field` with its angles, but for the beam axis itself,
    which belongs to the segment along x.
    """
    if not 0 <= inner_mrad < outer_mrad:
        raise ValueError("The segmented detector needs an inner angle of 0 or more, below its outer angle.")
    if min(segments, rings) < 1:
        raise ValueError("The segmented detector needs at least one segment and one ring.")
    waves = _read_exit_waves(exit_waves)
    wavelength = _angle_limit_mrad(exit_waves.metadata.Simulation.voltage_eV, 1.0) * 3e-3
    kxs, kys = (np.asarray(_to_numpy(ks), dtype=float) for ks in (waves.kxs, waves.kys))
    if inner_mrad * 1e-3 / wavelength >= max(kxs.max(), kys.max()):
        raise ValueError(f"The segmented detector starts at {inner_mrad:g} mrad, beyond the angles the waves hold.")
    radius = np.hypot(kxs[:, None], kys[None, :]) * wavelength * 1e3
    around = (np.degrees(np.arctan2(kys[None, :], kxs[:, None])) - rotation_deg + 1e-9) % 360.0
    ring = np.floor((radius - inner_mrad) / (outer_mrad - inner_mrad) * rings).astype(int)
    sector = np.minimum((around / 360.0 * segments).astype(int), segments - 1)
    held = (radius >= inner_mrad) & (radius < outer_mrad)
    number = np.where(held, np.clip(ring, 0, rings - 1) * segments + sector, segments * rings)
    count = int(segments * rings)
    images = _mean_intensity(
        exit_waves,
        lambda patterns: np.stack([np.bincount(number.ravel(), p.ravel(), minlength=count + 1)[:count] for p in patterns]),
    )
    axes = [
        seashell.Dimension(name="segment", space="detector", units="", values=np.arange(1, count + 1, dtype=float)),
        *_scan_axes(waves.probe_xs, waves.probe_ys),
    ]
    return _measured_signal(
        np.moveaxis(images, -1, 0), exit_waves, f"Segmented {inner_mrad:g} to {outer_mrad:g} mrad",
        f"Segmented detector, {inner_mrad:g} to {outer_mrad:g} mrad", "Segmented", axes, 1,
        {"segmented_inner_mrad": float(inner_mrad), "segmented_outer_mrad": float(outer_mrad), "segments": int(segments),
         "rings": int(rings), "segment_rotation_deg": float(rotation_deg)},
    )


def _in_crossover_plane(exit_waves: Any) -> Tuple[np.ndarray, np.ndarray, float]:
    """Propagate waves of a defocused probe to its crossover below the sample.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice` with a negative defocus.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, float]
        The waves over the scattering vector in that plane, each with its own
        probe position moved to the origin; the phase factor that brought them
        there; and the distance in Å from the middle of the sample to the plane.

    Raises
    ------
    ValueError
        If the beam is parallel, or its crossover is not below the sample.
    """
    waves = _read_exit_waves(exit_waves)
    simulation = exit_waves.metadata.Simulation
    crossover, thickness = -float(simulation.defocus_angstrom), float(simulation.thickness_angstrom)
    if float(simulation.aperture_mrad) == 0 or crossover <= thickness:
        raise ValueError(
            "This needs a convergent probe focused below the sample: set a defocus more negative than "
            f"-{thickness:.0f} Å, the thickness; it is {-crossover:g} Å."
        )
    wavelength = _angle_limit_mrad(simulation.voltage_eV, 1.0) * 3e-3
    shape = np.asarray(exit_waves.data).shape
    kxs, kys = np.asarray(_to_numpy(waves.kxs))[:, None], np.asarray(_to_numpy(waves.kys))
    # WFData counts the positions x first, then y.
    positions = np.asarray(waves.probe_positions).reshape(shape[1], shape[0], 2).swapaxes(0, 1)[:, :, None, None, None]
    phase = np.exp(1j * np.pi * (
        2 * (positions[..., 0] * kxs + positions[..., 1] * kys) - wavelength * (crossover - thickness) * (kxs**2 + kys**2)
    ))
    return np.asarray(exit_waves.data) * phase, phase, crossover - thickness / 2


def _like_exit_waves(data: np.ndarray, exit_waves: Any, name: str, plane: Sequence[Any], record: Dict[str, Any]) -> Any:
    """Return changed exit waves as a Signal the measuring steps read.

    Parameters
    ----------
    data : numpy.ndarray
        Complex waves with the axes of ``exit_waves``.
    exit_waves : Signal
        The waves they were made from; their scan, frames and settings are kept.
    name : str
        What they are called.
    plane : Sequence[Dimension]
        Their last two axes.
    record : dict[str, Any]
        This step's own settings, kept beside the simulation's.

    Returns
    -------
    Signal
        The waves.
    """
    return seashell.simulated(seashell.Signal(
        data,
        name=name,
        dimensions=seashell.Dimensions(
            [*list(exit_waves.dimensions)[:3], *plane], nav_dimensions=[0, 1, 2], det_dimensions=[3, 4],
        ),
        signal_quantities=seashell.SignalQuantities([seashell.Dimension(name="amplitude", units="a.u.")]),
        signal_type="Wavefunction",
        metadata=seashell.Metadata({
            "General": {"title": name, "signal_type": "Wavefunction"},
            "Simulation": {**exit_waves.metadata.Simulation.to_dict(), **record},
        }),
    ))


def select_in_crossover_plane(
    exit_waves: Any, aperture_radius_angstrom: float = 3.0, beam_angle_x_mrad: float = 0.0, beam_angle_y_mrad: float = 0.0,
) -> Any:
    """Pass one beam only through a selected-area aperture, for LACBED.

    A probe focused below the sample gives every diffracted beam its own focus
    in the crossover plane. A small aperture there keeps one of them, the
    direct beam or a Bragg beam, so its pattern can be wider than the Bragg angle without discs overlapping.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice` with a convergent probe and
        a defocus more negative than the thickness.
    aperture_radius_angstrom : float, optional
        Radius of the aperture in that plane in Å, by default 3. It must be
        smaller than the Bragg angle times the distance to the plane.
    beam_angle_x_mrad, beam_angle_y_mrad : float, optional
        Scattering angle of the beam to pass, in mrad: the wavelength over the
        plane spacing for a Bragg beam. By default 0, the direct beam.

    Returns
    -------
    Signal
        The exit waves that lead to what passes the aperture, so every detector
        reads them like any others.

    Raises
    ------
    ValueError
        If the radius is not positive, the crossover is not below the sample,
        or the selected beam focuses outside the cell.

    See Also
    --------
    camera_frames : Makes the LACBED pattern of them.
    waves_in_image_plane : Goes to that plane, to record it.
    """
    if aperture_radius_angstrom <= 0:
        raise ValueError("aperture_radius_angstrom must be positive.")
    data, phase, distance = _in_crossover_plane(exit_waves)
    kxs, kys = (np.asarray(axis.values, dtype=float) for axis in list(exit_waves.dimensions)[3:])
    xs, ys = (np.fft.fftfreq(len(k), k[1] - k[0]) for k in (kxs, kys))
    x, y = (np.tan(angle * 1e-3) * distance for angle in (beam_angle_x_mrad, beam_angle_y_mrad))
    if abs(x) > np.abs(xs).max() or abs(y) > np.abs(ys).max():
        raise ValueError(
            f"The selected beam focuses {np.hypot(x, y):.0f} Å from the direct beam, outside the cell: "
            "use a wider cell, a smaller angle or less defocus."
        )
    open_area = np.hypot(xs[:, None] - x, ys[None, :] - y) <= aperture_radius_angstrom
    axes = (-2, -1)
    plane = np.fft.ifft2(np.fft.ifftshift(data, axes=axes), axes=axes) * open_area
    return _like_exit_waves(
        np.fft.fftshift(np.fft.fft2(plane, axes=axes), axes=axes) / phase, exit_waves, "Exit waves of one beam",
        _scattering_axes(kxs, kys),
        {
            "crossover_aperture_angstrom": float(aperture_radius_angstrom),
            "crossover_beam_mrad": [float(beam_angle_x_mrad), float(beam_angle_y_mrad)],
        },
    )


def _in_real_space(waves: np.ndarray, exit_waves: Any) -> Tuple[np.ndarray, list]:
    """Transform waves over the scattering vector back to positions.

    Parameters
    ----------
    waves : numpy.ndarray
        Complex waves whose last two axes are kx and ky, zero in the middle.
    exit_waves : Signal
        The Signal they come from, which records the full grid.

    Returns
    -------
    tuple[numpy.ndarray, list[numpy.ndarray]]
        The waves in real space, and the positions in Å along their last two
        axes. Waves kept only to a largest angle have larger pixels.
    """
    grid = exit_waves.metadata.Simulation.grid
    kept, full = waves.shape[-2:], (int(grid.nx), int(grid.ny))
    steps = float(grid.dx_angstrom), float(grid.dy_angstrom)
    centred = np.fft.ifftshift(waves, axes=(-2, -1))
    real_space = np.fft.ifft2(centred, axes=(-2, -1)) * (kept[0] * kept[1]) / (full[0] * full[1])
    return real_space, [np.arange(part) * size * whole / part for size, whole, part in zip(steps, full, kept)]


def waves_in_image_plane(
    exit_waves: Any,
    defocus_angstrom: float = 0.0,
    spherical_aberration_mm: float = 0.0,
    objective_aperture_mrad: float = 0.0,
) -> Any:
    """Bring the exit waves to the image plane, for a camera in real space.

    For a parallel beam it is the image of the sample: the waves pass the
    objective lens, with its aberration phase and its aperture. For a probe
    focused below the sample it is the plane of that focus (Midgley's
    geometry). There electrons scattered by an angle come to their own focus,
    displaced by the angle times the distance, so positions read as angles finer
    than the convergence angle, at the cost of all spatial resolution.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice` with a parallel beam, or
        with a convergent probe and a defocus more negative than the thickness.
    defocus_angstrom : float, optional
        Defocus of the objective lens in Å for a parallel beam, by default 0.
        Positive is underfocus, which with a positive spherical aberration makes
        atoms of a thin sample dark. A probe has its own defocus.
    spherical_aberration_mm : float, optional
        Spherical aberration (C30) of that lens in mm, by default 0, a corrected
        lens.
    objective_aperture_mrad : float, optional
        Semi-angle of the objective aperture in mrad, for a parallel beam. ``0``,
        the default, is no aperture.

    Returns
    -------
    Signal
        Complex waves in that plane, over ``image_x`` and ``image_y`` in Å for a
        parallel beam. For a probe, over the scattering vector (kx, ky in 1/Å)
        that focuses at each position.

    Raises
    ------
    ValueError
        If the aperture is negative, or a probe's focus is not below the sample.

    See Also
    --------
    camera_frames : The intensity there.
    vibrational_eels : The intensity there with energy resolution.
    exit_wave : The complex wave before the lens.
    pyslice.multislice.multislice.aberrationFunction : The lens phase.

    Notes
    -----
    The source is perfectly coherent: no spread of energy, focus or angle damps
    the fine detail. For a probe, the angular resolution is about 0.61 times the
    wavelength over the convergence angle, over the distance to the plane, which
    counts from the middle of the sample. The widest angle is half the cell's
    width over that distance; larger ones wrap around.
    """
    from .backend import make_backend
    from .multislice.multislice import aberrationFunction, wavelength

    if objective_aperture_mrad < 0:
        raise ValueError("objective_aperture_mrad must not be negative.")
    waves = _read_exit_waves(exit_waves)
    data = np.asarray(exit_waves.data)
    backend = make_backend()
    wavelength_A = float(wavelength(float(exit_waves.metadata.Simulation.voltage_eV), backend))
    kxs, kys = np.asarray(_to_numpy(waves.kxs)), np.asarray(_to_numpy(waves.kys))
    if float(exit_waves.metadata.Simulation.aperture_mrad) == 0:
        lens = _to_numpy(aberrationFunction(
            backend.asarray(kxs, dtype=backend.float_dtype), backend.asarray(kys, dtype=backend.float_dtype), wavelength_A,
            {"C10": -float(defocus_angstrom), "C30": float(spherical_aberration_mm) * 1e7}, backend,
        ))
        if objective_aperture_mrad:
            lens = lens * (np.hypot(kxs[:, None], kys[None, :]) * wavelength_A <= objective_aperture_mrad * 1e-3)
        image, positions = _in_real_space(data * lens, exit_waves)
        plane = [
            seashell.Dimension(name=name, space="position", units="Å", values=values)
            for name, values in zip(("image_x", "image_y"), positions)
        ]
        return _like_exit_waves(image, exit_waves, "Waves in the image plane", plane, {
            "image_defocus_angstrom": float(defocus_angstrom), "spherical_aberration_mm": float(spherical_aberration_mm),
            "objective_aperture_mrad": float(objective_aperture_mrad),
        })
    data, _phase, distance = _in_crossover_plane(exit_waves)
    axes = (-2, -1)
    count = data.shape[-2] * data.shape[-1]
    focused = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(data, axes=axes), axes=axes), axes=axes) * np.sqrt(count)
    kxs, kys = (np.fft.fftshift(np.fft.fftfreq(len(k), k[1] - k[0])) / (wavelength_A * distance) for k in (kxs, kys))
    return _like_exit_waves(
        focused, exit_waves, "Waves in the image plane", _scattering_axes(kxs, kys), {"sample_to_crossover_angstrom": distance},
    )


def exit_wave(exit_waves: Any) -> Any:
    """Return the exit waves in real space, as an ideal microscope would image them.

    With a parallel beam its squared amplitude is the high-resolution TEM
    image without lens aberrations.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice`, which holds them in
        reciprocal space.

    Returns
    -------
    Signal
        Complex wave named ``exit_wave`` over the scan (x, y), the frames, and
        the position in the wave (wave_x, wave_y in Å). Waves kept only to a
        largest angle give proportionally larger pixels.

    Raises
    ------
    ValueError
        If the Signal is not a set of exit waves.
    """
    waves = _read_exit_waves(exit_waves)
    real_space, positions = _in_real_space(np.asarray(exit_waves.data), exit_waves)
    position = [
        seashell.Dimension(name=name, space="position", units="Å", values=values)
        for name, values in zip(("wave_x", "wave_y"), positions)
    ]
    axes = [*_scan_axes(waves.probe_xs, waves.probe_ys), exit_waves.dimensions[2].deepcopy(), *position]
    return _measured_signal(
        real_space, exit_waves, "Exit wave", "Exit wave in real space", "Wavefunction", axes, 3, {},
        quantity=("amplitude", "a.u."),
    )


def vibrational_eels(
    exit_waves: Any, temperature_K: float = 0.0, fold_gain_loss: bool = False, camera_pixels: int = 0,
    camera_pixel_size: float = 0.0,
) -> Any:
    """Turn exit waves over time into vibrational EELS (the TACAW method).

    The waves are Fourier transformed along time. A frame spacing ``dt``
    reaches a frequency of ``1 / (2 dt)``, and a run of length ``T`` resolves
    ``1 / T``.

    Parameters
    ----------
    exit_waves : Signal
        The result of :func:`propagate_multislice` on evenly spaced frames of
        molecular dynamics, in time order.
    temperature_K : float, optional
        Correct the classical motion with the Bose factor at this temperature.
        ``0``, the default, applies no correction.
    fold_gain_loss : bool, optional
        Average the gain and loss sides first, by default False.
    camera_pixels, camera_pixel_size : optional
        The camera that records it, as in :func:`camera_frames`. ``0``, the
        default, keeps the calculated samples.

    Returns
    -------
    Signal
        Intensity over the scan (x, y in Å), the frequency in THz (loss is
        positive) and the camera, as in :func:`camera_frames`. One probe
        position or a parallel beam has no scan axes.

    Raises
    ------
    ValueError
        If the frames have no time order, as frozen phonons, or there are
        fewer than two.

    See Also
    --------
    pyslice.postprocessing.tacaw_data.TACAWData : The method.
    """
    from .postprocessing.tacaw_data import TACAWData

    if temperature_K < 0:
        raise ValueError("temperature_K must be 0 (no correction) or positive.")
    waves = _read_exit_waves(exit_waves, image_plane=True)
    if exit_waves.dimensions.get_names()[2] != "time":
        raise ValueError(
            "Vibrational EELS needs evenly spaced frames of molecular dynamics in time order. Frozen phonons and a "
            "static structure have no time axis."
        )
    if np.asarray(exit_waves.data).shape[2] < 2:
        raise ValueError("Vibrational EELS needs at least two frames in time order.")
    read, plane, camera = _camera(exit_waves, camera_pixels, camera_pixel_size)
    spectrum = TACAWData(
        waves, chunkFFT=True, temperature_K=float(temperature_K) or None, apply_bose=temperature_K > 0,
        fold=bool(fold_gain_loss),
    )
    values = np.stack([read(np.real(position)) for position in _to_numpy(spectrum._array)])
    nx, ny = len(waves.probe_xs), len(waves.probe_ys)
    cube = values.reshape(ny, nx, *values.shape[1:]).swapaxes(0, 1)
    frequency = seashell.Dimension(
        name="frequency", space="spectral", units="THz", values=np.asarray(spectrum.frequencies, dtype=float),
    )
    axes = [frequency, *plane]
    if nx * ny == 1:
        cube = cube[0, 0]
    else:
        axes = [*_scan_axes(waves.probe_xs, waves.probe_ys), *axes]
    return _measured_signal(
        cube, exit_waves, "Vibrational EELS", "Vibrational EELS (TACAW)", "EELS", axes, len(axes) - 2,
        {"bose_temperature_K": float(temperature_K), "gain_loss_folded": bool(fold_gain_loss), **camera},
    )


def simulation_steps() -> Dict[str, Dict[str, Any]]:
    """Return what a catalog says about each step, by function name.

    Returns
    -------
    dict[str, dict[str, Any]]
        The node options of each step: descriptions and use cases.

    See Also
    --------
    pyslice.nodes.catalog_nodes : Builds the nodes from it.
    """
    return {
        "repeat_small_cell": {
            "short_description": "Repeat a cell that is too small for its atoms to move independently (PySlice).",
            "long_description": "Repeats each side until it reaches a width, except a side with vacuum in it. A "
                                "structure that is wide enough passes unchanged.",
            "use_cases": ["Molecular dynamics of a unit cell from a database or a CIF file."],
            "use_cases_avoid": ["A sample of a chosen thickness: build the slab first."],
        },
        "widen_cell": {
            "short_description": "Repeat a cell across the beam until it is wide enough for the probe (PySlice).",
            "long_description": "Repeats both sides across the beam until each reaches a width. The thickness and every "
                                "frame are kept. A structure that is wide enough passes unchanged.",
            "use_cases": ["A strongly defocused probe, as in LACBED or the Midgley geometry."],
            "use_cases_avoid": ["Molecular dynamics of a small cell: repeat_small_cell also repeats the thickness."],
        },
        "select_in_crossover_plane": {
            "short_description": "Pass one beam through a selected-area aperture, for LACBED (PySlice).",
            "long_description": "In the plane where a probe focused below the sample comes to its focus, every diffracted "
                                "beam has its own. A round aperture there passes one, and the detectors see only that.",
            "use_cases": ["Large-angle convergent-beam patterns, whose discs would otherwise overlap."],
            "use_cases_avoid": ["A probe focused on the sample: it has no separate foci to choose from."],
        },
        "waves_in_image_plane": {
            "short_description": "Bring the exit waves to the image plane, for a camera in real space (PySlice).",
            "long_description": "A parallel beam passes the objective lens, with its defocus, spherical aberration and "
                                "aperture. A probe focused below the sample is followed to that focus, where each "
                                "scattering angle has its own position (Midgley's geometry).",
            "use_cases": ["High-resolution TEM, and a focal series from one propagation.",
                          "Momentum-resolved EELS and diffraction finer than the convergence angle."],
            "use_cases_avoid": ["A probe focused on or above the sample: its image plane shows only the probe."],
        },
        "relax_structure": {
            "short_description": "Move atoms to the nearest energy minimum of a force field (PySlice).",
            "long_description": "Relaxes an atomic structure, and its cell when asked, with an ORB, FAIRChem or "
                                "Lennard-Jones force field. Reports the largest force and the energy at every step.",
            "use_cases": ["Prepare a built or downloaded structure for molecular dynamics."],
            "use_cases_avoid": ["Publication-quality geometry: relax with DFT (sea-dft)."],
        },
        "equilibrate_structure": {
            "short_description": "Bring a structure to a temperature and hold it until it is steady (PySlice).",
            "long_description": "Molecular dynamics that ends when temperature and energy are steady. Returns one "
                                "frame with its velocities, for the production run to continue from.",
            "use_cases": ["Heat a relaxed structure before recording a trajectory."],
            "use_cases_avoid": ["Recording a trajectory: use run_molecular_dynamics."],
        },
        "run_molecular_dynamics": {
            "short_description": "Run molecular dynamics and keep every nth step as a trajectory (PySlice).",
            "long_description": "Continues from the structure's velocities and records positions and velocities over "
                                "time at a fixed cell, with or without a thermostat.",
            "use_cases": ["Thermal motion for multislice with real correlations.",
                          "Evenly spaced frames for vibrational EELS."],
            "use_cases_avoid": ["A structure that was not equilibrated: its first part is heating, not equilibrium."],
        },
        "frozen_phonon_configurations": {
            "short_description": "Displace every atom at random, several times: frozen phonons (PySlice).",
            "long_description": "Independent Gaussian displacements of a structure, for the thermal diffuse "
                                "scattering of an Einstein solid without molecular dynamics.",
            "use_cases": ["HAADF or diffraction with thermal scattering from a static structure."],
            "use_cases_avoid": ["Vibrational EELS: the configurations have no order in time."],
        },
        "select_trajectory_frames": {
            "short_description": "Keep every nth frame of a trajectory, in order (PySlice).",
            "long_description": "Chooses a start, an end and a stride. The frames stay evenly spaced in time.",
            "use_cases": ["Propagate fewer frames than molecular dynamics saved."],
            "use_cases_avoid": ["Raising the frame rate: save more often in the MD run."],
        },
        "propagate_multislice": {
            "short_description": "Propagate the beam through every frame and keep the exit waves (PySlice).",
            "long_description": "Multislice or PRISM over a scan, or one parallel beam (TEM), for a static structure, frozen phonons or MD "
                                "frames. Images, diffraction and spectra are steps on its result. Reports the "
                                "average image as frames are added.",
            "use_cases": ["Several measurements from one propagation.", "4D-STEM, exit waves and vibrational EELS."],
            "use_cases_avoid": ["HAADF over a large scan: use simulate_stem_haadf, which keeps no waves."],
        },
        "simulate_fast_stem": {
            "short_description": "Approximate dark-field image in seconds, without propagation: Fast-STEM (PySlice).",
            "long_description": "Blurs each atom's squared projected potential with the focused probe and averages "
                                "the frames. The whole structure is one slice, so there are no detector angles, no "
                                "channelling and no diffraction.",
            "use_cases": ["A first look at a structure, or many images quickly.", "Column positions in thin samples."],
            "use_cases_avoid": ["Quantitative column intensities, thickness or a chosen detector: use "
                                "propagate_multislice."],
        },
        "annular_dark_field": {
            "keeps_output_names": True,
            "short_description": "ADF image from exit waves over an annular detector (PySlice).",
            "long_description": "Sums the intensity of each exit wave between two angles and averages the frames.",
            "use_cases": ["Try several detectors on one propagation."],
            "use_cases_avoid": ["Measured 4D-STEM data: use a virtual detector in sea-eco."],
        },
        "diffraction_4dstem": {
            "keeps_output_names": True,
            "short_description": "Diffraction pattern at every probe position from exit waves (PySlice).",
            "long_description": "The intensity of each exit wave over the scattering vector, averaged over frames.",
            "use_cases": ["Compare with a measured 4D-STEM scan or PACBED pattern."],
            "use_cases_avoid": ["Large scans at full angle: set max_angle_mrad in the propagation first."],
        },
        "camera_frames": {
            "keeps_output_names": True,
            "short_description": "What a camera records at every probe position, in reciprocal or real space (PySlice).",
            "long_description": "The intensity on a camera with its own pixels, averaged over the frames. Exit waves give "
                                "diffraction, and waves in the image plane give images.",
            "use_cases": ["SCBED, SNBED, LACBED and electron diffraction.", "TEM images and Midgley's geometry, after "
                          "waves_in_image_plane."],
            "use_cases_avoid": ["Images from a ring of angles only: annular_dark_field needs far less storage."],
        },
        "segmented_detector": {
            "keeps_output_names": True,
            "short_description": "One image per segment of a divided detector, from exit waves (PySlice).",
            "long_description": "Divides rings between two angles into equal sectors and sums the intensity in each.",
            "use_cases": ["Differential phase contrast from the difference of opposite segments."],
            "use_cases_avoid": ["One image from the whole ring: use annular_dark_field."],
        },
        "exit_wave": {
            "keeps_output_names": True,
            "short_description": "Exit waves in real space (PySlice).",
            "long_description": "Transforms the exit waves back to real space. With a parallel beam the squared "
                                "amplitude is the aberration-free HRTEM image.",
            "use_cases": ["Phase of the wave below the specimen.", "HRTEM with a parallel beam."],
            "use_cases_avoid": ["Images with lens aberrations: use waves_in_image_plane."],
        },
        "vibrational_eels": {
            "keeps_output_names": True,
            "short_description": "Vibrational EELS from exit waves over time, the TACAW method (PySlice).",
            "long_description": "Fourier transforms the exit waves along time into an energy-loss spectrum at every "
                                "probe position and scattering vector, with an optional Bose correction.",
            "use_cases": ["Phonon spectra, maps and dispersion from molecular dynamics."],
            "use_cases_avoid": ["Frozen phonons or randomly picked frames: they have no order in time."],
        },
    }
