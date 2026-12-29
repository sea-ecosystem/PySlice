"""Choose molecular-dynamics settings from the atoms, for people who are not MD experts.

Each function returns settings under the keyword names of the step it serves
(:mod:`pyslice.pipeline_steps`) and one sentence per choice that says why. They
are starting points that suit most crystals, not a proof of convergence: repeat
a result that matters with ``"careful"`` and see whether it changes.

See Also
--------
pyslice.pipeline_steps : ``settings="automatic"`` on a step uses these rules.
"""
from __future__ import annotations

import math
from importlib.util import find_spec
from typing import Any, Dict, List, Literal, Mapping, Tuple

import numpy as np

Purpose = Literal["images", "vibrational EELS"]
Thoroughness = Literal["quick", "standard", "careful"]
#: Settings under a step's keyword names, and why each was chosen.
Choice = Tuple[Dict[str, Any], List[str]]

#: Narrowest cell in Å. Vibrational EELS needs more: the cell width sets how
#: finely momentum is sampled, 1 / width.
_CELL_WIDTH: Dict[str, Dict[str, float]] = {
    "images": {"quick": 10.0, "standard": 15.0, "careful": 20.0},
    "vibrational EELS": {"quick": 15.0, "standard": 20.0, "careful": 30.0},
}
#: Snapshots averaged for an image, like as many frozen-phonon configurations.
_IMAGE_FRAMES: Dict[str, int] = {"quick": 10, "standard": 20, "careful": 40}
#: Time between two snapshots of an image. After it, displacements correlated by 0.24 (Ar, 20 K),
#: 0.05 (Au, 300 K) and under 0.03 (Al, 300 K) in classical runs; after 200 fs, by 0.60 and 0.28 (Ar, Au).
_IMAGE_SPACING_FS = 500.0
#: Finest frequency step of a vibrational spectrum, in THz (1 THz is 4.1 meV).
_RESOLUTION_THZ: Dict[str, float] = {"quick": 1.0, "standard": 0.5, "careful": 0.25}
#: Shortest equilibration in ps, and the time after which it gives up.
_EQUILIBRATION_PS: Dict[str, float] = {"quick": 0.5, "standard": 1.0, "careful": 2.0}
_LONGEST_EQUILIBRATION_PS = 20.0
_HOT_K = 1000.0


def vibrational_sampling(max_frequency_THz: float, resolution_THz: float) -> Tuple[float, int]:
    """Return the frame spacing and frame count a vibrational spectrum needs.

    The spacing is the Nyquist limit of the highest frequency; the total time
    is the inverse of the frequency step.

    Parameters
    ----------
    max_frequency_THz : float
        Highest frequency the spectrum must show.
    resolution_THz : float
        Width of one frequency step.

    Returns
    -------
    tuple[float, int]
        Frame spacing in ps, and the number of frames.

    Raises
    ------
    ValueError
        If either is not positive.

    Examples
    --------
    >>> vibrational_sampling(50.0, 1.0)
    (0.01, 100)
    """
    if max_frequency_THz <= 0 or resolution_THz <= 0:
        raise ValueError("The highest frequency and the resolution must be positive.")
    spacing = 1.0 / (2.0 * max_frequency_THz)
    return spacing, int(math.ceil(1.0 / (resolution_THz * spacing)))


def choose_force_field(purpose: Purpose = "images") -> str:
    """Return the best general force field that is installed.

    ORB comes first, then FAIRChem. For vibrations it is ORB's conservative
    model, whose forces are the gradient of its energy: without a thermostat
    the direct model slowly heats or cools the crystal.

    Parameters
    ----------
    purpose : {"images", "vibrational EELS"}, optional
        What the trajectory is for, by default ``"images"``.

    Returns
    -------
    str
        A model name of :data:`pyslice.pipeline_steps.ForceField`.

    Raises
    ------
    RuntimeError
        If neither package is installed.
    """
    if find_spec("orb_models") is not None:
        return "orb-v3-conservative-inf-omat" if purpose == "vibrational EELS" else "orb-v3-direct-inf-omat"
    if find_spec("fairchem") is not None:
        return "uma-s-1p1"
    raise RuntimeError(
        "No force field for real materials is installed. Run: pip install \"pyslice[md]\" for ORB, or "
        "pip install fairchem-core for FAIRChem."
    )


def missing_requirements(step: str, settings: Mapping[str, Any]) -> List[str]:
    """Return what this computer lacks to run one simulation step with these settings.

    A host asks this before it sends a pipeline to another computer. It is
    published in the entry point group ``pysea.sea_flow.step_requirements``.

    Parameters
    ----------
    step : str
        Name of the step's function in :mod:`pyslice.pipeline_steps`.
    settings : Mapping[str, Any]
        Its settings; those left out have their defaults.

    Returns
    -------
    list of str
        What is not installed, in words. Empty when nothing is missing.

    Examples
    --------
    >>> missing_requirements("relax_structure", {"force_field": "lennard-jones"})
    []
    """
    if step not in ("relax_structure", "equilibrate_structure", "run_molecular_dynamics"):
        return []
    force_field = str(settings.get("force_field") or "orb-v3-direct-inf-omat")
    orb, fairchem = find_spec("orb_models") is not None, find_spec("fairchem") is not None
    if force_field == "automatic" and not (orb or fairchem):
        return ["a force field: ORB (pyslice[md]) or FAIRChem (fairchem-core)"]
    if force_field.startswith("orb-") and not orb:
        return ["the force field ORB (pyslice[md])"]
    if force_field.startswith("uma-") and not fairchem:
        return ["the force field FAIRChem (fairchem-core)"]
    return []


def choose_device(force_field: str) -> str:
    """Return the fastest device this computer offers a force field.

    Parameters
    ----------
    force_field : str
        A model name. FAIRChem runs on ``cuda`` and ``cpu`` only, and
        Lennard-Jones always on the CPU.

    Returns
    -------
    {"cuda", "mps", "cpu"}
        A graphics card when PyTorch finds one, else the CPU.
    """
    if force_field == "lennard-jones" or find_spec("torch") is None:
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if force_field.startswith("orb-") and torch.backends.mps.is_available() else "cpu"


def choose_timestep(atoms: Any, temperature_K: float) -> Tuple[float, str]:
    """Return the integration timestep for the lightest atom present.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure.
    temperature_K : float
        Target temperature. Above 1000 K the step is halved.

    Returns
    -------
    tuple[float, str]
        The timestep in fs, and why.
    """
    lightest = int(np.argmin(atoms.get_masses()))
    mass, symbol = float(atoms.get_masses()[lightest]), atoms[lightest].symbol
    timestep = 0.5 if mass < 4 else 1.0 if mass < 20 else 2.0
    why = f"the lightest atom is {symbol}"
    if temperature_K > _HOT_K:
        timestep, why = timestep / 2, f"{why} and it is above {_HOT_K:g} K"
    return timestep, f"Timestep {timestep:g} fs: {why}."


def relaxation_settings(thoroughness: Thoroughness = "standard") -> Choice:
    """Return the settings of :func:`pyslice.pipeline_steps.relax_structure`.

    Parameters
    ----------
    thoroughness : {"quick", "standard", "careful"}, optional
        How careful to be, by default ``"standard"``.

    Returns
    -------
    tuple[dict, list[str]]
        The settings and why.
    """
    force = 0.02 if thoroughness == "careful" else 0.05
    return (
        {"max_force_eV_per_angstrom": force, "max_steps": 500, "optimizer": "FIRE", "relax_cell": False},
        [f"Relax until no force exceeds {force:g} eV/Å, keeping the cell as given."],
    )


def equilibration_settings(atoms: Any, temperature_K: float, thoroughness: Thoroughness = "standard") -> Choice:
    """Return the settings of :func:`pyslice.pipeline_steps.equilibrate_structure`.

    The temperature of ``N`` atoms fluctuates by ``T * sqrt(2 / 3N)`` however
    long it runs, so the limits that end equilibration follow the cell's size.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure.
    temperature_K : float
        Target temperature.
    thoroughness : {"quick", "standard", "careful"}, optional
        Sets the shortest run, by default ``"standard"``.

    Returns
    -------
    tuple[dict, list[str]]
        The settings and why.
    """
    timestep, why = choose_timestep(atoms, temperature_K)
    fluctuation = temperature_K * math.sqrt(2.0 / (3.0 * len(atoms)))
    spread = max(1.5 * fluctuation, 0.02 * temperature_K)
    offset = max(fluctuation, 0.05 * temperature_K)
    shortest = _EQUILIBRATION_PS[thoroughness]
    steps = lambda time_ps: int(round(time_ps * 1000 / timestep))  # noqa: E731
    return (
        {"timestep_fs": timestep, "ensemble": "nvt", "friction_per_fs": 0.02, "min_steps": steps(shortest),
         "max_steps": steps(_LONGEST_EQUILIBRATION_PS), "check_interval": 100,
         "temperature_spread_K": round(spread, 3), "temperature_offset_K": round(offset, 3), "energy_spread": 0.01},
        [why,
         f"Equilibrate for {shortest:g} to {_LONGEST_EQUILIBRATION_PS:g} ps, until the temperature is within "
         f"{offset:.2g} K of {temperature_K:g} K: {len(atoms)} atoms fluctuate by about {fluctuation:.2g} K."],
    )


def production_settings(
    atoms: Any, temperature_K: float, purpose: Purpose = "images", thoroughness: Thoroughness = "standard",
) -> Choice:
    """Return the settings of :func:`pyslice.pipeline_steps.run_molecular_dynamics`.

    Images need snapshots that differ from each other. Vibrational EELS needs
    frames close enough together to follow the fastest vibration, over a time
    long enough to tell two frequencies apart, and no thermostat.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure.
    temperature_K : float
        Target temperature.
    purpose : {"images", "vibrational EELS"}, optional
        What the trajectory is for, by default ``"images"``.
    thoroughness : {"quick", "standard", "careful"}, optional
        More snapshots, or a finer spectrum, by default ``"standard"``.

    Returns
    -------
    tuple[dict, list[str]]
        The settings and why.
    """
    timestep, why = choose_timestep(atoms, temperature_K)
    if purpose == "images":
        frames, every = _IMAGE_FRAMES[thoroughness], int(round(_IMAGE_SPACING_FS / timestep))
        return (
            {"timestep_fs": timestep, "ensemble": "nvt", "friction_per_fs": 0.02, "settling_steps": 0,
             "steps": frames * every, "save_every": every},
            [why, f"Record {frames} snapshots {_IMAGE_SPACING_FS:g} fs apart, so that their "
                  "displacements differ."],
        )
    lightest = float(np.min(atoms.get_masses()))
    # Above the highest phonon of hydrogen, first-row and heavier compounds.
    highest = 130.0 if lightest < 4 else 60.0 if lightest < 20 else 30.0
    resolution = _RESOLUTION_THZ[thoroughness]
    spacing, _ = vibrational_sampling(highest, resolution)
    every = max(1, int(spacing * 1000 / timestep + 1e-9))
    reached = 500.0 / (every * timestep)
    _, frames = vibrational_sampling(reached, resolution)
    return (
        {"timestep_fs": timestep, "ensemble": "nve", "friction_per_fs": 0.02,
         "settling_steps": int(round(100 / timestep)), "steps": frames * every, "save_every": every},
        [why,
         f"Record {frames} frames {every * timestep:g} fs apart: the spectrum reaches {reached:.3g} THz in steps of "
         f"{resolution:g} THz.",
         "No thermostat while recording, because it would disturb the vibrations."],
    )


def smallest_cell_width(purpose: Purpose = "images", thoroughness: Thoroughness = "standard") -> float:
    """Return how wide a cell must be for the atoms to move independently.

    Parameters
    ----------
    purpose : {"images", "vibrational EELS"}, optional
        What the trajectory is for, by default ``"images"``.
    thoroughness : {"quick", "standard", "careful"}, optional
        How careful to be, by default ``"standard"``.

    Returns
    -------
    float
        Width in Å.
    """
    return _CELL_WIDTH[purpose][thoroughness]
