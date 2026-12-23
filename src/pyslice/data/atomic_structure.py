"""Resolve PySlice trajectories into SEA ``atomic-structure`` collections.

Implements sea-eco's ``signal-containers`` schema, ``atomic-structure``
profile version 1 (CONT-6) for a PySlice
:class:`~pyslice.multislice.trajectory.Trajectory`. The prescriptive source is
``sea-eco/src/pySEA/dev_ai_wiki/sea_eco/schema/signal-containers/intents.md``; this
module is an implementation of it, and PySlice's mapping is recorded in
``docs/conformance/signal-containers.md``.

Registered by :mod:`pyslice.data.seashell` on first use, so
``seashell.resolve(trajectory)`` and ``Trajectory.sea`` both produce a
conforming, validated collection with no explicit conversion call.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Literal, Optional

import numpy as np

from . import seashell


def trajectory_to_atomic_structure(
    trajectory: Any,
    name: str = "structure",
    kind: str = "Sample",
    source: Optional[Dict[str, Any]] = None,
    build: Optional[Dict[str, Any]] = None,
    validate: bool = True,
    context: Literal["time", "configuration"] = "time",
) -> Any:
    """Build a marked ``atomic-structure`` collection from a trajectory.

    Produces a :class:`SignalCollection` holding an ``atoms``
    :class:`SignalSet` (``position``, ``element``,
    ``clamp_boundary_condition``, plus ``velocity`` when the trajectory
    carries any) and a ``cell`` SignalSet (``cell``,
    ``periodic_boundary_condition``). Coordinate and cell-vector axes are
    categorical (``x``/``y``/``z`` and ``a``/``b``/``c``); value units live on
    scalar ``SignalQuantities`` rather than on the component axes, as the
    profile requires.

    Single-frame structures use the profile's static form (no context axis);
    multi-frame trajectories carry a calibrated ``time`` context on
    ``position``. The cell stays static because a ``Trajectory`` holds one
    ``box_matrix`` for every frame.

    Parameters
    ----------
    trajectory : pyslice.multislice.trajectory.Trajectory
        Structure or trajectory to resolve.
    name : str, optional
        Collection name, by default ``"structure"``.
    kind : str, optional
        ``"Material"`` (unit cell) or ``"Sample"`` (built structure), recorded
        in ``Metadata.Material``, by default ``"Sample"``.
    source : dict | None, optional
        Database origin recorded at ``Metadata.Database``.
    build : dict | None, optional
        Build record recorded at ``Metadata.build``.
    validate : bool, optional
        Validate against the profile before marking, by default True.
    context : {"time", "configuration"}, optional
        What several frames are. ``"time"`` (the default) gives them a
        calibrated ``time`` axis in ps. ``"configuration"`` is for frames with
        no order in time, such as frozen-phonon configurations. One frame has
        no context axis either way.

    Returns
    -------
    SignalCollection
        Marked, optionally validated atomic-structure collection.

    Raises
    ------
    ImportError
        If sea-eco is not installed.
    ValueError
        If the assembled collection fails profile validation.

    See Also
    --------
    pyslice.data.seashell.resolve : Implicit entry point.
    pyslice.multislice.trajectory.Trajectory.sea : Cached property using this.

    Notes
    -----
    PySlice treats every cell as fully periodic (the multislice propagator
    assumes it), so ``periodic_boundary_condition`` is all True, and no atom
    is clamped, so ``clamp_boundary_condition`` is all False.

    Examples
    --------
    >>> structure = trajectory_to_atomic_structure(traj, kind="Material")  # doctest: +SKIP
    >>> structure["atoms"]["position"].dimensions.get_names()  # doctest: +SKIP
    ['atom', 'coordinate']
    """
    seashell.require_sea("Resolving a Trajectory to an atomic-structure collection")

    from ..io.build import atom_symbols

    mark_atomic_structure = seashell.mark_atomic_structure

    Dimension = seashell.Dimension
    Dimensions = seashell.Dimensions
    Signal = seashell.Signal
    SignalQuantities = seashell.SignalQuantities

    symbols = atom_symbols(trajectory)
    counts = Counter(symbols)
    formula = "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(counts.items()))
    n_atoms = int(trajectory.n_atoms)
    n_frames = int(trajectory.n_frames)
    contextual = n_frames > 1

    def atom_axis() -> Any:
        """Return a fresh ``atom`` index axis for one member."""
        return Dimension(name="atom", size=n_atoms, scale=1, offset=0)

    def coordinate_axis() -> Any:
        """Return a fresh categorical ``coordinate`` axis (x/y/z)."""
        return Dimension(name="coordinate", values=["x", "y", "z"])

    def time_axis() -> Any:
        """Return a fresh calibrated ``time`` context axis in picoseconds."""
        return Dimension(
            name="time", space="temporal", units="ps",
            values=np.arange(n_frames) * float(trajectory.timestep or 0.0),
        )

    def configuration_axis() -> Any:
        """Return a fresh ``configuration`` context axis: frames in no time order."""
        return Dimension(name="configuration", size=n_frames, scale=1, offset=0)

    def vector_field(array: np.ndarray, member: str, units: str) -> Any:
        """Build one (*context, atom, coordinate) member Signal."""
        axes = [atom_axis(), coordinate_axis()]
        data = np.asarray(array, dtype=float)
        if contextual:
            axes.insert(0, configuration_axis() if context == "configuration" else time_axis())
        else:
            data = data[0]
        return Signal(
            data,
            name=member,
            dimensions=Dimensions(axes),
            signal_quantities=SignalQuantities([Dimension(name=member, units=units)]),
        )

    members = [
        vector_field(trajectory.positions, "position", "Å"),
        Signal(
            np.asarray([str(symbol) for symbol in symbols]),
            name="element",
            dimensions=Dimensions([atom_axis()]),
        ),
        Signal(
            np.zeros(n_atoms, dtype=bool),
            name="clamp_boundary_condition",
            dimensions=Dimensions([atom_axis()]),
        ),
    ]
    velocities = np.asarray(trajectory.velocities, dtype=float)
    if np.any(velocities):
        members.append(vector_field(velocities, "velocity", "Å/ps"))

    cell_vector = Dimension(name="cell_vector", values=["a", "b", "c"])
    cell_members = [
        Signal(
            np.asarray(trajectory.box_matrix, dtype=float),
            name="cell",
            dimensions=Dimensions([cell_vector.deepcopy(), coordinate_axis()]),
            signal_quantities=SignalQuantities([Dimension(name="cell", units="Å")]),
        ),
        Signal(
            np.ones(3, dtype=bool),
            name="periodic_boundary_condition",
            dimensions=Dimensions([cell_vector.deepcopy()]),
        ),
    ]

    metadata: Dict[str, Any] = {
        "Material": {
            "kind": kind,
            "formula": formula,
            "elements": {element: int(n) for element, n in sorted(counts.items())},
            "n_atoms": n_atoms,
            "n_frames": n_frames,
            "timestep_ps": float(trajectory.timestep or 0.0),
        },
    }
    if source:
        metadata["Database"] = dict(source)
    if build:
        metadata["build"] = dict(build)

    structure = seashell.SignalCollection(
        [seashell.SignalSet(members, name="atoms"), seashell.SignalSet(cell_members, name="cell")],
        name=name,
        metadata=seashell.Metadata(metadata),
    )
    return mark_atomic_structure(structure, validate=validate)



#: Value units an atomic-structure length may carry, and their scale to Å.
_LENGTH_SCALE_TO_ANGSTROM: Dict[str, float] = {
    **dict.fromkeys(("A", "Å", "angstrom", "Angstrom", "ångström"), 1.0),
    **dict.fromkeys(("nm", "nanometer", "nanometers", "nanometre", "nanometres"), 10.0),
}
_VELOCITY_SCALE_TO_ANGSTROM_PER_PS: Dict[str, float] = {"Å/ps": 1.0, "nm/ps": 10.0}


def _value_scale(signal: Any, label: str, scales: Dict[str, float]) -> float:
    """Return the factor from a member's value units into PySlice's units.

    Parameters
    ----------
    signal : Signal
        A member carrying exactly one scalar value quantity.
    label : str
        Member path named in the error message, such as ``"atoms.position"``.
    scales : dict[str, float]
        Accepted unit spellings and their factors.

    Returns
    -------
    float
        Multiplicative factor from the stored values to PySlice's units.

    Raises
    ------
    ValueError
        If the member has no single value unit, or one not in ``scales``.
    """
    quantities = getattr(signal, "signal_quantities", None)
    units = None if quantities is None or len(quantities) != 1 else getattr(quantities[0], "units", None)
    if units not in scales:
        raise ValueError(
            f"{label} value units must be one of {sorted(set(scales))} for PySlice; found {units!r}."
        )
    return scales[units]


def require_known_elements(atom_types: Any) -> None:
    """Refuse element symbols PySlice has no scattering potential for.

    Parameters
    ----------
    atom_types : Sequence[str]
        One element symbol per atom.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If any symbol is not a real element, for example the fictitious
        ``Mk`` of sea-eco's example material Mockite.
    """
    from ..multislice.potentials import get_z_from_element

    unknown = []
    for symbol in dict.fromkeys(str(item) for item in atom_types):
        try:
            get_z_from_element(symbol)
        except ValueError:
            unknown.append(symbol)
    if unknown:
        listed = ", ".join(repr(symbol) for symbol in unknown)
        verb = "is not an element symbol" if len(unknown) == 1 else "are not element symbols"
        mockite = " sea-eco's example material Mockite is fictitious." if "Mk" in unknown else ""
        raise ValueError(
            f"PySlice cannot simulate this structure: {listed} {verb}.{mockite} "
            "Use a structure made of real elements."
        )


def atomic_structure_to_trajectory(structure: Any) -> Any:
    """Read a marked ``atomic-structure`` collection as a PySlice trajectory.

    The reverse of :func:`trajectory_to_atomic_structure`. Lengths are
    converted to Å and velocities to Å/ps from the members' own value units
    (sea-Sculpt writes nanometres); the input is never modified. A static
    structure gives a one-frame trajectory with timestep 0; a ``time``
    context must be calibrated in ps and uniformly spaced. A ``configuration``
    context (frozen phonons) has no time order and gives timestep 0.

    Parameters
    ----------
    structure : SignalCollection
        A collection marked ``signal-containers`` / ``atomic-structure`` v1.

    Returns
    -------
    pyslice.multislice.trajectory.Trajectory
        Positions and cell in Å, velocities in Å/ps, timestep in ps.

    Raises
    ------
    ImportError
        If sea-eco is not installed.
    ValueError
        If the collection is not a valid atomic structure, its axes, units or
        time samples are not what PySlice reads, or it holds an element PySlice
        has no potential for.

    See Also
    --------
    trajectory_to_atomic_structure : The forward resolution.
    pyslice.io.build.orthogonalize_trajectory : Make the cell multislice-ready.
    """
    seashell.require_sea("Reading an atomic structure")
    from ..multislice.trajectory import Trajectory

    if not isinstance(structure, seashell.SignalCollection):
        raise ValueError("PySlice reads an atomic structure from a SignalCollection.")
    seashell.validate_atomic_structure(structure)
    if (
        getattr(structure, "schema_id", None) != "signal-containers"
        or getattr(structure, "schema_profile", None) != "atomic-structure"
        or getattr(structure, "schema_version", None) != 1
    ):
        raise ValueError("The collection is not marked signal-containers atomic-structure version 1.")
    atoms = structure["atoms"]
    position = atoms["position"]
    cell = structure["cell"]["cell"]
    names = position.dimensions.get_names()
    if names not in (
        ["atom", "coordinate"], ["time", "atom", "coordinate"], ["configuration", "atom", "coordinate"],
    ) or cell.dimensions.get_names() != [
        "cell_vector",
        "coordinate",
    ]:
        raise ValueError("Atomic position or cell axes are not (time or configuration,) atom, coordinate and cell_vector, coordinate.")
    positions = np.asarray(position.data, dtype=float)
    if names == ["atom", "coordinate"]:
        positions = positions[np.newaxis, ...]
        timestep = 0.0
    elif names[0] == "configuration":
        timestep = 0.0
    else:
        time_axis = position.dimensions[0]
        times = np.asarray(time_axis.values, dtype=float)
        steps = np.diff(times)
        if time_axis.units != "ps" or times.size != positions.shape[0]:
            raise ValueError("A trajectory's time axis must be calibrated in ps.")
        if steps.size == 0 or not np.all(np.isfinite(steps)) or np.any(steps <= 0) or not np.allclose(steps, steps[0]):
            raise ValueError("A trajectory's time samples must be uniformly spaced.")
        timestep = float(steps[0])
    positions = positions * _value_scale(position, "atoms.position", _LENGTH_SCALE_TO_ANGSTROM)
    velocities = np.zeros_like(positions)
    try:
        velocity = atoms["velocity"]
    except (KeyError, IndexError):
        velocity = None
    if velocity is not None:
        if velocity.dimensions.get_names() != names:
            raise ValueError("atoms.velocity must use the same axes as atoms.position.")
        velocities = np.asarray(velocity.data, dtype=float)
        if names == ["atom", "coordinate"]:
            velocities = velocities[np.newaxis, ...]
        velocities = velocities * _value_scale(velocity, "atoms.velocity", _VELOCITY_SCALE_TO_ANGSTROM_PER_PS)
    atom_types = [str(item) for item in np.asarray(atoms["element"].data).tolist()]
    require_known_elements(atom_types)
    return Trajectory(
        atom_types=np.asarray(atom_types),
        positions=positions,
        velocities=velocities,
        box_matrix=np.asarray(cell.data, dtype=float) * _value_scale(cell, "cell.cell", _LENGTH_SCALE_TO_ANGSTROM),
        timestep=timestep,
    )
