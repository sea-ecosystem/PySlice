"""Build crystallographically exact, multislice-ready slabs with ASE.

Carving a rotated structure out of a box (``Trajectory.rotate_to`` +
``slice_positions``) leaves non-periodic edges, which show up as artifacts
under the periodic boundary conditions of a multislice run. This module uses
ASE — already a core PySlice dependency — to build **exactly periodic**
oriented slabs instead: ``ase.build.surface`` stacks the requested plane
along the beam axis, an integer-supercell search orthogonalizes the in-plane
cell when the surface cell is oblique (e.g. hexagonal), and the result is
returned as a diagonal-box :class:`~pyslice.multislice.trajectory.Trajectory`
plus a build record suitable for ``Metadata.build`` provenance.
"""
from __future__ import annotations

import math
from itertools import product
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

_ORTHO_TOL = 1e-5


def atom_symbols(trajectory: Any) -> list:
    """Return element symbols for a trajectory's atom types.

    Normalizes the ``atom_types`` str/int gotcha: string types pass through,
    integer types are treated as atomic numbers.

    Parameters
    ----------
    trajectory : pyslice.multislice.trajectory.Trajectory
        Trajectory whose ``atom_types`` to normalize.

    Returns
    -------
    list[str]
        Element symbols, one per atom.

    Raises
    ------
    ValueError
        If an integer type is not a valid atomic number (1-118); the message
        names the ``atom_mapping`` fix.

    See Also
    --------
    pyslice.io.loader.Loader : Accepts ``atom_mapping`` at load time.

    Examples
    --------
    >>> atom_symbols(trajectory)  # doctest: +SKIP
    ['C', 'C']
    """
    from ..multislice.potentials import _ELEMENTS

    symbols = []
    for atom_type in trajectory.atom_types:
        if isinstance(atom_type, (str, np.str_)):
            symbols.append(str(atom_type))
        else:
            z = int(atom_type)
            if not 1 <= z <= len(_ELEMENTS):
                raise ValueError(
                    f"atom type {z} is not a valid atomic number; pass atom_mapping when loading LAMMPS files."
                )
            symbols.append(_ELEMENTS[z - 1])
    return symbols


def trajectory_to_ase(trajectory: Any, frame: int = 0):
    """Convert one trajectory frame to ASE atoms with element-symbol types.

    Parameters
    ----------
    trajectory : pyslice.multislice.trajectory.Trajectory
        Source trajectory.
    frame : int, optional
        Frame index to convert, by default 0.

    Returns
    -------
    ase.Atoms
        The selected frame with periodic boundary conditions and velocities
        converted from Angstroms per picosecond to ASE internal units.

    Raises
    ------
    ValueError
        If atom types cannot be resolved to element symbols.

    See Also
    --------
    atom_symbols : The type normalization used here.
    """
    from ase import Atoms
    from ase import units as ase_units

    atoms = Atoms(
        atom_symbols(trajectory),
        positions=trajectory.positions[frame],
        cell=trajectory.box_matrix,
        pbc=True,
    )
    atoms.set_velocities(trajectory.velocities[frame] / (1000 * ase_units.fs))
    return atoms


def orthogonal_supercell_matrix(cell: np.ndarray, max_index: int = 6) -> np.ndarray:
    """Find an integer in-plane supercell matrix that orthogonalizes a cell.

    Searches small integer combinations ``v1 = m1*a + m2*b`` and
    ``v2 = n1*a + n2*b`` of the first two lattice vectors for a mutually
    orthogonal, right-handed pair of minimal area, leaving the third vector
    untouched. Hexagonal cells (graphene, hBN, wurtzite basal plane) resolve
    to the standard orthorhombic supercell.

    Parameters
    ----------
    cell : numpy.ndarray
        3x3 cell matrix, lattice vectors in rows; the third vector must be
        out of plane.
    max_index : int, optional
        Largest absolute integer coefficient searched, by default 6.

    Returns
    -------
    numpy.ndarray
        3x3 integer matrix ``P`` such that ``P @ cell`` has orthogonal
        in-plane vectors (identity when the cell is already orthogonal).

    Raises
    ------
    ValueError
        If no orthogonal combination exists within ``max_index``; the message
        suggests raising the bound or using the carve fallback.

    See Also
    --------
    build_slab : Uses this to make surface cells multislice-compatible.

    Notes
    -----
    Orthogonality is exact only when the lattice admits it (rational
    vector-angle relations); a bigger ``max_index`` widens the search but
    grows the supercell.
    """
    a, b = np.asarray(cell)[0], np.asarray(cell)[1]
    if abs(np.dot(a, b)) <= _ORTHO_TOL * np.linalg.norm(a) * np.linalg.norm(b):
        return np.eye(3, dtype=int)

    best: Optional[Tuple[float, Tuple[int, int, int, int]]] = None
    indices = range(-max_index, max_index + 1)
    for m1, m2, n1, n2 in product(indices, repeat=4):
        det = m1 * n2 - m2 * n1
        if det <= 0:  # right-handed, non-degenerate
            continue
        v1 = m1 * a + m2 * b
        v2 = n1 * a + n2 * b
        n1v, n2v = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1v == 0 or n2v == 0:
            continue
        if abs(np.dot(v1, v2)) > _ORTHO_TOL * n1v * n2v:
            continue
        area = float(n1v * n2v)
        if best is None or area < best[0] - 1e-9:
            best = (area, (m1, m2, n1, n2))
    if best is None:
        raise ValueError(
            f"No orthogonal in-plane supercell found with |indices| <= {max_index}. "
            "Raise max_index, or fall back to rotate_to + slice_positions (carved, non-periodic edges)."
        )
    m1, m2, n1, n2 = best[1]
    return np.array([[m1, m2, 0], [n1, n2, 0], [0, 0, 1]], dtype=int)


def _rotate_in_plane(atoms) -> None:
    """Rotate cell and positions about z so the first lattice vector lies on +x.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure whose first two cell vectors lie in the xy-plane; modified
        in place.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the in-plane vectors do not end up on the Cartesian axes (the
        cell was not orthogonal).
    """
    cell = np.array(atoms.get_cell())
    angle = math.atan2(cell[0, 1], cell[0, 0])
    c, s = math.cos(-angle), math.sin(-angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    atoms.set_positions(atoms.get_positions() @ rot.T)
    atoms.set_cell(cell @ rot.T)
    cell = np.array(atoms.get_cell())
    scale = max(1.0, float(np.abs(cell).max()))
    if abs(cell[0, 1]) > _ORTHO_TOL * scale or abs(cell[1, 0]) > _ORTHO_TOL * scale or cell[1, 1] <= 0:
        raise ValueError("In-plane cell vectors are not orthogonal after rotation; orthogonalize first.")


def build_slab(
    structure: Any,
    indices: Sequence[int] = (0, 0, 1),
    thickness_A: Optional[float] = None,
    layers: Optional[int] = None,
    min_lateral_A: Optional[float] = None,
    repeats: Optional[Sequence[int]] = None,
    vacuum_A: float = 0.0,
    max_index: int = 6,
    timestep: Optional[float] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Build an exactly periodic, beam-oriented slab as a Trajectory.

    Stacks the ``indices`` plane of the input crystal along the beam (z)
    axis with ``ase.build.surface(..., periodic=True)``, orthogonalizes the
    in-plane cell when needed, squares it up on the Cartesian axes, applies
    lateral repeats and optional vacuum, and converts the result to a
    single-frame :class:`~pyslice.multislice.trajectory.Trajectory` with a
    diagonal box — the form the multislice grid requires.

    Parameters
    ----------
    structure : Trajectory | ase.Atoms
        Bulk unit cell to build from (frame 0 is used for trajectories).
    indices : Sequence[int], optional
        Miller indices of the plane stacked along the beam, by default
        (0, 0, 1). For cubic crystals this equals the [hkl] zone axis; for
        2D sheets keep (0, 0, 1) and ``layers=1``.
    thickness_A : float | None, optional
        Target slab thickness in Å; converted to whole layers (rounded up).
    layers : int | None, optional
        Explicit repeat-unit count along the beam; overrides ``thickness_A``.
        Defaults to 1 when neither is given.
    min_lateral_A : float | None, optional
        Minimum lateral extent in Å; converted to whole-cell repeats per
        axis (rounded up).
    repeats : Sequence[int] | None, optional
        Explicit lateral repeats ``(nx, ny)``; overrides ``min_lateral_A``.
    vacuum_A : float, optional
        Vacuum added along the beam, split evenly above and below, by
        default 0.
    max_index : int, optional
        Search bound for the orthogonalizing supercell, by default 6.
    timestep : float | None, optional
        Timestep stored on the returned trajectory (picoseconds).

    Returns
    -------
    tuple[Trajectory, dict]
        The slab trajectory (single frame, diagonal box) and a build record
        (method, indices, layers, layer height, orthogonalization matrix,
        repeats, vacuum, final box, atom count) for ``Metadata.build``.

    Raises
    ------
    ValueError
        If neither the surface cell nor any small integer supercell is
        orthogonal, or inputs are inconsistent.
    ImportError
        If ASE is not installed (a core dependency).

    See Also
    --------
    orthogonal_supercell_matrix : The in-plane orthogonalization search.
    pyslice.multislice.trajectory.Trajectory.rotate_to : Carve fallback for
        orientations without a periodic orthogonal cell.

    Notes
    -----
    ASE's ``surface`` treats ``indices`` as the *surface plane* (hkl); its
    normal becomes the beam axis. For cubic crystals the (hkl) normal and
    the [hkl] direction coincide, matching the "view down [hkl]" reading.

    Examples
    --------
    >>> slab, record = build_slab(diamond, (1, 1, 0), thickness_A=400,
    ...                           min_lateral_A=20)  # doctest: +SKIP
    >>> record["layers"], slab.n_atoms  # doctest: +SKIP
    (225, ...)
    """
    from ase import Atoms
    from ase.build import make_supercell, surface

    from .loader import Loader

    if isinstance(structure, Atoms):
        bulk_atoms = structure
    else:
        bulk_atoms = trajectory_to_ase(structure)

    indices = tuple(int(i) for i in indices)
    if len(indices) != 3 or not any(indices):
        raise ValueError(f"indices must be three Miller indices with at least one non-zero, got {indices}")

    # One-layer probe fixes the repeat-unit height along the beam.
    probe = surface(bulk_atoms, indices, layers=1, periodic=True)
    layer_height = float(np.array(probe.get_cell())[2, 2])
    if layers is None:
        layers = max(1, math.ceil(thickness_A / layer_height)) if thickness_A else 1
    slab = surface(bulk_atoms, indices, layers=int(layers), periodic=True)

    supercell = orthogonal_supercell_matrix(np.array(slab.get_cell()), max_index=max_index)
    if not np.array_equal(supercell, np.eye(3, dtype=int)):
        slab = make_supercell(slab, supercell)
    _rotate_in_plane(slab)
    slab.wrap(eps=1e-7)

    cell = np.array(slab.get_cell())
    lateral = np.array([cell[0, 0], cell[1, 1]])
    if repeats is None:
        if min_lateral_A:
            repeats = tuple(max(1, math.ceil(min_lateral_A / extent)) for extent in lateral)
        else:
            repeats = (1, 1)
    repeats = (int(repeats[0]), int(repeats[1]))
    if repeats != (1, 1):
        slab = slab.repeat((repeats[0], repeats[1], 1))

    if vacuum_A:
        cell = np.array(slab.get_cell())
        cell[2, 2] += float(vacuum_A)
        slab.set_cell(cell, scale_atoms=False)
        slab.positions[:, 2] += float(vacuum_A) / 2.0

    # The multislice grid reads only the box diagonal — enforce it exactly.
    cell = np.array(slab.get_cell())
    diag = np.diag(np.diag(cell))
    if not np.allclose(cell, diag, atol=_ORTHO_TOL * max(1.0, float(np.abs(cell).max()))):
        raise ValueError(f"Slab cell is not diagonal after orthogonalization:\n{cell}")
    slab.set_cell(diag, scale_atoms=False)

    trajectory = Loader(atoms=slab, timestep=timestep).load()
    record: Dict[str, Any] = {
        "method": "ase.build.surface + orthogonal supercell",
        "indices": list(indices),
        "layers": int(layers),
        "layer_height_A": round(layer_height, 6),
        "thickness_A": round(layer_height * int(layers), 4),
        "orthogonal_supercell": supercell.tolist(),
        "lateral_repeats": list(repeats),
        "vacuum_A": float(vacuum_A),
        "box_A": [round(float(v), 4) for v in np.diag(diag)],
        "n_atoms": int(trajectory.n_atoms),
    }
    return trajectory, record


def reciprocal_cell(box_matrix: np.ndarray) -> np.ndarray:
    """Return the reciprocal lattice of a cell in cycles/Å (no 2π).

    Rows ``b_i`` satisfy ``a_i · b_j = δ_ij``, matching the ``fftfreq``
    convention PySlice uses for its k-axes.

    Parameters
    ----------
    box_matrix : numpy.ndarray
        3x3 cell matrix, lattice vectors in rows (Å).

    Returns
    -------
    numpy.ndarray
        3x3 reciprocal matrix, rows in 1/Å.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the cell is singular.

    See Also
    --------
    first_bragg_g : Smallest in-plane reciprocal vector magnitude.
    """
    return np.linalg.inv(np.asarray(box_matrix, dtype=float)).T


def first_bragg_g(box_matrix: np.ndarray, max_index: int = 3, in_plane: bool = True) -> float:
    """Return the magnitude of the smallest non-zero reciprocal vector.

    This is the spatial frequency of the first Bragg reflection (1/d for the
    widest lattice spacing), the reference for probe-step and k-range rules.
    Pass a *unit-cell* box, not a tiled supercell (tiling shrinks g
    artificially). Extinction rules are ignored, which can only make the
    result smaller — conservative for sampling rules.

    Parameters
    ----------
    box_matrix : numpy.ndarray
        3x3 unit-cell matrix, lattice vectors in rows (Å).
    max_index : int, optional
        Miller-index search bound, by default 3.
    in_plane : bool, optional
        Restrict the search to in-plane reflections (l = 0), by default
        True — the beam axis of an oriented slab (often vacuum-padded) does
        not contribute Bragg peaks to the recorded pattern.

    Returns
    -------
    float
        Magnitude of the first reflection's reciprocal vector in 1/Å
        (cycles/Å, no 2π).

    Raises
    ------
    numpy.linalg.LinAlgError
        If the cell is singular.

    See Also
    --------
    reciprocal_cell : The underlying reciprocal lattice.

    Examples
    --------
    >>> import numpy as np
    >>> round(1.0 / first_bragg_g(np.diag([3.567, 3.567, 3.567])), 3)
    3.567
    """
    recip = reciprocal_cell(box_matrix)
    best = math.inf
    rng = range(-max_index, max_index + 1)
    l_rng = (0,) if in_plane else rng
    for h, k, l in product(rng, rng, l_rng):
        if h == 0 and k == 0 and l == 0:
            continue
        g = float(np.linalg.norm(np.array([h, k, l]) @ recip))
        best = min(best, g)
    return best


def orthogonalize_trajectory(trajectory: Any) -> Tuple[Any, bool]:
    """Return an axis-aligned periodic copy of a trajectory for multislice.

    The multislice grid reads only the box diagonal, so a non-orthogonal
    crystallographic cell is expanded to the minimal integer in-plane
    supercell (:func:`orthogonal_supercell_matrix`) and rotated so its first
    vector lies on +x. Every frame gets the same transform and atom order;
    the input is never modified.

    Parameters
    ----------
    trajectory : pyslice.multislice.trajectory.Trajectory
        Structure or trajectory in Å.

    Returns
    -------
    tuple[Trajectory, bool]
        The axis-aligned trajectory, and whether it had to be transformed
        (``False`` returns the input itself).

    Raises
    ------
    ValueError
        If no axis-aligned periodic supercell can be formed, the trajectory
        has no frames, or the atom order changes between frames.

    See Also
    --------
    orthogonal_supercell_matrix : The in-plane supercell search.
    build_slab : Builds orthogonal slabs from the start.
    """
    from ase import Atoms
    from ase.build import make_supercell

    from ..multislice.trajectory import Trajectory

    cell = np.asarray(trajectory.box_matrix, dtype=float)
    scale = max(1.0, float(np.abs(cell).max()))
    if np.allclose(cell, np.diag(np.diag(cell)), atol=1e-8 * scale):
        return trajectory, False
    transform = orthogonal_supercell_matrix(cell)
    transformed = transform @ cell
    angle = -float(np.arctan2(transformed[0, 1], transformed[0, 0]))
    rotation = np.asarray(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    rotated = transformed @ rotation.T
    diagonal = np.diag(np.diag(rotated))
    if np.any(np.diag(diagonal) <= 0.0) or not np.allclose(rotated, diagonal, atol=1e-8 * scale):
        raise ValueError("No axis-aligned periodic supercell could be formed from this cell.")
    positions, velocities, atom_types = [], [], None
    for index in range(int(trajectory.n_frames)):
        frame = Atoms(
            symbols=[str(item) for item in np.asarray(trajectory.atom_types).tolist()],
            positions=np.asarray(trajectory.positions[index], dtype=float),
            cell=cell,
            pbc=True,
        )
        frame.set_velocities(np.asarray(trajectory.velocities[index], dtype=float))
        expanded = make_supercell(frame, transform)
        positions.append(np.mod(np.asarray(expanded.positions, dtype=float) @ rotation.T, np.diag(diagonal)))
        velocities.append(np.asarray(expanded.get_velocities(), dtype=float) @ rotation.T)
        symbols = np.asarray(expanded.get_chemical_symbols())
        if atom_types is None:
            atom_types = symbols
        elif not np.array_equal(atom_types, symbols):
            raise ValueError("The supercell's atom order changed between frames.")
    if atom_types is None:
        raise ValueError("The trajectory has no frames.")
    return (
        Trajectory(
            atom_types=atom_types,
            positions=np.asarray(positions),
            velocities=np.asarray(velocities),
            box_matrix=diagonal,
            timestep=float(trajectory.timestep),
        ),
        True,
    )


def centered_scan_grid(box_matrix: np.ndarray, scan_pixels: int) -> Tuple[list, list]:
    """Return probe x and y positions for a square scan of the whole cell.

    Each axis has ``scan_pixels`` positions a half step in from the cell
    edge, so the periodic boundary is not sampled twice.

    Parameters
    ----------
    box_matrix : numpy.ndarray
        3x3 cell in Å; its first two diagonal lengths are scanned.
    scan_pixels : int
        Probe positions per axis, at least 1.

    Returns
    -------
    tuple[list[float], list[float]]
        ``probe_xs`` and ``probe_ys`` for :meth:`MultisliceCalculator.setup`.

    Raises
    ------
    ValueError
        If ``scan_pixels`` is below 1, or an in-plane cell length is not a
        positive finite number.

    Examples
    --------
    >>> centered_scan_grid(np.diag([4.0, 2.0, 3.0]), 2)
    ([1.0, 3.0], [0.5, 1.5])
    """
    if int(scan_pixels) < 1:
        raise ValueError("scan_pixels must be at least 1.")
    lengths = np.linalg.norm(np.asarray(box_matrix, dtype=float), axis=1)[:2]
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("The cell's in-plane lengths must be positive and finite to scan it.")
    n = int(scan_pixels)
    return tuple(  # type: ignore[return-value]
        (np.linspace(0.0, length, n, endpoint=False) + length / (2 * n)).tolist() for length in lengths
    )


def field_of_view_scan(
    box_matrix: np.ndarray, field_of_view_x: float, pixels_x: int, pixels_y: int,
) -> Tuple[list, list]:
    """Return probe x and y positions of a scan with square pixels, centred in the cell.

    A microscope's scan: the field of view along x and the two pixel counts are
    given, and the field of view along y follows from square pixels. Each
    position is the middle of its pixel.

    Parameters
    ----------
    box_matrix : numpy.ndarray
        3x3 cell in Å; the scan is centred on its first two diagonal lengths.
    field_of_view_x : float
        Width of the scan in Å. It may pass the cell, which repeats.
    pixels_x, pixels_y : int
        Probe positions along each axis, at least 1.

    Returns
    -------
    tuple[list[float], list[float]]
        x and y coordinates in Å, ready for
        :meth:`MultisliceCalculator.setup`.

    Raises
    ------
    ValueError
        If the field of view is not positive, or a pixel count is below 1.

    See Also
    --------
    centered_scan_grid : The whole cell, for an image that repeats.

    Examples
    --------
    >>> field_of_view_scan(np.diag([10.0, 10.0, 3.0]), 4.0, 2, 1)
    ([4.0, 6.0], [5.0])
    """
    if not np.isfinite(field_of_view_x) or field_of_view_x <= 0:
        raise ValueError("The field of view must be a positive number of Å.")
    if min(int(pixels_x), int(pixels_y)) < 1:
        raise ValueError("A scan needs at least 1 pixel along each axis.")
    pixel = float(field_of_view_x) / int(pixels_x)
    return tuple(  # type: ignore[return-value]
        (float(box_matrix[axis][axis]) / 2 + pixel * (np.arange(int(count)) - (int(count) - 1) / 2)).tolist()
        for axis, count in enumerate((pixels_x, pixels_y))
    )


def rotated_scan(xs: Sequence[float], ys: Sequence[float], rotation_deg: float) -> np.ndarray:
    """Return a scan's positions turned about its own centre.

    Parameters
    ----------
    xs, ys : Sequence[float]
        Coordinates along each scan axis in Å.
    rotation_deg : float
        Angle in degrees, counter-clockwise from x to y.

    Returns
    -------
    numpy.ndarray
        ``(x, y)`` of every position in Å, x fastest, as PySlice orders a scan.

    Examples
    --------
    >>> rotated_scan([0.0, 2.0], [1.0], 90.0).round(6).tolist()
    [[1.0, 0.0], [1.0, 2.0]]
    """
    grid = np.array([(x, y) for y in ys for x in xs], dtype=float)
    if not rotation_deg:
        return grid
    centre = np.array([np.mean(xs), np.mean(ys)])
    cosine, sine = np.cos(np.deg2rad(rotation_deg)), np.sin(np.deg2rad(rotation_deg))
    return (grid - centre) @ np.array([[cosine, sine], [-sine, cosine]]) + centre
