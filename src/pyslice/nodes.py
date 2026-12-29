"""PySlice's sea-eco pipeline nodes: a simulation as an ordinary pipeline step.

Registered under sea-eco's ``pysea.sea_eco.pipeline_nodes`` entry-point
group (``pyproject.toml``), so the pipeline editor, Poseidon's Campaign and
scripts find them in the ``simulation`` category like any other node. Built
through :func:`pyslice.data.seashell.pipeline_node`, so this module imports no
sea-eco name directly and :func:`catalog_nodes` returns nothing when sea-eco
is absent.

``simulate_stem_haadf`` runs a whole HAADF simulation without keeping any wave.
The other nodes are the steps of :mod:`pyslice.pipeline_steps`, which
:mod:`pyslice.pipeline_factories` connects into pipelines.

``simulate_stem_haadf`` reads a structure the way the rest of the ecosystem stores one, a
marked ``atomic-structure`` collection (sea-eco ``signal-containers``), and
returns the calibrated HAADF Signal :class:`MultisliceCalculator` produces.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

from . import pipeline_steps
from .data import seashell


#: Probes propagated together. Chunking changes no result; it bounds the memory
#: a large scan needs, which otherwise holds every probe's wave at once.
_PROBES_PER_CHUNK = 256


def simulate_stem_haadf(
    structure: Any,
    voltage_eV: float = 200_000.0,
    aperture_mrad: float = 30.0,
    defocus_angstrom: float = 0.0,
    slice_thickness_angstrom: float = 2.0,
    sampling_angstrom: float = 0.05,
    scan_pixels: int = 16,
    adf_inner_mrad: float = 60.0,
    adf_outer_mrad: float = 150.0,
    probe_window_angstrom: float = 0.0,
) -> Any:
    """Simulate a STEM HAADF image of an atomic structure by multislice.

    The structure is read as a PySlice trajectory (lengths in Å), expanded to
    an axis-aligned periodic supercell when its cell is not orthogonal, and
    scanned on a ``scan_pixels`` square grid covering the whole cell. Every
    frame is propagated, so a time-context structure averages its frames
    (frozen phonons or MD snapshots).

    Parameters
    ----------
    structure : SignalCollection
        A marked ``atomic-structure`` collection.
    voltage_eV : float, optional
        Accelerating voltage in eV, by default 200 kV.
    aperture_mrad : float, optional
        Probe-forming semi-angle in mrad, by default 30. ``0`` is a parallel
        (TEM) beam.
    defocus_angstrom : float, optional
        Probe defocus in Å, by default 0.
    slice_thickness_angstrom : float, optional
        Multislice slice thickness in Å, by default 2.
    sampling_angstrom : float, optional
        Real-space sampling of the wave in Å, by default 0.05. The finer the
        sampling, the larger the scattering angles the wave holds; the
        detector must lie inside them.
    scan_pixels : int, optional
        Probe positions per scan axis, by default 16.
    adf_inner_mrad : float, optional
        Inner angle of the annular detector in mrad, by default 60.
    adf_outer_mrad : float, optional
        Outer angle of the annular detector in mrad, by default 150.
    probe_window_angstrom : float, optional
        Side of the square window each probe is propagated in, in Å. ``0``
        (the default) propagates every probe over the whole cell. A window of
        a few probe diameters (20 Å at 30 mrad and 200 kV) gives the same
        HAADF image for a thin crystal at a fraction of the cost, because the
        cost of a probe grows with the area it is propagated over.

    Returns
    -------
    Signal
        The HAADF image named ``haadf``: a plain, calibrated sea-eco Signal
        over the scan (x, y in Å), with the simulation's parameters in its
        metadata. Plain, so a pipeline can record it and any reader can load
        it without PySlice.

    Raises
    ------
    ImportError
        If sea-eco is not installed.
    ValueError
        If the structure is not a valid atomic structure, holds an element
        PySlice has no potential for, or the detector or scan settings are
        out of range.

    See Also
    --------
    pyslice.data.atomic_structure.atomic_structure_to_trajectory : Reads the input.
    pyslice.io.build.orthogonalize_trajectory : Makes the cell multislice-ready.
    pyslice.multislice.calculators.MultisliceCalculator : The simulation.

    Notes
    -----
    The run blocks until done. It reports readings and can be asked to stop
    between frames, but not within one; a host runs it behind a worker process
    (CLAUDE.md, "Blocking compute").
    """
    from .data.atomic_structure import atomic_structure_to_trajectory
    from .io.build import centered_scan_grid, orthogonalize_trajectory
    from .multislice.calculators import MultisliceCalculator

    if not 0 <= adf_inner_mrad < adf_outer_mrad:
        raise ValueError("The detector's outer angle must exceed its inner angle, and both be non-negative.")
    if aperture_mrad < 0 or slice_thickness_angstrom <= 0 or sampling_angstrom <= 0 or voltage_eV <= 0:
        raise ValueError(
            "aperture_mrad must be non-negative; voltage, slice thickness and sampling must be positive."
        )
    if probe_window_angstrom < 0:
        raise ValueError("probe_window_angstrom must be 0 (whole cell) or a positive window side in Å.")
    trajectory, transformed = orthogonalize_trajectory(atomic_structure_to_trajectory(structure))
    probe_xs, probe_ys = centered_scan_grid(trajectory.box_matrix, scan_pixels)
    with tempfile.TemporaryDirectory(prefix="pyslice-node-") as scratch:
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
            save_path=Path(scratch),
            cleanup_temp_files=True,
            return_layers=None,  # HAADF only: never hold every probe's exit wave
            cache_wavefunctions=False,
            cache_potentials=False,
            ADF=(float(adf_inner_mrad), float(adf_outer_mrad)),
            min_dk=1.0 / float(probe_window_angstrom) if probe_window_angstrom > 0 else 0,
            loop_probes=_PROBES_PER_CHUNK,
        )
        _wave, haadf = calculator.run()
    if probe_window_angstrom > 0:
        haadf.metadata.Simulation.probe_window_angstrom = float(probe_window_angstrom)
    if transformed:
        haadf.metadata.Simulation.input_cell_transform = "minimal periodic orthogonal supercell"
    return seashell.simulated(seashell.Signal(
        data=np.asarray(haadf.data),
        name="haadf",
        dimensions=haadf.dimensions,
        signal_quantities=getattr(haadf, "signal_quantities", None),
        signal_type=getattr(haadf, "signal_type", None),
        metadata=haadf.metadata,
    ))


def catalog_nodes() -> Dict[str, Any]:
    """Return PySlice's pipeline nodes, by name, for sea-eco's registry.

    The target of PySlice's ``pysea.sea_eco.pipeline_nodes`` entry point
    (pipeline-editor PIPE-19): sea-eco calls it and lists what it returns.

    Returns
    -------
    dict[str, PipelineNode]
        PySlice's nodes, or an empty mapping when sea-eco is not installed.

    Examples
    --------
    >>> "propagate_multislice" in catalog_nodes()  # doctest: +SKIP
    True
    """
    if not seashell.sea_available:
        return {}
    nodes = {
        "simulate_stem_haadf": seashell.pipeline_node(
            simulate_stem_haadf,
            name="simulate_stem_haadf",
            category="simulation",
            method_name="stem_haadf",
            unwrap_signal_inputs=False,
            consume_collections=True,
            origin="pyslice",
            short_description="Simulate a STEM HAADF image of an atomic structure by multislice (PySlice).",
            long_description=(
                "Reads a marked atomic-structure collection, makes its cell axis-aligned and periodic, scans a "
                "square probe grid over the whole cell and propagates every frame by multislice. Returns the "
                "calibrated HAADF image in Å with the simulation parameters in its metadata."
            ),
            use_cases=[
                "Predict what a structure looks like in HAADF STEM before or beside an acquisition.",
                "Compare a candidate structure with a measured HAADF image at the same probe and detector.",
            ],
            use_cases_avoid=[
                "Vibrational EELS: use PySlice's TACAW chain on an MD trajectory instead.",
            ],
        ),
    }
    # Each step's function carries its name; what the catalog says of it is beside it.
    for name, options in pipeline_steps.simulation_steps().items():
        nodes[name] = seashell.pipeline_node(
            getattr(pipeline_steps, name),
            name=name,
            category="simulation",
            method_name=name,
            unwrap_signal_inputs=False,
            consume_collections=True,
            origin="pyslice",
            **options,
        )
    return nodes
