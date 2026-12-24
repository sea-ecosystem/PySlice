"""Fast-STEM: a dark-field image from one projected potential, without propagation.

The whole structure is one slice: the image is each atom's squared projected
potential, blurred by the intensity of the focused probe. It takes seconds where multislice takes hours, and it is
an approximation with limits that :func:`fast_stem_image` states.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

#: Atoms placed together; changes no result, only the memory needed.
_ATOMS_PER_CHUNK = 2048


def _squared_potentials(elements: Sequence[Any], xs: np.ndarray, ys: np.ndarray) -> Dict[Any, np.ndarray]:
    """Return the Fourier transform of one atom's squared projected potential, by element.

    Parameters
    ----------
    elements : Sequence[str or int]
        Element symbols or atomic numbers.
    xs, ys : numpy.ndarray
        The periodic image grid in Å.

    Returns
    -------
    dict[str or int, numpy.ndarray]
        Complex array over the grid for each element, the atom at the origin.
    """
    from ..backend import make_backend, to_numpy
    from .potentials import Potential

    backend = make_backend("cpu")
    transforms = {}
    for element in dict.fromkeys(elements):
        atom = Potential(xs, ys, np.zeros(1), np.zeros((1, 3)), [element], backend=backend)
        atom.build()
        transforms[element] = np.fft.fft2(np.real(to_numpy(atom.array)).reshape(len(xs), len(ys)) ** 2)
    return transforms


def _probe_intensity(xs: np.ndarray, ys: np.ndarray, aperture_mrad: float, voltage_eV: float,
                     defocus_angstrom: float) -> np.ndarray:
    """Return the Fourier transform of the focused probe's intensity.

    Parameters
    ----------
    xs, ys : numpy.ndarray
        The periodic image grid in Å.
    aperture_mrad, voltage_eV, defocus_angstrom : float
        The probe, as in :class:`~pyslice.multislice.multislice.Probe`.

    Returns
    -------
    numpy.ndarray
        Complex array over the grid. The probe is at the origin and its
        intensity sums to 1.
    """
    from ..backend import make_backend, to_numpy
    from .multislice import Probe

    probe = Probe(xs, ys, aperture_mrad, voltage_eV, backend=make_backend("cpu"), probe_positions=[(0.0, 0.0)])
    if defocus_angstrom:
        probe.defocus(defocus_angstrom)
    intensity = np.abs(to_numpy(probe.array).reshape(len(xs), len(ys))) ** 2
    return np.fft.fft2(intensity / intensity.sum())


def fast_stem_image(
    frames: np.ndarray, elements: Sequence[Any], xs: np.ndarray, ys: np.ndarray, aperture_mrad: float,
    voltage_eV: float, defocus_angstrom: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Return the Fast-STEM image averaged over frames.

    Each atom contributes its own squared projected potential, so a column is
    as bright as the sum of its atoms. Squaring the summed potential of a
    column instead would make brightness grow with the square of the number
    of atoms, which full multislice does not show.

    Parameters
    ----------
    frames : numpy.ndarray
        Atom positions in Å, shape (frames, atoms, 3).
    elements : Sequence[str or int]
        Element symbol or atomic number of each atom.
    xs, ys : numpy.ndarray
        The periodic image grid in Å, starting at 0.
    aperture_mrad, voltage_eV : float
        Probe semi-angle in mrad and accelerating voltage in eV.
    defocus_angstrom : float, optional
        Probe defocus in Å, by default 0.

    Returns
    -------
    image : numpy.ndarray
        Real image over (x, y) in arbitrary units.
    done : int
        Frames averaged: fewer than given when the host asked to stop.

    See Also
    --------
    pyslice.pipeline_steps.simulate_fast_stem : The same on sea-eco objects.

    Notes
    -----
    There is no propagation, so no channelling, no change of focus with depth
    and no detector angles. Reports the average image after every frame.
    """
    from ..data import seashell

    potentials = _squared_potentials(elements, xs, ys)
    probe = _probe_intensity(xs, ys, aperture_mrad, voltage_eV, defocus_angstrom)
    phase_x = -2j * np.pi * np.fft.fftfreq(len(xs), xs[1] - xs[0])
    phase_y = -2j * np.pi * np.fft.fftfreq(len(ys), ys[1] - ys[0])
    kinds = np.asarray([str(element) for element in elements])
    total, previous, done = np.zeros((len(xs), len(ys))), None, 0
    for positions in frames:
        spectrum = np.zeros((len(xs), len(ys)), dtype=complex)
        for element, potential in potentials.items():
            chosen = positions[kinds == str(element)]
            for start in range(0, len(chosen), _ATOMS_PER_CHUNK):
                x, y = chosen[start:start + _ATOMS_PER_CHUNK, :2].T
                spectrum += potential * (np.exp(np.outer(phase_x, x)) @ np.exp(np.outer(y, phase_y)))
        total += np.fft.ifft2(spectrum * probe).real
        done += 1
        average = total / done
        values = {"frame": done}
        size = float(np.sqrt(np.mean(average**2)))
        if previous is not None and size > 0:
            values["image_change"] = 100.0 * float(np.sqrt(np.mean((average - previous) ** 2))) / size
        seashell.report_readings(
            values, fraction=done / len(frames), phase="fast_stem", units={"image_change": "%"}, images={"image": average},
        )
        previous = average
        if done < len(frames) and seashell.stop_requested():
            break
    return total / done, done
