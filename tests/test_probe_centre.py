"""A probe sits where it is asked to, on even and odd grids."""
import numpy as np
import pytest

from pyslice.backend import to_numpy
from pyslice.multislice.multislice import Probe


@pytest.mark.parametrize("nx, ny", [(120, 120), (121, 121), (120, 121), (121, 120)])
@pytest.mark.parametrize("position", [(3.0, 3.5), (1.5, 2.2)])
@pytest.mark.parametrize("options", [{}, {"cropping": 60}])
def test_probe_is_centred_on_its_position(nx, ny, position, options):
    xs, ys = np.linspace(0, 6, nx, endpoint=False), np.linspace(0, 7, ny, endpoint=False)
    probe = Probe(xs, ys, 30.0, 2e5, probe_positions=[position], **options)
    intensity = np.abs(to_numpy(probe._array)[0, 0]) ** 2
    offsets = probe.offsets[0] if options else (0, 0)
    for axis, (values, offset, wanted) in enumerate(zip((xs, ys), offsets, position)):
        profile = intensity.sum(1 - axis)
        step = values[1] - values[0]
        length = step * len(profile)
        angle = 2 * np.pi * np.arange(len(profile)) / len(profile)
        centre = offset * step + np.angle((profile * np.exp(1j * angle)).sum()) / (2 * np.pi) * length
        miss = (centre - wanted + length / 2) % length - length / 2
        assert abs(miss) < 0.02 * step
