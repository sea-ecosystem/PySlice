# Simulation pipelines

With sea-eco installed (`pip install "pyslice[sea]"`), PySlice's simulations
are sea-eco pipelines. You run them from Python, or from any program that shows
sea-eco's catalog, such as Poseidon. Each starts from a marked
`atomic-structure` collection: `trajectory.sea`, or a structure saved in a
`.sea` file.

| Pipeline | What it does |
|---|---|
| `molecular_dynamics` | repeat a small cell → relax → equilibrate → production; returns a trajectory |
| `multislice` | choose the atoms → propagate once → measure what you ask for |
| `fast_stem` | choose the atoms → an approximate dark-field image in seconds |
| `vibrational_eels_from_md` | both of the above in one run, ending in a spectrum |

## Record a trajectory

```python
from pyslice.pipeline_factories import molecular_dynamics

trajectory = molecular_dynamics().execute(
    {"structure": structure},
    parameters={"temperature_K": 300, "purpose": "images", "thoroughness": "standard"},
)
```

You say what only you know; PySlice chooses the rest from the atoms:

| You give | Values |
|---|---|
| `temperature_K` | the sample's temperature |
| `purpose` | `images` or `vibrational EELS` |
| `thoroughness` | `quick`, `standard` or `careful` |

| PySlice chooses | From |
|---|---|
| Force field and device | what is installed; a graphics card when there is one |
| How often to repeat the cell | at least 10 to 30 Å wide; never across vacuum |
| Timestep | the lightest atom: 0.5 fs with hydrogen, 1 fs, or 2 fs when all are heavy; half above 1000 K |
| When equilibration ends | how much a cell of this many atoms fluctuates |
| Frames and spacing for images | 10, 20 or 40 snapshots, 500 fs apart |
| Frames and spacing for vibrational EELS | the highest frequency the lightest atom can have, and a resolution of 1, 0.5 or 0.25 THz |

Each choice is reported as the step starts and kept with its reason in the
trajectory's `metadata.build`. They are starting points, not proof of
convergence: check that a more careful run gives the same answer. The repeated
cell is also thicker along the beam, so build a sample of the thickness you want
first.

To set everything yourself, use `"settings": "custom"` (a panel's **For theory**
view; **For microscopy** is `"automatic"`). A step's own settings
are its `default_kwargs`, and are ignored while `settings` is `"automatic"`:

```python
pipeline = molecular_dynamics()
pipeline["run_molecular_dynamics"].default_kwargs.update(steps=10_000, save_every=10)
trajectory = pipeline.execute(
    {"structure": structure},
    parameters={"settings": "custom", "force_field": "orb-v3-direct-inf-omat", "temperature_K": 300, "timestep_fs": 1.0},
)
```

To leave a step out, add `"repeat_cell": False`, `"relax": False`,
`"equilibrate": False` or `"production": False` to the inputs. Production continues from the velocities equilibration ended with.
`lennard-jones` is for trying things out, not for real materials.

## Image it

```python
from pyslice.pipeline_factories import multislice

pipeline = multislice()
pipeline["propagate_multislice"].default_kwargs.update(scan_field_of_view_angstrom=10.0, scan_pixels=16, scan_pixels_y=16)
image, diffraction = pipeline.execute({
    "structure": trajectory,
    "atoms": "MD trajectory",       # or "static", "frozen phonons"
    "diffraction_4dstem": True,     # the ADF image is on unless you switch it off
})
```

| `atoms` | Use it for | Frames |
|---|---|---|
| `static` | a quick look; no thermal scattering | 1 |
| `frozen phonons` | thermal diffuse scattering | independent random displacements |
| `MD trajectory` | correlated motion, vibrational EELS | the saved MD frames, in order |

Choose the beam with the shared parameter `beam`, for example
`pipeline.parameters = {**pipeline.parameters, "beam": "tem"}`:

| `beam` | Beam | Detectors to switch on |
|---|---|---|
| `stem` | a focused, scanned probe | `adf`, `bf`, `segmented`, `camera`, `image_camera`, `exit_wave` |
| `tem` | one parallel beam; scan and probe settings are ignored | `camera`, `image_camera`, `exit_wave` |

The scan is set on `propagate_multislice`:

| Keyword | Meaning |
|---|---|
| `scan_field_of_view_angstrom` | width of the scan, centered in the cell; 0 scans the whole cell |
| `scan_pixels`, `scan_pixels_y` | probe positions along x and y; with a field of view, pixels are square and the height follows |
| `scan_rotation_deg` | turns the scan about its center |

The detectors are those of a microscope:

| Switch | Detector | Its settings |
|---|---|---|
| `adf`, `bf` | annular, over a range of angles | `adf_inner_mrad`, `adf_outer_mrad`, `bf_inner_mrad`, `bf_outer_mrad` |
| `segmented` | an annular detector cut in equal segments, for example for DPC | `segmented_inner_mrad`, `segmented_outer_mrad`; `segments`, `rings` and `rotation_deg` on the node |
| `camera` | a camera in reciprocal space: diffraction, one pattern for each probe position | `camera_pixels`, `camera_pixel_mrad` |
| `image_camera` | a camera in real space: the image plane | `image_camera_pixels`, `image_camera_pixel_angstrom` |
| `exit_wave` | none: the complex wave itself | |

A camera in reciprocal space covers angles up to half its width: 64 pixels of 2 mrad
reach 64 mrad. In real space it covers its whole width: 256 pixels of 0.1 Å are
25.6 Å. With 0 pixels a camera keeps the calculated samples.

Either camera can resolve energy. Set the choice `camera_energy` or
`image_camera_energy` to `"resolved"`. This is vibrational EELS (TACAW), so it needs
MD frames.

`sampling_angstrom` is the pixel size of the calculated wave, not of the scan. At
0, the default here, it is worked out from the largest angle any switched-on
detector needs, and is never coarser than 0.05 Å.

All detectors are measured from one propagation. `adf` and `bf` are on unless you
switch them off. Energy resolution needs evenly spaced MD frames in time order and
refuses frozen phonons. It returns the intensity against frequency and scattering
vector or position, for each probe position when there is more than one, and the
spectrum summed over the camera.

The probe can be calculated two ways, with `propagate_multislice`'s `method`:
`multislice` or `prism`. PRISM gives the same answer. It is faster when the scan
has more positions than the aperture has plane waves, and it accepts no defocus
yet.

The lens in front of `image_camera` is the step `waves_in_image_plane`
(`defocus_angstrom`, `spherical_aberration_mm`, `objective_aperture_mrad`, where 0
is no aperture). The source is fully coherent.

The exit waves are kept in memory. For an ADF image over a large scan use
`simulate_stem_haadf` instead (see [STEM and 4D-STEM](stem-and-4dstem.md)).

## LACBED and Midgley's method

Both use a convergent probe focused below the sample (a negative defocus), so
each direction of the beam crosses a different part of the sample.

| Technique | Optics | Detector |
|---|---|---|
| LACBED | `selected_area_aperture`: a small aperture where the probe focuses passes one beam alone, so discs wider than the Bragg angle do not overlap | `camera` |
| Midgley | the real-space camera's lens is focused on the plane where the probe focuses. Beams scattered by the sample arrive at separate points there, so position reads as scattering angle, with very fine angular resolution | `image_camera`, with `image_camera_energy` `"resolved"` for the energy against angle (MD frames only) |

```python
pipeline = multislice()
pipeline.parameters = {**pipeline.parameters, "aperture_mrad": 10.0, "defocus_angstrom": -1000.0}
pipeline["propagate_multislice"].default_kwargs.update(scan_pixels=1, scan_pixels_y=1)
pattern = pipeline.execute({"structure": structure, "widen_cell": True, "adf": False, "bf": False, "image_camera": True})
```

The LACBED aperture passes the direct beam. To pass a Bragg beam, set
`beam_angle_x_mrad` and `beam_angle_y_mrad` on `selected_area_aperture` to that
beam's scattering angle, twice its Bragg angle.

A defocused probe is wide: about twice the convergence angle times the defocus.
`widen_cell` repeats the cell sideways until it is at least
`smallest_width_angstrom` wide, so the probe does not overlap its neighbours.

The simulation is of the specimen and the plane it is focused on. Lens
aberrations between the two are not included.

## A quick image with Fast-STEM

```python
from pyslice.pipeline_factories import fast_stem

image = fast_stem().execute({"structure": structure, "atoms": "frozen phonons"})
```

Fast-STEM treats the whole sample as one slice and blurs each atom's squared
projected potential with the focused probe. It is also a choice inside
`multislice`, as `"calculation": "Fast-STEM"`, which then gives this image and no
detector. Use it to see where the columns
are; use `multislice` when brightness matters. There are no detector angles, no
channelling and no diffraction.

Compared with multislice at 200 kV, 30 mrad and a detector of 80 to 160 mrad:

| Sample | Pattern (correlation) | Brightness |
|---|---|---|
| SrTiO₃ [001], 4 to 156 Å | 0.98 to 0.99 | Ti-O relative to Sr is 6 to 37 % off; growth over this range is 42 times instead of 53 |
| MoS₂, 1 layer | 0.99 | S₂ relative to Mo is a third too bright |
| MoS₂, 2 to 8 layers | 0.99 | columns within 10 %; growth from 1 to 8 layers is 8 times instead of 10 |

## Watch it run, and stop it

Every step reports numbers while it works. `record_readings` collects them:

```python
from pySEA.sea_eco.pipeline import record_readings

with record_readings() as readings:
    image = multislice().execute({"structure": structure, "atoms": "frozen phonons"})
traces = readings.to_signals()
```

| Step | Reported |
|---|---|
| relax | largest force, energy |
| equilibrate | temperature, energy per atom, and the spreads the convergence test uses |
| production | temperature, energy, frames saved |
| propagate, Fast-STEM | the dark-field image averaged so far, and how much the last frame changed it |

The last one tells you when you have enough frozen phonons: stop adding frames
once the change is below what you care about. A host can also ask a run to
stop; the steps then return the frames finished so far.
