# Simulation pipelines

With sea-eco installed (`pip install "pyslice[sea]"`), PySlice's simulations
are sea-eco pipelines. You run them from Python, or from any program that shows
sea-eco's catalog, such as Poseidon. Each starts from a marked
`atomic-structure` collection: `trajectory.sea`, or a structure saved in a
`.sea` file.

| Pipeline | What it does |
|---|---|
| `molecular_dynamics` | relax → equilibrate → production; returns a trajectory |
| `multislice` | choose the atoms → propagate once → measure what you ask for |
| `vibrational_eels_from_md` | both of the above in one run, ending in a spectrum |

## Record a trajectory

```python
from pyslice.pipeline_factories import molecular_dynamics

pipeline = molecular_dynamics()
pipeline["run_molecular_dynamics"].default_kwargs.update(steps=10_000, save_every=10)
trajectory = pipeline.execute(
    {"structure": structure},
    parameters={"force_field": "orb-v3-direct-inf-omat", "temperature_K": 300, "timestep_fs": 1.0},
)
```

The force field, temperature and timestep are shared by all three steps.
A step's own settings are its `default_kwargs`. To leave a step out, add
`"relax": False`, `"equilibrate": False` or `"production": False` to the inputs.
Production continues from the velocities equilibration ended with.
`lennard-jones` is for trying things out, not for real materials.

## Image it

```python
from pyslice.pipeline_factories import multislice

pipeline = multislice()
pipeline["propagate_multislice"].default_kwargs.update(scan_pixels=16)
image, diffraction = pipeline.execute({
    "structure": trajectory,
    "atoms": "MD trajectory",       # or "static", "frozen phonons"
    "diffraction_4dstem": True,     # HAADF is on unless you switch it off
})
```

| `atoms` | Use it for | Frames |
|---|---|---|
| `static` | a quick look; no thermal scattering | 1 |
| `frozen phonons` | thermal diffuse scattering | independent random displacements |
| `MD trajectory` | correlated motion, vibrational EELS | the saved MD frames, in order |

Switch each output on or off: `haadf`, `diffraction_4dstem`, `exit_wave`,
`vibrational_eels`. All are measured from one propagation. Vibrational EELS
needs evenly spaced MD frames in time order and refuses frozen phonons.

`method="prism"` on `propagate_multislice` gives the same answer as
`"multislice"`. It is faster when the scan has more positions than the aperture
has plane waves, and it accepts no defocus yet.

The exit waves are kept in memory. For HAADF over a large scan use
`simulate_stem_haadf` instead (see [STEM and 4D-STEM](stem-and-4dstem.md)).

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
| propagate | the dark-field image averaged so far, and how much the last frame changed it |

The last one tells you when you have enough frozen phonons: stop adding frames
once the change is below what you care about. A host can also ask a run to
stop; the steps then return the frames finished so far.
