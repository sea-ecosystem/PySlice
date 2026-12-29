# Simulation pipelines and live readings

PySlice's simulations are offered as sea-eco nodes and pipelines so that a
script, a saved pipeline and a graphical program all run the same code, and the
result records how it was made.

```
pipeline_steps.py      one plain function per operation
      ↓ nodes.py       registered as sea-eco nodes
      ↓ pipeline_factories.py   connected into ready-made pipelines
      ↓ step_frontends.py       settings and live plots, declared as data
```

## Why it is split this way

- **One operation per step.** Propagation returns exit waves; each measurement
  is its own step on them. One expensive propagation then serves every output,
  and a new measurement needs no new simulation code.
- **The atoms are a choice, not a mode.** `static`, `frozen phonons` and
  `MD trajectory` all produce the same kind of collection, so propagation does
  not know which it was given. The collection's context axis (`time` or
  `configuration`) is what lets `vibrational_eels` refuse frozen phonons.
- **Velocities travel in the structure.** Equilibration writes them to the
  `atoms` set and production reads them back, so the steps can be separated,
  saved and rerun without starting from cold.
- **A run sent to another computer is checked first.** `missing_requirements` in
  `md/automatic.py` names the force field a step needs and that computer lacks.
  A host finds it by the entry point group `pysea.sea_flow.step_requirements`.
- **A default run needs no MD knowledge.** With `settings="automatic"` the steps
  take their settings from `md/automatic.py`, one function per decision, each
  returning its reason. The reasons are reported and stored in `metadata.build`.
  `"custom"` uses the keywords as given, and is the default of a step called
  from a script; the pipelines default to `"automatic"`.
- **Panels are data.** `step_frontends.py` names settings and plots; it contains
  no interface code, and a host needs no PySlice knowledge to draw them. The
  dynamics panels put `settings` at the top as a switch between two views, Guided
  and Manual.

## Readings and stopping

The loops in `md/molecular_dynamics.py` and `multislice/calculators.py` call
`seashell.report_readings(...)` and check `seashell.stop_requested()`. Without
sea-eco, or with nobody listening, both do nothing, and the result is identical.
The equilibration readings are the values `MDConvergenceChecker` tests, so a
plot and the decision to stop cannot disagree.

A stop is checked between frames or MD steps and keeps complete frames only.

## PRISM

`propagate_multislice(method="prism")` propagates every plane wave inside the
aperture, chosen from the cell size, and reproduces the multislice waves to
rounding error. It does not interpolate, so it saves time only when scan
positions outnumber plane waves.

## Detectors are what a microscope has

A technique is never a detector. The detectors are annular (ADF, BF), segmented, a
camera in reciprocal or real space, and the exit wave. Optics between the sample
and the detector are steps of their own that take exit waves and return exit waves,
so any detector can follow them: `select_in_crossover_plane` is the aperture where
a defocused probe focuses (LACBED), and `waves_in_image_plane` is the lens in front
of the real-space camera. Midgley's method is that camera, focused on the crossover.
A camera's energy resolution is the TACAW step on the same frames.

## The wave's pixel size, and the cameras

`propagate_multislice` works out the wave's pixel size when `sampling_angstrom` is
0. The multislice band limit keeps angles up to a third of the wavelength over the
pixel size, so the largest angle the detectors need (`measured_angles_mrad`,
`cameras`) sets it, with a margin of a fifth. It is never coarser than 0.05 Å, even
for a camera of small angles: at 0.075 Å a probe on a strontium column of SrTiO₃ was
already off by 20 to 50%. Only detectors that are switched on count.

A camera (`_camera` in `pipeline_steps.py`) bins the calculated samples into its
pixels by the area they share, so the total intensity inside it is kept. With a
parallel beam each calculated sample is a spot, and goes whole into one pixel.

## Fast-STEM

`multislice/fast_stem.py` is a separate node, not a `method` of
`propagate_multislice`: it has no exit wave, so nothing can be measured from it
afterwards. The `multislice` pipeline therefore offers it as the other
alternative of the `calculation` choice, beside the full calculation with all its
detectors. `fast_stem()` is the same step alone. It takes only the settings that reach the calculation. The potential
is `Potential` for one atom and the probe is `Probe`, so both engines share
their scattering factors and optics.

The square is taken per atom. Squaring a column's summed potential makes
brightness grow with the square of the thickness: 1,368 times from 4 to 156 Å
of SrTiO₃, where multislice gives 53 and the per-atom sum 42.

## Adding to it

1. Write the function in `pipeline_steps.py` and add it to `simulation_steps()`.
2. Connect it in a factory if it belongs in a ready-made pipeline.
3. Add the settings a user should see to `step_frontends.py`.
4. Test it in `tests/35_simulation_pipelines.py`.

## Provenance and verification

- Source: `pipeline_steps.py`, `md/automatic.py`, `multislice/fast_stem.py`, `nodes.py`, `pipeline_factories.py`,
  `step_frontends.py`, `data/seashell.py`.
- Contracts: sea-eco `pipeline-editor` (PIPE-3 keywords, PIPE-17 choices,
  PIPE-29 frontends, PIPE-31 readings) and `signal-containers` (CONT-6).
- Tests: `tests/35_simulation_pipelines.py`, `tests/36_fast_stem.py`,
  `tests/37_automatic_dynamics.py`, `tests/34_pipeline_nodes.py`.
- Guide: {doc}`../user-guide/simulation-pipelines`.
- Not covered by tests: the ORB and FAIRChem force fields, which need their
  model weights. The tests use Lennard-Jones argon.
