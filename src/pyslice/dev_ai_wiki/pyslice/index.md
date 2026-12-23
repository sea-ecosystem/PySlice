# pyslice (PySlice)

**GPU-accelerated multislice simulation for the pySEA ecosystem:
TEM / STEM / 4D-STEM imaging and diffraction, and vibrational EELS by the
TACAW method from MD trajectories with universal ML potentials.**

Distribution `PySlice`, import `pyslice` (its own namespace, not `pySEA`).
Results subclass sea-eco `Signal` and export calibrated `.sea` files.
This slice is the agent lookup layer; the rules are in the repo `CLAUDE.md`
and the developer pages in `docs/sea-weeds/`.

---

## Mental model

```text
Loader -> Trajectory -> (optional MD: ORBMDCalculator / FAIRChemMDCalculator)
       -> MultisliceCalculator.setup(...).run() -> WFData
       -> {HAADFData, TACAWData} -> .to_sea()
```

## Authoritative modules

| Module | Responsibility |
| --- | --- |
| `io/loader.py` | `Loader`: CIF (ASE), XYZ / LAMMPS / traj (OVITO), in-memory ASE `Atoms` |
| `io/build.py` | `build_slab`: exactly periodic zone-axis slabs; atom-symbol normalization |
| `io/databases.py` | Structure search and CIF retrieval through sea-eco's database clients |
| `multislice/trajectory.py` | `Trajectory` and its transforms (tile, rotate, tilt, slice, frozen phonons) |
| `multislice/calculators.py` | `MultisliceCalculator` (setup / run), `SEDCalculator` |
| `multislice/multislice.py` | `Probe`, `PrismProbe`, `Propagate`, aberrations (abTEM Cnm convention) |
| `multislice/potentials.py` | Kirkland potentials, `grid_from_trajectory` |
| `md/molecular_dynamics.py` | ASE MD with ML potentials (timestep in fs) |
| `postprocessing/wf_data.py`, `haadf_data.py`, `tacaw_data.py` | Result Signals with `.to_sea()` / `.load()` |
| `data/seashell.py` | **The only sea-eco import site**: real containers or stand-ins, `resolve()` |
| `data/atomic_structure.py` | Trajectory -> sea-eco `atomic-structure` collection |
| `data/pyslice_serial.py` | HDF5 / SEA serialization mixin |
| `backend.py` | numpy / torch backend seam (`PYSLICE_DEVICE`, `PYSLICE_PRECISION`) |
| `pipeline_steps.py`, `nodes.py` | Simulation steps as functions, and as sea-eco nodes |
| `pipeline_factories.py` | `molecular_dynamics`, `multislice`, `vibrational_eels_from_md` pipelines |
| `step_frontends.py` | `run-panel` declarations (sea-eco PIPE-29): settings and live plots |
| `mcp/service.py`, `mcp/server.py` | The `pyslice_*` MCP tools (`python -m pyslice.mcp`) |

## Non-negotiable behavior

- Units: Å, mrad, eV; trajectory frame spacing in ps, MD timestep in fs; THz
  for TACAW frequencies.
- `aperture=0` is a parallel beam (TEM); `> 0` is a convergent STEM probe.
- Only `data/seashell.py` imports sea-eco (`tests/32` scans for it).
- Array ops come from `backend.make_backend()`; never import torch directly.
- `Materials` entries follow sea-eco's `signal-containers` schema,
  `atomic-structure` profile v1 (conformance: `docs/conformance/signal-containers.md`).

## Navigation

1. Search `method-index.json` by `class` + `method` -> `wiki_path`, `wiki_lineno`.
2. Read `wiki_path` at that line.

Refresh after code changes: `pysea-refresh-wiki` (finds this slice by its
`meta.json`).
