# PySlice Agent Notes

PySlice (import `pyslice`) is the pySEA ecosystem's GPU-accelerated
multislice simulation engine: TEM/STEM/4D-STEM imaging and diffraction, plus
vibrational EELS via the TACAW method computed from MD trajectories with
universal ML potentials (ORB/FAIRChem). Simulation outputs subclass sea-eco
`Signal` and export calibrated `.sea` files via `.to_sea()`.

## Collaboration protocol

Two contributors (Ondrej and Eric), each working with Claude. PySlice's wiki
slice (`src/pyslice/dev_ai_wiki/pyslice/`) has no `notes/` folder yet, so contributor
notes for PySlice work live at the ecosystem level:
`sea-ecosystem/src/pySEA/dev_ai_wiki/ecosystem/notes/<ondrej|eric>/`. Follow the
protocol in `sea-ecosystem/CLAUDE.md`: pull → read the other contributor's
LOG → write a TODO note with a meaningful kebab-case branch name →
`[Under Construction]` LOG entry → small commits, push and pull between them.

## Install

```bash
pip install -e .                 # core: ase, numpy, scipy, matplotlib, tqdm, h5py, ovito
pip install -e ".[fast]"         # + torch GPU acceleration
pip install -e ".[md]"           # + orb-models ML potentials (pins Python 3.12)
pip install -e ".[mcp]"          # + MCP server deps (mcp, pydantic)
pip install -e ".[sea]"          # + sea-eco for .to_sea() export
```

Note: **OVITO is not on normal PyPI** (`--find-links https://www.ovito.org/pip/`);
it is only needed for the XYZ/LAMMPS/ASE-traj loading path — CIF loading and
everything downstream work without it. `requires-python >= 3.12` (driven by
the MD stack).

## Pipeline (mental model)

```
Loader → Trajectory → (optional MD: ORBMDCalculator/FAIRChemMDCalculator)
       → MultisliceCalculator.setup(...).run() → WFData
       → {HAADFData, TACAWData} → .to_sea()
```

## Repo map

- `src/pyslice/io/loader.py` — `Loader`: CIF (via ASE), XYZ/LAMMPS/traj (via
  OVITO), in-memory ASE `Atoms`; caches `.npy` siblings next to sources.
- `src/pyslice/io/databases.py` — structure search → CIF retrieval
  (Materials Project, COD, OPTIMADE providers) through sea-eco's
  `pySEA.sea_eco.databases`, reached only via `seashell.sea_databases()`;
  needs `pyslice[sea]`. No client of its own.
- `src/pyslice/io/build.py` — ASE-backed `build_slab` (exactly periodic
  zone-axis slabs, orthogonalized cells, vacuum), `first_bragg_g`,
  `atom_symbols`/`trajectory_to_ase` (canonical str/int normalization).
- `src/pyslice/multislice/trajectory.py` — `Trajectory` (positions,
  velocities, atom_types, box_matrix, timestep in **ps**) + transforms
  (tile, rotate_to, tilt, slice, frozen-phonon displacements).
- `src/pyslice/multislice/calculators.py` — `MultisliceCalculator`
  (setup/run), `SEDCalculator`.
- `src/pyslice/multislice/multislice.py` — `Probe`, `PrismProbe`,
  `Propagate`, aberrations (abTEM Cnm convention).
- `src/pyslice/multislice/fast_stem.py` — Fast-STEM: one-slice approximate
  dark-field image; no detector angles, no exit wave.
- `src/pyslice/multislice/potentials.py` — Kirkland potentials,
  `grid_from_trajectory`.
- `src/pyslice/md/automatic.py` — the MD settings chosen from the atoms (timestep,
  cell width, equilibration limits, frames), each with its reason; used by the
  steps when `settings="automatic"`. Change a rule here, never in a host.
- `src/pyslice/md/molecular_dynamics.py` — ASE MD with ML potentials
  (timestep in **fs**; equilibration → production; no cancel hook).
- `src/pyslice/postprocessing/{wf_data,haadf_data,tacaw_data}.py` — result
  Signals with `.to_sea()`/`.load()`.
- `src/pyslice/nodes.py` — sea-eco pipeline nodes (`simulate_stem_haadf`,
  category `simulation`), registered through the `pysea.sea_eco.pipeline_nodes`
  entry point; built via `seashell.pipeline_node`. Reads structures with
  `atomic_structure_to_trajectory`.
- `src/pyslice/pipeline_steps.py` — the plain functions behind the nodes: relax,
  equilibrate, MD, frozen phonons, frame selection, propagate, and one step per
  measurement. One operation each; they take and return sea-eco objects.
- `src/pyslice/pipeline_factories.py` — the ready-made pipelines
  (`molecular_dynamics`, `multislice`, `vibrational_eels_from_md`).
- `src/pyslice/step_frontends.py` — the settings and live plots a host draws
  for those pipelines (sea-eco PIPE-29 `run-panel`), as data. A new keyword a
  user should set is added here too.
- `src/pyslice/data/seashell.py` — **the only module that imports sea-eco**.
  The resolution layer: real containers or dummy stand-ins, `resolve()`,
  `register_resolver()`, `adopt_signal_state()`.
- `src/pyslice/data/atomic_structure.py` — Trajectory → `atomic-structure`
  profile collection (the registered `Trajectory` resolver).
- `src/pyslice/data/pyslice_serial.py` — `PySliceSerial` HDF5 mixin; gets its
  sea-eco names from `seashell`, never from `pySEA` directly.
- `src/pyslice/backend.py` — numpy/torch backend seam (`make_backend`,
  `PYSLICE_DEVICE`, `PYSLICE_BACKEND=numpy`, `PYSLICE_PRECISION=single|double`).
  Precision defaults to double; `single` is a deliberate opt-in and the
  slice cache is keyed on dtype so the two cannot cross-contaminate.
- `src/pyslice/mcp/{service,server}.py` — MCP surface (`python -m pyslice.mcp`).
- `skills/` — agent skills; `.claude/agents/` — subagents; `tests/` —
  numbered pytest files; `examples/` — runnable technique scripts.
- `docs/` — Sphinx tree: `guides/`, `sea-weeds/` (developer docs),
  `ai_tools/`, `conformance/`, `api_reference.rst`.

## AI tools

- **MCP:** `python -m pyslice.mcp [--workspace DIR]` — `pyslice_*` tools;
  call `pyslice_get_conventions` first. Thin server over
  `pyslice.mcp.service.PySliceService` (mirrors `pySEA.sea_eco.mcp`).
  Prompted simulations go through `pyslice_plan_simulation` (parameter
  table with supplied/derived/default origins + open questions → confirm →
  execute → `pyslice_render_signal` visual → `pyslice_export_sea_file`).
- **Skills:** `skills/pyslice` (umbrella), `multislice-imaging`,
  `tacaw-phonons`, `md-setup`, `simulation-parameter-selection` (the
  parameter physics — single source of truth), `structure-retrieval`
  (database → CIF through sea-eco).
- **Subagents:** `.claude/agents/` — `multislice-parameter-advisor`,
  `simulation-runner`, `structure-builder`, `experiment-matcher`,
  `tacaw-analyst`, plus dev-time `pyslice-integration-reviewer` and
  `sea-data-curator`.

Keep the layering: MCP tools are the hands, skills are the know-how,
subagents are the workers. The parameter physics lives ONCE, in
`skills/simulation-parameter-selection/SKILL.md`, implemented by
`pyslice_suggest_parameters`; reference it, never duplicate it.

## Core rules

- **Units:** Å for lengths, mrad for angles (aperture/detectors), eV for
  voltage, **ps** for trajectory frame spacing, **fs** for the MD
  integration timestep, THz for TACAW frequencies, 1/Å for k-axes.
- **`aperture=0` = parallel beam (TEM); `>0` = convergent STEM probe.**
- **Atom identities:** symbol strings and atomic numbers are supported by
  `to_ase(frame=...)` and `Potential._resolve_z`. OVITO particle-type IDs
  are never assumed to be atomic numbers: resolve embedded element names
  or provide an exact `atom_mapping`.
- **MD/TACAW contracts:** NPT is equilibration-only and needs a positive
  material-specific `bulk_modulus_GPa`; production is fixed-cell NVT/NVE.
  TACAW needs chronological, uniformly spaced frames, not independent
  frozen-phonon samples. Gain/loss folding defaults to `fold=False`, even
  with Bose correction. COM diagnostics/correction require unwrapped
  coordinates; see `docs/user-guide/md-to-tacaw.md` and `tacaw-analysis.md`.
- **Structure edits are Trajectory transforms** (tile/rotate/tilt/crop/
  frozen-phonon), never `setup()` arguments; transforms return new objects.
- **Oriented slabs come from `build_slab`** (exactly periodic; ASE surface
  + orthogonalization); rotate-and-carve leaves non-periodic edges and is
  the fallback only. The multislice grid reads only the box **diagonal**.
- **SEAFile packaging contract:** results as plain calibrated `Signal`s in
  `Simulations` (readable without PySlice); Material (unit cell,
  `Metadata.Database`) and Sample (built structure, `Metadata.build`) in
  `Materials`, Sample's SEAID rooted at the Material's. Link provenance on
  the collection's own datasets — adding deep-copies and re-mints SEAIDs.
- **Materials entries follow sea-eco's `signal-containers` schema**,
  `atomic-structure` profile **v1** — a prescriptive contract, not a
  convention. Read
  `sea-eco/src/pySEA/dev_ai_wiki/sea_eco/schema/signal-containers/intents.md`
  (CONT-6) before touching it, and keep
  `docs/conformance/signal-containers.md` in sync. Shape: a marked
  `SignalCollection` with an `atoms` SignalSet (`position` float
  `(*context, atom, coordinate)`, `element` string `(atom,)`,
  `clamp_boundary_condition` bool `(atom,)`) and a `cell` SignalSet
  (`cell` float `(*context, cell_vector, coordinate)`,
  `periodic_boundary_condition` bool). `coordinate` is categorical x/y/z,
  `cell_vector` is a/b/c, and **value units live on scalar
  `SignalQuantities`, never on the component axes**. Build it through
  `mark_atomic_structure` so it is validated on construction.
- **Every frame is propagated** — frame count = frozen-phonon configs or MD
  snapshots.
- **Blocking compute:** `MultisliceCalculator.run()` and MD `run()` block
  with tqdm and have no cancel hook; native/GPU code can hard-crash the
  process. Run them behind a subprocess/job boundary in host applications.
  They end early, keeping the frames done, only when the host answers
  sea-eco's stop check (PIPE-31), tested between frames or MD steps.
- **Results ARE sea-eco objects; resolution is implicit.** With sea-eco
  importable, `WFData`/`HAADFData`/`TACAWData` are first-class `Signal`s
  (name, `Provenance`, `Analysis`, dimension signature — via
  `adopt_signal_state` in each constructor; simulation SEA IDs, `SS1`/`SSS`/`SSC`,
  through `seashell.simulated` where a result is made) and `Trajectory.sea` resolves to
  an `atomic-structure` `SignalCollection`. Never write a conversion step;
  call `seashell.resolve(obj)` or add a `register_resolver` entry.
- **`data/seashell.py` is the ONLY sea-eco import site** (rayTEM's
  `seashells.py` pattern). Everything else imports names from it, so PySlice
  imports and simulates unchanged when sea-eco is absent — `tests/32` enforces
  this with a source scan.
- **Keep the `.sea` bridge stable:** `pyslice_serial.py` and the
  `_sea_config` dicts define the on-disk format; verify against *current*
  sea-eco (`Dimensions(..., det_dimensions=...)`) and round-trip test any
  change.
- **Caches:** wavefunctions under `psi_data/<backend>_<hash>/`, loader
  arrays as `.npy` siblings of the source file. Redirect to scratch dirs in
  managed environments.
- **Backend seam:** get array ops from `pyslice.backend.make_backend()`;
  never import torch directly in simulation code.

## Testing

```bash
python -m pytest -q tests/test_*.py tests/04_adf_calculator.py tests/18_cache_output_api.py tests/25_review_regressions.py tests/27_mcp_service.py tests/28_databases.py tests/29_slab_builder.py tests/30_plan_simulation.py tests/31_sea_file_export.py tests/32_seashell_resolution.py tests/34_pipeline_nodes.py tests/35_simulation_pipelines.py tests/36_fast_stem.py tests/37_automatic_dynamics.py tests/38_simulation_identity.py tests/39_step_requirements.py
```

The numbered regression files must be named explicitly for pytest discovery.
Some other numbered files are standalone simulations requiring datasets, not
unit tests; do not collect them indiscriminately. In the listed suites, `tests/27_mcp_service.py` and `tests/28_databases.py` run
CPU-only with sea-eco's HTTP seam stubbed (`tests/28` skips without sea-eco;
set `PYSLICE_DB_LIVE_TESTS=1` for the live COD round-trip). `tests/30_plan_simulation.py` encodes the reference prompted-
simulation requests (40 nm [110] diamond 4D-STEM with 10 nm slices;
graphene dispersion to ±2g) as planning tests — extend it when adding
intake rules. `tests/16_sea_eco_integration.py` is stale (imports names
`pyslice.data` no longer exports); the live bridge coverage is in
`tests/27_mcp_service.py` and `tests/31_sea_file_export.py`.

## Documentation

```bash
python -m pip install -r docs/requirements.txt
PYSLICE_DOCS_OFFLINE=1 python -m sphinx -b html -W docs docs/_build/html
```

Five sections in this order: Guides, Example Notebooks, AI Tools, Into the
SEA-weeds, API Reference. The API Reference is `autodoc` over `src/pyslice`
with the heavy optional deps in `autodoc_mock_imports`, so **building the HTML
*is* the API regeneration** — there is no stub step and no committed generated
`.rst`. Run it before calling any documentation task done.

`PYSLICE_DOCS_OFFLINE=1` drops the intersphinx mappings; without it `-W` fails
on unreachable inventories, which no `suppress_warnings` subtype silences.
Build output lands in `docs/_build/` and is gitignored — never commit it.

Every substantive `sea-weeds/` feature page carries a **Provenance and
verification** subsection linking source entry points, schemas, tests, guides,
and AI-tool artifacts. `sea-weeds/resolution_layer.md` is the reference page
for the seashell pattern; keep it in sync with `data/seashell.py`.

## Reuse existing code before writing new code

This rule binds every agent and every person working in this repository,
whichever user's session it is. The canonical text is "Coding behavior" in
sea-ecosystem's `src/pySEA/dev_ai_wiki/ecosystem/agent-common.md`.

Before adding a function, class, node or pipeline, search for one that already
does the step: this repo's dev wiki lookups (`method-index.json`,
`symbol-index.json`) where it has them, this package's source searched by what
the step does (not only by the name you would give it), and the package that
owns the science (sea-eco for processing, sea-pearl for instrument steps,
rayTEM for optics, PySlice for simulation). Call, extend or compose what
exists. To adapt a node, pipeline or workflow a package supplies, load it,
edit it, and save it to the project or the user catalog, never over the
supplied file. It is still the same pipeline: the save gives it a new version
SEA ID (sea-eco pipeline-editor PIPE-4), so run provenance shows exactly which
version ran and where it is stored. Change a package's own code only when the
task is to fix or extend that package, with a test, and never write a
parallel version beside the existing one. Reuse never overrides this repo's dependency
boundaries: where this package may not import a sibling, reuse within its own
code.

State in the PR description what you searched for, what you reused, and why
anything new was needed.

## Style rules

- NumPy docstring style for all new Python callables (public, private,
  dunder, properties). Documentation quality is part of code correctness.
- Prefer explicit type annotations; `Literal` over `str` for fixed value
  sets; `Sequence` over concrete containers in signatures.
- No new dataclasses (existing `Trajectory` predates the rule; do not copy
  the pattern into new code or other repos).
- Errors must be actionable: name the fix, the env var, or the install
  command.
- Prefer additive changes; `.sea` files and the packed cache formats are
  compatibility surfaces.

## Ecosystem context

For the full picture of sibling repos and connections, read
`sea-ecosystem/src/pySEA/dev_ai_wiki/ecosystem/CLAUDE.md`. PySlice outputs feed
sea-eco Signals (`.to_sea()`), the planned PoseiTEM Simulation capability,
and PoseidonWeb workspaces. Its ecosystem wiki slice is
`src/pyslice/dev_ai_wiki/pyslice/` (namespace `pyslice`, like sea-sculptor's own
namespace): `index.md`, then `method-index.json` for symbol lookup. Refresh it
with `pysea-refresh-wiki`, which finds the slice by its `meta.json`.

## Agent file policy

`CLAUDE.md` is canonical; keep `AGENTS.md` a byte-identical copy
(`cp CLAUDE.md AGENTS.md`). Never edit `AGENTS.md` directly.

<!-- REPO-MAP-START — regenerated by pysea-refresh-wiki; do not edit this block -->
## Repo map

- `src/pyslice/__init__.py` — Intentional top-level imports for PySlice.
- `src/pyslice/backend.py`
- `src/pyslice/data/ALSONOTsignal.py` — Signal class and related data structures for PySlice.
- `src/pyslice/data/atomic_structure.py` — Resolve PySlice trajectories into SEA ``atomic-structure`` collections.
- `src/pyslice/data/NO__init__.py` — Data structures for PySlice signal handling.
- `src/pyslice/data/NOTsignal.py` — Signal class and related data structures for PySlice.
- `src/pyslice/data/pyslice_serial.py` — PySliceSerial mixin for HDF5/SEA serialization of PySlice data classes.
- `src/pyslice/data/seashell.py` — The sea-eco resolution layer — PySlice's only sea-eco coupling point.
- `src/pyslice/io/build.py` — Build crystallographically exact, multislice-ready slabs with ASE.
- `src/pyslice/io/databases.py` — Search crystal-structure databases and retrieve CIF files for PySlice.
- `src/pyslice/io/loader.py` — Load structures and trajectories into PySlice ``Trajectory`` objects.
- `src/pyslice/mcp/__init__.py` — MCP tools for driving PySlice simulations from LLM clients.
- `src/pyslice/mcp/__main__.py` — Command-line entry point for the PySlice MCP server.
- `src/pyslice/mcp/server.py` — MCP server implementation for PySlice.
- `src/pyslice/mcp/service.py` — Service layer for the PySlice MCP server.
- `src/pyslice/md/__init__.py` — Molecular dynamics module for PySlice.
- `src/pyslice/md/automatic.py` — Choose molecular-dynamics settings from the atoms, for people who are not MD experts.
- `src/pyslice/md/molecular_dynamics.py` — Molecular dynamics module for PySlice package.
- `src/pyslice/multislice/calculators.py`
- `src/pyslice/multislice/fast_stem.py` — Fast-STEM: a dark-field image from one projected potential, without propagation.
- `src/pyslice/multislice/multislice.py` — multislice.py — Probe generation and multislice wave propagation.
- `src/pyslice/multislice/potentials.py`
- `src/pyslice/multislice/sed.py` — Spectral Energy Density: phonon dispersions.
- `src/pyslice/multislice/trajectory.py` — Core trajectory data structure for molecular dynamics data.
- `src/pyslice/nodes.py` — PySlice's sea-eco pipeline nodes: a simulation as an ordinary pipeline step.
- `src/pyslice/pipeline_factories.py` — Ready-made simulation pipelines, for sea-eco's pipeline catalog.
- `src/pyslice/pipeline_steps.py` — The steps of a PySlice simulation, one function each, for pipelines and scripts.
- `src/pyslice/postprocessing/haadf_data.py` — HAADF (High Angle Annular Dark Field) data structure.
- `src/pyslice/postprocessing/tacaw_data.py` — Core data structure for TACAW EELS calculations.
- `src/pyslice/postprocessing/testtools.py` — Small regression-test utilities used by numbered example scripts.
- `src/pyslice/postprocessing/wf_data.py` — Wave function data structure.
- `src/pyslice/step_frontends.py` — The simulation panels PySlice asks a host to draw, declared as data.

<!-- REPO-MAP-END -->
