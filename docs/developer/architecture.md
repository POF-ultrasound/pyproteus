# Architecture

## Packages

<div class="wide" markdown>
![Four layers of packages: run (cli, jobs, estimate), simulate (flow, acoustic, reconstruction), model (geometry, medium, transducer, transmit, microbubble, io), base (config, numerics, data, backends)](../assets/figures/packages-light.svg#only-light)
![Four layers of packages: run (cli, jobs, estimate), simulate (flow, acoustic, reconstruction), model (geometry, medium, transducer, transmit, microbubble, io), base (config, numerics, data, backends)](../assets/figures/packages-dark.svg#only-dark)
</div>

Libraries each package needs:

<div class="wide" markdown>
![Table of dots: which pyproteus package imports numpy, scipy, h5py, pydantic, typer, k-wave-python, pooch, cupy, meshio, psutil and threadpoolctl](../assets/figures/libraries-light.svg#only-light)
![Table of dots: which pyproteus package imports numpy, scipy, h5py, pydantic, typer, k-wave-python, pooch, cupy, meshio, psutil and threadpoolctl](../assets/figures/libraries-dark.svg#only-dark)
</div>

```text
src/pyproteus/
  numerics/        MATLAB-semantics helpers, clean-room ODE solvers, tracers, random streams, thread pool
  config/          settings models (7 groups), defaults, derived settings, TOML/JSON/.mat I/O, compat switch
  data/            constants shipped with PROTEUS, converted once from .mat (MANIFEST.json)
  transducer/      catalogue, model files, element geometry, delays, impulse responses
  transmit/        voltage and pressure pulses
  medium/          tissue and liquid properties, medium maps, point voxelisation
  geometry/        STL reading, placement, voxelisation (BSD-licensed port)
  flow/            flow readers, placement, boundary, PROTEUS streamlines, general-flow trajectories
  microbubble/     gas and shell properties, size distributions, Rayleigh–Plesset model and solver
  acoustic/        grid, sources, sensors, homogeneous propagation, RF, simulators, main_RF, main_pressure_field
  reconstruction/  delay-and-sum
  backends/        kwave.py: the adapter over k-wave-python
  io/              ground truth, RF files, frozen reference data
  jobs/            run folder, job plan, local executor, merge
  estimate.py      memory and time estimate
  cli/             the `pyproteus` command (Typer)
```

Modules follow the MATLAB PROTEUS folders (`acoustic-module` → `acoustic`, `microbubble-simulator` →
`microbubble`, `streamline-module` → `flow`, `delay-and-sum` → `reconstruction`, `GUIfunctions` → the property
functions and `config.defaults`), and functions keep the MATLAB names in snake_case, so a port can be read next to
its original. The general-flow engine, the job runner, the estimate and the CLI are Python-first designs with no
MATLAB counterpart.

## Data flow

1. **Settings**: `config.Settings` (pydantic models with MATLAB field names) → `config.update_derived_settings`.
2. **Ground truth**: `flow` → `io.GroundTruth` → `ground_truth.h5`. The acoustic side reads only this contract.
3. **Run preparation** (`acoustic.main.prepare_rf_run`): grid (`acoustic.define_grid`), medium
   (`medium.define_medium`), transducer integration points, transmit preprocessing, sources and sensors, the first
   k-Wave run of each pulse type (`backends.kwave`), kept as a recording on disk (`acoustic.recording`).
4. **Frames** (`acoustic.main.simulate_frame`): bubble stage (`acoustic.compute_bubble_mass_source` →
   `microbubble`), `hybrid_simulator` or `full_simulator`, `compute_RF_data` → `io.frames.RFWriter` → `rf.h5`.
5. **Images**: `reconstruction` reads `rf.h5` (or part files, a run folder, MATLAB frames).

`jobs.run` runs step 3 once in the parent process (cached in the run folder's `cache/`) and step 4 for frame ranges
in worker processes, each writing a part file that `jobs.merge` joins (D-28, D-40).

## k-Wave adapter

`backends.kwave` is the only module that talks to k-wave-python (pinned to 0.6.2). It maps PROTEUS's
column-major source and sensor rows to k-wave-python's order, applies k-Wave's source scaling for the C++ binary,
runs the `cpp` backend (C++ OpenMP or CUDA binary) or the `python` backend in process, and works around
upstream issues until they are released ([PARITY.md → k-Wave backend](../PARITY.md#k-wave-backend)).

## The compat switch

`config.compat` holds the per-feature options (`OPTIONS`: name → MATLAB value, native value) and resolves them:
an explicit argument, else `compat=` / `Settings.compat`, else the innermost `compat_mode` block (a
`ContextVar`, per thread and context), else the process default. Code that starts threads or processes resolves
its options first and passes them on. A new parity-only choice gets an `OPTIONS` entry, a `QUIRKS.md` or
`PARITY.md` entry tagged "drop in 1.1", and a row in the [MATLAB-compat build](../matlab-compat/index.md) page;
`tests/unit/test_docs_compat.py` checks that both build pages name every option.

## Licences

pyproteus is MIT, like PROTEUS. `geometry` ports the BSD-3-Clause mesh voxelisation toolbox (notice in
`LICENSES/`). MathWorks toolbox code and k-Wave's MATLAB source (LGPL) are never translated; the ODE solvers and
interpolants are written from published methods and documentation (D-5).
