# Command line

`pip install pyproteus` installs the `pyproteus` command (also `python -m pyproteus`). Every command has `--help`; errors print `error: ...` and exit with 1 (`PYPROTEUS_DEBUG=1` adds the traceback).

```
pyproteus settings new settings.toml          # commented defaults
pyproteus settings validate settings.toml
pyproteus streamlines settings.toml --geometries-path ~/geometries --out ground_truth.h5
pyproteus estimate settings.toml --ground-truth ground_truth.h5
pyproteus run settings.toml --ground-truth ground_truth.h5 --out my_run
```

## Settings files

TOML is the file you edit: one table per settings group (`[Transducer]`, `[Geometry.Domain]`, ...), MATLAB field names as keys, numbers are doubles, `true`/`false` logicals, `inf`/`nan` allowed. A matrix is a list of rows (`[[1.0, 2.0]]` is 1×2, `[[1.0], [2.0]]` is 2×1); a flat `[1, 2, 3]` is read as a row. An absent field is a field that does not exist (MATLAB `isfield`). Derived values (simulation domain, sampling rate, grid size, delays) are filled in by `run`, `estimate` and `settings validate`; leave them out. JSON (`.json`, `format = "pyproteus-settings"`) holds the same content for programs and converts to and from TOML without loss (the field order inside a table is leaves first, then sub-tables, in TOML).

| Command | What it does |
|---|---|
| `settings new [PATH] [--geometry NAME] [--force]` | write the MainGUI defaults with short comments |
| `settings show PATH [--group G] [--format toml\|json] [--derived]` | print a file, one group, or with the derived fields |
| `settings validate PATH` | load, derive, build the run configuration, print the grid |

In Python: `pyproteus.config.load_settings_toml`, `save_settings_toml`, `settings_from_toml`, `settings_to_toml`.

## `streamlines`

`pyproteus streamlines SETTINGS --out ground_truth.h5 [--seed N]` tracks `Microbubble.Number` bubbles through the flow for the frames and pulses of `Acquisition` and writes the ground truth (HDF5, D-38).

- **PROTEUS geometry** (default): the folder `<geometries-path>/<Geometry.Folder>` (`vtu.mat`, `inlet.mat`, `GeometryProperties.mat`; fetch with `tools/fetch_geometries.py --vtu`). `--geometries-path` or `PYPROTEUS_GEOMETRIES_PATH`. `--integrator ode23|ode23_batch|cell_crossing|rk4_cfl` (default `cell_crossing`).
- **General flow**: `--flow FILE` (VTU, XDMF, Gmsh, OpenFOAM, SimVascular folder; repeat for a time series, needs `pip install pyproteus[flow]`). The mesh is placed like the vessel STL (`Geometry.STLunit`, `Rotation`, `BoundingBox.Center`, `Center`); `--length-scale` overrides the unit. `--velocity`, `--pressure` name the fields; `--inlets/--outlets/--walls` give boundary tags; `--periodic/--period`; `--warmup SECONDS`.

## `estimate`

`pyproteus estimate SETTINGS [--ground-truth FILE] [--workers N] [--no-time]`.

**Memory** per worker, from the settings: the k-Wave grid with PML (108 B/point + 20 MB, single precision; on the GPU for solver `3DG`), temporary k-Wave files, medium arrays, sensor masks and weights, the first-run sensor data (pulses × sensor voxels × time steps), the bubble stage and the RF. With `--ground-truth` the bubble count and sensor voxels are exact, otherwise an upper bound from `Microbubble.Number`. The constants were measured on this code (`tools/m5/measure_kwave_memory.py`; `tests/unit/test_estimate.py` compares the estimate with the measured peak of the k-Wave binary and of a whole tiny run). The output also says how many workers fit in this machine's RAM.

**Time** from a calibration run on this machine (a few seconds): k-Wave on the real grid for 4 and 12 steps (the slope is the time per step), and the bubble stage at a few synthetic bubble counts, extrapolated to the real step count, pulses, frames and bubbles. For the full simulation only the first k-Wave runs are timed. PROTEUS's fitted time model is not ported (D-40). The calibration runs the k-Wave binary: on macOS point `PYPROTEUS_KWAVE_BINARY` at the D-10 wrapper (`tools/tracer_bullet/bin/kspaceFirstOrder-OMP`) if the bundled binary cannot find its libraries. See B-281/B-282 for what the figures do not cover.

## `run`

`pyproteus run SETTINGS [--ground-truth FILE] [--out RUN_DIR] [--mode rf|pressure-field] [--workers N] [--devices 0,1] [--no-resume]`

Writes one run folder (D-40): `settings.toml` (resolved copy), `ground_truth.h5`, the RF files and the log. `--ground-truth` defaults to `RUN_DIR/ground_truth.h5`; `--out` to `./<settings name>_run`. Finished jobs are skipped on a restart unless `--no-resume`. `--workers` and `--devices` (one worker per listed GPU) are handed to `pyproteus.jobs.run`; until the job executor is installed `run` simulates in one process with `main_RF`.

`--geometries-path` (as above) tells the simulation where the vessel STL is.

## `import-matlab`

`pyproteus import-matlab SETTINGS.mat [--ground-truth MATLAB_FOLDER] --out DIR [--force]` converts MATLAB PROTEUS files: the settings `.mat` becomes `DIR/settings.toml`, a folder with `FlowSimulationParameters.mat` and `Frame_<m>.mat` becomes `DIR/ground_truth.h5` (the bubble number must be constant). Existing files are not overwritten without `--force`. This is the only place `.mat` files are read by the CLI.
