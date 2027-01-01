# Command line

`pyproteus` simulates contrast-enhanced ultrasound (PROTEUS) from the command line: write a settings file,
track the microbubbles through the flow (ground truth), simulate the RF data, and keep everything in one
resumable run folder. Every command has `--help`; errors print `error: ...` and exit with 1
(`PYPROTEUS_DEBUG=1` adds the traceback).

## Install

```bash
git clone https://github.com/POF-ultrasound/pyproteus.git && cd pyproteus
conda env create -f environment.yml          # Python 3.12, NumPy, SciPy, h5py, meshio, k-wave-python 0.6.2, ...
conda activate pyproteus
pip install -e .                             # installs the `pyproteus` command (also `python -m pyproteus`)
pip install cupy-cuda12x                     # NVIDIA GPU only (Linux, Windows)
```

Needs Python 3.11 to 3.13. CPU runs work on Linux, Windows and macOS (Apple Silicon: CPU); CUDA on Linux and
Windows. The flow-mesh readers (`streamlines --flow`) need `meshio` (`pip install pyproteus[flow]`).

k-Wave runs through k-wave-python's prebuilt C++ binary, fetched on first use. If it does not start:
macOS needs `sh tools/tracer_bullet/setup_libs.sh` (or `brew install fftw hdf5 zlib libomp`) and
`PYPROTEUS_KWAVE_BINARY=tools/tracer_bullet/bin/kspaceFirstOrder-OMP`; Ubuntu-incompatible Linux needs
`sh tools/m3/setup_linux_libs.sh` and `PYPROTEUS_KWAVE_BINARY=tools/m3/bin` (B-188, needs glibc 2.35+; the
CUDA binary a driver 580+). Check the whole install, including workers, resume and the GPU, with

```bash
python tools/validate_install.py            # about 2 minutes; report in pyproteus_validation_<host>/
```

(see `docs/dev/hardware-validation.md`).

## Quick start

A complete small simulation with a flow mesh of your own (`pipe.vtu`: any VTU with a velocity field; the validation script builds a synthetic Poiseuille pipe in `tools/validate_install.py`, `write_case`).

```bash
pyproteus settings new settings.toml                  # 1. commented defaults; edit them (see "Settings files")
pyproteus settings validate settings.toml             # 2. derived grid, time step, frames; errors early
pyproteus streamlines settings.toml --flow pipe.vtu --out ground_truth.h5 --seed 3     # 3. bubble tracks
pyproteus estimate settings.toml --ground-truth ground_truth.h5                       # 4. memory and time
pyproteus run settings.toml --ground-truth ground_truth.h5 --out my_run --workers 2    # 5. RF
pyproteus status my_run                               # frames finished
```

The last line `run` prints is the RF file, `my_run/rf.h5`. With a PROTEUS vessel geometry instead of `--flow`:
`pyproteus streamlines settings.toml --geometries-path ~/geometries` (fetch them with
`python -m tools.fetch_geometries --vtu`; the folder name is `Geometry.Folder`).

## Settings files

TOML is the file you edit: one table per settings group (`[Transducer]`, `[Geometry.Domain]`, ...), MATLAB field names as keys, numbers are doubles, `true`/`false` logicals, `inf`/`nan` allowed. A matrix is a list of rows (`[[1.0, 2.0]]` is 1×2, `[[1.0], [2.0]]` is 2×1); a flat `[1, 2, 3]` is read as a row. An absent field is a field that does not exist (MATLAB `isfield`). Derived values (simulation domain, sampling rate, grid size, delays) are filled in by `run`, `estimate` and `settings validate`; leave them out. JSON (`.json`, `format = "pyproteus-settings"`) holds the same content for programs and converts to and from TOML without loss (the field order inside a table is leaves first, then sub-tables, in TOML).

### Layout

`settings new` writes every group with short comments and only the values you choose (about 190 lines). Values
that follow from them (the transmit pulse, the probe's impulse responses, ...) are left out, and the
catalogue values of the chosen probe, tissue and gas are shown as comments. The groups, with the fields people edit most:

| Group | Fields (MATLAB names) |
|---|---|
| `[Microbubble]` (`.Gas`, `.Distribution`, `.Shell`) | `Number` (bubbles per pulse), `Type`, size distribution (`MeanRadius`, `PDI`, `Radii`, `Probabilities`) |
| `[SimulationParameters]` | `CFL` or `SamplingRate`, `PointsPerWavelength`, `HybridSimulation` (bubbles as point sources on the tissue field; `false` = full simulation), `NumberOfInteractions`, `Solver`, `DeviceNumber`, optional `BubbleBlockSize` (bubbles whose mass sources are computed at once; 0 or absent = sized from the available RAM; results do not depend on it) |
| `[Geometry]` (`.Domain`, `.BoundingBox`) | `Folder`, `STLfile`, `STLunit`, `Rotation`, `startDepth`, `BoundingBox.Center/Diagonal` (the simulated box) |
| `[Transducer]` | `Type` (e.g. `P4-1`), `Configuration`, `NumberOfElements`, `Pitch`, `ElementWidth/Height`, `CenterFrequency`, `BandwidthLow/High`, impulse responses |
| `[Acquisition]` | `FrameRate` [Hz], `NumberOfFrames`, `PulsingScheme` (`Standard`, `Pulse inversion`, `Amplitude modulation`, ...), `TimeBetweenPulses`, `NumberOfPulses` |
| `[Medium]` (`.Vessel`) | tissue and blood properties, `Inhomogeneity` |
| `[Transmit]` | `Type`, `CenterFrequency`, `NumberOfCycles`, `AcousticPressure`, `Envelope` |

```toml
[SimulationParameters]
CFL = 0.3
PointsPerWavelength = 6.0
HybridSimulation = true
Solver = "3DC"            # "3D" k-Wave in Python (slow, tiny cases), "3DC" C++ binary on the CPU, "3DG" CUDA binary + CuPy
DeviceNumber = 0.0        # GPU index of an in-process run; `run --devices` sets it per worker

[Acquisition]
FrameRate = 500.0
NumberOfFrames = 10.0
PulsingScheme = "Pulse inversion"
```

The solver decides where the simulation runs (`3DG` is the only GPU solver); `run --devices` needs it.

### Axes and steering angle

x is depth, y lateral, z elevation. `Transmit.Angle` (degrees) is measured from the depth axis towards positive
lateral, as in PROTEUS: in an image with depth down and positive lateral on the right, a positive angle turns the
beam counter-clockwise (trigonometric), to the right. This holds for plane, focused and diverging waves, and the
reconstruction uses the same sign.

### Computed values and `settings refresh`

Some settings are computed from others: the transmit pulse (`Transmit.PressureSignal`) from the pressure,
frequency and cycles; the probe's dimensions and responses from `Transducer.Type`; tissue values from
their names; the bubble size table from `MeanRadius` and `PDI`; the speed-of-sound limits from
`Medium.Inhomogeneity`. The simulation uses the computed ones.

- Absent from the file: computed at run time. This is the normal case.
- Present and consistent: used exactly as stored (files imported from MATLAB keep their results).
- Present but contradicting the setting they follow from (e.g. the pressure edited in a file that also
  stores the pulse): `run`, `estimate` and `settings validate` stop and name the fields.

`pyproteus settings refresh settings.toml` rewrites such a file from the values you chose (in place, the old
file is kept as `.bak`; or `--out`). In Python, call `pyproteus.config.refresh_settings(settings)` after
changing a field. Your own data are kept: `Custom` types, `Load delays`, `Load apodization` and
`Load file` are never recomputed.

### `compat`: MATLAB parity or native behaviour

A top-level `compat = "matlab"` (written by `settings new`; the default when absent) keeps every
behaviour pyproteus copies from MATLAB PROTEUS v1.1.0, so results match MATLAB within the parity
classes (`docs/parity-report.md`). `compat = "native"` uses the native alternatives instead: the PML
keeps the last grid point (Q-90), DAS samples linearly and times the pulse peak from 0 (Q-100, Q-102),
the medium draws use a NumPy generator, the transducer source gets its staggered-grid shift (Q-150),
the self-sense uses the local grid's period (Q-170), and inputs MATLAB accepts silently (unknown
tissue, transducer or liquid names, pulses without amplitude, `PDI = 0`) raise. Results change by
these fixes; the full list with costs is in `docs/PARITY.md` ("compat inventory"). `run --compat` and
`estimate --compat` override the file; options given explicitly in Python win over both. 1.1 drops
the MATLAB modes ("native" only).

### Commands

| Command | What it does |
|---|---|
| `settings new [PATH] [--geometry NAME] [--force]` | write the MainGUI defaults with short comments |
| `settings show PATH [--group G] [--format toml\|json] [--derived]` | print a file, one group, or with the derived fields |
| `settings validate PATH` | load, derive, build the run configuration, print the grid; stops on contradicting values |
| `settings refresh PATH [--out FILE] [--force]` | recompute the values that follow from the ones you edited |

In Python: `pyproteus.config.load_settings_toml`, `save_settings_toml`, `save_editable_toml`, `refresh_settings`, `settings_from_toml`, `settings_to_toml`.

## `streamlines`

`pyproteus streamlines SETTINGS --out ground_truth.h5 [--seed N]` tracks `Microbubble.Number` bubbles through the flow for the frames and pulses of `Acquisition` and writes the ground truth (HDF5, D-38).

- **PROTEUS geometry** (default): the folder `<geometries-path>/<Geometry.Folder>` (`vtu.mat`, `inlet.mat`, `GeometryProperties.mat`; fetch with `tools/fetch_geometries.py --vtu`). `--geometries-path` or `PYPROTEUS_GEOMETRIES_PATH`. `--integrator ode23|ode23_batch|cell_crossing|rk4_cfl` (default `cell_crossing`).
- **Example** (PROTEUS renal tree, 300 bubbles, reproducible): `pyproteus streamlines settings.toml --geometries-path ~/geometries --seed 7 --out ground_truth.h5`. The command prints a progress line per frame and the file it wrote. The ground truth holds the bubble positions and radii per frame and pulse, the flow parameters and the random seed; `pyproteus run` reads it.
- **General flow**: `--flow FILE` (VTU, XDMF, Gmsh, OpenFOAM, SimVascular folder; repeat for a time series, needs `pip install pyproteus[flow]`). The positions stay in the mesh's frame, scaled to metres by `Geometry.STLunit` (`--length-scale` overrides it); `run` places them like the vessel STL (`BoundingBox.Center`, `Rotation`, `Center`), so mesh and STL must share a frame. `--velocity`, `--pressure` name the fields; `--inlets/--outlets/--walls` give boundary tags; `--periodic/--period`; `--warmup SECONDS`.

## `estimate`

```
$ pyproteus estimate settings.toml --ground-truth ground_truth.h5 --workers 2
grid (42, 16, 18) + PML = (72, 48, 50) (172,800 points), dt = 3.85e-08 s, k-Wave steps 428
3 frame(s) × 1 pulse(s), 12 bubbles, hybrid simulation, solver device cpu

memory (per worker)                           where         size
  k-Wave grid fields                          cpu        37.8 MB
  ...
  total host RAM                              cpu       374.8 MB
  × 2 workers: 749.6 MB RAM
this machine: 48.0 GB RAM → up to 131 worker(s) by memory
k-Wave 25.4 ms/step → 10.9 s; bubble stage 2.8 s; total 13.7 s on 1 worker (6.8 s on 2 if it scales)
```

Use it before a long run to pick `--workers` (each worker holds one copy of the memory table) and to see
the run time. `--no-time` skips the calibration run.

`pyproteus estimate SETTINGS [--ground-truth FILE] [--workers N] [--no-time] [--device N]`.

`--device N` calibrates on GPU `N` (default: the settings' `DeviceNumber`, usually 0). On a shared node, pick a GPU whose free memory (`nvidia-smi`) covers the 'total device memory' line: k-Wave stops with 'Not enough memory' otherwise, and pyproteus says which GPU ran out (B-335).

**Memory** per worker, from the settings: the k-Wave grid with PML (108 B/point + 20 MB, single precision; on the GPU for solver `3DG`), temporary k-Wave files, medium arrays, sensor masks and weights, the first-run recording (on disk: bubble voxels × one-way steps + transducer voxels × round-trip steps; in RAM only the rows of one frame), the bubble stage (one bubble block) and the RF. With `--ground-truth` the bubble count and sensor voxels are exact, otherwise an upper bound from `Microbubble.Number`. The constants were measured on this code (`tools/m5/measure_kwave_memory.py`; `tests/unit/test_estimate.py` compares the estimate with the measured peak of the k-Wave binary and of a whole tiny run). The output also says how many workers fit in this machine's RAM.

**Time** from a calibration run on this machine (a few seconds): k-Wave on the real grid for 4 and 12 steps (the slope is the time per step), and the bubble stage at a few synthetic bubble counts, extrapolated to the real step count, pulses, frames and bubbles. For the full simulation only the first k-Wave runs are timed. PROTEUS's fitted time model is not ported (D-40). The calibration runs the k-Wave binary: on macOS point `PYPROTEUS_KWAVE_BINARY` at the D-10 wrapper (`tools/tracer_bullet/bin/kspaceFirstOrder-OMP`) if the bundled binary cannot find its libraries. See B-281/B-282 for what the figures do not cover.

## `run`, `status`, `merge`

`pyproteus run SETTINGS [--ground-truth FILE] [--out RUN_DIR] [--mode rf|pressure-field] [--workers N] [--devices 0,1] [--no-resume] [--seed N] [--keep-parts] [--compat matlab|native]`

Runs `pyproteus.jobs.run` and writes one run folder (D-40): `settings.toml` (resolved copy), `ground_truth.h5`, `run.json`, `run.log`, `timing.json`, the RF in `rf.h5` (per-process `rf_<a>-<b>.h5` are merged at the end; `--keep-parts` keeps them) and `cache/`. `--ground-truth` (HDF5 or a MATLAB folder) defaults to `RUN_DIR/ground_truth.h5`; `--out` to `./<settings name>_run`. With `--workers N` the frames are split over N processes sharing the cores; `--devices 0,1` gives one worker per GPU. Frames already in the folder are skipped on a restart; settings, seed or ground truth that differ from the stored run are refused (use a new `--out`, or `--no-resume` to start over). `--mode pressure-field` writes `pressure_maps.h5`. `--geometries-path` tells the simulation where the vessel STL is. The last line printed is the output file.

`pyproteus status RUN_DIR` lists the finished frames; `pyproteus merge RUN_DIR` merges the part files into `rf.h5`.

### Run folder

```
my_run/
  settings.toml       resolved copy of the settings (derived fields filled in)
  ground_truth.h5     the ground truth of this run
  run.json            seed, options, fingerprints of settings and ground truth, package versions
  run.log             one line per step and finished frame (time-stamped, with the process id)
  timing.json         shared-stage, per-frame and total seconds of every run of this folder
  rf_01-06.h5 ...     one part file per worker (frames 1..6; numbers zero-padded); merged into rf.h5 and deleted unless --keep-parts
  rf.h5               the RF, one group per frame (read with pyproteus.io.frames.open_rf or any HDF5 tool)
  cache/              shared stage (medium.h5, context.pkl) and worker reports; safe to delete between runs
```

Reconstruction (DAS) and the readers take `rf.h5`, a list of part files or the run folder.

### Resume

Stop a run with Ctrl-C or lose it to a crash, then repeat **the same command**: frames already in the folder
are skipped and the cached shared stage (grid, medium, the k-Wave transmit runs) is reused.

```
$ pyproteus status my_run
my_run: 4/12 frame(s) finished
to do: frames 5..12 (8); `pyproteus run` resumes
$ pyproteus run settings.toml --ground-truth ground_truth.h5 --out my_run
resume: 4 frame(s) already written, 8 to compute
```

Settings, seed or ground truth that differ from the stored run are refused (`error: ... pass resume=False`):
use a new `--out`, or `--no-resume` to recompute everything in the same folder. A part file left unreadable by
a killed process is moved to `*.corrupt` and its frames are recomputed.

### Workers and devices

- `--workers N` splits the frames over N processes (contiguous ranges, one part file each). The shared
  stage runs once; each worker gets `cores // N` threads (k-Wave `-t`, OpenMP, BLAS, the receive propagation). The first k-Wave run is kept in `cache/recording/` and each worker reads only the rows of its frames. The RF is the same
  for any N. Use `estimate --workers N` to check N copies fit in the RAM. With `--workers 1` the frames run in
  the command's own process.
- `--devices 0,1` runs one worker per listed GPU (`CUDA_VISIBLE_DEVICES`, the worker sees one device); the
  settings must have `Solver = "3DG"` (k-Wave CUDA binary, CuPy propagation). Without `--devices` a `3DG` run uses
  the settings' `DeviceNumber`. `--devices` with another solver is an error.
- Receive distances: the GPU rounds nothing (exact), the CPU rounds to the time grid like PROTEUS (D-31);
  `--exact-receive` makes the CPU exact too (use it to compare CPU and GPU), `--gridded-receive` the GPU gridded.

## `sweep`: deep-learning datasets

`pyproteus sweep SPEC.toml [--out DIR] [--dry-run [--calibrate]] [--workers N] [--devices 0,1] [--points a:b] [--fail-fast]` simulates a dataset; `pyproteus sweep-status DIR` counts its samples by status. Design and formats: `docs/dev/dataset-sweep.md`; walk-through: `examples/07_dataset_sweep.ipynb`.

```toml
[sweep]
base = "base.toml"          # settings file, relative to the spec
seed = 1234                 # root seed: every value and seed below derives from it
random_samples = 8          # random draws per grid point (with [random] axes)
realizations = 4            # samples per settings point; they share one k-Wave transmit run
frames_per_sample = 1
medium_seed = "per_point"   # or an integer: the same tissue for every point
derive = true               # recompute what follows from the overrides; false: refuse contradictions

[grid]                      # all combinations, in file order
"Transmit.CenterFrequency" = [2.5e6, 3.0e6]
"Transducer.NumberOfElements" = { linspace = [64, 128, 3] }

[random]                    # uniform, loguniform, int_uniform, normal = [a, b]; choice = [...]
"Microbubble.Number" = { int_uniform = [10, 40] }
"Transmit.AcousticPressure" = { loguniform = [1e5, 4e5] }

[ground_truth]              # flow = mesh file(s) | geometry = true | file = "gt.h5"
flow = "geometries/pipe/pipe.vtu"
velocity = "velocity"       # further load_flow / generate_trajectories options

[run]                       # pyproteus.jobs.run options; compat defaults to "native" here
workers = 2

[outputs]
beamform = true             # DAS images per point (beamformer = "das" | "das_general")
```

- A **settings point** is the base settings with the swept fields set (MATLAB names, checked against the base settings) and everything computed from them redone (pulse, probe, tissue, bubble sizes, domain, delays). An override that the simulation would not see is refused, e.g. `MeanRadius` without `Microbubble.Type = "Gaussian"`. A **sample** is one ground-truth realisation of a point: `frames_per_sample` frames. The `realizations` samples of a point are the frames of one run folder `DIR/groups/p<NNNN>` (a `pyproteus run` folder), so they share the k-Wave transmit run of each pulse, and also the tissue background.
- **Seeds**: from `numpy.random.SeedSequence(seed, spawn_key=...)` keyed by the grid combination's values, the draw, the axis name and the realisation; the same spec gives the same dataset, and adding grid values, random axes, draws or realisations keeps the earlier samples' values and seeds (in a new `--out`). Ground-truth seeds are 64-bit.
- **Files**: `DIR/manifest.json` (per sample: point, realisation, run folder and frames, settings diff, seeds; versions, hardware without host name), `DIR/status.jsonl` (append-only: running, done with timings, failed with the error), `DIR/sweep.toml` (copy of the spec).
- **Resume**: run the same command again; finished points are skipped, the others resume frame by frame. Another spec or base settings in an existing `DIR` is refused.
- **`--dry-run`**: points, samples, frames, k-Wave transmit runs with and without the reuse, memory per worker (the `estimate` model), k-Wave work; `--calibrate` adds a rough time from a calibration run of the first point.
- **`--points a:b`**: only those points (for one job of a cluster array; `0:0` only plans the folder). Each point writes its own run folder; where several hosts append to one `status.jsonl` on a network file system, prefer one `--out` per slice.
- **Reading**: `pyproteus.dataset.SweepDataset(DIR, outputs=("rf", "image", "bubbles", "radii"))`, one item per finished sample; `.torch()` for a PyTorch `DataLoader` (`pip install pyproteus[torch]`).

## `import-matlab`

`pyproteus import-matlab SETTINGS.mat [--ground-truth MATLAB_FOLDER] --out DIR [--force]` converts MATLAB PROTEUS files: the settings `.mat` becomes `DIR/settings.toml`, a folder with `FlowSimulationParameters.mat` and `Frame_<m>.mat` becomes `DIR/ground_truth.h5` (the bubble number must be constant). Existing files are not overwritten without `--force`. This is the only place `.mat` files are read by the CLI.

Example:

```bash
pyproteus import-matlab ~/proteus/settings.mat --ground-truth ~/proteus/Output/flow --out converted
pyproteus run converted/settings.toml --ground-truth converted/ground_truth.h5 --out converted_run
```

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `k-Wave binary not found` / `... does not start` / `Library not loaded` | see Install; point `PYPROTEUS_KWAVE_BINARY` at the wrapper (file on macOS, folder `tools/m3/bin` on Linux) |
| `--devices needs the GPU solver` | set `SimulationParameters.Solver = "3DG"` |
| `needs CuPy and a CUDA GPU` | `pip install cupy-cuda12x`; check with `python -c "import cupy; cupy.cuda.runtime.getDeviceCount()"` |
| `the seed differ(s) from the run ...` | the folder holds another run; new `--out` or `--no-resume` |
| `geometry folder not found` | `--geometries-path` / `PYPROTEUS_GEOMETRIES_PATH` |
| `StaleSettingsError` / values that do not match | a computed value in the file contradicts one you edited: `pyproteus settings refresh FILE` |
| anything else | `PYPROTEUS_DEBUG=1 pyproteus ...` prints the traceback; `my_run/run.log` shows how far it got |
