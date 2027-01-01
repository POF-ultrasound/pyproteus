# Milestones

Checklists per milestone. Tick items here as work lands; the main `pyproteus` session mirrors progress to the Obsidian TaskNotes tasks.

## M0: tracer bullet and setup

Plan: pyproteus Roadmap §6. k-Wave, pyproteus Roadmap §4. Parity method

### Prerequisites
- [ ] Revamp PR merged, MATLAB PROTEUS tagged v1.1.0 and declared frozen
- [ ] Reserve `pyproteus` (and `jproteus`) on PyPI
- [x] Create `POF-ultrasound/pyproteus` repo, public (2026-11-20)
- [ ] MIT license, protected main, CODEOWNERS
- [ ] Pointer from PROTEUS-SIM/PROTEUS README to pyproteus (PR)

### k-Wave tracer bullet (do first)
- [x] conda env `pyproteus`: Python 3.12, `matlabengine` 25.1.2, k-wave-python 0.6.2 (2026-11-20)
- [x] Tiny hybrid case run in MATLAB with the real 3DC binary; save source, sensor mask and sensor data (2026-11-20, `tools/tracer_bullet/`)
- [x] Same case through k-wave-python `cpp` backend (2026-11-20; also `python` backend)
- [x] Asymmetric mask test: map source and sensor rows between Fortran (MATLAB) and C order (k-wave-python) (2026-11-20, `tools/tracer_bullet/adapter.py`, B-10)
- [x] Compare sensor data (target ≤ 1e-5 rel); check additive pressure source scaling (2026-11-20: ≤ 7e-7; source inputs bit-identical)
- [x] Velocity source (`ux`/`uy`, curved array) case (2026-11-20)
- [x] Check university cluster GPU compute capability (CUDA binaries need ≥ 7.5); try CuPy backend if older (2026-11-23: Quadro RTX 6000, CC 7.5, 24 GB; D-16) (open: needs cluster access, see findings note)
- [x] Note findings in PROTEUS-py Project §Notes (2026-11-20, shared note `tracer-bullet-findings.md`; mirror to Obsidian pending)

### Repo setup
- [x] `pyproject.toml` (hatchling, requires-python >=3.11, extras `[cuda] [gui] [oracle] [docs] [dev]`)
- [x] ruff, pytest, pre-commit; CI on Linux/Windows/macOS arm64, Python 3.11-3.13
- [x] CI check banning bare `np.round`, `argsort` without `kind="stable"`, `np.interp`
- [ ] Docs site skeleton (open); [x] `docs/PARITY.md`, `docs/QUIRKS.md`, MATLAB→Python name table (in CONTRIBUTING.md)
- [x] CONTRIBUTING with the MATLAB-to-NumPy semantics checklist

### Parity harness
- [x] `tests/oracle/`: fixture starting the MATLAB Engine with PROTEUS on the path; skipped without MATLAB
- [x] `tools/` reference export to HDF5 (per module, tiny/small/medium full runs) (2026-11-22, `tools/export_reference/`, format `docs/REFERENCE_DATA.md`; tiny and small exported locally, medium needs the renal tree STL from Zenodo)
- [x] pooch registry for reference data; first Zenodo record (draft) (2026-11-22, `src/pyproteus/io/reference.py`; Zenodo metadata drafted in `tools/export_reference/zenodo_metadata.json`, nothing published)

### Numerics helpers
- [x] MATLAB `round` (halves away from zero)
- [x] stable sort / argsort wrappers
- [x] Fortran-order index helpers (`find`, `sub2ind`, `ind2sub`)
- [x] `interp1` (NaN outside), `griddedInterpolant` (linear extrapolation), `pchip` wrappers
- [x] symmetric `ifft` (`irfft`), `hilbert` along axis 0, `convn(...,'same')`
- [x] MT19937 `rand`/`randi` matching MATLAB `rng(seed,'twister')`
- [x] Oracle tests for every helper, with tie-hitting inputs

### Settings
- [x] pydantic models for the 7 settings groups, accepting MATLAB field names (2026-11-22, `src/pyproteus/config/models.py`; MATLAB field order kept)
- [x] Defaults ported from `reset_*` (2026-11-22; signal fields pending M1: `Transducer.*ImpulseResponse`, `Transmit.VoltageSignal/PressureSignal/MechanicalIndex`)
- [x] Readers: MATLAB settings `.mat`, ground-truth frames, transducer models (`Transducer` and Verasonics `Trans`) (2026-11-22, v5 and v7.3)
- [x] Convert shipped constants (shell fits, transfer-function fits, tissue properties, geometry metadata) into package data (2026-11-22, `src/pyproteus/data/`, `tools/convert_data.py`)
- [x] JSON I/O for settings, lossless round trip (2026-11-22)

## M1: deterministic core

Plan: pyproteus Roadmap §10. Workflow and port order (steps 3-5). Each item: port + oracle test + frozen reference + row in `docs/PARITY.md`.

### GUIfunctions leaves
- [x] `get_voltage_signal`, `get_pressure_signal` (2026-11-23, `pyproteus.transmit`)
- [x] `compute_gaussian_distribution`, `compute_polydisperse_distribution` (2026-11-24, `pyproteus.microbubble`; polydisperse in the settings PR)
- [x] `estimate_impulse_response` (2026-11-23, `pyproteus.transducer.impulse_response`; SciPy SOS, D-17/B-80)
- [x] `load_transducer_model`, `get_transducer_properties` (2026-11-22, `pyproteus.transducer`, settings PR)
- [x] `get_element_geometry` (linear and curved) (2026-11-23, `pyproteus.transducer.geometry`)
- [x] `compute_simulation_domain`, `compute_sound_speed_extrema` (2026-11-23, `pyproteus.transducer.domain`; extrema in the settings PR)
- [x] `compute_delays` (2026-11-23, `pyproteus.transducer.delays`)
- [x] medium/liquid property helpers (`assign_medium_properties`, `assign_liquid_properties`, `get_gas_properties`) (2026-11-22, `pyproteus.medium`, `pyproteus.microbubble`; also `compute_sound_speed_extrema`, `compute_polydisperse_distribution`)

### Grid, medium, transducer
- [x] `define_grid`, `optimize_grid_size` (2026-11-23, `pyproteus.acoustic`/`pyproteus.medium`)
- [x] `random_truncated_normal` (float class ≤ 1e-9, `erfcinv` via SciPy) (2026-11-23, `pyproteus.acoustic`/`pyproteus.medium`)
- [x] `define_medium`, `voxelize_media_points` (2026-11-23, `pyproteus.acoustic`/`pyproteus.medium`; STL voxelisation via `pyproteus.geometry` since 2026-11-24, PR #19)
- [x] `get_transducer_integration_points`, `get_transducer_integration_delays` (2026-11-23, `pyproteus.acoustic`/`pyproteus.medium`)
- [x] `compute_travel_times`, `evaluate_delta_function` (2026-11-23, `pyproteus.acoustic`/`pyproteus.medium`)
- [x] `sinc_interpolation`, `resample_signal` (2026-11-23, `pyproteus.acoustic`/`pyproteus.medium`)

### Delay-and-sum
- [x] `das_transmit_distance`
- [x] `initialize_das_parameters`
- [x] `compute_das_matrix`, `compute_das_matrix_general` (sample indices: statistical, D-13; measured 100 %)
- [x] `DAS_reconstruction`
- [x] `DAS_reconstruction_general`
- [x] `load_RF_data`

### Done when
- [ ] All of the above within their comparison class on reference settings and tie cases

## M2: bubbles and homogeneous path

Plan: pyproteus Roadmap §5. MATLAB semantics to replicate, port order steps 6-7.

### Clean-room ode45
- [x] Implement Dormand-Prince from Shampine & Reichelt 1997 (no MATLAB source): error norm, step-size rule, initial step, `Refine` Hermite output (from the papers; DOPRI5 dense output for `Refine`; solutions within class D-13)
- [x] Vectorised over a batch of bubbles (stacked system, as MATLAB does; Q-50)
- [x] Oracle tests on simple ODEs and on `simple_RP` (2026-11-25, `test_microbubble_model.py`: RHS at the float class, responses at the provisional bubble class, B-121)

### Microbubble model
- [x] `getMaterialProperties`, `getShellProperties` (Segers fit / lookup table), `getEqParam` (2026-11-25; Segers polynomial at its conditioning class, B-120)
- [x] `calc_surface_tension`, `calc_thermal_damp`, `compress_bubble`, `find_A_m0`, `find_domain_boundaries` (2026-11-25)
- [x] `simple_RP` right-hand side (Marmottant shell) (2026-11-25, vectorised, `PchipBatch`)
- [x] `calcBubbleResponse` (pchip driving pressure; timer ported as quirk, off in tests) (2026-11-25; D-22: per-bubble steps by default, timer replaced by failure detection; class amended for B-123)
- [x] `compute_bubble_mass_source` (stable radius sort, batching as MATLAB) (2026-11-25, `pyproteus.acoustic.mass_source`; results independent of batch size by default, D-22)

### Homogeneous path
- [x] `calc_scatter_attenuated` (Green's function)
- [x] `run_simulation_homogeneous`
- [x] `compute_RF`, `compute_RF_data` (symmetric ifft)

### Done when
- [x] End-to-end RF on given bubble positions matches MATLAB (D-24: RF ≤ 1e-3 × max, the D-22 bubble class; propagation + RF stage ≤ 1e-9; measured 1.01e-4/6.0e-5 shared, 6.0e-5/5.3e-5 independent; 2026-11-26)
- [x] CuPy path matches NumPy path (2026-11-27, PR #32: `tests/gpu/test_cupy_parity.py` on the cluster, Quadro RTX 6000 CC 7.5, CuPy 14.2.0, 3 devices; max rel diff ≤ 9.1e-16 double, ≤ 2.4e-12 single; all 8 tests and the benchmark pass)

## M3: k-Wave paths

Plan: pyproteus Roadmap §6. k-Wave, port order steps 8-9.

### Adapter
- [x] `backends/kwave.py` over pinned k-wave-python (from the M0 tracer bullet) (2026-11-22)
- [x] Source/sensor row-order mapping covered by tests (2026-11-22)
- [x] `filterTimeSeries`, `getWin` from k-wave-python, checked against MATLAB k-Wave (2026-11-22; B-60 workaround for ZeroPhase)

### Run setup and data I/O (wave 1, B)
- [x] Reading MATLAB ground-truth frames (`Frame_N.mat`, `Frame.PulseK`) and `FlowSimulationParameters.mat` (moved from M4) (2026-11-27, `pyproteus.io.frames`)
- [x] `load_microbubbles`, `check_ground_truth_data` (raises/warns; writes only with `savedir`) (2026-11-27, `pyproteus.acoustic.setup`)
- [x] `compute_travel_times` (done in M1, `pyproteus.acoustic`)
- [x] `sim_startup`, `input_handling`, `sim_setup` as a typed run configuration (`RunConfig`, `setup_run`; Solver → backend/device/DATA_CAST, binary via `backends.kwave.binary_path`, StartFrame/EndFrame/Continue/DeviceNumber) (2026-11-27)
- [x] RF output writer per D-25 (HDF5, one group per frame, atomic per-frame flush, resume) and readers for it and for MATLAB RF `Frame_N.mat`; `pyproteus.reconstruction` loads either (2026-11-27)
- [x] k-Wave medium cache (`medium.h5` with settings fingerprint; MATLAB `medium.mat` readable) (2026-11-27)

### Hybrid simulator (default path)
- [x] `preprocess_transmit` (2026-11-27)
- [x] `define_source_transducer` (pressure and velocity sources) (2026-11-27)
- [x] `define_sensor_transducer`, `define_sensor_MB`, `define_sensor_MB_all` (2026-11-27)
- [x] `update_sensor`, `update_sensor_fast`, `extract_sensor_data` (2026-11-27)
- [x] `hybrid_simulator` incl. interaction loop (2026-11-27, `pyproteus.acoustic.simulators`)
- [x] Pass the transmit centre frequency as `reference_frequency` to `run_simulation_homogeneous` (D-23; required for `AttenuationB ≤ 0.9` with dispersion, ideally read from the settings) (2026-11-27, from `Transmit.CenterFrequency`, B-181)
- [x] `main_RF` (outputs to HDF5) (2026-11-27, `pyproteus.acoustic.main`; resumable, medium cache)

### Full simulator
- [x] `run_simulation` (solvers 3D/3DC/3DG over `backends.kwave`, empty sensor mask) (2026-11-27)
- [x] `update_source` (source scaling parity) (2026-11-27; with `run_simulation` at 3.8e-7 vs MATLAB 3DC)
- [x] `compute_self_sense_pressure` (try `python` backend in-process) (2026-11-27; strict port, cpp and python backends within 1e-5; batching proposal sent to the main session)
- [x] `full_simulator` (2026-11-27; self-sense modes per D-27, B-182)
- [x] `main_pressure_field` (2026-11-27, B-183)

### Done when
- [x] Point scatterer at a known depth: far field, several depths, hybrid and full paths; resolve the ~4 ns one-sample term of DAS quirk Q-100 against the near-field/diffraction residuals (see B-101; D-18) (2026-11-27: off-by-one at PPW 4/6/8, k-Wave correction short by ≈ 0.05–0.1 dt; B-185, `tools/m3/q100_far_field.py`; fix in 1.x)
- [x] Hybrid and full paths match MATLAB on tiny and small cases (CPU) (2026-11-27, `tests/oracle/test_main_rf.py`: RF ≤ 4.6e-7 × max, bubble part ≤ 4.8e-4; B-184)
- [x] Medium case on GPU (`tools/m3/gpu_medium_case.py`, cluster Quadro RTX 6000, hybrid, exact receive both devices): RF GPU vs CPU ≤ 6.2e-7 × max (class 1e-5), bubble part 1.3e-4 (float32 floor, B-190), GPU 87 s vs CPU 515 s (×5.9); needed B-188 (Linux binary libraries) and B-189 (CuPy in `main_RF`)

## M4: flow and geometry

Plan: port order steps 10-11. Streamlines use nearest-voxel velocity: compare statistically in serial mode (D-13).

### Clean-room ode23
- [x] Bogacki-Shampine with terminal event location (no MATLAB source)
- [x] Oracle tests incl. events

### Streamlines
- [x] `load_vessel_data` (reads vtu.mat; direct VTU reader proposed, B-212), `get_vtu_indices`, `get_velocity`, `get_step_size` (2026-11-30, `pyproteus.flow`)
- [x] `points_to_distribution`, `smooth_distribution` (`convn` same), `get_probability_density` (2026-11-30, `flow.preprocess`; Q-230)
- [x] `randi_weighted`, `draw_start_position`, `draw_random_radii` (2026-11-30)
- [x] `exitVesselFcn` (2026-11-30); [x] `filter_points`, `filter_points_proximity` (2026-11-30)
- [x] General flow readers `flow.read_flow_source` (meshio; steady/mean/instantaneous/series, XDMF + compressed HDF5) (2026-11-30, replaces the vtu2matlab step, B-220..222)
- [x] `generate_streamlines` (integrator argument: `ode23` serial parity, `ode23_batch`, `cell_crossing`, `rk4_cfl`; trilinear `GridFlowField`), `backpropagation` (2026-11-30, `flow.streamlines`, `flow.preprocess`; renal tree parity, `tools/m4/streamline_study.py`)
- [x] Ground-truth output (D-38): `io.GroundTruth` + HDF5 writer/reader, `main_RF` reads it, optional `Frame_N.mat` export (2026-11-30); notebook `examples/streamlines.ipynb`
- [x] Mesh-backed flow fields (D-15 addition): `MeshFlowField` (bucket locator, tetra/hexahedron/wedge/tetra10), `TimeInterpolator`, `resample_to_grid`, `GridFlowField(inside_mask=)` (2026-11-30, B-225..B-229)
- [x] General-flow trajectory engine (W2-G, D-33..D-38): PVD/VTU-list/Gmsh/SimVascular/OpenFOAM readers, field mapping, placement, boundary roles (tags/override/auto), acoustic vessel mask, uniform/bolus seeding, flux-weighted re-entry, wall slide, rk4_cfl, non-periodic/periodic time, pressure per bubble; Poiseuille + Womersley validation, svMultiPhysics sample (2026-11-30, `flow.trajectories`, B-240..B-246)

### Geometry
- [x] Reference geometries (renal tree, mouse brain) from Zenodo: SHA-256 registry `io/geometry_registry.txt` (STLs, `GeometryProperties`, `inlet`, `vtu`; PR #18) + `tools/fetch_geometries.py [--vtu]` (zip members, not plain pooch downloads), `--check` passes (2026-12-01)
- [x] Port `VOXELISE` (keep the notice; the licence is BSD-3-Clause) (2026-11-23, moved into M1: `pyproteus.geometry`, also `READ_stl` and the `define_medium` vessel block; 100 % voxel parity)

### Done when
- [x] Streamlines: paths agree until the first voxel flip, and the distributions match (D-13) (2026-11-30: synthetic pipe and renal tree, serial `ode23`)
- [x] Full pipeline from geometry to RF matches MATLAB on a small case (2026-12-01: renal tree, ground truth 6e-13 voxel, RF 2.6e-7 × max, bubble part ≤ 8.8e-4; `tests/oracle/test_pipeline.py`, `tools/m4/pipeline_case.py`; notebook `examples/end_to_end.ipynb`)

## M5: execution and hardware

Plan: pyproteus Roadmap §9. Hardware and execution

### Job model
- [x] Simulation → independent jobs (frame × pulse × variant); one HDF5 per job with settings, seeds, versions — `jobs.plan`: one job per frame (all its pulses); one HDF5 per process with settings, seed, versions per file and a job record per frame
- [x] Merge step; readers and DAS accept a list of files or a folder (D-28: one HDF5 per process, `rf_<start>-<end>.h5`)
- [x] Local executor: process pool, one worker per GPU (`CUDA_VISIBLE_DEVICES`) or core group
- [x] Thread limits per worker (`OMP_NUM_THREADS`, threadpoolctl); spawn-safe on macOS/Windows

### CLI
- [x] `pyproteus run` (calls `pyproteus.jobs.run`; also `status`, `merge`)
- [x] `pyproteus estimate` (field + hybrid sensor memory, time)
- [x] `pyproteus import-matlab`
- [x] `pyproteus streamlines`, `pyproteus settings new|show|validate`, TOML settings (`config.toml_io`), `docs/CLI.md`
### Hardware validation
- [x] macOS arm64 (CPU), locally — `tools/validate_install.py`, pass (docs/dev/hardware-validation.md)
- [ ] Windows (CPU, CUDA) — script + commands ready, developer runs
- [ ] Linux (CPU, CUDA) — script + commands ready, developer runs
- [ ] GPU hardware test on the university GPU cluster (single node, interactive or one job; no Slurm tooling)
- [x] complex64 kernel for `DATA_CAST(_RF) = 'gpuArray-single'` in the homogeneous propagation and `compute_RF` (FP64 runs at 1/32 rate on the D-16 Turing GPU), checked against the float64 kernel at the single class (2026-12-01, M5 piece C, B-290: float32/complex64 for the single classes on CPU and GPU, phase reduced exactly; float32 vs float64 ≤ 8.1e-7; GPU numbers: developer's cluster run of `tests/gpu` and `benchmarks/single_precision.py --device gpu`)

Cluster tooling (Slurm templates, containers) and `pyproteus sweep` moved out of scope: see code-pyproteus enhancement DL datasets.

## 1.0: parity release

Plan: D-41. Parity confirmed; nothing published yet.

### Release checklist
- [x] All MATLAB v1.1.0 simulation modes ported (hybrid, full, pressure field, both DAS); gaps audited (`docs/dev/v1-mode-audit.md`: G2 closed, curved arrays and pulse inversion end to end in `test_main_rf.py`; G4 minimal port `microbubble.single_bubble_response`, redesign in 1.1; G5 visualisation only, GUI 1.1). Open: G3 (GPU solver vs MATLAB, needs an NVIDIA machine)
- [x] Parity report generated from test output (`docs/parity-report.md`, `tools/parity_report.py`, regenerated 2026-12-07 on main after #68); every module within its comparison class
- [x] Full-pipeline runs on real data vs MATLAB: renal tree, mouse brain (the record has no rat brain), generated pipe (`tools/v1/`, `docs/dev/v1-real-data.md`, 2026-12-02): ground truth, RF total and DAS in class; B-320 and B-321 closed by D-42; `*_full` sizes are for the cluster (pending, with the GPU runs)
- [x] `compat = "matlab" | "native"` switch; every costly/less precise parity-only choice has a native path and a "drop in 1.1" entry (`config.compat`, `docs/PARITY.md` "compat inventory", `docs/QUIRKS.md`; #62)
- [x] `docs/PARITY.md` complete; `docs/QUIRKS.md` lists all ported quirks, their cost and the 1.1 fix (audited 2026-12-07 against `config.compat.OPTIONS` and #64–#68; Q-240..Q-242 added)
- [x] Example notebooks for every run mode and use case (not MATLAB example ports) (2026-12-07: `examples/01`–`06`, index `examples/README.md`, executed in CI on ubuntu)
- [ ] One T-UFFC figure reproduced: Part I Fig. 7 done locally; blocked on the developer's GPU runs for Fig. 10, Fig. 11 brain and Part II Fig. 4 bundles (scripts in `tools/v1/figures/`, `docs/dev/v1-paper-figure.md`)
- [ ] GPU and cluster runs on a university machine (M5 hardware validation): blocked on the developer; only the Mac CPU row of `docs/dev/hardware-validation.md` is filled (Windows CPU/CUDA, Linux CPU/CUDA, cluster open); includes G3 and "Medium case on GPU" (`tools/m3/gpu_medium_case.py`)
- [x] CHANGELOG drafted (`CHANGELOG.md`, 1.0.0 unreleased)
- [ ] Tag `v1.0.0` on GitHub (no PyPI, no announcement yet): after the open items above

## Post-parity improvements (1.x backlog)

- [ ] `define_grid` default `pml_rounding="floor"` (D-19)
- [ ] DAS default `interpolation="linear"` (D-20); fix Q-102 (Q-103, Q-104 done now, D-21)
- [ ] Estimated impulse response: replace the hard cut at round(5·Fs/df) samples (still 0.3–1.3 % of peak) with a taper or decay-based length
- [ ] Bubble ODE: buckling/rupture radius as solver events so steps don't straddle the shell-model kink (D-22, B-123)
- [ ] Kramers–Kronig finite reference frequency for all attenuation powers (D-23, Q-130)
- [ ] Fix ported quirks listed in `docs/QUIRKS.md` (timer, batch-dependent ODEs, parallel randomness, `alpha_mode` Q-1, ...)

## 1.1: native release (D-41)

- [ ] Drop MATLAB parity: "native" the only path, parity-only code and MatlabRNG removed, `.mat` export kept as interop only
- [ ] MATLAB references out of docstrings (short provenance notes only); Pythonic APIs replace pure ports
- [ ] Phase B CI gating (below); oracle tests archived, non-gating
- [ ] Documentation site linked from the repo: tutorials and how-tos, full API reference, workflows, behaviours, limitations, quirks
- [ ] Reference data on Zenodo (versioned); CITATION.cff with software DOI
- [ ] Trusted publishing to PyPI; tag `v1.1.0`
- [ ] Short software paper; announce (IUS, k-Wave forum, mailing lists); good first issues
- [ ] MATLAB PROTEUS README points to pyproteus; archive mode announced
- [ ] Single-bubble simulator redesigned in Python (`pyproteus.microbubble.single`: pulse builders, scattered pressure, linear model, batched sweeps, notebook replacing `main.m`; mode audit G4, about 1–2 days)

## 1.1: GUI (planned with the native release)

Plan: pyproteus Roadmap §12. GUI. Starts after M4 (D-29): a new design, not a port of the MATLAB apps; every design and style choice is discussed with the developer first.

- [ ] Discuss and confirm GUI technology with the developer (D-29; NiceGUI is one option)
- [ ] Main window: load/save settings, run, progress, results
- [ ] Settings editors generated from the models: Transducer, Transmit, Medium, Microbubbles, Geometry, Acquisition, Simulation parameters
- [ ] Live previews (pulse, size distribution, transducer and bubble positions in 3D)
- [ ] Interactive view of bubble traces and flow over time (vessel, pathlines, time slider; video export) — developer request 2026-12-01, technology decided with the GUI stack
- [ ] Simulations in a separate process with progress updates
- [ ] Works locally and on a cluster node through an SSH tunnel
- [ ] `pyproteus gui` command and docs

## Phase B: pyproteus' own CI

Once parity with MATLAB is confirmed, CI tests pyproteus' own physics and code instead of MATLAB behaviour. Plan: pyproteus Roadmap §4. Parity method.

- [ ] Freeze MATLAB oracle tests into an archived, non-gating job
- [ ] Analytical physics tests: free-field Green's function, Minnaert / linear RP resonance, point source k-Wave vs analytical, DAS point-spread function
- [ ] Conservation, symmetry and grid-convergence checks
- [ ] Unit and property tests per module (shapes, dtypes, units, seeds)
- [ ] Settings schema and public API tests
- [ ] CPU vs CUDA agreement tests (run on the university GPU cluster before release)
- [ ] pyproteus' own frozen regression references, updated only with a changelog entry
- [ ] Remove MATLAB-specific CI bans that no longer apply (keep the ones that guard correctness)

## Enhancement: deep-learning datasets

Builds on the M5 job model. Design: `docs/dev/dataset-sweep.md`.

- [x] `pyproteus sweep`: parameter grid / random sampling over settings; one run folder per settings point whose frames are the point's samples (one k-Wave transmit run shared by its realisations), deterministic seeds, resumable, `--dry-run` with the cost model (`pyproteus.dataset`)
- [x] Dataset manifest (settings diff, seeds, versions, hardware, timings, status per sample): `manifest.json` + append-only `status.jsonl`
- [x] PyTorch `Dataset` reader for the HDF5 output (optional `[torch]` extra): `SweepDataset` (RF, DAS images, bubble positions/radii) and `.torch()`
- [x] Example notebook: small dataset on a laptop CPU (`examples/07_dataset_sweep.ipynb`)
- [ ] Later: share a transmit run between points that differ only in bubble-stage fields (needs a narrower run identity in `jobs`)
- [ ] Later: cluster runs (Slurm arrays, containers)
