# pyproteus: session context

Read this file instead of the full docs (`CLAUDE.md`, always loaded, has the binding rules and environment). It holds every decision in one line, the comparison classes and the current state. Open other docs only for the section you need: `grep -n` for it, then read that range.

## Reading rules (token budget)
- Never read `docs/dev/LOG.md`, `docs/dev/BUGS.md`, `docs/PARITY.md` or `docs/QUIRKS.md` in full. To add an entry, read the first ~15 lines (format) and insert or append. To check an item, `grep -n "B-123\|Q-100"` and read only that entry.
- `docs/ROADMAP.md`, `docs/dev/MILESTONES.md`, `docs/dev/DECISIONS.md`: grep for the section you need (your milestone, one D-n). The one-liners below are usually enough.
- Old log entries (M0–M2) are in `docs/dev/log/`; don't read them unless a brief points you there.
- Read only the shared notes your brief names, not the whole notes folder.
- Reviewer agents: give them the PR diff, this file and the brief's acceptance criteria, not the whole doc set.

## Comparison classes (ROADMAP §4)
| Quantity | Class |
|---|---|
| Deterministic floats | ≤ 1e-9 rel |
| Integers after rounding | ≥ 99.9 % equal, downstream effect at the float class |
| Bubble radius, mass source | 1e-3·max\|x\| + 3e-5 (D-22) |
| k-Wave fields | ≤ 1e-5 rel |
| End-to-end RF | ≤ 1e-3 × max; propagation stage ≤ 1e-9 (D-24) |
| Single-precision DAS images | ≤ 1e-6 abs (D-18) |
| CPU vs GPU | 1e-9 double, 1e-6 single |

## Decisions (one line each; full text: `grep -n "^## D-N " docs/dev/DECISIONS.md`)
- D-1 Public repo POF-ultrasound/pyproteus. D-2 Phase A MATLAB oracle, then Phase B own CI. D-3 1.0 hardware: CPU on all OSes, CUDA on Linux/Windows. D-4 DL datasets in the backlog. D-5 MIT; clean-room ode45/ode23; GUI in 1.1.
- D-6 Sessions self-merge after green CI + reviewer. D-7 Oracle = PROTEUS 8d37938. D-8 superseded by D-14. D-9 `alpha_mode` dropped on all k-wave-python backends. D-10 k-wave-python OMP binary also used by MATLAB. D-11 Upstream issues: posted 2026-11-27 (k-wave-python #785 comment, #806–#810).
- D-12 Medium tolerance, no probing. D-13 Comparison classes. D-14 Probed code replaced by standard forms. D-15 Better PROTEUS, not a copy. D-16 Cluster GPU: Quadro RTX 6000, CC 7.5, 24 GB.
- D-17 Impulse response via SciPy SOS. D-18 DAS: Q-101 fixed, Q-102 reproduced, Q-100 checked in M3, single-precision class 1e-6. D-19 `pml_rounding` default "ceil" until 1.0; STLs via pooch. D-20 Optional linear DAS interpolation (default nearest).
- D-21 DAS axes span the domain (depth from max(Xmin,0)), `Tx.apod` as a binary mask, zero-frame warning, matrix cache; `proteus_compat=True` restores PROTEUS behaviour.
- D-22 Bubble class; per-bubble steps by default (`step_control="shared"` as an option); failure detection instead of the timer.
- D-23 Kramers–Kronig finite reference frequency for b ≤ 1 only; no FFT wrap. D-24 End-to-end RF 1e-3 × max.
- D-25 RF output: one HDF5 per run, a group per frame, resumable; MATLAB Frame_N.mat stays readable. D-26 Self-sense: strict port first. D-27 Self-sense IR cache on by default (flag off for strict parity); Green's-function self-sense opt-in. D-28 Multi-process runs: one HDF5 per process, readers take lists (M5). D-29 GUI after M4, a new design (not a MATLAB-app port); every design/style choice goes to the developer first. D-30 Q-100 fix in 1.x: (I−1)/Fs, one rate for V_ref, k-Wave correction per grid. D-31 Exact receive propagation by default on GPU (CPU stays gridded). D-32 Flow module: better Python design over strict parity; ode23 = parity reference, opt-in `cell_crossing`/`rk4_cfl` tracers.
- D-33 Flow inputs: any ParaView-readable velocity (+ optional pressure as ambient) on a fixed mesh; XDMF+HDF5, VTU(s), PVD, Gmsh, OpenFOAM, SimVascular; P1/P2 tets, hex, wedge, pyramid; field mapping + auto-detect; placement transform; VTK optional. D-34 Domain from mesh/wall flags (v≠0 parity only), acoustic mask from mesh boundary, inlets/outlets by tags/auto/override, wall slide, outlet re-entry constant N (random delay later). D-35 Uniform start, warm-up/bolus option, flux-weighted re-entry, N or concentration. D-36 Non-periodic by default, offset mapping, linear time interpolation. D-37 `rk4_cfl` default for meshes; PROTEUS grid ode23 then best of ode23/`cell_crossing`; trilinear option; tracers, resolved turbulence only. D-38 Ground truth HDF5 (+ .mat export for comparison), trajectories a separate reusable step, caches hidden, Python-first: drop MATLAB copies after parity.
- D-39 Non-periodic series start at series start + warm-up; hand-given inlets/outlets make other untagged faces walls; `cell_crossing` default on the PROTEUS grid (`ode23` = parity, explicit); CFD pressure → bubble `P0` later, opt-in.
- D-43 Period detection: closing change vs neighbouring step changes, extrapolation as second opinion, warns when unsure (B-332); `generate_trajectories` warns on coarse series (> 25 % peak-speed change per stored step, B-334).
- D-47 Compiled bubble solver (`microbubble.compiled`, Numba, extra `fast`), native default, same method and tolerances; toggle `SimulationParameters.BubbleSolver`; NumPy fallback. Core dependencies = what every run needs, the rest are extras.
- D-45 Bubble echoes straight to the element surfaces (`acoustic.direct_receive`), native default, toggle `SimulationParameters.DirectReceive`; echo windows measured per bubble (`EchoTolerance`), any pulse. (D-44: docs site, PR #78.)
- D-40 M5: TOML settings (JSON for machines, .mat via import-matlab), Typer CLI, one resumable run folder (settings.toml, ground_truth.h5, rf_<a>-<b>.h5 → rf.h5, log), estimate = exact memory + calibration-run time.
- D-41 1.0 = parity confirmed (report from tests, real-data pipelines, one T-UFFC figure, notebooks per run mode); parity-only costly choices behind `compat="matlab"|"native"` (default matlab), tagged "drop in 1.1". 1.1 = native release: parity dropped, docs site, PyPI, paper.

## Current state (update when a milestone moves)
- M0, M1, M2 done (M2 CuPy check passed on the cluster, PR #32).
- M3 done except "Medium case on GPU" (developer's cluster run: `tools/m3/gpu_medium_case.py`). Wave 1: sources/sensors (#34), run setup/HDF5 (#35), `run_simulation`/self-sense (#36). Wave 2: `acoustic/simulators.py` (`hybrid_simulator`, `full_simulator`), `acoustic/main.py` (`main_RF` → `rf.h5`, `main_pressure_field`, `prepare_simulation`); MATLAB `main_RF` parity on tiny/small cases, both paths (B-184). Q-100: off-by-one (PPW 4/6/8), k-Wave correction short by ≈ 0.05–0.1 dt (B-185, fix in 1.x). Exact receive propagation on GPU by default (D-31); Green's-function self-sense stays opt-in (B-186).
- k-wave-python: all our upstream issues/fixes merged for 0.6.3 (unreleased). Stay on 0.6.2 until it is on PyPI, then re-pin and drop workarounds B-10/B-12/B-13/B-60/B-62 (`docs/dev/upstream/k-wave-python-issues.md`).
- M4 wave 2: general-flow engine (W2-G): `flow.load_flow` (any mesh flow, placement, boundary roles) → `flow.generate_trajectories` → `GroundTruth` (rk4_cfl, wall slide, outlet re-entry, pressure per bubble in `extra["pressure"]`); B-240..B-246.
- M4 done (wave 3, 2026-12-01): geometry → streamlines → `main_RF` matches MATLAB on a small renal-tree case (`tests/oracle/test_pipeline.py`, `tools/m4/pipeline_case.py`; ground truth 6e-13 voxel, RF 2.6e-7 × max, bubble part ≤ 8.8e-4, B-261); `config.update_derived_settings` (B-260); notebook `examples/end_to_end.ipynb`.
- M5 piece A (job model, run folder, local executor, list/folder readers): `pyproteus.jobs` (`plan`, `run`, `merge`), `acoustic.main.prepare_rf_run`/`simulate_frame`; B-270.
- M5 piece C (single-precision kernel): `DATA_CAST(_RF)` single classes compute float32/complex64 in the propagation and `compute_RF` on CPU and GPU (as MATLAB), linear phase reduced exactly (B-290); float32 vs float64 ≤ 8.1e-7; `benchmarks/single_precision.py`.
- M5 done in code (#56 CLI, #58 jobs, #59 hardware validation, #60 single kernels); Windows/Linux/cluster validation runs by the developer.
- 1.0 piece A (v1/parity-audit): `compat = "matlab" | "native"` switch (`config.compat`, default matlab, oracle tests pin it), small native quirk paths, mode audit `docs/dev/v1-mode-audit.md` (gaps G2–G5), parity report `docs/parity-report.md` (`tools/parity_report.py`, `--parity-json`); B-310..B-314.
- Perf (D-41 native, results unchanged): first k-Wave run kept on disk per run folder and trimmed to the one-way window for bubbles (`acoustic.recording`), bubble blocks (`BubbleBlockSize`), threaded CPU receive (`numerics.parallel`); `docs/dev/performance-scaling.md` §8.1.
- 1.0 piece C (paper figures): Part I Fig. 7 done (`microbubble.single_bubble_response`, port of `main.m`); Fig. 10 / Fig. 11 brain / Part II Fig. 4 bundles and plot scripts in `tools/v1/figures/` (no MATLAB), GPU runs by the developer; status `docs/dev/v1-paper-figure.md`.
- 1.0 paperwork (2026-12-07): checklist in `docs/dev/MILESTONES.md` ticked for what main delivers (modes, parity report, real data, compat, PARITY/QUIRKS audit incl. Q-240..Q-242, `CHANGELOG.md` drafted). Open: GPU figure runs (Fig. 10, 11 brain, Part II Fig. 4), GPU-vs-MATLAB audit (G3), Windows/Linux/cluster validation rows (`docs/dev/hardware-validation.md`), then the `v1.0.0` GitHub tag.
- 1.0 notebooks: `examples/01`–`06` (run modes, CLI), shared tiny pipe case `examples/example_case.py`, CI job `notebooks` (ubuntu); B-330 fixed (CLI `--flow` ground truth in the vessel frame), B-331 fixed (a frame without bubbles is the transmit and tissue echo).
- Pulsatile CFD validated on a patient SimVascular series (VMR 0140_H_CORO_KD, `docs/dev/flow-pulsatile-validation.md`): svPost multi-step VTU reader (B-333); period detection fixed and coarse-series warning (D-43, B-332, B-334).
- Settings consistency (B-337): `config.consistency`; after changing an input field in Python call `refresh_settings(s)`, otherwise contradicting computed values raise `StaleSettingsError`.
- Next: finish the open 1.0 items above (developer's GPU/cluster runs), then tag `v1.0.0`.
- Package map: `numerics/`, `config/`, `data/`, `io/`, `transducer/`, `transmit/`, `medium/`, `microbubble/`, `acoustic/` (grid, integration, homogeneous, rf, mass_source, sensor, source, setup, simulation, full, simulators, main), `geometry/`, `reconstruction/` (DAS), `jobs/` (run folder, executor), `backends/kwave.py`.
- Pipeline case (renal tree, `generate_streamlines` → `main_RF`): `tools/m4/pipeline_case.py`, run by hand with `tools/m4/run_pipeline.py`.
- Oracle `main_RF` cases: `tests/oracle/main_rf_case.py` (MATLAB settings + ground truth, `PROTEUS_LOCAL_PATHS` into a temp folder); `tools/m3/run_case.py` runs one case against a shared MATLAB session.
