# Design note: resource checks, a trustworthy estimate, and speed-vs-realism options

Status: proposal (not implemented). Part 4 changes results and needs the developer's decision (D-15).

## Goal
A user on any machine (laptop, workstation with or without a GPU, shared cluster node) should know before
starting what a run needs (RAM, GPU memory, **disk and where**, time), be stopped early when it will not fit,
and know which options trade accuracy for speed. pyproteus uses a lot of RAM and temporary disk; this must be
visible, not discovered by a crash hours in.

## What the first measurements showed (docs/dev/scaling-benchmark.md)
- k-Wave on the real renal grid scales 9× at 16 threads; unpinned runs on a shared node were ~11× slower (64 threads fighting).
- Frame jobs scale with workers; 4 workers × 4 threads beat 1 × 16 (superlinear: one worker does not use many threads well).
- Memory estimate: within 1.2–1.6× after adding the CUDA context. Time estimate: first versions 4–16× too high (short slope, cold first call, start-up noise on fast GPU steps); partly fixed.
- Full cases: 2 large k-Wave runs per run (one per pulse), 4–5 GB of temp files each; the temp location matters (open: /tmp vs shared /home test).
- A shared GPU or CPU makes any timing measurement depend on the neighbours.

## 1. Pre-run resource check (small, first)
`pyproteus run` (and `estimate`) compare the memory estimate with what the machine offers and stop before computing:
- host RAM per worker × workers vs free RAM; GPU memory per worker vs free device memory (nvidia-smi / CuPy);
- **temporary disk**: the estimate already lists k-Wave input/output size; check free space in the directory k-Wave will use (`TMPDIR`, new `--tmp-dir`), say which directory it is, and warn when it is on a network file system (statfs type) or on a volume other jobs fill;
- message form: "needs 4.9 GB in /tmp, 3.1 GB free: set --tmp-dir or TMPDIR". Hard error when it cannot fit, warning when it fits with < 20 % margin.

## 2. Actuals in every run
`timing.json` gains peak host RAM (self + children), peak GPU memory, temp-disk high-water mark, k-Wave steps per second per run. Consequences:
- estimate vs measured is checked on every real run and in `tools/validate_install.py` (fail when a ratio leaves an agreed band);
- a **running ETA** for `run`: after the shared stage and the first frames, remaining time is extrapolated from the real frame times. This is the honest answer to a busy shared machine: the pre-run estimate is a plan, the ETA is a measurement.

## 3. Estimate quality without a cache
A per-machine calibration cache is **not** the default: on shared nodes the load changes run to run, so a stored figure silently carries the wrong load. Instead:
- calibrate each time, but bounded: time budget (default ≈ 30 s or 5 % of the predicted run, whichever is smaller), adaptive step span (already: lengthen until the long run adds ≥ 3 s), best of 2;
- record the machine state at calibration time (load average, GPU utilisation, GPU memory used by others) and **print it with the estimate**: "calibrated while GPU 1 was 100 % busy: time is for the current load";
- report a range from the repeat spread, not a single number;
- an explicit `--reuse-calibration FILE` for people who know their node is idle, never implicit.
Calibrate with the layout the run will use (threads per worker, device), and pin threads (`sched_getaffinity` already; warn when the process sees far more CPUs than load allows).

## 4. Layout and speed-vs-realism options (needs a decision)
- `--workers auto`: choose workers and threads per worker from visible CPUs, GPUs, RAM and the estimate (many small workers for the bubble stage; fewer, wider workers when k-Wave dominates; one worker per GPU unless memory allows more).
- Options that trade accuracy for speed, each shown by `estimate` as "what if" time and with the size of the effect on the RF (parity class where known):
  | option | cost effect | result effect |
  |---|---|---|
  | grid points per wavelength | steep (points × steps) | resolution of the field |
  | hybrid vs full simulation | hybrid far cheaper | no bubble-bubble scattering through the medium |
  | pulses per frame (AM / AMPI vs single) | k-Wave runs ∝ pulses | no nonlinear contrast separation |
  | bubbles, frames | linear (bubble stage quadratic in bubbles) | content of the data set |
  | gridded vs exact receive | CPU: gridded is the MATLAB behaviour | within the D-13 class |
  | PML size, absorption/nonlinearity terms | small | edge reflections, physics terms |
- `--profile reference | balanced | fast` could bundle these; `reference` = PROTEUS behaviour. Every non-reference profile prints what it gives up. Result-changing profiles are proposals for the developer (D-15) and must not alter the default.

## 5. Non-cluster use
Same checks, different defaults: detect cores, RAM, GPU memory; CPU-only path fully supported with its cost stated; recommend a layout; explain that a run needing more RAM or disk than present can be scaled down with section 4 options.

## Order and tests
1. Resource check + `--tmp-dir` (unit tests with fake free-space values; one real failure-mode test: too small temp dir).
2. Actuals in `timing.json` + estimate-vs-measured band in `validate_install`.
3. Bounded calibration with machine-state report and range.
4. Running ETA.
5. `--workers auto` (benchmark data decides the rule; re-run `tools/bench/scaling.py` on an idle node and a laptop).
6. Profiles (decision first).

## Open questions for the developer
- Acceptable estimate error bands (suggest memory ±30 %, time ±50 % on an idle machine) and the calibration time budget.
- Which speed options may become named profiles, and whether `balanced` may change results at all.
- Whether `run` should refuse (hard error) or only warn when the estimate says it will not fit.

## Addendum: load must be recorded with every timing
Two runs of the same renal case on the same GPU 1 gave totals of 64 s and 186 s, and estimate/measured ratios of 0.1 and 6 (other users' jobs). `tools/bench/scaling.py` therefore samples the pinned CPUs (from /proc/stat) and the GPU (utilisation, memory) for two seconds before every measured command, warns when busy, and flags the rows in the report. The same fields (load average, per-CPU busy, GPU utilisation and memory used by others) belong in `timing.json` per stage (item 2), so a slow run can be explained afterwards and the running ETA can say whether our job or the machine is slow.

## Measured basis (final benchmark, shared GPU node)
Estimate/measured on idle-flagged runs: total time 0.57-0.85 of measured (low), RAM and GPU 0.6-0.8. Proposed bands therefore: memory +30/-0 %, time +80/-0 % (the estimate is a floor). Worker speedup of frame jobs is ~0.75 of the ideal split (1.64 at 2, 2.43 at 4 workers); `estimate` prints that. Details: `scaling-benchmark.md`.
