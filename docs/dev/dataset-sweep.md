# Deep-learning datasets: `pyproteus sweep` (design)

Status: implemented in `pyproteus.dataset` and `pyproteus sweep` (MILESTONES "Enhancement:
deep-learning datasets"). Purely additive: no existing code path or default changes.

## What one sample is

A **settings point** is one set of settings (the base settings with the swept fields set,
derived fields recomputed). A **sample** is one ground-truth realisation simulated with a
settings point: `frames_per_sample` consecutive RF frames (default 1) with their bubbles.
`realizations` (default 1) samples are drawn per settings point; they differ only in the
ground-truth seed (bubble positions, radii, flow phase).

## Mapping onto the job model (and the k-Wave reuse)

The first k-Wave run of each pulse (the transmit run, the main cost of a hybrid run) depends
on the settings, the medium seed and the sensor voxels, not on which frame a bubble belongs
to. So the realisations of one settings point go into **one run folder** (a *group*): their
ground truths are concatenated along the frame axis (`NumberOfFrames = realizations ×
frames_per_sample`), and `pyproteus.jobs.run` computes one shared stage (one transmit run
per pulse, sensor over the bubbles of every realisation) and one frame job per frame, with
its resume, workers/devices and merge unchanged. Sample `r` of a group is frames
`r·F+1 … (r+1)·F`.

Trade-off: the samples of a group share the tissue background (medium seed) and the
settings; a larger `realizations` is faster per sample but less diverse. `realizations = 1`
gives one run folder per sample (no reuse). Grouping samples whose settings differ only in
bubble-stage fields (e.g. shell parameters) would need a change to the job model's run
identity: left for later.

## Spec (TOML)

```toml
[sweep]
base = "base.toml"          # settings file (relative to the spec), or a Settings in Python
seed = 1234                 # root seed
random_samples = 8          # random draws per grid point (only with [random] axes)
realizations = 4            # ground-truth draws per settings point (share a transmit run)
frames_per_sample = 1
medium_seed = "per_point"   # or an integer: the same medium for every point
derive = true               # recompute what follows from the overrides (see below)

[grid]                      # Cartesian product, in file order (last axis fastest)
"Transmit.CenterFrequency" = [2.5e6, 3.0e6]

[random]                    # one draw per axis and point
"Microbubble.Number" = { int_uniform = [10, 40] }
"Medium.SpeedOfSound" = { uniform = [1480, 1560] }
"Transmit.AcousticPressure" = { loguniform = [1e5, 4e5] }
"Acquisition.PulsingScheme" = { choice = ["Standard", "Pulse inversion"] }

[ground_truth]              # one of: flow, geometry, file (or a callable in Python)
flow = ["geometries/pipe/pipe.vtu"]
velocity = "velocity"       # further load_flow / generate_trajectories options
warmup = 0.0

[run]                       # pyproteus.jobs.run options
compat = "native"           # default for sweeps (D-41): the fast, non-parity paths
workers = 1
# devices = [0, 1]

[outputs]
beamform = true             # images.h5 per group (DAS)
```

Field names are the MATLAB ones (`Group.Field[.Sub]`), set on the settings models as the
TOML/JSON readers do.

### From overrides to settings (B-337)

A run reads mostly *computed* values (`Transmit.PressureSignal`, probe and tissue values, size
table, speed-of-sound limits, domain, delays), so each point is `base` + overrides, then
`refresh_settings`, then `update_derived_settings`. The order of the overrides does not matter
(`Transducer.Type` with `NumberOfElements` gives the new probe with that element count). The
user's own data (`Custom` types, `Load ...`) is kept; the amplitude of a custom pulse still
follows `AcousticPressure`/`VoltageAmplitude`. `compat` is the run's, also for the computed values.

The manifest must not record a value that is not simulated, so these raise:

- a base whose settings contradict each other (`pyproteus settings refresh` repairs it);
- an override of a computed field that its inputs contradict (`PressureSignal` with a
  three-level pulse, `GridSize`, `Domain.Xmax` without `Domain.Manual`);
- an override that changes nothing: `MeanRadius`/`PDI` unless `Microbubble.Type = "Gaussian"`,
  `VoltageAmplitude` in pressure mode, `BR-14` for `SonoVue` (same size table), a tissue name when
  the base types its own values, or a field that no run reads or the chosen model does not use
  (`Transducer.CenterFrequency`: sweep `Transmit.CenterFrequency`; `Shell.Elasticity` without
  `Marmottant`; `LateralFocus`/`Angle` with `No delays`); bubble types and sizes with
  `[ground_truth] file`.

Sweep fields, not whole groups (`Microbubble.Distribution.MeanRadius`, not
`Microbubble.Distribution`). With loaded delays or a custom pulse, `LateralFocus`, `Angle` and
`Transmit.CenterFrequency` still set the domain, grid and beamforming, not the loaded data:
override both together.

Planning builds point 0 and one point per further grid value, so most refusals come before
any run; one in another point makes that point `failed`.

`derive = false` recomputes nothing: the base must be complete (derived fields included), values
are taken as given, and a contradiction raises, as the run itself would. Use it only to override
computed fields together with their inputs.

## Seeding

All seeds come from `numpy.random.SeedSequence(seed, spawn_key=...)`, keyed by indices, so
a sample does not depend on the sample count or on the order of execution:

A point is grid combination `g` and random draw `j` (`p = g · random_samples + j`). Let
`G` be four 32-bit words of the SHA-256 of the combination's values (`{field: value}`,
canonical JSON) and `A` those of an axis name:

- random axis `A` of a point: its own stream `SeedSequence(seed, spawn_key=(0, *G, j, *A))`;
- medium seed: first uint32 of `SeedSequence(seed, spawn_key=(1, *G, j))` (or the fixed
  `medium_seed`; the RNGs take 32-bit seeds);
- ground truth of realisation `r`: first uint64 of `SeedSequence(seed, spawn_key=(2, *G, j, r))`
  (64 bits: no birthday collisions at dataset sizes).

So a point's values and seeds survive adding grid values (on any axis), reordering them,
adding random axes, and growing `random_samples` or `realizations`. Any such change is a new
spec, so a new output folder; the common samples are equal.

## Output layout

```
<out>/
    sweep.toml        copy of the spec (refused on resume if it changed)
    manifest.json     header + one record per sample (written at planning, atomically)
    status.jsonl      append-only events: sample, status (running/done/failed), timings
    groups/p<NNNN>/   a pyproteus run folder per settings point (settings.toml,
                      ground_truth.h5, rf.h5, images.h5, run.log, timing.json)
```

`manifest.json`: `format = "pyproteus-dataset"`, `format_version`, `spec_hash`, `created_utc`,
`versions` (pyproteus, numpy, scipy, k-wave-python, python), `hardware` (platform, machine,
CPU count, devices; no host name, so a dataset can be shared), `axes`, and per sample:
`index, point, realization, group, frames, overrides` (the settings diff), `seeds`
(`ground_truth`, `medium`). `pyproteus.dataset.read_manifest` folds `status.jsonl` into it
(last event per sample wins; `timing` holds the sample's frame seconds and its share of the
shared stage, as measured by the call that finished it: frames skipped on a resume count 0). Writing is incremental: a killed sweep keeps every finished event.

## Resume

`pyproteus sweep spec.toml --out DIR` again: groups whose samples are all `done` are skipped;
the others go back to `jobs.run`, which skips finished frames. The ground truth of a group is
written once (`groups/p…/ground_truth.h5`) and reused.

## Reader

`pyproteus.dataset.SweepDataset(out, outputs=("rf", "image", "bubbles"))`: one item per
finished sample, a dict of NumPy arrays: `rf` `(F, n_pulses, Nelem, Nt)` (or the pulsing
scheme applied, `combine=True`: `(F, Nelem, Nt)`), `image` `(F, Nx, Ny)`, `bubbles` per
frame and pulse 1 the simulated bubble positions in the domain frame `(F, N, 3)` (NaN padded
to the largest count with `pad_bubbles`), plus `index` and `overrides`. `.torch()` (or
`TorchSweepDataset`) wraps it as a `torch.utils.data.Dataset` (lazy import, `[torch]` extra).

## Dry run

`--dry-run` prints points, samples, groups, frames, k-Wave transmit runs (with and without the
reuse) and, when the cost model can run (`pyproteus.estimate.estimate_memory`), the largest
memory per worker and the k-Wave work (grid points × steps); `--calibrate` adds a time
estimate scaled from a short calibration run of the first point.
