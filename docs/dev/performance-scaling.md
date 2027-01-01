# Performance, scaling and parallelization of the RF pipeline (2026-12-02)

Status: study for planning (1.1 and later). Measured inputs come from `pyproteus estimate` on an Apple M5 Pro
(18 cores: 6 super + 12 performance, 48 GB RAM), while two MATLAB oracle jobs shared the machine, so CPU
times are pessimistic. GPU and parallel figures are projections (about 2x either way) until they are
calibrated on the target machines (section 10). Model and figure: `tools/perf/cost_model.py`; case settings
`tools/perf/p41_random_100.toml`; random ground truth `tools/perf/random_ground_truth.py`.

## 1. Summary

- The hybrid RF pipeline has two costs. One k-Wave run per transmit is independent of the bubble count. The
  bubble stage is linear in bubbles × frames × transmits. On the development Mac the bubble stage costs about
  0.32 s per bubble per frame on one core; 80 % of that is the receive propagation (FFTs per bubble and
  element).
- Memory, not compute, is what breaks large runs today. The first k-Wave run records the transmit field
  at every bubble voxel of every frame. pyproteus loads that recording whole into RAM and pickles it into
  `cache/context.pkl`, and every worker loads all of it. Example: 10 000 bubbles × 1000 frames = 321 GB of
  host RAM per worker. The GPU itself needs only about 13 GB.
- A transmit-field cache fixes this and makes frames independent: one k-Wave run per transmit, kept on disk,
  read per frame. For the region where bubbles can be, a compressed beam library is about 10–25 GB. It
  serves any bubble count, any number of frames and any random draw. RAM per worker then stays at about
  15 GB.
- With the cache plus parallel workers, the P4-1 example (1000 frames) drops from 155–217 h (one GPU, today)
  to about 2–4 h at 1000 bubbles and 9–36 h at 10 000 bubbles, depending on the GPUs. Cheaper receive
  propagation would give another 5–10x.
- Shrinking the k-Wave grid in elevation gives little: the domain must contain the elevation aperture. The
  bigger grid lever is the points per wavelength, which costs harmonic and heterogeneity accuracy and needs
  a validation study (section 4).

## 2. Where the time and memory go (hybrid RF, `main_RF`)

| Stage | Runs | Scales with | Device today | Memory |
|---|---|---|---|---|
| Medium, grid, transducer integration | once | grid points | CPU | medium arrays 4 × float64 per core point |
| First k-Wave run (transmit field + tissue echo at the transducer) | once per transmit (pulse of the sequence) | grid points × steps | CPU (OMP, all cores) or GPU (CUDA) | grid fields on the k-Wave device; sensor recording N_vox × N_t float32 on disk, then in RAM |
| Bubble stage per frame: mass source, bubble ODE (Marmottant, batched DOPRI5) | frames × transmits | bubbles | CPU, about 1 core | per bubble × time steps (8.6 MB per bubble here) |
| Receive propagation per frame (homogeneous Green's function to the integration points, attenuation, then RF) | frames × transmits | bubbles × elements × integration points | CPU (1 core, NumPy FFT) or GPU (CuPy, complex64 for the single classes) | small (blocks) |
| DAS (optional) | frames | pixels × elements | CPU | small |

Only the transmit runs through k-Wave in hybrid mode. Receive is analytic, so the k-Wave grid affects the
field that drives the bubbles (and the tissue echo), not the bubble echo propagation. In the full mode,
k-Wave also carries the bubble echoes, and the grid affects both directions.

Measured on the development Mac for the case of section 3 (`pyproteus estimate --time`, plus a 16/64-bubble fit of the
bubble stage):

- k-Wave: 2.01 s/step on (1024, 540, 225) points, 7593 steps = 4.24 h per transmit (OMP, 18 threads).
- Bubble stage: 3.08 s + 0.316 s × N per frame. Profile at 64 bubbles: receive propagation 84 %, mass
  source 16 %, bubble ODE 10 % (overlapping, cumulative timings).
- Memory (exact, estimate tool), GPU k-Wave, sensor on grid. Host RAM is 16 GB at 100 bubbles,
  117 GB at 3000 and 321 GB at 10 000 for 1000 frames. GPU memory is 12.6–13.5 GB. The k-Wave
  files on disk take 6–228 GB.
- Sensor off grid (band-limited interpolation, hundreds of voxels per bubble): over 600 GB of host RAM even
  at 100 bubbles. Datasets with many random positions need `SensorOnGrid = true`.

## 3. Case study: random bubbles, no flow, P4-1

Settings: P4-1 (96 elements, 2.5 MHz, 16 mm elevation, lens at 110 mm), chirp, 100 × 50 × 20 mm domain
(depth × lateral × elevation), no vessel, hybrid, sensor on grid, 1 transmit per frame, 1000 frames at
500 fps, bubbles uniform in depth 5–95 mm, lateral ±20 mm, elevation ±3 mm, new positions every frame.
Grid: 986 × 486 × 195 core points (124 M with PML), dt 19.2 ns.

![cost scaling](figures/cost_scaling.png)

| Bubbles per frame | CPU, M5 Pro, today (1 worker) | 24 GB RTX, today (projected) | 96 GB GPU, today (projected) | Best case with cache, 1x 96 GB GPU + 24 cores (projected) |
|---|---|---|---|---|
| 100 | 14 h | 3.6 h | 2.6 h | 0.5 h |
| 1000 | 93 h | 22 h | 16 h | 2 h |
| 3000 | 283 h | 68 h | 49 h | 5.5 h |
| 10 000 | 914 h | 217 h | 155 h | 18 h |

"Today" assumes 128 GB host RAM: above that, the frames are split into chunks, each with its own k-Wave run
(8 chunks at 10 000 bubbles). "1 worker" means k-Wave on all cores and the bubble stage on about one core.
The GPU projections assume k-Wave at 0.30 s/step (24 GB RTX) and 0.12 s/step (96 GB, Blackwell-class).
They assume a 20–40x faster receive propagation on the GPU, with the CPU part (mass source, ODE) unchanged
(it was ×5.9 overall on the cluster medium case).
Compounding with K angles multiplies everything by K.

### 3.1 Measured on the cluster GPU node (scaling benchmark, `docs/dev/scaling-benchmark.md`)

`tools/bench/scaling.py` on a shared node (16 pinned CPUs, one 24 GB RTX GPU; best idle-flagged runs, run-to-run
variation 1.3–3x):

- CPU k-Wave on the real renal grid (2.6 M points) reaches 9.25x at 16 threads (efficiency 0.58; about 1.0 up
  to 4 threads). Unpinned runs on a shared 64-CPU node were about 11x slower per step: pin the CPUs.
- GPU k-Wave does not depend on CPU threads (renal_ci: 3 ms/step at 1, 4 and 16 threads).
- Frame jobs on one GPU: 2 workers give 1.64x, 4 workers 2.43x (pipe_full, 405 bubbles, 10 frames); the RF
  is identical for every worker count. Memory grows linearly with workers (4 workers: 15.7 GB RAM,
  8.6 GB GPU). 4 workers × 4 threads were 5.9x faster than 1 worker × 16 threads: the bubble stage is
  single-thread bound, as in section 2.
- The bubble stage is about 95 % of a pipe_full run; turning bubble-bubble interactions off cut it by 19 %.
- `pyproteus estimate` after the fixes: measured / estimate 1.2–1.75 for time, 1.3–1.7 for RAM and GPU
  memory. Use it as a floor; it prints the expected time for 2 and 4 workers (efficiency 0.75).

These confirm the model's structure (k-Wave fixed, bubble stage linear and CPU-bound, workers sharing a GPU
help). The P4-1 numbers of section 3 still need calibrating on the node (section 10).

## 4. The k-Wave grid: what sets its size, and what shrinking it costs

Grid points = (domain + PML) / dx³, steps = round-trip time / dt, dt = CFL · dx / c_max. With
dx = λ/PPW, the cost goes as PPW⁴ (points × steps) and the recording as PPW³ × PPW.

| Knob | Today (this case) | Saving if reduced | Physics and precision impact | Verdict |
|---|---|---|---|---|
| Elevation extent | ±10 mm (aperture 16 mm + 2 mm per side) | ±8 mm: 20 %. Below ±8 mm: the source is cut | The transducer surface must lie in the grid. Below the aperture the elevation apodization and lens are wrong: beam amplitude, slice thickness and focal gain change, so bubble excitation and nonlinear response change. Bubbles outside the slice still need the field (realistic out-of-plane clutter). | Keep ≥ aperture + 1–2 mm. Little to gain. |
| Depth | 100 mm | Proportional to depth (points and steps) | None if no bubble or tissue echo of interest lies beyond the deepest bubble. The tissue echo at the transducer stops at the domain end. | Set the domain end to the deepest bubble plus about 2 mm (imaging region only). |
| Lateral width | 50 mm | Proportional | None if the bubble region and the steered beam fit. For a phased array the sector widens with depth. | Fit to the imaging region. |
| Points per wavelength (at f0) | 6 (dx 0.103 mm) | PPW 4: points 3.4x fewer, steps 1.5x fewer, about 5x faster, recording 5x smaller | k-Wave's k-space correction keeps homogeneous propagation accurate down to about 2 PPW at the highest frequency. But the chirp's upper band (3.5 MHz) falls to 2.9 PPW, and the second harmonic (5–7 MHz) from nonlinear propagation approaches Nyquist and aliases. Heterogeneity is staircased more coarsely (the 2 % random medium, the vessel wall). The paper used λ/8 for its hybrid vs full comparison. | Candidate, but validate: run PPW 4/6/8 on the same case and compare the transmit field at the bubbles and the RF (section 9). Possibly a "fast" preset at PPW 4 for datasets. |
| CFL | 0.3 | 0.5: 1.7x fewer steps | Stable for k-Wave's scheme, and exact for homogeneous media with the k-space correction. Larger timing error with strong heterogeneity. Also coarser bubble-stage input sampling (resampled anyway). | Candidate for homogeneous-like media; validate together with PPW. |
| PML | 10–20 points per side | Small | Thinner PML reflects more. | Keep. |
| 2D k-Wave + elevation model (2.5D) | 3D | About 200x fewer points | No out-of-plane bubbles, wrong spreading unless corrected (cylindrical vs spherical), lens focusing modelled analytically, no 3D aberration. | Possible "fast 2D-plane" mode for in-plane-only datasets, not a replacement. |
| Analytic transmit field (Rayleigh / spatial impulse response with lens, attenuation) | k-Wave | No k-Wave at all | Linear, homogeneous: loses nonlinear propagation (harmonics at 200 kPa over 100 mm are modest but present) and tissue aberration (the 2 % medium). Keeps the measured impulse response. | Native option for homogeneous datasets. The receive side already works this way. |

The grid also sets the size of any transmit-field cache (section 5).

## 5. Memory, disk and caching

### 5.1 What happens today

- `jobs.run` runs the shared stage once (grid, medium, transmit k-Wave runs for all frames of the run) and
  pickles it to `cache/context.pkl`, so the k-Wave run is not repeated across workers or on resume.
- The pickle holds the full sensor recording (N_vox × N_t float32): every worker loads all of it, so RAM is
  N_workers × recording. When RAM forces the frames into chunks (separate runs), each chunk repeats the
  k-Wave run.
- The recording runs for the round-trip time at every voxel, because the transducer voxels need the tissue
  echo. The bubble voxels only need the one-way arrival plus the pulse.
- The bubble stage keeps all bubbles of a frame at once (8.6 MB per bubble here: 86 GB at 10 000).

### 5.2 Transmit-field cache (proposed)

One k-Wave run per transmit, with its recording kept on disk and read per frame. Two forms:

- **Sparse (bubble voxels):** today's recording, stored in a chunked HDF5 or memory-mapped file instead of
  RAM. The size is the distinct bubble voxels × N_t × 4 B; this case at 10 000 × 1000 is about 220 GB on
  disk. It is tied to one ground truth.
- **Region (beam library):** the field at every voxel of the region where bubbles can be. It is tied only to
  transducer, transmit, medium and grid, so it is reusable for any bubble count, any number of frames and
  any random draw. Raw: 21.6 M voxels (90 × 40 × 6 mm slab) × 3967 one-way steps × 4 B = 343 GB.
  Compressed:

  | Step | Factor | Size (slab) |
  |---|---|---|
  | Keep only the window around each voxel's arrival (pulse + impulse-response ring, about 15 µs) | ÷5 | 70 GB |
  | Resample to about 17 MHz (above the second harmonic) | ÷3 | 23 GB |
  | float16 (about 1e-3 relative; native mode only) | ÷2 | 12 GB |
  | Spatial decimation 2x per axis with band-limited interpolation back (fundamental only) | ÷8 | 1.5 GB |

  The first two steps are lossless to within the bandwidth. The last two change results slightly and would
  be options.

Reading the cache per frame: each bubble needs its voxel's trace (on grid) or 8 neighbours (trilinear).
10 000 bubbles × 8 × 0.5 kB = 40 MB per frame, which is trivial on NVMe and fine on network scratch when
chunked by voxel block. The tissue echo at the transducer (round trip, all elements) is a separate,
frame-independent array (5 GB here) computed once.

Validity: the cache is valid while transducer, transmit (including apodization and delays), medium
(including its random draw and any embedded vessel) and grid stay fixed. It needs one cache per steering
angle or pulse of the sequence. Tissue motion or a moving probe invalidates it.

### 5.3 Case A: no background flow, independent frames (random positions)

- Positions are drawn per frame (as here). Use the region cache: k-Wave runs once per transmit, N and F
  no longer touch k-Wave, and a new random dataset reuses the library.
- Every frame is independent: workers take frame ranges, read the cache read-only and write their own
  `rf_<a>-<b>.h5`. RAM per worker is about the fixed part plus one bubble block (about 15 GB here); disk
  holds the library plus RF output (1000 frames × 96 elements × N_t × 4 B ≈ 3 GB here).
- Ground truth is small and can be generated on the fly from a seed (positions, radii), or written per
  frame chunk.

### 5.4 Case B: background flow, trajectories over frames

- Trajectories are sequential in time but independent across bubbles. `flow.generate_trajectories` /
  `generate_streamlines` integrate all bubbles in batches over the acquisition times. Their memory is the
  flow field: two time steps of the CFD series via the lazy XDMF reader and `TimeInterpolator`, plus the
  locator. Then come the positions: N × F × 3 float64 is 240 MB at 10 000 × 1000, but 36 GB for a ULM-scale
  100 000 × 15 000. The ground-truth writer already chunks per frame (gzip); for very long runs the
  trajectory engine should write per frame chunk instead of holding all frames.
- Acoustics per frame are again independent once positions are known, so frames can run in parallel.
- The union of voxels the bubbles visit is bounded by the vessel volume. A vessel-mask cache (the region
  cache restricted to vessel voxels plus a margin) is therefore naturally small, e.g. a few million voxels
  for the renal tree, so 1–5 GB compressed. This is the best fit for flow cases and is independent of N and F.
- Bubbles that leave through an outlet and re-enter keep N constant, so memory per frame stays fixed.
- Ambient pressure from the CFD (D-39, later) adds one value per bubble per pulse: negligible.

### 5.5 Typical budgets with the proposed cache

| Machine | RAM | Disk | Fits |
|---|---|---|---|
| Laptop, 32 GB, 1 TB SSD | about 15 GB per worker, so 1–2 workers | library 1.5–25 GB | CPU runs of 100s of bubbles; k-Wave on a 124 M grid needs 12.5 GB (OK) |
| Workstation, 96 GB GPU, 128–256 GB RAM, NVMe | 6–12 workers | library + RF | everything in section 3 |
| Cluster GPU node (typ. 192–768 GB RAM shared, 1–8 GPUs, scratch) | workers per GPU × cores | library on scratch, read-only, shared by array jobs | multi-GPU and multi-node by frame ranges |

"Host RAM" is the machine's system memory (Task Manager on Windows, `free -g` or the job's memory limit
on a cluster node), separate from the GPU's own memory.

## 6. Parallelization

| Level | Independent? | Today | Target |
|---|---|---|---|
| Transmit (angle / pulse of the sequence) | yes | sequential in the shared stage | one k-Wave job per transmit, on separate GPUs |
| Frames | yes once the transmit field is cached (both cases A and B) | process pool (`--workers`); `--devices 0,0,0,0` puts 4 workers on one GPU | many CPU workers plus GPUs; frame ranges across nodes |
| Bubbles within a frame | yes (bubble-bubble interaction off; with `NumberOfInteractions` > 0 the coupling is quadratic) | batched ODE (DOPRI5 batch), propagation in blocks | bubble blocks across CPU workers, GPU batches |
| Elements / integration points | yes | vectorized | GPU batched FFTs |
| Trajectories | bubbles yes, time no | batched | bubble batches across workers |
| k-Wave inside a run | no (one PDE solve) | OMP threads or one GPU | one GPU per run |

Amdahl on one GPU: the CPU part (mass source and ODE, about 20 % of the bubble stage) bounds the gain at
about 5x per worker unless it also moves to the GPU or many CPU workers feed the GPU. The best-case curves
in the figure assume the cache and a pool of CPU workers sharing each GPU:
T ≈ k-Wave once + max(CPU work / effective cores, GPU work / GPUs).

Cluster pattern (Slurm tooling itself stays out of scope): one job builds the cache, then an array of jobs
runs frame ranges against the read-only cache, each writing `rf_<a>-<b>.h5`, and `jobs.merge` combines them.
This needs a CLI frame-range option and a cache path option (neither exists yet).

## 7. Bottlenecks

**CPU**
- Receive propagation: about 80 % of the bubble stage. NumPy's pocketfft runs on one thread, so the other
  17 cores sit idle in a single worker.
- k-Wave: 4.2 h per transmit on this grid, limited by memory bandwidth.
- Mass source (sinc interpolation) and bubble ODE: about 20 %.

**GPU**
- The CPU-side mass source and ODE dominate once the propagation is on the GPU (×4–6 overall per worker).
- With one worker per GPU the GPU idles while that worker runs its CPU part. Several workers can share a GPU (`--devices 0,0,0,0`); on the cluster node 4 workers × 4 threads were 5.9x faster than 1 worker × 16 threads (section 3.1).
- Host RAM (the recording) and host-device transfers, not GPU memory, are the limits.

**Parallel runs**
- Every worker loads the full recording (pickle), so RAM multiplies with workers.
- RAM-forced chunks repeat k-Wave runs.
- Each run writes its own k-Wave files to disk (up to 228 GB here, deleted after reading).
- No frame ranges across machines, and no shared read-only cache.

## 8. Avenues for improvement (ranked by gain per effort)

| # | Change | Gain | Effort | Results change? |
|---|---|---|---|---|
| 1 | Lazy recording: keep the k-Wave output on disk (HDF5/memmap), read per frame, drop it from the pickle | RAM ÷ (N×F) per worker; no chunking | small–medium | no |
| 2 | Bubble blocks in the bubble stage (fixed block size) | RAM per worker bounded (86 GB → a few GB at 10 000) | small | no (same numbers, different batching) |
| 3 | Multithreaded FFT (`scipy.fft` with `workers`, or MKL/pyFFTW) in the receive propagation | 4–8x on 80 % of the CPU bubble stage | small | float-level only |
| 4 | Region / vessel-mask transmit-field cache (beam library) with arrival windowing and resampling | k-Wave once per setup; N and F decoupled; reusable across datasets | medium | lossless steps no; float16 / spatial decimation yes (options) |
| 5 | Record bubble voxels for the one-way time only (the transducer keeps the round trip) | recording ÷1.9 | small | no |
| 6 | Runner: CPU worker pool feeding shared GPUs; frame ranges and cache path in the CLI; transmit runs on separate GPUs | near-linear scaling with GPUs and cores; multi-node | medium | no |
| 7 | GPU mass source and batched bubble ODE (CuPy DOPRI5) | removes the CPU bound on GPU runs (×3–5 more) | medium–large | float-level |
| 8 | Cheaper receive: only in-band frequency bins, fewer integration points per element (`IntegrationDensity`), precomputed element responses / Green's function tables, lower RF sampling | 5–10x on the dominant cost | medium | small, validate |
| 9 | Grid presets: domain fitted to the imaging region, PPW 4–6 and CFL 0.3–0.5 after a validation study | k-Wave up to 5x and a smaller cache | small (study) | yes, validate |
| 10 | Analytic transmit field for homogeneous datasets; 2.5D plane mode | no k-Wave | medium | yes (documented physics limits) |

Items 1–3 and 5 are native improvements that keep the "matlab" results (D-41) and could land before or
with 1.1. Items 4, 6 and 7 are the 1.1/1.x performance milestone. Items 8–10 need validation runs and
developer decisions on accuracy versus speed.

### 8.1 Items 1, 2, 3 and 5 implemented (2026-12-04)

What changed (results bit-equal to the code before, on CPU, checked on both cases below and in the
unit tests):

- **1 + 5, lazy one-way recording.** `jobs.run` writes the first k-Wave run of each pulse to
  `cache/recording/first_<k>_{mb,trans}.npy` (`acoustic.recording`): bubble voxels for the
  one-way window `Nt1` only, transducer voxels for the round trip. The k-Wave output is read in
  time blocks (it is compressed per time step) and transposed through row-major tiles with
  bounded memory (256 MB blocks). Workers read only their frame's rows (plain reads, no memory
  map) and `context.pkl` no longer holds the recording. `main_RF` keeps it in memory, trimmed.
- **2, bubble blocks.** `SimulationParameters.BubbleBlockSize` (0 or absent: a quarter of the
  available RAM, divided by the workers). Blocks are runs of the radius order, rounded down to a
  multiple of `BatchSize`, so the ODE batches don't change (also with `step_control="shared"`).
  The ODE input stays one interpolation product over all bubbles: a product with fewer columns
  can change the last bit (BLAS), and the adaptive ODE steps amplify that to about 1e-4 of the
  mass source (seen with float64 data in review). With blocks the output interpolation may still
  differ in the last bit for float64 data (≤ 1e-14 × max); float32 (k-Wave data) was bit-equal.
- **3, threaded receive propagation.** Profiling the P4-1 bubble stage showed the per-bubble
  gather/accumulate onto the 43 865 transducer voxels (1.3 GB per bubble) costs about 3x the FFT.
  The gridded CPU path now splits the Green's function, FFT and gather/accumulate into row blocks
  on a thread pool (`numerics.parallel`, the worker's thread budget). NumPy's FFT is used:
  `scipy.fft` with `workers` is not bit-equal to it (different pocketfft build). Row splits are.

Corrections to sections 2 and 5: the bubble stage needs about 24 B per bubble per microbubble
sample in a block, plus 4 B per sample for every bubble (the ODE input), plus a fixed working set of about 130 MB (tracemalloc on P4-1: 133 MB at 15 bubbles, 167 MB
at 400, 116 MB at 400 in blocks of 30). That is about 0.45 MB per bubble, not 8.6 MB (the old
estimate constant had absorbed other per-bubble arrays), so 10 000 bubbles need about 4.5 GB
without blocks. The mass source uses the `Nt1` sensed samples (19 069 at 250 MHz here), not `Nt2`.
`pyproteus estimate` now lists the recording on disk, the rows of one frame in RAM, one bubble block
and the bubble echo at the transducer voxels.

Measured on the Apple M5 Pro (`tools/perf/memory_benchmark.py`: shared stage, then a fresh
worker process loading `context.pkl` and computing frames 1–2; k-Wave replayed from a cache so both
code versions see the same output). Other jobs were running k-Wave on the same machine, so
times are indicative (±30 %).

| P4-1, 100 bubbles × 1000 frames, 3DC (143 607 sensor voxels, Nt 7593, Nt1 3967) | before | after |
|---|---|---|
| `context.pkl` | 7.7 GB | 3.3 GB (the rest is the medium arrays, 2.8 GB) |
| recording on disk | in the pickle (4.4 GB) | 2.9 GB (`cache/recording`) |
| shared stage peak RSS (k-Wave input writing ≈ 13 GB in both) | 11.6 GB | 15.3 GB (writer: +2.4 GB at 512 MB blocks; now 256 MB) |
| worker RSS after loading the context | 7.8 GB | 3.5 GB |
| worker peak RSS (frames 1–2) | 21.1 GB | 17.2 GB |
| bubble stage per frame (18 threads) | 35 s / 30 s | 24 s / 15 s |
| same, `--threads 1` | | 32 s / 27 s |
| RF of frames 1–2 | | bit-equal |

The shared-stage peak needs care: before the change the old run's k-Wave took 1.9 h while other
jobs compressed memory, after it the output was replayed; the transpose itself costs about two
blocks.

| Small case (synthetic pipe, 40 bubbles × 20 frames, 3591 sensor voxels, Nt 428) | before | after |
|---|---|---|
| `context.pkl` | 6.7 MB | 0.63 MB + 4.4 MB recording |
| shared stage peak RSS | 263 MB | 264 MB |
| worker peak RSS (4 frames) | 432 MB | 447 MB |
| RF of frames 1–4 | | bit-equal |

Synthetic bubble stage on the P4-1 grid (`tools/perf/bubble_stage_bench.py`, 100 bubbles, no
k-Wave): 56 s before, 20 s after (18 threads), 30 s in blocks of 15 (each block recomputes the two
sinc matrices, about 1.5 s); output bit-equal in all three.

Still open: the per-worker peak is now dominated by the transducer arrays (first-run transducer
rows, bubble echo and `sensor_weights @ p`: 1.3 + 2.7 + 5 GB at P4-1) and the medium arrays in the
pickle; items 4, 6 and 7 are unchanged.

## 9. Validation needed before changing the grid or the cache

- PPW 4 / 6 / 8 and CFL 0.3 / 0.5 on the P4-1 case and on the renal tree. Compare the transmit field at the
  bubbles (peak, spectrum up to the second harmonic), the bubble response, the RF (relative to max) and a
  DAS image.
- Elevation ±8 / ±10 / ±14 mm. Compare the field at bubbles in and out of the slice.
- Cache compression: windowing and resampling (expect lossless within the band), float16, spatial
  decimation. Compare the RF against an uncompressed run.
- Analytic transmit versus k-Wave in a homogeneous medium at 100 / 200 / 400 kPa (harmonics).

## 10. Reproduce and calibrate on a target machine

```bash
python tools/perf/random_ground_truth.py 1000 1000 gt1000.h5 tools/perf/p41_random_100.toml
```

```bash
pyproteus estimate tools/perf/p41_random_100.toml --ground-truth gt1000.h5
```

Set `Microbubble.Number` to the bubble count of the ground truth, and `Solver = "3DG"` for the GPU (the
estimate then times k-Wave on that GPU). `tools/perf/cost_model.py` holds the model behind the figure;
replace its per-machine constants with the calibrated values.
