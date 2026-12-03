# Scaling benchmark and estimate check

`tools/bench/scaling.py` measures, on one node with a fixed CPU list (and optionally one GPU):

1. **k-Wave seconds per step vs threads** (the calibration code of `pyproteus estimate`, pinned with `taskset`).
2. **Run stages vs workers** at a fixed CPU budget: shared stage (grid, medium, transmit k-Wave runs; serial),
   frame jobs (bubble stage; split over workers), merge; peak host RAM (process tree) and peak GPU memory;
   RF of every worker count compared with the 1-worker run (≤ 1e-5 × max).
3. **Estimate vs measured**: host RAM, GPU memory, k-Wave time, bubble time and total, as measured / estimate.

Reading the stages: workers only split the frame jobs. The shared stage (including the k-Wave transmit runs)
runs once, before the workers start, so a case dominated by k-Wave cannot speed up with `--workers`; check the
"jobs" speedup, not the total.

```bash
# CPU, 16 pinned CPUs, synthetic pipe case with enough frames/bubbles for the bubble stage to matter
python tools/bench/scaling.py --out bench_cpu --synthetic --frames 48 --bubbles 40 --cpus 0-15
# one GPU plus a few CPUs: workers share the device
python tools/bench/scaling.py --out bench_gpu --synthetic --frames 48 --bubbles 40 --cpus 0-7 --device 0 \
    --threads-list 1,2,4,8 --workers-list 1,2,4
# a real case instead (settings and ground truth of a bundle)
python tools/bench/scaling.py --out bench_real --settings settings_gpu.toml --ground-truth ground_truth.h5 --cpus 0-15 --device 0
```
Stages: `--stages estimate,kwave,workers` (default all). Output: `report.json`, `report.md`. Run it on an idle
node (no other job on the pinned CPUs or the GPU), otherwise the numbers measure the neighbours.
RAM and GPU peaks are only recorded on Linux with `nvidia-smi`; on macOS those columns read n/a.

## Results so far (first node)
- k-Wave on the real renal grid (2.6 M points): 9.25× at 16 threads (efficiency 0.58; ≈ 1.0 up to 4). The 72×48×50 smoke-test grid does not scale with threads at all (too small).
- Unpinned runs on a shared 64-CPU node were ~11× slower per step than pinned runs (the binary took all 64 threads): pin with `taskset`.
- GPU, frame jobs: 4 workers × 4 threads is 5.9× faster than 1 worker × 16 threads (the bubble stage does not use many threads well); per-worker host RAM 0.75–1.1 GB, device 0.25 GB.
- `estimate` before the fix: time 4–16× too high (4/12-step k-Wave slope and a cold first bubble-stage call), RAM 3× and GPU memory 6.7× too low (no CUDA context). After: k-Wave slope from 10/40 steps, best of 2; bubble stage with a warm-up and a least-squares fit over 4/8/16 bubbles; `CUDA_CONTEXT_BYTES` and `CUDA_HOST_BYTES` added. On the Mac: measured / estimate 1.6 (was 4.7); the node numbers need a rerun of the benchmark.

Bundle cases need the geometry folder: `export PYPROTEUS_GEOMETRIES_PATH=<bundle>/geometries` before running the benchmark on `--settings` of a bundle. A failing run now prints the last log lines instead of reporting nan.

First GPU benchmark on the node (renal_ci, synthetic) was polluted by other jobs on the same GPU; only these held: memory (host 1.2–1.6×, device within 0.9–1.7× of the estimate) and k-Wave stage estimate 10× too high on the GPU (a run has ~1 s of start-up noise; with a 30-step span at ~6 ms/step that is a 5× error). `estimate` now lengthens the longer calibration run (×4 until it adds ≥ 3 s, capped at the real step count). Rerun on an idle GPU pending.

## Results on the shared GPU node (final, idle-flagged runs)
The node is shared, so run-to-run variation of 1.3-3x is normal; these are the best available numbers.
- Estimate vs measured, idle node, 16 CPUs, 1 GPU (measured / estimate): pipe_full total 1.18 (1 interaction) and 1.75 (0 interactions); renal_ci 1.58; host RAM 1.3-1.7; GPU memory 1.3-1.7. Estimates are low: use them as a floor.
- GPU k-Wave does not scale with CPU threads (renal_ci: 3 ms/step at 1, 4 and 16 threads); CPU k-Wave on the real renal grid reaches 9.25x at 16 threads.
- Workers (pipe_full, 405 bubbles, 10 frames, 16 CPUs): frame jobs 1.64x at 2 workers, 2.43x at 4 (total 1.60 / 2.36); RF identical for every worker count. Memory grows linearly (4 workers: 15.7 GB RAM, 8.6 GB GPU). `estimate` prints the expected time for 2 and 4 workers with `WORKER_EFFICIENCY = 0.75` of the ideal split.
- Bubble-bubble interactions (`NumberOfInteractions` 1 -> 0) cut pipe_full's frame jobs by 19%; the bubble stage is ~95% of the run, so it is the cost to work on. The 0-interaction bubble-stage estimate is 1.77x low (open).
- The shared stage (k-Wave first runs) varied 103-186 s for the same work depending on node load.
