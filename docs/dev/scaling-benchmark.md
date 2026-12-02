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
