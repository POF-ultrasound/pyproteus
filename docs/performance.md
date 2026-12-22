# Performance

This page has measurements of the current version only. Timings of complete runs on a GPU will be added once they have been measured
on a free machine. For your own case, use [`pyproteus estimate`](CLI.md#estimate).

## What costs time

<div class="wide" markdown>
![Bubble stage time against bubbles and threads, and the time to track 100 bubbles with three integrators](assets/figures/runtime-light.svg#only-light)
![Bubble stage time against bubbles and threads, and the time to track 100 bubbles with three integrators](assets/figures/runtime-dark.svg#only-dark)
</div>

- **k-Wave** runs once per pulse, whatever the number of bubbles or frames (hybrid simulation). Its cost follows the number of grid points
  and time steps.
- **The bubble stage** runs for every frame and pulse and grows in proportion to the number of bubbles. With many bubbles or frames it
  dominates.
- **More threads help the bubble stage up to about 4.** After that, use [workers](guide/hardware.md#workers), which split the frames.
- **Bubble tracks** take little time. The default integrator is about ten times faster than PROTEUS's `ode23` used one bubble at a time.

Measured on 22 December 2026 on an Apple M5 Pro (18 cores) that was also doing other work, best of two runs. Bubble
stage: P4-1 probe, CPU, MATLAB-compat build, one frame and pulse, without k-Wave. Tracks: renal tree, 40 frames, two pulses.

```bash
python tools/perf/bubble_stage_bench.py tools/perf/p41_random_100.toml 100 out.npy --threads 16
python tools/m4/streamline_study.py GEOMETRIES renal_tree --no-matlab --compare 100
```

## k-Wave on CPU and GPU

| Solver | Behaviour measured on a 2.6-million-point grid |
|---|---|
| CPU (`"3DC"`) | 16 threads are 9.3 times faster than one; nearly ideal up to 4 |
| GPU (`"3DG"`) | 3 ms per time step; the number of CPU threads makes no difference |

Source: [benchmark record](https://github.com/POF-ultrasound/pyproteus/blob/main/docs/dev/scaling-benchmark.md).

## Memory

For a large case (P4-1, 100 bubbles, 1000 frames, CPU), one worker holds 3.5 GB after loading and peaks at 17 GB. Each further worker adds
its own share, so memory often limits the number of workers. `pyproteus estimate` prints how many fit. Source:
[scaling study, section 8.1](https://github.com/POF-ultrasound/pyproteus/blob/main/docs/dev/performance-scaling.md).
