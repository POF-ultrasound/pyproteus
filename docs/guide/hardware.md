# Hardware, GPU and workers

## Where each part runs

<div class="wide" markdown>
![Main process and workers run on the CPU, CuPy arrays and the k-Wave CUDA binary on the GPU, and all exchange files through the run folder on disk](../assets/figures/hardware-light.svg#only-light)
![Main process and workers run on the CPU, CuPy arrays and the k-Wave CUDA binary on the GPU, and all exchange files through the run folder on disk](../assets/figures/hardware-dark.svg#only-dark)
</div>

| Part | CPU (`Solver = "3DC"`) | NVIDIA GPU (`Solver = "3DG"`) |
|---|---|---|
| k-Wave | C++ OpenMP binary | CUDA binary |
| Green's-function propagation, RF synthesis | NumPy, threaded over row blocks | CuPy |
| Bubble ODEs, streamlines, DAS | NumPy | NumPy |

CPU runs work on Linux, Windows and macOS (Apple Silicon included); the GPU path on Linux and Windows with CuPy
(`pip install -e ".[cuda]"`) and an NVIDIA GPU. `SimulationParameters.DeviceNumber` picks the GPU of an
in-process run. On the GPU the hybrid receive distances are exact; on the CPU they are rounded to the time grid
in the MATLAB-compat build and exact in the native build ([k-Wave and RF](kwave-rf.md#hybrid-simulation)).

## Workers

`pyproteus run --workers N` (`jobs.run(workers=N)`) runs the shared stage once (grid, medium, the first k-Wave
run of each pulse), then splits the frames into `N` contiguous ranges, one process each. CPU workers share the
cores: each gets `cores // N` threads for k-Wave, OpenMP, BLAS and the receive propagation. `--devices 0,1` runs
one worker per GPU (`CUDA_VISIBLE_DEVICES`). The RF does not depend on `N`. Details:
[Command line → Workers and devices](../CLI.md#workers-and-devices).

Thread count of pyproteus's own NumPy work (`numerics.parallel`): `set_num_threads`, else
`PYPROTEUS_NUM_THREADS`, else `OMP_NUM_THREADS` (set per worker by the job runner), else the CPUs available.
Results are equal for any thread count. Measured times: [Performance](../performance.md).

## Memory and time estimate

`pyproteus estimate` (`pyproteus.estimate.estimate`) computes the memory of a run from the settings (k-Wave grid
with PML, sensor masks, the first-run recording on disk, one bubble block, the RF; exact bubble voxels with a
ground truth) and times a short calibration run on this machine, then says how many workers fit in RAM. Use it
before long runs ([Command line → estimate](../CLI.md#estimate)).

The bubble stage works in blocks of bubbles (`SimulationParameters.BubbleBlockSize`, sized from the free RAM
when 0 or absent) and the first k-Wave run is kept on disk, so memory stays bounded for many bubbles and frames.

## Checking an install

`python tools/validate_install.py` runs a small case through every path available on the machine (CPU, workers,
resume, GPU) in about two minutes ([Install](../getting-started/install.md#check-the-install)).
