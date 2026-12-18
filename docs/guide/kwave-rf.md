# k-Wave and RF

`acoustic.main_RF` turns settings and a ground truth into element RF data. It runs in two phases:
`prepare_rf_run` (grid, medium, transducer, transmit, and the first k-Wave run of each pulse type), then
`simulate_frame` for every frame. `jobs.run` runs the same phases with the frames spread over worker processes
([Hardware](hardware.md)).

## k-Wave backend

k-Wave (k-space pseudospectral solver of the nonlinear wave equation) runs through k-wave-python, behind a thin
adapter (`pyproteus.backends.kwave`). `SimulationParameters.Solver` picks the binary:

| Solver | Runs | Use |
|---|---|---|
| `"3DC"` | k-Wave C++ OpenMP binary on the CPU | default CPU path |
| `"3DG"` | k-Wave CUDA binary, CuPy for pyproteus's own arrays | NVIDIA GPUs |
| `"3D"` | k-Wave in Python (NumPy) | tiny cases only (slow) |

## First run: transmit field and tissue echo

For each pulse type of the pulsing scheme, one k-Wave run covers every frame: the transducer source emits the
pulse, and a binary sensor records at the transducer voxels (the tissue echo, over the round trip) and at the
voxels of the bubbles of all frames (the incident pressure, over the one-way window). pyproteus keeps this
recording on disk, split by use, and each frame reads only its rows (`acoustic.recording`; PROTEUS holds it
whole in memory).

## Hybrid simulation

With `SimulationParameters.HybridSimulation = true` (default) the bubble echoes do not go through k-Wave
again (`acoustic.hybrid_simulator`):

1. the incident pressure at each bubble (from the first run) drives the [bubble stage](bubbles.md), which
   returns a mass source per bubble;
2. for `NumberOfInteractions` iterations, the mass sources are radiated from bubble to bubble with the
   Green's function of the homogeneous, attenuating medium (exact distances) and added to the incident
   pressure (multiple scattering), and the bubbles are solved again;
3. the final mass sources are radiated to the transducer voxels.

The approximation: bubble echoes see the averaged medium, not the tissue inhomogeneities, and no tissue
reverberation of the bubble signal. In the last stage the distances are rounded to the time grid on the CPU in
PROTEUS; the native build uses exact distances on CPU and GPU alike (`exact_cpu_receive`,
[Q-241](../QUIRKS.md#q-241)). `gridded_receive=True` (CLI `--gridded-receive`) keeps the faster rounded path.

## Full simulation

With `HybridSimulation = false` (`acoustic.full_simulator`) the bubble mass sources are added to the transducer
source and propagated by k-Wave through the inhomogeneous medium: one k-Wave run per interaction recording at
the bubbles, then one recording at the transducer. A bubble must not hear its own source in that recording; the
**self-sense** correction removes it:

| `self_sense` | Method |
|---|---|
| `"impulse_response"` (default, D-27) | the self-sensed pressure of each bubble from impulse responses computed once per frame and pulse |
| `"green"` (opt-in) | analytic Green's function |
| `"strict"` | PROTEUS: one small k-Wave run per bubble per interaction (slow) |

How the self-sense delta is evaluated on each local grid is a compat option (`local_self_sense_period`,
[Q-170](../QUIRKS.md#q-170)). Notebook
[`02_full_vs_hybrid`](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/02_full_vs_hybrid.ipynb)
compares the two simulators.

## Element RF

`acoustic.compute_RF` turns the pressure sensed at the transducer voxels into one signal per element: the
pressure is interpolated to the element's integration points, delayed by the lens delays, apodized, summed
with the quadrature weights (in the frequency domain, one inverse FFT per element), and convolved with the
receive impulse response. The tissue echo of the first run and the bubble echoes are added. Each frame of
`rf.h5` holds `rf` (`pulses × elements × time samples`), the sample interval `dt` and the bubbles of each
pulse ([Outputs](outputs.md#rf-file)).

## Precision

As in PROTEUS, the run computes in single precision: the run configuration sets `DATA_CAST` and `DATA_CAST_RF`
from the solver (`"single"`, or `"gpuArray-single"` for `3DG`; `acoustic.setup.SOLVERS`), and k-Wave,
pyproteus's propagation and the RF synthesis then work in float32/complex64 on CPU and GPU. The code paths also
take the double classes (float32 vs float64: ≤ 8.1e-7 in `benchmarks/single_precision.py`).
This is not a compat option.
