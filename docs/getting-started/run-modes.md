# Run modes

| Mode | Python | Command line | Output |
|---|---|---|---|
| **Hybrid RF** (default): k-Wave for the tissue and the transmit field at the bubbles, bubble echoes propagated analytically | `acoustic.main_RF` with `SimulationParameters.HybridSimulation = true` | `pyproteus run` | `rf.h5` |
| **Full RF**: bubble echoes propagated by k-Wave as mass sources | `main_RF` with `HybridSimulation = false` | `pyproteus run` (same switch in the settings) | `rf.h5` |
| **Pressure field**: peak pressure maps of the full transmit, mechanical index | `acoustic.main_pressure_field` | `pyproteus run --mode pressure-field` | `pressure_maps.h5` |
| **Many frames, workers, GPUs** | `jobs.run` (`plan`, `merge`) | `pyproteus run --workers N --devices 0,1` | run folder |
| **Single bubble** (no k-Wave): radius and echo of one bubble | `microbubble.single_bubble_response` | — | arrays |
| **Delay-and-sum images** from RF | `reconstruction.das_reconstruction`, `das_reconstruction_general` | — | image arrays |

What each stage computes: [User guide](../guide/index.md). Hybrid vs full: [k-Wave and RF](../guide/kwave-rf.md).

## Example notebooks

One notebook per mode, on a tiny case that runs on a laptop CPU in seconds to minutes (`pip install -e
".[flow,notebooks]"`, start Jupyter from `examples/`). The table and run notes are in
[`examples/README.md`](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/README.md).

| Notebook | Shows |
|---|---|
| [01_hybrid_rf](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/01_hybrid_rf.ipynb) | vessel STL + CFD mesh → ground truth → `main_RF` (hybrid) → DAS |
| [02_full_vs_hybrid](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/02_full_vs_hybrid.ipynb) | `HybridSimulation = false` vs `true`: run time and what the hybrid approximation leaves out |
| [03_pressure_field](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/03_pressure_field.ipynb) | peak pressure maps of plane, focused and steered transmits, mechanical index |
| [04_das_and_pulsing](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/04_das_and_pulsing.ipynb) | pulsing schemes, the two beamformers, nearest vs linear interpolation, a hand-made `GroundTruth` |
| [05_single_bubble](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/05_single_bubble.ipynb) | one bubble: radius and echo vs pressure, shell models, size and resonance |
| [06_running_at_scale](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/06_running_at_scale.ipynb) | the command line: settings, streamlines, estimate, workers, resume, merge, `--compat native` |
| [streamlines](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/streamlines.ipynb) | the PROTEUS voxel-grid bubble tracker and its integrators |
| [end_to_end](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/end_to_end.ipynb) | notebook 01 on the real renal-tree geometry (downloads 0.56 GB) |
| [paper_figures](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/paper_figures.ipynb) | PROTEUS paper figures |
