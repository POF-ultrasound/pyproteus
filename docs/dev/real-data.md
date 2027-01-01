# 1.0: full pipeline vs MATLAB on real data (piece B)

Geometry → streamlines → `main_RF` → DAS, MATLAB PROTEUS (oracle 8d37938) and pyproteus on the same
settings, per stage against the D-13 classes. Case scripts `tools/real_data/` (`cases.py`, `run_case.py`,
`pipe_geometry.py`), tests `tests/oracle/test_real_data.py` (slow), built on the M4 case
(`tools/real_data/pipeline_case.py`).

## Geometries
- **Renal tree** (rat renal branch, Zenodo 10573662, `renal_tree/`): shipped; 9L-D transducer, 5.3 MHz (paper Fig. 11b).
- **Brain**: the record holds a *mouse* brain arteriole (`mouse_brain/`; vessel bounding box 0.3 × 0.3 × 1.2 mm), not a rat brain; L22-14v, 18 MHz (paper Fig. 11c).
- **Pipe**: the record has no pipe. `tools/real_data/pipe_geometry.py` writes one in the PROTEUS folder format (`vtu.mat`, `inlet.mat`, `GeometryProperties.mat`, STL; voxelised cylinder 1.2 mm × 8 mm, Poiseuille 0.1 m/s), read by both codes unchanged. P4-1, 2.5 MHz (paper Fig. 11a is a CFD pipe of 25 000 bubbles; this is the scaled-down analogue).
- Nothing was downloaded for this piece: both `vtu.mat` files were already in `pyproteus-geometries/`.

DAS was run with `proteus_compat=True` (axes and apodisation as PROTEUS); the default D-21 mode gives identical images on these cases (same axes, same numbers).
The M4 regression `tests/oracle/test_pipeline.py` was rerun after the helper changes (passes).

## Cases (`tools/real_data/cases.py`)
| Case | Transducer | Box (cube) | PPW | Bubbles | Frames | Scheme | Hybrid |
|---|---|---|---|---|---|---|---|
| `renal_ci` | 9L-D, 32 el | 6 mm | 4 | 120 (≈46 in the box) | 3 | pulse inversion | yes |
| `brain_ci` | L22-14v, 32 el | 1.6 mm | 4 | 40 | 3 | pulse inversion | yes |
| `pipe_ci` | P4-1, 32 el | 6 mm | 4 | 60 | 3 | pulse inversion | yes |
| `renal_full` | 9L-D, 96 el | 10 mm | 6 | 500 | 10 | pulse inversion | yes |
| `brain_full` | L22-14v, 128 el | 2 mm | 6 | 100 | 10 | pulse inversion | yes |
| `pipe_full` | P4-1, 96 el | 8 mm | 6 | 300 | 10 | pulse inversion | yes |

The box (vessel frame) is placed where most bubbles are (`find_center`, `cell_crossing` run); the mesh cell (unit of the ground-truth error) is 6 µm for the renal tree, 0.128 µm for the brain, 40 µm for the pipe. The
renal M4 small case (4 elements, PPW 3, 40 bubbles) is the smallest of this series.

## Results (the development Mac, CPU, `renal_ci` 482 s, `brain_ci` 1417 s, `pipe_ci` 267 s)
| Stage | Class | renal_ci | brain_ci | pipe_ci |
|---|---|---|---|---|
| Ground truth positions (cells of the mesh) | 1e-9 m (D-42), same stream numbers/radii | 6.6e-13 cells (4e-18 m) | 3.2e-3 cell = 4.1e-10 m (one value, B-321) | 2.2e-13 cells (9e-18 m) |
| RF total, max over frames/pulses | 1e-3 × max (D-24) | 5.6e-7 | 7.0e-7 | 4.4e-7 |
| Transmit-only RF | 1e-5 | 4.4e-7 | 7.0e-7 | 5.5e-7 |
| RF bubble part (RF − transmit-only), × total RF max | 1e-3 (D-42) | 4.4e-7 | 3.5e-7 | 2.4e-7 |
| same, relative to the bubble part (diagnostic, B-320) | none | 1.9e-3 | 1.2e-3 | 1.3e-4 |
| Bubbles in the grid per frame/pulse | equal | 46–48, equal | 40, equal | 60, equal |
| DAS, MATLAB RF through both beamformers (linear image) | 1e-6 (D-18) | 5.8e-8 | 6.4e-8 | 1.1e-7 |
| DAS end to end (pyproteus RF → pyproteus DAS vs MATLAB) | none (bound 1e-2) | 2.9e-4 | 6.1e-3 | 3.3e-4 |

The bubble echoes are 3.1e-4 (renal), 3.7e-4 (brain) and 2.0e-3 (pipe) of the total RF: the bubble-part diagnostic is worst where the bubble signal is weakest.

Closed by D-42: **B-320** (the bubble part is gated relative to the total RF max, 2.4–4.4e-7 against 1e-3; the bubble-relative figure, 1.2–1.9e-3 on renal and brain, is a diagnostic: it is the k-Wave stage's ≈ 5e-7 × max floor divided by the bubble fraction 3e-4; binary repeatability explains 1–2e-7 of the floor) and **B-321** (ground-truth class 1e-9 m; brain 4.1e-10 m).

Running the cases on another machine without MATLAB: `tools/real_data/bundle.py` (settings, ground truth, STL, reference RF), `tools/real_data/run_case.py --prepare-only`, `tools/real_data/compare_rf.py`.

## Running (commands)
The MATLAB engine does not start inside a sandboxed shell. `PYPROTEUS_GEOMETRIES_PATH` = folder with `renal_tree/`, `mouse_brain/`.
```bash
PYTHONPATH=src:. python tools/real_data/run_case.py renal_ci /tmp/real_data       # ≈ 8 min on an M-series Mac
PYTHONPATH=src:. python -m pytest tests/oracle/test_real_data.py -m slow -s  # the three ci cases
```
Large variants for the cluster (MATLAB + k-Wave there, GPU solver for both codes is a separate
run: set `Solver = '3DG'` in the settings, the exact-receive default applies; the pyproteus half
alone is `pyproteus run` on the written settings):
```bash
PYTHONPATH=src:. python tools/real_data/run_case.py renal_full /scratch/real_data --frames 10
PYTHONPATH=src:. python tools/real_data/run_case.py brain_full /scratch/real_data
PYTHONPATH=src:. python tools/real_data/run_case.py pipe_full  /scratch/real_data
```
Each writes `<work>/<case>/<case>_result.json` (all numbers above, timings per stage) and
`<case>_images.npz` (MATLAB and pyproteus DAS images). The `*_full` sizes were not run here and their times are not
estimated (the grids and step counts differ too much between transducers for a scaling from the ci runs; the
brain ci run took 1417 s, the renal 482 s). For orientation, the M3 GPU case ran ≈ 6× faster than the CPU.
