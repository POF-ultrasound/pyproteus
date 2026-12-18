# Example notebooks

One notebook per run mode and use case. Each runs on a laptop CPU in a few minutes on a tiny
case (a synthetic straight vessel, 16–32 elements, 3 points per wavelength, a few bubbles and
frames). Each notebook ends with what to change for real sizes. Nothing is downloaded except
in `end_to_end.ipynb`.

| Notebook | What it shows | Time |
|---|---|---|
| [01_hybrid_rf](01_hybrid_rf.ipynb) | The standard run: vessel STL + CFD mesh → streamlines → ground truth → `main_RF` (hybrid) → DAS image. Settings explained line by line. | ~15 s |
| [02_full_vs_hybrid](02_full_vs_hybrid.ipynb) | `HybridSimulation = false` vs `true` on the same case and tissue: run time, what the hybrid approximation leaves out, when to use each. | ~1 min |
| [03_pressure_field](03_pressure_field.ipynb) | `main_pressure_field` / `pyproteus run --mode pressure-field`: peak pressure maps of plane, focused and steered transmits, mechanical index. | ~40 s |
| [04_das_and_pulsing](04_das_and_pulsing.ipynb) | Pulsing schemes (Standard, pulse inversion, amplitude modulation) on point targets in tissue; `das_reconstruction` vs `das_reconstruction_general`, nearest vs linear interpolation; a hand-made `GroundTruth`. | ~40 s |
| [05_single_bubble](05_single_bubble.ipynb) | One bubble without k-Wave (`microbubble.single_bubble_response`, PROTEUS `main.m`): radius and echo vs pressure, shell models, initial surface tension, size and resonance. | ~5 s |
| [06_running_at_scale](06_running_at_scale.ipynb) | The command line: `settings new/show/validate`, `streamlines`, `estimate`, `run --workers`, interrupt + `status` + resume, `merge`, `--compat native`, `pyproteus.jobs.run`; GPUs (`--devices`), memory and time at real sizes. | ~1.5 min |
| [07_dataset_sweep](07_dataset_sweep.ipynb) | A small deep-learning dataset: `pyproteus sweep` spec (grid + random axes, realisations sharing a transmit run), dry run, resumable run, manifest, `SweepDataset` (RF, DAS images, bubbles) and a PyTorch `DataLoader`. | ~1 min |
| [streamlines](streamlines.ipynb) | The PROTEUS voxel-grid bubble tracker on a synthetic pipe, integrators, the ground-truth file. | ~5 s |
| [paper_figures](paper_figures.ipynb) | PROTEUS paper figures: Part I Fig. 7 (runs here), Fig. 10 (plots GPU runs made with `tools/v1/figures`). | ~5 s |
| [end_to_end](end_to_end.ipynb) | Notebook 01 on the real renal-tree geometry. Needs `python -m tools.fetch_geometries --vtu` (0.56 GB) and `PYPROTEUS_GEOMETRIES_PATH`. | ~30 s |

Times were measured on an Apple M-series laptop.

## Running them

```bash
pip install -e ".[flow,notebooks]"   # meshio for the flow meshes; Jupyter kernel and matplotlib
cd examples && jupyter lab           # or any Jupyter front end (install it separately)
```

Start the notebooks from `examples/`: they import the shared tiny case from
[`example_case.py`](example_case.py), which writes the pipe geometry and the settings. k-Wave
runs through k-wave-python's binary. On macOS, if it cannot find its libraries, set
`PYPROTEUS_KWAVE_BINARY` as described in `docs/CLI.md` ("Install").

Every notebook writes its files to a fresh temporary folder. Commit notebooks without outputs.
CI executes them on Ubuntu (`pytest tests/examples -m notebooks`) with `PYPROTEUS_EXAMPLES_QUICK=1`,
which makes the shared case smaller (thinner PML, 8 elements, fewer bubbles) so the job fits a
small runner; the notebooks as written use the sizes described in them.
