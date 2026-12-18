# Install

pyproteus needs Python 3.11 to 3.13. CPU runs work on Linux, Windows and macOS (Apple Silicon: CPU only);
NVIDIA GPUs (CUDA) on Linux and Windows. It is not on PyPI yet (planned for 1.1): install it from the
repository.

```bash
git clone https://github.com/POF-ultrasound/pyproteus.git && cd pyproteus
conda env create -f environment.yml          # Python 3.12, NumPy, SciPy, h5py, meshio, k-wave-python 0.6.2, ...
conda activate pyproteus
pip install -e .                             # installs the `pyproteus` command (also `python -m pyproteus`)
```

Optional extras:

| Extra | Install | For |
|---|---|---|
| `cuda` | `pip install -e ".[cuda]"` (or `pip install cupy-cuda12x`) | the GPU solver `3DG` (k-Wave CUDA binary + CuPy propagation) |
| `flow` | `pip install -e ".[flow]"` | flow-mesh readers (VTU, XDMF, Gmsh, ...) through meshio; `pyproteus streamlines --flow` |
| `notebooks` | `pip install -e ".[notebooks]"` | running the [example notebooks](run-modes.md#example-notebooks) |
| `docs` | `pip install -e ".[docs]"` | building this site ([Documentation](../developer/docs.md)) |
| `dev` | `pip install -e ".[dev]"` | tests, linting ([Contributing](../developer/contributing.md)) |

## k-Wave binary

k-Wave runs through k-wave-python's prebuilt C++ binary (version pinned to 0.6.2), fetched on first use. If it
does not start:

- **macOS**: `sh tools/tracer_bullet/setup_libs.sh` (or `brew install fftw hdf5 zlib libomp`) and
  `PYPROTEUS_KWAVE_BINARY=tools/tracer_bullet/bin/kspaceFirstOrder-OMP`.
- **Linux distributions other than Ubuntu 22.04**: `sh tools/m3/setup_linux_libs.sh` and
  `PYPROTEUS_KWAVE_BINARY=tools/m3/bin` (needs glibc 2.35+; the CUDA binary needs an NVIDIA driver 580+).

## Check the install

```bash
python tools/validate_install.py            # about 2 minutes; report in pyproteus_validation_<host>/
```

It runs a small case end to end, including several workers, an interrupted and resumed run and, when present,
the GPU. Then go to [First simulation](first-simulation.md).

*This section was moved here from `docs/CLI.md` ("Install").*
