# k-Wave comparison with MATLAB

Checks that k-wave-python 0.6.2 reproduces MATLAB k-Wave 1.4.1 on tiny
PROTEUS-style hybrid cases. The row-order and source-scaling mapping it found
now lives in the package (`pyproteus.backends.kwave`); this folder imports
it from there and keeps the cases and the MATLAB runner,
which `tests/oracle/test_kwave_backend.py` reuses. Findings: BUGS.md
B-10 to B-14 and `docs/dev/LOG.md` (2026-11-20).

| File | Purpose |
|---|---|
| `cases.py` | the cases (37×29×23, asymmetric masks): pressure (linear array), velocity `ux`+`uy` (curved array), velocity `ux` only, mixed velocity + pressure sources, pressure with `alpha_mode='no_dispersion'`, `Nt == n_sensor` recording `p`/`p_max`/`p_min` |
| `runners.py` | runners: MATLAB `kspaceFirstOrder3DC` via the engine, k-wave-python `kspaceFirstOrder()` `cpp`/`python` and legacy API (mapping from `pyproteus.backends.kwave`); HDF5 input diff |
| `run_kwave_matlab.m` | MATLAB side, options as PROTEUS `run_simulation.m`; returns every recorded field |
| `run_comparison.py` | runs everything, writes `data/` (gitignored): k-Wave HDF5 files, `kwave_oracle_reference.h5`, `report.md` |

## Setup (macOS arm64)

MATLAB k-Wave 1.4.1 ships no macOS arm64 binary. Both sides use, through the
wrapper in `tools/kwave_binaries/bin/macos`, the binary
k-wave-python downloads (`kspaceFirstOrder-OMP` v1.4.1), which links Homebrew
paths. Either `brew install fftw hdf5 zlib libomp`, or (no system change):

```bash
tools/kwave_binaries/setup_macos.sh
```

Then (MATLAB needs to run outside a sandboxed shell):

```bash
python -m pytest tests/oracle/test_kwave_runners.py
```

```bash
python tools/kwave_oracle/run_comparison.py
```

`KWAVE_MATLAB_PATH` overrides the MATLAB k-Wave folder (default: the
sibling checkout `../PROTEUS/external/k-wave/k-Wave`).

## Licensing

k-Wave MATLAB (LGPL) and k-wave-python (LGPL) are called, never copied or
translated. The additive source scaling factors come from the k-Wave User
Manual 1.1 (time-varying sources) and k-wave-python's documented python-solver
scaling (citing Cox et al., IEEE IUS 2018); they match MATLAB's input files bit
for bit.
