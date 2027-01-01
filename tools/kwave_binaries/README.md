# k-Wave binaries: runtime libraries and wrappers

pyproteus runs the k-Wave C++ programs that k-wave-python downloads. On some
machines these programs do not start because system libraries are missing. The
scripts here put the libraries in a separate folder next to this file, without
changing the system or your Python environment. Both need `conda`.

| System | Run once | Then set `PYPROTEUS_KWAVE_BINARY` to |
|---|---|---|
| Linux (CPU, CUDA) | `sh tools/kwave_binaries/setup_linux.sh` | `tools/kwave_binaries/bin/linux` |
| macOS, Apple Silicon (or `brew install fftw hdf5 zlib libomp`, no setting needed) | `sh tools/kwave_binaries/setup_macos.sh` | `tools/kwave_binaries/bin/macos/kspaceFirstOrder-OMP` |
| Windows | nothing | not needed |

Use an absolute path if you start pyproteus from another folder. Linux needs
glibc 2.35 or newer; the CUDA program needs NVIDIA driver 580 or newer.

Check the result with `python tools/validate_install.py`.

The wrappers in `bin/` only add the libraries to the search path and start the
real program. They read `KWAVE_LIBS` (library folder), `KWAVE_PYTHON` (a Python
with k-wave-python) and `KWAVE_BINARY_DIR` (Linux) or `KWAVE_BINARY` (macOS).
