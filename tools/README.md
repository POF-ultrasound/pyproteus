# Tools

Scripts around the package. None is needed to run a simulation, except
`kwave_binaries/` on machines where k-Wave does not start.

| Path | For | What |
|---|---|---|
| `kwave_binaries/` | users | libraries and wrappers for the k-Wave programs on Linux and macOS |
| `validate_install.py` | users | checks an install: a small simulation against a stored reference |
| `fetch_geometries.py` | users | downloads the PROTEUS vessel geometries from Zenodo |
| `paper_figures/` | users | reruns figures of the PROTEUS papers |
| `bench/`, `perf/` | developers | run time and memory measurements |
| `real_data/` | developers, MATLAB | whole pipeline on real vessels against MATLAB PROTEUS |
| `kwave_oracle/` | developers, MATLAB | tiny k-Wave cases, MATLAB k-Wave against k-wave-python |
| `validation/` | developers | GPU against CPU, pulsatile flow, streamline and self-sense studies |
| `investigations/` | developers, MATLAB | where delay-and-sum places a point scatterer (`docs/QUIRKS.md`, Q-100) |
| `export_reference/` | developers, MATLAB | writes the frozen MATLAB reference data |
| `convert_data.py` | developers | converts PROTEUS's `.mat` constants to package data |
| `parity_report.py` | developers, MATLAB | writes `docs/parity-report.md` |
| `run_notebook.py` | developers | runs a notebook's code without Jupyter |
| `check_bans.py`, `check_personal_paths.py` | CI | NumPy calls that differ from MATLAB; personal paths |
