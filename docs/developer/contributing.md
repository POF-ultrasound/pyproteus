# Contributing

The contributor guide is [CONTRIBUTING.md](https://github.com/POF-ultrasound/pyproteus/blob/main/CONTRIBUTING.md)
in the repository: setup, checks, environment variables, oracle tests, porting rules, the MATLAB → NumPy
checklist and the workflow. In short:

```bash
conda env create -f environment.yml && conda activate pyproteus
pip install -e ".[dev]"
pre-commit install
ruff check . && ruff format --check .
python tools/check_bans.py
pytest -m "not oracle and not notebooks"
```

You never need MATLAB: oracle tests skip without it and CI runs everything else.

- One branch per task, a pull request to `main`, CI green before merging.
- Behaviour that differs from MATLAB PROTEUS on purpose is recorded with an id: quirks reproduced for parity in
  [QUIRKS.md](../QUIRKS.md) (`Q-n`), design differences and parity status in [PARITY.md](../PARITY.md).
- Nothing machine-specific in the repository: no personal paths, host names or cluster scripts
  (`tools/check_personal_paths.py` runs on every pull request). Paths come from environment variables.
- Documentation: [Documentation](docs.md).
