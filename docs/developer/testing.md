# Testing tiers

| Tier | Where | Marker | Needs | Runs in |
|---|---|---|---|---|
| Unit and property tests | `tests/unit/` | — | nothing beyond `.[dev]` | CI: PRs on Linux (3.11–3.13), Windows and macOS (3.12); full 3 OS × 3 Python matrix on `main` and weekly |
| MATLAB oracle tests | `tests/oracle/` | `oracle` | MATLAB R2025a, `matlabengine`, the oracle checkout (`PYPROTEUS_ORACLE`) | developer machines; skipped elsewhere |
| Example notebooks | `tests/examples/` | `notebooks` | `.[notebooks]`, the k-Wave binary | CI job `notebooks` (Ubuntu, `PYPROTEUS_EXAMPLES_QUICK=1`) |
| GPU checks | `tests/gpu/` | `gpu` | CuPy and a CUDA device | GPU machines; skipped elsewhere |
| Long runs | anywhere | `slow` | — | on demand |
| Documentation | `mkdocs.yml` | — | `.[docs]` | CI workflow `docs` ([Documentation](docs.md)) |

```bash
pytest -m "not oracle and not notebooks" -n auto     # what the CI test job runs
pytest tests/examples -m notebooks                   # the notebooks
HYPOTHESIS_PROFILE=oracle pytest -m oracle           # with MATLAB
```

Hypothesis profiles (`tests/conftest.py`): `dev` (100 examples), `ci` (300, derandomized), `oracle` (fewer
examples, because MATLAB Engine calls are slow).

## Oracle tests and the parity report

An oracle test sends the same inputs through the MATLAB Engine and through pyproteus and compares the outputs in
the comparison class of the quantity ([MATLAB-compat build](../matlab-compat/index.md#parity-and-comparison-classes)).
Inputs are chosen to hit the traps: ties at .5, equal values, odd and non-square shapes, single elements,
out-of-range queries. One MATLAB engine is shared by the test session; tests run with `compat="matlab"`.
`pytest --parity-json FILE` records every comparison, and `tools/parity_report.py` turns a full oracle run into
the [parity report](../parity-report.md).

Frozen MATLAB reference outputs (HDF5, fetched with pooch, [Reference data](../REFERENCE_DATA.md)) let parity be
checked without MATLAB; their publication on Zenodo is a 1.1 item.

## After parity (1.1)

The oracle tests are archived and stop gating changes. CI then checks pyproteus on its own terms: analytical cases
(free-field Green's function, Rayleigh–Plesset linear resonance, point-source k-Wave vs analytical, DAS
point-spread function), convergence with grid spacing, unit and property tests, CPU vs GPU agreement, and its own
frozen regression outputs ([ROADMAP §4](../ROADMAP.md#4-parity-method)).
