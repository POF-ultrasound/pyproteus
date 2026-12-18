# Numerics helpers

`pyproteus.numerics` holds every operation where NumPy or SciPy silently differ from MATLAB: rounding halves,
stable sorting, interpolation outside the data range, column-major indexing, symmetric inverse FFTs, `hilbert`
along columns, `convn` centring, exact `sind`/`cosd` at multiples of 90°, and MATLAB's MT19937 random stream. It
also holds the clean-room ODE solvers (Dormand–Prince `ode45`, Bogacki–Shampine `ode23`, batched `ode23_batch`),
the tracer integrators (`cell_crossing`, `rk4_cfl`) and the thread pool of `numerics.parallel`.

Conventions: indices are 0-based, linear indices follow MATLAB's column-major order, `axis=None` means MATLAB's
default dimension (first non-singleton axis), and functions keep MATLAB names in snake_case.

## Rules

- Outside `src/pyproteus/numerics/`, never use bare `np.round` (or `round()`/`.round()`), `sort`/`argsort`
  without `kind="stable"`, or `np.interp`. `tools/check_bans.py` rejects them in CI and pre-commit; a line can
  opt out with `# bans: allow` and a reason.
- MathWorks toolbox source (`ode45.m`, `interp1.m`, ...) and k-Wave MATLAB source (LGPL) are never translated:
  the helpers are written from documented behaviour and published methods (D-5, D-12).
- Standard NumPy/SciPy routines are used wherever they meet the comparison class (D-14, D-15).

The full MATLAB → NumPy trap table and the MATLAB → Python name table are in
[CONTRIBUTING.md](https://github.com/POF-ultrasound/pyproteus/blob/main/CONTRIBUTING.md#matlab--numpy-semantics-checklist);
each helper's oracle status is in [PARITY.md](../PARITY.md#numerics-helpers). API:
[`pyproteus.numerics`](../api/numerics.md).

In 1.1 the helpers stay where MATLAB semantics are part of the documented behaviour; internal uses move to plain
NumPy idioms ([PARITY.md → compat inventory](../PARITY.md#compat-inventory), "MATLAB semantics").
