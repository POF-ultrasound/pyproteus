"""Measured errors of the oracle comparisons for the parity report (D-41, tools/parity_report.py).

While an oracle test runs (``tests/oracle/``), every ``np.testing.assert_allclose``,
``np.testing.assert_array_equal`` and :func:`tests.oracle.helpers.assert_rel` call is
recorded with what it measured and the tolerance it checked; tests with their own
criteria (end-to-end RF, k-Wave fields, bubble classes) call :func:`record`.
``pytest --parity-json FILE`` writes the records of the session, one entry per test
with its outcome. Recording never changes an assertion: the original function runs
afterwards with the same arguments, and a record that cannot be computed is dropped.

A record holds ``kind`` (``"allclose"``, ``"rel"``, ``"equal"`` or ``"custom"``),
``measured`` (the error in the units of the tolerance), ``tolerance`` and ``ratio`` =
measured / tolerance (≤ 1 passes; for ``"equal"`` the fraction of unequal elements,
whose tolerance is 0), plus an optional comparison ``cls`` and a ``label``.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["current", "record", "start", "stop", "wrap_numpy"]

_current: dict[str, Any] | None = None  # {"nodeid": ..., "records": [...]}


def start(nodeid: str) -> None:
    global _current
    _current = {"nodeid": nodeid, "records": []}


def stop() -> dict[str, Any] | None:
    global _current
    out, _current = _current, None
    return out


def current() -> dict[str, Any] | None:
    return _current


def _add(rec: dict[str, Any]) -> None:
    if _current is None:
        return
    for k in ("measured", "tolerance", "ratio"):
        v = rec.get(k)
        if v is not None:
            v = float(v)
            rec[k] = None if not np.isfinite(v) and not np.isinf(v) else v
    if len(_current["records"]) < 2000:  # bound memory on Hypothesis-heavy tests
        _current["records"].append(rec)


def record(
    label: str,
    measured: float,
    tolerance: float,
    *,
    cls: str | None = None,
    unit: str = "",
) -> None:
    """Record a comparison checked by the test itself: ``measured ≤ tolerance`` passes.

    ``cls``: comparison class (ROADMAP §4, e.g. ``"end-to-end RF"``); ``unit`` a short
    note on what the numbers are (``"× max|RF|"``). No-op outside an oracle test.
    """
    if _current is None:
        return
    with contextlib.suppress(Exception):  # recording must never break a test
        _record(label, measured, tolerance, cls, unit)


def _record(label: str, measured: Any, tolerance: Any, cls: str | None, unit: str) -> None:
    measured, tolerance = float(measured), float(tolerance)
    ratio = measured / tolerance if tolerance > 0 else (0.0 if measured == 0 else np.inf)
    _add({"kind": "custom", "label": label, "measured": measured, "tolerance": tolerance,
          "ratio": ratio, "cls": cls, "unit": unit})  # fmt: skip


def _numeric(*arrays: Any) -> list[np.ndarray] | None:
    try:
        out = [np.asarray(a) for a in arrays]
    except Exception:
        return None
    if any(a.dtype.kind not in "biufc" for a in out):
        return None
    return out


def _allclose(actual: Any, desired: Any, rtol: float = 1e-7, atol: float = 0.0, **_: Any) -> None:
    arrs = _numeric(actual, desired)
    if arrs is None:
        return
    a, d = arrs
    a, d = np.broadcast_arrays(a.astype(np.complex128), d.astype(np.complex128))
    ok = np.isfinite(a) & np.isfinite(d)
    if not ok.any():
        _add({"kind": "allclose", "measured": 0.0, "tolerance": 0.0, "ratio": 0.0,
              "rtol": rtol, "atol": atol, "n": int(a.size)})  # fmt: skip
        return
    err = np.abs(a[ok] - d[ok])
    bound = atol + rtol * np.abs(d[ok])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(
            bound > 0, err / np.where(bound > 0, bound, 1), np.where(err > 0, np.inf, 0)
        )
    i = int(np.argmax(ratios))
    scale = float(np.abs(d[ok]).max())
    _add({
        "kind": "allclose", "measured": float(err[i]), "tolerance": float(bound[i]),
        "ratio": float(ratios[i]), "rtol": float(rtol), "atol": float(atol),
        "max_abs": float(err.max()), "max_rel_to_max": float(err.max() / scale) if scale else 0.0,
        "n": int(a.size),
    })  # fmt: skip


def _equal(actual: Any, desired: Any, *_: Any, **__: Any) -> None:
    arrs = _numeric(actual, desired)
    if arrs is None:
        return
    a, d = arrs
    try:
        a, d = np.broadcast_arrays(a, d)
    except ValueError:
        return
    same = (a == d) | (_isnan(a) & _isnan(d))
    n = int(a.size)
    bad = int(n - np.count_nonzero(same))
    frac = bad / n if n else 0.0
    _add({"kind": "equal", "measured": frac, "tolerance": 0.0, "ratio": 0.0 if bad == 0 else np.inf,
          "n": n, "unequal": bad})  # fmt: skip


def _isnan(a: np.ndarray) -> np.ndarray:
    return np.isnan(a) if a.dtype.kind in "fc" else np.zeros(a.shape, dtype=bool)


def rel(err: float, scale: float, rel_tol: float) -> None:
    """Record :func:`tests.oracle.helpers.assert_rel` (``err ≤ rel_tol · scale``)."""
    if _current is None:
        return
    with contextlib.suppress(Exception):
        _rel(err, scale, rel_tol)


def _rel(err: Any, scale: Any, rel_tol: float) -> None:
    scale = max(float(scale), np.finfo(float).tiny)
    measured = float(err) / scale
    ratio = measured / rel_tol if rel_tol > 0 else (0.0 if err == 0 else np.inf)
    _add({"kind": "rel", "measured": measured, "tolerance": float(rel_tol), "ratio": ratio})


def _wrap(fn: Callable[..., Any], probe: Callable[..., None]) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _current is not None:
            with contextlib.suppress(Exception):  # recording must never break a test
                probe(*args, **kwargs)
        return fn(*args, **kwargs)

    wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
    wrapper.__name__ = getattr(fn, "__name__", "wrapper")
    wrapper.__doc__ = fn.__doc__
    return wrapper


def wrap_numpy(monkeypatch: Any) -> None:
    """Record the ``np.testing`` assertions for the duration of one test."""
    monkeypatch.setattr(np.testing, "assert_allclose", _wrap(np.testing.assert_allclose, _allclose))
    monkeypatch.setattr(
        np.testing, "assert_array_equal", _wrap(np.testing.assert_array_equal, _equal)
    )


def write(path: str | Path, entries: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"meta": meta, "tests": entries}, indent=1, allow_nan=True))


def bounded(err: Any, bound: Any, label: str = "", cls: str | None = None) -> None:
    """Record an elementwise check ``err ≤ bound`` (the worst element's ratio)."""
    if _current is None:
        return
    with contextlib.suppress(Exception):
        e, b = np.broadcast_arrays(np.asarray(err, dtype=float), np.asarray(bound, dtype=float))
        if e.size == 0:
            return
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(b > 0, e / np.where(b > 0, b, 1.0), np.where(e > 0, np.inf, 0.0))
        r = np.where(np.isnan(r), np.inf, r)
        i = int(np.argmax(r))
        _add({"kind": "custom", "label": label, "measured": float(e.flat[i]),
              "tolerance": float(b.flat[i]), "ratio": float(r.flat[i]), "cls": cls})  # fmt: skip
