"""Compiled bubble solver (D-46) against the NumPy one, a near-exact solution and its helpers."""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
import pytest

from pyproteus import microbubble as mb
from pyproteus.config.compat import compat_mode
from pyproteus.microbubble import compiled, dynamics
from pyproteus.numerics.interpolation import pchip_slopes
from pyproteus.numerics.parallel import set_num_threads

F0 = 2.5e6
R0 = np.array([1.0e-6, 1.5e-6, 2.5e-6, 2.5e-6, 4e-6])
AMPLITUDES = (50e3, 60e3, 150e3, 400e3, 100e3)  # linear response to strong rupture
MODELS = ("Marmottant", "Segers", "SegersTable")


def _pulse(amplitudes=AMPLITUDES, t_end=4e-6):
    t = np.arange(0, t_end, 1 / 250e6)
    env = np.where(t < 1.2e-6, np.sin(np.pi * t / 1.2e-6) ** 2, 0.0)
    p = np.array(amplitudes)[:, None] * env * np.sin(2 * np.pi * F0 * t)
    return mb.Pulse(t=t, p=p, tq=t, w=2 * np.pi * F0)


def _run(engine, model="Marmottant", R=R0, pulse=None, **kw):
    liquid, gas = mb.get_material_properties()
    shell = mb.get_shell_properties(R, model, 0.02, liquid)
    pulse = _pulse() if pulse is None else pulse
    return mb.calc_bubble_response(liquid, gas, shell, R, pulse, engine=engine, **kw)[0]


def _err(x, ref):
    return np.linalg.norm(x - ref, axis=1) / np.linalg.norm(ref, axis=1)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_as_accurate_as_numpy(model, native, monkeypatch) -> None:
    """Against the NumPy solver at a much tighter tolerance."""
    with compat_mode("native" if native else "matlab"):
        fast, slow = _run("numba", model), _run("numpy", model)
        # not tighter: the Segers fit jumps at the ends of its range, no solver gets past that
        monkeypatch.setattr(dynamics, "REL_TOL", 1e-8)
        monkeypatch.setattr(dynamics, "ABS_TOL", 1e-8)
        ref = _run("numpy", model)
    for name in ("R", "Rdot"):
        a, b, r = (getattr(x, name) for x in (fast, slow, ref))
        if name == "R":
            a, b, r = (v - R0[:, None] for v in (a, b, r))
        assert _err(a, r).max() <= 2e-3
        assert _err(a, r).max() <= 1.5 * _err(b, r).max()


def test_starts_at_rest_and_uneven_times() -> None:
    p = _pulse()
    rng = np.random.default_rng(0)
    t = np.unique(np.append(rng.choice(p.t, 700, replace=False), p.t[[0, -1]]))
    keep = np.searchsorted(p.t, t)
    tq = np.unique(np.append(rng.uniform(0, p.t[-1], 300), [0.0, p.t[-1]]))
    uneven = mb.Pulse(t=t, p=p.p[:, keep], tq=tq, w=p.w)
    a, b = _run("numba", pulse=uneven), _run("numpy", pulse=uneven)
    np.testing.assert_array_equal(a.R[:, 0], R0)
    assert not a.Rdot[:, 0].any()
    np.testing.assert_allclose(a.R, b.R, rtol=1e-3)


def test_result_does_not_depend_on_batch_or_threads() -> None:
    p = _pulse()
    whole = _run("numba")
    try:
        set_num_threads(1)
        np.testing.assert_array_equal(_run("numba").Rdot, whole.Rdot)
    finally:
        set_num_threads(None)
    o = np.array([3, 0])
    part = _run("numba", R=R0[o], pulse=mb.Pulse(t=p.t, p=p.p[o], tq=p.tq, w=p.w))
    np.testing.assert_array_equal(part.R, whole.R[o])


@pytest.mark.parametrize("engine", ["numba", "numpy"])
def test_failures_are_reported_alike(engine) -> None:
    p = _pulse()
    ok = _run(engine)
    bad = p.p.copy()
    bad[1, 300:] = np.nan
    with pytest.raises(mb.BubbleIntegrationError, match=r"bubble 1:.*non-finite") as exc:
        _run(engine, pulse=mb.Pulse(t=p.t, p=bad, tq=p.tq, w=p.w))
    R = exc.value.response.R
    assert exc.value.failures[0].t == pytest.approx(p.t[299], abs=2 / 250e6)
    assert np.isnan(R[1, -1]) and np.isfinite(R[1, 290])
    np.testing.assert_array_equal(np.delete(R, 1, 0), np.delete(ok.R, 1, 0))
    with pytest.raises(mb.BubbleIntegrationError, match=r"blow-up") as exc:
        _run(engine, max_radius_ratio=1.5)
    f = exc.value.failures
    assert [x.index for x in f] == [i for i in range(5) if ok.R[i].max() > 1.5 * R0[i]]
    first = p.t[np.argmax(ok.R[f[0].index] > 1.5 * R0[f[0].index])]
    assert 0 <= f[0].t - first + 1 / 250e6 <= 6e-8  # the end of the step that went over
    with pytest.raises(mb.BubbleIntegrationError, match="20 steps attempted without") as exc:
        _run(engine, max_steps=20)
    assert len(exc.value.failures) == 5


def test_which_solver_runs(monkeypatch) -> None:
    calls = []
    real = compiled.integrate_bubbles

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(compiled, "integrate_bubbles", spy)
    _run(None)
    assert not calls  # "matlab": the NumPy solver
    with compat_mode("native"):
        _run(None)
        assert len(calls) == 1
        _run("numpy")
        _run(None, step_control="shared")
        _run(None, wall_clock_limit=100.0)
        assert len(calls) == 1
    with pytest.raises(ValueError, match="shared steps"):
        _run("numba", step_control="shared")
    with pytest.raises(ValueError, match="unknown engine"):
        _run("fortran")


def test_without_numba(monkeypatch) -> None:
    """Native falls back to the NumPy solver and says so once; asking for it is an error."""
    monkeypatch.setattr(dynamics, "find_spec", lambda name: None)
    monkeypatch.setitem(sys.modules, "numba", None)  # import numba fails
    monkeypatch.delitem(sys.modules, "pyproteus.microbubble.compiled")
    monkeypatch.delattr(mb, "compiled")
    dynamics._has_numba.cache_clear()
    try:
        with compat_mode("native"):
            slow = _run("numpy")
            with pytest.warns(RuntimeWarning, match=r"pyproteus\[fast\]"):
                r = _run(None)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                _run(None)
        np.testing.assert_array_equal(r.R, slow.R)
        with pytest.raises(ImportError, match=r"pyproteus\[fast\]"):
            _run("numba")
    finally:
        dynamics._has_numba.cache_clear()


# ---------------------------------------------------------------- helpers


def test_slopes_match_the_numpy_interpolant() -> None:
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.uniform(0.5, 1.5, 60))
    flat = np.repeat(rng.normal(size=20), 3)  # equal neighbours, sign changes
    nan = rng.normal(size=60)
    nan[[0, 30]] = np.nan
    for y in (rng.normal(size=60), flat, np.zeros(60), np.arange(60.0), nan):
        got = compiled._slopes(x, y)
        np.testing.assert_allclose(got, pchip_slopes(x, y), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(compiled._slopes(x[:2], x[:2]), 1.0)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_tension_matches_the_model(model, native) -> None:
    liquid, _ = mb.get_material_properties()
    shell = mb.get_shell_properties(np.array([2e-6]), model, 0.02, liquid)
    shell = dynamics._broadcast_shell(shell, 1)
    code, par, tx, ty = compiled._shell_arrays(shell, 1)
    R = np.concatenate([np.linspace(0.5, 1.6, 500) * 2e-6, [np.nan]])
    if model != "Marmottant":  # exactly on the ends of the elastic range (Q-120)
        a_n = float(shell.A_N[0])
        R = np.append(R, np.sqrt(np.array([shell.A_m1[0], shell.A_m2[0]]) * a_n / (4 * np.pi)))
    with compat_mode("native" if native else "matlab"):
        ref = mb.calc_surface_tension(R, shell)
    got = [compiled._tension(r, code, *par[0], native, tx, ty) for r in R]
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-16)
    assert any(math.isnan(v) for v in got)


# ---------------------------------------------------------------- settings


def test_setting_reaches_the_solver() -> None:
    from types import SimpleNamespace

    from pyproteus.acoustic import simulators

    seen = {}

    def fake(*a, **k):
        seen.update(k)

    old = simulators.compute_bubble_mass_source
    simulators.compute_bubble_mass_source = fake
    try:
        args = (None, SimpleNamespace(radii=R0), None, None, None, None, "independent")
        simulators._mass_source(*args, {"BubbleSolver": "numpy"})
        assert seen["engine"] == "numpy"
        simulators._mass_source(*args, {})
        assert seen["engine"] is None
    finally:
        simulators.compute_bubble_mass_source = old


def test_setting_is_checked_and_kept(tmp_path) -> None:
    from pyproteus.config.json_io import load_settings_json, settings_from_json, settings_to_json
    from pyproteus.estimate import _setup
    from tests.unit.test_jobs import TINY

    s = load_settings_json(TINY)
    s.SimulationParameters.BubbleSolver = "numba"
    s = settings_from_json(settings_to_json(s))
    assert _setup(s).run_param["BubbleSolver"] == "numba"
    s.SimulationParameters.BubbleSolver = "c"
    with pytest.raises(ValueError, match="BubbleSolver"):
        _setup(s)
