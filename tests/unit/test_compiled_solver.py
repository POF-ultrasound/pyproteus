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


def _attempts(engine, pulse, R, monkeypatch, **kw):
    """Response and attempted steps per bubble."""
    counts = []
    if engine == "numba":
        real = compiled._bubble

        def spy(*a):
            out = real(*a)
            counts.append(out[2])
            return out

        monkeypatch.setattr(compiled, "_bubble", spy)
        monkeypatch.setattr(compiled, "get_num_threads", lambda: 1)
    else:
        real = dynamics.dopri5_batch

        def spy(*a, **k):
            res = real(*a, **k)
            counts.extend(res.nsteps + res.nfailed)
            return res

        monkeypatch.setattr(dynamics, "dopri5_batch", spy)
    out = _run(engine, R=R, pulse=pulse, **kw)
    monkeypatch.undo()
    return out, np.array(counts)


def _late_burst(amplitude, t_end, start, n_cycles=2):
    """Silence (the largest step applies), then a burst with sharp ends (rejected steps)."""
    t = np.arange(0, t_end, 1 / 250e6)
    on = (t >= start) & (t < start + n_cycles / F0)
    p = np.where(on, np.sin(2 * np.pi * F0 * (t - start)), 0.0)
    return mb.Pulse(t=t, p=amplitude * p[None], tq=t, w=2 * np.pi * F0)


@pytest.mark.parametrize(
    ("amplitude", "t_end", "start"),
    # Counts that round-off (1e-13 of the drive) does not change; other sharp bursts are not all so.
    # The fourth needs the 1 % margin of the last step.
    [
        (2e3, 8e-6, 5e-6),
        (1e3, 3e-6, 1e-6),
        (20e3, 4e-6, 1.7e-6),
        (20e3, 3.04e-6, 0.6e-6),
        (0.0, 2e-6, 0.0),
    ],
)
def test_step_for_step_as_numpy(amplitude, t_end, start, monkeypatch) -> None:
    """The same steps, not only a close solution: largest step, landing, rejections."""
    pulse, R = _late_burst(amplitude, t_end, start), np.array([2.5e-6])
    a, na = _attempts("numba", pulse, R, monkeypatch)
    b, nb = _attempts("numpy", pulse, R, monkeypatch)
    np.testing.assert_array_equal(na, nb)
    # round-off reaches the step sizes, and through them the solution (1e-6 of R here)
    np.testing.assert_allclose(a.R, b.R, rtol=5e-6)
    # the step budget: exactly enough, then one short, in both
    for engine in ("numba", "numpy"):
        _run(engine, R=R, pulse=pulse, max_steps=int(na[0]))
        with pytest.raises(mb.BubbleIntegrationError, match="steps attempted"):
            _run(engine, R=R, pulse=pulse, max_steps=int(na[0]) - 1)


@pytest.mark.parametrize("samples", [520, 576, 640, 752])
def test_no_leftover_step(samples, monkeypatch) -> None:
    """Ten largest steps end a rounding error before the end: no eleventh one (B-202)."""
    monkeypatch.setattr(dynamics, "INITIAL_STEP", 1e9)
    pulse, R = _late_burst(0.0, samples / 250e6, 0.0), np.array([2.5e-6])
    for engine in ("numba", "numpy"):
        with monkeypatch.context() as m:
            assert _attempts(engine, pulse, R, m)[1] == [10]


def test_drive_must_match_its_times() -> None:
    p = _pulse()
    for bad in (p.p[:, :-5], np.hstack([p.p, p.p])):
        for engine in ("numba", "numpy"):
            with pytest.raises(ValueError, match="p has"):
                _run(engine, pulse=mb.Pulse(t=p.t, p=bad, tq=p.tq, w=p.w))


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
    steep = np.zeros(60)  # secants of opposite sign and very different size at both ends
    steep[1], steep[2], steep[-2], steep[-3] = 0.1, -9.0, 0.1, -9.0
    for y in (rng.normal(size=60), flat, steep, -steep, np.zeros(60), np.arange(60.0), nan):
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


def test_setting_needs_numba_at_once(monkeypatch) -> None:
    from pyproteus.config.json_io import load_settings_json
    from pyproteus.estimate import _setup
    from tests.unit.test_jobs import TINY

    s = load_settings_json(TINY)
    s.SimulationParameters.BubbleSolver = "numba"
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.raises(ImportError, match=r"pyproteus\[fast\]"):
        _setup(s)


def test_setting_is_checked_and_kept() -> None:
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
