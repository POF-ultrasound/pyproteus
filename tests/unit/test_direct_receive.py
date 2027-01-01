"""Direct element receive (D-45): echo windows, quadrature, propagation, run wiring.

References are independent of the module: the point-to-point propagation of
``homogeneous`` (a sum over the integration points) and a brute-force surface integral.
"""

from __future__ import annotations

import copy
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from pyproteus.acoustic import (
    compute_RF,
    get_transducer_integration_delays,
    get_transducer_integration_points,
    simulators,
)
from pyproteus.acoustic import direct_receive as dr
from pyproteus.acoustic import homogeneous as hom
from pyproteus.acoustic.homogeneous import _Medium, propagate_homogeneous
from pyproteus.acoustic.rf import recorded_element_pressure
from pyproteus.acoustic.simulators import resolve_direct_receive
from pyproteus.config.compat import compat_mode
from tests.unit.test_homogeneous_backend import fake_cupy  # noqa: F401
from tests.unit.test_simulators import _main, _move_out, _write_ground_truth, tiny  # noqa: F401

F0 = 2.5e6
DT = 2e-8
C0 = 1540.0
MEDIUM = {"c": C0, "a": 0.6, "b": 1.1, "rho": 1000.0}
GRID = SimpleNamespace(dt=DT, dy=1e-4, dz=1e-4)


class Struct(SimpleNamespace):
    def copy_struct(self):
        return Struct(**vars(self))


# ---------------------------------------------------------------------------- pulses
# mass sources shaped like the response to each kind of drive, silent before and after


def _short(t):
    return np.sin(2 * np.pi * F0 * t) * np.exp(-(((t - 1.2e-6) / 0.6e-6) ** 2))


def _chirp(t, length=20e-6):
    inside = (t > 0) & (t < length)
    phase = 2 * np.pi * (1.5e6 * t + (2e6 / length / 2) * t**2)
    return np.where(inside, np.sin(phase) * np.sin(np.pi * np.clip(t / length, 0, 1)) ** 0.5, 0)


def _train(t):
    """Three pulses of different sign and amplitude with long gaps between them."""
    return _short(t) - _short(t - 6e-6) + 0.02 * _short(t - 15e-6)


PULSES = {"short": _short, "chirp": _chirp, "train": _train}


def _source(pulse, delays, n=2400):
    t = np.arange(n) * DT
    return np.stack([1e-9 * PULSES[pulse](t - d) for d in delays])


def _transducer(kind="Linear", **kw):
    t = dict(
        NumberOfElements=6.0, Pitch=3e-4, ElementWidth=2.7e-4, ElementHeight=5e-3,
        ElevationFocus=30e-3, IntegrationDensity=1.0, SamplingRate=1 / DT,
        ReceiveImpulseResponse=np.array([[1.0]]), Configuration=kind,
    )  # fmt: skip
    if kind == "Curved":
        t.update(Radius=4e-3)
    t.update(kw)
    T = get_transducer_integration_points(Struct(**t), GRID)
    return get_transducer_integration_delays(T, SimpleNamespace(SpeedOfSound=C0))


BUBBLES = np.array([[12e-3, 0.4e-3, 0.5e-3], [18e-3, -2e-3, -1e-3], [25e-3, 3e-3, 0.0]])
ARRIVALS = np.array([8e-6, 12e-6, 16.0123e-6])


def _by_points(T, ms, pts, nt):
    """Element pressure from the existing kernels: exact propagation to every integration point,
    then ``compute_RF`` with these points as the "voxels" (identity weights)."""
    q = np.asarray(T.integration_points)
    p = propagate_homogeneous(
        ms, pts, q.transpose(1, 0, 2).reshape(-1, 3), dt=DT, nt=nt, medium=MEDIUM
    )
    rp = {"DATA_CAST_RF": "double", "RF_type": "pressure"}
    return compute_RF(T, {"p": p}, sparse.identity(p.shape[0]), GRID, rp)[:, :nt]


def _brute(T, ms, pts, nt, orders=(8, 80)):
    """Surface integral with many Gauss points, one full-length spectrum per bubble."""
    q, tau, w = dr.element_quadrature(T, C0, *orders)
    L = 2 * nt
    f = np.fft.rfftfreq(L, DT)
    alpha, disp = _Medium(MEDIUM).spectral_terms(f)
    out = np.zeros((q.shape[0], L // 2 + 1), dtype=complex)
    for m, x in zip(np.fft.rfft(dr._source_derivative(ms, DT), L), pts, strict=True):
        for e in range(q.shape[0]):
            r = np.linalg.norm(q[e] - x, axis=1)
            ph = np.exp(
                -2j * np.pi * np.outer(r / C0 + tau, f) - np.outer(r, alpha + 2j * np.pi * disp)
            )
            with np.errstate(all="ignore"):
                out[e] += m * ((w / (4 * np.pi * r)) @ ph)
    return np.fft.irfft(out, L)[:, :nt]


def _rms(x, ref):
    return float(np.sqrt(np.sum((x - ref) ** 2) / np.sum(ref**2)))


def _direct(T, ms, pts, nt, **kw):
    return dr.direct_element_pressure(ms, pts, T, dt=DT, nt=nt, medium=MEDIUM, c_lens=C0, **kw)


# ---------------------------------------------------------------------------- windows


@pytest.mark.parametrize("pulse", PULSES)
@pytest.mark.parametrize("tol", [1e-2, 3e-4])
def test_echo_window_keeps_the_energy(pulse, tol) -> None:
    x = _source(pulse, ARRIVALS)
    start, stop = dr.echo_windows(x, tol)
    for row, a, b in zip(x, start, stop, strict=True):
        left_out = np.sum(row[:a] ** 2) + np.sum(row[b:] ** 2)
        assert left_out <= tol**2 * np.sum(row**2)
        # tight: one sample less on either side would leave out too much on that side
        assert np.sum(row[: a + 1] ** 2) > 0.5 * tol**2 * np.sum(row**2)
        assert np.sum(row[b - 1 :] ** 2) > 0.5 * tol**2 * np.sum(row**2)
    # the window follows the bubble's arrival
    np.testing.assert_allclose(np.diff(start) * DT, np.diff(ARRIVALS), atol=3 * DT)


def test_echo_window_follows_the_pulse_length() -> None:
    length = {p: np.ptp(dr.echo_windows(_source(p, [8e-6]), 1e-3)) * DT for p in PULSES}
    assert length["short"] < 4e-6
    assert 19e-6 < length["chirp"] <= 20.1e-6
    assert length["train"] > 15e-6  # the weak last pulse (2 %) is kept


def test_echo_window_edges() -> None:
    x = np.zeros((2, 50))
    x[1, [10, 30]] = [1.0, 1e-9]
    start, stop = dr.echo_windows(x, 0.0)
    assert (start[0], stop[0]) == (0, 0) and (start[1], stop[1]) == (10, 31)
    assert [int(v[1]) for v in dr.echo_windows(x, 1e-3)] == [10, 11]
    with pytest.raises(ValueError, match="tol"):
        dr.echo_windows(x, 1.0)


# ---------------------------------------------------------------------------- propagation


def test_delay_spectra_match_the_sum() -> None:
    rng = np.random.default_rng(0)
    u, a = rng.random((3, 40)) * 90, rng.standard_normal((3, 40))
    k = np.arange(70)
    exact = np.einsum("rq,rqk->rk", a, np.exp(-2j * np.pi * u[..., None] * k / 512))
    (got,) = dr._delay_spectra(u, [a], 70, 512, np)
    assert np.abs(got - exact).max() <= 2e-6 * np.abs(a).sum(axis=1).max()


@pytest.mark.parametrize("kind", ["Linear", "Curved"])
@pytest.mark.parametrize("pulse", PULSES)
def test_surface_integral(kind, pulse) -> None:
    """Each bubble against its own echo, for every pulse and array type, within the tolerance."""
    T = _transducer(kind)
    ms = _source(pulse, ARRIVALS)
    nt = 3600
    for b in range(3):
        ref = _brute(T, ms[b : b + 1], BUBBLES[b : b + 1], nt)
        for tol in (1e-2, 3e-4):
            assert _rms(_direct(T, ms[b : b + 1], BUBBLES[b : b + 1], nt, tol=tol), ref) <= tol


def test_echoes_add_up() -> None:
    """All bubbles at once = the sum of single bubbles, whatever the batches."""
    T = _transducer("Curved")
    ms, pts = np.tile(_source("chirp", ARRIVALS), (5, 1)), np.tile(BUBBLES, (5, 1))
    pts = pts + np.random.default_rng(1).normal(0, 2e-4, pts.shape)
    alone = sum(_direct(T, ms[i : i + 1], pts[i : i + 1], 3600) for i in range(15))
    assert _rms(_direct(T, ms, pts, 3600), alone) <= 3e-4


@pytest.mark.parametrize("kind", ["Custom", "RCA", "Linear"])
def test_integration_points_path(kind) -> None:
    """Custom and RCA arrays, and apodized elements, use the transducer's own points."""
    lin = _transducer()
    if kind == "Custom":
        T = Struct(
            Configuration="Custom", NumberOfElements=6.0, SamplingRate=1 / DT,
            integration_points=lin.integration_points, integration_area=1e-8,
            ReceiveImpulseResponse=np.array([[1.0]]),
            integration_receive_delays=np.asarray(lin.integration_receive_delays) + 1.3e-7,
        )  # fmt: skip
        T = get_transducer_integration_delays(
            get_transducer_integration_points(T, GRID), SimpleNamespace(SpeedOfSound=C0)
        )
    elif kind == "RCA":
        T = _transducer("RCA")
    else:
        T = lin
        z = np.asarray(T.integration_points)[..., 2]
        T.integration_receive_apodization = np.cos(z / 5e-3)
    assert not dr._has_surface(T)
    ms = _source("short", ARRIVALS)
    ref = _by_points(T, ms, BUBBLES, 3600)
    assert _rms(_direct(T, ms, BUBBLES, 3600, tol=1e-4), ref) <= 1e-4


def test_surface_agrees_with_fine_integration_points() -> None:
    """Same time origin and amplitude as the voxel receive's element model (which k-Wave uses)."""
    T = _transducer(IntegrationDensity=4.0)
    ms = _source("short", ARRIVALS)
    assert _rms(_direct(T, ms, BUBBLES, 3600), _by_points(T, ms, BUBBLES, 3600)) <= 5e-3


def test_impulse_response_only_sets_the_band() -> None:
    from pyproteus.numerics import convn

    T, ms = _transducer(), _source("short", ARRIVALS)
    t = np.arange(-60, 61) * DT
    ir = (np.exp(-((t / 3e-7) ** 2)) * np.cos(2 * np.pi * F0 * t))[None]
    full = convn(_direct(T, ms, BUBBLES, 3600), ir)
    band = convn(_direct(T, ms, BUBBLES, 3600, impulse_response=ir), ir)
    assert _rms(band, full) <= 3e-4


def test_edges() -> None:
    T, ms = _transducer(), _source("short", ARRIVALS)
    assert not _direct(T, np.zeros((0, 10)), np.zeros((0, 3)), 50).any()
    assert not _direct(T, np.zeros((3, 10)), BUBBLES, 50).any()
    # echoes that end after the record are cut there, not wrapped
    whole = _direct(T, ms, BUBBLES, 3600)
    np.testing.assert_allclose(_direct(T, ms, BUBBLES, 1300), whole[:, :1300], atol=1e-18)
    with pytest.raises(ValueError, match="non-finite"):
        _direct(T, np.full((3, 10), np.nan), BUBBLES, 50)


def test_curved_array_bulges_towards_the_bubbles() -> None:
    """A bubble on the axis is nearest to the middle elements of a convex array."""
    T = _transducer("Curved", NumberOfElements=16.0)
    p = np.abs(_direct(T, _source("short", [2e-6], 400), np.array([[20e-3, 0, 0]]), 1500))
    first = np.argmax(p > 0.5 * p.max(axis=1, keepdims=True), axis=1)
    assert first[7] < first[4] < first[0] and first[8] < first[11] < first[15]


# ---------------------------------------------------------------------------- hard cases
# strong loss, long elements, and echoes whose strongest part does not reach the elements


def _tone(f, amp=1.0, at=1.5e-6, cycles=2):
    return lambda t: (
        amp * np.sin(2 * np.pi * f * (t - at)) * np.exp(-(((t - at) * f * 1.7 / cycles) ** 2))
    )


def _band(lo, hi, dt):
    s = 1.2 / (hi - lo)
    t = np.arange(-int(3 * s / dt), int(3 * s / dt) + 1) * dt
    return np.exp(-((t / s) ** 2)) * np.cos(np.pi * (lo + hi) * t)


def _sum(q, tau, w, ms, x, nt, dt, med):
    """Direct sum over the points of each element: exact propagation, no window, no series."""
    n = 2 * nt
    f = np.fft.rfftfreq(n, dt)
    alpha, disp = _Medium(med).spectral_terms(f)
    spec = np.fft.rfft(dr._source_derivative(ms, dt), n)[0]
    out = np.zeros((q.shape[0], nt))
    for e in range(q.shape[0]):
        r = np.linalg.norm(q[e] - x, axis=1)
        h = np.zeros(f.size, dtype=complex)
        for i in range(0, r.size, 200):
            j = slice(i, i + 200)
            ph = 2j * np.pi * (np.outer(r[j] / C0 + tau[e, j], f) + np.outer(r[j], disp))
            with np.errstate(all="ignore"):
                h += (w[e, j] / (4 * np.pi * r[j])) @ np.exp(-ph - np.outer(r[j], alpha))
        out[e] = np.fft.irfft(h * spec, n)[:nt]
    return out


LIVER = (0.9, 1.1)
HARD = {
    # name: (array, bubble [mm], parts of dm/dt, dt, (a, b), pass band of the elements)
    "rca 15 MHz 1 mm": ("RCA", (1, 0, 0), [_tone(15e6)], 5e-9, LIVER, None),
    "rca 10 MHz 8 mm": ("RCA", (8, 0, 0), [_tone(10e6)], 8e-9, LIVER, None),
    "tall 15 MHz": ("Tall", (2, 0, 0), [_tone(15e6)], 5e-9, (1.5, 1.1), None),
    "steep loss": ("Linear", (5, 0, 0), [_tone(15e6)], 5e-9, (0.6, 2.0), None),
    "superharmonic": (
        "Linear", (20, 0, 0), [_tone(1.7e6, 1, 3e-6), _tone(12e6, 3e-4, 3e-6)], 6e-9, (0.6, 1.1),
        (9e6, 16e6),
    ),
    "weak late chip": (
        "Linear", (40, 0, 0), [_tone(18e6), _tone(3e6, 1e-3, 5e-6)], 5e-9, (0.6, 1.1), None,
    ),
    "deep": ("Linear", (60, 0, 0), [_tone(5e6)], 1e-8, LIVER, None),
    "off elevation": ("Linear", (12, 0, 8), [_tone(2.5e6)], 2e-8, (0.6, 1.1), None),
    "close": ("Linear", (0.2, 0, 0), [_tone(2.5e6)], 2e-8, (0.6, 1.1), None),
}  # fmt: skip


@pytest.mark.parametrize("case", HARD)
def test_hard_cases(case, monkeypatch) -> None:
    """Every element within the tolerance of its own echo, after the impulse response."""
    kind, x, parts, dt, (a, b), band = HARD[case]
    grid = SimpleNamespace(dt=dt, dy=5e-5, dz=5e-5)
    monkeypatch.setattr("tests.unit.test_direct_receive.GRID", grid)
    size = dict(Pitch=2e-4, ElementWidth=1.8e-4, ElevationFocus=20e-3, SamplingRate=1 / dt)
    if kind == "RCA":
        size.update(NumberOfElements=48.0)
    elif kind == "Tall":
        size.update(ElementHeight=1e-2)
    T = _transducer("RCA" if kind == "RCA" else "Linear", **size)
    med = {"c": C0, "a": a, "b": b, "rho": 1000.0}
    x = np.array(x) * 1e-3
    t = np.arange(int(8e-6 / dt)) * dt
    ms = 1e-9 * sum(p(t) for p in parts)[None]
    nt = int((9e-6 + (np.linalg.norm(x) + 8e-3) / 1500) / dt)
    if kind == "RCA":
        q, tau, w = dr._integration_points(T)
    else:
        q, tau, w = dr.element_quadrature(T, C0, 48 if case == "close" else 12, 400)
        tau, w = np.broadcast_to(tau, q.shape[:2]), np.broadcast_to(w, q.shape[:2])
    ref = _sum(q, tau, w, ms, x, nt, dt, med)
    ir = None if band is None else _band(*band, dt)
    got = dr.direct_element_pressure(
        ms, x[None], T, dt=dt, nt=nt, medium=med, c_lens=C0, impulse_response=ir
    )
    if ir is not None:
        ref, got = (np.stack([np.convolve(v, ir) for v in p]) for p in (ref, got))
    err = np.linalg.norm(got - ref, axis=1) / np.linalg.norm(ref, axis=1)
    assert err.max() <= dr.ECHO_TOLERANCE


def test_loss_too_high_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_SERIES_MAX", 1e-6)
    with pytest.raises(ValueError, match="DirectReceive = false"):
        _direct(_transducer(), _source("short", ARRIVALS), BUBBLES, 3600)


def test_impulse_response_that_passes_nothing() -> None:
    p = _direct(_transducer(), _source("short", ARRIVALS), BUBBLES, 3600, impulse_response=[0.0])
    assert np.all(np.isfinite(p))


@pytest.mark.parametrize("pulse", ["short", "chirp"])
def test_batches_are_bounded(pulse, monkeypatch) -> None:
    """Peak memory follows the bound, long pulses included, and the result does not change."""
    import tracemalloc

    monkeypatch.setattr(dr, "get_num_threads", lambda: 1)
    T = _transducer(NumberOfElements=64.0)
    ms, pts = np.tile(_source(pulse, [2e-6]), (24, 1)), np.tile(BUBBLES, (8, 1))
    ref = _direct(T, ms, pts, 3600)
    limit = 1 << 19
    tracemalloc.start()
    got = _direct(T, ms, pts, 3600, max_batch_values=limit)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak <= dr.BATCH_BYTES_PER_VALUE * limit + 8 * (3 * ms.size + 2 * got.size)
    assert _rms(got, ref) <= 1e-6


# ---------------------------------------------------------------------------- run wiring


def test_toggle() -> None:
    def sp(**kw):
        return SimpleNamespace(**{"HybridSimulation": True, **kw})

    assert resolve_direct_receive(sp())[0] is False  # PROTEUS receive under "matlab"
    assert resolve_direct_receive(sp(DirectReceive=True)) == (True, dr.ECHO_TOLERANCE)
    with compat_mode("native"):
        assert resolve_direct_receive(sp())[0] is True
        assert resolve_direct_receive(sp(DirectReceive=False))[0] is False
        assert resolve_direct_receive(sp(HybridSimulation=False))[0] is False
        assert resolve_direct_receive(sp(), gridded_receive=False)[0] is False
        assert resolve_direct_receive(sp(EchoTolerance=1e-2)) == (True, 1e-2)
    with pytest.raises(ValueError, match="hybrid"):
        resolve_direct_receive(sp(DirectReceive=True, HybridSimulation=False))
    with pytest.raises(ValueError, match="gridded_receive"):
        resolve_direct_receive(sp(DirectReceive=True), gridded_receive=True)
    with pytest.raises(ValueError, match="EchoTolerance"):
        resolve_direct_receive(sp(EchoTolerance=2.0))


@pytest.mark.parametrize("cast", ["single", "double", "gpuArray-single"])
def test_recorded_element_pressure_is_compute_rf(cast, monkeypatch) -> None:
    from pyproteus.acoustic import rf
    from pyproteus.acoustic.recording import SensorRecording

    T = _transducer("Curved")
    rng = np.random.default_rng(2)
    n_rows = int(np.prod(np.shape(T.integration_points)[:2]))
    w = sparse.random(n_rows, 300, density=0.05, random_state=3, format="csr")
    p = rng.standard_normal((300, 500)).astype(np.float32)
    rec = SensorRecording(np.arange(0), np.arange(300), 0, 500, p.dtype, mb=p[:0], trans=p)
    host = cast.replace("gpuArray-", "")
    ref = compute_RF(T, {"p": p}, w, GRID, {"DATA_CAST_RF": host, "RF_type": "pressure"})
    monkeypatch.setattr(rf, "_MAX_ARRAY_ELEMENTS", 2 * 500 * n_rows // 3)  # two elements a block
    got = recorded_element_pressure(T, rec, w, GRID, {"DATA_CAST_RF": cast})
    assert got.dtype == ref.dtype
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("on_disk", [False, True])
def test_recording_without_the_transducer(tmp_path, on_disk) -> None:
    """After ``drop_transducer`` the bubble rows still read, pickle and count as complete."""
    import pickle

    from pyproteus.acoustic.recording import RecordingWriter

    p = np.random.default_rng(0).standard_normal((6, 40)).astype(np.float32)
    w = RecordingWriter(
        np.arange(6), [1, 2], [3, 4, 5], 30, directory=tmp_path if on_disk else None
    )
    rec = w.from_array(p)
    assert len(list(tmp_path.glob("*.npy"))) == (2 if on_disk else 0)
    rec.drop_transducer()
    assert len(list(tmp_path.glob("*.npy"))) == (1 if on_disk else 0)
    rec = pickle.loads(pickle.dumps(rec))
    assert rec.exists()
    np.testing.assert_array_equal(rec.extract_bubbles([2], 20)["p"], p[2:3, :20])


def _rf(root, s, out, **kw):
    """RF of each frame (first pulse) as float64."""
    from pyproteus.io.frames import RFFile

    return [f.rf[0].astype(float) for f in RFFile(_main(root, s, out, **kw))]


@pytest.mark.slow
def test_main_rf_direct_receive(tiny, monkeypatch) -> None:  # noqa: F811
    """End to end: the k-Wave part is unchanged, the bubble part agrees with the voxel receive."""
    from pyproteus.acoustic import main as main_mod

    root, s = tiny
    s = copy.deepcopy(s)
    voxel = _rf(root, s, "voxel", gridded_receive=False)
    s.SimulationParameters.DirectReceive = True
    direct = _rf(root, s, "direct")

    def silent(T, *a, nt, **k):
        return np.zeros((len(T.integration_points), nt))

    monkeypatch.setattr(main_mod, "hybrid_element_pressure", silent)
    tissue = _rf(root, s, "tissue")
    for v, d, t in zip(voxel, direct, tissue, strict=True):
        assert v.shape == d.shape
        echo = v - t
        assert np.abs(echo).max() > 0
        assert _rms(d - t, echo) < 0.15  # coarse grid: the voxel interpolation is the error


@pytest.mark.slow
def test_main_rf_direct_receive_without_bubbles(tiny, tmp_path) -> None:  # noqa: F811
    """B-331 with the direct receive: an empty frame is the transmit and tissue echo."""
    from pyproteus.acoustic import main_RF
    from pyproteus.io.frames import RFFile

    s = tiny[1]
    _write_ground_truth(tmp_path / "gt", s, 2, int(s.Microbubble.Number))
    _move_out(tmp_path / "gt", 2)
    rf = {}
    for direct in (True, False):
        s = copy.deepcopy(s)
        s.SimulationParameters.DirectReceive = direct
        out = main_RF(s, tmp_path / "gt", tmp_path / f"out{direct}", verbose=False)
        rf[direct] = [f.rf[0] for f in RFFile(out)]
    assert rf[True][1].shape == rf[False][1].shape
    assert np.abs(rf[True][1] - rf[False][1]).max() <= 1e-5 * np.abs(rf[False][1]).max()
    assert np.abs(rf[True][0] - rf[True][1]).max() > 0


@pytest.mark.slow
def test_main_rf_direct_receive_gpu_path(tiny, fake_cupy, monkeypatch, tmp_path) -> None:  # noqa: F811
    from pyproteus.acoustic import main as main_mod

    root, s = tiny
    s = copy.deepcopy(s)
    s.SimulationParameters.DirectReceive = True
    host = _rf(root, s, "dhost")
    real = main_mod.run_simulation

    def kwave_on_cpu(rp, *a, **k):
        return real({**rp, "solver": "kspaceFirstOrder3D", "DATA_CAST": "single"}, *a, **k)

    monkeypatch.setattr(main_mod, "run_simulation", kwave_on_cpu)
    monkeypatch.setattr(simulators, "array_module", hom.array_module)  # the stand-in
    (tmp_path / "kspaceFirstOrder-CUDA").write_text("")  # resolved, never run
    s.SimulationParameters.Solver = "3DG"
    gpu = _rf(root, s, "dgpu", binary_path=tmp_path, device_number=0)
    assert fake_cupy.calls.get("bincount")
    for a, b in zip(host, gpu, strict=True):
        assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max()


def test_estimate_counts_the_direct_receive(tiny) -> None:  # noqa: F811
    from pyproteus.estimate import estimate_memory

    _, s = tiny
    s = copy.deepcopy(s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        voxel = {i.name for i in estimate_memory(s).items}
        s.SimulationParameters.DirectReceive = True
        direct = {i.name for i in estimate_memory(s).items}
    assert "bubble echo on the host" in voxel - direct
    assert "direct receive" in direct - voxel


def test_run_records_the_receive() -> None:
    """A native run says it used the direct receive; runs from before it do not match."""
    from pyproteus.acoustic.simulators import record_direct_receive
    from pyproteus.config.json_io import load_settings_json
    from pyproteus.io.frames import _comparable_settings
    from tests.unit.test_jobs import TINY

    old = load_settings_json(TINY)
    old.compat = "native"
    voxel, exact, direct, matlab = (copy.deepcopy(old) for _ in range(4))
    voxel.SimulationParameters.DirectReceive = False
    with compat_mode("native"):
        for s, gridded in ((voxel, None), (exact, False), (direct, None)):
            record_direct_receive(s.SimulationParameters, gridded)
    record_direct_receive(matlab.SimulationParameters)
    assert direct.SimulationParameters.DirectReceive
    same = _comparable_settings(old)
    assert all(_comparable_settings(s) == same for s in (voxel, exact, matlab))
    assert _comparable_settings(direct) != same


@pytest.mark.slow
def test_native_run_resumes_only_with_its_receive(tiny, tmp_path) -> None:  # noqa: F811
    from pyproteus import jobs

    root, s = tiny
    s = copy.deepcopy(s)
    s.compat = "native"
    first = copy.deepcopy(s)
    first.Acquisition.EndFrame = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jobs.run(first, tmp_path / "run", ground_truth=root / "gt", merge_parts=False)
        voxel = copy.deepcopy(s)
        voxel.SimulationParameters.DirectReceive = False
        with pytest.raises(ValueError, match="settings"):
            jobs.run(voxel, tmp_path / "run", ground_truth=root / "gt")
        assert s.SimulationParameters.DirectReceive is None  # the caller's settings
        res = jobs.run(s, tmp_path / "run", ground_truth=root / "gt")
    assert len(res.completed) + len(res.skipped) >= 2
