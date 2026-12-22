"""The ``compat = "matlab" | "native"`` switch (D-41) and the native paths it selects."""

from __future__ import annotations

import dataclasses
import threading
import types

import numpy as np
import pytest

from pyproteus.config import Medium, Settings, Transducer, compat
from pyproteus.config.compat import (
    OPTIONS,
    compat_mode,
    get_compat,
    is_native,
    resolve,
    set_compat,
)
from pyproteus.config.json_io import settings_from_json, settings_to_json
from pyproteus.config.models import Vessel
from pyproteus.config.toml_io import settings_from_toml, settings_to_toml

# ------------------------------------------------------------------- the switch


def test_default_is_matlab_and_every_option_has_two_values() -> None:
    assert get_compat() == "matlab"
    for name, (matlab, native) in OPTIONS.items():
        assert matlab != native, name
        assert resolve(name) == matlab
        assert resolve(name, compat="native") == native


def test_precedence_explicit_then_argument_then_scope_then_default() -> None:
    assert resolve("pml_rounding") == "ceil"
    with compat_mode("native"):
        assert get_compat() == "native" and resolve("pml_rounding") == "floor"
        assert resolve("pml_rounding", "ceil") == "ceil"  # explicit wins
        assert resolve("pml_rounding", compat="matlab") == "ceil"  # argument beats scope
        with compat_mode(None):  # None keeps the mode in effect
            assert get_compat() == "native"
        with compat_mode("matlab"):
            assert resolve("interpolation") == "nearest"
        assert get_compat() == "native"
    assert get_compat() == "matlab"
    previous = set_compat("native")
    try:
        assert previous == "matlab" and resolve("rng") == "numpy"
        with compat_mode("matlab"):
            assert resolve("rng") == "matlab"
    finally:
        set_compat(previous)
    assert get_compat() == "matlab"


def test_scope_is_per_thread_and_values_are_checked() -> None:
    seen = []
    with compat_mode("native"):
        t = threading.Thread(target=lambda: seen.append(get_compat()))
        t.start()
        t.join()
    assert seen == ["matlab"]  # a new thread starts from the process default
    with pytest.raises(ValueError, match="compat must be"):
        get_compat("Native")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="compat must be"):
        set_compat("python")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="unknown compat option"):
        resolve("no_such_option")
    assert not is_native("staggered_source") and is_native("staggered_source", "native")


def test_settings_compat_round_trips_through_toml_and_json() -> None:
    s = Settings(Medium=Medium(Tissue="Water"))
    assert s.compat is None
    for value in (None, "matlab", "native"):
        s.compat = value
        t = settings_to_toml(s)
        assert ('compat = "' in t) == (value is not None)
        assert settings_from_toml(t).compat == value
        assert settings_from_json(settings_to_json(s)).compat == value
    with pytest.raises(ValueError):
        s.compat = "fast"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="compat must be"):
        settings_from_toml('compat = "fast"\n[Medium]\nTissue = "Water"\n')
    with pytest.raises(ValueError, match="compat must be"):
        settings_from_json('{"format": "pyproteus-settings", "version": 1, "compat": "x"}')


# ----------------------------------------------------------------- native paths


def test_pml_rounding_follows_the_switch() -> None:
    from pyproteus.acoustic import define_grid

    sp = {"GridSize": 1e-4, "SensorOnGrid": 0}
    geo = {"Domain": {"Xmin": 0, "Xmax": 99e-4, "Ymin": 0, "Ymax": 99e-4, "Zmin": 0, "Zmax": 0}}
    g = define_grid(sp, geo)
    assert g.Nx == 99 and g.Nz == 0  # Q-90 under "matlab"
    with compat_mode("native"):
        n = define_grid(sp, geo)
        assert (n.Nx, n.Nz) == (101, 2)
        assert define_grid(sp, geo, pml_rounding="ceil").Nx == 99  # explicit wins


def test_make_rng_kinds() -> None:
    from pyproteus.numerics import MatlabRNG, NumpyRNG, make_rng

    assert isinstance(make_rng(3), MatlabRNG)
    with compat_mode("native"):
        r = make_rng(3)
        assert isinstance(r, NumpyRNG) and r.seed == 3
        assert isinstance(make_rng(3, "matlab"), MatlabRNG)
    a, b = NumpyRNG(5), NumpyRNG(5)
    np.testing.assert_array_equal(a.rand(2, 3), b.rand(2, 3))
    assert a.rand(4).shape == (4, 4)  # MATLAB size arguments
    k = a.randi(3, 1, 500)
    assert k.dtype == np.float64 and set(np.unique(k)) == {1.0, 2.0, 3.0}
    state = a.get_state()
    x = a.rand(1, 3)
    a.set_state(state)
    np.testing.assert_array_equal(a.rand(1, 3), x)
    with pytest.raises(ValueError):
        make_rng(0, "pcg")


def test_native_medium_draws_use_a_numpy_generator() -> None:
    from pyproteus.medium import random_truncated_normal
    from pyproteus.numerics import NumpyRNG

    x = random_truncated_normal(3.0, [4, 5, 6], NumpyRNG(1))
    y = random_truncated_normal(3.0, [4, 5, 6], NumpyRNG(1))
    assert x.shape == (4, 5, 6) and np.abs(x).max() <= 3.0
    np.testing.assert_array_equal(x, y)


def test_q30_exact_tissue_names() -> None:
    from pyproteus.medium import assign_medium_properties

    muscle = assign_medium_properties(Medium(Tissue="Muscle"))  # substring under "matlab"
    assert muscle.SpeedOfSound is not None
    with compat_mode("native"), pytest.raises(ValueError, match="Tissue not found"):
        assign_medium_properties(Medium(Tissue="Muscle"))
    with compat_mode("native"):
        exact = assign_medium_properties(Medium(Tissue="Muscle (along the fibers)"))
    assert exact.SpeedOfSound == muscle.SpeedOfSound


def test_q31_unknown_catalogue_keys_raise() -> None:
    from pyproteus.medium import assign_liquid_properties
    from pyproteus.transducer import get_transducer_properties

    unknown = Transducer(Type="Unknown type")
    assert get_transducer_properties(unknown).Type == "Unknown type"
    assert assign_liquid_properties(Vessel(), "Plasma").Density is None
    with compat_mode("native"):
        with pytest.raises(ValueError, match="Transducer type not found"):
            get_transducer_properties(unknown)
        with pytest.raises(ValueError, match="Liquid not found"):
            assign_liquid_properties(Vessel(), "Plasma")
        assert assign_liquid_properties(Vessel(), "Custom").Density is None
        assert get_transducer_properties(Transducer(Type="P4-1")).NumberOfElements == 96


def test_q32_integer_impulse_response_is_scaled_in_double() -> None:
    from pyproteus.transducer.properties import _times_double

    ir = np.array([1, -2, 3], dtype=np.int16)
    np.testing.assert_array_equal(_times_double(ir, 250e6), [32767, -32768, 32767])
    with compat_mode("native"):
        out = _times_double(ir, 250e6)
        assert out.dtype == np.float64
        np.testing.assert_array_equal(out, [250e6, -500e6, 750e6])
        assert _times_double(np.float32([0.1]), 3.0).dtype == np.float64


def test_q120_segers_table_right_end() -> None:
    from pyproteus import microbubble as mb

    liquid, _ = mb.get_material_properties()
    tab = mb.get_shell_properties(2e-6, "SegersTable", 0.02, liquid)
    R_end = 2.3e-6
    # put the table's right end exactly on R_end's normalised area (same expression)
    tab = dataclasses.replace(tab, A_m2=4 * np.pi * R_end**2 / tab.A_N)
    assert mb.calc_surface_tension(R_end, tab) == 0.0  # Q-120
    with compat_mode("native"):
        np.testing.assert_array_equal(mb.calc_surface_tension(R_end, tab), tab.sig_l)


def test_q100_time_to_peak_zero_based() -> None:
    from pyproteus.reconstruction.beamform import time_to_peak

    pulse = np.zeros((1, 40))
    pulse[0, 10] = 1.0
    tx = types.SimpleNamespace(PressureSignal=pulse, SamplingRate=100e6)
    tr = types.SimpleNamespace(ReceiveImpulseResponse=np.ones((1, 1)), SamplingRate=100e6)
    matlab = time_to_peak(tx, tr)
    assert matlab == pytest.approx(11 / 100e6)  # 1-based index
    with compat_mode("native"):
        assert time_to_peak(tx, tr) == pytest.approx(10 / 100e6)
    assert time_to_peak(tx, tr, zero_based=True) == pytest.approx(10 / 100e6)


def test_q102_q243_and_linear_interpolation_in_the_reference_das_matrix() -> None:
    from pyproteus.reconstruction import compute_das_matrix

    t = np.arange(64) / 10e6
    y_el = np.array([-1e-4, 0.0, 1e-4])
    y = np.array([0.0])
    x = np.array([-1e-4, 0.0, 2e-3])  # above, on and below the array face
    args = (t, y, x, y_el, 1500.0, 10e6, np.inf)
    M = compute_das_matrix(*args).tocsr()
    nnz_per_pixel = np.diff(M.indptr)
    assert nnz_per_pixel.tolist()[:2] == [3, 1]  # Q-102: X < 0 keeps all, X = 0 its own element
    with compat_mode("native"):
        N = compute_das_matrix(*args).tocsr()
        L = compute_das_matrix(*args, interpolation="nearest").tocsr()
    rows = np.diff(L.indptr).tolist()
    assert rows[:2] == [0, 0]  # face mask (Q-243): nothing on or above the face
    with compat_mode("native"):
        A = compute_das_matrix(*args, interpolation="nearest", face_mask=False).tocsr()
    assert np.diff(A.indptr).tolist()[:2] == [0, 1]  # atan2 alone keeps the element below
    assert rows[2] == nnz_per_pixel[2]  # pixels below the face unchanged
    assert np.diff(N.indptr)[2] == 2 * rows[2]  # native default: linear (two samples)
    assert N.sum() == pytest.approx(L.sum())


def test_q82_pulse_without_amplitude_raises() -> None:
    from pyproteus.config.models import Transmit
    from pyproteus.transmit import get_pressure_signal, get_voltage_signal

    tx = Transmit(
        Type="Custom", AmplitudeMode="Voltage", VoltageSignal=np.zeros((1, 8)), VoltageAmplitude=1.0
    )
    with np.errstate(all="ignore"):
        assert np.isnan(get_voltage_signal_values(get_voltage_signal, tx)).all()
    with compat_mode("native"), pytest.raises(ValueError, match="all zeros"):
        get_voltage_signal_values(get_voltage_signal, tx)
    positive = np.abs(np.sin(np.arange(16.0)))[None]
    tp = Transmit(Type="Custom (pressure)", AmplitudeMode="Pressure", PressureSignal=positive,
                  AcousticPressure=1e5)  # fmt: skip
    tr = Transducer(SamplingRate=250e6)
    with compat_mode("native"), pytest.raises(ValueError, match="no negative pressure"):
        get_pressure_signal(tp, tr)


def get_voltage_signal_values(fn, tx):
    out = fn(tx)
    return np.asarray(out.VoltageSignal)


def test_q84_size_distribution_validation() -> None:
    from pyproteus.microbubble import gaussian_distribution

    with np.errstate(all="ignore"):
        _, P = gaussian_distribution(2e-6, 0.0)
    assert np.isnan(P).all()  # Q-84 under "matlab"
    with compat_mode("native"):
        with pytest.raises(ValueError, match="positive"):
            gaussian_distribution(2e-6, 0.0)
        with pytest.raises(ValueError, match="no mass"):
            gaussian_distribution(1.0, 1.0)
        _, P = gaussian_distribution(2e-6, 30.0)
    _, Pm = gaussian_distribution(2e-6, 30.0)
    np.testing.assert_array_equal(P, Pm)  # valid inputs: same result


def test_q150_native_source_is_the_dipole_source() -> None:
    from pyproteus import acoustic
    from tests.unit.test_sensor_source import MEDIUM, make_grid, transducer, transmit

    g = make_grid(n=(15, 14, 9), full=(46, 44, 39))
    T = transducer(curved=False)
    s, w = acoustic.define_sensor_transducer(T, g)
    idx = np.flatnonzero(s.mask.ravel(order="F"))
    with compat_mode("native"):
        native = acoustic.define_source_transducer(T, transmit(5), MEDIUM, g, w.T, idx)
    T["SourceType"] = "dipole"
    dip = acoustic.define_source_transducer(T, transmit(5), MEDIUM, g, w.T, idx)
    np.testing.assert_array_equal(native.u_mask, dip.u_mask)
    np.testing.assert_array_equal(native.ux, dip.ux)


def test_q170_native_self_sense_uses_the_local_period(monkeypatch) -> None:
    from pyproteus.acoustic import full
    from pyproteus.backends.kwave import KGrid
    from tests.unit.test_full_pieces import DT, DX, _grid, _rp

    shape = (20, 15, 14)
    coords = [DX * np.arange(n) for n in shape]
    subs = np.array([[10, 7, 7]])
    idx = np.ravel_multi_index(subs.T, shape, order="F")
    points = np.array([[coords[d][subs[0, d]] + 0.3 * DX for d in range(3)]])
    grid = _grid(shape, x=coords[0], y=coords[1], z=coords[2], full_size=(50, 45, 44),
                 sensor_on_grid=False)  # fmt: skip
    periods = []
    real = full._point_sensor

    def spy(*args):
        periods.append(np.asarray(args[5]).tolist())
        return real(*args)

    monkeypatch.setattr(full, "_point_sensor", spy)
    monkeypatch.setattr(
        full, "run_simulation",
        lambda rp, kg, med, src, sen, **kw: {
            "p": np.ones((int(sen["mask"].sum()), kg.Nt), np.float32)},
    )  # fmt: skip
    args = (KGrid(shape, (DX,) * 3, DT, 9), grid, idx, points, np.ones((1, 9), np.float32),
            {"sound_speed": 1500.0}, 12, _rp())  # fmt: skip
    full.compute_self_sense_pressure(*args, impulse_response=False)
    with compat_mode("native"):
        full.compute_self_sense_pressure(*args, impulse_response=False)
    assert periods == [[50.0, 45.0, 44.0], [32.0, 32.0, 32.0]]  # global (Q-170) vs 12 + 2 x 10


def test_q230_probability_density_filter_follows_the_switch() -> None:
    assert resolve("nonzero_velocity") == "x_component"
    with compat_mode("native"):
        assert resolve("nonzero_velocity") == "any"


def test_compat_module_is_exported() -> None:
    assert compat.COMPAT_VALUES == ("matlab", "native")


def test_native_rng_allows_an_infinite_cutoff() -> None:
    from pyproteus.medium import random_truncated_normal
    from pyproteus.numerics import MatlabRNG, NumpyRNG

    x = random_truncated_normal(np.inf, [30, 40, 5], NumpyRNG(2))
    assert x.shape == (30, 40, 5) and abs(x.std() - 1) < 0.05 and np.abs(x).max() > 3
    with pytest.raises(NotImplementedError):
        random_truncated_normal(np.inf, [3, 3], MatlabRNG(2))


def test_run_identity_is_unchanged_in_the_default_mode() -> None:
    """Old run folders resume: ``compat=None`` and ``"matlab"`` keep the pre-switch identity."""
    from pyproteus.config import default_settings
    from pyproteus.jobs.runner import _run_identity

    def ident(c):
        s = default_settings()
        s.compat = c
        return _run_identity(s, 0, "gt", {"pml_rounding": "ceil"})

    assert ident(None) == ident("matlab") != ident("native")


def test_native_medium_fingerprint_is_separate(monkeypatch) -> None:
    """A native medium never reuses a matlab medium cache, even with ceil PML and MatlabRNG."""
    from pyproteus.acoustic import main
    from pyproteus.numerics import MatlabRNG

    seen = []

    class Stop(Exception):
        pass

    def spy(settings, **extra):
        seen.append(extra)
        raise Stop

    monkeypatch.setattr(main, "medium_fingerprint", spy)
    setup = types.SimpleNamespace(settings=Settings(), paths=None)
    for mode in ("matlab", "native"):
        with compat_mode(mode), pytest.raises(Stop):
            main._medium(setup, None, MatlabRNG(0), False, False, "ceil")
    assert "compat" not in seen[0] and seen[1]["compat"] == "native"
    assert {k: v for k, v in seen[1].items() if k != "compat"} == seen[0]


def test_native_cpu_receive_is_exact() -> None:
    """B-313: ``compat="native"`` uses exact receive distances on the CPU; explicit wins."""
    from pyproteus.acoustic.simulators import _gridded_receive

    assert _gridded_receive(None, "double") is True  # PROTEUS on the CPU
    assert _gridded_receive(None, "gpuArray-single") is False
    with compat_mode("native"):
        assert _gridded_receive(None, "double") is False
        assert _gridded_receive(True, "double") is True  # explicit faster path


def test_q244_curved_source_scale() -> None:
    from pyproteus.acoustic import get_transducer_integration_points
    from pyproteus.transducer import source_scale

    grid = types.SimpleNamespace(dx=1e-4, dy=1e-4, dz=1e-4)
    base = {"NumberOfElements": 6.0, "Pitch": 4e-4, "ElementWidth": 3e-4, "ElementHeight": 1e-3}
    curved = Transducer(Configuration="Curved", Radius=0.05, IntegrationDensity=1.5, **base)
    linear = Transducer(Configuration="Linear", IntegrationDensity=1.5, **base)
    assert source_scale(curved) == pytest.approx(0.75) and source_scale(linear) == 1.0

    m = get_transducer_integration_points(curved, grid)
    with compat_mode("native"):
        n = get_transducer_integration_points(curved, grid)
        off = get_transducer_integration_points(curved, grid, curved_source_scale=False)
        lin = get_transducer_integration_points(linear, grid)
    np.testing.assert_array_equal(n.integration_points, m.integration_points)
    assert n.integration_weights == pytest.approx(0.75 * m.integration_weights, rel=1e-14)
    assert off.integration_weights == m.integration_weights  # explicit wins
    assert (
        lin.integration_weights
        == get_transducer_integration_points(linear, grid).integration_weights
    )
    # Both shapes now radiate over the same area:
    area = [T.integration_weights * T.integration_points[..., 0].size for T in (n, lin)]
    assert area[0] == pytest.approx(area[1], rel=1e-12)

    for w in (0.0, -1e-4, 4.1e-4, float("nan")):
        bad = curved.copy_struct()
        bad.ElementWidth = w
        with pytest.raises(ValueError, match="A curved array needs 0 < Transducer"):
            get_transducer_integration_points(bad, grid, curved_source_scale=True)
        get_transducer_integration_points(bad, grid)  # unused under "matlab"


def _tiny_curved(compat: str) -> Settings:
    pytest.importorskip("kwave")
    from pathlib import Path

    from pyproteus.config import load_settings_json, refresh_settings
    from pyproteus.estimate import resolve_settings

    s = load_settings_json(Path(__file__).parent / "data" / "main_rf_tiny.json")
    T = s.Transducer
    T.Configuration, T.Radius, T.ElementWidth = "Curved", 0.03, 0.5 * float(np.squeeze(T.Pitch))
    s.compat = compat
    return resolve_settings(refresh_settings(s))  # domain and pulse of the curved array


def test_q244_reaches_the_run_and_the_estimate() -> None:
    """``Settings.compat`` alone scales the weights the source uses, and nothing else."""
    from pyproteus.acoustic.main import prepare_simulation
    from pyproteus.estimate import _setup, estimate_memory

    m, n = (prepare_simulation(_setup(_tiny_curved(c))).transducer for c in ("matlab", "native"))
    assert n.integration_weights == pytest.approx(0.5 * m.integration_weights, rel=1e-12)
    np.testing.assert_array_equal(n.integration_points, m.integration_points)

    for c in ("matlab", "native"):
        s = _tiny_curved(c)
        s.Transducer.ElementWidth = 1.5 * float(np.squeeze(s.Transducer.Pitch))
        if c == "matlab":
            estimate_memory(s)
        else:
            with pytest.raises(ValueError, match="A curved array needs 0 < Transducer"):
                estimate_memory(s)


def test_q244_run_identity() -> None:
    """Only native runs with a curved array get a new identity (no resume across the change)."""
    from pyproteus.jobs.runner import _identity_options

    options = {"pml_rounding": "floor", "compat": "native", "rng": "numpy"}
    curved = _tiny_curved("native")
    linear = _tiny_curved("native")
    linear.Transducer.Configuration = "Linear"
    assert _identity_options(options, curved, "native") == {**options, "curved_source_scale": True}
    assert _identity_options(options, linear, "native") == options
    assert _identity_options(options, curved, "matlab") == {"pml_rounding": "floor"}
