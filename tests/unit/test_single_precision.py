"""Single-precision kernels (M5 piece C): float32/complex64 end to end, checked against float64.

``DATA_CAST = 'single'``/``'gpuArray-single'`` (homogeneous propagation) and
``DATA_CAST_RF = 'single'``/``'gpuArray-single'`` (``compute_RF``) compute in
float32/complex64, as MATLAB PROTEUS does. Checks:

- the exact phase reduction (``_split_cycles``) and the spectral factor;
- no float64/complex128 array on the device in the single path (CuPy stand-in
  from ``test_homogeneous_backend``: every device array's dtype is recorded);
- float32 vs float64 results at the single class (1e-6 × max, D-13) on a
  PROTEUS-like geometry (sources up to 4.5 cm, 62.5 MHz), direct and gridded;
  MATLAB's own single kernel (phase rounded as a product, emulated here) misses
  that class, which is why the phase is reduced exactly (docs/PARITY.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from pyproteus.acoustic import homogeneous as hom
from pyproteus.acoustic import rf as rfmod
from tests.unit import test_homogeneous_backend as tb

FS = 62.5e6
DT = 1 / FS
C0 = 1540.0
MED = {"c": C0, "a": 0.5, "b": 1.1}
MEDIUM_MAPS = {"density": 1000.0, "sound_speed": C0, "alpha_coeff": 0.5, "alpha_power": 1.1}
SINGLE = 1e-6  # single class (D-13), relative to max|x|


def rel(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def bubbles(n_src: int = 60, n_sen: int = 48, nt: int = 1500, seed: int = 0):
    """Bubbles in a 4 × 2 × 1 cm box, sensors on a 1.4 cm linear array at x = 0."""
    rng = np.random.default_rng(seed)
    t = np.arange(nt) * DT
    t0 = rng.uniform(0.5e-6, max(1e-6, 0.4 * nt * DT), (n_src, 1))
    f0 = rng.uniform(2e6, 4e6, (n_src, 1))
    env = np.exp(-(((t - t0) / 4e-7) ** 2))
    ms = rng.uniform(0.2, 2.0, (n_src, 1)) * 1e-12 * env * np.sin(2 * np.pi * f0 * (t - t0))
    src = np.column_stack(
        [
            rng.uniform(5e-3, 45e-3, n_src),
            rng.uniform(-10e-3, 10e-3, n_src),
            rng.uniform(-0.5e-3, 0.5e-3, n_src),
        ]
    )
    sen = np.zeros((n_sen, 3))
    sen[:, 1] = (np.arange(n_sen) - (n_sen - 1) / 2) * 0.3e-3
    return ms, src, sen, nt


# ---------------------------------------------------------------------------
# Phase reduction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_freq", [2, 151, 1501, 4097, 5001, 30001, 65537, 300001])
def test_split_cycles_is_exact(n_freq: int) -> None:
    rng = np.random.default_rng(n_freq)
    u = np.concatenate([rng.uniform(-3, 3, 60), [0.0, 0.5, -0.5, 1.0, 1e-9, 0.49999999]])
    terms, u_res = hom._split_cycles(u, n_freq, np.float32)
    assert len(terms) <= 4 and u_res.dtype == np.float32
    k = np.arange(n_freq)
    for u_j in terms:  # every term's product is exact in float32
        assert u_j.dtype == np.float32
        np.testing.assert_array_equal(
            u_j[:, None] * k.astype(np.float32), u_j.astype(float)[:, None] * k
        )
    assert np.max(np.abs(u_res)) * (n_freq - 1) <= 0.5  # rounded part ≤ half a cycle
    total = sum(t.astype(float) for t in terms) + u_res.astype(float)
    np.testing.assert_allclose(total, u - np.rint(u), rtol=0, atol=1e-7 / n_freq)  # bans: allow


@pytest.mark.parametrize("n_freq", [1501, 5001, 20001, 65537, 300001])
def test_spectral_factor_phase_is_exact_for_any_length(n_freq: int) -> None:
    """``exp(-2 pi i k u)`` in complex64 within ~2 float32 ulps of pi of the exact value."""
    u = np.random.default_rng(n_freq).uniform(-0.5, 0.5, 30)
    G = hom._spectral_factor(u, n_freq, np, np.float32)
    assert G.dtype == np.complex64
    exact = np.exp(-2j * np.pi * (np.outer(u, np.arange(n_freq)) % 1.0))
    assert np.max(np.abs(G - exact)) < 1e-6
    # a direct float32 product (MATLAB single) is far off on the same bins
    naive = np.exp(
        -2j * np.pi * (u.astype(np.float32)[:, None] * np.arange(n_freq, dtype=np.float32))
    )
    assert np.max(np.abs(naive - exact)) > 1e-4


def test_cpu_single_path_dtypes() -> None:
    ms, _, _, nt = bubbles(n_src=3, n_sen=4, nt=200)
    S = hom._source_spectra(ms, FS, nt, 2 * nt, np, np.float32)
    G = hom._Kernel(hom._Medium(MED), FS, 2 * nt, np, np.float32).green(np.ones((4, 3)) * 1e-2)
    assert S.dtype == G.dtype == np.complex64
    assert hom._irfft(G, 2 * nt, np).dtype == np.float32


def test_spectral_factor_single_vs_double() -> None:
    rng = np.random.default_rng(3)
    r = rng.uniform(1e-3, 0.06, (7, 5))
    k64 = hom._Kernel(hom._Medium(MED), FS, 3000, np, np.float64).green(r)
    k32 = hom._Kernel(hom._Medium(MED), FS, 3000, np, np.float32).green(r)
    assert k64.dtype == np.complex128 and k32.dtype == np.complex64
    # relative to each pair's 1/(4 pi r): a few float32 ulps
    g = 1 / (4 * np.pi * r)[..., None]
    assert np.max(np.abs(k32 - k64) / g) < 2e-6
    # and the factor itself: exp(-r alpha) * exp(-2 pi i r f/c(f)) / (4 pi r)
    f = np.arange(1501) / 3000 * FS
    alpha, disp = hom._Medium(MED).spectral_terms(f)
    direct = np.exp(-r[..., None] * (alpha + 2j * np.pi * (f / C0 + disp))) * g
    assert np.max(np.abs(k64 - direct) / g) < 1e-9


def test_zero_distance_is_silent_in_single() -> None:
    G = hom._Kernel(hom._Medium(MED), FS, 400, np, np.float32).green(np.array([0.0, 1e-3]))
    assert not G[0].any() and G[1].all()


# ---------------------------------------------------------------------------
# float32 vs float64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gridded", [False, True], ids=["exact", "gridded"])
def test_propagation_single_vs_double(gridded: bool) -> None:
    ms, src, sen, nt = bubbles()
    kw = {"dt": DT, "nt": nt, "medium": MED, "gridded": gridded, "max_array_elements": 2**22}
    p64 = hom.propagate_homogeneous(ms, src, sen, **kw)
    p32 = hom.propagate_homogeneous(ms.astype(np.float32), src, sen, dtype=np.float32, **kw)
    assert p32.dtype == np.float32 and p64.dtype == np.float64
    assert rel(p32, p64) <= SINGLE


def test_propagation_single_beats_matlab_style_single() -> None:
    """The exact phase reduction is what keeps float32 within the class.

    MATLAB single multiplies ``r`` and ``f/c`` in single precision; emulated here
    (product of float32 ``r`` and complex64 ``K``), the same geometry misses
    1e-6 by an order of magnitude.
    """
    ms, src, sen, nt = bubbles(n_src=20, n_sen=16)
    r = np.linalg.norm(sen[:, None] - src[None], axis=2)
    L = 2 * nt
    f = np.arange(L // 2 + 1) / L * FS
    alpha, disp = hom._Medium(MED).spectral_terms(f)
    K32 = (alpha + 2j * np.pi * (f / C0 + disp)).astype(np.complex64)
    G = (-r.astype(np.float32))[..., None] * K32
    G = np.exp(G) / (4 * np.pi * r.astype(np.float32))[..., None]
    S = hom._source_spectra(ms, FS, nt, L, np, np.float32)
    naive = np.fft.irfft(np.einsum("smf,mf->sf", G, S), n=L, axis=-1)[:, :nt]
    p64 = hom.propagate_homogeneous(ms, src, sen, dt=DT, nt=nt, medium=MED)
    p32 = hom.propagate_homogeneous(ms, src, sen, dt=DT, nt=nt, medium=MED, dtype=np.float32)
    assert rel(p32, p64) <= SINGLE < rel(naive, p64)


def test_calc_scatter_attenuated_single() -> None:
    ms, src, sen, nt = bubbles(n_src=4, n_sen=6)
    r = np.linalg.norm(sen[:, None] - src[None], axis=2)
    kg = {"dt": DT, "Nt": nt}
    p64 = hom.calc_scatter_attenuated(ms, MED, kg, r)
    p32 = hom.calc_scatter_attenuated(ms.astype(np.float32), MED, kg, r)
    assert p32.dtype == np.float32
    assert rel(p32, p64) <= SINGLE


def rf_problem(seed: int = 2, n_el: int = 32, n_int: int = 5, n_sen: int = 40, m: int = 1500):
    rng = np.random.default_rng(seed)
    T = {
        "integration_points": np.zeros((n_el, n_int, 3)),
        "integration_receive_apodization": rng.uniform(0.5, 1, (n_el, n_int)),
        "integration_receive_delays": rng.uniform(0, 1.5e-6, (n_el, n_int)),  # lens delays
        "integration_weights": rng.uniform(0.5, 1, (n_el, n_int)),
        "ReceiveImpulseResponse": np.sin(np.linspace(0, 6 * np.pi, 250)) * np.hanning(250),
        "SamplingRate": 250e6,
    }
    W = rng.random((n_el * n_int, n_sen))
    t = np.arange(m) * DT
    t0 = rng.uniform(2e-6, 15e-6, (n_sen, 1))
    p = np.exp(-(((t - t0) / 4e-7) ** 2)) * np.sin(2 * np.pi * 3e6 * (t - t0))
    return T, W, p.astype(np.float32)  # k-Wave sensor data are single


@pytest.mark.parametrize("rf_type", [None, "pressure"])
def test_compute_rf_single_vs_double(rf_type) -> None:
    T, W, p = rf_problem()
    rp = {"RF_type": rf_type} if rf_type else {}
    rf64 = rfmod.compute_RF(T, {"p": p}, W, {"dt": DT}, {**rp, "DATA_CAST_RF": "double"})
    rf32 = rfmod.compute_RF(T, {"p": p}, W, {"dt": DT}, {**rp, "DATA_CAST_RF": "single"})
    assert rf32.dtype == np.float32 and rf64.dtype == np.float64
    assert rf32.shape == rf64.shape
    assert rel(rf32, rf64) <= SINGLE


# ---------------------------------------------------------------------------
# No silent upcasts on the device
# ---------------------------------------------------------------------------


@pytest.fixture
def device_dtypes(fake_cupy: tb.FakeCuPy, monkeypatch: pytest.MonkeyPatch) -> set:
    """Dtypes of every device array the CuPy stand-in creates."""
    seen: set = set()
    real_wrap = tb._wrap

    def wrap(x):
        if isinstance(x, np.ndarray):
            seen.add(x.dtype)
        return real_wrap(x)

    monkeypatch.setattr(tb, "_wrap", wrap)
    real_device_array = tb.DeviceArray.__init__

    def init(self, a):
        seen.add(np.asarray(a).dtype)
        real_device_array(self, a)

    monkeypatch.setattr(tb.DeviceArray, "__init__", init)
    return seen


fake_cupy = tb.fake_cupy  # fixture
SINGLE_DTYPES = {np.dtype(np.float32), np.dtype(np.complex64)}
ALLOWED = SINGLE_DTYPES | {np.dtype(np.bool_), np.dtype(np.int64), np.dtype(np.intp)}


@pytest.mark.parametrize("gridded", [False, True], ids=["exact", "gridded"])
def test_single_propagation_has_no_double_array_on_device(device_dtypes: set, gridded) -> None:
    ms, src, sen, nt = bubbles(n_src=6, n_sen=8, nt=300)
    rp = {"DATA_CAST": "gpuArray-single", "gridded": gridded, "MaxArrayElements": 20000}
    source = {"points": src, "mass_source": ms.astype(np.float32)}
    out = hom.run_simulation_homogeneous(
        rp, {"dt": DT, "Nt": nt}, MEDIUM_MAPS, source, {"points": sen}
    )["p"]
    assert out.dtype == np.float32
    assert SINGLE_DTYPES <= device_dtypes <= ALLOWED, device_dtypes
    # the double class does use double arrays (the recorder works)
    device_dtypes.clear()
    hom.run_simulation_homogeneous(
        {**rp, "DATA_CAST": "gpuArray-double"},
        {"dt": DT, "Nt": nt},
        MEDIUM_MAPS,
        {"points": src, "mass_source": ms},
        {"points": sen},
    )
    assert np.dtype(np.complex128) in device_dtypes


def test_single_rf_has_no_double_array_on_device(device_dtypes: set) -> None:
    T, W, p = rf_problem(n_el=6, n_int=3, n_sen=8, m=200)
    rf = rfmod.compute_RF(T, {"p": p}, W, {"dt": DT}, {"DATA_CAST_RF": "gpuArray-single"})
    assert rf.dtype == np.float32
    assert SINGLE_DTYPES <= device_dtypes <= ALLOWED, device_dtypes


def test_estimate_uses_the_kernel_dtype() -> None:
    """``estimate_memory``: complex64 propagation temporaries for the single classes."""
    from pathlib import Path

    from pyproteus.config import load_settings_json
    from pyproteus.estimate import estimate_memory

    tiny = Path(__file__).parent / "data" / "main_rf_tiny.json"
    est = estimate_memory(load_settings_json(tiny))
    item = next(i for i in est.items if i.name == "propagation temporaries")
    assert "complex64" in item.note
    # the larger of the interaction stage and the receive stage (B-335), complex64 = 8 B
    interaction = 3 * 8 * min(2**26 // 4, est.quantities["bubbles_per_pulse"] ** 2 * 64)
    nt3 = est.quantities["steps_receive"]
    assert interaction <= item.nbytes <= max(interaction, 4 * 8 * (2**26 // 4) + 4 * nt3 * nt3)
