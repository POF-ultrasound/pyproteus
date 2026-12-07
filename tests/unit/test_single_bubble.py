"""Single-bubble simulator (``microbubble-simulator/main.m`` port) without MATLAB."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pyproteus import microbubble as mb


def test_get_pulse_shape_and_offsets() -> None:
    p = mb.get_pulse(1.7e6, 1, 250e3)
    assert p.fs == 250e6 and p.f == 1.7e6 and p.w == 2 * np.pi * 1.7e6
    assert p.p.shape == (1, p.t.size) and p.dp.shape == p.p.shape
    np.testing.assert_allclose(np.diff(p.t), 1 / 250e6, rtol=1e-6)
    assert p.p[0, 0] == pytest.approx(0, abs=1e-6) and p.p[0, -1] == pytest.approx(0, abs=1e-6)
    # normalised to the amplitude before the (tiny) offset removal
    assert np.abs(p.p).max() == pytest.approx(250e3, rel=1e-3)
    # dp is the derivative of p (spectral), compare with finite differences
    fd = np.gradient(p.p[0], p.t)
    assert np.abs(fd - p.dp[0]).max() < 0.02 * np.abs(p.dp).max()


def test_get_pulse_cycles_lengthen_the_pulse() -> None:
    a, b = mb.get_pulse(2.5e6, 1, 1e5), mb.get_pulse(2.5e6, 3, 1e5)
    assert b.t.size - a.t.size == 200  # two more cycles of 2.5 MHz at 250 MHz


def test_get_pulse_rejects_other_rates() -> None:
    with pytest.raises(ValueError, match="Sampling rate"):
        mb.get_pulse(1.7e6, 1, 1e5, fs=100e6)


def test_calc_scatter_matches_formula() -> None:
    t = np.arange(400) / 100e6
    R = 2e-6 * (1 + 0.1 * np.sin(2 * np.pi * 2e6 * t))
    Rd = np.gradient(R, t)
    liquid, _ = mb.get_material_properties()
    resp = mb.BubbleResponse(R=R[None], Rdot=Rd[None], t=t, T=np.ones(1))
    ts, ps = mb.calc_scatter(resp, liquid, 0.01)
    np.testing.assert_allclose(ts, t + 0.01 / liquid.c)
    dt = t[1] - t[0]
    Rdd = np.empty_like(Rd)
    Rdd[1:-1] = (Rd[2:] - Rd[:-2]) / (2 * dt)
    Rdd[0], Rdd[-1] = (Rd[1] - Rd[0]) / (2 * dt), (Rd[-1] - Rd[-2]) / (2 * dt)  # halved ends
    np.testing.assert_allclose(ps[0], liquid.rho * R / 0.01 * (2 * Rd**2 + R * Rdd), rtol=1e-12)
    _, ps_near = mb.calc_scatter(resp, liquid, 0.01, nearfield=True)
    assert np.abs(ps_near - ps).max() < 1e-9 * np.abs(ps).max()  # r^-3 term negligible at 1 cm


def test_calc_scatter_rows_are_independent_bubbles() -> None:
    t = np.arange(300) / 100e6
    R = np.vstack([2e-6 * (1 + a * np.sin(2 * np.pi * 2e6 * t)) for a in (0.1, 0.3)])
    Rd = np.gradient(R, t, axis=1)
    liquid, _ = mb.get_material_properties()
    _, both = mb.calc_scatter(mb.BubbleResponse(R=R, Rdot=Rd, t=t, T=np.ones(2)), liquid, 0.01)
    for i in range(2):
        resp = mb.BubbleResponse(R=R[i : i + 1], Rdot=Rd[i : i + 1], t=t, T=np.ones(1))
        np.testing.assert_array_equal(both[i], mb.calc_scatter(resp, liquid, 0.01)[1][0])


def test_get_pulse_rejects_too_short_transfer() -> None:
    tf = np.ones(500, complex)
    with pytest.raises(ValueError, match="longer than the transfer function"):
        mb.get_pulse(1.7e6, 1, 1e5, transfer=tf)


def test_spectrum_zero_padding_keeps_common_bins() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(100)
    f1, s1 = mb.spectrum(x, 1e-8)
    f4, s4 = mb.spectrum(x, 1e-8, n=400)
    np.testing.assert_allclose(f4[::4], f1)
    np.testing.assert_allclose(s4[::4], s1, rtol=1e-12)


def test_single_bubble_response_main_m_defaults() -> None:
    """``main.m``: 2.14 µm at 1.7 MHz; the bubble expands and compresses, echo peaks near f0-2f0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mb.single_bubble_response(amplitude=250e3)
    R = res.response.R[0]
    assert R[0] == pytest.approx(2.14e-6)
    assert 1.3 < R.max() / R[0] < 2.0 and 0.3 < R.min() / R[0] < 0.7
    assert R[-1] == pytest.approx(2.14e-6, rel=1e-2)  # rings down by the end
    f, S = res.spectrum(8192)
    half = f.size // 2
    assert 1.0e6 < f[np.argmax(S[1:half]) + 1] < 3.5e6
    assert res.t_scatter[0] == pytest.approx(0.01 / res.liquid.c)
