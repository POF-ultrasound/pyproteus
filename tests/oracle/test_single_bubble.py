"""Oracle tests: single-bubble simulator (``microbubble-simulator/main.m``), paper Part I Fig. 7.

Classes (D-13): ``getPulse`` (time axis, pressure and its derivative) and ``calc_scatter`` on the
same response: float, 1e-9 rel (of the signal's max). The whole ``main.m`` chain (pulse → Segers
shell → ``calcBubbleResponse`` → scatter): bubble-radius class on ``x = R/R0 - 1`` and
``xdot`` (D-22, as ``test_microbubble_model.py``), scattered pressure 1e-3 × max (it is a
difference quotient of ``Rdot``, so it inherits the radius class).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from pyproteus import microbubble as mb
from tests.oracle.helpers import from_matlab, put, row, vec
from tests.oracle.test_microbubble_model import (
    g17,
    ode_errors,
    put_materials,
    put_shells,
    run_matlab_response,
)

RTOL = 1e-9
FS = 250e6


def matlab_pulse(eng: Any, f: float, ncy: int, pa: float, tresp: float) -> dict[str, np.ndarray]:
    eng.eval(
        "pyp_T = load('TransmitTransferFunctionFit.mat');"
        f"pulse = getPulse({g17(f)}, {ncy}, {g17(pa)}, pyp_T.Fs, {g17(tresp)}, false, pyp_T.Tfit);"
        "pulse.tq = pulse.t; pulse.dispProgress = false;",
        nargout=0,
    )
    return {k: vec(eng.eval(f"pulse.{k}")) for k in ("t", "p", "dp")}


def assert_rel_max(a: Any, e: Any, rel: float = RTOL, msg: str = "") -> None:
    a, e = np.asarray(a, float).ravel(), np.asarray(e, float).ravel()
    assert a.shape == e.shape, f"{a.shape} != {e.shape} {msg}"
    err = np.abs(a - e).max() / np.abs(e).max()
    assert err <= rel, f"{msg}: {err:.3e} > {rel:g}"


# f values: Fs/(2f) = 73.5 (half-cycle tie), 0.67·Fs/(2f) = 49.5 (on-time tie), main.m 1.7 MHz,
# P4-1 2.5 MHz, an odd 3.3 MHz; 1-3 cycles; non-round receive times
PULSES = [
    (FS / 147, 1, 200e3, 4e-6),
    (0.67 * FS / 99, 2, 250e3, 3.3e-6),
    (1.7e6, 1, 250e3, 4e-6),
    (2.5e6, 2, 200e3, 2e-6),
    (3.3e6, 3, 1e3, 5.123e-6),
]


@pytest.mark.parametrize("f,ncy,pa,tresp", PULSES)
def test_get_pulse(matlab_engine, f: float, ncy: int, pa: float, tresp: float) -> None:
    ref = matlab_pulse(matlab_engine, f, ncy, pa, tresp)
    pulse = mb.get_pulse(f, ncy, pa, FS, tresp)
    assert pulse.t.size == ref["t"].size
    np.testing.assert_allclose(pulse.t, ref["t"], rtol=RTOL, atol=1e-20)
    assert_rel_max(pulse.p, ref["p"], msg="p")
    assert_rel_max(pulse.dp, ref["dp"], msg="dp")
    assert pulse.w == 2 * np.pi * f and pulse.p.shape == (1, ref["t"].size)


def test_get_pulse_rejects_other_rates() -> None:
    with pytest.raises(ValueError, match="Sampling rate"):
        mb.get_pulse(1.7e6, 1, 1e5, fs=100e6)


@pytest.mark.parametrize("nearfield", [False, True])
def test_calc_scatter(matlab_engine, nearfield: bool) -> None:
    """Same (synthetic, odd-length) response through both: float class; warning on low rate."""
    eng = matlab_engine
    rng = np.random.default_rng(3)
    t = np.arange(0, 1001) / 50e6  # odd length
    R = 2e-6 * (1 + 0.3 * np.sin(2 * np.pi * 2e6 * t) + 0.01 * rng.standard_normal(t.size))
    Rdot = np.gradient(R, t)
    put(eng, pyp_t=row(t), pyp_R=row(R), pyp_Rd=row(Rdot))
    eng.eval(
        "pyp_resp = struct('t', pyp_t, 'R', pyp_R, 'Rdot', pyp_Rd);"
        "[pyp_l, ~] = getMaterialProperties();"
        "pyp_b.r0 = 0.0123; pyp_pu = struct('fs', 50e6, 'f', 3e6);"
        "warning('off','all');"
        f"pyp_s = calc_scatter(pyp_resp, pyp_l, pyp_b, pyp_pu, {str(nearfield).lower()});"
        "warning('on','all');",
        nargout=0,
    )
    liquid, _ = mb.get_material_properties()
    resp = mb.BubbleResponse(R=R[None], Rdot=Rdot[None], t=t, T=np.ones(1))
    pulse = mb.Pulse(t=t, p=R[None], tq=t, w=1.0, f=3e6, fs=50e6)
    with pytest.warns(UserWarning, match="Insufficient sampling rate"):
        ts, ps = mb.calc_scatter(resp, liquid, 0.0123, pulse, nearfield)
    np.testing.assert_allclose(ts, vec(eng.eval("pyp_s.t")), rtol=RTOL)
    assert_rel_max(ps[0], vec(eng.eval("pyp_s.ps")), msg="ps")


@pytest.mark.parametrize("pa", [200e3, 250e3])
def test_main_m_chain(matlab_engine, pa: float) -> None:
    """``main.m`` (2.14 µm, Segers sig_0 = 10 mN/m, Prosperetti, 1.7 MHz, 1 cycle) end to end;
    250 kPa is the paper's Fig. 7 amplitude, 200 kPa ``main.m``'s."""
    eng = matlab_engine
    R0 = np.array([2.14e-6])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mb.single_bubble_response(R0=2.14e-6, f=1.7e6, amplitude=pa, n_cycles=1)
    put_materials(eng, res.liquid, res.gas)
    put_shells(eng, R0, "Segers", 10e-3)
    matlab_pulse(eng, 1.7e6, 1, pa, 4e-6)
    R_ref, Rd_ref, t_ref = run_matlab_response(eng)
    np.testing.assert_allclose(res.response.t, t_ref, rtol=RTOL, atol=1e-20)
    T = float(np.sqrt(res.liquid.rho * R0[0] ** 2 / res.liquid.P0))
    err = ode_errors(R0, T, res.response.R, res.response.Rdot, R_ref, Rd_ref)
    assert err.max() <= 1, f"bubble class: {err.max():.3f} of the bound"
    put(eng, pyp_R=row(R_ref[0]), pyp_Rd=row(Rd_ref[0]), pyp_t=row(t_ref))
    eng.eval(
        "pyp_s = calc_scatter(struct('t',pyp_t,'R',pyp_R,'Rdot',pyp_Rd), liquid,"
        " struct('r0',0.01), pulse, false);",
        nargout=0,
    )
    ps_ref = vec(eng.eval("pyp_s.ps"))
    assert_rel_max(res.p_scatter, ps_ref, rel=1e-3, msg="scattered pressure")
    # spectrum peak (the figure's quantity) at the same frequency bin
    f, S = res.spectrum()
    S_ref = np.abs(np.fft.fft(ps_ref))
    half = f.size // 2
    assert np.argmax(S[:half]) == np.argmax(S_ref[:half])
    assert from_matlab(eng.eval("numel(pyp_s.t)")).item() == res.t_scatter.size
