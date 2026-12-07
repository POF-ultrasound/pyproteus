"""Single-bubble simulator: ports of ``microbubble-simulator/main.m`` and its helpers.

PROTEUS' stand-alone Rayleigh–Plesset script (``main.m``) drives one bubble with the pulse of
the P4-1 transducer (``getPulse.m``: a three-level drive signal through the measured transmit
transfer function) and computes the scattered pressure (``calc_scatter.m``, Keller–Kolodner).
Part I of the PROTEUS paper (Fig. 7) shows its result for a 2.14 µm bubble at 1.7 MHz.

- :func:`get_pulse`: port of ``getPulse.m`` (+ ``compute_bandwidth``, ``getDriveSignal``,
  ``getPressure``, ``removeOffsets``); the transfer function defaults to the shipped
  ``TransmitTransferFunctionFit.mat`` (P4-1, 250 MHz).
- :func:`calc_scatter`: port of ``calc_scatter.m``, rows = bubbles.
- :func:`spectrum`: ``|FFT(ps)|·dt`` as in ``plot_results.m``, on the frequency axis
  ``k·fs/N`` (``plot_results.m`` uses ``linspace(0, fs, N)``, a plot-only axis stretch of
  ``N/(N-1)``; ``docs/PARITY.md``).
- :func:`single_bubble_response`: ``main.m`` as one call (pulse, shell, response, scatter).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.numerics import colon, matlab_round

from .dynamics import BubbleResponse, Pulse, calc_bubble_response
from .model import EqParam, GasProps, Liquid, Shell, get_material_properties, get_shell_properties

__all__ = [
    "SingleBubbleResult",
    "calc_scatter",
    "get_pulse",
    "single_bubble_response",
    "spectrum",
    "transmit_transfer_function",
]

#: Sampling rate of the shipped transfer functions (``getPressure`` requires it).
TRANSFER_FS = 250e6
#: Fraction of a half cycle at the high level in the three-level drive (``getDriveSignal``).
ON_FRACTION = 0.67


def transmit_transfer_function() -> tuple[np.ndarray, float]:
    """``(Tfit, Fs)`` of ``TransmitTransferFunctionFit.mat`` (P4-1 transmit, 250 MHz)."""
    from pyproteus import data

    t = data.load("TransmitTransferFunctionFit.mat")
    return np.asarray(t["Tfit"]).reshape(-1), float(np.asarray(t["Fs"]).reshape(-1)[0])


def _bandwidth(tfit: np.ndarray, fs: float) -> float:
    """-6 dB bandwidth (Hz) of the transfer function (``compute_bandwidth``)."""
    with np.errstate(divide="ignore"):  # zero bins → -Inf, as MATLAB
        y = 20 * np.log10(np.abs(tfit) / np.abs(tfit).max())
    n = y.size
    half = y[: int(matlab_round(n / 2))]
    idx = np.flatnonzero(half > -6)
    return float((idx[-1] - idx[0]) / n * fs)


def _drive_signal(n_cycles: int, f: float, fs: float, n: int) -> np.ndarray:
    """Alternating +1/-1 block pulses, ``n_cycles`` cycles (``getDriveSignal``)."""
    nt = fs / f
    nt_half = int(matlab_round(fs / (2 * f)))
    nt_on = int(matlab_round(ON_FRACTION * fs / (2 * f)))
    v = np.zeros(n)
    for k in range(1, n_cycles + 1):
        start = 1 + int(matlab_round((k - 1) * nt))  # 1-based, as in MATLAB
        if start + nt_half + nt_on > n:  # MATLAB would grow V past the transfer function
            raise ValueError(f"{n_cycles} cycles at {f:g} Hz do not fit in {n} samples")
        v[start - 1 : start + nt_on] = 1.0
        start += nt_half
        v[start - 1 : start + nt_on] = -1.0
    return v


def _pressure(v: np.ndarray, tfit: np.ndarray, fs: float, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Pressure and its time derivative of drive ``v`` through ``tfit``, max|p| = 1."""
    if fs != TRANSFER_FS:
        raise ValueError(
            "Sampling rate of pulse should be the same as sampling rate of transfer function."
        )
    if m > v.size:  # MATLAB p(1:M) errors here
        raise ValueError(
            f"pulse of {m} samples is longer than the transfer function ({v.size} samples)"
        )
    pfft = tfit * np.fft.fft(v)
    p = np.real(np.fft.ifft(pfft))
    n = pfft.size
    omega = 2 * np.pi * np.arange(n) / n * fs
    lo = int(np.ceil(n / 2 + 1)) - 1  # MATLAB omega(ceil(N/2+1):N) = -omega(floor(1+N/2):-1:2)
    omega[lo:] = -omega[int(np.floor(1 + n / 2)) - 1 : 0 : -1]
    dp = np.real(np.fft.ifft(1j * omega * pfft))
    p, dp = p[:m], dp[:m]
    p0 = np.abs(p).max()
    return p / p0, dp / p0


def _remove_offsets(p: np.ndarray) -> np.ndarray:
    a, b = p[0], p[-1]
    n = p.size
    return p - a - (b - a) / (n - 1) * np.arange(n)


def get_pulse(
    f: float,
    n_cycles: int,
    amplitude: float,
    fs: float = TRANSFER_FS,
    t_resp: float = 4e-6,
    transfer: ArrayLike | None = None,
) -> Pulse:
    """Port of ``getPulse.m``: transmit pulse of a transducer driven by a three-level signal.

    Parameters
    ----------
    f
        Centre frequency (Hz).
    n_cycles
        Number of drive cycles.
    amplitude
        Peak acoustic pressure (Pa) of the normalised waveform.
    fs
        Sampling rate (Hz); must equal the transfer function's (250 MHz).
    t_resp
        Receive time after the pulse (s).
    transfer
        Complex transfer function (FFT bins at ``fs``); default: P4-1 transmit
        (:func:`transmit_transfer_function`).

    Returns
    -------
    Pulse
        ``t`` (``0:1/fs:T_drive + 2/Df + t_resp``), ``p`` (one row), ``tq = t``,
        ``w = 2πf``, ``f``, ``fs`` and ``dp`` (time derivative of ``p``).
    """
    tfit = transmit_transfer_function()[0] if transfer is None else np.asarray(transfer)
    tfit = tfit.reshape(-1)
    df = _bandwidth(tfit, fs)
    t = colon(0.0, 1 / fs, n_cycles / f + 2 / df + t_resp)
    v = _drive_signal(n_cycles, f, fs, tfit.size)
    p, dp = _pressure(v, tfit, fs, t.size)
    p = _remove_offsets(p)
    return Pulse(
        t=t, p=(p * amplitude)[None, :], tq=t, w=2 * np.pi * f, f=f, fs=fs,
        dp=(dp * amplitude)[None, :],
    )  # fmt: skip


def calc_scatter(
    response: BubbleResponse,
    liquid: Liquid,
    r0: float,
    pulse: Pulse | None = None,
    nearfield: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of ``calc_scatter.m``: scattered pressure at distance ``r0`` (Keller–Kolodner).

    Returns ``(t_s, ps)``: ``t_s = t + r0/c`` and ``ps`` with one row per bubble (each row is
    the single-bubble result; MATLAB's ``diff`` on a bubbles-by-time matrix would act across
    bubbles, ``docs/PARITY.md``). The radial
    acceleration is the mean of the left and right differences (one-sided at the ends, halved,
    as in PROTEUS). With ``nearfield`` the ``r^-3`` term is kept.
    """
    t = np.asarray(response.t, dtype=np.float64).reshape(-1)
    R = np.atleast_2d(response.R)
    Rdot = np.atleast_2d(response.Rdot)
    if (
        pulse is not None
        and pulse.fs is not None
        and pulse.f is not None
        and pulse.fs < pulse.f * 20
    ):
        warnings.warn(
            "Insufficient sampling rate for accurate computation of scattered pressure.",
            stacklevel=2,
        )
    dt = np.mean(np.diff(t))
    d = np.diff(Rdot, axis=1) / dt / 2
    Rdd = np.zeros_like(Rdot)
    Rdd[:, :-1] = d
    Rdd[:, 1:] += d
    ps = liquid.rho * R / r0 * (2 * Rdot**2 + R * Rdd)
    if nearfield:
        ps = liquid.rho * R / r0 * ((2 * Rdot**2 + R * Rdd) - R**3 * Rdot**2 / (2 * r0**3))
    return t + r0 / liquid.c, ps


def spectrum(ps: ArrayLike, dt: float, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(f, |FFT(ps)|·dt)`` along the last axis, ``f = k/(n dt)`` (full two-sided range).

    ``n`` zero-pads the signal to ``n`` samples (finer frequency grid, same magnitudes at the
    common frequencies); default: the signal's length, as ``plot_results.m``.
    """
    ps = np.asarray(ps, dtype=np.float64)
    n = ps.shape[-1] if n is None else int(n)
    return np.arange(n) / (n * dt), np.abs(np.fft.fft(ps, n=n, axis=-1)) * dt


@dataclass
class SingleBubbleResult:
    """Outputs of :func:`single_bubble_response` (SI units)."""

    pulse: Pulse
    response: BubbleResponse
    eqparam: EqParam
    shell: Shell
    liquid: Liquid
    gas: GasProps
    t_scatter: np.ndarray
    p_scatter: np.ndarray  # (n_t,)

    def spectrum(self, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Spectrum of the scattered pressure (``plot_results.m``; ``n``: zero-padded length)."""
        return spectrum(self.p_scatter, float(np.mean(np.diff(self.response.t))), n)


def single_bubble_response(
    R0: float = 2.14e-6,
    f: float = 1.7e6,
    amplitude: float = 200e3,
    n_cycles: int = 1,
    *,
    shell_model: str = "Segers",
    sig_0: float = 10e-3,
    thermal_model: str = "Prosperetti",
    r0: float = 0.01,
    t_resp: float = 4e-6,
    nearfield: bool = False,
    step_control: str = "independent",
) -> SingleBubbleResult:
    """``microbubble-simulator/main.m`` as a function (its defaults are the defaults here).

    One bubble of radius ``R0`` driven by the P4-1 pulse (:func:`get_pulse`), shell
    ``shell_model`` with initial surface tension ``sig_0``, thermal model ``thermal_model``;
    scattered pressure at ``r0`` without the near-field term.
    """
    pulse = get_pulse(f, n_cycles, amplitude, TRANSFER_FS, t_resp)
    liquid, gas = get_material_properties()
    liquid.ThermalModel = thermal_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 'uncertain' radius range warnings of the fits
        shell = get_shell_properties(np.array([R0]), shell_model, sig_0, liquid)
    response, eqparam = calc_bubble_response(
        liquid,
        gas,
        shell,
        np.array([R0]),
        pulse,
        step_control=step_control,  # type: ignore[arg-type]
    )
    ts, ps = calc_scatter(response, liquid, r0, pulse, nearfield)
    return SingleBubbleResult(pulse, response, eqparam, shell, liquid, gas, ts, ps[0])
