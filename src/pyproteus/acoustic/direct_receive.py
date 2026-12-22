"""Direct element receive: bubble echoes from the bubble to the transducer elements (native).

PROTEUS's hybrid receive radiates every bubble to the transducer *voxels* and interpolates from
the voxels to the integration points of the elements (a truncated band-limited stencil). The
bubble echoes come from a formula, so the voxels are not needed: here the element pressure is the
surface integral itself,

``p_e(t) = sum_b sum_q w_q (dm_b/dt * g_r)(t - tau_q) / (4 pi r)``,  ``r = |x_q - x_b|``,

with the propagation of :mod:`~pyproteus.acoustic.homogeneous` (same loss, dispersion and
``1/(4 pi r)``) and the lens delay ``tau_q``. Transmit and tissue echo still come from k-Wave.

Per bubble only what radiates is computed (:func:`echo_windows`): the shortest piece of ``dm/dt``
that holds all but a fraction ``tol**2`` of its energy. The window is measured on each bubble's
own signal, so it follows the drive whatever it is (short pulse, chirp, custom waveform, bubble
interactions, scattering in the tissue) and the discarded part is bounded by construction. Each
echo is then added to the element signal at its own arrival time.

The quadrature is Gauss-Legendre over the element surface for linear and curved arrays, with
orders from the highest radiated frequency and the bubble positions; other arrays (``'Custom'``,
``'RCA'``, or a receive apodization) use the transducer's integration points. The sums of delayed
phases are a type-1 non-uniform FFT (Barnett, Magland & af Klinteberg 2019, SIAM J. Sci. Comput.
41(5), "exponential of semicircle" kernel): the cost per point does not depend on the bandwidth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.numerics.parallel import get_num_threads, thread_map

from ._struct import config_is as _config_is
from ._struct import get as _get
from ._struct import scalar as _scalar
from .grid import optimize_grid_size
from .homogeneous import _irfft, _Medium, to_numpy

__all__ = ["ECHO_TOLERANCE", "direct_element_pressure", "echo_windows", "element_quadrature"]

#: Largest part of an echo (rms, relative to that echo) left out by its window.
ECHO_TOLERANCE = 3e-4
#: Quiet samples kept before an echo and after it (band-limited signals have no sharp ends).
_GUARD = 16
#: Kernel width [grid points] and shape of the non-uniform FFT at 2x oversampling (~1e-6).
_NUFFT_WIDTH = 7
_NUFFT_BETA = 2.30 * _NUFFT_WIDTH
#: Largest number of kernel values of a batch (memory; results do not depend on it).
MAX_BATCH_VALUES = {"cpu": 1 << 22, "gpu": 1 << 26}


def _smooth(n: int) -> int:
    """5-smooth FFT length at or slightly above ``n``."""
    return optimize_grid_size(n, [0, max(10, n // 20)], 5)


def echo_windows(signal: ArrayLike, tol: float = ECHO_TOLERANCE) -> tuple[np.ndarray, np.ndarray]:
    """``(start, stop)`` sample of each row of ``signal`` holding all but ``tol**2`` of its energy.

    Half of the discarded energy at most lies on each side. ``tol = 0`` keeps everything between
    the first and the last nonzero sample; a silent row gives ``start == stop == 0``.
    """
    if not 0 <= tol < 1:
        raise ValueError(f"tol must be in [0, 1), got {tol!r}")
    x = np.asarray(signal, dtype=np.float64)
    energy = np.cumsum(x**2, axis=1)
    total = energy[:, -1:]
    cut = 0.5 * tol**2 * total
    # summed from each end, so a small tail is not lost in the rounding of the total
    tail = np.cumsum(x[:, ::-1] ** 2, axis=1)
    start = np.argmax(energy > cut, axis=1)
    stop = x.shape[1] - np.argmax(tail > cut, axis=1)
    silent = ~(total[:, 0] > 0)
    start[silent] = stop[silent] = 0
    return start, stop


def _source_derivative(mass_source: np.ndarray, dt: float) -> np.ndarray:
    """Spectral ``dm/dt`` on the source's own length, as the homogeneous propagation."""
    n = mass_source.shape[1]
    spec = np.fft.rfft(mass_source, axis=1)
    spec *= 2j * math.pi * np.arange(spec.shape[1]) / (n * dt)
    return _irfft(spec, n, np, overwrite=True)


# ------------------------------------------------------------------ element surface


def _has_surface(T: Any) -> bool:
    """The element surface is known (linear or curved array without receive apodization)."""
    if _config_is(T, "Custom") or _config_is(T, "RCA"):
        return False
    return bool(np.all(np.asarray(_get(T, "integration_receive_apodization")) == 1))


def element_quadrature(
    transducer: Any, c_lens: float, n_lateral: int, n_elevation: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Legendre points ``(N, Q, 3)``, lens delays ``(Q,)`` and weights ``(Q,)`` (sum 1).

    ``transducer``: linear or curved, with the integration points and receive delays of
    :func:`~pyproteus.acoustic.get_transducer_integration_delays`. The delays use the same time
    origin as those, so the echoes line up with the k-Wave part of the RF.
    """
    from pyproteus.transducer import get_element_geometry, is_curved

    gy, wy = np.polynomial.legendre.leggauss(n_lateral)
    gz, wz = np.polynomial.legendre.leggauss(n_elevation)
    z = gz * _scalar(_get(transducer, "ElementHeight")) / 2
    pts0 = np.asarray(_get(transducer, "integration_points"), dtype=float)
    if is_curved(transducer):
        el = get_element_geometry(transducer)
        phi = el.theta[:, None] + gy * (el.width / 2) / el.radius
        x, y = el.center + el.radius * np.cos(phi), el.radius * np.sin(phi)
    else:
        half = _scalar(_get(transducer, "ElementWidth")) / 2
        y = pts0[:, :, 1].mean(axis=1)[:, None] + gy * half
        x = np.zeros_like(y)
    n_el = y.shape[0]
    pts = np.empty((n_el, n_lateral, n_elevation, 3))
    pts[..., 0], pts[..., 1], pts[..., 2] = x[:, :, None], y[:, :, None], z
    focus = _scalar(_get(transducer, "ElevationFocus"))
    tau = np.zeros(n_elevation)
    if np.isfinite(focus):

        def lens(z: np.ndarray) -> np.ndarray:
            return (-1 if focus > 0 else 1) * np.sqrt(z**2 + focus**2) / c_lens

        d0 = np.asarray(_get(transducer, "integration_receive_delays"), dtype=float)
        tau = lens(z) + (d0[0, 0] - lens(pts0[0, :1, 2])[0])
    return (
        pts.reshape(n_el, -1, 3),
        np.tile(tau, n_lateral),
        (wy[:, None] * wz[None, :]).reshape(-1) / 4,
    )


def _quadrature_orders(T: Any, bubbles: np.ndarray, f_max: float, c0: float) -> tuple[int, int]:
    """Gauss orders resolving the phase across an element at ``f_max`` for these bubbles.

    A phase ``a x`` over ``[-1, 1]`` needs about ``a/2`` points plus a few. In elevation the slope
    is the largest of the path to the bubbles and the lens; laterally it is at most 1.
    """
    k = 2 * math.pi * f_max / c0
    pts = np.asarray(_get(T, "integration_points"), dtype=float)
    width = float(np.max(np.ptp(pts[:, :, 1], axis=1), initial=0.0))
    try:
        width = max(width, _scalar(_get(T, "ElementWidth")))
    except (TypeError, ValueError):  # curved arrays may not have one
        width = max(width, _scalar(_get(T, "Pitch")))
    half = _scalar(_get(T, "ElementHeight")) / 2
    focus = _scalar(_get(T, "ElevationFocus"))
    depth = np.maximum(bubbles[:, 0] - pts[:, :, 0].max(), 1e-6)
    dz = np.abs(bubbles[:, 2]) + half
    slope_z = float(np.max(dz / np.hypot(dz, depth)))
    if np.isfinite(focus):
        slope_z += half / math.hypot(half, focus)  # focus 0: slope 1
    # the slope is that of the element edge; the phase is a parabola, about half of it on average
    return math.ceil(k * width / 4) + 2, math.ceil(k * half * slope_z / 2) + 6


# ------------------------------------------------------------------ non-uniform FFT


def _kernel_spectrum(k: np.ndarray, m: int) -> np.ndarray:
    """Fourier integral of the spreading kernel at the bins ``k`` of an ``m``-point FFT."""
    x, w = np.polynomial.legendre.leggauss(64)
    phi = np.exp(_NUFFT_BETA * (np.sqrt(1 - x**2) - 1))
    half = _NUFFT_WIDTH / 2
    with np.errstate(all="ignore"):  # Apple Accelerate's matmul raises spurious FP flags
        return half * (np.cos(2 * math.pi * np.outer(k, x * half) / m) @ (w * phi))


def _delay_spectra(u: Any, weights: list[Any], n_bins: int, length: int, xp: Any) -> list[Any]:
    """``sum_q a_q exp(-2 pi i k u_q / length)`` for ``k < n_bins`` and each ``a`` of ``weights``.

    ``u``: delays in samples ``(rows, Q)``; ``weights``: arrays ``(rows, Q)``.
    """
    rows, _ = u.shape
    m = _smooth(max(4 * n_bins, 4 * _NUFFT_WIDTH))
    v = u * (m / length)
    first = xp.ceil(v - _NUFFT_WIDTH / 2)
    j = xp.arange(_NUFFT_WIDTH)
    s = (first - v)[..., None] + j
    phi = xp.exp(_NUFFT_BETA * (xp.sqrt(xp.maximum(1 - (s * (2 / _NUFFT_WIDTH)) ** 2, 0.0)) - 1))
    idx = (first.astype(xp.int64)[..., None] + j) % m
    idx += xp.arange(rows)[:, None, None] * m
    idx = idx.reshape(-1)
    deconv = xp.asarray(1.0 / _kernel_spectrum(np.arange(n_bins), m))
    out = []
    for a in weights:
        g = xp.bincount(idx, weights=(phi * a[..., None]).reshape(-1), minlength=rows * m)
        out.append(xp.fft.rfft(g.reshape(rows, m), axis=1)[:, :n_bins] * deconv)
    return out


# ------------------------------------------------------------------ receive


def direct_element_pressure(
    mass_source: ArrayLike,
    source_points: ArrayLike,
    transducer: Any,
    *,
    dt: float,
    nt: int,
    medium: Any,
    c_lens: float,
    tol: float = ECHO_TOLERANCE,
    orders: tuple[int, int] | None = None,
    impulse_response: ArrayLike | None = None,
    xp: Any = np,
) -> np.ndarray:
    """Pressure of each element (``N_el x nt``, float64) from the bubbles' mass sources.

    What ``compute_RF`` calls the element pressure: averaged over the element with the lens
    delays, before the receive impulse response.

    - ``mass_source`` ``(Nsrc, N)`` [kg/s] and ``source_points`` ``(Nsrc, 3)`` [m].
    - ``transducer``: with ``integration_points``, ``integration_weights`` and the receive delays.
    - ``medium``: averaged medium (see :func:`~pyproteus.acoustic.calc_scatter_attenuated`).
    - ``c_lens``: speed of sound of the lens delays (``Medium.SpeedOfSound``).
    - ``tol``: echo energy left out (:func:`echo_windows`) and spectrum left out above the band.
    - ``orders``: Gauss orders (lateral, elevation); default from the band and the geometry.
    - ``impulse_response``: the receive impulse response sampled at ``dt`` that will be applied to
      the result: frequencies it removes are not computed. Default: keep every frequency that
      survives the loss of the shortest path.
    - ``xp``: NumPy, or CuPy.
    """
    out = np.zeros((np.shape(_get(transducer, "integration_points"))[0], int(nt)))
    pts = np.asarray(source_points, dtype=float).reshape(-1, 3)
    ms = np.asarray(mass_source, dtype=np.float64)
    if pts.shape[0] == 0 or ms.size == 0:
        return out
    if not np.all(np.isfinite(ms)):
        raise ValueError("mass_source has non-finite values")
    ms_dot = _source_derivative(ms, dt)
    start, stop = echo_windows(ms_dot, tol)
    med = _Medium(medium)
    lengths = stop - start
    active = np.flatnonzero(lengths > 0)
    if active.size == 0:
        return out
    # like lengths together: a few long echoes do not lengthen the others
    order = active[np.argsort(lengths[active], kind="stable")]
    surface = _has_surface(transducer)
    f_max = _band_edge(
        ms_dot[active], dt, tol, med, _shortest_path(transducer, pts[active]), impulse_response
    )
    if surface and orders is None:
        orders = _quadrature_orders(transducer, pts[active], f_max, med.c0)
    if surface:
        q_pts, tau, w = element_quadrature(transducer, c_lens, *orders)  # type: ignore[misc]
        tau, w = np.broadcast_to(tau, q_pts.shape[:2]), np.broadcast_to(w, q_pts.shape[:2])
    else:
        q_pts, tau, w = _integration_points(transducer)
    values = q_pts.shape[0] * q_pts.shape[1] * _NUFFT_WIDTH
    size = max(1, MAX_BATCH_VALUES["cpu" if xp is np else "gpu"] // values)
    q_dev = xp.asarray(q_pts)
    tau_dev, w_dev = xp.asarray(tau), xp.asarray(w)

    def batch(rows: np.ndarray) -> tuple[np.ndarray, Any, np.ndarray]:
        n_w = int(lengths[rows].max())
        seg = np.zeros((rows.size, n_w))
        for i, b in enumerate(rows):
            seg[i, : lengths[b]] = ms_dot[b, start[b] : stop[b]]
        p, base = _batch_pressure(
            seg, pts[rows], q_dev, tau_dev, w_dev, med=med, dt=dt, f_max=f_max, xp=xp
        )
        return rows, p, base

    threads = get_num_threads() if xp is np else 1
    batches = [order[i : i + size] for i in range(0, order.size, size)]
    for i in range(0, len(batches), threads):  # bounded memory, sums in a fixed order
        for rows, p, base in thread_map(batch, batches[i : i + threads], threads):
            _add(out, to_numpy(p), base + start[rows][:, None])
    return out


def _shortest_path(T: Any, bubbles: np.ndarray) -> float:
    """Lower bound of the bubble-element distances: to the box around the transducer [m]."""
    q = np.asarray(_get(T, "integration_points"), dtype=float).reshape(-1, 3)
    gap = np.maximum(np.maximum(q.min(axis=0) - bubbles, bubbles - q.max(axis=0)), 0.0)
    return float(np.min(np.linalg.norm(gap, axis=1)))


def _band_edge(
    ms_dot: np.ndarray, dt: float, tol: float, med: _Medium, path: float, ir: Any
) -> float:
    """Frequency above which every echo has at most ``tol**2 / 16`` of its energy [Hz].

    Energy after the loss over ``path`` (the shortest one) and the impulse response ``ir``.
    """
    n = ms_dot.shape[1]
    alpha, _ = med.spectral_terms(np.arange(n // 2 + 1) / (n * dt))
    gain = np.exp(-alpha * path)
    if ir is not None:
        h = np.asarray(ir, dtype=float).reshape(-1)
        m = max(n, h.size)
        gain = gain * np.interp(  # bans: allow (smooth magnitude, only sets the band)
            np.arange(n // 2 + 1) / n, np.fft.rfftfreq(m), np.abs(np.fft.rfft(h, m))
        )
    e = (np.abs(np.fft.rfft(ms_dot, axis=1)) * gain) ** 2
    above = np.cumsum(e[:, ::-1], axis=1)[:, ::-1]
    k = np.sum(above > (tol**2 / 16) * above[:, :1], axis=1).max()
    return min(float(k) / (n * dt), 0.5 / dt)


def _integration_points(T: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The transducer's own integration points, receive delays and weights × apodization."""
    pts = np.asarray(_get(T, "integration_points"), dtype=float)
    shape = pts.shape[:2]
    w = np.asarray(_get(T, "integration_weights"), dtype=float)
    if w.size == 1:
        w = np.full(shape, 1.0 / shape[1])
    else:
        w = np.broadcast_to(w / np.sum(w, axis=-1, keepdims=True), shape)
    apod = np.broadcast_to(np.asarray(_get(T, "integration_receive_apodization"), float), shape)
    tau = np.broadcast_to(np.asarray(_get(T, "integration_receive_delays"), float), shape)
    return pts, tau, w * apod


def _batch_pressure(
    seg: np.ndarray, src: np.ndarray, q: Any, tau: Any, w: Any,
    *, med: _Medium, dt: float, f_max: float, xp: Any,
) -> tuple[Any, np.ndarray]:  # fmt: skip
    """Echoes ``(B, N_el, L)`` of ``B`` source pieces and the sample at which each one starts."""
    n_b, (n_el, n_q) = src.shape[0], q.shape[:2]
    d = q[None] - xp.asarray(src)[:, None, None, :]
    r = xp.sqrt(xp.sum(d**2, axis=-1)).reshape(n_b * n_el, n_q)
    amp = xp.where(r > 0, 1.0 / (4 * math.pi * xp.where(r > 0, r, 1.0)), 0.0)
    amp *= xp.broadcast_to(w, (n_b, n_el, n_q)).reshape(n_b * n_el, n_q)
    u = r / (med.c0 * dt) + xp.broadcast_to(tau, (n_b, n_el, n_q)).reshape(n_b * n_el, n_q) / dt
    base = xp.floor(xp.min(u, axis=1))
    u -= base[:, None]
    r_mean = xp.mean(r, axis=1)
    x = r - r_mean[:, None]

    # dispersion moves the echo slightly: room for it on both sides of the window
    f_ref = np.linspace(0, f_max, 65)[4:]
    _, disp = med.spectral_terms(f_ref)
    shift = max(np.max(np.abs(disp / f_ref)), np.max(np.abs(np.gradient(disp, f_ref))))
    guard = _GUARD + math.ceil(float(shift) * float(xp.max(r)) / dt)
    length = _smooth(seg.shape[1] + math.ceil(float(xp.max(u))) + 2 * guard)
    n_bins = min(math.ceil(f_max * length * dt) + 2, length // 2 + 1)
    alpha, disp = med.spectral_terms(np.arange(n_bins) / (length * dt))
    loss = -(alpha + 2j * math.pi * disp)  # per metre

    # exp(loss r) = exp(loss r_mean) sum_j (loss x)^j / j!: few terms, x is a fraction of a mm
    z = float(np.max(np.abs(loss))) * float(xp.max(xp.abs(x)))
    weights, term, j = [amp], z, 1
    while term > 1e-5 and j < 12:
        weights.append(weights[-1] * x)
        j += 1
        term *= z / j
    loss_dev = xp.asarray(loss)
    H = 0
    power = xp.ones(n_bins, dtype=complex)
    for j, m in enumerate(_delay_spectra(u, weights, n_bins, length, xp)):
        H = H + m * power
        power = power * loss_dev / (j + 1)
    k = xp.arange(n_bins)
    H = H * xp.exp(r_mean[:, None] * loss_dev)
    H *= xp.exp(-2j * math.pi * guard / length * k)
    S = xp.fft.rfft(xp.asarray(seg), n=length, axis=1)[:, :n_bins]
    P = H.reshape(n_b, n_el, n_bins) * S[:, None, :]
    full = xp.zeros((n_b, n_el, length // 2 + 1), dtype=complex)
    full[..., :n_bins] = P
    p = _irfft(full, length, xp, overwrite=True)
    return p, to_numpy(base).reshape(n_b, n_el).astype(np.int64) - guard


def _add(out: np.ndarray, p: np.ndarray, base: np.ndarray) -> None:
    """Add the pieces ``p[b, e]`` to the rows ``e`` of ``out`` from sample ``base[b, e]``."""
    n, length = out.shape[1], p.shape[2]
    for b in range(p.shape[0]):
        for e in range(p.shape[1]):
            i = int(base[b, e])
            a, z = max(i, 0), min(i + length, n)
            if z > a:
                out[e, a:z] += p[b, e, a - i : z - i]
