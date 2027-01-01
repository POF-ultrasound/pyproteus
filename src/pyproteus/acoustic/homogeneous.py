"""Linear propagation of microbubble mass sources in a homogeneous medium.

Ports of ``calc_scatter_attenuated.m`` and ``run_simulation_homogeneous.m``.

Physics (as PROTEUS): a monopole with mass source ``m(t)`` [kg/s] radiates
``p(r, t) = (dm/dt * g_r)(t) / (4 pi r)`` where ``g_r`` is the material
transfer function of a power-law medium (Szabo 2004, ch. 4; Kelly et al.
2008, JASA 124(5)):

``W(r, f) = exp(-r alpha(f) - 2 pi i r f / c(f))``,
``alpha(f) = a' |f_MHz|^b`` [Np/m], ``a' = a ln(10) 100 / 20``,

with the dispersive phase speed ``c(f)`` from the Kramers–Kronig relation for
power-law attenuation (:func:`power_law_kramers_kronig`, reference frequency
0) or ``c(f) = c0`` with ``alpha_mode = 'no_dispersion'``. The time
derivative is spectral, on the source's own length; the propagation uses an
FFT of length ``2*Nt`` (domain extension against wrap-around) and keeps the
first ``Nt`` samples.

Divergences decided by the developer (D-23, ``docs/PARITY.md``):

- ``0 < b <= 1`` with dispersion, where PROTEUS's reference frequency 0 is
  singular (NaN field): the reference frequency is the medium's
  ``reference_frequency`` (the transmit centre frequency, ``c(f0) = c0``).
  PROTEUS's formula is kept for every other ``b``.
- arrivals can never wrap around: when the farthest source–sensor distance
  exceeds ``Nt*dt*c0`` (impossible with PROTEUS's own ``Nt``), the FFT is
  lengthened to at least ``Nt + 1.1*r_max/(c0*dt)`` samples instead of ``2*Nt``.

Design (D-15, ``docs/PARITY.md``): both stages use half spectra
(``rfft``/``irfft``, ``Nt + 1`` bins instead of ``2*Nt``); the sources are
summed in the frequency domain, so there is one inverse FFT per sensor instead
of one per sensor-source pair; memory is bounded by blocks of sensors × sources.
On the CPU the gridded path computes its row blocks on threads
(:mod:`pyproteus.numerics.parallel`): every row is computed as in one thread,
so results are bit-equal for any thread count.
Array functions take an array module ``xp`` (NumPy, or CuPy for
``DATA_CAST = 'gpuArray-*'``).

Precision (as PROTEUS): the work is done in the precision of the mass source,
float32/complex64 for single sources (``DATA_CAST = 'single'`` or
``'gpuArray-single'``), float64/complex128 otherwise; one code path for both.
Only small per-pair or per-frequency arrays are prepared in float64 and
rounded. One divergence (D-15, ``docs/PARITY.md``): the linear phase
``2 pi r f/c0`` is reduced modulo one cycle exactly (:func:`_spectral_factor`)
instead of being rounded as a product of thousands of radians, so single
precision stays ~1e-7 of the double result where MATLAB single loses ~1e-7 ×
the phase.
"""

from __future__ import annotations

import gc
import math
import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyproteus.numerics import matlab_round
from pyproteus.numerics.parallel import get_num_threads, row_blocks, thread_map

from ._struct import get as _get
from ._struct import isfield as _isfield
from ._struct import scalar as _scalar
from .grid import optimize_grid_size

__all__ = [
    "average_medium",
    "calc_scatter_attenuated",
    "db2neper",
    "gridded_distance",
    "power_law_kramers_kronig",
    "propagate_homogeneous",
    "run_simulation_homogeneous",
]

#: Default bound on the elements of the largest intermediate array (as PROTEUS).
MAX_ARRAY_ELEMENTS = 2**26
#: Default bound on the output elements kept on the GPU (as PROTEUS).
MAX_GPU_ELEMENTS = 2**30
#: Smallest piece of row-parallel CPU work (elements) given to a thread.
MIN_THREAD_ELEMENTS = 2**18
#: Largest share of the free device memory the output may take on the GPU; a larger
#: output is accumulated on the host, leaving the rest for the temporaries (B-335).
GPU_OUTPUT_SHARE = 0.5
#: ``MaxArrayElements`` divisor of the retry after a device out-of-memory error (B-335).
OOM_RETRY_BLOCK_DIVISOR = 8


# ---------------------------------------------------------------------------
# Array backend
# ---------------------------------------------------------------------------


def array_module(data_cast: str | None) -> Any:
    """NumPy, or CuPy when ``data_cast`` starts with ``'gpuArray'`` (MATLAB ``DATA_CAST``)."""
    if isinstance(data_cast, str) and data_cast.startswith("gpuArray"):
        try:
            import cupy
        except ImportError as exc:  # MATLAB errors without a GPU as well
            raise RuntimeError(
                f"DATA_CAST {data_cast!r} needs CuPy and a CUDA GPU; use 'single' or 'double'"
            ) from exc
        return cupy
    return np


def device_free_bytes(xp: Any) -> int | None:
    """Free memory of the current CuPy device, counting the blocks CuPy's pool keeps cached.

    ``None`` when unknown (NumPy, or a module without ``cuda.runtime.memGetInfo``).
    """
    if xp is np:
        return None
    try:
        free, _total = xp.cuda.runtime.memGetInfo()
        cached = xp.get_default_memory_pool().free_bytes()
    except Exception:  # no runtime API (stand-ins) or a broken context: unknown
        return None
    return int(free) + int(cached)


#: Library errors that are allocation failures when their message says so (B-335).
_ALLOC_ERRORS = {
    "CuFFTError": ("ALLOC_FAILED",),
    "CUBLASError": ("ALLOC_FAILED",),
    "CUDARuntimeError": ("MEMORYALLOCATION", "OUT OF MEMORY"),
}


def is_device_oom(exc: BaseException) -> bool:
    """A CuPy allocation failure.

    CuPy's ``OutOfMemoryError``, or a cuFFT/cuBLAS ``*_ALLOC_FAILED`` or CUDA runtime
    ``cudaErrorMemoryAllocation`` error (plans, handles and pinned buffers).
    """
    try:
        from cupy.cuda.memory import OutOfMemoryError
    except ImportError:
        return False
    if isinstance(exc, OutOfMemoryError):
        return True
    words = _ALLOC_ERRORS.get(type(exc).__name__, ())
    msg = str(exc).upper()
    return any(w in msg for w in words)


def release_device_memory(xp: Any) -> None:
    """Return CuPy's cached blocks to the device (other processes may need them).

    Collects garbage first: closures of a failed propagation can hold device arrays in cycles.
    """
    gc.collect()
    pool = getattr(xp, "get_default_memory_pool", None)
    if callable(pool):
        pool().free_all_blocks()


def to_numpy(x: Any) -> np.ndarray:
    """MATLAB ``gather``: a NumPy array from a NumPy or CuPy array."""
    get = getattr(x, "get", None)
    return get() if callable(get) and not isinstance(x, np.ndarray) else np.asarray(x)


def _irfft(X: Any, n: int, xp: Any, overwrite: bool = False) -> Any:
    """``irfft`` along the last axis, using only the real part of DC and Nyquist.

    That is MATLAB's ``real(ifft(...))`` of a conjugate-symmetric extension
    (and ``ifft(..., 'symmetric')``); NumPy does this implicitly, cuFFT does not
    promise it, so the imaginary parts are dropped explicitly (in place on ``X``
    with ``overwrite=True``).
    """
    if not overwrite:
        X = X.copy()
    X[..., 0] = X[..., 0].real
    if n % 2 == 0:
        X[..., n // 2] = X[..., n // 2].real
    return xp.fft.irfft(X, n=n, axis=-1)


# ---------------------------------------------------------------------------
# Attenuation and dispersion
# ---------------------------------------------------------------------------


def db2neper(alpha: ArrayLike, y: float = 1.0) -> np.ndarray:
    """Power-law prefactor in dB/(MHz^y cm) → Np/((rad/s)^y m).

    ``1 dB = 1/(20 log10 e) Np``, ``1/cm = 100/m`` and ``f_MHz = omega 1e-6/(2 pi)``,
    so the factor is ``100 (1e-6/(2 pi))^y / (20 log10 e)``.
    """
    return (
        100.0
        * np.asarray(alpha, dtype=float)
        * (1e-6 / (2 * math.pi)) ** y
        / (20.0 * math.log10(math.e))
    )


def power_law_kramers_kronig(
    omega: ArrayLike, omega0: float, c0: float, a0: float, y: float, xp: Any = np
) -> Any:
    """Phase speed ``c(omega)`` of a medium with attenuation ``a0 omega^y`` [Np/m].

    Kramers–Kronig relation for power-law attenuation (Szabo 1994, JASA 96(1)
    491; Waters et al. 2005, JASA 118(5)):

    - ``0 < y < 3``, ``y != 1``:
      ``1/c = 1/c0 + a0 tan(pi y/2) (omega^(y-1) - omega0^(y-1))``,
    - ``y == 1``: ``1/c = 1/c0 - (2/pi) a0 ln(omega/omega0)``,
    - otherwise the relation does not hold and ``c = c0``.

    ``c(omega0) = c0``. ``a0`` is in Np/((rad/s)^y m) (:func:`db2neper`).
    Evaluated with IEEE arithmetic: PROTEUS uses ``omega0 = 0``, which is
    singular for ``y <= 1`` (``omega0^(y-1)`` or ``ln(omega/0)`` infinite, speed
    ±0, field NaN); the propagation uses a finite reference there (D-23).
    """
    w = xp.asarray(omega, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if not 0 < y < 3:
            return c0 * xp.ones_like(w)
        if y == 1:
            return 1.0 / (1.0 / c0 - 2.0 * a0 * xp.log(w / omega0) / math.pi)
        w0_term = np.float64(omega0) ** np.float64(y - 1)
        return 1.0 / (1.0 / c0 + a0 * math.tan(math.pi * y / 2) * (w ** (y - 1) - w0_term))


class _Medium:
    """Averaged medium: ``c`` [m/s], ``a`` [dB/(MHz^b cm)], ``b``, dispersion, reference."""

    def __init__(self, medium: Any) -> None:
        self.c0 = _scalar(_get(medium, "c"))
        self.a = _scalar(_get(medium, "a"))
        self.b = _scalar(_get(medium, "b"))
        mode = _get(medium, "alpha_mode") if _isfield(medium, "alpha_mode") else None
        self.no_dispersion = isinstance(mode, str) and mode == "no_dispersion"
        f_ref = _get(medium, "reference_frequency")
        self.f_ref = None if f_ref is None else _scalar(f_ref)

    def reference_omega(self) -> float:
        """Kramers–Kronig reference [rad/s]: 0 as PROTEUS, finite for ``b <= 1`` (D-23)."""
        if not 0 < self.b <= 1:
            return 0.0
        if self.f_ref is None or not self.f_ref > 0:
            raise ValueError(
                f"alpha_power = {self.b:g} <= 1 with dispersion needs a finite Kramers-Kronig "
                "reference frequency (PROTEUS's 0 is singular, D-23): pass the transmit centre "
                "frequency as reference_frequency, or use alpha_mode='no_dispersion'"
            )
        return 2 * math.pi * self.f_ref

    def spectral_terms(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Attenuation ``alpha(f)`` [Np/m] and dispersive phase ``f/c(f) - f/c0`` [cycles/m].

        The transfer function is ``W = exp(-r alpha - 2 pi i r (f/c0 + disp))``; the
        linear part ``f/c0`` (a pure delay, most of the phase) is kept apart so that
        :func:`_spectral_factor` can reduce it exactly modulo one cycle. ``f/c(f)``
        is taken as 0 at ``f = 0`` (its limit; with a finite reference frequency and
        ``b <= 1`` the speed itself tends to 0 there). Float64 NumPy, frequencies in Hz.
        """
        f = np.asarray(f, dtype=np.float64)
        a_np = self.a * math.log(10) * 100 / 20  # dB/(MHz^b cm) -> Np/(MHz^b m)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            alpha = a_np * np.abs(f / 1e6) ** self.b
            if self.no_dispersion:
                return alpha, np.zeros_like(f)
            c = power_law_kramers_kronig(
                2 * math.pi * f,
                self.reference_omega(),
                self.c0,
                float(db2neper(self.a, self.b)),
                self.b,
            )
            disp = np.where(f == 0, 0.0, f / c - f / self.c0)
        return alpha, disp


def _fft_length(nt: int, r_max: float, c0: float, dt: float) -> int:
    """Propagation FFT length: ``2*Nt`` as PROTEUS, longer if an arrival could wrap (D-23).

    A direct arrival at ``r/c0`` lasting ``Nt`` samples wraps into the window when
    ``r/c0 > Nt*dt``. Then the length is the 5-smooth size from
    ``Nt + ceil(1.1*r_max/(c0*dt))``. The 10 % is an empirical margin, not a
    bound: components slower than ``c0`` (``2 < b < 3``, and low frequencies
    with ``b <= 1`` and a finite reference) can arrive later, but they are
    strongly attenuated or carry little energy (the source spectrum is ∝ f);
    measured in-window leakage ≤ 2e-11 × peak for ``b`` 0.5–2.5 at 2.3 and 10
    × ``Nt*dt*c0`` (unit test ``test_far_arrivals_never_wrap``).
    """
    if not r_max > nt * dt * c0:
        return 2 * nt
    n = nt + math.ceil(1.1 * r_max / (c0 * dt))
    return optimize_grid_size(n, [0, max(10, int(matlab_round(0.05 * n)))], 5)


# ---------------------------------------------------------------------------
# Spectral kernel
# ---------------------------------------------------------------------------


def real_dtype(dtype: Any) -> np.dtype:
    """Compute precision of a data dtype: float32 for single data, float64 otherwise."""
    return np.dtype(np.float32) if np.dtype(dtype) == np.float32 else np.dtype(np.float64)


def complex_dtype(dtype: Any) -> np.dtype:
    """complex64 for float32, complex128 for float64."""
    return np.result_type(real_dtype(dtype), np.complex64)


def _split_cycles(u: np.ndarray, n_freq: int, dtype: Any) -> tuple[list[np.ndarray], np.ndarray]:
    """Split phase slopes ``u`` [cycles per bin] into exact terms and a residual, in ``dtype``.

    For integer bins ``0 <= k < n_freq``: ``k u ≡ sum_j k u_j + k u_res (mod 1)``.
    Each ``u_j`` is a multiple of ``2^-(j s)`` with at most ``s`` significant bits,
    so ``k u_j`` is exact in ``dtype`` and can be reduced modulo one cycle
    without rounding error; terms are added until ``k |u_res| <= 1/2`` cycle,
    so the rounded part of the phase is at most one cycle whatever ``n_freq``.
    In float32 the error of the reduced phase is a few ulps of one cycle where
    a direct product ``k u`` loses ``~eps32 * k |u|`` cycles. ``u`` is float64
    (small arrays: one value per sensor-source pair or integration point).
    One term suffices for ``n_freq <= 2^12`` in float32, two up to ``2^16``;
    float64 always takes one.
    """
    u = np.asarray(u, dtype=np.float64)
    # any integer works below (not a MATLAB round): halves to even is fine
    u = u - np.rint(u)  # bans: allow (whole cycles per bin do not change the phase)
    bits = max(1, int(n_freq - 1).bit_length())  # k < 2^bits
    # |k m| < 2^(bits + s - 1) <= 2^nmant: exact integers in dtype
    s = np.finfo(dtype).nmant + 1 - bits
    if s < 1:
        raise ValueError(f"{n_freq} frequency bins exceed the {np.dtype(dtype)} phase reduction")
    terms = []
    level = 0
    while True:  # after `level` terms, |u| <= 2^-(level*s + 1): k|u| < 2^(bits - level*s - 1)
        if bits - level * s - 1 <= -1:
            return terms, u.astype(dtype)
        level += 1
        scale = 2.0 ** (level * s)
        u_j = np.rint(u * scale) / scale  # bans: allow (any integer works)
        terms.append(u_j.astype(dtype))
        u = u - u_j


def _spectral_factor(
    u: np.ndarray,
    n_freq: int,
    xp: Any,
    dtype: Any,
    *,
    scale: np.ndarray | None = None,
    x: np.ndarray | None = None,
    rate: Any = None,
    cycles: Any = None,
) -> Any:
    """``scale exp(-x rate) exp(-2 pi i (k u + x cycles))`` on bins ``k = 0..n_freq-1``.

    The kernel of the propagation (``u = r df/c0``, ``x = r``, ``rate = alpha(f)``,
    ``cycles = disp(f)``, ``scale = 1/(4 pi r)``) and of the lens delays of
    ``compute_RF`` (``u = tau/(N dt)``, ``scale`` = weights × apodization).

    ``u``, ``x``, ``scale``: float64 NumPy arrays of one shape ``S`` (moved to the
    device and rounded to ``dtype`` here); ``rate``, ``cycles``: ``xp`` arrays of
    length ``n_freq`` in ``dtype`` (or ``None``). Returns an ``xp`` array of shape
    ``S + (n_freq,)`` in the complex dtype of ``dtype``, computed in ``dtype``
    throughout. The large linear phase ``k u`` is reduced modulo one cycle
    without rounding error (:func:`_split_cycles`), the dispersive remainder is
    reduced again after it is added, so float32 keeps a phase error of a few
    float32 ulps of one cycle for any ``n_freq`` where a direct float32 product
    ``r f/c`` (MATLAB single) loses ``~1e-7`` × the phase (thousands of
    radians at the far sensors). ``exp(i phi)`` is ``cos + i sin`` (vectorised
    in NumPy, unlike its complex64 ``exp``).
    """
    rdt = real_dtype(dtype)
    terms, u_res = _split_cycles(u, n_freq, rdt)  # at least one term
    k = xp.arange(n_freq, dtype=rdt)
    ph = xp.asarray(terms[0])[..., None] * k  # exact
    t = xp.rint(ph)  # bans: allow (any integer: phase modulo one cycle)
    ph -= t  # exact fractional part
    if len(terms) > 1:  # n_freq > 2^12 in float32
        w = xp.empty_like(ph)
        for u_j in terms[1:]:
            xp.multiply(xp.asarray(u_j)[..., None], k, out=w)  # exact
            xp.rint(w, out=t)  # bans: allow (any integer)
            w -= t
            ph += w
        del w
    xp.multiply(xp.asarray(u_res)[..., None], k, out=t)  # |t| <= 1/2: the rounded part
    ph += t
    X = None
    if x is not None:
        X = xp.asarray(np.asarray(x, dtype=np.float64), dtype=rdt)[..., None]
    if cycles is not None:  # dispersive remainder (up to tens of cycles)
        xp.multiply(X, cycles, out=t)
        ph += t
    xp.rint(ph, out=t)  # bans: allow (any integer: phase modulo one cycle)
    ph -= t
    ph *= rdt.type(-2 * math.pi)
    # amplitude in t
    if rate is not None:
        xp.multiply(X, rate, out=t)
        t *= rdt.type(-1)
        xp.exp(t, out=t)
        if scale is not None:
            t *= xp.asarray(np.asarray(scale, dtype=np.float64), dtype=rdt)[..., None]
        amp = t
    elif scale is not None:
        amp = xp.asarray(np.asarray(scale, dtype=np.float64), dtype=rdt)[..., None]
    else:
        amp = None
    # live: ph, t, c (real) and G (complex) = 2.5 complex arrays of the block; cos/sin
    # into contiguous arrays (NumPy's SIMD loops skip strided outputs such as G.real)
    G = xp.empty(ph.shape, dtype=complex_dtype(rdt))
    c = xp.cos(ph)
    if amp is not None:
        c *= amp
    G.real[...] = c
    del c
    xp.sin(ph, out=ph)
    if amp is not None:
        ph *= amp
    G.imag[...] = ph
    return G


def _source_spectra(mass_source: Any, fs: float, nt: int, L: int, xp: Any, dtype: Any) -> Any:
    """Half spectrum (FFT length ``L``, normally ``2*Nt``) of the derivative of each source row.

    MATLAB: ``MS_dot = real(ifft(2i*pi*f.*fft(m,[],2),[],2))`` on the source's
    own length ``N`` (Nyquist bin of an even ``N`` contributes nothing), then
    zero-padded or cropped to ``Nt``, then ``fft(MS_dot, 2*Nt, 2)``. Computed
    in ``dtype`` (float32: complex64 spectra, as MATLAB's single sources).
    """
    rdt = real_dtype(dtype)
    m = xp.asarray(mass_source, dtype=rdt)
    n = m.shape[1]
    w = xp.asarray(2 * math.pi * np.arange(n // 2 + 1) / n * fs, dtype=rdt)
    spec = xp.fft.rfft(m, axis=1)
    spec *= 1j * w
    ms_dot = _irfft(spec, n, xp, overwrite=True)
    if n >= nt:
        ms_dot = ms_dot[:, :nt]
    else:
        ms_dot = xp.concatenate([ms_dot, xp.zeros((m.shape[0], nt - n), dtype=rdt)], axis=1)
    return xp.fft.rfft(ms_dot, n=L, axis=1)


class _Kernel:
    """Per-frequency terms of the length-``L`` propagation FFT, in one precision."""

    def __init__(self, med: _Medium, fs: float, L: int, xp: Any, dtype: Any) -> None:
        self.xp, self.dtype = xp, real_dtype(dtype)
        self.n_freq = L // 2 + 1
        f = np.arange(self.n_freq, dtype=np.float64) / L * fs
        alpha, disp = med.spectral_terms(f)
        self.alpha = xp.asarray(alpha, dtype=self.dtype)
        self.disp = None if med.no_dispersion else xp.asarray(disp, dtype=self.dtype)
        self.bin_per_metre = fs / (L * med.c0)  # cycles per bin per metre of f/c0

    def green(self, r: ArrayLike) -> Any:
        """``exp(-r K) / (4 pi r)`` for host distances ``r`` (any shape) → ``r.shape + (F,)``.

        ``r == 0`` gives 0: a source cannot sense itself.
        """
        r = np.asarray(r, dtype=np.float64)
        with np.errstate(divide="ignore"):
            g = np.where(r == 0, 0.0, 1.0 / (4 * math.pi * r))
        return _spectral_factor(
            r * self.bin_per_metre,
            self.n_freq,
            self.xp,
            self.dtype,
            scale=g,
            x=r,
            rate=self.alpha,
            cycles=self.disp,
        )


def calc_scatter_attenuated(
    mass_source: ArrayLike, medium: Any, kgrid: Any, r: ArrayLike
) -> np.ndarray:
    """Port of ``calc_scatter_attenuated.m``: pressure of each source at each sensor.

    - ``mass_source``: ``Nsrc × N`` (one source per row; a 1-D array is one source).
    - ``medium``: averaged medium with ``c`` [m/s], ``a`` [dB/(MHz^b cm)], ``b``,
      optional ``alpha_mode`` (``'no_dispersion'``: ``c(f) = c0``) and
      ``reference_frequency`` [Hz] (needed only for ``0 < b <= 1`` with
      dispersion, D-23; PROTEUS gives NaN there).
    - ``kgrid``: ``dt`` [s] and ``Nt`` (output length).
    - ``r``: ``Nsensor × Nsrc`` distances [m] (a 1-D array: ``Nsensor × 1``).

    Returns ``Nsensor × Nt × Nsrc`` (MATLAB's shape), computed in the dtype of
    ``mass_source`` (float32, else float64). Zero distance gives zero pressure. Arrivals later
    than ``Nt*dt`` are cropped and never wrap around (D-23; PROTEUS wraps
    arrivals later than ``2*Nt*dt``).
    """
    ms = np.asarray(mass_source)
    if ms.ndim == 1:
        ms = ms.reshape(1, -1)
    out_dtype = real_dtype(ms.dtype)
    rr = np.asarray(r, dtype=float)
    if rr.ndim == 1:
        rr = rr.reshape(-1, 1)
    if rr.shape[1] != ms.shape[0]:
        raise ValueError(f"r has {rr.shape[1]} columns for {ms.shape[0]} sources")
    fs = 1.0 / _scalar(_get(kgrid, "dt"))
    nt = int(_scalar(_get(kgrid, "Nt")))
    med = _Medium(medium)
    L = _fft_length(nt, float(np.max(rr, initial=0.0)), med.c0, 1.0 / fs)
    S = _source_spectra(ms, fs, nt, L, np, out_dtype)  # Nsrc × F
    G = _Kernel(med, fs, L, np, out_dtype).green(rr)  # Nsensor × Nsrc × F
    G *= S[None, :, :]
    p = _irfft(G, L, np, overwrite=True)[:, :, :nt]  # Nsensor × Nsrc × Nt
    return np.ascontiguousarray(p.transpose(0, 2, 1))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def average_medium(medium: Any) -> dict[str, Any]:
    """``average_medium`` of ``run_simulation_homogeneous.m``: mean of each property.

    Reads k-Wave medium fields ``density``, ``sound_speed``, ``alpha_coeff``,
    ``alpha_power`` (arrays or scalars) and keeps ``alpha_mode``. Returns
    ``{'rho', 'c', 'a', 'b'[, 'alpha_mode']}``.
    """
    out: dict[str, Any] = {
        "rho": float(np.mean(np.asarray(_get(medium, "density"), dtype=float))),
        "c": float(np.mean(np.asarray(_get(medium, "sound_speed"), dtype=float))),
        "a": float(np.mean(np.asarray(_get(medium, "alpha_coeff"), dtype=float))),
        "b": float(np.mean(np.asarray(_get(medium, "alpha_power"), dtype=float))),
    }
    if _isfield(medium, "alpha_mode"):
        out["alpha_mode"] = _get(medium, "alpha_mode")
    return out


def gridded_distance(d: ArrayLike, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """``gridded_distance`` of ``run_simulation_homogeneous.m``: snap ``d`` to a grid.

    The grid has step ``dx`` and passes through ``mean(d)``; returns the grid
    ``d_grid`` (1-D, MATLAB column) and **0-based** indices ``i_grid`` with
    ``d_grid[i_grid[n]]`` the grid point nearest to ``d[n]`` (MATLAB ``round``:
    halves away from zero).
    """
    d = np.asarray(d, dtype=float).reshape(-1)
    mean = float(np.mean(d))
    i = matlab_round((d - mean) / dx).astype(np.int64)
    lo = int(i.min())
    d_grid = np.arange(lo, int(i.max()) + 1, dtype=float) * dx + mean
    return d_grid, i - lo


def _blocks(n: int, size: int) -> list[slice]:
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def propagate_homogeneous(
    mass_source: ArrayLike,
    source_points: ArrayLike,
    sensor_points: ArrayLike,
    *,
    dt: float,
    nt: int,
    medium: Any,
    gridded: bool = False,
    max_array_elements: int = MAX_ARRAY_ELEMENTS,
    xp: Any = np,
    out: Any = None,
    dtype: Any = np.float64,
) -> Any:
    """Total pressure at each sensor from all sources (``Nsensor × Nt``).

    The array-level core of :func:`run_simulation_homogeneous`.

    - ``mass_source``: ``Nsrc × N``; ``source_points`` ``Nsrc × 3``;
      ``sensor_points`` ``Nsensor × 3`` [m].
    - ``medium``: averaged medium (``c``, ``a``, ``b``, ``alpha_mode``,
      ``reference_frequency``; see :func:`calc_scatter_attenuated`).
    - ``gridded``: per source, snap the source–sensor distances to a grid of
      step ``dt*c`` through their mean (:func:`gridded_distance`), compute the
      field on that grid and copy it to the sensors (PROTEUS's fast mode for many
      sensors); sensors at the source position stay silent.
    - ``max_array_elements``: bound on the complex elements of the largest
      intermediate array (``sensors × sources × (Nt+1)`` per block); results do
      not depend on it beyond rounding.
    - ``out``: optional ``Nsensor × Nt`` array to accumulate into (e.g. a NumPy
      array while computing with CuPy); otherwise a new ``xp`` array of ``dtype``.
    - ``dtype``: output and compute dtype (float32 for PROTEUS's single
      precision: complex64 spectra, as MATLAB; float64 otherwise). Distances and
      per-frequency terms are prepared in float64 on the host and rounded.
      ``mass_source`` is cast to ``dtype``.

    Sources are summed in the frequency domain (one inverse FFT per sensor);
    their spectra are computed per batch, so memory beyond ``out`` and the
    inputs is bounded by ``max_array_elements``.
    """
    src = np.asarray(source_points, dtype=float).reshape(-1, 3)
    sen = np.asarray(sensor_points, dtype=float).reshape(-1, 3)
    n_src, n_sen = src.shape[0], sen.shape[0]
    fs = 1.0 / float(dt)
    nt = int(nt)
    if n_src == 0:  # B-331
        return xp.zeros((n_sen, nt), dtype=dtype) if out is None else out
    med = _Medium(medium)
    c0 = med.c0
    r_max = max(
        (float(np.max(np.linalg.norm(sen - src[m], axis=1))) for m in range(n_src)),
        default=0.0,
    )
    # gridded distances can exceed r_max by dt*c0/2: covered by the margin (or
    # identical to MATLAB at 2*Nt)
    L = _fft_length(nt, r_max, c0, float(dt))
    F = L // 2 + 1
    rdt = real_dtype(dtype)
    kernel = _Kernel(med, fs, L, xp, rdt)
    ms = xp.asarray(mass_source).reshape(n_src, -1)
    if out is None:
        out = xp.zeros((n_sen, nt), dtype=dtype)
    on_host = isinstance(out, np.ndarray) and xp is not np

    def add(rows: slice | np.ndarray, p: Any) -> None:
        out[rows] += (to_numpy(p) if on_host else p).astype(out.dtype, copy=False)

    if gridded:
        # CPU: row blocks on threads (bit-equal: every row is computed as in one thread);
        # the blocks of one stage together stay within the single-thread memory bound
        threads = get_num_threads() if xp is np else 1
        min_copy_rows = -(-MIN_THREAD_ELEMENTS // nt)  # threads only for work worth a task
        rows_per_chunk = max(min_copy_rows, max_array_elements // (2 * nt) // threads)
        rows_per_chunk = min(rows_per_chunk, max(1, max_array_elements // (2 * nt)))
        for m in range(n_src):
            S = _source_spectra(ms[m : m + 1], fs, nt, L, xp, rdt)[0]
            d0 = np.linalg.norm(sen - src[m], axis=1)
            d_grid, i_grid = gridded_distance(d0, dt * c0)
            p = xp.empty((d_grid.size, nt), dtype=rdt)

            def field(rows: slice, S: Any = S, d_grid: np.ndarray = d_grid, p: Any = p) -> None:
                G = kernel.green(d_grid[rows])
                G *= S
                p[rows] = _irfft(G, L, xp, overwrite=True)[:, :nt]

            for gblk in _blocks(d_grid.size, max(1, max_array_elements // (4 * F))):
                n_g = gblk.stop - gblk.start
                subs = [
                    slice(gblk.start + b.start, gblk.start + b.stop)
                    for b in row_blocks(n_g, threads, min_rows=-(-MIN_THREAD_ELEMENTS // F))
                ]
                thread_map(field, subs, threads)
            silent = d0 == 0

            def copy(blk: slice, p: Any = p, i_grid: np.ndarray = i_grid, silent: Any = silent):
                pc = p[xp.asarray(i_grid[blk])]
                if silent[blk].any():
                    pc[xp.asarray(silent[blk])] = 0
                add(blk, pc)

            thread_map(copy, _blocks(n_sen, rows_per_chunk), threads)
        return out

    budget = max(1, max_array_elements // 4)
    n_chunk = max(1, min(n_sen, budget // F))
    n_batch = max(1, min(n_src, budget // (F * n_chunk)))
    sblocks, mblocks = _blocks(n_sen, n_chunk), _blocks(n_src, n_batch)
    # spectra of all sources once if they fit the budget, else per batch
    S_all = _source_spectra(ms, fs, nt, L, xp, rdt) if n_src * F <= budget else None
    for sblk in sblocks:
        P = xp.zeros((sblk.stop - sblk.start, F), dtype=complex_dtype(rdt))
        for mblk in mblocks:
            S = S_all[mblk] if S_all is not None else _source_spectra(ms[mblk], fs, nt, L, xp, rdt)
            r = np.linalg.norm(sen[sblk, None, :] - src[None, mblk, :], axis=2)
            G = kernel.green(r)  # chunk × batch × F
            P += xp.einsum("smf,mf->sf", G, S)
        add(sblk, _irfft(P, L, xp, overwrite=True)[:, :nt])
    return out


def _param(run_param: Any, name: str, default: Any) -> Any:
    return _get(run_param, name, default) if run_param is not None else default


def run_simulation_homogeneous(
    run_param: Any,
    kgrid: Any,
    medium: Any,
    source: Any,
    sensor: Any,
    *,
    reference_frequency: float | None = None,
) -> dict[str, Any]:
    """Port of ``run_simulation_homogeneous.m``: sensor data of bubbles in a homogeneous medium.

    - ``run_param``: ``gridded`` (bool), ``DATA_CAST`` (``'gpuArray-*'`` uses
      CuPy on device ``DEVICE_NUM``), optional ``MaxArrayElements`` (default
      2^26) and ``MaxGpuElements`` (2^30: larger outputs are accumulated on the
      host). On the GPU the output is also kept on the host when it would take
      more than ``GPU_OUTPUT_SHARE`` of the device's free memory, and a CuPy
      out-of-memory error is retried once with the output on the host and
      smaller blocks (``ResourceWarning``) before a ``RuntimeError`` that says
      how much memory was free (B-335).
    - ``kgrid``: ``dt``, ``Nt``. ``medium``: k-Wave medium (arrays are averaged,
      :func:`average_medium`).
    - ``source``: ``points`` ``Nsrc × 3``, ``mass_source`` ``Nsrc × N``.
    - ``sensor``: ``points`` ``Nsensor × 3``.
    - ``reference_frequency`` [Hz]: Kramers–Kronig reference frequency for
      ``0 < alpha_power <= 1`` with dispersion (the transmit centre frequency,
      D-23); required there, unused otherwise (PROTEUS: NaN field).

    Returns ``{'p': Nsensor × Nt}`` in the dtype of ``source.mass_source``
    (float32 for single sources, then computed in complex64; NumPy, or CuPy
    when on the GPU and small enough).
    """
    avg = average_medium(medium)
    if reference_frequency is not None:
        avg["reference_frequency"] = float(reference_frequency)
    ms = _get(source, "mass_source")
    dtype = real_dtype(getattr(ms, "dtype", np.float64))
    nt = int(_scalar(_get(kgrid, "Nt")))
    dt = _scalar(_get(kgrid, "dt"))
    sensor_points = np.asarray(_get(sensor, "points"), dtype=float).reshape(-1, 3)
    xp = array_module(_param(run_param, "DATA_CAST", None))
    max_el = int(_param(run_param, "MaxArrayElements", MAX_ARRAY_ELEMENTS))
    n_out = sensor_points.shape[0] * nt
    out_bytes = n_out * np.dtype(dtype).itemsize
    device = int(_param(run_param, "DEVICE_NUM", 0))
    free = None
    out = None
    if xp is not np:
        xp.cuda.Device(device).use()
        free = device_free_bytes(xp)
        # B-335: a shared GPU may have less free memory than the card holds
        if n_out > int(_param(run_param, "MaxGpuElements", MAX_GPU_ELEMENTS)) or (
            free is not None and out_bytes > GPU_OUTPUT_SHARE * free
        ):
            out = np.zeros((sensor_points.shape[0], nt), dtype=dtype)

    def propagate(out: Any, max_el: int) -> Any:
        return propagate_homogeneous(
            ms,
            _get(source, "points"),
            sensor_points,
            dt=dt,
            nt=nt,
            medium=avg,
            gridded=bool(_param(run_param, "gridded", False)),
            max_array_elements=max_el,
            xp=xp,
            out=out,
            dtype=dtype,
        )

    try:
        return {"p": propagate(out, max_el)}
    except Exception as exc:
        if xp is np or not is_device_oom(exc):
            raise
    # B-335: another process took the memory, or the temporaries did not fit next to the
    # output; retry with the output on the host and smaller blocks (same results up to rounding).
    # Several workers on one GPU decide from the same free-memory snapshot: this retry covers it.
    out = None  # the first attempt's output (device or host) must not outlive it
    release_device_memory(xp)
    free_now = device_free_bytes(xp)
    warnings.warn(
        f"Out of memory on GPU {device} in the homogeneous propagation "
        f"({_gb(free_now)} free): retrying with the output on the host and smaller blocks.",
        ResourceWarning,
        stacklevel=2,
    )
    retry_el = min(max_el, max(MIN_THREAD_ELEMENTS, max_el // OOM_RETRY_BLOCK_DIVISOR))
    try:
        return {"p": propagate(np.zeros((sensor_points.shape[0], nt), dtype=dtype), retry_el)}
    except Exception as exc:
        if not is_device_oom(exc):
            raise
        release_device_memory(xp)
        raise RuntimeError(
            f"Not enough free memory on GPU {device} for the homogeneous propagation: "
            f"{_gb(device_free_bytes(xp))} free, even with the output on the host "
            f"({_gb(out_bytes)}) and blocks of {retry_el:,} elements (one bubble's field on the "
            "distance grid is not split). The GPU is probably "
            "shared: run on a GPU with more free memory (--devices, see nvidia-smi) or later; "
            "the run resumes from the last finished frame."
        ) from exc


def _gb(n: int | None) -> str:
    return "unknown" if n is None else f"{n / 1e9:.1f} GB"
