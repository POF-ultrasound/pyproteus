"""Delay-and-sum reconstruction of PROTEUS RF data (``DAS_reconstruction.m``).

Shared pieces of ``DAS_reconstruction.m``, ``DAS_reconstruction_general.m``
and ``initialize_das_parameters.m``: pixel axes (MATLAB colon), time-axis
corrections (time to peak, lens, k-Wave staggered grid), time gain
compensation, and the beamforming itself (Hilbert transform along time,
DAS matrix, log compression).

Design (D-15, ``docs/PARITY.md``):

* frames are streamed from disk and beamformed in blocks
  (:func:`beamform_frames`); MATLAB loads all frames, then forms the
  complex ``Nt*Nelem``-by-``Nframes`` matrix at once;
* everything is computed in double precision. MATLAB keeps ``single`` RF data
  (the PROTEUS default) in ``single`` through the TGC and ``hilbert`` and
  converts to double afterwards; the difference is single-precision rounding
  of the input chain (see PARITY.md for the tolerance used).
"""

from __future__ import annotations

import hashlib
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from os import PathLike
from typing import Any

import numpy as np
import scipy.sparse as sp

from pyproteus.config.compat import Compat, compat_mode, resolve
from pyproteus.config.models import Settings
from pyproteus.config.readers import load_settings_mat
from pyproteus.numerics import colon, conv, hilbert

from .das import _field, _required, compute_das_matrix
from .rf_data import iter_rf_frames

__all__ = [
    "beamform_frames",
    "das_reconstruction",
    "das_time_axis",
    "log_compress",
    "rf_has_native_source",
    "time_gain_compensation",
    "time_to_peak",
]


def time_to_peak(transmit: Any, transducer: Any, *, zero_based: bool | None = None) -> float:
    """Time to peak of the two-way pulse, as in ``DAS_reconstruction.m``.

    ``I/Transmit.SamplingRate`` with ``I`` the 1-based index of the maximum of
    ``|hilbert(conv(PressureSignal, ReceiveImpulseResponse))|`` (first one on
    ties). MATLAB uses the 1-based index, i.e. one sample later than the peak
    time ``(I-1)/Fs`` (Q-100, ``docs/QUIRKS.md``). ``zero_based`` (default from
    the compat mode, D-41: off under ``"matlab"``) gives the peak time ``(I-1)/Fs``.
    """
    pulse = _field(transmit, "PressureSignal")
    ir = _field(transducer, "ReceiveImpulseResponse")
    V_ref = conv(pulse, ir) / float(_field(transducer, "SamplingRate"))
    env = np.abs(hilbert(V_ref))
    # MATLAB max ignores NaN and returns the first maximum (index 1 if all NaN).
    I = 1 if np.isnan(env).all() else int(np.nanargmax(env)) + 1
    if resolve("zero_based_time_to_peak", zero_based):
        I -= 1
    return I / float(_field(transmit, "SamplingRate"))


def das_time_axis(
    Nt: int,
    simulation_parameters: Any,
    transducer: Any,
    transmit: Any,
    c: float,
    *,
    native_source: bool = False,
) -> np.ndarray:
    """RF time axis relative to the transmit-pulse peak (``DAS_reconstruction.m``).

    ``t = (0:Nt-1)/Fs - timeToPeak - lensCorrection + kWaveCorrection`` with
    the two-way lens correction ``2*(sqrt((H/2)^2 + F^2) - F)/c`` (0 for an
    infinite elevation focus) and the k-Wave staggered-grid correction
    ``dx/(2c) + dt`` (hybrid) or ``dx/(2c) + 3/2*dt`` (full simulation).

    ``native_source=True``: the RF was simulated with the native source, whose
    weights already compensate the half cell (Q-150), so ``dx/(2c)`` is left out
    (B-338). It describes the RF data, not the beamformer: it does not follow the
    compat mode in effect (:func:`rf_has_native_source` reads it from an RF file).
    """
    sim = simulation_parameters
    Fs = float(_field(sim, "SamplingRate"))
    t = np.arange(Nt) / Fs
    ttp = time_to_peak(transmit, transducer)

    H = float(_field(transducer, "ElementHeight"))
    F = float(_field(transducer, "ElevationFocus"))
    lens = np.sqrt((H / 2) ** 2 + F**2) / c - F / c if np.isfinite(abs(F)) else 0.0
    lens = 2 * lens

    dt = 1 / float(_field(sim, "SamplingRate"))
    dx = float(_field(sim, "GridSize"))
    half_cell = 0.0 if native_source else dx / (2 * c)
    kwave = (
        half_cell + dt
        if _required(sim, "HybridSimulation", "SimulationParameters")
        else half_cell + dt * 3 / 2
    )
    return t - ttp - lens + kwave


def time_gain_compensation(t: np.ndarray, medium: Any, f0: float, c: float) -> np.ndarray:
    """TGC factor applied to the RF data (``DAS_reconstruction.m``), with Q-101 fixed (D-18).

    MATLAB: ``TGC = sqrt(t)/max(sqrt(t)).*10.^(att.*t.*c.*1e2./20./2)`` with
    ``att = AttenuationA*(f0*1e-6)^AttenuationB``, then ``TGC(t<0) = 0``.
    pyproteus normalises by ``sqrt(max(t))``, the largest real root. This is
    MATLAB's result whenever MATLAB's ``max`` (largest magnitude of the complex
    ``sqrt(t)``) picks that root, i.e. when ``max(t) > |min(t)|``. Otherwise
    MATLAB normalises by an imaginary number and its image is all NaN; pyproteus
    still gives the image (divergence D-18, ``docs/PARITY.md``). If no time is
    positive the factor is 0 (as MATLAB's real part).
    """
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    a, b = float(_field(medium, "AttenuationA")), float(_field(medium, "AttenuationB"))
    att = a * (float(f0) * 1e-6) ** b
    tmax = np.nanmax(t) if np.any(~np.isnan(t)) else 0.0  # MATLAB max ignores NaN
    if not tmax > 0:
        return np.zeros_like(t)
    gain = 10.0 ** (att * t * c * 1e2 / 20 / 2)
    tgc = np.sqrt(np.maximum(t, 0)) / np.sqrt(tmax) * gain
    tgc[t < 0] = 0
    return tgc


class DasEmptyFrameWarning(UserWarning):
    """A frame has no signal (peak magnitude 0): its log-compressed image is all NaN."""


def log_compress(img: np.ndarray) -> np.ndarray:
    """``20*log10(|IMG| ./ max(|IMG|,[],[1 2]))`` per frame (last axis).

    A frame whose peak is 0 gives NaN everywhere, as in MATLAB (0/0), and a
    :class:`DasEmptyFrameWarning` (D-15; MATLAB is silent).
    """
    env = np.abs(img)
    with np.errstate(divide="ignore", invalid="ignore"):
        peak = np.max(env, axis=(0, 1), keepdims=True)
        out = 20 * np.log10(env / peak)
    empty = np.flatnonzero(peak.reshape(-1) == 0)
    if empty.size:
        warnings.warn(
            f"frame(s) {empty.tolist()} have no signal (peak 0): image all NaN",
            DasEmptyFrameWarning,
            stacklevel=2,
        )
    return out


def beamform_frames(
    frames: Iterable[np.ndarray],
    tgc: np.ndarray,
    M: sp.sparray | sp.spmatrix,
    *,
    frames_per_block: int = 8,
) -> np.ndarray:
    """Complex DAS image ``M @ hilbert(RF.*TGC)`` for each frame.

    ``frames`` yields ``Nelem``-by-``Nt`` RF arrays; ``tgc`` has length ``Nt``.
    Returns an ``Npixels``-by-``Nframes`` complex array (pixel order of ``M``).
    The Hilbert transform runs along time for each element (MATLAB: columns
    of the permuted ``Nt``-by-``Nelem`` array), in double precision.
    """
    tgc = np.asarray(tgc, dtype=np.float64).reshape(1, -1)
    out: list[np.ndarray] = []
    block: list[np.ndarray] = []

    def flush() -> None:
        if not block:
            return
        rf = np.stack(block, axis=-1)  # Nelem x Nt x nb
        if np.iscomplexobj(rf):
            rf = rf.real  # MATLAB hilbert uses the real part
        rf = rf.astype(np.float64)
        rf = rf * tgc[:, :, None]
        a = hilbert(rf, axis=1)
        # C-order flattening of Nelem x Nt = column-major Nt x Nelem stacking.
        out.append(np.asarray(M @ a.reshape(-1, a.shape[-1])))
        block.clear()

    for rf in frames:
        rf = np.asarray(rf)
        if rf.ndim != 2 or rf.shape[1] != tgc.shape[1]:
            raise ValueError(f"RF frame of shape {rf.shape}, expected Nelem-by-{tgc.shape[1]}")
        block.append(rf)
        if len(block) >= frames_per_block:
            flush()
    flush()
    if not out:
        return np.zeros((M.shape[0], 0), dtype=np.complex128)
    return np.concatenate(out, axis=1)


def pixel_axes(
    domain: Any, pixel_size: float, *, reference: bool, proteus_compat: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Axial and lateral pixel axes over ``Geometry.Domain`` (D-21 (amended)).

    Default: lateral ``y = Ymin:d:Ymax``; axial ``x = Xmin:d:Xmax`` for the
    general beamformer and ``x = max(Xmin, 0):d:Xmax`` for the reference one
    (``reference=True``; PROTEUS settings have ``Xmin`` ≈ -2λ, above the array
    face). ``proteus_compat=True`` gives PROTEUS's axes: ``y`` centred on 0
    over the domain width, ``-width/2:d:width/2``, and ``x`` from 0
    (reference) or ``Xmin`` (general). The defaults equal PROTEUS for a
    symmetric domain whenever ``Xmin ≤ 0`` (reference) or always (general).
    """
    xmin, xmax = float(_field(domain, "Xmin")), float(_field(domain, "Xmax"))
    ymin, ymax = float(_field(domain, "Ymin")), float(_field(domain, "Ymax"))
    if proteus_compat:
        width = ymax - ymin
        x0 = 0.0 if reference else xmin
        return colon(x0, pixel_size, xmax), colon(-width / 2, pixel_size, width / 2)
    x0 = max(xmin, 0.0) if reference else xmin
    return colon(x0, pixel_size, xmax), colon(ymin, pixel_size, ymax)


#: DAS matrices cached by their inputs (D-15, P8): the matrix depends only on
#: the settings and the RF size, so repeated reconstructions reuse it.
#: The cached matrices stay in memory after the call (up to DAS_CACHE_SIZE of
#: them; a large image can take hundreds of MB): pass ``cache=False`` or call
#: :func:`clear_das_matrix_cache` to release them. Thread-safe.
_DAS_CACHE: OrderedDict[str, Any] = OrderedDict()
_DAS_CACHE_LOCK = threading.Lock()
DAS_CACHE_SIZE = 2


def _cache_key(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray) or (isinstance(part, list | tuple) and part):
            a = np.ascontiguousarray(np.asarray(part, dtype=np.float64))
            h.update(repr(a.shape).encode())
            h.update(a.tobytes())
        else:
            h.update(repr(part).encode())
        h.update(b"|")
    return h.hexdigest()


def cached_das_matrix(key: str, build: Callable[[], Any], cache: bool = True) -> Any:
    """``build()`` memoised by ``key`` (at most :data:`DAS_CACHE_SIZE` matrices)."""
    if not cache:
        return build()
    with _DAS_CACHE_LOCK:
        M = _DAS_CACHE.get(key)
        if M is not None:
            _DAS_CACHE.move_to_end(key)
            return M
    M = build()  # outside the lock: concurrent misses may build twice
    with _DAS_CACHE_LOCK:
        _DAS_CACHE[key] = M
        _DAS_CACHE.move_to_end(key)
        while len(_DAS_CACHE) > DAS_CACHE_SIZE:
            _DAS_CACHE.popitem(last=False)
    return M


def clear_das_matrix_cache() -> None:
    """Drop the cached DAS matrices."""
    with _DAS_CACHE_LOCK:
        _DAS_CACHE.clear()


def _settings(
    filename_parameters: str | PathLike[str] | Settings | None,
    folder: str | PathLike[str] | None = None,
) -> Settings:
    if isinstance(filename_parameters, Settings):
        return filename_parameters
    if filename_parameters is None:
        # pyproteus RF files (D-25, D-28) carry their settings.
        from .rf_data import _rf_set

        rf_set = None if folder is None else _rf_set(folder)
        if rf_set is None:
            raise ValueError("filename_parameters is required for a MATLAB results folder")
        return rf_set.settings
    return load_settings_mat(filename_parameters)


def rf_has_native_source(folder: str | PathLike[str] | Sequence[str | PathLike[str]]) -> bool:
    """Whether the RF data in ``folder`` was simulated with the native transducer source.

    Read from the settings stored in the pyproteus RF file(s) (``compat = "native"``,
    which selects the staggered source, Q-150), whatever settings or ``compat`` the
    beamformer is given. ``False`` for a MATLAB results folder, and for a transducer
    placed on the grid (``TransducerOnGrid``): its points snap to grid nodes, so the
    half-cell shift does not reach the source (B-338).
    """
    from .rf_data import _rf_set

    rf_set = _rf_set(folder)
    if rf_set is None:
        return False
    S = rf_set.settings
    on_grid = _field(S.Transducer, "OnGrid")  # set by the run from TransducerOnGrid
    if on_grid is None:
        on_grid = _field(S.SimulationParameters, "TransducerOnGrid")
    return bool(resolve("staggered_source", compat=S.compat or "matlab")) and not on_grid


def _peek(frames):
    it = iter(frames)
    try:
        first = next(it)
    except StopIteration:
        return None, it

    def chain():
        yield first
        yield from it

    return first, chain()


def das_reconstruction(
    folder: str | PathLike[str] | Sequence[str | PathLike[str]],
    filename_parameters: str | PathLike[str] | Settings | None = None,
    *,
    interpolation: str | None = None,
    proteus_compat: bool = False,
    cache: bool = True,
    compat: Compat | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``[IMG, x, y] = DAS_reconstruction(folder, filename_parameters)``.

    Reference beamformer for a linear array, plane wave without steering or
    diverging wave (``compute_das_matrix``). ``folder`` holds the
    ``Frame*.mat`` RF files, or is a pyproteus RF file, a list of them or a run
    folder (``rf.h5``/``rf_<start>-<end>.h5``, D-28); ``filename_parameters`` is
    the settings ``.mat`` file (or a :class:`~pyproteus.config.models.Settings`;
    default for pyproteus RF files: their stored settings).

    Returns the log-compressed image ``IMG`` (``Nx``-by-``Ny``-by-``Nframes``,
    dB, axial-by-lateral) and the axial ``x`` and lateral ``y`` pixel
    coordinates [m]. Pixel size ``lambda/5``; axes ``max(Xmin, 0):d:Xmax`` and
    ``Ymin:d:Ymax`` (D-21 (amended)), or with ``proteus_compat=True`` PROTEUS's
    ``0:d:Xmax`` and ``-width/2:d:width/2`` (PARITY D-21 (amended)). ``interpolation``:
    ``'nearest'`` (MATLAB) or ``'linear'`` (D-20). ``cache``: reuse
    the DAS matrix of an identical previous call (no result change).

    ``compat`` (D-41; default ``Settings.compat``, then the mode in effect):
    ``"matlab"`` keeps nearest sampling, MATLAB's time to peak ``I/Fs`` (Q-100)
    and its apodization at ``X ≤ 0`` (Q-102); ``"native"`` uses linear sampling,
    ``(I-1)/Fs`` and ``atan2``. An explicit ``interpolation`` wins. The k-Wave
    correction of the time axis follows the mode the RF file was simulated in, not
    ``compat`` (:func:`rf_has_native_source`, B-338).
    """
    S = _settings(filename_parameters, folder)
    with compat_mode(compat if compat is not None else S.compat):
        return _das_reconstruction(folder, S, resolve("interpolation", interpolation),
                                   proteus_compat, cache)  # fmt: skip


def _das_reconstruction(
    folder: Any, S: Settings, interpolation: str, proteus_compat: bool, cache: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames = (rf for _, rf in iter_rf_frames(folder, S.Acquisition.PulsingScheme))
    first, frames = _peek(frames)
    if first is None:
        raise FileNotFoundError(f"no RF frames in {folder}")
    Nelem, Nt = first.shape

    Fs = float(S.SimulationParameters.SamplingRate)
    c = float(S.Medium.SpeedOfSound)
    f0 = float(S.Transmit.CenterFrequency)
    p = float(S.Transducer.Pitch)
    y_el = -p / 2 * (Nelem - 1) + np.arange(Nelem) * p
    focus = float(S.Transmit.LateralFocus)

    pixel_size = c / f0 / 5
    x, y = pixel_axes(S.Geometry.Domain, pixel_size, reference=True, proteus_compat=proteus_compat)

    t = das_time_axis(
        Nt,
        S.SimulationParameters,
        S.Transducer,
        S.Transmit,
        c,
        native_source=rf_has_native_source(folder),
    )
    tgc = time_gain_compensation(t, S.Medium, f0, c)
    abs_angle = resolve("das_abs_depth_angle")
    face_mask = resolve("das_face_mask")
    key = _cache_key("reference", t, y, x, y_el, c, Fs, focus, interpolation, abs_angle, face_mask)
    M = cached_das_matrix(
        key,
        lambda: compute_das_matrix(
            t,
            y,
            x,
            y_el,
            c,
            Fs,
            focus,
            interpolation=interpolation,
            abs_depth_angle=abs_angle,
            face_mask=face_mask,
        ),
        cache,
    )

    img = beamform_frames(frames, tgc, M)  # (Ny*Nx) x Nframes, lateral first
    img = img.reshape(x.size, y.size, -1)  # C order: [ix, iy] <- iy + Ny*ix
    return log_compress(img), x, y
