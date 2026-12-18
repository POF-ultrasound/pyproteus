"""Ground truth of a sweep group: one realisation per sample, concatenated along frames.

The samples of a settings point share its run folder (one k-Wave transmit run per pulse);
their ground truths are drawn with their own seeds and joined along the frame axis
(:func:`concatenate_ground_truths`), so sample ``r`` is frames ``r·F+1 … (r+1)·F``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pyproteus.config.models import Settings
from pyproteus.io.groundtruth import GroundTruth, read_ground_truth

__all__ = ["concatenate_ground_truths", "make_ground_truth_fn"]

#: ``[ground_truth]`` keys passed to :func:`pyproteus.flow.load_flow`.
_LOAD_FLOW_KEYS = (
    "velocity", "pressure", "periodic", "period", "time_interpolation", "inlets", "outlets",
    "walls", "use_tags", "open_threshold", "detect_steps", "read_kwargs",
)  # fmt: skip


def _scalar(v: Any) -> float:
    return float(np.asarray(v, dtype=float).reshape(-1)[0])


def _common(s: Settings) -> dict[str, Any]:
    mb, acq = s.Microbubble, s.Acquisition
    dist = mb.Distribution
    return dict(
        n_pulses=int(_scalar(acq.NumberOfPulses)),
        n_frames=int(_scalar(acq.NumberOfFrames)),
        frame_rate=_scalar(acq.FrameRate),
        time_between_pulses=_scalar(acq.TimeBetweenPulses),
        size_distribution=(
            np.asarray(dist.Probabilities, dtype=float).ravel(),
            np.asarray(dist.Radii, dtype=float).ravel(),
        ),
    )


def make_ground_truth_fn(
    source: Any, resolve: Callable[[Any], Path] = Path
) -> Callable[[Settings, int], GroundTruth]:
    """A function ``(settings, seed) -> GroundTruth`` for a ``[ground_truth]`` spec.

    ``source``: a callable (returned as is); ``{"file": path}`` (the same ground truth for
    every sample: its frames must match ``frames_per_sample``); ``{"flow": path or [paths],
    ...}`` (:func:`~pyproteus.flow.load_flow` options and
    :func:`~pyproteus.flow.generate_trajectories` options, e.g. ``warmup``); ``{"geometry":
    true, "geometries_path": ...}`` (PROTEUS geometry ``Geometry.Folder``,
    :func:`~pyproteus.flow.generate_streamlines_from_folder`). ``resolve`` maps relative paths.
    """
    if callable(source):
        return source
    if not isinstance(source, Mapping):
        raise ValueError(
            "[ground_truth] must name one of: flow = [...], geometry = true, file = '...' "
            "(or pass a callable (settings, seed) -> GroundTruth)"
        )
    opts = dict(source)
    kinds = [k for k in ("flow", "geometry", "file") if opts.get(k)]
    if len(kinds) != 1:
        raise ValueError(f"[ground_truth] needs exactly one of flow, geometry, file; got {kinds}")
    kind = kinds[0]
    if kind == "file":
        path = resolve(opts.pop("file"))
        if opts:
            raise ValueError(f"[ground_truth] file takes no options, got {sorted(opts)}")

        def from_file(settings: Settings, seed: int) -> GroundTruth:
            return read_ground_truth(path)

        return from_file

    if kind == "flow":
        flow = opts.pop("flow")
        paths = [resolve(p) for p in ([flow] if isinstance(flow, str) else flow)]
        load_kw = {k: opts.pop(k) for k in _LOAD_FLOW_KEYS if k in opts}
        length_scale = opts.pop("length_scale", None)
        gen_kw = opts

        @functools.lru_cache(maxsize=4)
        def model(stl_unit: float) -> Any:
            from pyproteus.flow import Placement, load_flow

            # vessel frame, unit only (as `pyproteus streamlines --flow`, B-330)
            scale = length_scale if length_scale is not None else stl_unit
            return load_flow(
                paths[0] if len(paths) == 1 else paths,
                placement=Placement(length_scale=scale),
                **load_kw,
            )

        def from_flow(settings: Settings, seed: int) -> GroundTruth:
            from pyproteus.flow import generate_trajectories

            m = model(_scalar(settings.Geometry.STLunit or 1.0))
            n_bubbles = int(_scalar(settings.Microbubble.Number))
            return generate_trajectories(
                m, n_bubbles=n_bubbles, rng=int(seed), **_common(settings), **gen_kw
            )

        return from_flow

    opts.pop("geometry")
    geometries = opts.pop("geometries_path", None)
    kw = opts

    def from_geometry(settings: Settings, seed: int) -> GroundTruth:
        from pyproteus.config.compat import compat_mode
        from pyproteus.flow import generate_streamlines_from_folder

        root = resolve(geometries) if geometries else settings.Geometry.GeometriesPath
        if not root:
            raise ValueError("[ground_truth] geometry needs geometries_path")
        folder = Path(root) / str(settings.Geometry.Folder)
        n_bubbles = int(_scalar(settings.Microbubble.Number))
        with compat_mode(settings.compat):
            return generate_streamlines_from_folder(
                folder, n_bubbles=n_bubbles, rng=int(seed), **_common(settings), **kw
            )

    return from_geometry


def concatenate_ground_truths(parts: Sequence[GroundTruth], seeds: Sequence[int]) -> GroundTruth:
    """Join ground truths along the frame axis (sample ``r`` = frames of ``parts[r]``).

    All parts must have the same pulses, bubbles and frame rate. Acquisition times of
    part ``r`` are shifted by ``r × n_frames / frame_rate`` so they keep increasing;
    ``extra`` arrays present in every part are kept. ``seeds`` are recorded per part.
    """
    if not parts:
        raise ValueError("no ground truth to concatenate")
    first = parts[0]
    for r, g in enumerate(parts[1:], 1):
        if (g.n_pulses, g.n_bubbles) != (first.n_pulses, first.n_bubbles):
            raise ValueError(
                f"ground truth {r}: {g.n_pulses} pulse(s) × {g.n_bubbles} bubbles, "
                f"expected {first.n_pulses} × {first.n_bubbles}"
            )
        if g.frame_rate != first.frame_rate or g.time_between_pulses != first.time_between_pulses:
            raise ValueError(f"ground truth {r}: another frame rate or pulse interval")
    if len(parts) == 1:
        return replace(first, seeds={**first.seeds, "samples": [int(s) for s in seeds]})
    shift = np.array(
        [r * g.n_frames / g.frame_rate for r, g in enumerate(parts)], dtype=float
    )  # one shift per part

    def cat(name: str) -> np.ndarray:
        return np.concatenate([getattr(g, name) for g in parts], axis=1)

    times = np.concatenate([g.acquisition_times + shift[r] for r, g in enumerate(parts)], axis=1)
    keys = set(first.extra).intersection(*(g.extra for g in parts[1:]))
    return GroundTruth(
        positions=cat("positions"),
        velocities=cat("velocities"),
        radii=cat("radii"),
        stream_numbers=cat("stream_numbers"),
        acquisition_times=times,
        frame_rate=first.frame_rate,
        time_between_pulses=first.time_between_pulses,
        size_distribution=first.size_distribution,
        settings={"samples": [g.settings for g in parts]},
        seeds={"samples": [int(s) for s in seeds], "parts": [g.seeds for g in parts]},
        extra={k: np.concatenate([g.extra[k] for g in parts], axis=1) for k in sorted(keys)},
    )
