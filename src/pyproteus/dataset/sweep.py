""":func:`run_sweep`: a dataset as one resumable run folder per settings point.

Each settings point of a :class:`~pyproteus.dataset.spec.SweepSpec` is a group: a
:mod:`pyproteus.jobs` run folder ``<out>/groups/p<NNNN>`` whose frames are the samples of
the point (``realizations × frames_per_sample`` frames, one ground-truth seed per sample).
:func:`pyproteus.jobs.run` computes it: one shared stage (one k-Wave transmit run per
pulse, reused by every sample of the point), one frame job per frame, resume and merge.
See ``docs/dev/dataset-sweep.md``.
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .groundtruth import concatenate_ground_truths, make_ground_truth_fn
from .manifest import (
    Manifest,
    append_status,
    hardware_record,
    read_manifest,
    utc_now,
    versions,
    write_manifest,
)
from .spec import SweepSpec, load_spec

__all__ = ["SweepResult", "describe_sweep", "group_dir", "plan_sweep", "run_sweep"]

IMAGES_FILE = "images.h5"
SPEC_COPY = "sweep.toml"
#: ``pyproteus.jobs.run`` defaults that differ for sweeps (D-41: datasets use the fast paths).
RUN_DEFAULTS: dict[str, Any] = {"compat": "native"}


def group_name(point: int, n_points: int) -> str:
    return f"p{point:0{max(4, len(str(n_points - 1)))}d}"


def group_dir(out: str | PathLike[str], point: int, n_points: int) -> Path:
    return Path(out) / "groups" / group_name(point, n_points)


def _as_spec(spec: SweepSpec | str | PathLike[str]) -> SweepSpec:
    return spec if isinstance(spec, SweepSpec) else load_spec(spec)


# ------------------------------------------------------------------------ planning


def plan_sweep(
    spec: SweepSpec | str | PathLike[str],
    out: str | PathLike[str],
    *,
    devices: Sequence[int] | None = None,
) -> Manifest:
    """Create ``out`` with ``manifest.json`` (one record per sample) and ``sweep.toml``.

    An existing dataset is reused when it was planned from the same spec (same hash);
    another spec raises (use a new ``out``).
    """
    path = spec if not isinstance(spec, SweepSpec) else None
    spec = _as_spec(spec)
    root = Path(out)
    spec_hash = spec.hash()
    if (root / "manifest.json").is_file():
        man = read_manifest(root)
        if man.header.get("spec_hash") != spec_hash:
            raise ValueError(
                f"{root} holds a dataset of another sweep spec (or base settings); "
                "use a new --out, or the original spec to resume"
            )
        return man
    spec.validate()
    root.mkdir(parents=True, exist_ok=True)
    if path is not None:
        shutil.copyfile(path, root / SPEC_COPY)
    else:
        (root / "sweep.json").write_text(json.dumps(spec.to_json(), indent=1))
    samples = []
    n = spec.n_points
    for pt in spec.points():
        for s in spec.samples_of(pt.index):
            samples.append(
                {
                    "index": s.index,
                    "point": pt.index,
                    "grid_index": pt.grid_index,
                    "draw": pt.draw,
                    "realization": s.realization,
                    "group": f"groups/{group_name(pt.index, n)}",
                    "frames": list(s.frames),
                    "overrides": pt.overrides,
                    "seeds": {"ground_truth": s.ground_truth_seed, "medium": pt.medium_seed},
                }
            )
    header = {
        "spec_hash": spec_hash,
        "created_utc": utc_now(),
        "spec": spec.to_json(),
        "n_points": n,
        "n_samples": len(samples),
        "realizations": spec.realizations,
        "frames_per_sample": spec.frames_per_sample,
        "versions": versions(),
        "hardware": hardware_record(devices),
    }
    write_manifest(root, header, samples)
    return read_manifest(root)


# ------------------------------------------------------------------------ running


@dataclass
class SweepResult:
    """What :func:`run_sweep` did: sample indices per outcome and seconds per group."""

    out: Path
    done: list[int] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.failed


def _group_finished(gdir: Path, beamform: bool) -> bool:
    return (gdir / "rf.h5").is_file() and (not beamform or (gdir / IMAGES_FILE).is_file())


def _sample_timing(result: Any, frames: Sequence[int], realizations: int) -> dict[str, float]:
    t = getattr(result, "timing", None) or {}
    jobs_s = t.get("jobs", {})
    out = {"frames_s": float(sum(float(jobs_s.get(str(f), 0.0)) for f in frames))}
    if "shared_s" in t:
        out["shared_share_s"] = float(t["shared_s"]) / realizations
    return out


def beamform_group(gdir: str | PathLike[str], beamformer: str = "das") -> Path:
    """DAS images of a group's ``rf.h5`` into ``images.h5``: ``image`` (frames, Nx, Ny)
    float32 [dB], ``x``/``y`` [m], ``frames`` (1-based)."""
    from pyproteus.io.frames import RFFile
    from pyproteus.reconstruction import das_reconstruction, das_reconstruction_general

    gdir = Path(gdir)
    fn = das_reconstruction if beamformer == "das" else das_reconstruction_general
    img, x, y = fn(gdir)
    frames = RFFile(gdir / "rf.h5").frames
    img = np.asarray(img)
    if img.ndim == 2:
        img = img[:, :, None]
    tmp = gdir / (IMAGES_FILE + ".partial")
    with h5py.File(tmp, "w") as f:
        f.attrs["format"] = "pyproteus-dataset-images"
        f.attrs["beamformer"] = beamformer
        f.create_dataset("image", data=np.moveaxis(img, -1, 0).astype(np.float32))
        f.create_dataset("x", data=np.asarray(x, dtype=np.float64).ravel())
        f.create_dataset("y", data=np.asarray(y, dtype=np.float64).ravel())
        f.create_dataset("frames", data=np.asarray(frames, dtype=np.int64))
    tmp.replace(gdir / IMAGES_FILE)
    return gdir / IMAGES_FILE


def run_sweep(
    spec: SweepSpec | str | PathLike[str],
    out: str | PathLike[str],
    *,
    points: Sequence[int] | None = None,
    fail_fast: bool = False,
    progress: Callable[[str], None] | None = None,
    run_fn: Callable[..., Any] | None = None,
    **run_overrides: Any,
) -> SweepResult:
    """Compute the samples of a sweep into ``out`` (resumable; see the module docstring).

    ``points``: only these settings points (default all; e.g. one slice per cluster job,
    each writing into its own group folders). ``run_overrides`` override the spec's
    ``[run]`` table (``workers``, ``devices``...). A group that raises is recorded as
    ``failed`` (with the error) and the sweep goes on, unless ``fail_fast``. ``run_fn``
    replaces :func:`pyproteus.jobs.run` (tests).
    """
    from pyproteus.io.groundtruth import GroundTruthFile, write_ground_truth

    say = progress or (lambda m: None)
    given = spec
    spec = _as_spec(spec)
    run_kw = {
        **RUN_DEFAULTS,
        **spec.run,
        **{k: v for k, v in run_overrides.items() if v is not None},
    }
    if "seed" in run_kw or "ground_truth" in run_kw:
        raise ValueError("[run] cannot set seed or ground_truth (they come from the sweep)")
    root = Path(out)
    if run_fn is None:
        from pyproteus import jobs

        run_fn = jobs.run
    _check_run_options(run_fn, run_kw)
    gt_fn = make_ground_truth_fn(spec.ground_truth, spec.path) if spec.ground_truth else None
    gt_file = isinstance(spec.ground_truth, dict) and "file" in spec.ground_truth
    if gt_file and spec.realizations > 1:
        raise ValueError("a ground-truth file gives identical realisations: use realizations = 1")
    beamform = bool(spec.outputs.get("beamform", False))
    beamformer = spec.outputs.get("beamformer", "das")
    n = spec.n_points
    todo = list(range(n)) if points is None else sorted({int(p) for p in points})
    bad = [p for p in todo if not 0 <= p < n]
    if bad:
        raise IndexError(f"points {bad} outside 0..{n - 1}")
    man = plan_sweep(
        spec if isinstance(given, SweepSpec) else given, out, devices=run_kw.get("devices")
    )

    result = SweepResult(out=root)
    status = {s["index"]: s.get("status", "planned") for s in man.samples}
    for p in todo:
        samples = spec.samples_of(p)
        idx = [s.index for s in samples]
        gdir = group_dir(root, p, n)
        if all(status[i] == "done" for i in idx) and _group_finished(gdir, beamform):
            result.skipped += idx
            continue
        t0 = time.perf_counter()
        pt = spec.point(p)
        try:
            settings = spec.point_settings(pt, frames=spec.realizations * spec.frames_per_sample)
            stored = gdir / "ground_truth.h5"
            if not stored.is_file():
                if gt_fn is None:
                    raise ValueError(f"no ground truth for {gdir}: the spec has no [ground_truth]")
                say(f"point {p}: ground truth for {len(samples)} sample(s)")
                s_settings = spec.point_settings(pt)
                parts = []
                for s in samples:
                    g = gt_fn(s_settings, s.ground_truth_seed)
                    if g.n_frames != spec.frames_per_sample:
                        raise ValueError(
                            f"ground truth of sample {s.index} has {g.n_frames} frame(s), "
                            f"expected frames_per_sample = {spec.frames_per_sample}"
                        )
                    parts.append(g)
                gt = concatenate_ground_truths(parts, [s.ground_truth_seed for s in samples])
                gdir.mkdir(parents=True, exist_ok=True)
                tmp = gdir / "ground_truth.h5.partial"
                write_ground_truth(tmp, gt)
                tmp.replace(stored)  # kept for a resume, even if the run fails early
            else:
                expected = spec.realizations * spec.frames_per_sample
                if GroundTruthFile(stored).n_frames != expected:
                    raise ValueError(f"{stored} does not have {expected} frames")
            append_status(root, idx, "running")
            say(f"point {p}: {len(samples)} sample(s) -> {gdir}")
            res = run_fn(settings, gdir, ground_truth=None, seed=pt.medium_seed, **run_kw)
            if getattr(res, "output", None) is None:
                raise RuntimeError(f"{gdir}: not every frame was computed")
            if beamform and not (gdir / IMAGES_FILE).is_file():
                say(f"point {p}: beamforming")
                beamform_group(gdir, beamformer)
            for s in samples:
                append_status(
                    root, [s.index], "done",
                    timing=_sample_timing(res, s.frames, spec.realizations),
                )  # fmt: skip
            result.done += idx
        except Exception as exc:
            err = "".join(traceback.format_exception_only(exc)).strip()
            append_status(root, idx, "failed", error=err)
            result.failed += idx
            say(f"point {p}: FAILED: {err}")
            if fail_fast:
                raise
        finally:
            result.timing[str(p)] = time.perf_counter() - t0
    return result


def _check_run_options(run_fn: Callable[..., Any], run_kw: dict[str, Any]) -> None:
    """Refuse ``[run]`` keys that ``run_fn`` does not take (before any point runs)."""
    import inspect

    try:
        params = inspect.signature(run_fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    bad = sorted(set(run_kw) - set(params))
    if bad:
        raise ValueError(f"unknown [run] options {bad} (keywords of pyproteus.jobs.run)")


# ------------------------------------------------------------------------ dry run


def describe_sweep(
    spec: SweepSpec | str | PathLike[str],
    *,
    cost: bool = True,
    calibrate: bool = False,
    max_points: int = 64,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Counts of a sweep and, when the cost model can run, a cost estimate (dry run).

    ``cost``: :func:`pyproteus.estimate.estimate_memory` on up to ``max_points`` points
    (spread over the sweep; totals scaled to every point): largest memory per worker,
    k-Wave work (grid points × time steps × pulses). ``calibrate``: a short calibration run
    of point 0 (:func:`pyproteus.estimate.calibrate_time`) scaled by the work of each point.
    """
    spec = _as_spec(spec)
    spec.validate()
    F, R = spec.frames_per_sample, spec.realizations
    d: dict[str, Any] = {
        "points": spec.n_points,
        "samples": spec.n_samples,
        "groups": spec.n_points,
        "frames": spec.n_samples * F,
        "realizations": R,
        "frames_per_sample": F,
    }
    if not cost:
        return d
    try:
        from pyproteus.estimate import calibrate_time, estimate_memory

        n = spec.n_points
        k = min(n, max_points)
        chosen = sorted({(i * (n - 1)) // max(1, k - 1) for i in range(k)})
        rows = []
        first = None
        for p in chosen:
            s = spec.point_settings(p, frames=R * F)
            if "compat" in {**RUN_DEFAULTS, **spec.run}:
                s.compat = {**RUN_DEFAULTS, **spec.run}["compat"]
            est = estimate_memory(s)
            q = est.quantities
            work = int(q["grid_points_full"]) * int(q["steps_kwave"]) * int(q["pulses_per_frame"])
            bubble = int(q["frames"]) * int(q["pulses_per_frame"]) * int(q["bubbles_per_pulse"])
            rows.append((p, est, work, bubble))
            if first is None:
                first = (s, est, work, bubble)
        scale = n / len(rows)
        d["cost_basis"] = f"{len(rows)} of {n} point(s)"
        d["max_cpu_bytes"] = max(r[1].cpu_bytes for r in rows)
        d["max_gpu_bytes"] = max(r[1].gpu_bytes for r in rows)
        d["max_disk_bytes"] = max(r[1].disk_bytes for r in rows)
        d["kwave_work"] = int(sum(r[2] for r in rows) * scale)
        d["transmit_runs"] = int(sum(r[1].quantities["pulses_per_frame"] for r in rows) * scale)
        d["transmit_runs_without_reuse"] = d["transmit_runs"] * R
        if calibrate and first is not None:
            s0, est0, work0, bubble0 = first
            t = calibrate_time(s0, est0, progress=progress)
            total = (
                sum(
                    t.kwave_seconds * (w / work0) + t.bubble_seconds * (b / max(bubble0, 1))
                    for _p, _e, w, b in rows
                )
                * scale
            )
            d["seconds_one_worker"] = float(total)
            d["calibration_notes"] = list(t.notes)
    except Exception as exc:  # the cost model needs the geometry files, k-Wave for --calibrate
        d["cost_error"] = f"{type(exc).__name__}: {exc}"
    return d
