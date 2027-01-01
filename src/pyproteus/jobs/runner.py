""":func:`run` and :func:`merge`: a whole simulation as resumable jobs in one run folder."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import time
from collections.abc import Callable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

from pyproteus import progress
from pyproteus.config import complete_settings
from pyproteus.config.compat import check_compat, get_compat, resolve
from pyproteus.config.models import Settings
from pyproteus.io.groundtruth import GroundTruth, resolve_ground_truth_h5, write_ground_truth

from .executor import WorkerSpec, host_record, run_workers
from .folder import RunFolder, ground_truth_fingerprint, part_name
from .model import Job, Mode, RunResult, partition, plan
from .progress import ProgressFile

__all__ = ["merge", "run", "run_chunk"]

_CONTEXT_FORMAT = 2  # 2: first k-Wave runs as recording files in cache/recording


def _versions() -> dict[str, str]:
    from pyproteus.io.groundtruth import _versions as gt_versions

    v = gt_versions()
    try:
        from importlib.metadata import version

        v["k-wave-python"] = version("k-wave-python")
    except Exception:  # pragma: no cover - not installed
        pass
    return v


def _load_settings(settings: Settings | str | PathLike[str]) -> Settings:
    if isinstance(settings, Settings):
        return settings.model_copy(deep=True)
    from pyproteus.acoustic.setup import load_settings

    path = Path(settings)
    if path.suffix.lower() == ".toml":
        raise ValueError("load TOML settings first (pyproteus.config) and pass the Settings object")
    return load_settings(path)


# ======================================================================= ground truth


def _place_ground_truth(
    rd: RunFolder, ground_truth: GroundTruth | str | PathLike[str] | None, has_frames: bool
) -> tuple[Path, str]:
    """Ground truth of the run: ``(path given to main_RF, fingerprint)``.

    A :class:`GroundTruth` or a ground-truth HDF5 is stored as
    ``<run_dir>/ground_truth.h5``; a MATLAB ground-truth folder is used in place.
    ``None`` uses the run folder's ``ground_truth.h5``. When frames are already
    written, a ground truth whose data differ from the stored one raises.
    """
    target = rd.ground_truth
    old = ground_truth_fingerprint(target) if target.is_file() else None

    def adopt(new_path: Path, fp: str) -> tuple[Path, str]:
        if old is not None and fp != old and has_frames:
            new_path.unlink(missing_ok=True)
            raise ValueError(
                f"the ground truth differs from {target}, which the RF frames in {rd.root} "
                "were computed from; pass resume=False to start over"
            )
        if new_path != target:
            os.replace(new_path, target)
        return target, fp

    if ground_truth is None:
        if old is None:
            raise FileNotFoundError(f"no ground truth: pass ground_truth= or put {target} there")
        return target, old
    if isinstance(ground_truth, GroundTruth):
        tmp = rd.cache / "ground_truth.new.h5"
        write_ground_truth(tmp, ground_truth)
        fp = ground_truth_fingerprint(tmp)
        if fp == old:
            tmp.unlink()
            return target, fp
        return adopt(tmp, fp)
    h5 = resolve_ground_truth_h5(ground_truth)
    if h5 is None:  # MATLAB folder (Frame_<m>.mat + FlowSimulationParameters.mat)
        path = Path(ground_truth).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{ground_truth} is neither a ground-truth HDF5 nor a folder")
        return path, ground_truth_fingerprint(path)
    fp = ground_truth_fingerprint(h5)
    if h5.resolve() == target.resolve() or fp == old:
        return target, fp
    tmp = rd.cache / "ground_truth.new.h5"
    shutil.copyfile(h5, tmp)
    return adopt(tmp, fp)


# ======================================================================= shared stage


def _hash(doc: Any) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


def _run_identity(settings: Settings, seed: int, gt_fp: str, options: dict[str, Any]) -> dict:
    """What the RF frames of a run depend on: compared before a resume skips any frame."""
    from pyproteus.io.frames import _comparable_settings

    return {
        "settings": _hash(_comparable_settings(settings)),
        "seed": int(seed),
        "ground_truth": gt_fp,
        "options": {k: repr(v) for k, v in sorted(options.items())},
    }


_CODE_FP: str | None = None


def _code_fingerprint() -> str:
    """SHA-256 of the pyproteus sources: a cached shared stage is only reused by the same code."""
    global _CODE_FP
    if _CODE_FP is None:
        import pyproteus

        h = hashlib.sha256()
        root = Path(pyproteus.__file__).parent
        for f in sorted(root.rglob("*.py")):
            h.update(str(f.relative_to(root)).encode())
            h.update(f.read_bytes())
        _CODE_FP = h.hexdigest()
    return _CODE_FP


def _context_key(rd: RunFolder, identity: dict, gt_path: Path) -> str:
    return _hash(
        {
            "identity": identity,
            "run_dir": str(rd.root),  # the pickle holds absolute paths
            "ground_truth_path": str(gt_path),
            "code": _code_fingerprint(),
            "format": _CONTEXT_FORMAT,
        }
    )


def _load_context(rd: RunFolder) -> dict[str, Any] | None:
    if not rd.context.is_file():
        return None
    try:
        with open(rd.context, "rb") as f:
            return pickle.load(f)
    except Exception:  # unreadable (killed while writing, other version): rebuild
        return None


def _shared_stage(
    rd: RunFolder,
    setup: Any,
    frames: list[int],
    *,
    seed: int,
    key: str,
    options: dict[str, Any],
    runtime: dict[str, Any],
    say: Any,
) -> Any:
    """Run :func:`~pyproteus.acoustic.main.prepare_rf_run` once; cache it in ``cache/context.pkl``.

    The first k-Wave run of each pulse is written to ``cache/recording/`` (bubble voxels for the
    one-way window, transducer voxels for the round trip) and read per frame by the workers; the
    pickle refers to the files (a missing or incomplete file rebuilds the stage). Run-control
    settings such as ``BubbleBlockSize`` are those of the run that built the cache.

    The cache is reused when it was built for the same run (settings, seed, ground
    truth, options), run folder and pyproteus sources, for frames that include
    ``frames``. ``runtime`` options (``binary_env``, ``self_sense_jobs``) do not
    change results and are set on the loaded state.
    """
    from pyproteus.acoustic.main import prepare_rf_run
    from pyproteus.io.frames import MediumCacheMismatch
    from pyproteus.numerics import make_rng

    cached = _load_context(rd)
    if (
        cached
        and cached.get("key") == key
        and set(frames) <= set(cached["run"].frames)
        and all(rec.exists() for rec in cached["run"].first)
    ):
        say("shared stage: reusing cache/context.pkl")
        run = cached["run"]
        if any(getattr(run, k) != v for k, v in runtime.items()):
            for name, value in runtime.items():
                setattr(run, name, value)
            _dump_context(rd, key, run)  # workers load the file
        return run
    say(f"shared stage: grid, medium, transducer, transmit runs for frames {frames}")
    kw = {k: v for k, v in {**options, **runtime}.items() if k not in ("compat", "rng")}
    # the first k-Wave runs stay on disk; workers read the rows of their frames (not pickled)
    shutil.rmtree(rd.recording, ignore_errors=True)
    kw["recording_dir"] = rd.recording
    try:
        run = prepare_rf_run(
            setup,
            frames,
            rng=make_rng(seed, options["rng"]),
            use_medium_cache=setup.paths.medium_cache.is_file(),
            verbose=False,
            **kw,
        )
    except MediumCacheMismatch:
        setup.paths.medium_cache.unlink()
        run = prepare_rf_run(setup, frames, rng=make_rng(seed, options["rng"]), verbose=False, **kw)
    _dump_context(rd, key, run)
    return run


def _dump_context(rd: RunFolder, key: str, run: Any) -> None:
    tmp = rd.context.with_name(rd.context.name + ".partial")
    with open(tmp, "wb") as f:
        pickle.dump({"key": key, "run": run}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, rd.context)


# ======================================================================= workers


def run_chunk(spec: WorkerSpec, report: dict[str, float], run: Any = None) -> None:
    """Compute the frames of ``spec`` into its part file (in a worker or in-process).

    ``run`` (:class:`~pyproteus.acoustic.main.RFRun`) defaults to the run
    folder's cached shared stage. Frames already in the part file are skipped.
    """
    from pyproteus.acoustic.main import simulate_frame
    from pyproteus.io.frames import RFWriter

    rd = RunFolder(spec.run_dir)
    if run is None:
        cached = _load_context(rd)
        if cached is None:
            raise FileNotFoundError(f"{rd.context} is missing or unreadable")
        run = cached["run"]
        if spec.device is not None:
            run.run_param["DEVICE_NUM"] = 0  # CUDA_VISIBLE_DEVICES leaves one device
        if spec.threads is not None:
            run.num_threads = spec.threads  # k-Wave binary -t
    setup = run.setup
    writer = RFWriter(
        Path(spec.run_dir) / spec.part,
        settings=setup.settings,
        sequence=setup.sequence,
        num_frames=run.n_frames,
        flow_simulation_parameters=setup.flow_simulation_parameters,
        mode="resume",
        attrs=spec.record.get("file", {}),
    )
    done = set(writer.completed_frames())
    job_record = {
        **spec.record.get("job", {}),
        **host_record(),
        "worker": spec.index,
        "device": spec.device,
        "threads": spec.threads,
    }
    for i, frame in enumerate(spec.frames):
        progress.update(frames_done=i, frame=frame)
        if frame in done:
            continue
        t0 = time.perf_counter()
        rf, mbs = simulate_frame(run, frame)
        elapsed = time.perf_counter() - t0
        attrs = {**job_record, "job": f"frame_{frame}", "elapsed_s": elapsed}
        writer.write_frame(frame, rf, run.prep.grid.dt, mbs, attrs=attrs)
        report[str(frame)] = elapsed
        rd.log(f"worker {spec.index}: frame {frame} done in {elapsed:.2f} s -> {spec.part}")
    progress.update(frames_done=len(spec.frames), frame=None, step="done")


def _quarantine_unreadable(rd: RunFolder, log: Any) -> None:
    """Rename RF files that cannot be opened (a process killed while writing) to ``*.corrupt``."""
    from pyproteus.io.frames import RFFile

    for path in rd.rf_files():
        try:
            RFFile(path)
        except (OSError, ValueError, KeyError) as exc:
            bad = path.with_name(path.name + ".corrupt")
            os.replace(path, bad)
            log(
                f"{path.name} is unreadable ({exc}); moved to {bad.name}, its frames are recomputed"
            )


def _num_frames(settings: Settings) -> int:
    from pyproteus.acoustic import _struct

    return int(_struct.scalar(settings.Acquisition.NumberOfFrames))


def _cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        return os.cpu_count() or 1


# ======================================================================= public API


def merge(run_dir: str | PathLike[str], *, keep_parts: bool = False) -> Path:
    """Merge the RF files of a run folder (``rf.h5`` + ``rf_<start>-<end>.h5``) into ``rf.h5``.

    Frames are copied as written (bit-equal), in frame order; the part files
    are deleted after the merged file is checked to hold every frame, unless
    ``keep_parts``. Returns ``<run_dir>/rf.h5``.
    """
    from pyproteus.io.frames import RFFile, RFFileSet, merge_rf_files

    rd = RunFolder(run_dir)
    files = rd.rf_files()
    if not files:
        raise FileNotFoundError(f"no RF file in {rd.root}")
    parts = rd.parts()
    if not parts:
        return rd.merged
    expected = RFFileSet(files).frames
    merge_rf_files(files, rd.merged)
    if RFFile(rd.merged).frames != expected:  # pragma: no cover - defensive
        raise RuntimeError(f"{rd.merged} misses frames after the merge")
    if not keep_parts:
        for p in parts:
            p.unlink()
    rd.log(f"merged {[p.name for p in files]} -> {rd.merged.name} ({len(expected)} frames)")
    return rd.merged


def run(
    settings: Settings | str | PathLike[str],
    run_dir: str | PathLike[str],
    *,
    ground_truth: GroundTruth | str | PathLike[str] | None = None,
    mode: Mode = "rf",
    workers: int = 1,
    devices: Sequence[int] | None = None,
    resume: bool = True,
    seed: int = 0,
    threads_per_worker: int | None = None,
    merge_parts: bool = True,
    keep_parts: bool = False,
    binary_path: str | PathLike[str] | None = None,
    data_path: str | PathLike[str] | None = None,
    geometries_path: str | PathLike[str] | None = None,
    binary_env: Any = None,
    self_sense: str = "impulse_response",
    step_control: str = "independent",
    gridded_receive: bool | None = None,
    self_sense_jobs: int = 1,
    pml_rounding: str | None = None,
    compat: str | None = None,
    verbose: bool = False,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Run a simulation as jobs in the run folder ``run_dir`` (D-40); resumable.

    ``mode="rf"`` (``main_RF``): :func:`plan` gives one job per frame. The
    shared stage (grid, medium, transducer, one k-Wave transmit run per pulse
    over the bubbles of every frame still to compute) runs once in this process
    and is cached in ``cache/``; the frames are then split into ``workers``
    contiguous ranges, each computed by one process into ``rf_<start>-<end>.h5``
    (D-28). When every frame is written the parts are merged into ``rf.h5``
    (``merge_parts``; parts deleted unless ``keep_parts``). The RF equals the one
    of a single-process :func:`~pyproteus.acoustic.main_RF` with ``rng=make_rng(seed)``.

    ``mode="pressure_field"`` (``main_pressure_field``): one job, writes
    ``pressure_maps.h5``; ``workers`` is ignored.

    ``ground_truth``: a :class:`~pyproteus.io.GroundTruth`, a ground-truth
    HDF5 (stored as ``<run_dir>/ground_truth.h5``), a MATLAB ground-truth folder
    (used in place), or ``None`` for the run folder's ``ground_truth.h5``.

    ``devices``: GPU numbers; worker ``i`` gets ``CUDA_VISIBLE_DEVICES=devices[i %
    len(devices)]``, and ``workers`` defaults to ``len(devices)``. CPU workers
    share the cores: ``threads_per_worker`` (default ``cpu_count // workers``)
    caps OpenMP/BLAS (``OMP_NUM_THREADS``..., threadpoolctl if installed) and the
    k-Wave binary (``-t``). ``workers=1`` without ``devices`` runs in this
    process, without thread limits.

    ``resume``: skip the frames already written in the folder (``rf.h5`` and
    parts); ``False`` deletes earlier outputs of the folder first. Each frame
    stores its job record (worker, host, device, threads, seconds); the RF files
    store the settings, seed and package versions. The remaining keywords are
    those of :func:`~pyproteus.acoustic.main_RF`; ``compat`` (D-41) overrides
    ``Settings.compat`` and is stored with the run's settings, and the medium
    stream is the mode's (``MatlabRNG(seed)`` under ``"matlab"``).

    While it computes, the run keeps ``progress.json`` current (stage, step, k-Wave's
    percentage, frames, time left; :mod:`pyproteus.jobs.progress`); ``on_progress`` gets the
    same dictionary about once per second, from another thread.
    """
    t_start = time.perf_counter()
    if mode not in ("rf", "pressure_field"):
        raise ValueError(f"mode must be 'rf' or 'pressure_field', got {mode!r}")
    devices = None if devices is None else [int(d) for d in devices]
    if devices is not None and not devices:
        raise ValueError("devices must name at least one GPU (or be None)")
    n_proc = int(workers)
    if devices is not None and n_proc == 1:
        n_proc = len(devices)
    if n_proc < 1:
        raise ValueError("workers must be at least 1")

    rd = RunFolder(Path(run_dir).resolve())
    rd.root.mkdir(parents=True, exist_ok=True)
    if not resume:
        rd.clean()
    rd.make()
    say = print if verbose else (lambda *a, **k: None)

    def log(msg: str) -> None:
        rd.log(msg)
        say(msg)

    raw = _load_settings(settings)
    if compat is not None:
        raw.compat = check_compat(compat)
    raw = complete_settings(raw)  # an edited value whose signal was not recomputed raises (B-337)
    mode_compat = get_compat(raw.compat)
    if mode_compat == "native":  # stored with the run's settings, so DAS of the folder follows it
        raw.compat = "native"
    pml_rounding = resolve("pml_rounding", pml_rounding, mode_compat)
    jobs = plan(raw, mode=mode)
    log(f"run: mode={mode}, {len(jobs)} job(s), workers={n_proc}, devices={devices}")
    common = {
        "binary_path": binary_path,
        "data_path": data_path,
        "geometries_path": geometries_path,
        "device_number": devices[0] if devices else None,
    }
    if mode == "pressure_field":
        common["binary_env"] = binary_env
        return _run_pressure_field(
            rd, raw, jobs, seed, common, pml_rounding, resume, t_start, log, on_progress
        )

    from pyproteus.acoustic.setup import setup_run

    _quarantine_unreadable(rd, log)
    done = rd.completed_frames()
    gt_path, gt_fp = _place_ground_truth(rd, ground_truth, has_frames=bool(done))
    setup = setup_run(raw, gt_path, rd.cache, **common)
    options = {
        "self_sense": self_sense,
        "step_control": step_control,
        "gridded_receive": gridded_receive,
        "pml_rounding": pml_rounding,
        "compat": mode_compat,
        "rng": resolve("rng", None, mode_compat),
    }
    runtime = {"binary_env": binary_env, "self_sense_jobs": self_sense_jobs}
    # runs in the default mode keep the identity they had before the switch existed
    ident = (
        options
        if mode_compat == "native"
        else {k: v for k, v in options.items() if k not in ("compat", "rng")}
    )
    identity = _run_identity(setup.settings, seed, gt_fp, ident)
    stored = rd.read_manifest().get("identity")
    if done and stored is not None and stored != identity:
        what = [k.replace("_", " ") for k in identity if identity[k] != stored.get(k)]
        raise ValueError(
            f"the {', '.join(what)} differ(s) from the run whose RF frames are in {rd.root}; "
            "pass resume=False to start over"
        )
    rd.write_settings(setup.settings)
    rd.write_manifest(
        {
            "mode": mode,
            "seed": seed,
            "ground_truth": str(gt_path),
            "ground_truth_fingerprint": gt_fp,
            "num_frames": _num_frames(setup.settings),
            "sequence": list(setup.sequence),
            "versions": _versions(),
            "options": options,
            "identity": identity,
        }
    )

    skipped = [j for j in jobs if j.frame in done]
    todo = [j for j in jobs if j.frame not in done]
    if skipped:
        log(f"resume: {len(skipped)} frame(s) already written, {len(todo)} to compute")
    timing: dict[str, Any] = {"workers": n_proc, "devices": devices, "jobs": {}}
    output = None
    with ProgressFile(
        rd.progress_file, mode=mode, total=len(jobs), done=len(skipped), callback=on_progress
    ) as live:
        if todo:
            live.stage("shared")
            progress.update(step="grid and medium")
            t0 = time.perf_counter()
            frames = [j.frame for j in todo]
            key = _context_key(rd, identity, gt_path)
            shared = _shared_stage(
                rd, setup, frames, seed=seed, key=key, options=options, runtime=runtime, say=log
            )
            timing["shared_s"] = time.perf_counter() - t0

            n_frames = shared.n_frames
            chunks = partition(todo, n_proc)
            threads = threads_per_worker
            in_process = len(chunks) == 1 and devices is None
            if threads is None and not in_process:
                threads = max(1, _cpu_count() // len(chunks))
            timing["threads"] = threads
            record = {
                "file": {"seed": seed, "versions": _versions(), "ground_truth": gt_fp},
                "job": {"seed": seed},
            }
            specs = [
                WorkerSpec(
                    index=i,
                    run_dir=str(rd.root),
                    frames=[j.frame for j in chunk],
                    part=part_name(chunk[0].frame, chunk[-1].frame, n_frames),
                    device=None if devices is None else devices[i % len(devices)],
                    threads=threads,
                    record=record,
                )
                for i, chunk in enumerate(chunks)
            ]
            t0 = time.perf_counter()
            if in_process:
                report: dict[str, float] = {}
                live.stage("frames")
                if threads is not None:
                    shared.num_threads = threads
                run_chunk(specs[0], report, run=shared)
                timing["jobs"] = report
            else:
                log(f"starting {len(specs)} worker process(es), {threads} thread(s) each")
                live.stage("frames", workers=len(specs))
                for r in run_workers(specs):
                    timing["jobs"].update(r.get("frames", {}))
            timing["jobs_s"] = time.perf_counter() - t0

        completed = [j for j in todo if str(j.frame) in timing["jobs"]]
        if merge_parts and len(rd.completed_frames() & {j.frame for j in jobs}) == len(jobs):
            t0 = time.perf_counter()
            live.stage("merge")
            output = merge(rd.root, keep_parts=keep_parts)
            timing["merge_s"] = time.perf_counter() - t0
    timing["total_s"] = time.perf_counter() - t_start
    rd.append_timing({"mode": mode, **timing})
    log(
        f"run: {len(completed)} frame(s) computed, {len(skipped)} skipped, "
        f"{timing['total_s']:.1f} s"
    )
    return RunResult(
        run_dir=rd.root,
        mode=mode,
        jobs=jobs,
        completed=completed,
        skipped=skipped,
        output=output,
        parts=rd.parts(),
        timing=timing,
    )


def _run_pressure_field(
    rd: RunFolder,
    settings: Settings,
    jobs: list[Job],
    seed: int,
    common: dict[str, Any],
    pml_rounding: str,
    resume: bool,
    t_start: float,
    log: Any,
    on_progress: Callable[[dict[str, Any]], None] | None,
) -> RunResult:
    from pyproteus.acoustic.main import main_pressure_field
    from pyproteus.numerics import make_rng

    if resume and rd.pressure_maps.is_file():
        log("resume: pressure_maps.h5 already written")
        return RunResult(rd.root, "pressure_field", jobs, [], jobs, pressure_maps=rd.pressure_maps)
    rd.write_settings(settings)
    rd.write_manifest({"mode": "pressure_field", "seed": seed, "versions": _versions()})
    t0 = time.perf_counter()
    with ProgressFile(
        rd.progress_file, mode="pressure_field", total=len(jobs), callback=on_progress
    ) as live:
        live.stage("pressure_field")
        progress.update(step="grid and medium")
        main_pressure_field(
            settings, rd.root,
            rng=make_rng(seed, resolve("rng", None, get_compat(settings.compat))),
            pml_rounding=pml_rounding, **common,
        )  # fmt: skip
    timing = {"jobs": {"pressure_field": time.perf_counter() - t0}}
    timing["total_s"] = time.perf_counter() - t_start
    rd.append_timing({"mode": "pressure_field", **timing})
    log(f"pressure field written in {timing['total_s']:.1f} s")
    return RunResult(
        rd.root, "pressure_field", jobs, jobs, [], pressure_maps=rd.pressure_maps, timing=timing
    )
