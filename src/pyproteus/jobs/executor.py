"""Local executor: one spawned process per chunk of jobs, with its own GPU or thread budget.

Each worker is a fresh interpreter (``multiprocessing`` *spawn* start method,
the default on macOS and Windows, used on Linux too so that no CUDA context or
thread pool is inherited through ``fork``). Its environment is set before the
interpreter starts, so libraries read it at import:

* ``CUDA_VISIBLE_DEVICES=<device>`` for a GPU worker (the device is then
  ``0`` inside the worker, ``run_param.DEVICE_NUM = 0``);
* ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``,
  ``VECLIB_MAXIMUM_THREADS``, ``NUMEXPR_NUM_THREADS`` = the worker's thread
  budget; :mod:`threadpoolctl` (optional) applies the same limit to the BLAS
  and OpenMP pools already loaded, the same count caps pyproteus' own thread
  pool (receive propagation), and the k-Wave binary gets ``-t <threads>``.

Workers report through a JSON file each (``cache/worker_<i>.json``: frames
done, seconds per frame, or the traceback of a failure; what they do now goes to
``cache/progress_<i>.json``), so nothing has to travel through
pipes and a killed worker leaves only its finished frames.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import platform
import socket
import time
import traceback
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["THREAD_ENV_VARS", "WorkerSpec", "limit_threads", "run_workers", "worker_env"]

#: Environment variables that cap the thread pools of OpenMP, BLAS and numexpr.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass
class WorkerSpec:
    """What one worker process computes (picklable, sent to the spawned process)."""

    index: int
    run_dir: str
    frames: list[int]
    part: str
    device: int | None = None
    threads: int | None = None
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def report(self) -> Path:
        return Path(self.run_dir) / "cache" / f"worker_{self.index}.json"


def worker_env(device: int | None, threads: int | None) -> dict[str, str]:
    """Environment overrides of a worker (see the module docstring)."""
    env = {}
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(device))
    if threads is not None:
        env.update(dict.fromkeys(THREAD_ENV_VARS, str(int(threads))))
    return env


@contextlib.contextmanager
def _environ(overrides: Mapping[str, str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


_LIMITER: Any = None  # keeps the threadpoolctl limit alive for the worker's lifetime


def limit_threads(threads: int | None) -> bool:
    """Cap the loaded BLAS/OpenMP pools with :mod:`threadpoolctl` if it is installed, and
    pyproteus' own thread pool (:mod:`pyproteus.numerics.parallel`) in any case.

    Returns whether the threadpoolctl limit was applied. The environment variables of
    :func:`worker_env` already cap pools started after them.
    """
    global _LIMITER
    if threads is None:
        return False
    from pyproteus.numerics.parallel import set_num_threads

    set_num_threads(threads)  # pyproteus' own row-parallel NumPy work (receive propagation)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return False
    _LIMITER = threadpool_limits(limits=int(threads))
    return True


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(report, indent=1))
    os.replace(tmp, path)


def host_record() -> dict[str, Any]:
    return {"host": socket.gethostname(), "platform": platform.platform(), "pid": os.getpid()}


def worker_main(spec: WorkerSpec) -> None:
    """Entry point of a worker process: compute ``spec.frames`` into ``spec.part``."""
    t0 = time.perf_counter()
    report: dict[str, Any] = {"spec": asdict(spec), **host_record(), "frames": {}}
    try:
        report["threadpoolctl"] = limit_threads(spec.threads)
        from .progress import WorkerReporter, worker_progress
        from .runner import run_chunk

        with WorkerReporter(worker_progress(spec.run_dir, spec.index)).reporting():
            run_chunk(spec, report["frames"])
        report["status"] = "done"
    except BaseException as exc:  # reported to the parent, then re-raised (exit code 1)
        report["status"] = "failed"
        report["error"] = "".join(traceback.format_exception(exc))
        raise
    finally:
        report["elapsed_s"] = time.perf_counter() - t0
        _write_report(spec.report, report)


def run_workers(specs: list[WorkerSpec]) -> list[dict[str, Any]]:
    """Start one spawned process per spec, wait for all, return their reports.

    Raises :class:`RuntimeError` naming the failed workers (with their
    tracebacks) after every process has ended; frames finished by any worker
    stay in its part file.
    """
    ctx = multiprocessing.get_context("spawn")
    procs = []
    try:
        for spec in specs:
            spec.report.unlink(missing_ok=True)
            proc = ctx.Process(
                target=worker_main, args=(spec,), name=f"pyproteus-worker-{spec.index}"
            )
            env = {**worker_env(spec.device, spec.threads), "PYPROTEUS_WORKERS": str(len(specs))}
            with _environ(env):
                proc.start()
            procs.append(proc)
        for proc in procs:
            proc.join()
    finally:  # interrupted (Ctrl-C) or failed to start: stop the workers, keep finished frames
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join()
    reports, failed = [], []
    for spec, proc in zip(specs, procs, strict=True):
        try:
            report = json.loads(spec.report.read_text())
        except (OSError, ValueError):
            report = {"status": "failed", "error": f"no report (exit code {proc.exitcode})"}
        report["exitcode"] = proc.exitcode
        reports.append(report)
        if proc.exitcode != 0 or report.get("status") != "done":
            failed.append(f"worker {spec.index} (frames {spec.frames}):\n{report.get('error', '')}")
    if failed:
        raise RuntimeError("worker(s) failed:\n" + "\n".join(failed))
    return reports
