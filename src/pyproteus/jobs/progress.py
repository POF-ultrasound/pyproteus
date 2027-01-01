"""``progress.json``: what a run is doing now, readable by any program while it runs (D-48).

:func:`pyproteus.jobs.run` keeps the file current, whoever started the run (terminal, script, GUI).
It is replaced in one step, so a reader always gets a whole file, and reading it never disturbs the
run (unlike opening the HDF5 files, which can block their writer). Example::

    {
     "format": 1,
     "state": "running",              running, finished, failed, stopped (Ctrl-C)
     "mode": "rf",
     "host": "...", "pid": 4242,
     "started_utc": "...", "updated_utc": "...",
     "stage": "frames",               shared, frames, merge, pressure_field; null at the end
     "frames": {"total": 20, "done": 3, "left_s": 412},
     "workers": [{"worker": 0, "frame": 4, "pulse": 1, "pulses": 3,
                  "step": "bubble interaction 1 of 2", "percent": 45.0, "step_left_s": 12.3}],
     "error": null
    }

``updated_utc`` moves at least every :data:`HEARTBEAT_S` seconds. A run that was killed cannot
write its end: its file stays ``running`` with an old time, which :func:`read_progress` reports
as ``state = "lost"``. ``frames.left_s`` is null until this run has finished a frame,
and while a frame takes longer than expected.
"""

from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import json
import math
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from pyproteus import progress as _events

from .executor import host_record

__all__ = ["HEARTBEAT_S", "LOST_AFTER_S", "ProgressFile", "read_progress", "worker_progress"]

#: The file is checked every ``TICK_S`` seconds, and written when something changed.
TICK_S = 1.0
#: Longest time between two writes of a running run.
HEARTBEAT_S = 5.0
#: A running run that has not written for this long is reported as lost.
LOST_AFTER_S = 60.0

_WORKER_FIELDS = ("frame", "pulse", "pulses", "step", "percent", "step_left_s")


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def _write(path: Path, data: dict[str, Any]) -> bool:
    """Replace ``path``; ``False`` if that failed (full disk, or open in a reader on Windows).

    Progress is a convenience: failing to write it never stops a simulation.
    """
    tmp = path.with_name(path.name + ".partial")
    for _ in range(5):
        try:
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.02)
        except OSError:
            return False
    return False


def _read(path: Path) -> dict[str, Any] | None:
    for _ in range(5):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except PermissionError:  # being replaced (Windows)
            time.sleep(0.02)
        except (OSError, ValueError):
            return None
    return None


def worker_progress(run_dir: str | os.PathLike[str], index: int) -> Path:
    """The file in which worker process ``index`` reports to the parent."""
    return Path(run_dir) / "cache" / f"progress_{index}.json"


def _error_text(exc: BaseException) -> str:
    """The message, shortened in the middle: k-Wave's table is long and the cause comes last."""
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= 5000 else f"{text[:1000]}\n[...]\n{text[-4000:]}"


class _Ticker:
    """Calls ``self._tick()`` every :data:`TICK_S` seconds from a thread, until closed."""

    def _start(self) -> None:
        self._end = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="pyproteus-progress", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._end.wait(TICK_S):
            self._tick()

    def _stop(self) -> None:
        self._end.set()
        self._thread.join()

    def _tick(self) -> None:
        raise NotImplementedError


class WorkerReporter(_Ticker):
    """In a worker process: write this process' updates to :func:`worker_progress`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._state: dict[str, Any] = {}
        self._written: dict[str, Any] | None = None

    def _tick(self) -> None:
        state = dict(self._state)
        if state != self._written and _write(self.path, state):
            self._written = state

    @contextlib.contextmanager
    def reporting(self) -> Iterator[None]:
        self._start()
        try:
            with _events.listen(lambda fields: self._state.update(fields)):
                yield
        finally:
            self._stop()
            self._tick()


class ProgressFile(_Ticker):
    """Writer of ``progress.json`` (one per run, in the process that called ``run``).

    Use as a context manager around the run: the exit records how it ended. ``callback`` gets a
    copy of the state about once per second and at the end, from another thread.
    """

    def __init__(
        self,
        path: Path,
        *,
        mode: str,
        total: int,
        done: int = 0,
        callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.path = path
        self._callback = callback
        self._lock = threading.Lock()  # the state
        self._io = threading.Lock()  # one tick at a time: the thread's, or a new stage's
        self._skipped = done
        self._own: dict[str, Any] = {}  # updates of this process
        self._worker_files: list[Path] = []
        self._t_frames = self._t_last = time.monotonic()
        self._last_write = float("-inf")
        self._written: dict[str, Any] | None = None
        host = host_record()
        self._state: dict[str, Any] = {
            "format": 1,
            "state": "running",
            "mode": mode,
            "host": host["host"],
            "pid": host["pid"],
            "started_utc": _now(),
            "updated_utc": None,
            "stage": None,
            "frames": {"total": total, "done": done, "left_s": None},
            "workers": [],
            "error": None,
        }

    # ------------------------------------------------------------- the run's side

    def stage(self, name: str, *, workers: int = 0) -> None:
        """Start a stage; ``workers``: processes that report through :func:`worker_progress`."""
        self._tick()  # the last counts of the stage that ends
        files = [worker_progress(self.path.parent, i) for i in range(workers)]
        for f in files:
            with contextlib.suppress(OSError):  # open elsewhere (Windows)
                f.unlink(missing_ok=True)
        with self._lock:
            self._state["stage"] = name
            self._own = {}
            self._worker_files = files
            if name == "frames":
                self._t_frames = self._t_last = time.monotonic()
        self._tick()

    def _on_update(self, fields: dict[str, Any]) -> None:
        with self._lock:
            self._own.update(fields)

    def __enter__(self) -> ProgressFile:
        self._listening = _events.listen(self._on_update)
        self._listening.__enter__()
        self._tick()
        self._start()
        return self

    def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        self._listening.__exit__(None, None, None)
        self._stop()
        self._collect()
        with self._lock:
            if exc is None:
                self._state.update(state="finished", stage=None, workers=[])
                self._state["frames"]["left_s"] = None
            elif isinstance(exc, KeyboardInterrupt):
                self._state["state"] = "stopped"
            else:
                self._state.update(state="failed", error=_error_text(exc))
        self._publish(force=True)

    # ------------------------------------------------------------- the file's side

    def _collect(self) -> None:
        reports = [_read(f) or {} for f in self._worker_files]
        with self._lock:
            reports = reports or [dict(self._own)]
            self._state["workers"] = [
                {"worker": i, **{k: r.get(k) for k in _WORKER_FIELDS}}
                for i, r in enumerate(reports)
            ]
            if self._state["stage"] != "frames":
                return
            frames, now = self._state["frames"], time.monotonic()
            done = self._skipped + sum(int(r.get("frames_done") or 0) for r in reports)
            done = min(done, frames["total"])
            if done > frames["done"]:  # a worker file that cannot be read now does not count back
                frames["done"], self._t_last = done, now
            new = frames["done"] - self._skipped
            left = None
            if new:
                # workers finish their frames side by side: count rounds of one frame each
                n = len(reports)
                per_round = (self._t_last - self._t_frames) / math.ceil(new / n)
                rounds = math.ceil((frames["total"] - frames["done"]) / n)
                left = math.ceil(per_round * rounds - (now - self._t_last))
            frames["left_s"] = left if left is not None and left > 0 else None  # None: overdue

    def _publish(self, force: bool = False) -> None:
        with self._lock:
            state = copy.deepcopy(self._state)
        changed = state != self._written
        state_out = {**state, "updated_utc": _now()}
        due = force or changed or time.monotonic() - self._last_write >= HEARTBEAT_S
        if due and _write(self.path, state_out):
            self._written, self._last_write = state, time.monotonic()
        if self._callback is not None:
            try:
                self._callback(state_out)
            except Exception:  # a display problem does not stop the run
                self._callback = None

    def _tick(self) -> None:
        with self._io:
            self._collect()
            self._publish()


def read_progress(run_dir: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The ``progress.json`` of a run folder, or ``None`` if there is none.

    ``state`` is ``"lost"`` when a running run has not written for :data:`LOST_AFTER_S` seconds:
    it was killed, or its computer sleeps or is unreachable. ``age_s`` is the time since the last
    write.
    """
    data = _read(Path(run_dir) / "progress.json")
    if data is None:
        return None
    try:
        written = _dt.datetime.fromisoformat(data["updated_utc"])
        age = (_dt.datetime.now(_dt.UTC) - written).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None
    data["age_s"] = max(age, 0.0)
    if data.get("state") == "running" and age > LOST_AFTER_S:
        data["state"] = "lost"
    return data
