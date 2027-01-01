"""Shows a run's progress in the terminal (:mod:`pyproteus.jobs.progress`, D-48).

Bars in a terminal; plain lines when the output goes to a file (batch jobs, ``nohup``).
"""

from __future__ import annotations

import contextlib
import math
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any

__all__ = ["describe", "show"]

#: Without a terminal: seconds between two lines about the same step.
LINE_EVERY_S = 60.0


def duration(seconds: float) -> str:
    """``"40 s"``, ``"12 min"``, ``"3 h 05 min"``."""
    s = math.ceil(seconds)
    if s < 60:
        return f"{s} s"
    m = math.ceil(s / 60)
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def _left(seconds: float | None) -> str:
    return "" if seconds is None else f"about {duration(seconds)} left"


def _worker_label(state: dict[str, Any], w: dict[str, Any]) -> str:
    """``"worker 1, frame 4, pulse 2/3: bubble echoes"``."""
    where = []
    if len(state["workers"]) > 1:
        where.append(f"worker {w['worker']}")
    if w.get("frame") is not None:
        where.append(f"frame {w['frame']}")
        if (w.get("pulses") or 1) > 1:
            where.append(f"pulse {w['pulse']}/{w['pulses']}")
    text = w.get("step") or "starting"
    return f"{', '.join(where)}: {text}" if where else text


def _frames_label(state: dict[str, Any]) -> str:
    return f"{state['frames']['done']}/{state['frames']['total']} frame(s) finished"


def describe(state: dict[str, Any]) -> list[str]:
    """The state in plain lines: the frames, then what each worker does."""
    lines = []
    if state["mode"] == "rf":
        lines.append(
            ", ".join(filter(None, [_frames_label(state), _left(state["frames"]["left_s"])]))
        )
    if state["stage"] == "merge":
        return [*lines, "merging the RF files"]
    for w in state["workers"]:
        percent = None if w.get("percent") is None else f"{w['percent']:.0f} %"
        parts = [_worker_label(state, w), percent, _left(w.get("step_left_s"))]
        lines.append(", ".join(filter(None, parts)))
    return lines


class _Lines:
    """One line per new step of the shared stage, per finished frame, and per minute."""

    def __init__(self, write: Callable[[str], None]) -> None:
        self._write = write
        self._key: Any = None
        self._time = 0.0

    def __call__(self, state: dict[str, Any]) -> None:
        if state["state"] != "running" or not any(w.get("step") for w in state["workers"]):
            return
        in_frames = state["stage"] == "frames"
        what = state["frames"]["done"] if in_frames else state["workers"][0]["step"]
        key, now = (state["stage"], what), time.monotonic()
        if key != self._key or now - self._time >= LINE_EVERY_S:
            self._key, self._time = key, now
            self._write("; ".join(describe(state)))


class _Bars:
    """One bar for the frames and one per worker."""

    def __init__(self, bars: Any) -> None:
        self._bars = bars
        self._frames: Any = None
        self._workers: list[Any] = []

    def __call__(self, state: dict[str, Any]) -> None:
        bars = self._bars
        if state["mode"] == "rf":
            f = state["frames"]
            if self._frames is None:
                self._frames = bars.add_task("", total=f["total"], left="")
            bars.update(
                self._frames, completed=f["done"], description=_frames_label(state),
                left=_left(f["left_s"]),
            )  # fmt: skip
        workers = [] if state["stage"] == "merge" else state["workers"]
        while len(self._workers) > len(workers):
            bars.remove_task(self._workers.pop())
        while len(self._workers) < len(workers):
            self._workers.append(bars.add_task("", total=None, left=""))
        for task, w in zip(self._workers, workers, strict=True):
            percent = w.get("percent")
            bars.update(
                task, description=_worker_label(state, w), completed=percent or 0,
                left=_left(w.get("step_left_s")),
            )  # fmt: skip
            # without a percentage the bar moves back and forth: busy, end unknown
            for t in bars.tasks:
                if t.id == task:
                    t.total = None if percent is None else 100


@contextlib.contextmanager
def show(console: Any = None) -> Iterator[Callable[[dict[str, Any]], None]]:
    """Yields the ``on_progress`` function for :func:`pyproteus.jobs.run`. Writes to stderr.

    A display fault never fails the run.
    """
    from rich.console import Console

    lines = _Lines(lambda text: print(text, file=sys.stderr, flush=True))
    if console is None:
        console = Console(stderr=True)
        if not sys.stderr.isatty() or console.is_dumb_terminal:  # FORCE_COLOR makes no terminal
            yield lines
            return
    from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

    bars = Progress(
        TextColumn("{task.description}", markup=False),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("{task.fields[left]}", markup=False),
        console=console,
        transient=True,
        redirect_stdout=sys.stdout.isatty(),  # a piped stdout stays what the command prints
    )
    try:
        bars.start()
    except Exception:
        yield lines
        return
    try:
        yield _Bars(bars)
    finally:
        with contextlib.suppress(Exception):
            bars.stop()
