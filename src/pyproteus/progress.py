"""What the simulation is doing right now, for whoever listens (D-48).

The simulation code calls :func:`update` at its steps ("transmit pulse 1 of 2", 45 %); nothing
happens unless a listener is set with :func:`listen`. :func:`pyproteus.jobs.run` sets one and
writes the run folder's ``progress.json``. Results never depend on it.

Fields of an update:

``step``
    the current step in plain words; resets ``percent`` and ``step_left_s``
``percent``, ``step_left_s``
    how far the step is, and the seconds it still needs (from k-Wave's own output)
``frame``, ``pulse``, ``pulses``
    which frame, and which pulse of how many
``frames_done``
    frames finished by this process
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator
from typing import Any

__all__ = ["Listener", "counted", "listen", "listening", "update"]

Listener = Callable[[dict[str, Any]], None]

# Per process, not per thread: self-sense runs report from a thread pool.
_listener: Listener | None = None
_muted = False


def listening() -> bool:
    """Whether an update reaches anyone (k-Wave's output is only followed then)."""
    return _listener is not None and not _muted


@contextlib.contextmanager
def listen(fn: Listener) -> Iterator[None]:
    """Send the updates of this process to ``fn`` (called from any thread) inside the block."""
    global _listener
    old, _listener = _listener, fn
    try:
        yield
    finally:
        _listener = old


def update(**fields: Any) -> None:
    """Report the given fields (see the module docstring)."""
    fn = _listener
    if fn is None or _muted:
        return
    if "step" in fields:
        fields = {"percent": None, "step_left_s": None, **fields}
    fn(fields)


@contextlib.contextmanager
def counted(step: str, total: int) -> Iterator[Callable[[], None]]:
    """A step made of ``total`` similar runs, maybe several at a time: call the yielded function
    after each. The runs' own updates are dropped meanwhile (they would overwrite each other)."""
    global _muted
    fn = _listener
    if fn is None or _muted:
        yield lambda: None
        return
    lock = threading.Lock()
    done = 0

    def tick() -> None:
        nonlocal done
        with lock:
            done += 1
            fn({"percent": 100.0 * done / max(total, 1)})

    fn({"step": step, "percent": 0.0, "step_left_s": None})
    _muted = True
    try:
        yield tick
    finally:
        _muted = False
