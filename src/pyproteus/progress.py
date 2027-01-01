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
from contextvars import ContextVar
from typing import Any

__all__ = ["Listener", "counted", "listen", "listening", "update"]

Listener = Callable[[dict[str, Any]], None]

# Per thread (a new thread starts without one), so that runs in two threads do not mix.
_listener: ContextVar[Listener | None] = ContextVar("pyproteus_progress", default=None)


def listening() -> bool:
    """Whether an update reaches anyone (k-Wave's output is only followed then)."""
    return _listener.get() is not None


@contextlib.contextmanager
def listen(fn: Listener) -> Iterator[None]:
    """Send the updates of this thread to ``fn`` inside the block."""
    token = _listener.set(fn)
    try:
        yield
    finally:
        _listener.reset(token)


def update(**fields: Any) -> None:
    """Report the given fields (see the module docstring)."""
    fn = _listener.get()
    if fn is None:
        return
    if "step" in fields:
        fields = {"percent": None, "step_left_s": None, **fields}
    fn(fields)


@contextlib.contextmanager
def counted(step: str, total: int) -> Iterator[Callable[[], None]]:
    """A step made of ``total`` similar runs, maybe several at a time: call the yielded function
    after each, from any thread. The runs' own updates are dropped meanwhile (they would
    overwrite each other)."""
    fn = _listener.get()
    if fn is None:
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
    token = _listener.set(None)  # threads of a pool have none anyway
    try:
        yield tick
    finally:
        _listener.reset(token)
