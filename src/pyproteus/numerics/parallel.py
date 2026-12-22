"""Thread count and a shared thread pool for row-parallel NumPy work.

NumPy's FFT and ufuncs release the GIL, so independent row blocks of one array
can be computed by threads. Every result row is computed by the same code as
in a single thread, so results are bit-equal whatever the thread count (unlike
``scipy.fft`` with ``workers``, whose pocketfft build differs from NumPy's by
an ulp).

The thread count is, in order: :func:`set_num_threads`, ``$PYPROTEUS_NUM_THREADS``,
``$OMP_NUM_THREADS`` (set by the job runner for each worker), the CPUs this
process may use.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

__all__ = ["cpu_count", "get_num_threads", "row_blocks", "set_num_threads", "thread_map"]

T = TypeVar("T")

_THREADS: int | None = None
_POOL: ThreadPoolExecutor | None = None
_POOL_SIZE = 0
_LOCK = threading.Lock()
_LOCAL = threading.local()  # set inside pool threads: no nested pools


def cpu_count() -> int:
    """CPUs this process may run on (affinity mask where the OS has one)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        return os.cpu_count() or 1


def _env_int(name: str) -> int | None:
    v = os.environ.get(name, "").strip()
    try:
        n = int(v)
    except ValueError:
        return None
    return n if n > 0 else None


def get_num_threads() -> int:
    """Threads for row-parallel work (at least 1)."""
    if _THREADS is not None:
        return _THREADS
    return _env_int("PYPROTEUS_NUM_THREADS") or _env_int("OMP_NUM_THREADS") or cpu_count()


def set_num_threads(n: int | None) -> None:
    """Fix the thread count (``None``: back to the environment / CPU count)."""
    global _THREADS
    if n is not None and int(n) < 1:
        raise ValueError("thread count must be at least 1")
    _THREADS = None if n is None else int(n)


def _pool(n: int) -> ThreadPoolExecutor:
    global _POOL, _POOL_SIZE
    with _LOCK:
        if _POOL is None or n > _POOL_SIZE:
            # the smaller pool is not shut down: another thread may be about to use it; its
            # threads end when it is collected
            _POOL = ThreadPoolExecutor(max_workers=n, thread_name_prefix="pyproteus")
            _POOL_SIZE = n
        return _POOL


def _forget_pool() -> None:
    """In a forked child: the parent's pool has no threads here and its lock may be held."""
    global _POOL, _POOL_SIZE, _LOCK
    _POOL, _POOL_SIZE, _LOCK = None, 0, threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_pool)


def _run(fn: Callable[[Any], T], item: Any) -> T:
    _LOCAL.inside = True
    try:
        return fn(item)
    finally:
        _LOCAL.inside = False


def thread_map(fn: Callable[[Any], T], items: Iterable[Any], threads: int | None = None) -> list[T]:
    """``[fn(x) for x in items]`` on up to ``threads`` threads (default :func:`get_num_threads`).

    Serial when one thread is asked for, for a single item, or when called from a pool thread.
    The first exception raised by ``fn`` is re-raised.
    """
    items = list(items)
    n = min(threads or get_num_threads(), len(items))
    if n <= 1 or getattr(_LOCAL, "inside", False):
        return [fn(x) for x in items]
    return list(_pool(n).map(lambda x: _run(fn, x), items))


def row_blocks(n_rows: int, threads: int | None = None, min_rows: int = 1) -> list[slice]:
    """``n_rows`` split into at most ``threads`` contiguous blocks of at least ``min_rows`` rows."""
    if n_rows <= 0:
        return []
    t = max(1, min(threads or get_num_threads(), n_rows // max(1, min_rows)))
    size = -(-n_rows // t)
    return [slice(i, min(i + size, n_rows)) for i in range(0, n_rows, size)]
