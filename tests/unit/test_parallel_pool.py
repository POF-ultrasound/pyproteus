"""The shared thread pool after a fork and when several threads ask for different sizes."""

from __future__ import annotations

import multiprocessing as mp
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest

from pyproteus.numerics.parallel import thread_map


def _child(queue) -> None:
    queue.put(thread_map(lambda x: x + 1, range(8), 2))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this system")
def test_pool_works_in_a_forked_child() -> None:
    assert thread_map(lambda x: x, range(8), 2) == list(range(8))  # the parent has a pool
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads
        child = ctx.Process(target=_child, args=(queue,))
        child.start()
    try:
        assert queue.get(timeout=20) == list(range(1, 9))
    finally:
        child.kill()
        child.join()


def test_pool_growing_while_in_use() -> None:
    def user(k: int) -> bool:
        n = 2 + k % 9
        return thread_map(lambda x: x, range(20), n) == list(range(20))

    with ThreadPoolExecutor(8) as users:
        assert all(users.map(user, range(400)))
