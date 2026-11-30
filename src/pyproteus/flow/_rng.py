"""Random-number seam for the flow module.

PROTEUS draws with MATLAB's global ``rand``/``randi``. The flow functions take
an ``rng`` that is either a NumPy :class:`~numpy.random.Generator` (the default,
a fresh ``default_rng()``) or a :class:`pyproteus.numerics.MatlabRNG`. The
latter reproduces MATLAB's ``rng(seed,'twister')`` stream, so with the same
seed and the same call order a function returns what PROTEUS returns (oracle
tests); the former is the normal choice for runs (D-13: statistical parity).
"""

from __future__ import annotations

import numpy as np

from pyproteus.numerics import MatlabRNG

Rng = np.random.Generator | MatlabRNG


def as_rng(rng: Rng | int | None) -> Rng:
    """``None`` → fresh Generator, ``int`` → seeded Generator, else unchanged."""
    if rng is None or isinstance(rng, int | np.integer):
        return np.random.default_rng(rng)
    return rng


def uniform(rng: Rng, n: int, m: int) -> np.ndarray:
    """Uniform doubles in (0, 1) of shape (n, m); MATLAB ``rand(n, m)``."""
    if isinstance(rng, MatlabRNG):
        return rng.rand(n, m)
    return rng.random((n, m))


def randint(rng: Rng, high: int, n: int, m: int) -> np.ndarray:
    """0-based uniform integers in [0, high) of shape (n, m); MATLAB ``randi(high, n, m) - 1``."""
    if isinstance(rng, MatlabRNG):
        return rng.randi(high, n, m).astype(np.intp) - 1
    return rng.integers(0, high, size=(n, m))
