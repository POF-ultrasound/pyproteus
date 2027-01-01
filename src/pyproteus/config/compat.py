"""The ``compat`` switch (D-41): MATLAB-parity behaviour or the native Python one.

``compat = "matlab"`` (the 1.0 default) keeps every result-changing choice that
pyproteus ported from MATLAB PROTEUS v1.1.0 so that runs match the MATLAB
oracle; it is bit-identical to pyproteus before the switch existed.
``compat = "native"`` selects the native alternative of each parity-only
choice (a quirk fix, a more precise or cheaper method). Every such choice is
listed in :data:`OPTIONS` and in the inventory (``docs/QUIRKS.md``,
``docs/PARITY.md``, tag "drop in 1.1"): in 1.1 "native" becomes the only path.

Where the value comes from, first match wins:

1. an option passed explicitly to a function (``pml_rounding="floor"``,
   ``interpolation="linear"``, ...): explicit settings always win;
2. ``compat=`` passed to an entry point, or ``Settings.compat`` of the
   settings it runs (``compat = "native"`` at the top of a TOML file,
   ``pyproteus run --compat native``);
3. the innermost :func:`compat_mode` block of the calling thread;
4. the process default, :func:`set_compat` (``"matlab"`` unless changed).

Options whose current default is already the native choice (``step_control``,
``self_sense``, the DAS ``proteus_compat`` flag) do not follow the switch: their
MATLAB modes stay available explicitly. The streamline integrator follows the
grid velocity (``cell_crossing`` on nearest, ``rk4_cfl`` on trilinear).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, get_args

__all__ = [
    "COMPAT_VALUES",
    "OPTIONS",
    "Compat",
    "check_compat",
    "compat_mode",
    "get_compat",
    "is_native",
    "resolve",
    "set_compat",
]

Compat = Literal["matlab", "native"]
COMPAT_VALUES: tuple[str, ...] = get_args(Compat)

#: Per-feature options that follow the switch: ``name -> (matlab value, native value)``.
#: ``True``/``False`` options are the "native behaviour on" flags of the quirk fixes.
OPTIONS: dict[str, tuple[Any, Any]] = {
    # acoustic grid: Q-90, D-19
    "pml_rounding": ("ceil", "floor"),
    # DAS sample interpolation: D-20
    "interpolation": ("nearest", "linear"),
    # random streams: MATLAB's twister stream or a NumPy Generator (PCG64)
    "rng": ("matlab", "numpy"),
    # get_probability_density inlet filter: Q-230
    "nonzero_velocity": ("x_component", "any"),
    # quirk fixes (False = MATLAB behaviour, True = native fix)
    "exact_tissue_names": (False, True),  # Q-30
    "strict_catalogue_keys": (False, True),  # Q-31
    "double_ir_scaling": (False, True),  # Q-32
    "segers_table_closed_ends": (False, True),  # Q-120
    "zero_based_time_to_peak": (False, True),  # Q-100 (index part)
    "das_abs_depth_angle": (False, True),  # Q-102
    "das_face_mask": (False, True),  # Q-102, Q-243
    "validate_pulse_amplitude": (False, True),  # Q-82
    "validate_size_distribution": (False, True),  # Q-84
    "staggered_source": (False, True),  # Q-150
    "local_self_sense_period": (False, True),  # Q-170
    # hybrid receive distances on the CPU: gridded (PROTEUS) or exact (D-31, B-313)
    "exact_cpu_receive": (False, True),
    # bubble solver: NumPy arrays or compiled with Numba, the same method (D-47)
    "bubble_engine": ("numpy", "numba"),
    # hybrid bubble echoes straight to the element surface, without transducer voxels (D-45);
    # SimulationParameters.DirectReceive sets it in either mode
    "direct_receive": (False, True),
    # PROTEUS-grid velocity: nearest voxel (+ cell_crossing) or trilinear (+ rk4_cfl), D-37, B-313
    "grid_velocity": ("nearest", "trilinear"),
}

_process_default: list[str] = ["matlab"]  # a list so tests and workers can swap it in place
_scoped: ContextVar[str | None] = ContextVar("pyproteus_compat", default=None)


def check_compat(value: Any) -> Compat:
    """``value`` as a valid compat mode (``"matlab"`` or ``"native"``), else ``ValueError``."""
    if value not in COMPAT_VALUES:
        raise ValueError(f"compat must be one of {COMPAT_VALUES}, got {value!r}")
    return value  # type: ignore[no-any-return]


def get_compat(compat: Compat | None = None) -> Compat:
    """The compat mode in effect: ``compat`` if given, else the scoped one, else the default."""
    if compat is not None:
        return check_compat(compat)
    scoped = _scoped.get()
    return check_compat(scoped if scoped is not None else _process_default[0])


def set_compat(compat: Compat) -> Compat:
    """Set the process-wide default (``"matlab"`` at import); returns the previous one."""
    previous = _process_default[0]
    _process_default[0] = check_compat(compat)
    return previous  # type: ignore[return-value]


@contextmanager
def compat_mode(compat: Compat | None) -> Iterator[Compat]:
    """Run a block in ``compat`` mode (``None``: keep the mode in effect).

    The mode is scoped to the calling thread and context (a :class:`ContextVar`);
    code that starts threads resolves its options before handing work to them.
    """
    if compat is None:
        yield get_compat()
        return
    token = _scoped.set(check_compat(compat))
    try:
        yield compat
    finally:
        _scoped.reset(token)


def resolve(option: str, value: Any = None, compat: Compat | None = None) -> Any:
    """Value of a per-feature ``option``: ``value`` if given, else its value for the mode.

    >>> resolve("pml_rounding")            # default mode "matlab"
    'ceil'
    >>> resolve("pml_rounding", compat="native")
    'floor'
    >>> resolve("pml_rounding", "ceil", compat="native")   # explicit wins
    'ceil'
    """
    if value is not None:
        return value
    try:
        matlab, native = OPTIONS[option]
    except KeyError:
        raise KeyError(f"unknown compat option {option!r}") from None
    return native if get_compat(compat) == "native" else matlab


def is_native(option: str, compat: Compat | None = None) -> bool:
    """Whether the native behaviour of a quirk-fix ``option`` is on in the mode in effect."""
    return bool(resolve(option, None, compat))
