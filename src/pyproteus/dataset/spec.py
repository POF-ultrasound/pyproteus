"""Sweep spec: settings axes, sampling and seeds (``docs/dev/dataset-sweep.md``).

A :class:`SweepSpec` turns base settings and axes over settings fields (MATLAB names,
``"Group.Field[.Sub]"``) into settings points (:meth:`SweepSpec.points`) and samples
(:meth:`SweepSpec.samples`). Every random draw and seed comes from
``numpy.random.SeedSequence(seed, spawn_key=...)`` keyed by the grid combination's values,
the draw number, the axis name and the realisation, so a sample does not depend on the
number of samples, the order of the grid values or the order in which samples run.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from pyproteus.config.models import MatStruct, Settings

__all__ = [
    "Axis",
    "Point",
    "Sample",
    "SweepSpec",
    "apply_overrides",
    "load_spec",
]

#: Distributions of a ``[random]`` axis.
DISTRIBUTIONS = ("uniform", "loguniform", "int_uniform", "choice", "normal")

_RANDOM_KEY, _MEDIUM_KEY, _GT_KEY = 0, 1, 2
#: ``pyproteus.jobs.run`` defaults that differ for sweeps (D-41: datasets use the fast paths).
RUN_DEFAULTS: dict[str, Any] = {"compat": "native"}
#: Version of the rules that turn overrides into settings (2: computed settings follow, B-337).
_SETTINGS_RULES = 2
#: fields the sweep sets itself (not sweepable)
_SWEEP_SET_FIELDS = ("Acquisition.NumberOfFrames", "Acquisition.StartFrame", "Acquisition.EndFrame")


def _uint32(seed: int, *key: int) -> int:
    """First 32-bit word of ``SeedSequence(seed, spawn_key=key)``."""
    return int(np.random.SeedSequence(seed, spawn_key=key).generate_state(1, np.uint32)[0])


def _uint64(seed: int, *key: int) -> int:
    """First 64 bits of ``SeedSequence(seed, spawn_key=key)`` (ground-truth seeds: no
    birthday collisions at dataset sizes)."""
    return int(np.random.SeedSequence(seed, spawn_key=key).generate_state(1, np.uint64)[0])


def _words(obj: Any) -> tuple[int, ...]:
    """Four 32-bit words of the SHA-256 of ``obj`` as canonical JSON: a seed key that
    depends on values (a grid combination, a field name), not on positions."""
    digest = hashlib.sha256(json.dumps(_jsonable(obj), sort_keys=True).encode()).digest()
    return tuple(int.from_bytes(digest[4 * i : 4 * i + 4], "little") for i in range(4))


@dataclass(frozen=True)
class Axis:
    """One swept settings field.

    ``kind="grid"``: ``values`` are taken in order. ``kind="random"``: ``dist`` is one of
    :data:`DISTRIBUTIONS` and ``values`` its parameters (``uniform``/``loguniform``/
    ``int_uniform``: ``[low, high]``, inclusive for ``int_uniform``; ``normal``: ``[mean,
    std]``; ``choice``: the options).
    """

    field: str
    kind: str
    values: tuple[Any, ...]
    dist: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("grid", "random"):
            raise ValueError(f"axis kind must be 'grid' or 'random', got {self.kind!r}")
        if not self.values:
            raise ValueError(f"axis {self.field!r} has no values")
        if self.kind == "random":
            if self.dist not in DISTRIBUTIONS:
                raise ValueError(
                    f"axis {self.field!r}: distribution must be one of {DISTRIBUTIONS}, "
                    f"got {self.dist!r}"
                )
            if self.dist != "choice" and len(self.values) != 2:
                raise ValueError(f"axis {self.field!r}: {self.dist} takes [a, b]")
            if self.dist == "loguniform" and min(self.values) <= 0:
                raise ValueError(f"axis {self.field!r}: loguniform bounds must be positive")
            if self.dist in ("uniform", "loguniform", "int_uniform") and (
                self.values[1] < self.values[0]
            ):
                raise ValueError(f"axis {self.field!r}: high < low")

    def draw(self, rng: np.random.Generator) -> Any:
        a = self.values
        if self.dist == "uniform":
            return float(rng.uniform(a[0], a[1]))
        if self.dist == "loguniform":
            return float(math.exp(rng.uniform(math.log(a[0]), math.log(a[1]))))
        if self.dist == "int_uniform":
            return int(rng.integers(int(a[0]), int(a[1]), endpoint=True))
        if self.dist == "normal":
            return float(rng.normal(a[0], a[1]))
        return copy.deepcopy(a[int(rng.integers(len(a)))])  # choice

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"field": self.field, "kind": self.kind, "values": list(self.values)}
        if self.dist is not None:
            d["dist"] = self.dist
        return d


@dataclass(frozen=True)
class Point:
    """One settings point: ``overrides`` (field → value) applied to the base settings.

    ``grid_index``/``draw``: its grid combination and random draw. Its random values and
    seeds depend on the combination's *values*, the draw number and the axis names, not
    on ``index`` or the size of the sweep.
    """

    index: int
    overrides: dict[str, Any]
    medium_seed: int
    grid_index: int = 0
    draw: int = 0


@dataclass(frozen=True)
class Sample:
    """One ground-truth realisation of a point: frames ``frames`` of the point's run folder."""

    index: int
    point: int
    realization: int
    frames: tuple[int, ...]
    ground_truth_seed: int


# ------------------------------------------------------------------------ overrides


def _resolve_field(settings: Settings, path: str) -> tuple[Any, str]:
    """``(parent struct, leaf name)`` of ``"Group.Field[.Sub]"``; the field must exist."""
    parts = path.split(".")
    if len(parts) < 2 or not all(parts):
        raise ValueError(f"field {path!r}: expected 'Group.Field' (MATLAB names)")
    group, *rest = parts
    if group not in Settings.GROUPS:
        raise ValueError(f"field {path!r}: unknown settings group {group!r}")
    obj: Any = getattr(settings, group)
    if obj is None:
        raise ValueError(f"field {path!r}: the base settings have no {group} group")
    for i, name in enumerate(rest[:-1]):
        sub = getattr(obj, name, None) if isinstance(obj, MatStruct) else None
        if not isinstance(sub, MatStruct):
            where = ".".join(parts[: i + 2])
            raise ValueError(f"field {path!r}: {where} is not a settings struct")
        obj = sub
    leaf = rest[-1]
    if not (isinstance(obj, MatStruct) and (obj.isfield(leaf) or leaf in type(obj).model_fields)):
        raise ValueError(
            f"field {path!r}: no field {leaf!r} in {'.'.join(parts[:-1])} "
            "(MATLAB field names, case-sensitive)"
        )
    return obj, leaf


def _value(v: Any) -> Any:
    """A TOML/JSON value as the settings readers take it (flat numeric lists → row vectors)."""
    from pyproteus.config.json_io import tree_from_jsonable
    from pyproteus.config.toml_io import _friendly

    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, int) and not isinstance(v, bool):
        v = float(v)  # MATLAB doubles
    return tree_from_jsonable(_friendly(v))


def check_fields(settings: Settings, fields: Sequence[str]) -> None:
    """Raise ``ValueError`` if a field name does not exist in ``settings``."""
    for f in fields:
        _resolve_field(settings, f)


#: Settings that a run reads only through what is computed from them (or, for a name,
#: through the values it stands for): ``field -> (struct, fields)``; ``None``: all others.
_ACTS_THROUGH: dict[str, tuple[str, tuple[str, ...] | None]] = {
    **{
        f"Transmit.{f}": ("Transmit", ("PressureSignal",))
        for f in (
            "Type", "NumberOfCycles", "Envelope", "AcousticPressure", "VoltageAmplitude",
            "MechanicalIndex",
        )
    },
    **{
        f"Transducer.{f}": ("Transducer", ("TransmitImpulseResponse", "ReceiveImpulseResponse"))
        for f in ("BandwidthLow", "BandwidthHigh")
    },
    **{
        f"Microbubble.{f}": ("Microbubble.Distribution", ("Radii", "Probabilities"))
        for f in ("Type", "Distribution.MeanRadius", "Distribution.PDI")
    },
    "Transducer.Type": ("Transducer", None),
    "Medium.Tissue": ("Medium", None),
    "Medium.Vessel.Tissue": ("Medium.Vessel", None),
    "Microbubble.Gas.Type": ("Microbubble.Gas", None),
}  # fmt: skip


def _unread(settings: Settings, path: str) -> str | None:
    """Why no run of ``settings`` reads the field ``path`` (``None``: it is read)."""
    shell, tx = _get(settings, "Microbubble.Shell"), settings.Transmit
    model = getattr(shell, "Model", None)
    no_delays = tx is not None and tx.DelayType == "No delays"
    table = "it is only used with Shell.Model = 'Segers' or 'Custom'"
    if path.startswith(("Geometry.Visualization.", "Microbubble.Shell.FitFile")):
        return "it is not simulated"
    reasons = {
        "Transducer.CenterFrequency": (True, "the pulse has Transmit.CenterFrequency"),
        "Transducer.calibrated": (True, "it is not simulated"),
        "Transmit.SignalsDefined": (True, "it is not simulated"),
        "Acquisition.Folder": (True, "the sweep names its folders"),
        "Acquisition.Precompute": (True, "it is not simulated"),
        "Acquisition.ParallelTracking": (True, "it is not simulated"),
        "Transducer.Radius": (
            _get(settings, "Transducer.Configuration") != "Curved",
            "it is only used with a curved array",
        ),
        "Microbubble.Shell.Elasticity": (
            model != "Marmottant", "it is only used with Shell.Model = 'Marmottant'",
        ),
        "Microbubble.Shell.NormalizedArea": (model not in ("Segers", "Custom"), table),
        "Microbubble.Shell.SurfaceTension": (model not in ("Segers", "Custom"), table),
        "Microbubble.Shell.Viscosity": (
            not _get(settings, "Microbubble.Advanced"),
            "it is only used with Microbubble.Advanced = true",
        ),
        "Transmit.LateralFocus": (no_delays, "Transmit.DelayType is 'No delays'"),
        "Transmit.Angle": (no_delays, "Transmit.DelayType is 'No delays'"),
    }  # fmt: skip
    unused, why = reasons.get(path, (False, ""))
    return why if unused else None


def _get(settings: Settings, path: str) -> Any:
    obj: Any = settings
    for name in path.split("."):
        obj = getattr(obj, name, None)
    return obj


def _equal(a: Any, b: Any, same: Callable[[Any, Any], bool]) -> bool:
    if isinstance(a, MatStruct):
        a = a.to_tree()
    if isinstance(b, MatStruct):
        b = b.to_tree()
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return all(k in b and _equal(v, b[k], same) for k, v in a.items())
    if a is None or b is None:
        return a is b
    try:
        return same(a, b)
    except (TypeError, ValueError):  # not numbers: cells, struct arrays
        return bool(np.array_equal(np.asarray(a, dtype=object), np.asarray(b, dtype=object)))


def _exact(a: Any, b: Any) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool(np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))


def _set_all(settings: Settings, overrides: Mapping[str, Any]) -> None:
    for path, value in overrides.items():
        parent, leaf = _resolve_field(settings, path)
        value = _value(value)
        if isinstance(value, Mapping) or isinstance(getattr(parent, leaf, None), MatStruct):
            raise ValueError(f"{path!r} is a group of fields: name the fields themselves")
        setattr(parent, leaf, value)


def _recompute(settings: Settings, overrides: Mapping[str, Any]) -> Settings:
    """``settings`` with ``overrides`` set and everything computed from them redone."""
    from pyproteus.config import refresh_settings, update_derived_settings
    from pyproteus.config.consistency import _same

    s = settings.model_copy(deep=True)
    _set_all(s, overrides)
    wanted = {path: copy.deepcopy(_get(s, path)) for path in overrides}
    try:
        s = refresh_settings(s)
        # A new name replaces the values left over from the old one; a value that was overridden
        # together with the name is the user's own, even if it is the old name's.
        _set_all(s, overrides)
        s = update_derived_settings(refresh_settings(s))
    except TypeError as exc:  # an empty field, e.g. a manual domain without its limits
        raise ValueError(
            f"{', '.join(overrides)}: the settings are incomplete ({exc}). A mode that takes your "
            "own values needs them all: Domain.Manual its six limits, IndependentVariable = "
            "'Sampling rate' SamplingRate"
        ) from exc

    def kept(path: str, v: Any) -> bool:
        got = _get(s, path)
        own = str(s.Transmit and s.Transmit.Type).startswith("Custom")
        if own and path in ("Transmit.PressureSignal", "Transmit.VoltageSignal"):
            # the user's pulse shape: AcousticPressure/VoltageAmplitude set its amplitude
            v, got = (np.asarray(x) / (np.max(np.abs(x)) or 1.0) for x in (v, got))
        return _equal(v, got, _same)

    lost = [path for path, v in wanted.items() if not kept(path, v)]
    if lost:
        raise ValueError(
            f"{', '.join(lost)}: computed from other settings, which give another value; "
            "override those instead, or choose the type that takes your own data (Custom, "
            "Load ...). A manual Domain grows to hold the probe and the focus"
        )
    return s


def _as_given(settings: Settings, overrides: Mapping[str, Any]) -> Settings:
    """``settings`` with ``overrides`` set, nothing recomputed; contradictions raise."""
    from pyproteus.config import complete_settings

    s = settings.model_copy(deep=True)
    _set_all(s, overrides)
    return complete_settings(s)


def _check_effect(
    base: Settings,
    overrides: Mapping[str, Any],
    result: Settings,
    apply: Callable[[Settings, Mapping[str, Any]], Settings],
) -> None:
    """Refuse an override that the simulation does not see (its record would be wrong)."""
    for path, value in overrides.items():
        why = _unread(result, path)
        if why:
            raise ValueError(f"overriding {path} changes nothing in the simulation: {why}")
        if path not in _ACTS_THROUGH or str(value).startswith("Custom"):
            continue
        # what would another value give? For a number, a slightly different one (so a value
        # equal to the base's is checked too); for a name, the base's
        without = {k: v for k, v in overrides.items() if k != path}
        if isinstance(value, int | float | np.number):
            without[path] = 1.1 * float(value) or 1.0
        elif _equal(_get(base, path), _get(result, path), _exact):
            continue
        try:
            other = apply(base, without)
        except ValueError:  # the other overrides depend on this one, so it matters
            continue
        struct, fields = _ACTS_THROUGH[path]
        a, b = _get(result, struct).to_tree(), _get(other, struct).to_tree()
        names = set(fields) if fields is not None else (set(a) | set(b)) - {path.split(".")[-1]}
        if all(_equal(a.get(f), b.get(f), _exact) for f in names):
            raise ValueError(
                f"overriding {path} = {value!r} changes nothing in the simulation: the type or "
                "mode of the base settings does not use it, or the base gives its own values "
                f"for what it stands for ({struct})"
            )


def apply_overrides(
    settings: Settings, overrides: Mapping[str, Any], *, derive: bool = True
) -> Settings:
    """A copy of ``settings`` with ``overrides`` set (MATLAB field names) and followed through.

    What a run reads is recomputed from the new values: pulse, impulse response, probe,
    tissue and gas values, bubble size table, speed-of-sound limits
    (:func:`~pyproteus.config.refresh_settings`), then domain, sampling rate, grid size and
    delays (:func:`~pyproteus.config.update_derived_settings`). The order of ``overrides``
    does not matter. The user's own data (``Custom`` types, ``Load ...``) is kept.

    Raises ``ValueError`` instead of recording a value that is not simulated:

    * ``settings`` contradict themselves (:class:`~pyproteus.config.StaleSettingsError`);
    * an override of a computed field contradicts what its inputs give;
    * an override changes nothing (e.g. ``MeanRadius`` with ``Microbubble.Type =
      "SonoVue"``), or names a group of fields instead of a field.

    ``derive=False``: recompute nothing. The settings must be complete and every computed
    field that an override touches must be overridden with it; a contradiction raises.
    """
    from pyproteus.config import complete_settings

    complete_settings(settings, derived=not derive)  # refresh must not hide a stale base
    apply = _recompute if derive else _as_given
    s = apply(settings, overrides)
    _check_effect(settings, overrides, s, apply)
    return s


# ------------------------------------------------------------------------ spec


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    return v


@dataclass
class SweepSpec:
    """A sweep over settings fields (see ``docs/dev/dataset-sweep.md``).

    ``base``: :class:`~pyproteus.config.models.Settings` (or a ``.toml``/``.json`` path).
    ``grid``/``random``: :class:`Axis` lists (or ``{field: values}`` /
    ``{field: {dist: params}}`` mappings). Points: the grid's Cartesian product (file
    order, last axis fastest) times ``random_samples`` random draws. ``realizations``
    ground-truth draws per point share the point's run folder (one k-Wave transmit run per
    pulse); each is ``frames_per_sample`` frames. ``medium_seed``: ``"per_point"`` or a
    fixed integer. ``ground_truth``: ``{"flow": [...], ...}``, ``{"geometry": True, ...}``,
    ``{"file": path}`` or a callable ``(settings, seed) -> GroundTruth``.
    ``run``: keyword arguments of :func:`pyproteus.jobs.run` (``compat`` defaults to
    ``"native"``). ``outputs``: ``{"beamform": bool, "beamformer": "das" |
    "das_general"}``.
    """

    base: Settings | str | PathLike[str]
    grid: Any = field(default_factory=list)
    random: Any = field(default_factory=list)
    seed: int = 0
    random_samples: int = 1
    realizations: int = 1
    frames_per_sample: int = 1
    medium_seed: int | str = "per_point"
    derive: bool = True
    ground_truth: Any = None
    run: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    root: Path | None = None  # folder relative paths are resolved against (the spec file's)

    def __post_init__(self) -> None:
        self.grid = _axes(self.grid, "grid")
        self.random = _axes(self.random, "random")
        names = [a.field for a in self.grid + self.random]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"fields swept twice: {sorted(dup)}")
        nested = sorted({a for a in names for b in names if b.startswith(a + ".")})
        if nested:
            raise ValueError(f"fields swept together with their sub-fields: {nested}")
        if isinstance(self.ground_truth, Mapping) and self.ground_truth.get("file"):
            sizes = [n for n in names if n.startswith(("Microbubble.Type", "Microbubble.Distrib"))]
            if sizes:
                raise ValueError(f"{sizes}: the bubble sizes come from the ground-truth file")
        fixed = sorted(set(names) & set(_SWEEP_SET_FIELDS))
        if fixed:
            raise ValueError(
                f"{fixed} are set by the sweep (frames_per_sample × realizations); "
                "sweep frames_per_sample instead"
            )
        for name in ("random_samples", "realizations", "frames_per_sample"):
            v = getattr(self, name)
            if int(v) != v or v < 1:
                raise ValueError(f"{name} must be a positive integer, got {v!r}")
            setattr(self, name, int(v))
        if not self.random and self.random_samples != 1:
            raise ValueError("random_samples needs [random] axes")
        if int(self.seed) != self.seed or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = int(self.seed)
        if self.medium_seed != "per_point" and (
            isinstance(self.medium_seed, bool)
            or not isinstance(self.medium_seed, int | np.integer)
            or not 0 <= int(self.medium_seed) < 2**32
        ):
            raise ValueError("medium_seed must be 'per_point' or an integer in [0, 2**32)")
        if self.root is not None:
            self.root = Path(self.root)
        unknown = set(self.outputs) - {"beamform", "beamformer"}
        if unknown:
            raise ValueError(f"unknown [outputs] keys {sorted(unknown)}")
        if self.outputs.get("beamformer", "das") not in ("das", "das_general"):
            raise ValueError("outputs.beamformer must be 'das' or 'das_general'")

    # ------------------------------------------------------------------ base

    def path(self, p: str | PathLike[str]) -> Path:
        """``p`` resolved against :attr:`root` when relative."""
        p = Path(p).expanduser()
        return p if p.is_absolute() or self.root is None else self.root / p

    def base_settings(self) -> Settings:
        if isinstance(self.base, Settings):
            return self.base.model_copy(deep=True)
        path = self.path(self.base)
        from pyproteus.config import load_settings_json, load_settings_toml

        ext = path.suffix.lower()
        if ext == ".toml":
            return load_settings_toml(path)
        if ext == ".json":
            return load_settings_json(path)
        raise ValueError(f"base settings must be .toml or .json, got {path.name}")

    # ------------------------------------------------------------------ sampling

    @property
    def n_grid(self) -> int:
        return math.prod(len(a.values) for a in self.grid)

    @property
    def n_points(self) -> int:
        return self.n_grid * self.random_samples

    @property
    def n_samples(self) -> int:
        return self.n_points * self.realizations

    def point(self, p: int) -> Point:
        """Point ``p`` (0-based): grid combination ``p // random_samples``, draw
        ``p % random_samples``."""
        if not 0 <= p < self.n_points:
            raise IndexError(f"point {p} outside 0..{self.n_points - 1}")
        g, j = divmod(p, self.random_samples)
        overrides: dict[str, Any] = {}
        if self.grid:
            combo = _unravel(g, [len(a.values) for a in self.grid])
            for a, k in zip(self.grid, combo, strict=True):
                overrides[a.field] = copy.deepcopy(a.values[k])
        gk = _words(overrides)  # the grid combination's values
        if self.random:
            for a in self.random:  # one stream per axis: adding an axis keeps the others
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        self.seed, spawn_key=(_RANDOM_KEY, *gk, j, *_words(a.field))
                    )
                )
                overrides[a.field] = a.draw(rng)
            # report in spec order
            order = [a.field for a in self.grid + self.random]
            overrides = {k: overrides[k] for k in order}
        medium = (
            _uint32(self.seed, _MEDIUM_KEY, *gk, j)
            if self.medium_seed == "per_point"
            else int(self.medium_seed)
        )
        return Point(p, overrides, medium, g, j)

    def points(self) -> list[Point]:
        return [self.point(p) for p in range(self.n_points)]

    def samples_of(self, point: int) -> list[Sample]:
        F = self.frames_per_sample
        pt = self.point(point)
        gk = _words({a.field: pt.overrides[a.field] for a in self.grid})
        return [
            Sample(
                index=point * self.realizations + r,
                point=point,
                realization=r,
                frames=tuple(range(r * F + 1, (r + 1) * F + 1)),
                ground_truth_seed=_uint64(self.seed, _GT_KEY, *gk, pt.draw, r),
            )
            for r in range(self.realizations)
        ]

    def samples(self) -> list[Sample]:
        return [s for p in range(self.n_points) for s in self.samples_of(p)]

    def point_settings(self, point: Point | int, *, frames: int | None = None) -> Settings:
        """Settings of a point; ``Acquisition.NumberOfFrames`` set to ``frames`` (default
        ``frames_per_sample``) and ``compat`` to the run's (it changes computed values)."""
        pt = self.point(point) if isinstance(point, int) else point
        base = self.base_settings()
        base.compat = {**RUN_DEFAULTS, **self.run}["compat"] or base.compat
        s = apply_overrides(base, pt.overrides, derive=self.derive)
        s.Acquisition.NumberOfFrames = float(frames or self.frames_per_sample)
        for name in ("StartFrame", "EndFrame"):
            if s.Acquisition.isfield(name):
                s.Acquisition.rmfield(name)
        return s

    def validate(self) -> None:
        """Check the field names against the base settings, and build point 0 and the points
        that take each other grid value once: a refused value stops the sweep here."""
        base = self.base_settings()
        check_fields(base, [a.field for a in self.grid + self.random])
        if base.Acquisition is None:
            raise ValueError("the base settings have no Acquisition group")
        points, step = [0], self.n_points
        for a in self.grid:
            step //= len(a.values)
            points += [k * step for k in range(1, len(a.values))]
        for p in points:
            self.point_settings(p)

    # ------------------------------------------------------------------ identity

    def to_json(self) -> dict[str, Any]:
        """JSON-able description (the ground-truth callable by its qualified name)."""
        gt = self.ground_truth
        if callable(gt):
            gt = {"callable": f"{getattr(gt, '__module__', '?')}.{getattr(gt, '__qualname__', gt)}"}
        base = self.base
        if isinstance(base, Settings):
            from pyproteus.io.frames import _canonical_settings

            base = {
                "settings_sha256": hashlib.sha256(_canonical_settings(base).encode()).hexdigest()
            }
        return _jsonable(
            {
                "base": base,
                "grid": [a.to_json() for a in self.grid],
                "random": [a.to_json() for a in self.random],
                "seed": self.seed,
                "random_samples": self.random_samples,
                "realizations": self.realizations,
                "frames_per_sample": self.frames_per_sample,
                "medium_seed": self.medium_seed,
                "derive": self.derive,
                "ground_truth": gt,
                "run": self.run,
                "outputs": self.outputs,
            }
        )

    def _ground_truth_files(self) -> dict[str, int | None]:
        """Sizes of the files a ``[ground_truth]`` table names (a cheap content check: a
        replaced flow file changes the spec's identity)."""
        gt = self.ground_truth
        if not isinstance(gt, Mapping):
            return {}
        names: list[Any] = []
        for key in ("flow", "file"):
            v = gt.get(key)
            if v:
                names += [v] if isinstance(v, str | PathLike) else list(v)
        out: dict[str, int | None] = {}
        for n in names:
            p = self.path(n)
            if p.is_dir():
                out[str(n)] = sum(f.stat().st_size for f in sorted(p.rglob("*")) if f.is_file())
            else:
                out[str(n)] = p.stat().st_size if p.is_file() else None
        return out

    def hash(self) -> str:
        """SHA-256 of what the samples depend on (spec and base settings content)."""
        from pyproteus.io.frames import _canonical_settings

        doc = self.to_json()
        doc["base_settings"] = _canonical_settings(self.base_settings())
        doc["settings_rules"] = _SETTINGS_RULES
        doc["ground_truth_files"] = self._ground_truth_files()
        # run-control options do not change samples
        doc["run"] = {
            k: v
            for k, v in doc["run"].items()
            if k not in ("workers", "devices", "threads_per_worker", "verbose", "binary_path")
        }
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def _unravel(i: int, shape: Sequence[int]) -> list[int]:
    """Row-major (last axis fastest) multi-index of ``i``."""
    out = []
    for n in reversed(shape):
        i, k = divmod(i, n)
        out.append(k)
    return out[::-1]


def _axes(value: Any, kind: str) -> list[Axis]:
    if isinstance(value, Mapping):
        items = list(value.items())
    else:
        items = []
        for a in value or []:
            if isinstance(a, Axis):
                if a.kind != kind:
                    raise ValueError(f"axis {a.field!r} is a {a.kind} axis, listed under {kind}")
                items.append(a)
            else:
                raise TypeError(f"{kind} axes: expected Axis objects or a mapping, got {a!r}")
        return items
    out = []
    for name, v in items:
        if kind == "grid":
            if isinstance(v, Mapping) and "linspace" in v:
                lo, hi, n = v["linspace"]
                v = [float(x) for x in np.linspace(lo, hi, int(n))]
            if not isinstance(v, list | tuple):
                raise ValueError(f"grid axis {name!r}: expected a list of values")
            out.append(Axis(str(name), "grid", tuple(v)))
        else:
            if not (isinstance(v, Mapping) and len(v) == 1):
                raise ValueError(
                    f"random axis {name!r}: expected {{dist = [params]}} with dist one of "
                    f"{DISTRIBUTIONS}"
                )
            ((dist, params),) = v.items()
            if not isinstance(params, list | tuple):
                raise ValueError(f"random axis {name!r}: parameters must be a list")
            out.append(Axis(str(name), "random", tuple(params), dist=str(dist)))
    return out


_SWEEP_KEYS = {
    "base", "seed", "random_samples", "realizations", "frames_per_sample", "medium_seed",
    "derive",
}  # fmt: skip


def spec_from_dict(doc: Mapping[str, Any], *, root: str | PathLike[str] | None = None) -> SweepSpec:
    """A :class:`SweepSpec` from the TOML document layout (``[sweep]``, ``[grid]``, ...)."""
    doc = dict(doc)
    unknown = set(doc) - {"sweep", "grid", "random", "ground_truth", "run", "outputs"}
    if unknown:
        raise ValueError(f"unknown spec tables {sorted(unknown)}")
    sweep = dict(doc.get("sweep", {}))
    bad = set(sweep) - _SWEEP_KEYS
    if bad:
        raise ValueError(f"unknown [sweep] keys {sorted(bad)}")
    if "base" not in sweep:
        raise ValueError("[sweep] needs base = <settings file>")
    return SweepSpec(
        grid=doc.get("grid", {}),
        random=doc.get("random", {}),
        ground_truth=doc.get("ground_truth"),
        run=dict(doc.get("run", {})),
        outputs=dict(doc.get("outputs", {})),
        root=Path(root) if root is not None else None,
        **sweep,
    )


def load_spec(path: str | PathLike[str]) -> SweepSpec:
    """Read a sweep spec (TOML); relative paths in it are relative to the file."""
    p = Path(path)
    try:
        doc = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{p}: invalid TOML: {exc}") from exc
    return spec_from_dict(doc, root=p.resolve().parent)


GroundTruthFn = Callable[[Settings, int], Any]
