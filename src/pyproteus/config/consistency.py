"""Computed settings: fill in the absent ones, refuse the stale ones (B-337).

A settings file can hold both a value (``Transmit.AcousticPressure``) and what is
computed from it (``Transmit.PressureSignal``); the simulation reads only the second.
In MATLAB the GUI recomputes it whenever the value changes. Here:

* an **absent** computed field is computed (``pyproteus settings new`` leaves them out);
* a **present** one is kept bit for bit if it agrees with its inputs (:data:`RTOL`);
* a present one that **disagrees** raises :class:`StaleSettingsError`: either the input
  was edited or the field holds the user's own data, and only the user knows which.
  :func:`refresh_settings` recomputes; the ``Custom`` types keep the user's data.

Names (``Transducer.Type``, ``Medium.Tissue``, ``Gas.Type``) stand for a set of values.
Values given next to a name win (a P4-1 with 32 elements is fine), absent ones come from
the catalogue, and values that are those of *another* entry are stale.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from .compat import compat_mode
from .models import Gas, Medium, Settings, Transducer, Vessel

__all__ = [
    "StaleSettingsError",
    "UnusedSettingWarning",
    "complete_settings",
    "named_values",
    "refresh_settings",
    "strip_computed",
]

#: Relative tolerance (of the largest absolute value) between a stored and a recomputed field.
#: MATLAB files agree to about 1e-8 (impulse response, D-17).
RTOL = 1e-6

_DOMAIN = ("Xmin", "Xmax", "Ymin", "Ymax", "Zmin", "Zmax")
_PROBE = (
    "Configuration", "NumberOfElements", "Pitch", "ElementWidth", "ElementHeight",
    "ElevationFocus", "BandwidthLow", "BandwidthHigh", "CenterFrequency", "Radius",
)  # fmt: skip
_TISSUE = ("SpeedOfSound", "Density", "BonA", "AttenuationA", "AttenuationB")
_LIQUID = (
    "ThermalConductivity", "SpecificHeat", "DynamicViscosity", "SurfaceTension",
    "Temperature", "Pressure",
)  # fmt: skip
_GAS = ("ThermalConductivity", "Density", "MolarMass", "SpecificHeat", "HeatCapacityRatio")
#: ``Microbubble.Type`` values whose size table is computed (MicrobubblesGUI).
_POLYDISPERSE = ("SonoVue", "BR-14")


class StaleSettingsError(ValueError):
    """Computed settings that no longer match the settings they come from."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(
            "the settings contradict each other, so an edit would be ignored:\n  - "
            + "\n  - ".join(problems)
            + "\nRecompute them with `pyproteus settings refresh FILE` "
            "(Python: pyproteus.config.refresh_settings)."
        )


class UnusedSettingWarning(UserWarning):
    """A setting was changed that the chosen type does not use."""


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size != y.size:
        return False
    x, y = x.ravel(order="F"), y.ravel(order="F")
    finite = np.isfinite(x) & np.isfinite(y)
    if not np.array_equal(x[~finite], y[~finite], equal_nan=True):
        return False
    if not finite.any():
        return True
    scale = np.max(np.abs(y[finite]))
    return bool(np.max(np.abs(x[finite] - y[finite])) <= RTOL * scale)


class _Pass:
    """One pass over the settings: fills absent fields, collects the stale ones."""

    def __init__(self, *, refresh: bool) -> None:
        self.refresh = refresh
        self.changed = False
        self.problems: list[str] = []

    def put(self, obj: Any, name: str, value: Any) -> None:
        setattr(obj, name, value)
        self.changed = True

    def computed(self, obj: Any, path: str, expected: dict[str, Any], inputs: str) -> None:
        stale = []
        for name, value in expected.items():
            if value is None:
                continue
            stored = getattr(obj, name)
            if stored is None:
                self.put(obj, name, value)
            elif not _same(stored, value):
                if self.refresh:
                    self.put(obj, name, value)
                else:
                    stale.append(name)
        if stale:
            self.problems.append(f"{path}.{'/'.join(stale)} does not match {inputs}")

    def named(
        self,
        obj: Any,
        path: str,
        name: str,
        fields: tuple[str, ...],
        lookup: Callable[[str], Any],
        others: tuple[str, ...],
    ) -> None:
        present = sum(getattr(obj, f) is not None for f in fields)
        try:
            own = lookup(name)
        except ValueError:
            if present == len(fields):
                return  # a name of the user's own, with all its values
            raise

        def equals(ref: Any, f: str) -> bool:
            a, b = getattr(obj, f), getattr(ref, f)
            return a is not None and b is not None and _same(a, b)

        # fields that tell the two entries apart: how many are the other's, how many our own
        # (a zero is what people type to switch an effect off, not a trace of another entry)
        def evidence(ref: Any) -> tuple[int, int]:
            told = [f for f in fields if not _same(getattr(obj, f) or 0.0, 0.0)]
            is_ref, is_own = ([equals(r, f) for f in told] for r in (ref, own))
            pairs = list(zip(is_ref, is_own, strict=True))
            return sum(r and not o for r, o in pairs), sum(o and not r for r, o in pairs)

        refs = {o: lookup(o) for o in others if o != name}
        other = max(refs, key=lambda o: evidence(refs[o])[0], default=None)
        n_other, n_own = evidence(refs[other]) if other is not None else (0, 0)
        # with most fields absent, the few present were typed by the user, not left over
        stale = n_other >= 2 and n_other > n_own and 2 * present > len(fields)
        if stale and not self.refresh:
            self.problems.append(
                f"{path} is {name!r}, but the values below it are those of {other!r} "
                "(delete them to take the values of the new name)"
            )
        for f in fields:
            value = getattr(own, f)
            if value is None:
                continue
            # a value that is not the other entry's is the user's own: keep it
            left_over = stale and self.refresh and equals(refs[other], f) and not equals(own, f)
            if getattr(obj, f) is None or left_over:
                self.put(obj, f, value)


# --------------------------------------------------------------------- the groups


#: set together by a probe name, or by the user with ImpulseResponseType = 'Load file'
_RESPONSE = (
    "calibrated", "ImpulseResponseType", "TransmitImpulseResponse", "ReceiveImpulseResponse",
    "SamplingRate",
)  # fmt: skip


def _transducer(p: _Pass, T: Transducer) -> None:
    from pyproteus.transducer import estimate_impulse_response, get_transducer_properties
    from pyproteus.transducer.properties import _CATALOGUE

    if T.Type is None:
        return

    def lookup(name: str) -> Transducer:
        return get_transducer_properties(Transducer(Type=name))

    if not str(T.Type).startswith("Custom"):
        ref = lookup(T.Type)
        if ref.Configuration is not None:  # a known probe
            had_stale = len(p.problems)
            before = [getattr(T, f) for f in _PROBE]
            p.named(T, "Transducer.Type", T.Type, _PROBE, lookup, tuple(_CATALOGUE))
            if len(p.problems) > had_stale:
                return  # the impulse response follows from the same edit
            replaced = p.refresh and any(
                b is not None and b != getattr(T, f) for b, f in zip(before, _PROBE, strict=True)
            )
            loaded = T.ImpulseResponseType == "Load file"  # the user's own response
            for f in ref.present_fields():
                if loaded and f in _RESPONSE:
                    continue
                if f not in (*_PROBE, "Type") and (getattr(T, f, None) is None or replaced):
                    p.put(T, f, getattr(ref, f))
    if T.ImpulseResponseType == "Estimate" and None not in (T.BandwidthLow, T.BandwidthHigh):
        E = T if T.SamplingRate is not None else T.copy_struct()
        if E.SamplingRate is None:
            E.SamplingRate = 250e6  # reset_transducer
            p.put(T, "SamplingRate", 250e6)
        E = estimate_impulse_response(E)
        p.computed(
            T,
            "Transducer",
            {k: getattr(E, k) for k in ("TransmitImpulseResponse", "ReceiveImpulseResponse")},
            "BandwidthLow, BandwidthHigh, SamplingRate (to use your own response, set "
            "ImpulseResponseType = 'Load file')",
        )


def _medium(p: _Pass, M: Medium) -> None:
    from pyproteus import data
    from pyproteus.medium import (
        assign_liquid_properties,
        assign_medium_properties,
        compute_sound_speed_extrema,
    )

    names = data.load("tissue_properties.mat")["tissue_names"].reshape(-1, order="F")
    tissues = ("General tissue", *(str(n) for n in names))

    def tissue(name: str) -> Any:
        return assign_medium_properties(Medium(Tissue=name))

    def blood(name: str) -> Any:
        return assign_liquid_properties(assign_medium_properties(Vessel(Tissue=name)), name)

    if M.Tissue not in (None, "Custom"):
        p.named(M, "Medium.Tissue", M.Tissue, _TISSUE, tissue, tissues)
    V = M.Vessel
    if V is not None and V.Tissue not in (None, "Custom"):
        with compat_mode("matlab"):  # a tissue without liquid properties is not an error here
            p.named(
                V, "Medium.Vessel.Tissue", V.Tissue, _TISSUE + _LIQUID, blood, ("Blood", "Water")
            )
    needed = (M.SpeedOfSound, M.Inhomogeneity, M.InhomogeneityCutoff)
    if V is not None and None not in needed and V.SpeedOfSound is not None:
        E = compute_sound_speed_extrema(M)
        p.computed(
            M,
            "Medium",
            {k: getattr(E, k) for k in ("SpeedOfSoundMinimum", "SpeedOfSoundMaximum")},
            "SpeedOfSound, Inhomogeneity, InhomogeneityCutoff and Vessel.SpeedOfSound",
        )


def _same_sizes(D: Any, R: np.ndarray, P: np.ndarray) -> bool:
    """Same mean radius and spread (to 1e-4 of the mean radius)."""

    def moments(r: Any, w: Any) -> np.ndarray:
        r, w = (np.asarray(a, dtype=float).ravel(order="F") for a in (r, w))
        if r.size != w.size or not w.sum() > 0:
            return np.full(2, np.nan)
        mean = np.sum(r * w) / w.sum()
        return np.array([mean, np.sqrt(np.sum(w * (r - mean) ** 2) / w.sum())])

    a, b = moments(D.Radii, D.Probabilities), moments(R, P)
    return bool(np.all(np.abs(a - b) <= 1e-4 * b[0]))


def _microbubble(p: _Pass, B: Any) -> None:
    from pyproteus.microbubble import (
        compute_gaussian_distribution,
        compute_polydisperse_distribution,
        get_gas_properties,
    )
    from pyproteus.microbubble.properties import _GASES

    if B.Gas is not None and B.Gas.Type in _GASES:
        p.named(
            B.Gas, "Microbubble.Gas.Type", B.Gas.Type, _GAS,
            lambda n: get_gas_properties(Gas(Type=n)), tuple(_GASES),
        )  # fmt: skip
    D = B.Distribution
    if D is None:
        return
    if B.Type == "Gaussian":
        R, P = compute_gaussian_distribution(B)
        inputs = "MeanRadius and PDI"
    elif B.Type in _POLYDISPERSE:
        R, P = compute_polydisperse_distribution()
        inputs = f"Microbubble.Type = {B.Type!r}"
        for name, default in (("MeanRadius", 2.14e-6), ("PDI", 5.0)):  # reset_microbubble
            v = getattr(D, name)
            if v is not None and not _same(v, default):
                warnings.warn(
                    f"Microbubble.Distribution.{name} is only used with Microbubble.Type = "
                    f"'Gaussian'; {B.Type!r} has its own size distribution",
                    UnusedSettingWarning,
                    stacklevel=2,
                )
    else:
        return
    if D.Radii is not None and D.Probabilities is not None and _same_sizes(D, R, P):
        return  # the same distribution, maybe on another grid of radii
    p.computed(
        D, "Microbubble.Distribution", {"Radii": R, "Probabilities": P},
        inputs + " (to use your own table, set Microbubble.Type = 'Custom')",
    )  # fmt: skip


def _transmit(p: _Pass, tx: Any, transducer: Any) -> None:
    from pyproteus.transmit import get_pressure_signal, get_voltage_signal

    if tx.Type is None or tx.AmplitudeMode is None or transducer is None:
        return
    if tx.Type != "Custom (pressure)" and transducer.TransmitImpulseResponse is None:
        return
    if tx.SamplingRate is None:
        p.put(tx, "SamplingRate", 250e6)  # reset_transmit
    out = get_pressure_signal(get_voltage_signal(tx), transducer)
    fields = ["PressureSignal"]
    if out.VoltageSignal is not None:
        fields.insert(0, "VoltageSignal")
    if tx.AmplitudeMode == "Voltage":
        fields.append("AcousticPressure")
    own = "Transducer impulse response"
    p.computed(
        tx,
        "Transmit",
        {k: getattr(out, k) for k in fields},
        "Type, CenterFrequency, NumberOfCycles, Envelope, AcousticPressure/VoltageAmplitude, "
        f"SamplingRate or the {own} (to use your own pulse, set Transmit.Type = "
        "'Custom (pressure)' or 'Custom (voltage)')",
    )
    if tx.MechanicalIndex is None:  # information only (not read by a run): never stale
        p.put(tx, "MechanicalIndex", out.MechanicalIndex)


def _derived(p: _Pass, S: Settings) -> None:
    """Compare the fields of ``update_derived_settings`` (present ones only)."""
    from .derived import _derive

    groups = (S.Geometry, S.SimulationParameters, S.Transmit, S.Transducer, S.Medium)
    if any(g is None for g in groups) or S.Geometry.Domain is None:
        return
    d, sp, tx = S.Geometry.Domain, S.SimulationParameters, S.Transmit
    if any(v is None for v in (d.Xmin, sp.GridSize, tx.Delays)):
        return  # not derived yet: update_derived_settings computes all of them
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the run itself warns about the domain
        E = _derive(S)
    q = E.SimulationParameters
    # the box in units of its size: a stale limit near 0 must not hide in a large one
    box, ref = (np.array([getattr(x, k) for k in _DOMAIN]) for x in (d, E.Geometry.Domain))
    if not _same(box, ref):
        p.computed(
            d, "Geometry.Domain", {k: getattr(E.Geometry.Domain, k) for k in _DOMAIN},
            "the probe, focus, angle, frequency, startDepth, Rotation and BoundingBox",
        )  # fmt: skip
    rate = "SamplingRate" if sp.IndependentVariable == "CFL" else "CFL"
    p.computed(
        sp,
        "SimulationParameters",
        {rate: getattr(q, rate), "GridSize": q.GridSize},
        "PointsPerWavelength, CFL/SamplingRate, Transmit.CenterFrequency and the speed of sound",
    )
    p.computed(
        tx, "Transmit", {"Delays": E.Transmit.Delays},
        "LateralFocus, Angle and the probe (to use your own, set DelayType = 'Load delays')",
    )  # fmt: skip
    p.computed(
        tx, "Transmit", {"Apodization": E.Transmit.Apodization},
        "ApodizationType and the probe (to use your own, set 'Load apodization')",
    )  # fmt: skip


def _process(settings: Settings, *, refresh: bool, derived: bool = True) -> Settings:
    S = settings.model_copy(deep=True)
    p = _Pass(refresh=refresh)
    with compat_mode(S.compat):
        if S.Transducer is not None:
            _transducer(p, S.Transducer)
        if S.Medium is not None:
            _medium(p, S.Medium)
        if S.Microbubble is not None:
            _microbubble(p, S.Microbubble)
        if S.Transmit is not None and not p.problems:
            _transmit(p, S.Transmit, S.Transducer)
        if not p.problems and derived and not refresh:
            _derived(p, S)
    if p.problems:
        raise StaleSettingsError(p.problems)
    return S if p.changed else settings


# ------------------------------------------------------------------------- public


def complete_settings(settings: Settings, *, derived: bool = True) -> Settings:
    """Settings with the absent computed fields filled in; stale ones raise.

    Returns ``settings`` itself when nothing was absent. The fields of
    :func:`~pyproteus.config.update_derived_settings` (domain, time step, delays) are
    checked when present (unless ``derived=False``) but not filled in here.
    """
    return _process(settings, refresh=False, derived=derived)


def strip_computed(settings: Settings) -> Settings:
    """Settings without the fields pyproteus computes (the user's own data is kept)."""
    S = settings.model_copy(deep=True)

    def drop(obj: Any, *names: str) -> None:
        for n in names:
            if obj is not None and obj.isfield(n):
                obj.rmfield(n)

    tx, T, sp, G = S.Transmit, S.Transducer, S.SimulationParameters, S.Geometry
    if tx is not None:
        if tx.Type in ("Three-level", "Cosine envelope"):
            drop(tx, "VoltageSignal")
        if tx.Type != "Custom (pressure)":
            drop(tx, "PressureSignal")
        if tx.AmplitudeMode == "Voltage":
            drop(tx, "AcousticPressure")
        drop(tx, "MechanicalIndex")
        if tx.DelayType in ("Compute delays", "No delays"):
            drop(tx, "Delays")
        if tx.ApodizationType == "Uniform apodization":
            drop(tx, "Apodization")
    if T is not None and T.ImpulseResponseType == "Estimate":
        drop(T, "TransmitImpulseResponse", "ReceiveImpulseResponse")
    if S.Microbubble is not None and S.Microbubble.Type in ("Gaussian", *_POLYDISPERSE):
        drop(S.Microbubble.Distribution, "Radii", "Probabilities")
    drop(S.Medium, "SpeedOfSoundMinimum", "SpeedOfSoundMaximum")
    if sp is not None:
        drop(sp, "SamplingRate" if sp.IndependentVariable == "CFL" else "CFL", "GridSize")
    if G is not None:
        drop(G, "Center")
        drop(G.Domain, "Margin", "TransducerSurface", "TransducerProjection", "Vertices")
        if G.Domain is not None and not G.Domain.Manual:
            drop(G.Domain, *_DOMAIN)
    return S


def named_values(settings: Settings) -> dict[str, list[str]]:
    """Table → fields whose values are exactly those of the probe, tissue or gas name."""
    names = strip_computed(settings)
    tables: dict[str, tuple[Any, tuple[str, ...]]] = {
        "Transducer": (
            names.Transducer,
            (*_PROBE, "calibrated", "ImpulseResponseType", "SamplingRate",
             "TransmitImpulseResponse", "ReceiveImpulseResponse"),
        ),
        "Medium": (names.Medium, _TISSUE),
        "Medium.Vessel": (names.Medium and names.Medium.Vessel, _TISSUE + _LIQUID),
        "Microbubble.Gas": (names.Microbubble and names.Microbubble.Gas, _GAS),
    }  # fmt: skip
    kept = {}
    for table, (obj, fields) in tables.items():
        if obj is None:
            continue
        kept[table] = {f: getattr(obj, f) for f in fields if getattr(obj, f) is not None}
        for f in kept[table]:
            obj.rmfield(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names.Transmit = None  # not needed, and it may hold the user's own signal
        full = complete_settings(names)
    out: dict[str, list[str]] = {}
    for table, values in kept.items():
        obj = full
        for part in table.split("."):
            obj = getattr(obj, part)
        out[table] = [
            f for f, v in values.items()
            if (w := getattr(obj, f)) is not None and np.array_equal(v, w)
        ]  # fmt: skip
    return out


def refresh_settings(settings: Settings) -> Settings:
    """Settings recomputed from their inputs, without the derived fields.

    Repairs what :func:`complete_settings` refuses: signals, tables and extrema are computed
    again, and values that belong to another probe, tissue or gas are replaced by those of the
    name given. The user's own data (``Custom`` types, loaded delays) is kept.
    """
    return _process(strip_computed(settings), refresh=True)
