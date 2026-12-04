"""TOML settings files (D-40): the human-edited form of :class:`~pyproteus.config.Settings`.

One table per settings group (``[Transducer]``, ``[Geometry.Domain]``, ...), MATLAB field names as
keys. The value encoding is the one of :mod:`pyproteus.config.json_io` (lossless, same tagged
forms), so TOML ↔ JSON ↔ ``Settings`` round-trips exactly:

* a number is a MATLAB 1×1 double, ``true``/``false`` a logical, a string a char;
* a matrix is a list of rows, ``[[1.0, 2.0]]`` is 1×2, ``[[1.0], [2.0]]`` is 2×1;
* **on read only**, a flat list of numbers ``[1.0, 2.0, 3.0]`` is accepted as a row vector (1×N);
  ``[]`` is MATLAB ``[]`` (0×0);
* ``inf``/``nan`` are TOML floats; an absent field is simply absent (there is no ``None`` in TOML).

The file starts with ``format = "pyproteus-settings"`` and ``version = 1``; both are optional on
read. An optional top-level ``compat = "matlab" | "native"`` (D-41) sets ``Settings.compat``. Reading uses :mod:`tomllib`; the writer is a minimal one (no dependency) that keeps arrays
on few lines and can put a ``# comment`` above a field.
"""

# ruff: noqa: E501

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

from .compat import check_compat
from .json_io import FORMAT, VERSION, tree_from_jsonable, tree_to_jsonable
from .models import Settings

__all__ = [
    "default_comments",
    "dumps_toml",
    "load_settings_toml",
    "save_settings_toml",
    "settings_from_toml",
    "settings_to_toml",
]

_TAG = "__matlab__"
_BARE = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")
_WRAP = 6  # number of elements per line in long rows


# ----------------------------------------------------------------------- writer


def _key(k: str) -> str:
    return k if k and set(k) <= _BARE else json.dumps(k, ensure_ascii=False)


def _scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        s = repr(v)
        return s if any(c in s for c in ".en") else s + ".0"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def _inline(v: Any) -> str:
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_inline(x)}" for k, x in v.items()) + " }"
    if isinstance(v, list):
        return "[" + ", ".join(_inline(x) for x in v) + "]"
    return _scalar(v)


def _value(v: Any, indent: str = "") -> str:
    """Value text; long numeric rows / matrices are wrapped over several lines."""
    is_matrix = isinstance(v, list) and v and all(isinstance(r, list) for r in v)
    if is_matrix and all(not isinstance(x, list | dict) for r in v for x in r):
        rows = [_row(r, indent + "  ") for r in v]
        if len(v) > 1 or any(len(r) > _WRAP for r in v):
            return "[\n" + "".join(f"{indent}  {r},\n" for r in rows) + indent + "]"
        return "[" + rows[0] + "]"
    if isinstance(v, list) and len(v) > _WRAP and all(not isinstance(x, list | dict) for x in v):
        return _row(v, indent)
    return _inline(v)


def _row(r: list[Any], indent: str) -> str:
    if len(r) <= _WRAP:
        return "[" + ", ".join(_scalar(x) for x in r) + "]"
    lines = [", ".join(_scalar(x) for x in r[i : i + _WRAP]) for i in range(0, len(r), _WRAP)]
    return "[\n" + "".join(f"{indent}  {ln},\n" for ln in lines) + indent + "]"


def dumps_toml(
    doc: Mapping[str, Any], comments: Mapping[str, str] | None = None, *, header: str = ""
) -> str:
    """TOML text for a JSON-able document (nested ``dict`` of str/bool/int/float/list).

    ``comments`` maps a dotted path (``"Transducer.Pitch"``, or a table ``"Geometry.Domain"``)
    to a one-line comment written above that key or table header.
    """
    comments = comments or {}
    out: list[str] = [header] if header else []

    def comment(path: str, indent: str = "") -> None:
        if path in comments:
            out.append(f"{indent}# {comments[path]}")

    def table(d: Mapping[str, Any], path: tuple[str, ...]) -> None:
        subs = [(k, v) for k, v in d.items() if isinstance(v, dict) and _TAG not in v]
        leaves = [(k, v) for k, v in d.items() if not (isinstance(v, dict) and _TAG not in v)]
        for k, v in leaves:
            comment(".".join((*path, k)))
            out.append(f"{_key(k)} = {_value(v)}")
        for k, v in subs:
            p = (*path, k)
            if out and out[-1] != "":
                out.append("")
            comment(".".join(p))
            out.append("[" + ".".join(_key(x) for x in p) + "]")
            table(v, p)

    table(doc, ())
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------- reader


def _friendly(v: Any) -> Any:
    """Accept flat numeric lists as row vectors (read only); tagged tables are left alone."""
    if isinstance(v, dict):
        return v if _TAG in v else {k: _friendly(x) for k, x in v.items()}
    if (
        isinstance(v, list)
        and v
        and all(isinstance(x, int | float) and not isinstance(x, bool) for x in v)
    ):
        return [list(v)]
    return v


def settings_from_toml(text: str) -> Settings:
    """TOML text → Settings (MATLAB field names; see the module docstring)."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid TOML: {exc}") from exc
    compat = doc.pop("compat", None)
    fmt = doc.pop("format", FORMAT)
    ver = doc.pop("version", VERSION)
    if fmt != FORMAT:
        raise ValueError(f"not a {FORMAT} file (format = {fmt!r})")
    if ver != VERSION:
        raise ValueError(f"unsupported {FORMAT} version {ver!r}")
    unknown = set(doc) - set(Settings.GROUPS)
    if unknown:
        raise ValueError(
            f"unknown settings groups {sorted(unknown)}; expected tables from {list(Settings.GROUPS)}"
        )
    groups = {g: tree_from_jsonable(_friendly(v)) for g, v in doc.items()}
    settings = Settings.from_tree(groups)
    if compat is not None:
        settings.compat = check_compat(compat)
    return settings


def load_settings_toml(path: str | PathLike[str]) -> Settings:
    """Read settings from a TOML file."""
    return settings_from_toml(Path(path).read_text(encoding="utf-8"))


def settings_to_toml(
    settings: Settings, comments: Mapping[str, str] | None = None, *, header: str = ""
) -> str:
    """Settings → TOML text (lossless; ``comments`` as in :func:`dumps_toml`)."""
    doc: dict[str, Any] = {"format": FORMAT, "version": VERSION}
    if settings.compat is not None:
        doc["compat"] = settings.compat
    doc.update(tree_to_jsonable(settings.to_tree()))
    return dumps_toml(doc, comments, header=header)


def save_settings_toml(
    settings: Settings,
    path: str | PathLike[str],
    comments: Mapping[str, str] | None = None,
    *,
    header: str = "",
) -> None:
    """Write settings to a TOML file (UTF-8)."""
    Path(path).write_text(settings_to_toml(settings, comments, header=header), encoding="utf-8")


# --------------------------------------------------------------------- comments

_G = {
    "Microbubble": "Microbubbles: type, number, size distribution, shell, gas",
    "SimulationParameters": "Numerics: CFL or sampling rate, points per wavelength, hybrid/full simulation",
    "Geometry": "Vessel geometry (STL), embedding, simulation domain",
    "Transducer": "Probe: type, elements, pitch, bandwidth, impulse responses",
    "Acquisition": "Frames, pulses and pulsing scheme",
    "Medium": "Tissue and blood properties (speed of sound, density, attenuation)",
    "Transmit": "Transmit pulse: frequency, cycles, pressure, focus, delays",
}


def default_comments() -> dict[str, str]:
    """Short comments for the main settings fields (used by ``pyproteus settings new``)."""
    c = dict(_G)
    c.update(
        {
            "compat": '"matlab": MATLAB PROTEUS parity (1.0 default); "native": Python fixes and faster paths (D-41)',
            "Microbubble.Number": "bubbles tracked per pulse",
            "Microbubble.Distribution.MeanRadius": "[m]",
            "Microbubble.Shell.Model": "shell model, e.g. 'Marmottant'",
            "SimulationParameters.IndependentVariable": "'CFL' or 'Sampling rate': which one is given",
            "SimulationParameters.CFL": "Courant number; the sampling rate follows",
            "SimulationParameters.PointsPerWavelength": "grid points per wavelength (at the lowest speed of sound)",
            "SimulationParameters.HybridSimulation": "true: bubbles as point sources on the tissue field; false: full simulation",
            "SimulationParameters.DeviceNumber": "GPU index (CUDA); ignored on CPU",
            "Geometry.Folder": "folder of the vessel geometry (PROTEUS geometries)",
            "Geometry.STLfile": "vessel surface used to voxelise the medium",
            "Geometry.STLunit": "unit of the STL coordinates [m]",
            "Geometry.EmbedVessel": "embed the vessel (blood properties) in the tissue medium",
            "Geometry.startDepth": "[m] depth where the imaged region starts",
            "Transducer.Type": "probe name, e.g. 'P4-1'",
            "Transducer.NumberOfElements": "elements of the array",
            "Transducer.Pitch": "[m]",
            "Transducer.CenterFrequency": "[Hz]",
            "Transducer.BandwidthLow": "[Hz]",
            "Transducer.BandwidthHigh": "[Hz]",
            "Acquisition.FrameRate": "[Hz] frames per second of the flow",
            "Acquisition.NumberOfFrames": "frames to simulate",
            "Acquisition.NumberOfPulses": "pulses per frame",
            "Acquisition.TimeBetweenPulses": "[s]",
            "Acquisition.PulsingScheme": "'Standard', 'Pulse inversion', 'Amplitude modulation', ...",
            "Medium.SpeedOfSound": "[m/s]",
            "Medium.Density": "[kg/m^3]",
            "Medium.AttenuationA": "[dB/(MHz^b cm)]",
            "Medium.Save": "save the k-Wave medium for reuse",
            "Transmit.CenterFrequency": "[Hz]",
            "Transmit.NumberOfCycles": "cycles of the transmit pulse",
            "Transmit.AcousticPressure": "[Pa] peak transmit pressure",
            "Transmit.LateralFocus": "[m] focal depth; inf = plane wave",
            "Transmit.Angle": "[deg] steering angle",
            "Transmit.DelayType": "'Compute delays' or 'No delays'",
        }
    )
    return c
