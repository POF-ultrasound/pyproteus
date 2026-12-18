"""Dataset manifest: ``manifest.json`` (planned samples) + ``status.jsonl`` (events).

``manifest.json`` is written once when a sweep is planned (atomically): format, spec
hash, versions, hardware and one record per sample (settings diff, seeds, group, frames).
``status.jsonl`` is append-only, one JSON object per line: ``{"sample", "status",
"utc", ...}`` with status ``running``, ``done`` or ``failed`` (``timing``, ``error``). A
killed sweep loses at most the line being written; :func:`read_manifest` skips a torn
last line and folds the events into the samples (last event wins).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

__all__ = [
    "DATASET_FORMAT",
    "DATASET_FORMAT_VERSION",
    "Manifest",
    "append_status",
    "hardware_record",
    "read_manifest",
    "write_manifest",
]

DATASET_FORMAT = "pyproteus-dataset"
DATASET_FORMAT_VERSION = 1
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "status.jsonl"


def utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def hardware_record(devices: Iterable[int] | None = None) -> dict[str, Any]:
    """Platform, CPU count and the GPUs used (no host name: datasets are shared)."""
    rec: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "devices": None if devices is None else [int(d) for d in devices],
    }
    if devices is not None:
        try:  # pragma: no cover - needs CuPy and a GPU
            import cupy

            rec["gpus"] = [
                cupy.cuda.runtime.getDeviceProperties(int(d))["name"].decode() for d in devices
            ]
        except Exception:
            pass
    return rec


def versions() -> dict[str, str]:
    from pyproteus.jobs.runner import _versions

    return _versions()


@dataclass
class Manifest:
    """A dataset's manifest with the status of each sample folded in."""

    header: dict[str, Any]
    samples: list[dict[str, Any]]
    events: list[dict[str, Any]] = field(default_factory=list)

    def status(self, index: int) -> str:
        return self.samples[index].get("status", "planned")

    def by_status(self, status: str) -> list[dict[str, Any]]:
        return [s for s in self.samples if s.get("status", "planned") == status]

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.samples:
            st = s.get("status", "planned")
            out[st] = out.get(st, 0) + 1
        return out


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_manifest(
    out: str | PathLike[str], header: Mapping[str, Any], samples: list[dict]
) -> Path:
    """Write ``<out>/manifest.json`` (atomically)."""
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    doc = {
        "format": DATASET_FORMAT,
        "format_version": DATASET_FORMAT_VERSION,
        **header,
        "samples": samples,
    }
    path = root / MANIFEST_FILE
    _write_text(path, json.dumps(doc, indent=1, sort_keys=False, default=_default))
    return path


def _default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON-able: {type(o).__name__}")


def append_status(
    out: str | PathLike[str], samples: Iterable[int], status: str, **info: Any
) -> None:
    """Append one ``status.jsonl`` line per sample (one write, flushed and fsynced)."""
    if status not in ("running", "done", "failed"):
        raise ValueError(f"unknown status {status!r}")
    now = utc_now()
    lines = "".join(
        json.dumps({"sample": int(i), "status": status, "utc": now, **info}, default=_default)
        + "\n"
        for i in samples
    )
    if not lines:
        return
    path = Path(out) / STATUS_FILE
    if path.is_file() and path.stat().st_size:
        with open(path, "rb") as f:  # a torn last line must not swallow this event
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                lines = "\n" + lines
    with open(path, "a", encoding="utf-8") as f:
        f.write(lines)
        f.flush()
        os.fsync(f.fileno())


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a torn line (killed while writing): ignored, the sample is redone
    return events


def read_manifest(out: str | PathLike[str]) -> Manifest:
    """Read ``<out>/manifest.json`` and fold ``status.jsonl`` into its samples."""
    root = Path(out)
    path = root / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {MANIFEST_FILE} in {root} (not a pyproteus dataset)")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != DATASET_FORMAT:
        raise ValueError(f"{path} is not a {DATASET_FORMAT} manifest")
    if int(doc.get("format_version", 0)) > DATASET_FORMAT_VERSION:
        raise ValueError(f"{path}: format version {doc['format_version']} is newer than this")
    samples = doc.pop("samples")
    events = _read_events(root / STATUS_FILE)
    by_index = {int(s["index"]): s for s in samples}
    for ev in events:
        s = by_index.get(int(ev.get("sample", -1)))
        if s is None:
            continue
        s["status"] = ev["status"]
        for k in ("timing", "error", "utc"):
            if k in ev:
                s[k] = ev[k]
            elif k == "error":
                s.pop("error", None)
    return Manifest(header=doc, samples=samples, events=events)
