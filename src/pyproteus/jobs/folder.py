"""The run folder (D-40).

::

    <run_dir>/
        settings.toml         resolved settings (TOML; older settings.json still read)
        ground_truth.h5       bubble ground truth (D-38), unless a MATLAB folder is used in place
        run.json              mode, seed, options, ground-truth source and fingerprint, versions
        rf_<start>-<end>.h5   RF frames written by one process (D-28)
        rf.h5                 all frames, merged (:func:`pyproteus.jobs.merge`)
        pressure_maps.h5      mode="pressure_field"
        run.log               one line per event, from every process
        timing.json           seconds per stage and per job, one entry per call of run()
        progress.json         what the run is doing now (:mod:`pyproteus.jobs.progress`, D-48)
        cache/                shared stage: context.pkl, medium.h5, worker reports,
                              recording/ (first k-Wave run per pulse, read by the workers)

Finished frames are found by reading ``rf.h5`` and the part files (complete
frame groups only, :class:`pyproteus.io.frames.RFFileSet`), so a restarted run
skips them.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import h5py

from pyproteus.config.models import Settings
from pyproteus.io.frames import RF_MERGED_NAME, rf_part_files
from pyproteus.io.groundtruth import GROUND_TRUTH_FILE

__all__ = ["RunFolder", "ground_truth_fingerprint", "part_name"]


def part_name(first: int, last: int, num_frames: int) -> str:
    """``rf_<first>-<last>.h5``, frame numbers zero-padded to the digits of ``num_frames``."""
    w = len(str(int(num_frames)))
    return f"rf_{int(first):0{w}d}-{int(last):0{w}d}.h5"


def _utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def ground_truth_fingerprint(path: str | PathLike[str]) -> str:
    """SHA-256 of the data of a ground truth: every dataset of a ground-truth HDF5 (not its
    attributes, which hold write times), or every ``.mat`` file of a MATLAB folder."""
    h = hashlib.sha256()
    p = Path(path)
    if p.is_file():
        with h5py.File(p, "r") as f:
            names: list[str] = []
            f.visit(lambda n: names.append(n) if isinstance(f[n], h5py.Dataset) else None)
            for name in sorted(names):
                ds = f[name]
                h.update(name.encode())
                h.update(str(ds.dtype).encode() + str(ds.shape).encode())
                h.update(ds[()].tobytes() if ds.shape != () else repr(ds[()]).encode())
        return h.hexdigest()
    for file in sorted(p.glob("*.mat")):
        h.update(file.name.encode())
        h.update(file.read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class RunFolder:
    """Paths of a run folder (see the module docstring)."""

    root: Path

    def __init__(self, root: str | PathLike[str]) -> None:
        object.__setattr__(self, "root", Path(root))

    settings = property(lambda self: self.root / "settings.toml")
    settings_json = property(lambda self: self.root / "settings.json")
    ground_truth = property(lambda self: self.root / GROUND_TRUTH_FILE)
    manifest = property(lambda self: self.root / "run.json")
    merged = property(lambda self: self.root / RF_MERGED_NAME)
    pressure_maps = property(lambda self: self.root / "pressure_maps.h5")
    log_file = property(lambda self: self.root / "run.log")
    timing_file = property(lambda self: self.root / "timing.json")
    progress_file = property(lambda self: self.root / "progress.json")
    cache = property(lambda self: self.root / "cache")
    context = property(lambda self: self.root / "cache" / "context.pkl")
    recording = property(lambda self: self.root / "cache" / "recording")

    def parts(self) -> list[Path]:
        return rf_part_files(self.root)

    def rf_files(self) -> list[Path]:
        """``rf.h5`` (if any) then the part files: what the readers take for this folder."""
        return ([self.merged] if self.merged.is_file() else []) + self.parts()

    def completed_frames(self) -> set[int]:
        """Frames already written in ``rf.h5`` or a part file (checked to be from one run)."""
        files = self.rf_files()
        if not files:
            return set()
        from pyproteus.io.frames import RFFileSet

        return set(RFFileSet(files).frames)

    def make(self) -> None:
        self.cache.mkdir(parents=True, exist_ok=True)

    def clean(self) -> None:
        """Remove the outputs of earlier runs (RF files, pressure maps, cache, timing)."""
        for path in [*self.rf_files(), self.pressure_maps, self.timing_file, self.progress_file]:
            path.unlink(missing_ok=True)
        shutil.rmtree(self.cache, ignore_errors=True)

    # ------------------------------------------------------------------ records

    def log(self, message: str) -> None:
        """Append one line to ``run.log`` (any process; one short write per line)."""
        self.root.mkdir(parents=True, exist_ok=True)
        line = f"{_utc_now()} [{os.getpid()}] {message}\n"
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line)

    def write_settings(self, settings: Settings) -> Path:
        from pyproteus.config.toml_io import settings_to_toml

        _write_text(self.settings, settings_to_toml(settings))
        return self.settings

    def read_settings(self) -> Settings:
        """The run's resolved settings (``settings.toml``, or ``settings.json`` of older runs)."""
        if self.settings.is_file():
            from pyproteus.config.toml_io import load_settings_toml

            return load_settings_toml(self.settings)
        from pyproteus.config.json_io import load_settings_json

        return load_settings_json(self.settings_json)

    def read_manifest(self) -> dict[str, Any]:
        if not self.manifest.is_file():
            return {}
        return json.loads(self.manifest.read_text())

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        _write_text(self.manifest, json.dumps(manifest, indent=1, sort_keys=True))

    def append_timing(self, entry: dict[str, Any]) -> None:
        runs = []
        if self.timing_file.is_file():
            runs = json.loads(self.timing_file.read_text()).get("runs", [])
        runs.append({"finished_utc": _utc_now(), **entry})
        _write_text(self.timing_file, json.dumps({"runs": runs}, indent=1))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
