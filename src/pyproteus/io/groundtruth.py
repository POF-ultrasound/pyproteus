"""Ground truth of a flow run: the bubbles' positions, velocities, radii and stream
numbers for every pulse and frame (D-38).

PROTEUS writes ``FlowSimulationParameters.mat`` and one ``Frame_<m>.mat`` per frame
(``generate_streamlines.m``). pyproteus writes **one HDF5 file per run**; the
``Frame_<m>.mat`` folder is an optional compatibility export
(:func:`export_matlab_frames`). The acoustic pipeline (``main_RF``) accepts either:
give it the ``.h5`` file or a folder that contains ``ground_truth.h5`` where it
takes a MATLAB ground-truth folder.

:class:`GroundTruth` is the in-memory contract between the flow generators (the
streamline engine here, the general-flow trajectory engine) and the writer;
fill it and call :func:`write_ground_truth`.

Layout (format ``pyproteus-ground-truth``, version 1)::

    /                    attrs: format, format_version, pyproteus_version, created_utc,
                                n_pulses, n_frames, n_bubbles, frame_rate,
                                time_between_pulses
    /positions           (NPulses, NFrames, NBubbles, 3) [m]
    /velocities          (NPulses, NFrames, NBubbles, 3) [m/s]
    /radii               (NPulses, NFrames, NBubbles) [m]
    /stream_numbers      (NPulses, NFrames, NBubbles), 1 = first streamline, +1 per refresh
    /acquisition_times   (NPulses, NFrames) [s]
    /size_distribution   probabilities, radii (optional)
    /extra/<name>        any further array with leading shape (NPulses, NFrames, NBubbles)
    /settings            str: JSON of the generator settings (free-form)
    /seeds               str: JSON of the random seeds
    /versions            str: JSON of the package versions

Pulse ``k`` of frame ``m`` (both 1-based in MATLAB) is index ``[k-1, m-1]``.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pyproteus.config.readers import frame_file_name

__all__ = [
    "GROUND_TRUTH_FILE",
    "GROUND_TRUTH_FORMAT",
    "GROUND_TRUTH_FORMAT_VERSION",
    "GroundTruth",
    "GroundTruthFile",
    "export_matlab_frames",
    "is_ground_truth_h5",
    "read_ground_truth",
    "resolve_ground_truth_h5",
    "write_ground_truth",
]

GROUND_TRUTH_FORMAT = "pyproteus-ground-truth"
GROUND_TRUTH_FORMAT_VERSION = 1
#: name of the file inside a ground-truth folder
GROUND_TRUTH_FILE = "ground_truth.h5"


def _versions() -> dict[str, str]:
    from pyproteus import __version__

    v = {"pyproteus": __version__, "python": platform.python_version(), "numpy": np.__version__}
    try:
        import scipy

        v["scipy"] = scipy.__version__
    except ImportError:  # pragma: no cover
        pass
    return v


@dataclass
class GroundTruth:
    """Bubble ground truth of a run, arrays shaped ``(NPulses, NFrames, NBubbles[, 3])``.

    ``acquisition_times[p, f]`` is the time of pulse ``p`` of frame ``f``
    (``f / frame_rate + p * time_between_pulses``). ``size_distribution`` is
    ``(probabilities, radii)``. ``settings`` (generator inputs), ``seeds`` and
    ``versions`` are JSON-able and stored as-is; ``versions`` is filled with the
    package versions when empty. ``extra`` holds further per-bubble arrays
    (leading shape ``(NPulses, NFrames, NBubbles)``), e.g. wall-contact flags.
    """

    positions: np.ndarray
    velocities: np.ndarray
    radii: np.ndarray
    stream_numbers: np.ndarray
    acquisition_times: np.ndarray
    frame_rate: float
    time_between_pulses: float
    size_distribution: tuple[np.ndarray, np.ndarray] | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    seeds: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.velocities = np.asarray(self.velocities, dtype=np.float64)
        self.radii = np.asarray(self.radii, dtype=np.float64)
        self.stream_numbers = np.asarray(self.stream_numbers)
        self.acquisition_times = np.asarray(self.acquisition_times, dtype=np.float64)
        if self.positions.ndim != 4 or self.positions.shape[-1] != 3:
            raise ValueError("positions must have shape (NPulses, NFrames, NBubbles, 3)")
        n3 = self.positions.shape[:3]
        for name in ("velocities",):
            if getattr(self, name).shape != self.positions.shape:
                raise ValueError(f"{name} must have shape {self.positions.shape}")
        for name in ("radii", "stream_numbers"):
            if getattr(self, name).shape != n3:
                raise ValueError(f"{name} must have shape {n3}")
        if self.acquisition_times.shape != n3[:2]:
            raise ValueError(f"acquisition_times must have shape {n3[:2]}")
        for k, v in self.extra.items():
            self.extra[k] = np.asarray(v)
            if self.extra[k].shape[:3] != n3:
                raise ValueError(f"extra[{k!r}] must have leading shape {n3}")
        if self.size_distribution is not None:
            p, r = (np.asarray(a, dtype=np.float64).ravel() for a in self.size_distribution)
            self.size_distribution = (p, r)
        if not self.versions:
            self.versions = _versions()

    @property
    def n_pulses(self) -> int:
        return self.positions.shape[0]

    @property
    def n_frames(self) -> int:
        return self.positions.shape[1]

    @property
    def n_bubbles(self) -> int:
        return self.positions.shape[2]

    def pulse(self, frame: int, pulse: int) -> dict[str, np.ndarray]:
        """``Frame.Pulse<pulse>`` of MATLAB (1-based ``frame``, ``pulse``): ``Points`` (N×3),
        ``Velocity`` (N×3), ``Radius`` (N×1), ``StreamNumber`` (N×1)."""
        p, f = pulse - 1, frame - 1
        if not (0 <= p < self.n_pulses and 0 <= f < self.n_frames):
            raise IndexError(
                f"frame {frame}, pulse {pulse} outside {self.n_frames}×{self.n_pulses}"
            )
        return {
            "Points": self.positions[p, f],
            "Velocity": self.velocities[p, f],
            "Radius": self.radii[p, f][:, None],
            "StreamNumber": self.stream_numbers[p, f].astype(np.float64)[:, None],
        }

    def frame_tree(self, frame: int) -> dict[str, dict[str, np.ndarray]]:
        """The ``Frame`` struct of ``Frame_<m>.mat`` (``Pulse1`` … ``Pulse<NPulses>``)."""
        return {f"Pulse{k}": self.pulse(frame, k) for k in range(1, self.n_pulses + 1)}

    def flow_simulation_parameters(self) -> dict[str, Any]:
        """``FlowSimulationParameters`` struct of MATLAB as a dict (MATLAB field names)."""
        return _fsp_tree(self)


def _fsp_tree(h: Any) -> dict[str, Any]:
    """``FlowSimulationParameters`` from anything with the header attributes of GroundTruth."""
    out: dict[str, Any] = {
        "TimeBtwPulse": np.array([[h.time_between_pulses]]),
        "FrameRate": np.array([[h.frame_rate]]),
        "NBPulses": np.array([[float(h.n_pulses)]]),
        "NMicrobubbles": np.array([[float(h.n_bubbles)]]),
        "NumberOfFrames": np.array([[float(h.n_frames)]]),
        "Microbubble": {"Distribution": {}},
    }
    if h.size_distribution is not None:
        p, r = h.size_distribution
        out["Microbubble"] = {"Distribution": {"Probabilities": p[None, :], "Radii": r[None, :]}}
    return out


# ------------------------------------------------------------------ writer


def _utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def _json(obj: Any) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, PathLike):
            return str(o)
        raise TypeError(f"{type(o).__name__} is not JSON serialisable")

    return json.dumps(obj, default=default, sort_keys=True)


def write_ground_truth(path: str | PathLike[str], gt: GroundTruth) -> Path:
    """Write ``gt`` to one HDF5 file (overwrites). Returns the path."""
    from pyproteus import __version__

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with h5py.File(tmp, "w") as f:
        f.attrs["format"] = GROUND_TRUTH_FORMAT
        f.attrs["format_version"] = GROUND_TRUTH_FORMAT_VERSION
        f.attrs["pyproteus_version"] = __version__
        f.attrs["created_utc"] = _utc_now()
        f.attrs["n_pulses"], f.attrs["n_frames"], f.attrs["n_bubbles"] = (
            gt.n_pulses,
            gt.n_frames,
            gt.n_bubbles,
        )
        f.attrs["frame_rate"] = gt.frame_rate
        f.attrs["time_between_pulses"] = gt.time_between_pulses

        def put(name: str, a: np.ndarray, group: h5py.Group = f) -> None:
            chunks = (1, 1, *a.shape[2:]) if a.ndim >= 3 and a.size else None
            group.create_dataset(
                name, data=a, chunks=chunks, compression="gzip" if chunks else None
            )

        put("positions", gt.positions)
        put("velocities", gt.velocities)
        put("radii", gt.radii)
        put("stream_numbers", gt.stream_numbers)
        f.create_dataset("acquisition_times", data=gt.acquisition_times)
        if gt.size_distribution is not None:
            g = f.create_group("size_distribution")
            g.create_dataset("probabilities", data=gt.size_distribution[0])
            g.create_dataset("radii", data=gt.size_distribution[1])
        if gt.extra:
            g = f.create_group("extra")
            for k, v in gt.extra.items():
                put(k, v, g)
        for name, value in (
            ("settings", gt.settings),
            ("seeds", gt.seeds),
            ("versions", gt.versions),
        ):
            f.create_dataset(name, data=_json(value), dtype=h5py.string_dtype())
    tmp.replace(path)
    return path


# ------------------------------------------------------------------ reader


def is_ground_truth_h5(path: str | PathLike[str]) -> bool:
    """``path`` is a pyproteus ground-truth file (``.h5``/``.hdf5``) or a folder holding one."""
    return resolve_ground_truth_h5(path) is not None


def resolve_ground_truth_h5(path: str | PathLike[str]) -> Path | None:
    """The ground-truth HDF5 behind ``path`` (the file itself, or ``<folder>/ground_truth.h5``),
    or ``None`` when ``path`` is a MATLAB ground-truth folder."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() in (".h5", ".hdf5"):
        return p
    if p.is_dir() and (p / GROUND_TRUTH_FILE).is_file():
        return p / GROUND_TRUTH_FILE
    return None


class GroundTruthFile:
    """Lazy reader of a ground-truth HDF5: frames are read on demand (``main_RF`` reads
    one frame at a time), the metadata at once."""

    def __init__(self, path: str | PathLike[str]) -> None:
        resolved = resolve_ground_truth_h5(path)
        if resolved is None:
            raise FileNotFoundError(f"{path} is not a ground-truth HDF5 file or folder")
        self.path = resolved
        with h5py.File(resolved, "r") as f:
            if f.attrs.get("format") != GROUND_TRUTH_FORMAT:
                raise ValueError(f"{resolved} is not a {GROUND_TRUTH_FORMAT} file")
            version = int(f.attrs["format_version"])
            if version > GROUND_TRUTH_FORMAT_VERSION:
                raise ValueError(f"{resolved}: format version {version} is newer than this")
            self.n_pulses = int(f.attrs["n_pulses"])
            self.n_frames = int(f.attrs["n_frames"])
            self.n_bubbles = int(f.attrs["n_bubbles"])
            self.frame_rate = float(f.attrs["frame_rate"])
            self.time_between_pulses = float(f.attrs["time_between_pulses"])
            self.acquisition_times = f["acquisition_times"][()]
            self.size_distribution = (
                (f["size_distribution/probabilities"][()], f["size_distribution/radii"][()])
                if "size_distribution" in f
                else None
            )
            self.settings = json.loads(f["settings"].asstr()[()])
            self.seeds = json.loads(f["seeds"].asstr()[()])
            self.versions = json.loads(f["versions"].asstr()[()])
            self.extra_names = list(f["extra"]) if "extra" in f else []

    def frame_tree(self, frame: int) -> dict[str, dict[str, np.ndarray]]:
        """``Frame`` struct of 1-based ``frame`` (what ``load_frame`` returns for a MATLAB file)."""
        if not 1 <= frame <= self.n_frames:
            raise FileNotFoundError(
                f"ground-truth frame {frame} not in {self.path} ({self.n_frames})"
            )
        i = frame - 1
        with h5py.File(self.path, "r") as f:
            pos, vel = f["positions"][:, i], f["velocities"][:, i]
            rad, sn = f["radii"][:, i], f["stream_numbers"][:, i]
        return {
            f"Pulse{k + 1}": {
                "Points": pos[k],
                "Velocity": vel[k],
                "Radius": rad[k][:, None],
                "StreamNumber": sn[k].astype(np.float64)[:, None],
            }
            for k in range(self.n_pulses)
        }

    def flow_simulation_parameters(self) -> dict[str, Any]:
        return _fsp_tree(self)

    def read(self) -> GroundTruth:
        """All of it, in memory."""
        with h5py.File(self.path, "r") as f:
            extra = {k: f["extra"][k][()] for k in self.extra_names}
            return GroundTruth(
                f["positions"][()],
                f["velocities"][()],
                f["radii"][()],
                f["stream_numbers"][()],
                self.acquisition_times,
                self.frame_rate,
                self.time_between_pulses,
                self.size_distribution,
                self.settings,
                self.seeds,
                self.versions,
                extra,
            )


def read_ground_truth(path: str | PathLike[str]) -> GroundTruth:
    """Read a whole ground-truth HDF5 (file or folder with ``ground_truth.h5``)."""
    return GroundTruthFile(path).read()


# ------------------------------------------------------------------ MATLAB export


def export_matlab_frames(
    gt: GroundTruth | str | PathLike[str], folder: str | PathLike[str]
) -> Path:
    """Write ``FlowSimulationParameters.mat`` and ``Frame_<m>.mat`` (MATLAB v5, as
    ``generate_streamlines.m``) into ``folder`` for use by MATLAB PROTEUS. Compatibility
    only; pyproteus reads the HDF5."""
    import scipy.io

    if not isinstance(gt, GroundTruth):
        gt = read_ground_truth(gt)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(
        out / "FlowSimulationParameters.mat",
        {"FlowSimulationParameters": gt.flow_simulation_parameters()},
    )
    for m in range(1, gt.n_frames + 1):
        scipy.io.savemat(out / frame_file_name(m, gt.n_frames), {"Frame": gt.frame_tree(m)})
    return out
