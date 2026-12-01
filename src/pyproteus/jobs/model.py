"""Jobs of a run (:func:`plan`) and the result of :func:`pyproteus.jobs.run`.

A job is one frame of the acquisition with every pulse of its sequence: the
unit that ``main_RF`` writes and resumes (one HDF5 group per frame, D-25), and
that needs nothing from the other frames once the shared stage (grid, medium,
transducer, k-Wave transmit run per pulse) is done. The pulses of a frame stay
in one job: they share the frame's ground-truth read and are written together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pyproteus.config.models import Settings

__all__ = ["Job", "Mode", "RunResult", "partition", "plan"]

Mode = Literal["rf", "pressure_field"]


@dataclass(frozen=True, order=True)
class Job:
    """One independent piece of a run.

    ``frame``: 1-based frame number (``0`` for the single pressure-field job);
    ``pulses``: names of the pulses of the sequence (``main_RF`` order).
    """

    frame: int
    pulses: tuple[str, ...] = field(default=(), compare=False)
    kind: Mode = field(default="rf", compare=False)

    @property
    def id(self) -> str:
        return "pressure_field" if self.kind == "pressure_field" else f"frame_{self.frame}"


def _get(group: Any, name: str, default: Any = None) -> Any:
    from pyproteus.acoustic import _struct

    value = _struct.get(group, name, default)
    return default if value is None else value


def plan(settings: Settings, *, mode: Mode = "rf") -> list[Job]:
    """Split a run into independent jobs, in frame order.

    ``mode="rf"``: one job per frame of ``Acquisition.StartFrame..EndFrame``
    (default ``1..NumberOfFrames``), each with the pulses of
    ``Acquisition.PulsingScheme``. ``mode="pressure_field"``: a single job.
    """
    if mode == "pressure_field":
        return [Job(0, ("full",), "pressure_field")]
    if mode != "rf":
        raise ValueError(f"mode must be 'rf' or 'pressure_field', got {mode!r}")
    from pyproteus.acoustic import _struct
    from pyproteus.acoustic.source import pulse_sequence

    acq = settings.Acquisition
    if acq is None:
        raise ValueError("settings have no Acquisition group")
    n = int(_struct.scalar(acq.NumberOfFrames))
    start = int(_struct.scalar(_get(acq, "StartFrame", 1)))
    end = int(_struct.scalar(_get(acq, "EndFrame", n)))
    if not 1 <= start <= end <= n:
        raise ValueError(f"frames {start}..{end} outside 1..{n}")
    pulses = tuple(pulse_sequence(acq.PulsingScheme))
    return [Job(m, pulses) for m in range(start, end + 1)]


def partition(jobs: list[Job], n: int) -> list[list[Job]]:
    """``jobs`` in at most ``n`` contiguous chunks of near-equal size (first chunks larger)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    jobs = sorted(jobs)
    n = min(n, len(jobs))
    out, i = [], 0
    for k in range(n):
        size = math.ceil((len(jobs) - i) / (n - k))
        out.append(jobs[i : i + size])
        i += size
    return out


@dataclass
class RunResult:
    """What :func:`pyproteus.jobs.run` did.

    ``output``: ``rf.h5`` once every frame is merged, else ``None``;
    ``parts``: per-process files ``rf_<start>-<end>.h5`` still in the folder
    (pass ``run_dir`` to the readers to read them before a merge);
    ``pressure_maps``: ``pressure_maps.h5`` in ``mode="pressure_field"``.
    ``completed``/``skipped``: jobs computed by this call / found finished.
    ``timing``: seconds per stage and per job of this call.
    """

    run_dir: Path
    mode: Mode
    jobs: list[Job]
    completed: list[Job]
    skipped: list[Job]
    output: Path | None = None
    parts: list[Path] = field(default_factory=list)
    pressure_maps: Path | None = None
    timing: dict[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        """Every job of the plan is finished."""
        return len(self.completed) + len(self.skipped) == len(self.jobs)
