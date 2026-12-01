"""MATLAB PROTEUS files → pyproteus files (``pyproteus import-matlab``).

* settings ``.mat`` → :class:`~pyproteus.config.Settings` (:func:`pyproteus.config.load_settings_mat`);
* ground-truth folder (``FlowSimulationParameters.mat`` + ``Frame_<m>.mat``) →
  :class:`~pyproteus.io.GroundTruth` (:func:`import_ground_truth_folder`), written as
  ``ground_truth.h5`` (D-38).
"""

# ruff: noqa: E501

from __future__ import annotations

from os import PathLike
from pathlib import Path

import numpy as np

from pyproteus.config import frame_file_name, load_flow_simulation_parameters, load_frame
from pyproteus.io import GroundTruth

__all__ = ["import_ground_truth_folder"]


def _num(v: object) -> float:
    return float(np.asarray(v, dtype=np.float64).reshape(-1)[0])


def import_ground_truth_folder(folder: str | PathLike[str]) -> GroundTruth:
    """Read a MATLAB ground-truth folder into a :class:`~pyproteus.io.GroundTruth`.

    Shapes ``(NPulses, NFrames, NBubbles[, 3])``; the bubble number must be the same in every
    frame and pulse (PROTEUS keeps it constant). ``acquisition_times`` follow
    ``f / FrameRate + p * TimeBtwPulse``.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"ground-truth folder not found: {folder}")
    fsp = load_flow_simulation_parameters(folder)
    n_frames = int(_num(fsp["NumberOfFrames"]))
    n_pulses = int(_num(fsp["NBPulses"]))
    frame_rate = _num(fsp["FrameRate"])
    dt_pulse = _num(fsp["TimeBtwPulse"])
    pos, vel, rad, stream = [], [], [], []
    for p in range(n_pulses):
        pp, vv, rr, ss = [], [], [], []
        for m in range(1, n_frames + 1):
            path = folder / frame_file_name(m, n_frames)
            if not path.is_file():
                raise FileNotFoundError(f"missing ground-truth frame {path.name} in {folder}")
            pulse = load_frame(folder, m, n_frames)[f"Pulse{p + 1}"]
            pts = np.asarray(pulse["Points"], dtype=np.float64).reshape(-1, 3)
            n = pts.shape[0]
            pp.append(pts)
            vv.append(np.asarray(pulse["Velocity"], dtype=np.float64).reshape(n, 3))
            rr.append(np.asarray(pulse["Radius"], dtype=np.float64).reshape(n))
            ss.append(np.asarray(pulse["StreamNumber"]).reshape(n))
        pos.append(pp), vel.append(vv), rad.append(rr), stream.append(ss)
    sizes = {a.shape[0] for pulses in pos for a in pulses}
    if len(sizes) != 1:
        raise ValueError(f"the bubble number differs between frames/pulses: {sorted(sizes)}")
    f = np.arange(n_frames)[None, :]
    p = np.arange(n_pulses)[:, None]
    dist = fsp.get("Microbubble", {}).get("Distribution", {}) if isinstance(fsp, dict) else {}
    size_dist = None
    if "Probabilities" in dist and "Radii" in dist:
        size_dist = (np.asarray(dist["Probabilities"]).ravel(), np.asarray(dist["Radii"]).ravel())
    return GroundTruth(
        positions=np.array(pos),
        velocities=np.array(vel),
        radii=np.array(rad),
        stream_numbers=np.array(stream),
        acquisition_times=f / frame_rate + p * dt_pulse,
        frame_rate=frame_rate,
        time_between_pulses=dt_pulse,
        size_distribution=size_dist,
        settings={"imported_from": str(folder), "source": "MATLAB PROTEUS ground truth"},
    )
