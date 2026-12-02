"""Random, flow-free ground truth for cost estimates (no trajectories: new positions every frame).

Usage: python tools/perf/random_ground_truth.py N FRAMES out.h5 settings.toml

Positions are uniform in a box given in physical coordinates (x depth, y lateral, z elevation) and
mapped back to the geometry frame that `load_microbubbles` expects (R (P - BB.Center) + Center).
Used for docs/dev/performance-scaling.md with `pyproteus estimate --ground-truth`.
"""

import ssl  # noqa: F401  (B-1)
import sys
import xml.parsers.expat  # noqa: F401

import numpy as np

from pyproteus.config import update_derived_settings
from pyproteus.config.toml_io import load_settings_toml
from pyproteus.io.groundtruth import GroundTruth, write_ground_truth

LO = np.array([0.005, -0.02, -0.003])  # depth 5..95 mm, lateral ±20 mm, elevation ±3 mm
HI = np.array([0.095, 0.02, 0.003])


def main() -> None:
    n, frames, out, settings_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    rng = np.random.default_rng(0)
    s = load_settings_toml(settings_path)
    s = update_derived_settings(s) or s
    g = s.Geometry
    rot = np.asarray(g.Rotation, float)
    center = np.asarray(g.Center, float).ravel()
    bb_center = np.asarray(g.BoundingBox.Center, float).ravel()
    phys = LO + (HI - LO) * rng.random((1, frames, n, 3))
    pos = (phys - center) @ rot + bb_center
    d = s.Microbubble.Distribution
    radii = np.asarray(d.Radii, float).ravel()
    prob = np.asarray(d.Probabilities, float).ravel()
    fr = float(s.Acquisition.FrameRate)
    gt = GroundTruth(
        positions=pos,
        velocities=np.zeros_like(pos),
        radii=rng.choice(radii, size=(1, frames, n), p=prob / prob.sum()),
        stream_numbers=np.zeros((1, frames, n)),
        acquisition_times=(np.arange(frames) / fr)[None, :],
        frame_rate=fr,
        time_between_pulses=float(s.Acquisition.TimeBetweenPulses),
        size_distribution=(prob, radii),
    )
    write_ground_truth(out, gt)


if __name__ == "__main__":
    main()
