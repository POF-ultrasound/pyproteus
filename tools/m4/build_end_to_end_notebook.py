"""Write ``examples/end_to_end.ipynb`` (no outputs; run it in Jupyter or with ``--run`` here).

    python tools/m4/build_end_to_end_notebook.py [--run]

``--run`` executes the code cells in one namespace (Agg backend) as a smoke test.
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import sys
from pathlib import Path

MD, CODE = "markdown", "code"
CELLS: list[tuple[str, str]] = [
    (
        MD,
        """# End to end: geometry → streamlines → RF → image

The whole PROTEUS chain in Python, on a small piece of the renal vessel tree:

1. settings from the defaults,
2. microbubble trajectories through the CFD flow field (`generate_streamlines_from_folder`) and the ground truth,
3. the acoustic simulation (`main_RF`: k-Wave + bubble dynamics → RF data),
4. a delay-and-sum image (`das_reconstruction`).

It needs the renal-tree geometry (`python -m tools.fetch_geometries --vtu`, 0.56 GB download) and the k-Wave binary.
Set `PYPROTEUS_GEOMETRIES_PATH` to the folder that holds `renal_tree/`; on macOS point `PYPROTEUS_KWAVE_BINARY`
at `tools/tracer_bullet/bin/kspaceFirstOrder-OMP` (D-10). The run takes about half a minute.
The same case is compared with MATLAB PROTEUS in `tests/oracle/test_pipeline.py`.""",
    ),
    (
        CODE,
        """import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyproteus.acoustic import main_RF
from pyproteus.config import default_settings, update_derived_settings
from pyproteus.flow import generate_streamlines_from_folder
from pyproteus.io import write_ground_truth
from pyproteus.io.frames import RFFile
from pyproteus.reconstruction import das_reconstruction

GEOMETRIES = Path(os.environ["PYPROTEUS_GEOMETRIES_PATH"])
work = Path(tempfile.mkdtemp(prefix="pyproteus_end_to_end_"))""",
    ),
    (
        MD,
        """## 1. Settings
`default_settings` returns the MainGUI defaults for the renal tree (rotation, STL, bounding box). We shrink the problem:
a 4 mm cube of the vessel tree is the simulation region, a 16-element transducer, 3 points per wavelength, 3 frames and pulse inversion (the bubbles' nonlinear echo survives the sum of the two pulses, the transmit does not).
`update_derived_settings` then adds the domain, sampling rate, grid size and transmit delays that the GUI computes.""",
    ),
    (
        CODE,
        """s = default_settings("renal_tree", geometries_path=GEOMETRIES)

s.Transducer.NumberOfElements = 16
s.Transducer.ElementHeight = 1.5e-3
s.Geometry.BoundingBox.Center = np.array([[0.01317703], [0.00751481], [0.01100748]])  # m, vessel frame
s.Geometry.BoundingBox.Diagonal = np.full((3, 1), 4e-3)
s.Geometry.startDepth = 5e-3
s.SimulationParameters.PointsPerWavelength = 3.0
s.SimulationParameters.NumberOfInteractions = 1
s.Acquisition.NumberOfFrames = 3
s.Acquisition.NumberOfPulses = 2
s.Acquisition.PulsingScheme = "Pulse inversion"
s.Acquisition.FrameRate = 250.0
s.Microbubble.Number = 40
s = update_derived_settings(s)
s.SimulationParameters.GridSize""",
    ),
    (
        MD,
        """## 2. Streamlines and ground truth
Bubbles start in the vessel, follow the velocity field and are replaced at the inlet when they leave.
The default tracer is `cell_crossing` (exact on the PROTEUS voxel grid); `integrator="ode23", rng=MatlabRNG(seed)`
reproduces MATLAB PROTEUS draw for draw. The result is a `GroundTruth`, written as one HDF5 file that `main_RF` reads.""",
    ),
    (
        CODE,
        """P, R = (np.ravel(a) for a in (s.Microbubble.Distribution.Probabilities, s.Microbubble.Distribution.Radii))
gt = generate_streamlines_from_folder(
    GEOMETRIES / "renal_tree",
    n_bubbles=int(s.Microbubble.Number),
    n_pulses=int(s.Acquisition.NumberOfPulses),
    n_frames=int(s.Acquisition.NumberOfFrames),
    frame_rate=float(s.Acquisition.FrameRate),
    time_between_pulses=float(s.Acquisition.TimeBetweenPulses),
    size_distribution=(P, R),
    rng=1,
)
gt_file = write_ground_truth(work / "ground_truth.h5", gt)
gt.positions.shape  # (pulses, frames, bubbles, 3)""",
    ),
    (
        CODE,
        """c = s.Geometry.BoundingBox.Center.ravel()
h = s.Geometry.BoundingBox.Diagonal.ravel() / 2
pos = gt.positions[0] * 1e3  # (frames, bubbles, 3) in mm
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, (i, j, name) in zip(ax, [(0, 2, "x–z"), (1, 2, "y–z")]):
    for b in range(pos.shape[1]):
        a.plot(pos[:, b, i], pos[:, b, j], ".-", lw=0.6, ms=3)
    a.add_patch(plt.Rectangle(((c[i] - h[i]) * 1e3, (c[j] - h[j]) * 1e3), 2 * h[i] * 1e3, 2 * h[j] * 1e3, fill=False, ec="k"))
    a.set(xlabel=f"{'xyz'[i]} (mm)", ylabel=f"{'xyz'[j]} (mm)", title=f"bubbles, {name} (box = simulation region)")
    a.set_aspect("equal")
plt.tight_layout()""",
    ),
    (
        MD,
        """## 3. RF data
`main_RF` takes the settings object (or a settings file) and the ground truth. Bubbles outside the simulation box are ignored.
The RF of every frame and pulse goes to one HDF5 file (D-25).""",
    ),
    (
        CODE,
        """rf_file = main_RF(s, gt_file, work / "rf", geometries_path=GEOMETRIES, verbose=False)
frames = list(RFFile(rf_file))
print("bubbles in the box per frame:", [np.asarray(f.bubbles[0]["radii"]).size for f in frames])
rf = np.asarray(frames[0].rf[0], dtype=float)  # elements x time
t = np.arange(rf.shape[1]) * frames[0].dt * 1e6
fig, ax = plt.subplots(figsize=(7, 3))
ax.imshow(rf, aspect="auto", extent=[t[0], t[-1], rf.shape[0], 0], cmap="gray", vmin=-abs(rf).max() / 20, vmax=abs(rf).max() / 20)
ax.set(xlabel="time (µs)", ylabel="element", title="RF, frame 1 (clipped to 5 % of the maximum)")""",
    ),
    (
        MD,
        """## 4. Delay-and-sum image
`das_reconstruction` reads the RF file and its stored settings and returns the log-compressed images (dB, depth × lateral)
with the pixel axes. The crosses are the true bubble positions of the ground truth.""",
    ),
    (
        CODE,
        """img, x, y = das_reconstruction(rf_file)
img = np.maximum(img, -30)  # dB; zero pixels are -inf
fig, axes = plt.subplots(1, img.shape[2], figsize=(4 * img.shape[2], 4), squeeze=False)
for k, a in enumerate(axes[0]):
    a.imshow(img[:, :, k], extent=[y[0] * 1e3, y[-1] * 1e3, x[-1] * 1e3, x[0] * 1e3], cmap="gray", vmin=-30, vmax=0)
    p = np.asarray(frames[k].bubbles[0]["points"]) * 1e3
    a.plot(p[:, 1], p[:, 0], "r+", ms=6)
    a.set(xlabel="lateral (mm)", ylabel="depth (mm)", title=f"frame {k + 1}")
plt.tight_layout()""",
    ),
]


def notebook() -> dict:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == CODE:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "examples" / "end_to_end.ipynb"
    nb = notebook()
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell{i}"
    out.write_text(json.dumps(nb, indent=1) + "\n")
    if "--run" in sys.argv:
        import matplotlib

        matplotlib.use("Agg")
        ns: dict = {}
        for kind, src in CELLS:
            if kind == CODE:
                exec(compile(src, "<cell>", "exec"), ns)
        print("ok")
