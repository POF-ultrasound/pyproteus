# First simulation

A simulation has three steps: **settings** (what is simulated), **ground truth** (where the microbubbles are
at each pulse, from a flow), and **RF** (the element signals the transducer receives). A delay-and-sum (DAS)
image is reconstructed from the RF afterwards. The same chain runs from Python or from the command line.

## From Python

This is the core of notebook
[`01_hybrid_rf`](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/01_hybrid_rf.ipynb): a
straight pipe (STL surface + VTU flow mesh written by the examples' helper `example_case.py`), 16 elements, a
coarse grid. Run it from `examples/` (it imports the helper); it takes about 15 s on a laptop CPU.

```python
import tempfile
from pathlib import Path

import numpy as np

from pyproteus.acoustic import main_RF
from pyproteus.config import default_settings, update_derived_settings
from pyproteus.flow import Placement, generate_trajectories, load_flow
from pyproteus.io import write_ground_truth
from pyproteus.reconstruction import das_reconstruction
from example_case import write_pipe_geometry  # examples/example_case.py

work = Path(tempfile.mkdtemp())
geometries = work / "geometries"
folder = write_pipe_geometry(geometries)  # geometries/pipe/pipe.stl + pipe.vtu

# 1. Settings: the PROTEUS defaults, then edits (MATLAB field names)
s = default_settings()
g = s.Geometry
g.Folder, g.STLfile, g.STLunit = "pipe", "pipe.stl", 1.0
g.EmbedVessel = True
g.Rotation = np.eye(3)
g.BoundingBox.Center = np.zeros((3, 1))
g.BoundingBox.Diagonal = np.array([[1.6e-3], [4e-3], [1.6e-3]])  # simulated box [m]
g.startDepth = 3e-3
s.Transducer.NumberOfElements = 16
s.Transducer.ElementHeight = 1.5e-3
s.SimulationParameters.PointsPerWavelength = 3.0  # coarse; 6 or more for real data
s.SimulationParameters.Solver = "3DC"  # k-Wave C++ binary on the CPU ("3DG": CUDA)
s.Acquisition.NumberOfFrames = 3.0
s.Acquisition.FrameRate = 100.0
s.Acquisition.NumberOfPulses = 2.0
s.Acquisition.PulsingScheme = "Pulse inversion"
s.Microbubble.Number = 20.0
s = update_derived_settings(s)  # domain, sampling rate, grid size, delays

# 2. Ground truth: bubbles tracked through the flow mesh
model = load_flow(folder / "pipe.vtu", placement=Placement(length_scale=g.STLunit))
dist = s.Microbubble.Distribution
gt = generate_trajectories(
    model,
    n_bubbles=int(s.Microbubble.Number),
    n_pulses=int(s.Acquisition.NumberOfPulses),
    n_frames=int(s.Acquisition.NumberOfFrames),
    frame_rate=float(s.Acquisition.FrameRate),
    time_between_pulses=float(s.Acquisition.TimeBetweenPulses),
    size_distribution=(np.ravel(dist.Probabilities), np.ravel(dist.Radii)),
    rng=1,
)
gt_file = write_ground_truth(work / "ground_truth.h5", gt)

# 3. RF (hybrid simulation), then DAS
rf_file = main_RF(s, gt_file, work / "rf", geometries_path=geometries)
img, x, y = das_reconstruction(rf_file)  # Nx × Ny × Nframes, dB
```

`main_RF` returns `rf.h5`; read it with [`pyproteus.io.frames.RFFile`](../guide/outputs.md#rf-file).
Without a `compat` setting the 1.0 default mode is `"matlab"`; set `s.compat = "native"` (or pass
`compat="native"` to `main_RF`) to use the [native build](../native/index.md).

## From the command line

The same steps with a settings file and a run folder (resumable, several workers):

```bash
pyproteus settings new settings.toml                  # commented defaults; edit them
pyproteus settings validate settings.toml             # derived grid, time step, frames
pyproteus streamlines settings.toml --flow pipe.vtu --out ground_truth.h5 --seed 3
pyproteus estimate settings.toml --ground-truth ground_truth.h5
pyproteus run settings.toml --ground-truth ground_truth.h5 --out my_run --workers 2
```

See [Command line](../CLI.md) for every command and option, and notebook
[`06_running_at_scale`](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/06_running_at_scale.ipynb)
for the workflow on the same pipe case.

## Next

- [Run modes](run-modes.md): hybrid vs full RF, pressure fields, single bubbles, DAS.
- [User guide](../guide/index.md): what each pipeline stage does.
