# Development record

How pyproteus was ported and why things are as they are. Users don't need it.

Codes used here and in code comments:

| Code | Meaning | Where |
|---|---|---|
| `D-n` | decision | `DECISIONS.md` |
| `B-n` | bug, or a difference in behaviour | `BUGS.md` |
| `Q-n` | quirk of MATLAB PROTEUS, reproduced or fixed | `../QUIRKS.md` |
| `M0` to `M5` | stages of the port, before 1.0 | `MILESTONES.md` |

| File | Content |
|---|---|
| `LOG.md`, `log/` | dated entries of the work |
| `MILESTONES.md` | checklists per stage and release |
| `mode-audit.md`, `real-data.md`, `paper-figures.md` | the comparisons with MATLAB PROTEUS behind 1.0 |
| `hardware-validation.md` | how to check an install, and results per machine |
| `performance-scaling.md`, `scaling-benchmark.md`, `estimate-and-profiles.md` | run time and memory |
| `flow-pulsatile-validation.md` | pulsatile flow on a patient case |
| `upstream/` | issues reported to k-wave-python |

Tolerances of the comparisons: `../ROADMAP.md` section 4.

## Where things are in `src/pyproteus`

| Package | Content |
|---|---|
| `config`, `data` | settings models, constants |
| `geometry`, `flow` | vessels, streamlines, bubble trajectories |
| `medium`, `transducer`, `transmit`, `microbubble` | tissue maps, probe, pulse, bubble model |
| `acoustic` | grid, sources, sensors, RF; `acoustic.main` holds `main_RF` and `main_pressure_field` |
| `reconstruction` | delay-and-sum |
| `backends` | k-Wave binaries |
| `jobs`, `io` | run folder, workers, HDF5 and `.mat` files |
| `numerics` | MATLAB-compatible rounding, sorting, interpolation, ODE steps |
