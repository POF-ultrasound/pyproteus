# API reference

Generated from the docstrings by mkdocstrings. Each page lists the documented public names of one package (from its `__all__`).
Function names keep the MATLAB PROTEUS names in snake_case (`calcBubbleResponse` → `calc_bubble_response`) and
settings models use the MATLAB field names; both become more Pythonic in 1.1. Docstrings name the MATLAB function
each port reproduces and point to the quirk (`Q-n`), bug (`B-n`) and decision (`D-n`) entries behind a choice.

| Package | Contents |
|---|---|
| [`pyproteus.acoustic`](acoustic.md) | grid, transducer integration, signals, homogeneous propagation, RF synthesis, k-Wave sources and sensors, run setup, simulators, `main_RF`, `main_pressure_field` |
| [`pyproteus.backends`](backends.md) | the k-Wave adapter over k-wave-python (`backends.kwave`) |
| [`pyproteus.cli`](cli.md) | the `pyproteus` command ([Command line](../CLI.md)) |
| [`pyproteus.config`](config.md) | settings models, defaults, derived settings, TOML/JSON/`.mat` I/O, the `compat` switch |
| [`pyproteus.data`](data.md) | constants shipped with PROTEUS (tissue table, shell fits, transducer models) |
| [`pyproteus.estimate`](estimate.md) | memory and time estimate of a run |
| [`pyproteus.flow`](flow.md) | flow readers, placement, boundary, PROTEUS streamlines, general-flow trajectories |
| [`pyproteus.geometry`](geometry.md) | STL reading, vessel placement, voxelisation |
| [`pyproteus.io`](io.md) | ground truth, RF and reference-data files |
| [`pyproteus.jobs`](jobs.md) | run folder, job plan, local executor, merge |
| [`pyproteus.medium`](medium.md) | tissue and liquid properties, medium maps, point voxelisation |
| [`pyproteus.microbubble`](microbubble.md) | gas and shell properties, size distributions, bubble dynamics, single bubble |
| [`pyproteus.numerics`](numerics.md) | MATLAB-semantics helpers, ODE solvers, tracers, random streams |
| [`pyproteus.reconstruction`](reconstruction.md) | delay-and-sum beamformers and RF readers |
| [`pyproteus.transducer`](transducer.md) | catalogue, model files, element geometry, delays, impulse responses |
| [`pyproteus.transmit`](transmit.md) | voltage and pressure pulses, mechanical index |
