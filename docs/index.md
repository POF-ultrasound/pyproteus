# pyproteus

pyproteus simulates contrast-enhanced ultrasound: microbubbles carried by a blood flow, insonified by an array
transducer, received as element RF data and beamformed into images. It is the Python port of
[PROTEUS](https://github.com/PROTEUS-SIM/PROTEUS) (MATLAB, v1.1.0), with k-Wave for the acoustic propagation, a
Rayleigh–Plesset model for the bubbles, CFD meshes as flow input, a command line with resumable multi-worker runs,
and CPU and NVIDIA GPU support. MIT licence.

## Where to start

- [Overview in pictures](overview.md): what is simulated, which steps there are and where they run.
- [Install](getting-started/install.md), then [First simulation](getting-started/first-simulation.md) and the
  [run modes](getting-started/run-modes.md) with their example notebooks.
- [User guide](guide/index.md): what each pipeline stage computes, settings, command line, output files, hardware.
- [Validation](validation.md) against MATLAB PROTEUS, [Performance](performance.md) and [References](references.md).
- [API reference](api/index.md): every public package, from the docstrings.
- [Developer guide](developer/architecture.md): architecture, numerics helpers, testing, contributing.

## Status and the two builds

pyproteus 1.0 is the **parity release**: with `compat = "matlab"` (the 1.0 default) it reproduces MATLAB PROTEUS
results within documented tolerances, quirks included ([parity report](parity-report.md)).
`compat = "native"` switches every parity-only choice to pyproteus's own behaviour.

| | [Native build](native/index.md) | [MATLAB-compat build](matlab-compat/index.md) |
|---|---|---|
| Select | `compat = "native"` | `compat = "matlab"` (1.0 default) |
| Purpose | pyproteus's own, more precise or cheaper behaviour | results that match MATLAB PROTEUS v1.1.0 |
| Future | the only path from 1.1 | removed in 1.1 |

pyproteus 1.1 (the native release) drops the MATLAB modes, publishes this site and the package on PyPI.
