# User guide

pyproteus simulates contrast-enhanced ultrasound: microbubbles carried by a blood flow, insonified by a
transducer, whose nonlinear echoes and the tissue echo are received as element RF data and beamformed into
images. It is the Python port of [MATLAB PROTEUS](https://github.com/PROTEUS-SIM/PROTEUS) (v1.1.0).

## Pipeline

<div class="wide" markdown>
![Pipeline: vessel and flow give bubble tracks; settings give the tissue, probe and pulse; one k-Wave run per pulse gives the pressure at each bubble; then every frame computes bubble response, propagation back to the probe and element signals; the RF file is beamformed into images](../assets/figures/pipeline-light.svg#only-light)
![Pipeline: vessel and flow give bubble tracks; settings give the tissue, probe and pulse; one k-Wave run per pulse gives the pressure at each bubble; then every frame computes bubble response, propagation back to the probe and element signals; the RF file is beamformed into images](../assets/figures/pipeline-dark.svg#only-dark)
</div>

An animated introduction: [Overview in pictures](../overview.md).

| Stage | Page | Main functions |
|---|---|---|
| Vessel geometry, flow, bubble tracks | [Geometry and streamlines](geometry-flow.md) | `geometry.vessel_mask`, `flow.load_flow`, `flow.generate_trajectories`, `flow.generate_streamlines` |
| Grid and tissue maps | [Medium](medium.md) | `acoustic.define_grid`, `medium.define_medium` |
| Probe and elements | [Transducer](transducer.md) | `transducer.get_transducer_properties`, `acoustic.get_transducer_integration_points` |
| Pulse | [Transmit](transmit.md) | `transmit.get_voltage_signal`, `get_pressure_signal` |
| k-Wave runs and RF synthesis | [k-Wave and RF](kwave-rf.md) | `acoustic.main_RF`, `hybrid_simulator`, `full_simulator`, `compute_RF` |
| Microbubble response | [Bubble stage](bubbles.md) | `microbubble.calc_bubble_response`, `acoustic.compute_bubble_mass_source` |
| Images | [Delay-and-sum](das.md) | `reconstruction.das_reconstruction`, `das_reconstruction_general` |

Around the pipeline: [Settings](settings.md), [Command line](../CLI.md), [Outputs and HDF5 files](outputs.md),
[Hardware, GPU and workers](hardware.md).

## Coordinates and units

SI units throughout (m, s, Pa, kg/m³). Coordinates follow PROTEUS: `x` axial (depth, away from the
transducer), `y` lateral (along the array), `z` elevation. Images are `Nx × Ny × Nframes` (axial × lateral).

## Two builds in 1.0

Every result-changing choice copied from MATLAB PROTEUS for parity sits behind one switch, `compat`
(`"matlab"`, the 1.0 default, or `"native"`). The user-guide pages describe what is common to both and name
the switch where a stage differs. The [Native build](../native/index.md) is the behaviour that stays in 1.1;
the [MATLAB-compat build](../matlab-compat/index.md) lists what `compat="matlab"` changes, and is removed in
1.1.
