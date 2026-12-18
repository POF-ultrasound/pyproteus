# Geometry and streamlines

This stage produces the **ground truth**: where every microbubble is, with its velocity and radius, at every
pulse of every frame. The acoustic stages only read it, so it can come from either flow engine below, from a
MATLAB PROTEUS run (`pyproteus import-matlab`), or be built by hand (`pyproteus.io.GroundTruth`).

## Vessel geometry

The vessel is a closed STL surface (`Geometry.Folder`, `Geometry.STLfile`, unit `Geometry.STLunit`).
`geometry.place_vessel_mesh` scales it to metres, centres it on its bounding box, applies
`Geometry.Rotation` and moves it to `Geometry.Center`; `geometry.vessel_mask` voxelises it on the
simulation grid (ray casting along x, y and z with a majority vote, a port of the BSD-licensed `VOXELISE`
toolbox). With `Geometry.EmbedVessel` the vessel voxels get the blood properties of `Medium.Vessel`
([Medium](medium.md)). The two PROTEUS geometries (`renal_tree`, `mouse_brain`) are fetched from Zenodo
with `python -m tools.fetch_geometries` (`--vtu` adds the CFD data the streamlines need); point
`PYPROTEUS_GEOMETRIES_PATH` at the folder.

`Geometry.BoundingBox` (centre and diagonal, in the vessel frame) is the part of the vessel that is
simulated; `Geometry.startDepth` puts it below the transducer. `config.update_derived_settings` turns this into
the simulation domain `Geometry.Domain`.

## General flow: any CFD mesh (`flow.load_flow` → `flow.generate_trajectories`)

The Python-first engine (D-33..D-39), used by `pyproteus streamlines --flow`:

- **Input**: any flow solution with a velocity field (and optionally pressure) on a fixed mesh: VTU/VTK,
  XDMF time series, ParaView `.pvd`, Gmsh, OpenFOAM case folders, SimVascular results; linear or quadratic
  tetrahedra, hexahedra, wedges, pyramids (`flow.read_flow_source`, needs the `flow` extra). Field names
  are auto-detected or given (`velocity=`, `pressure=`); `flow.Placement` sets units and frame.
- **Time**: steady, or an unsteady series interpolated linearly in time (cubic optional); non-periodic by
  default (the run, warm-up included, must fit in the series), periodic on request with a given or detected
  period. A warning flags series stored too coarsely in time.
- **Boundary**: walls, inlets and outlets from the mesh tags, from user overrides (`inlets=`, `outlets=`,
  `walls=`), or detected from the flow (open faces with net inflow are inlets). The boundary also gives a
  vessel mask on the acoustic grid (`Boundary.vessel_mask`).
- **Tracking**: bubbles are passive tracers integrated together with `rk4_cfl` (CFL 0.5 on the local cell
  size). A bubble that hits a wall slides along it; one that leaves through an outlet re-enters at an inlet,
  flux-weighted, as a new bubble with a new radius and the next stream number, so the count stays constant.
  Seeding is uniform in volume or a bolus at the inlets, optionally with a warm-up before the first pulse;
  the count is a number or a concentration.
- **Pressure**: when the flow has pressure it is sampled per bubble (`GroundTruth.extra["pressure"]`).

## PROTEUS grid flow (`flow.generate_streamlines`)

The port of PROTEUS `generate_streamlines.m`, for the PROTEUS geometry folders (velocity on a voxel grid,
`vtu.mat`, `inlet.mat`), used by `pyproteus streamlines` without `--flow`. Each bubble starts in the vessel
bulk and follows the flow; when it leaves, it is replaced at the next acquisition time by a bubble drawn at the
inlet. Integrators: `"cell_crossing"` (exact path through piecewise-constant voxels), `"rk4_cfl"`, `"ode23"`
(PROTEUS's adaptive solver, the parity reference) and `"ode23_batch"`. The default follows the grid
velocity: nearest voxel → `cell_crossing`, trilinear → `rk4_cfl`
([native](../native/index.md#flow-and-ground-truth) vs [MATLAB-compat](../matlab-compat/index.md)
differ here, Q-242).

## Bubble sizes

Each streamline segment gets a radius drawn from `Microbubble.Distribution` (`Radii`, `Probabilities`):
a measured polydisperse distribution or a Gaussian one (`MeanRadius`, `PDI`).

## Output

A `GroundTruth`: positions, velocities, radii and stream numbers of shape `(pulses, frames, bubbles, ·)`,
written to one HDF5 file by `io.write_ground_truth` ([Outputs](outputs.md#ground-truth-file)).
Acquisition times are `f / FrameRate + p · TimeBetweenPulses` for frame `f` and pulse `p`.
