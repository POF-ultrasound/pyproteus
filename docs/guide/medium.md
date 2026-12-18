# Medium

## Grid (`acoustic.define_grid`)

The simulation grid is a regular Cartesian grid of spacing `SimulationParameters.GridSize`, set by
`update_derived_settings` from `PointsPerWavelength` (points per shortest wavelength). Grid points are the
multiples of `GridSize` inside the domain `Geometry.Domain`. A perfectly matched layer (PML) is added outside
(`PMLInside = false`): each axis grows to the next size with prime factors ≤ 5 (`MaxPrime`, for fast FFTs) of at
least `2·PMLmin` extra points (`PMLmin = 15`), split between both sides. How an odd split is rounded is a
[compat option](../matlab-compat/index.md#options-that-follow-the-switch) (`pml_rounding`, Q-90): the native
build keeps every grid point of the domain. The time step follows from `CFL` or `SamplingRate`, whichever `IndependentVariable` names.

## Tissue maps (`medium.define_medium`)

`define_medium` returns the k-Wave medium maps on the grid (`sound_speed`, `density`, `BonA`, `alpha_coeff`,
scalar `alpha_power`) and the vessel mask:

- **Tissue**: `Medium.Tissue` selects a row of the tissue table shipped with PROTEUS
  (`tissue_properties.mat`; `medium.assign_medium_properties`); `'General tissue'` has fixed values and `'Custom'` keeps the values given.
- **Background scatterers**: speed of sound and density are scaled by
  `1 + Inhomogeneity · n`, with `n` a normal draw truncated at `±InhomogeneityCutoff`
  (`medium.random_truncated_normal`), independently per voxel. The random stream is a compat option
  (`rng`): NumPy's generator in the native build. Behind a curved array the coupling region inside the circle
  of curvature is homogeneous.
- **Vessel**: with `Geometry.EmbedVessel`, the voxels of the vessel mask
  ([Geometry](geometry-flow.md#vessel-geometry)) take the sound speed, density and B/A of `Medium.Vessel`
  (blood by default).
- **Attenuation**: power law `α = alpha_coeff · f^alpha_power` [dB/(MHz^y cm)]. k-Wave's C++/CUDA binaries
  always include the dispersion that goes with it, so PROTEUS's `alpha_mode = 'no_dispersion'` (set when
  `alpha_power ≈ 1`) has no effect there; pyproteus drops it on every backend so all solvers agree
  ([Q-1](../QUIRKS.md#q-1), D-9).

In a run folder the medium is computed once and cached (`cache/medium.h5`); `Medium.Save` also writes it in
`main_pressure_field`.

## Homogeneous approximation

The bubble-to-bubble and bubble-to-transducer propagation of the hybrid simulator uses a homogeneous medium:
the mean of each property over the grid (`acoustic.average_medium`), with power-law attenuation and the
Kramers–Kronig dispersion that goes with it (`acoustic.power_law_kramers_kronig`, Szabo 2004; none when
`alpha_mode = 'no_dispersion'`). See
[k-Wave and RF](kwave-rf.md#hybrid-simulation).
