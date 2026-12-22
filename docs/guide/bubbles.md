# Bubble stage

Each microbubble is a nonlinear oscillator driven by the pressure it receives. The bubble stage turns the
pressure at every bubble into a **mass source** that the [propagation](kwave-rf.md) radiates.

## Bubble model (`microbubble.calc_bubble_response`)

The radial dynamics follow a Rayleigh–Plesset equation with a lipid-shell model, written for the
nondimensional radius excursion `x = R/R0 − 1` on the time scale `T = sqrt(ρ R0² / P0)`:

- **Shell** (`Microbubble.Shell.Model`): `"Marmottant"` (default: buckled, elastic and ruptured regimes, with
  shell elasticity `chi` and buckling radius), `"Segers"` (surface tension from a polynomial fit) or
  `"SegersTable"` (surface tension from a measured table). Shell viscosity, initial surface tension and the
  other parameters come from `Microbubble.Shell` (`microbubble.get_shell_properties`).
- **Gas** (`Microbubble.Gas.Type`): sulfur hexafluoride (default, SonoVue), perfluoropropane or perfluorobutane
  (`microbubble.get_gas_properties`); thermal damping from `Microbubble.ThermalModel`
  (`"Prosperetti"` by default, `"Adiabatic"`, `"Isothermal"`; `microbubble.calc_thermal_damp`).
- **Liquid**: the blood properties of the vessel (`Medium.Vessel`).
- **Sizes**: one radius per bubble from the ground truth ([Geometry](geometry-flow.md#bubble-sizes)).

## Solver

Dormand–Prince 5(4) (the method of `ode45`, written from the published method) with PROTEUS's tolerances
(RelTol = AbsTol = 1e-6). Every bubble has its own step size, error test and time scale, and all bubbles are
advanced together as arrays (`microbubble.solver`), so a bubble's response does not depend on which other
bubbles share its batch (D-22). PROTEUS integrates a batch as one stacked system with shared steps; that mode
stays available as `step_control="shared"` for comparisons ([Q-50](../QUIRKS.md#q-50),
[Q-121](../QUIRKS.md#q-121)). Instead of PROTEUS's wall-clock timer, a bubble whose integration fails is
reported in one `BubbleIntegrationError` after all bubbles ran.

## Mass source (`acoustic.compute_bubble_mass_source`)

1. The sensed pressures (k-Wave time step) are resampled to the bubble sampling rate.
2. The bubbles are solved (sorted by radius, in consecutive batches).
3. The mass source `4π ρ R² Ṙ` of each bubble is zero-phase low-pass filtered (k-Wave's `filterTimeSeries`)
   and resampled back to the k-Wave time axis.

Bubbles are processed in blocks to bound memory (`SimulationParameters.BubbleBlockSize`; 0 or absent sizes the
block from the available RAM). Results do not depend on the block size.

## Interactions

In the hybrid and full simulators the mass sources of all bubbles are radiated to every other bubble and the
bubbles are solved again, `SimulationParameters.NumberOfInteractions` times (multiple scattering;
[k-Wave and RF](kwave-rf.md#hybrid-simulation)).

## Single bubble (`microbubble.single_bubble_response`)

<div class="wide" markdown>
![Animation: the driving pressure and the radius of one bubble over 4 microseconds, with the bubble drawn growing and shrinking](../assets/figures/bubble-light.svg#only-light)
![Animation: the driving pressure and the radius of one bubble over 4 microseconds, with the bubble drawn growing and shrinking](../assets/figures/bubble-dark.svg#only-dark)
</div>

One bubble driven by the P4-1 pulse (frequency, amplitude and cycles given), without k-Wave: radius and
scattered pressure (port of PROTEUS's `microbubble-simulator/main.m`; notebook
[`05_single_bubble`](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/05_single_bubble.ipynb)). A
redesigned single-bubble API is planned for 1.1.
