# MATLAB-compat build (`compat="matlab"`)

!!! warning "Removed in 1.1"
    `compat="matlab"` exists so that pyproteus 1.0 can be checked against MATLAB PROTEUS v1.1.0 (oracle commit
    `8d37938`). It is the 1.0 default and is **removed in 1.1** (D-41): every item below is tagged "drop in
    1.1" in [QUIRKS.md](../QUIRKS.md) and [PARITY.md → compat inventory](../PARITY.md#compat-inventory). New
    work should use the [native build](../native/index.md).

`compat="matlab"` keeps every result-changing choice that pyproteus copied from MATLAB PROTEUS, including
quirks that look wrong, so that results match MATLAB within the comparison classes. It is bit-identical to
pyproteus before the switch existed; the oracle tests pin it. How to select a mode and the precedence rules are
on the [native page](../native/index.md#selecting-it): everything there applies with `"matlab"` in place of
`"native"`.

## Parity and comparison classes

Parity means the same behaviour and results within a tolerance class per quantity (D-12, D-13), not MATLAB's
bits. The classes ([ROADMAP §4](../ROADMAP.md#4-parity-method)):

| Quantity | Class |
|---|---|
| Deterministic floats | ≤ 1e-9 rel |
| Integers after rounding (masks, indices) | ≥ 99.9 % equal, downstream effect at the float class |
| Bubble radius, mass source | 1e-3·max\|x\| + 3e-5 (D-22) |
| k-Wave fields | ≤ 1e-5 rel |
| End-to-end RF | ≤ 1e-3 × max; propagation stage ≤ 1e-9 (D-24) |
| Single-precision DAS images | ≤ 1e-6 abs (D-18) |
| CPU vs GPU | 1e-9 double, 1e-6 single |

[Validation](../validation.md) shows the result as plots. The [parity report](../parity-report.md) gives the measured ratio to these tolerances for every module, all
with `compat="matlab"`.

## Options that follow the switch

<div class="wide" markdown>
![The 17 compat options sorted by pipeline stage, with their MATLAB and native values](../assets/figures/compat-light.svg#only-light)
![The 17 compat options sorted by pipeline stage, with their MATLAB and native values](../assets/figures/compat-dark.svg#only-dark)
</div>

Every entry of `pyproteus.config.compat.OPTIONS`. *Cost* is what the MATLAB copy costs against the native path
(PARITY inventory). *Difference* is how far the native result moves from the MATLAB one, and which comparison
class that quantity belongs to; "identical" means the native path gives the same numbers on every input MATLAB
handles without NaN, Inf or a silent wrong lookup.

| Option (`matlab` → `native`) | MATLAB behaviour (pyproteus function) | Cost | Difference (class) | Entries |
|---|---|---|---|---|
| `pml_rounding` (`"ceil"` → `"floor"`) | odd PML padding drops the last grid point of the domain; a one-point axis becomes empty (`define_grid`) | precision | different grid: the core grows from N−1 to N+1 points (N = domain points), PML one point thinner per side; every k-Wave field changes (k-Wave class does not apply) | [Q-90](../QUIRKS.md#q-90), D-19 |
| `interpolation` (`"nearest"` → `"linear"`) | nearest-sample DAS (`compute_das_matrix*`) | precision | DAS images change beyond the 1e-6 DAS class | D-20 |
| `rng` (`"matlab"` → `"numpy"`) | medium draws from `MatlabRNG(seed)`, MATLAB's MT19937 `rand` stream (`make_rng`) | none | another random realisation of the background: statistically equivalent, not comparable point by point | [Q-240](../QUIRKS.md#q-240) |
| `nonzero_velocity` (`"x_component"` → `"any"`) | inlet cells kept only if `v_x ≠ 0` (`get_probability_density`) | none (wrong cells) | inlets not along x keep their cells; changes the inlet distribution (statistical streamline class) | [Q-230](../QUIRKS.md#q-230) |
| `exact_tissue_names` (`False` → `True`) | tissue chosen by first substring match (`assign_medium_properties`) | none | identical for exact names; other names raise | [Q-30](../QUIRKS.md#q-30) |
| `strict_catalogue_keys` (`False` → `True`) | unknown transducer type or liquid left unchanged (`get_transducer_properties`, `assign_liquid_properties`) | none | identical for known keys; unknown keys raise | [Q-31](../QUIRKS.md#q-31) |
| `double_ir_scaling` (`False` → `True`) | integer impulse responses rounded and saturated before scaling (`load_transducer_model`) | precision | identical for floating-point impulse responses; saturated integer ones change | [Q-32](../QUIRKS.md#q-32) |
| `segers_table_closed_ends` (`False` → `True`) | surface tension 0 exactly at the table's right end (`calc_surface_tension`) | precision (measure zero) | identical in practice (one point of measure zero) | [Q-120](../QUIRKS.md#q-120) |
| `zero_based_time_to_peak` (`False` → `True`) | DAS time to peak `I/Fs`, one transmit sample late (`time_to_peak`) | precision | DAS axis shifts by `1/Transmit.SamplingRate` (4 ns ≈ 3 µm at 250 MHz); images change beyond the DAS class | [Q-100](../QUIRKS.md#q-100), D-30 |
| `das_abs_depth_angle` (`False` → `True`) | receive angle `atan(\|Δy\|/X)` keeps pixels at `X ≤ 0` (`compute_das_matrix`) | precision | only pixels at or above the array face change | [Q-102](../QUIRKS.md#q-102) |
| `das_face_mask` (`False` → `True`) | pixels at depth 0 keep an element that coincides with them exactly | precision | pixels on or behind the transducer face (curved array: inside the circle of curvature) dropped in both beamformers; the rest identical | [Q-102](../QUIRKS.md#q-102), [Q-243](../QUIRKS.md#q-243) |
| `validate_pulse_amplitude` (`False` → `True`) | an all-zero voltage pulse or a pulse without negative pressure gives NaN/Inf (`get_voltage_signal`, `get_pressure_signal`) | none | identical for valid pulses; invalid ones raise | [Q-82](../QUIRKS.md#q-82) |
| `validate_size_distribution` (`False` → `True`) | `PDI = 0` or `MeanRadius = 0` gives NaN probabilities (`gaussian_distribution`) | none | identical for valid distributions; invalid ones raise | [Q-84](../QUIRKS.md#q-84) |
| `staggered_source` (`False` → `True`) | no staggered-grid shift when `Transducer.SourceType` is absent (`define_source_transducer`) | precision (half cell) | source moves half a cell; arrival times shift by ≈ dx/(2c); k-Wave fields change | [Q-150](../QUIRKS.md#q-150) |
| `local_self_sense_period` (`False` → `True`) | self-sense delta with the global grid's period (`compute_self_sense_pressure`) | precision | ≈ 0.2 % of the self-sensed pressure, above the k-Wave class (full simulator only) | [Q-170](../QUIRKS.md#q-170) |
| `exact_cpu_receive` (`False` → `True`) | hybrid receive distances rounded to the time grid on the CPU (`hybrid_simulator`) | precision (sub-sample); the gridded path is faster | removes a sub-sample rounding of the bubble echoes; matches the GPU path | [Q-241](../QUIRKS.md#q-241), D-31, B-313 |
| `grid_velocity` (`"nearest"` → `"trilinear"`) | nearest-voxel velocity on the PROTEUS grid, integrated with `cell_crossing` (`GridFlowField`) | precision | smooth instead of piecewise-constant velocity: paths differ (statistical streamline class); integration ≈ 15× slower, ≈ 0.2 % of a `main_RF` run | [Q-242](../QUIRKS.md#q-242), D-37, B-313 |

Which switch reaches which option: the run-time options (grid, random stream, DAS, Q-100/102/150/170, receive
distances) follow `Settings.compat`, `--compat` and `compat=`. `grid_velocity` follows `Settings.compat` and
`--compat` in `pyproteus streamlines`, and the ambient mode when `generate_streamlines` is called from Python.
The checks made while settings are built (`exact_tissue_names`, `strict_catalogue_keys`, `double_ir_scaling`,
`validate_pulse_amplitude`, `validate_size_distribution`) and the inlet preprocessing (`nonzero_velocity` in
`get_probability_density`) run before or outside a run and follow the ambient mode only (`compat_mode`,
`set_compat`). `pyproteus settings new` writes `compat = "matlab"` into the file, which outranks the ambient
mode
([PARITY.md → compat inventory](../PARITY.md#compat-inventory)).

## MATLAB modes kept as explicit options

These defaults were already native before the switch existed, so they do not follow `compat`; the MATLAB
behaviour is available by passing the option, and is removed in 1.1:

| Option (default → MATLAB) | MATLAB behaviour | Cost | Difference (class) | Entries |
|---|---|---|---|---|
| `step_control` (`"independent"` → `"shared"`) | bubbles of a batch share one adaptive step and one time scale | precision (batch-dependent results) | up to 2.4e-4 (MATLAB) / 1.0e-3 (pyproteus) of a bubble's peak mass source between batch sizes 1 and 7, at the level of the bubble class | [Q-50](../QUIRKS.md#q-50), [Q-121](../QUIRKS.md#q-121), D-22 |
| `self_sense` (`"impulse_response"` → `"strict"`) | one small k-Wave run per bubble per interaction | speed (`NumberOfInteractions` × runs per bubble, ≈ 60 s per bubble per iteration at realistic sizes) | exact for B/A = 0; 4.5e-6 to 4.7e-5 with B/A = 6, above the k-Wave class, far below the end-to-end RF class | D-27 |
| `proteus_compat` (`False` → `True`), DAS | PROTEUS image axes (lateral `±width/2`; axial `0..Xmax` in the reference beamformer), transmit apodization unused | precision | different pixel grid and apodization mask | D-21 |
| `integrator` (`"cell_crossing"` → `"ode23"`), PROTEUS grid | serial adaptive `ode23` per bubble | speed (2.2 s vs 0.2 s for 100 bubbles) | exits identical to `ode23` (exact path on the nearest-voxel field) | D-32, D-39 |

## MATLAB copies not behind the switch

Further MATLAB-copy choices have no native path in 1.0; their native replacement is 1.1 work (each changes
results and needs its own check): dense sinc resampling matrices, the spectral mass-source derivative
([Q-132](../QUIRKS.md#q-132)), one sampling rate assumed for voltage and impulse response
([Q-81](../QUIRKS.md#q-81)), `Configuration` matching ([Q-80](../QUIRKS.md#q-80)), radius sampling
([Q-210](../QUIRKS.md#q-210)), `alpha_mode` dropped ([Q-1](../QUIRKS.md#q-1)), the Segers polynomial basis
(B-120), the rest of the Q-100 fix (D-30), the MATLAB-semantics helpers (`pyproteus.numerics`) and MATLAB field
names in the settings. `.mat` readers stay as importers. Costs and efforts:
[PARITY.md → compat inventory](../PARITY.md#compat-inventory).

## What 1.1 removes

`compat` and the MATLAB values of every option above, `MatlabRNG`, `step_control="shared"`, `self_sense="strict"`,
`proteus_compat`, `.mat` exports, and the oracle tests as a gate (archived, non-gating). 1.1 results are meant to equal
today's `compat="native"` results, apart from the 1.1 improvements listed on the
[native page](../native/index.md#planned-for-11).
