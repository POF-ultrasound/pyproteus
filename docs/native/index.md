# Native build (`compat="native"`)

The native build is pyproteus's own behaviour: the design, numerics and defaults that stay when MATLAB parity
code is removed in 1.1, where `"native"` becomes the only path. In 1.0 it is selected with `compat="native"`;
the default is still `"matlab"` ([MATLAB-compat build](../matlab-compat/index.md)), which reproduces MATLAB
PROTEUS v1.1.0 within the parity classes.

## Selecting it

| Where | How |
|---|---|
| Settings file | `compat = "native"` at the top of the TOML file (`Settings.compat` in Python) |
| Command line | `pyproteus run --compat native`, `pyproteus estimate --compat native`, `pyproteus streamlines --compat native` (override the file) |
| Python entry points | `compat="native"` on `main_RF`, `main_pressure_field`, `jobs.run`, `das_reconstruction(_general)` |
| A block of code | `with pyproteus.config.compat_mode("native"): ...` (this thread and context) |
| The whole process | `pyproteus.config.set_compat("native")` |

The first match wins: an option passed explicitly to a function (`pml_rounding="floor"`,
`interpolation="linear"`, ...) > `compat=` or `Settings.compat` > the innermost `compat_mode` block > the process
default (`set_compat`). A run resolves the mode once and stores it in its settings (`settings.toml`,
the RF file), so DAS of that run uses the same mode.

The checks made while settings are built (tissue, transducer and liquid names, impulse-response scaling, pulse
amplitude, size distribution) and the inlet preprocessing `flow.get_probability_density` run before or outside a
run: they follow the ambient mode only (`compat_mode` or `set_compat`), not `Settings.compat`. The PROTEUS-grid
velocity (`grid_velocity`) follows `Settings.compat` and `--compat` in `pyproteus streamlines`, and the ambient
mode when `flow.generate_streamlines` is called from Python.

!!! note "Settings files pin a mode"
    `pyproteus settings new` writes `compat = "matlab"` into the file. A mode in the settings outranks
    `compat_mode` and `set_compat`, so for those files change the line to `compat = "native"` or pass
    `--compat native`.

## Behaviour by stage

Each item names its option in `pyproteus.config.compat.OPTIONS` (native value given) and the quirk or decision
behind it. The MATLAB behaviour, its cost and the size of the difference are in the
[MATLAB-compat table](../matlab-compat/index.md#options-that-follow-the-switch).

### Grid and medium

- **Grid keeps the whole domain** (`pml_rounding="floor"`, [Q-90](../QUIRKS.md#q-90), D-19): when the PML
  padding is odd, the PML is one point thinner per side and the core grid holds every grid point of the
  domain, plus one just beyond its end; the full grid size is unchanged.
- **NumPy random stream** (`rng="numpy"`, [Q-240](../QUIRKS.md#q-240)): the medium's scatterer draws come from
  a NumPy `Generator` (PCG64, `numerics.make_rng(seed)` → `NumpyRNG`), with untruncated normals for an infinite
  cutoff. The flow engines already draw from NumPy.
- **Exact tissue names** (`exact_tissue_names=True`, [Q-30](../QUIRKS.md#q-30)): `Medium.Tissue` must equal a
  table entry; MATLAB takes the first substring match.
- **Unknown catalogue keys raise** (`strict_catalogue_keys=True`, [Q-31](../QUIRKS.md#q-31)): an unknown
  transducer type or liquid is an error instead of being left unchanged.

### Transducer and transmit

- **Impulse responses scaled in double** (`double_ir_scaling=True`, [Q-32](../QUIRKS.md#q-32)): integer impulse
  responses of Verasonics model files are converted before scaling, so they do not saturate.
- **Staggered-grid source** (`staggered_source=True`, [Q-150](../QUIRKS.md#q-150)): without
  `Transducer.SourceType` the source is a dipole with k-Wave's staggered-grid shift.
- **Pulses without amplitude raise** (`validate_pulse_amplitude=True`, [Q-82](../QUIRKS.md#q-82)).
- Estimated impulse responses use second-order sections (D-17; not a compat option, both builds).

### Bubble stage

- **Validated size distribution** (`validate_size_distribution=True`, [Q-84](../QUIRKS.md#q-84)): `PDI = 0`,
  `MeanRadius = 0` or a distribution with no mass on the radius grid raise instead of giving NaN.
- **Segers table closed at both ends** (`segers_table_closed_ends=True`, [Q-120](../QUIRKS.md#q-120)).
- **Per-bubble step control** (`step_control="independent"`, D-22, [Q-50](../QUIRKS.md#q-50),
  [Q-121](../QUIRKS.md#q-121)): already the default in both builds. A bubble's response does not depend on its
  batch; failures are reported after all bubbles ran instead of PROTEUS's wall-clock timer.

### Propagation and RF

- **Exact receive distances on the CPU** (`exact_cpu_receive=True`, [Q-241](../QUIRKS.md#q-241), D-31, B-313):
  the hybrid simulator's last stage uses exact bubble-to-element distances on CPU and GPU alike.
  `gridded_receive=True` (CLI `--gridded-receive`) chooses the faster rounded path explicitly.
- **Local self-sense period** (`local_self_sense_period=True`, [Q-170](../QUIRKS.md#q-170)): in the full
  simulator, each bubble's self-sense delta uses its local grid's own period.
- **Self-sense from impulse responses** (`self_sense="impulse_response"`, D-27): already the default in both
  builds; `"green"` is an opt-in approximation, `"strict"` the PROTEUS method.
- **Kramers–Kronig reference frequency** (D-23): for `alpha_power ≤ 1` the dispersion uses a finite reference
  frequency where PROTEUS's is singular (both builds).

### Flow and ground truth

- **Inlet cells by any velocity component** (`nonzero_velocity="any"`, [Q-230](../QUIRKS.md#q-230)) in
  `get_probability_density`.
- **Trilinear grid velocity** (`grid_velocity="trilinear"`, [Q-242](../QUIRKS.md#q-242), D-37, B-313): the
  PROTEUS voxel-grid velocity is interpolated trilinearly and integrated with `rk4_cfl` (the integrator follows
  the interpolation). It costs about 15× the nearest-voxel integration time, ≈ 0.2 % of a `main_RF` run.
- **General mesh flow** (`flow.load_flow`, `generate_trajectories`, D-33..D-39): the Python-first engine for any
  CFD mesh, in both builds ([Geometry and streamlines](../guide/geometry-flow.md)).

### Delay-and-sum

- **Linear sample interpolation** (`interpolation="linear"`, D-20).
- **Time to peak from 0** (`zero_based_time_to_peak=True`, [Q-100](../QUIRKS.md#q-100)): `(I−1)/Fs`.
- **Receive angle with `atan2`** (`das_abs_depth_angle=True`, [Q-102](../QUIRKS.md#q-102)) in
  `das_reconstruction`.
- **Transducer-face mask** (`das_face_mask=True`, [Q-243](../QUIRKS.md#q-243)): pixels on or behind the transducer face
  (at or above the element plane for a linear array, on or inside the circle of curvature for a curved one) are
  dropped in both beamformers.
- **Domain axes and transmit apodization** (`proteus_compat=False`, D-21): already the default in both builds.

## Design that does not depend on the switch

These choices differ from MATLAB PROTEUS in implementation but keep results within the parity classes, so they
hold in both builds (each is described in [PARITY.md](../PARITY.md)):

- HDF5 outputs and one resumable run folder per run, TOML/JSON settings (D-25, D-38, D-40;
  [Outputs](../guide/outputs.md)).
- Frames split over worker processes or GPUs with the same RF for any split (D-28; [Hardware](../guide/hardware.md)).
- The first k-Wave run kept on disk and read per frame; bubbles processed in memory-bounded blocks.
- RF synthesis in the frequency domain, one inverse FFT per element; DAS matrices built in blocks of pixels and
  frames streamed from disk.
- `alpha_mode` dropped on every k-Wave backend so all solvers agree ([Q-1](../QUIRKS.md#q-1), D-9).

## Planned for 1.1

1.1 removes the MATLAB modes and the options that only select them (`step_control="shared"`, `self_sense="strict"`,
`proteus_compat`, MATLAB's random stream), keeps `.mat` readers as importers only, and replaces MATLAB-semantics
helpers with NumPy idioms where internal. Native improvements still to do (each a result change) are listed with
their effort in [PARITY.md → compat inventory](../PARITY.md#compat-inventory): the rest of the Q-100 fix (D-30),
a configurable radius grid ([Q-84](../QUIRKS.md#q-84)), FFT or polyphase resampling, the mass-source derivative
([Q-132](../QUIRKS.md#q-132)), impulse-response resampling ([Q-81](../QUIRKS.md#q-81)), a validated
`Configuration` with an RCA geometry ([Q-80](../QUIRKS.md#q-80)), radius sampling
([Q-210](../QUIRKS.md#q-210)), `no_dispersion` on every backend ([Q-1](../QUIRKS.md#q-1)) and the Segers
polynomial basis (B-120).
