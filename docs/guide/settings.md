# Settings

A simulation is described by one `pyproteus.config.Settings` object with the seven PROTEUS settings groups,
plus the top-level `compat` mode:

| Group | Describes |
|---|---|
| `Transducer` | probe type, elements, frequencies, impulse responses |
| `Transmit` | pulse type, amplitude, delays, apodization |
| `Medium` | tissue, inhomogeneity, attenuation, vessel (blood) properties |
| `Microbubble` | number, gas, shell model, size distribution |
| `Geometry` | vessel STL, placement, simulated bounding box, domain |
| `Acquisition` | frames, frame rate, pulsing scheme, pulses per frame |
| `SimulationParameters` | grid (points per wavelength, CFL), hybrid or full, interactions, solver, device |

## Models

The groups are pydantic models whose attribute names are the MATLAB field names (`Transducer.NumberOfElements`,
`Geometry.BoundingBox.Center`). Values keep MATLAB's types: scalars are floats (counts too), flags are bools,
arrays are 2-D NumPy arrays with MATLAB's shape (a row is `(1, N)`, a column `(N, 1)`; 1-D input is rejected as
ambiguous). An absent field is `None`.

## Building settings in Python

```python
from pyproteus.config import default_settings, update_derived_settings

s = default_settings()  # the PROTEUS GUI defaults (reset_* functions)
s.Transducer.NumberOfElements = 64.0
s.Acquisition.NumberOfFrames = 10.0
s.compat = "native"  # optional; see the two builds below
s = update_derived_settings(s)  # domain, sampling rate, grid size, transmit delays
```

`update_derived_settings` fills in what the PROTEUS GUI computes before a run; it returns a copy. The commands
`pyproteus run`, `estimate` and `settings validate` call it when the derived fields are missing; in Python,
call it before `main_RF`.

Some values are computed from others, for example the transmit pulse from `Transmit.AcousticPressure`. After changing
such a value, call `s = refresh_settings(s)` (from `pyproteus.config`) before `update_derived_settings`; otherwise the
run stops with `StaleSettingsError`. The list is in
[Command line → Computed values](../CLI.md#computed-values-and-settings-refresh).

## Files

| Format | Read | Write | Use |
|---|---|---|---|
| TOML | `load_settings_toml`, `settings_from_toml` | `save_settings_toml`, `settings_to_toml` | the file people edit (`pyproteus settings new`) |
| JSON (`format = "pyproteus-settings"`) | `load_settings_json`, `settings_from_json` | `save_settings_json`, `settings_to_json` | programs; lossless both ways with TOML |
| MATLAB `.mat` | `load_settings_mat`, `pyproteus import-matlab` | — | importing PROTEUS settings |

The TOML layout (one table per group, matrices as lists of rows, `inf`/`nan` allowed) and the commands that
write, show and validate it are in [Command line → Settings files](../CLI.md#settings-files). Every RF file and
run folder stores the resolved settings it was computed with.

## `compat`

`compat = "native"` or `"matlab"` at the top of the file (or `Settings.compat`) selects the build of every
parity-only choice for the runs of these settings; absent means the process default (`"matlab"` in 1.0).
Explicit options passed in Python win, and `--compat` on `pyproteus run`, `estimate` and `streamlines` overrides
the file. `pyproteus settings new` writes `compat = "matlab"`, which outranks `compat_mode`/`set_compat`: edit
the line to switch such a file. See
[Native build](../native/index.md) and [MATLAB-compat build](../matlab-compat/index.md).
