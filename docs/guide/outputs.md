# Outputs and HDF5 files

pyproteus writes HDF5 files (readable with h5py or any HDF5 tool) and TOML/JSON settings; MATLAB PROTEUS wrote
one `.mat` file per frame (D-25, D-38). The MATLAB files stay readable as inputs.

## Run folder

`pyproteus run` and `jobs.run` write one resumable folder per run (`settings.toml`, `ground_truth.h5`,
`run.json`, `run.log`, `timing.json`, `rf.h5`, `cache/`); its layout and the resume rules are in
[Command line → Run folder](../CLI.md#run-folder).

## RF file

`rf.h5` (format `pyproteus-rf`, version 1), one group per frame:

```text
/                        attrs: format, format_version, pyproteus_version, created_utc,
                                num_frames, pulsing_scheme, sequence (pulse names, JSON)
/settings                the resolved settings (JSON, lossless)
/flow_simulation_parameters   (optional)
/frames/Frame_<m>        attrs: frame (1-based), dt [s], written_utc
    rf                   (n_pulses, n_elements, Nt), single precision by default
    bubbles/pulse_<k>    points (N×3), radii (N×1), velocities (N×3), ... of pulse k (1-based)
```

A frame group is written under a temporary name and renamed when complete, so a stopped run leaves every
finished frame readable. With several workers each process writes `rf_<a>-<b>.h5` (frames `a..b`), merged into
`rf.h5` at the end (`jobs.merge`, `pyproteus merge`).

```python
from pyproteus.io.frames import RFFile, open_rf

for frame in RFFile("my_run/rf.h5"):
    rf = frame.rf  # one (n_elements, Nt) array per pulse
    dt = frame.dt
files = open_rf("my_run")  # rf.h5, a list of part files or a run folder
```

The DAS readers (`reconstruction.load_rf_data`, `iter_rf_frames`) accept the same sources and MATLAB
`Frame_<n>.mat` folders.

## Ground-truth file

`ground_truth.h5` (format `pyproteus-ground-truth`, version 1), written by `io.write_ground_truth`, read by
`io.read_ground_truth`:

```text
/positions           (n_pulses, n_frames, n_bubbles, 3) [m]
/velocities          (n_pulses, n_frames, n_bubbles, 3) [m/s]
/radii               (n_pulses, n_frames, n_bubbles) [m]
/stream_numbers      (n_pulses, n_frames, n_bubbles); 1 = first streamline, +1 per refresh
/acquisition_times   (n_pulses, n_frames) [s]
/size_distribution   probabilities, radii (optional)
/extra/<name>        further per-bubble arrays, e.g. extra/pressure (Pa)
/settings, /seeds, /versions   generator settings, random seeds, package versions (JSON)
```

`io.export_matlab_frames` writes the MATLAB `Frame_<m>.mat` folder for comparison with PROTEUS;
`pyproteus import-matlab` converts a MATLAB ground-truth folder to `ground_truth.h5`.

## Pressure maps

`main_pressure_field` (`pyproteus run --mode pressure-field`) writes `pressure_maps.h5`: the peak positive and
negative pressure (`p_max`, `p_min`) in the planes `z ≈ 0` and `y ≈ 0`, and `medium.h5` when `Medium.Save` is
set.

## Caches

`cache/` in a run folder holds the shared stage: the medium (`medium.h5`, with a fingerprint of the settings that
define it, refused if they differ), the run context and the first k-Wave runs (`cache/recording/`). It is safe to
delete between runs.
