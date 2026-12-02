# 1.0 mode audit: MATLAB PROTEUS v1.1.0 entry points → pyproteus → oracle test

> 1.0 piece A (D-41), 2026-12-02. Oracle: PROTEUS `8d37938` (v1.1.0). Every `.m` file of the
> oracle outside `tests/` and `documentation/` was listed and matched to its port; the oracle tests
> are the ones under `tests/oracle/` (measured errors in `docs/parity-report.md`). Status: ✅ ported
> and oracle-tested, 🟡 ported, partly covered, ⬜ not ported (reason given), — not applicable.

## Gaps (reported to the main session)

| # | Gap | Effect | Proposal |
|---|---|---|---|
| G1 | `main_pressure_field` had no end-to-end oracle test (only its k-Wave sensor setup in `test_kwave_backend.py`). | Mode unverified end to end. | **Closed here**: `tests/oracle/test_main_pressure_field.py` (tiny and small linear cases, maps ≤ 8.6e-7 × max, k-Wave class). |
| G2 | `main_RF` end to end vs MATLAB covers linear arrays with `Standard` and `Amplitude modulation` only (`test_main_rf.py`, `test_pipeline.py`). Curved arrays (`uy` source, curved sensor) and `Pulse inversion` are oracle-tested piece by piece (`test_source.py`, `test_sensor.py`, `test_kwave_backend.py`, `test_end_to_end_rf.py` with C1-6D on the M2 path), not through `main_RF`. | A wiring error specific to curved arrays or PI in the frame loop would not be caught. | Add a curved (C1-6D-like, small) and a PI case to `main_rf_case.CASES` (~10 min of MATLAB per case). Small; can go into piece B's real-data runs or a follow-up. |
| G3 | GPU solver (`3DG`, CuPy paths) is not compared with MATLAB here (no NVIDIA GPU on the development Mac). | CPU vs GPU class (1e-9 double / 1e-6 single) checked only by the developer's cluster runs (`tools/m3/gpu_medium_case.py`, M5 hardware validation). | Keep as a hardware-validation item of 1.0 (already in M3/M5). |
| G4 | Standalone microbubble simulator (`microbubble-simulator/main.m`, `calc_scatter.m`, `getPulse*.m`, `calcBubbleResponseLinear.m`, `plot_results.m`) is not ported. | None for the simulation pipeline (`main_RF` uses `calcBubbleResponse` through `compute_bubble_mass_source`, ported). Users of the single-bubble demo have no Python counterpart. | 1.1 example notebook on `pyproteus.microbubble.calc_bubble_response` (scattered pressure = 2 lines); port `calcBubbleResponseLinear` only on request. |
| G5 | `write_video` (DAS movie) and the GUI plotting helpers (`show_microbubble_positions`, `stlread_gui`, `sparsify`, `compute_surface_tension`) are not ported. | Visualisation only. | GUI/plotting in 1.1 (D-29); notebooks (wave 2, C) cover images. |

No other entry point lacks a port or an oracle test.

## Simulation modes and entry points

| MATLAB entry point | Mode | pyproteus | Oracle test | Status |
|---|---|---|---|---|
| `main_RF(settings, gt, save)` with `HybridSimulation = true` | hybrid RF (k-Wave transmit + homogeneous bubble propagation) | `acoustic.main_RF` → `prepare_rf_run`, `simulate_frame`, `simulators.hybrid_simulator`; `pyproteus run` (CLI) and `jobs.run` | `test_main_rf.py::test_main_rf_hybrid` (tiny, small; `step_control` shared and independent), `test_pipeline.py` (renal tree), `test_main_rf.py::test_jobs_equal_main_rf` | ✅ (linear arrays, G2) |
| `main_RF` with `HybridSimulation = false` | full RF (k-Wave per interaction, self-sense) | same, `simulators.full_simulator`, `acoustic.full.compute_self_sense_pressure` | `test_main_rf.py::test_main_rf_full` (strict and impulse-response self-sense), `test_full_pieces.py` | ✅ (linear arrays, G2) |
| `main_RF(..., Continue, StartFrame, EndFrame, DeviceNumber)` (`example_batched.m`) | frame ranges, resume, multi-GPU | `main_RF(continue_=, start_frame=, end_frame=, device_number=)`, `jobs.run(workers=, devices=)` | `test_frames_setup.py` (`input_handling`, `sim_setup`), `test_main_rf.py::test_jobs_equal_main_rf`; unit `test_jobs.py` | ✅ |
| `main_pressure_field(settings, save)` (`example_pressure_field.m`) | peak pressure maps | `acoustic.main_pressure_field`; `pyproteus run --mode pressure-field` | `test_main_pressure_field.py` (new, G1), `test_kwave_backend.py[pressure_field]` | ✅ |
| `DAS_reconstruction(folder, settings)` (`example_reconstruction.m`) | reference DAS (linear, plane/diverging) | `reconstruction.das_reconstruction` (+ `compute_das_matrix`, `das_time_axis`, `time_gain_compensation`) | `test_das.py::test_das_reconstruction*`, `test_compute_das_matrix_*` | ✅ |
| `DAS_reconstruction_general(folder, settings)` | general DAS (linear/curved, steered, focused) | `reconstruction.das_reconstruction_general` (+ `initialize_das_parameters`, `compute_das_matrix_general`, `das_transmit_distance`) | `test_das.py::test_das_reconstruction_general*`, `test_initialize_das_parameters*`, `test_compute_das_matrix_general*` | ✅ |
| `load_RF_data` | RF frames | `reconstruction.load_rf_data`, `iter_rf_frames` (also `rf.h5`) | `test_das.py::test_load_rf_data*` | ✅ |
| `write_video` | DAS movie | — | — | ⬜ G5 |
| `generate_streamlines` (`example_new_ground_truth.m`) | ground truth on a PROTEUS geometry | `flow.generate_streamlines`, `generate_streamlines_from_folder`; `pyproteus streamlines` | `test_streamlines.py::test_generate_streamlines_*` (pipe, renal tree), `test_pipeline.py` | ✅ |
| `backpropagation.m`, `filter_points.m`, `get_probability_density.m` (preprocessing scripts) | inlet density preprocessing | `flow.backpropagation`, `flow.filter_points`, `flow.get_probability_density` | `test_streamlines.py` (shims `proteus_*.m`) | ✅ |
| streamline `private/` (`draw_random_radii`, `draw_start_position`, `exitVesselFcn`, `filter_points_proximity`, `get_step_size`, `get_velocity`, `get_vtu_indices`, `load_vessel_data`, `points_to_distribution`, `randi_weighted`, `smooth_distribution`) | helpers | `flow.*` (same names) | `test_flow.py`, `test_flow_data.py`, `test_streamlines.py` | ✅ |
| `define_grid` + `define_medium` (`example_medium.m`) | medium only | `acoustic.define_grid`, `medium.define_medium` | `test_acoustic_grid.py`, `test_medium_define.py`, `test_geometry_voxelise.py` | ✅ |
| `example_simple.m`, `display_in_plane_ground_truth.m` | scripts | notebooks (D-41 wave 2, C); `pyproteus run` | — | — |

## Acoustic module (pipeline leaves)

All ported with an oracle test: `calc_scatter_attenuated`, `run_simulation_homogeneous` (`test_homogeneous.py`), `check_ground_truth_data`, `input_handling`, `load_microbubbles`, `sim_setup`, `sim_startup` (`test_frames_setup.py`, `main_rf_case.py`), `compute_RF`, `compute_RF_data` (`test_rf.py`, `test_end_to_end_rf.py`), `compute_bubble_mass_source` (`test_mass_source.py`), `compute_self_sense_pressure`, `run_simulation`, `update_source` (`test_full_pieces.py`, `test_kwave_backend.py`), `compute_travel_times`, `get_transducer_integration_points`, `get_transducer_integration_delays` (`test_acoustic_integration_points.py`, `test_acoustic_transducer.py`), `define_grid`, `optimize_grid_size` (`test_acoustic_grid.py`), `define_medium`, `random_truncated_normal`, `voxelize_media_points` (`test_medium_*.py`), `define_sensor_MB`, `define_sensor_MB_all`, `define_sensor_transducer`, `extract_sensor_data`, `update_sensor`, `update_sensor_fast` (`test_sensor.py`), `define_source_transducer`, `preprocess_transmit` (`test_source.py`, `test_kwave_signal.py`), `evaluate_delta_function`, `resample_signal`, `sinc_interpolation` (`test_acoustic_signals.py`), `hybrid_simulator`, `full_simulator` (through `main_RF`).

| MATLAB | pyproteus | Status |
|---|---|---|
| `estim_time_mem` (printed estimate in `main_RF`) | `pyproteus.estimate` (`estimate_memory`, `calibrate_time`; `pyproteus estimate`), own design (D-40) | — no oracle by design |

## Settings and GUI-function leaves (`GUIfunctions/`)

| MATLAB | pyproteus | Oracle test | Status |
|---|---|---|---|
| `reset_acquisition`, `reset_geometry`, `reset_medium`, `reset_microbubble`, `reset_simulation_parameters`, `reset_transducer`, `reset_transmit` | `config.reset_*`, `config.default_settings` | `test_config.py` | ✅ |
| `assign_liquid_properties`, `assign_medium_properties`, `compute_sound_speed_extrema` | `medium.*` | `test_config.py` | ✅ |
| `get_transducer_properties`, `load_transducer_model`, `estimate_impulse_response` | `transducer.*` | `test_config.py`, `test_transmit_signals.py` | ✅ (IR via SOS, D-17) |
| `get_element_geometry`, `compute_delays`, `compute_simulation_domain` | `transducer.*` | `test_transducer_geometry.py`, `test_transducer_domain_delays.py` | ✅ |
| `get_voltage_signal`, `get_pressure_signal` | `transmit.*` | `test_transmit_signals.py` | ✅ |
| `get_gas_properties`, `compute_gaussian_distribution`, `compute_polydisperse_distribution` | `microbubble.*` | `test_config.py`, `test_microbubble_distribution.py` | ✅ |
| `update_simulation_parameters`, `write_to_file` (derived fields: sampling rate, grid size, domain, delays) | `config.update_derived_settings` | `test_derived_settings.py`, `test_acoustic_grid.py` | ✅ |
| `load_from_file` | `config.load_settings_mat` (+ TOML/JSON, D-40) | `test_config.py` | ✅ |
| `estimate_memory` (GUI) | `pyproteus.estimate.estimate_memory` (exact, D-40) | — | — own design |
| `run_local`, `run_local_setup` (GUI launchers) | `pyproteus run` (CLI, D-40) | — | — |
| `show_microbubble_positions`, `stlread_gui`, `sparsify`, `compute_surface_tension` (GUI plots) | — (`microbubble.calc_surface_tension` is the model's) | — | ⬜ G5, GUI 1.1 (D-29) |
| `get_documentation_urls`, `compare_structs` | — | — | — GUI utilities |
| `MainGUI.mlapp`, `*GUI.mlapp` | — | — | ⬜ GUI 1.1 (D-29) |

## Microbubble simulator

| MATLAB | pyproteus | Oracle test | Status |
|---|---|---|---|
| `calcBubbleResponse`, `functions/{simple_RP, calc_surface_tension, calc_thermal_damp, compress_bubble, find_A_m0, find_domain_boundaries, getEqParam, getMaterialProperties, getShellProperties}` | `microbubble.*` (D-22: independent steps by default) | `test_microbubble_model.py`, `test_ode45.py`, `test_mass_source.py` | ✅ |
| `odeOutputFcn` (wall-clock timer, Q-122) | replaced by failure detection (D-22) | — | — |
| `main.m`, `calc_scatter`, `getPulse`, `getPulseHann`, `getPulseRect`, `getPulseTukey`, `calcBubbleResponseLinear`, `plot_results` (standalone demo) | — | — | ⬜ G4 |
| `makeSegersArray` (offline table builder; the table ships as data) | `data` (`fit_SigmaR_evaluated*.json`) | `test_data.py` | — |
| `VariablesList.m` (documentation) | — | — | — |

## Other folders

| MATLAB | pyproteus | Oracle test | Status |
|---|---|---|---|
| `mesh-voxelisation/{VOXELISE, READ_stl, CONVERT_meshformat, COMPUTE_mesh_normals}` | `geometry.voxelise`, `geometry.read_stl` (helpers inlined) | `test_geometry_voxelise.py`, `test_medium_define.py` | ✅ |
| `VOXELISE_example` | — | — | — |
| `time-estimation/{ExecutionTime, time_calibration}` | `pyproteus.estimate.calibrate_time` (own design, D-40) | — | — |
| `path_setup`, `setup_proteus`, `proteus_local_paths.template`, `proteus_version` | explicit folder arguments, `pyproject.toml` | `main_rf_case.py` (MATLAB side) | — |
