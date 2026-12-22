# Bugs and behaviour differences

> Sessions: don't read this file in full. `grep -n` for an entry, read the first lines for the format, and insert or append yours.

Anything that behaves differently from what the plan or MATLAB expects. Status: open / workaround / fixed / wontfix.
Format: `## B-n — title (status)`, then where, symptom, cause, fix or workaround, link to test.

## B-1 — MATLAB engine breaks HTTPS in the same process (workaround)
- Where: any process that imports `matlab.engine` before `ssl`.
- Symptom: `URLError: unknown url type: https` (k-wave-python binary download); `_ssl` fails to load with a symbol missing from `/Applications/MATLAB_R2025a.app/bin/maca64/libcrypto.3.dylib`.
- Cause: the engine puts MATLAB's libcrypto first; conda's `_ssl` then binds to it.
- Workaround: import `ssl` (or `kwave`) before `matlab.engine`. The oracle fixture must do this.

## B-120 — PROTEUS' Segers polynomial fit is ill-conditioned (observation; class widened for that model)
- Where: `microbubble-simulator/functions/getShellProperties.m` (`'Segers'`), `find_domain_boundaries.m`, `find_A_m0.m`, `calc_surface_tension.m` (`polyval`); fit `fit_SigmaR_04-08-2017.mat`, degree 10 in the monomial basis, coefficients up to 9e10.
- Symptom: `roots` gives a cluster of three real roots near A_m = 0.91; MATLAB and NumPy (`numpy.roots`, same companion-matrix method) place `A_m1` 6e-4 rel apart, `A_m2` 1e-4, `A_N` 4e-5; `polyval` has evaluation noise ~eps·Σ|c| = 8e-5 N/m, so `chi` from `getEqParam`'s finite difference differs by up to 0.4 %. Near the fit's maximum (σ0 = 0.0719) MATLAB finds no `A_m0` while NumPy finds one. Both are equally valid evaluations of an ill-conditioned problem.
- Handling: no code to match MATLAB (D-12). The `'Segers'` polynomial path is tested at a class from its conditioning (roots 1e-3 rel, σ 2e-4 N/m, χ-derived 1e-2); its bubble responses still meet the bubble class. The pipeline (`compute_bubble_mass_source`) maps `'Segers'` to the lookup table, which is well conditioned (float class).
- Proposal (1.x, D-15): drop the polynomial path, or evaluate the fit in a centred/scaled or Chebyshev basis.

## B-123 — Quiet bubbles crossing the Marmottant buckling kink are integrated less accurately (accepted: D-22 amended)
- Where: `calc_surface_tension` clamps σ at the buckling radius R_b (and at σ_l): a kink in the RHS.
- Symptom: 2 µm, σ0 = 0.01, 2 MHz, 7–20 kPa sweep, fraction of the D-22 class against DOP853 rtol 1e-13: MATLAB up to 0.82 (12 kPa), pyproteus up to 1.16 (10–11 kPa); oracle case `batch_equal_radii` (10 kPa bubble) at 1.17 of the class vs MATLAB. With R_b out of reach (σ0 = 0.04) both ≤ 0.17.
- Cause: a 5th-order step straddling the kink loses order; the error depends on where steps land. Hairer–Wanner step stabilisation (β = 0.04) only moves the unlucky amplitude (1.71 at 9 kPa), so it was not adopted.
- Resolution (developer, D-22 amended): the class's absolute term is 3e-5 (rel 1e-3 unchanged); buckling/rupture events (R = R_b, σ = σ_l) are in the 1.x backlog.

## B-121 — D-13 bubble class not reachable (resolved: D-22 class)
- Where: `calcBubbleResponse` with PROTEUS' options (RelTol = AbsTol = 1e-6).
- Symptom: pyproteus vs MATLAB 6–30× the D-13 bound; MATLAB vs MATLAB (bubble alone vs in a batch) 17–34×. Against DOP853 at rtol 1e-13 both are ~1e-4 of the excursion.
- Cause: global error of an oscillator integrated over ~40 time scales with local tolerance 1e-6; adaptive step sequences differ (D-12).
- Resolution (D-22): class `1e-3·max|y| + 1e-5` per bubble plus a CI accuracy test against the high-accuracy reference (≤ 1e-3 of the excursion).

## B-122 — PROTEUS `compress_bubble` needs a toolbox function `boolean` (observation)
- Where: `microbubble-simulator/functions/compress_bubble.m:54` (`find(boolean(diff(sign(...))))`).
- Symptom: `Undefined function 'boolean'` on a MATLAB installation without the toolbox that provides it (R2025a here). Not called by the simulation pipeline.
- Handling: Python uses a plain logical test; the oracle test puts a test-only shim `tests/oracle/shims/boolean.m` (`logical(x)`) on the path.

## B-20 — interp1/griddedInterpolant with matrix v: sign of zero on flat segments (closed: irrelevant under D-12)
- Was: with matrix-valued `v`, MATLAB R2025a returned +0 where pyproteus returned -0 on some ±0 flat segments (76 of 2,187 special-value comparisons; values equal).
- Closed 2026-11-22: the flat-segment rule that caused it was removed (D-14), and the sign of zero is not part of the comparison classes (D-12/D-13).

## B-10 — k-wave-python 0.6.2 `kspaceFirstOrder()`: backends disagree on source rows, scaling and output shape (workaround)
- Where: `kwave.kspaceFirstOrder.kspaceFirstOrder` (the >= 0.6.1 API), `backend="cpp"` vs `backend="python"`.
- Symptom: with MATLAB-convention inputs (rows in `find` order, unscaled signals) the `cpp` backend goes unstable (NaN); with C-order rows the results are wrong (1.2-1.6 rel); the documented `(n_sensor, Nt)` output is actually `(Nt, n_sensor)` for `cpp`.
- Cause (`kwave/solvers/cpp_simulation.py`): the cpp path writes `source.p`/`ux`/`uy` to the HDF5 file unchanged next to an F-order (`find`) index list and does not apply k-Wave's time-varying source scaling; it reads `p` back as `(Nt, n_sensor)`, and its F→C row reordering only runs when `shape[0] == n_sensor`, so it is skipped (and if `Nt == n_sensor` it would permute the time axis). The `python` backend expects C-order source rows, scales internally and returns `(n_sensor, Nt)` in C order.
- Workaround: `pyproteus.backends.kwave` (lifted from the tracer's `adapter.py`; its `kspace_first_order` runs the binary itself for `cpp` and reads the output file, so the output-shape part no longer applies there): cpp = find-order rows × `additive_source_scale` (p: `2dt/(3 c0 dx)`, u: `2 c0 dt/dx`, per voxel), output transposed (and, if `Nt == n_sensor`, k-wave-python's spurious time-axis permutation undone); python = C-order rows, output reordered C→F. With it both backends match MATLAB k-Wave to < 7e-7 rel and the cpp source datasets agree with MATLAB's within float32 noise. Pin k-wave-python exactly. Test: `tests/oracle/test_kwave_tracer.py`.

## B-11 — MATLAB engine breaks `pyexpat` (matplotlib, k-wave-python legacy API) in the same process (fixed)
- Where: any process that imports `matlab.engine` before `xml.parsers.expat` (pulled in by matplotlib → plistlib, e.g. `kwave.kspaceFirstOrder3D`).
- Symptom: `ImportError: ... pyexpat ... Symbol not found: _XML_SetAllocTrackerActivationThreshold ... Expected in /Applications/MATLAB_R2025a.app/bin/maca64/libexpat.1.9.3.dylib`.
- Cause: same as B-1: the engine loads MATLAB's older libexpat first.
- Fix: `tests/oracle/conftest.py` imports `xml.parsers.expat` next to `ssl`, before any `matlab.engine` import. Scripts outside pytest use `tools/tracer_bullet/kwave_tracer.preload_before_engine()`.

## B-12 — k-wave-python 0.6.2 legacy `kspaceFirstOrder3D`: wrong pressure-source scaling, crash on per-voxel velocity sources (wontfix here, upstream)
- Where: `kwave/kWaveSimulation_helper/scale_source_terms_func.py` (legacy MATLAB-style API).
- Symptom: pressure case 3.8e-3 rel off MATLAB; per-row ratio to MATLAB's `p_source_input` 0.995-1.005. Velocity case: `TypeError: 'int' object is not subscriptable` (`source_val.size[0]`).
- Cause: the scaling uses the sound speed at the next voxel along x (`c0` indexed with 1-based `find` indices as if 0-based; matches to 1e-4 m/s with offset +1). Only shows with heterogeneous `c0`, i.e. always in PROTEUS.
- Workaround: do not use the legacy API; M3 adapter uses `kspaceFirstOrder()` (B-10). Test: `test_legacy_api_matches_matlab` (xfail; XPASS means fixed upstream). Report upstream.

## B-13 — k-wave-python staggered density wraps at the last plane (open, within tolerance)
- Where: `CppSimulation._compute_staggered_density` (`np.roll` average).
- Symptom: `rho0_sgx/y/z` in the HDF5 input differ from MATLAB k-Wave's only on the last grid plane along the staggered axis (inside the outer PML), up to 0.55 % rel; elsewhere within float32 noise (≤ 1e-6 rel).
- Cause: `np.roll` averages the last plane with the first; MATLAB k-Wave keeps `rho0` there. Contributes the ~5e-7 residual in sensor data, well below the 1e-5 target.
- Workaround: none needed for parity; if a case ever misses 1e-5, write the HDF5 input with the adapter's own `rho0_sg*` (fallback route in ROADMAP §6). Test: `test_cpp_input_file_matches_matlab` (asserts it is still the only difference).

## B-14 — PROTEUS `alpha_mode='no_dispersion'` has no effect on the k-Wave C++ path (quirk, reproduced)
- Where: oracle `acoustic-module/define_medium.m` sets `medium.alpha_mode = 'no_dispersion'` when `|alpha_power - 1| < 0.1`; `run_simulation.m` then calls `kspaceFirstOrder3DC`/`3DG`.
- Symptom: MATLAB 3DC output is identical with and without `alpha_mode` within the binary's run-to-run noise (~1e-6, B-63) (the C++ HDF5 format has no field for it), so PROTEUS runs full power-law absorption + dispersion on the C++/CUDA path; the MATLAB-native `kspaceFirstOrder3D` (PROTEUS' local-movie mode) and k-wave-python's `python` backend honour it (16 % rel difference on the tracer case with y = 1.05). k-wave-python's `cpp` backend raises `ValueError`.
- Faithful-port handling (D-9): `pyproteus.backends.kwave.medium_for_kwp` drops `alpha_mode` on every backend, so `cpp` and `python` both match MATLAB 3DC (≤ 1e-5, case `pressure_nodisp` in `tests/oracle/test_kwave_backend.py`). Recorded as `docs/QUIRKS.md` Q-1.
- Test: `test_matlab_3dc_ignores_alpha_mode`, case `pressure_nodisp`.

## B-60 — k-wave-python 0.6.2 `filter_time_series(zerophase=True)` crashes (workaround)
- Where: `kwave.utils.filters.apply_filter`, zero-phase branch.
- Symptom: `IndexError: index L is out of bounds` for any signal; PROTEUS always calls `filterTimeSeries(..., 'ZeroPhase', true, ...)` (`preprocess_transmit.m`, `compute_bubble_mass_source.m`).
- Cause: the reverse pass indexes `filtered_signal[np.arange(L + N, 1, -1)]` (1-based leftover) and then calls `np.fliplr` on a 1-D array.
- Workaround: `pyproteus.backends.kwave.filter_time_series` builds the zero-phase result from k-wave-python's causal filter: design at half the stop-band attenuation, filter forwards, then filter the time-reversed result and reverse it back. Provenance: forward-backward filtering is the standard zero-phase construction (as SciPy's `filtfilt`); the cascade squares the magnitude response, doubling the stop-band attenuation in dB, hence half per pass. k-Wave's `filterTimeSeries` help text (via `help` in MATLAB) only says "zero phase or linear phase". No k-Wave MATLAB source (`filterTimeSeries.m`, `applyFilter.m`) was opened. Matches MATLAB k-Wave `filterTimeSeries` within the float class (test: 1e-9 rel, `tests/oracle/test_kwave_signal.py`). Upstream draft: `docs/dev/upstream/k-wave-python-issues.md` issue 5.

## B-80 — MATLAB `estimate_impulse_response` (butter in b,a form + impz) is inaccurate, by percent for narrow bands (PROTEUS numerical bug; not reproduced, D-17)
- Where: `GUIfunctions/estimate_impulse_response.m` (`[b,a] = butter(3,Wn,'bandpass'); impz(b,a,N,Fs)`), default P4-1 and every estimated transducer.
- Symptom: against an independent reference (partial fractions of SciPy's digital zpk), MATLAB's impulse response is off by 1.0e-8 (P4-1, 1.5–3.5 MHz at 250 MHz), 5.3e-9 (C1-6D bands), 4e-10 (9L-D, RC6gV), and 1–2 % for narrow bands (0.5–0.6 MHz at 250 MHz; 1–2 MHz at 1 GHz), relative to max|IR|. SciPy `sos`/`sosfilt` is within 5e-14 (2.7e-12 for the narrow bands).
- Cause: the transfer-function (b,a) form of a 6th-order bandpass with poles near z = 1 is ill-conditioned (documented numerical caveat of the ba form).
- Impact: the D-13 float class (1e-9) vs MATLAB is not reachable for P4-1/C1-6D by an accurate method.
- Resolution (D-17, developer): pyproteus uses SciPy second-order sections; oracle tests compare with the zpk reference at 1e-12 and with MATLAB at 1e-7 rel. to max on catalogue-like bands; narrow-band MATLAB errors are reported by `tests/oracle/test_transmit_signals.py::test_impulse_response_vs_matlab`, not gated. Quirk Q-83. Notes: side-session-notes/…/m1-leaves-impulse-response.md.

## B-61 — k-wave-python 0.6.2 rejects `2*pml_size >= N` even with the PML outside the grid (workaround)
- Where: `kwave.solvers.validation.validate_pml`, called by `kspaceFirstOrder()` on the *unexpanded* grid.
- Symptom: `ValueError: pml_size[i]=10 is too large for grid size N[i]=17` with `pml_inside=False`. MATLAB `kspaceFirstOrder3DC` with `PMLInside=false` accepts it. PROTEUS can hit it: `compute_self_sense_pressure.m` uses a 10-point PML on local grids cropped at the domain edge.
- Workaround: `kspace_first_order` expands the grid itself with k-wave-python's `_expand_for_pml_outside` (what `pml_inside=False` does internally) and calls `kspaceFirstOrder(pml_inside=True)`; same input file. Test: `tests/unit/test_kwave.py::test_cpp_and_python_backends_agree` (grid 20×17×15, PML 8/10/7); the oracle cases run through the same path.

## B-62 — k-wave-python 0.6.2 `kspaceFirstOrder(backend="cpp")` ignores `sensor.record` (workaround)
- Where: `kwave/kspaceFirstOrder.py` (cpp branch warns "sensor.record is not yet supported for backend='cpp'") and `CppSimulation._execute` (passes no output flags, so the binary records only `p`).
- Symptom: `sensor.record = ['p_max', 'p_min']` (PROTEUS `main_pressure_field.m`) returns `p` only on `cpp`; the `python` backend honours it.
- Workaround: `pyproteus.backends.kwave` writes the input file with `kspaceFirstOrder(save_only=True)` (one function, `_write_cpp_input`), runs the binary with the flags MATLAB `kspaceFirstOrder3DC` passes (captured from MATLAB: `--p_raw`, `--p_max`, `--p_min`, `-t`; `binary_command`) and reads the output file (`read_cpp_output`). Tests: `tests/oracle/test_kwave_backend.py::test_binary_command_matches_matlab`, cases `nt_eq_n_sensor`, `pressure_field`. Upstream draft: issue 4.

## B-63 — k-Wave OpenMP binary is not bit-reproducible run to run (open, within tolerance)
- Where: `kspaceFirstOrder-OMP` v1.4.1 (k-wave-python's macOS arm64 build), from MATLAB 3DC and from `pyproteus.backends.kwave` alike.
- Symptom: two runs of the same input file differ by ~1e-6 relative in the sensor data (seen in `tests/unit/test_kwave.py::test_cpp_data_path_unique_folders_and_delete_data`, about 1 run in 6).
- Cause: likely FFTW planning / OpenMP thread scheduling (summation order); not investigated.
- Impact: within the 1e-5 k-Wave class. Frozen references (D-10) and run-vs-run tests cannot be compared bit for bit; tests compare at 1e-5.

## B-30 — `scipy.io.loadmat(mat_dtype=True)` drops the imaginary part of complex arrays (workaround)
- Where: SciPy 1.15 `loadmat(..., mat_dtype=True)`, e.g. `microbubble-simulator/functions/*TransferFunctionFit.mat` (complex 1×50000).
- Symptom: real-valued result plus a `ComplexWarning`. Without `mat_dtype`, integer-valued doubles come back in their storage class (`10` → `uint8`).
- Workaround: `pyproteus.config.matfile` reads twice (typed + raw) and takes complex arrays from the raw read. Test: `tests/unit/test_config_matfile.py::test_v5_classes_and_shapes`, `tests/oracle/test_data.py`.

## B-31 — MATLAB `exp` (R2025a maca64) is not correctly rounded: 1-ulp differences (observation, within class)
- Where: any port that evaluates transcendental functions; first seen in `compute_polydisperse_distribution` (`reset_microbubble` default `Distribution.Probabilities`).
- Symptom: on 41k random inputs MATLAB `exp` equals the correctly rounded result 90.2 % of the time, NumPy/Apple libm 99.8 %; 87 of 1001 values differ by 1 ulp in the default distribution. `Probabilities` agree to 7e-16 rel.
- Cause: MATLAB ships its own libm. Not reproducible without reverse-engineering it.
- Handling: observation only (developer policy 2026-11-22: no replication of MATLAB's libm). Such fields are compared at the ROADMAP §4 signal class (≤ 1e-12 rel). Test: `tests/oracle/test_config.py::test_compute_polydisperse_distribution`, `test_reset_microbubble`.

## B-32 — MATLAB `sum` of a vector differs from NumPy's pairwise sum in the last bits (observation, within class)
- Where: `P/sum(P)` in `compute_polydisperse_distribution` and wherever PROTEUS sums vectors.
- Symptom: `sum` of the 1001-element distribution differs from `np.sum` by 1.4e-14 abs (1e-16 rel).
- Handling: observation only (developer policy 2026-11-22: no replication of MATLAB's summation order, no `numerics.sum`). Within the 1e-12 class.

## B-33 — SciPy reads MATLAB's 0-byte `[]` matrix element as 1×0; MATLAB loads 0×0 (workaround)
- Where: `GUIfunctions/tissue_properties.mat` (`properties_name{2,5}`), written by MATLAB on Windows in 2022; older MATLAB versions write `[]` inside cells/struct fields as a miMATRIX element of 0 bytes. R2025a writes a full header instead.
- Workaround: `matfile._zero_byte_elements` walks the v5 element tree, finds 0-byte elements and sets them to 0×0 double. Tests: `tests/unit/test_config_matfile.py::test_zero_byte_empty_element`, `tests/oracle/test_config.py::test_loadmat_shipped_files`.

## B-34 — empty char arrays lose their size in the value tree (wontfix)
- Where: `pyproteus.config.matfile`, models, JSON.
- Behaviour: `''` (0×0), `zeros(1,0)` char and `char(zeros(0,3))` all become `""`. MATLAB code tests them with `isempty`/`strcmp`, which treat them alike; PROTEUS never relies on the size of an empty char.
- Also: an empty (0-element) struct array without fields saved in v5/v6 loads as an empty cell (SciPy cannot tell them apart); v7.3 gives an empty `StructArray`. PROTEUS never writes such values.

## B-70 — linear interp1/griddedInterpolant next to Inf/NaN sample values gives NaN where MATLAB gives a number (accepted, D-14)
- Where: `pyproteus.numerics.interpolation._linear` (plain blend `v0*(1-t) + v1*t`).
- Symptom: on an interval with an Inf or NaN end value, a query on a node gives NaN (`0*Inf`, `0*NaN`), e.g. `interp1([0 1 2],[1 Inf 3],0)`: MATLAB 1, pyproteus NaN. Likewise a flat segment of infinities queried on a node or extrapolated, and ±Inf queries on such an interval (`[Inf Inf]` at `Inf`: MATLAB Inf, pyproteus NaN). Finite data are unaffected (±Inf queries on finite data match MATLAB).
- Cause: MATLAB's handling was found by black-box probing; the special cases reproducing it were removed under D-14 (no documented semantics).
- Impact: none known; PROTEUS interpolates finite tables.
- Test: `tests/oracle/test_numerics_interp.py::assert_linear` (such queries must be MATLAB's value or NaN), `tests/unit/test_numerics.py::test_interp1_flat_and_nonfinite_neighbours`.

## B-71 — pchip next to NaN or ±Inf samples: NaN where MATLAB sometimes gives a number or ±Inf (accepted, D-14)
- Where: `pyproteus.numerics.interpolation.pchip_slopes` (NaN secant → NaN slopes at its nodes).
- Symptom: `griddedInterpolant(x, v, 'pchip')` with a NaN in `v` gives NaN on the intervals next to the NaN sample. MATLAB R2025a gives NaN there in some cases and a number in others (e.g. `x = 0:5`, `v = [NaN 5 4 3 2 1]` at 1.5: MATLAB 4.625, pyproteus NaN; `v = [NaN 1 2 3 4 5]` at 1.5: both NaN). With ±Inf samples, all three pchip APIs (`interp1`, `pchip`, `griddedInterpolant`) can give NaN where MATLAB gives ±Inf or a number (Inf - Inf in the slopes/coefficients), e.g. `interp1([0 1],[-3 Inf],[0.5 -1],'pchip')`: MATLAB `[Inf -Inf]`, pyproteus NaN (MATLAB's own `pchip()` also gives NaN there). A reviewer sweep of 3000 random cases found pyproteus never returns a number where MATLAB returns NaN, never a wrong Inf sign, and agrees at the float class wherever both are finite.
- Cause: MATLAB's NaN/Inf slope handling is undocumented; replicating it would need probing (D-14). Plain IEEE propagation is used instead.
- Impact: none known; PROTEUS interpolates finite tables.
- Test: `tests/oracle/test_numerics_interp.py::test_pchip_nonfinite_values` (`assert_value_or_nan`), `tests/unit/test_numerics.py::test_pchip_complex_and_nonfinite_values`.

## B-52 — MATLAB and NumPy elementary functions need not round identically (observation only)
- Where: transcendental functions (`cos`, `sin`, `exp`, `log`, `power`) in MATLAB vs NumPy.
- Observation: their last bit can differ between the two environments, so ported formulas are not expected to be bit-identical to MATLAB.
- Impact: ~1 ulp per operation, far inside the tolerance classes (D-12/D-13/D-14).
- Action: none; no code acts on this.

## B-110 — `VOXELISE` extends the grid along one axis only (quirk, reproduced)
- Where: `VOXELISE.m`, "Check that the output grid is large enough to cover the mesh" (`if ... elseif ... elseif`).
- Behaviour: when the mesh extends beyond the grid, a grid line at the mesh bound is added (and cropped afterwards) only along the first traced axis that needs it; the other axes are left short. The extra line only changes which neighbouring rays the odd-crossing corrections see.
- Handling: reproduced in `pyproteus.geometry.voxelisation.voxelise`; `test_mesh_larger_than_grid` (`xyz`, `yz`, `z`) agrees exactly. Irrelevant for PROTEUS, whose grids contain the vessel.

## B-111 — `VOXELISE` drops facets with a projected area below an absolute 1e-14 (quirk, reproduced)
- Where: `VOXELISEinternal`, `if abs(planecoC) < 1e-14, planecoC = 0`.
- Behaviour: the threshold is in the mesh's length unit squared (m² in PROTEUS, after `STLunit` scaling), so facets with a projected area under ~5e-15 m² give no crossing; the ray becomes odd and is filled from its neighbours. Unit-dependent, but such a facet is almost never crossed by a ray.
- Handling: reproduced (same threshold). Candidate for a relative threshold after parity.

## B-112 — default settings voxelise the mouse brain arteriole to an empty mask (observation)
- Where: `define_medium` with `make_default_settings(PATHS, 'mouse_brain')`: grid spacing c/(f0·6) ≈ 103 µm; the arteriole's bounding box is 0.3 × 0.3 × 1.2 mm with vessels thinner than a voxel.
- Behaviour: MATLAB and pyproteus both give 0 vessel voxels (the renal tree gives 4710 of 23.7 M). The default mouse-brain simulation has no vessel in the medium.
- Impact: PROTEUS behaviour, reproduced. `vessel_mask`/`define_medium` now warn (`EmptyVesselWarning`, naming dx; D-15). Reported to the main session, which flags it to the developer.

## B-100 — General DAS matrix: pixel at axial coordinate −0 (observation, outside the classes)
- Where: `compute_das_matrix_general` with a pixel at `x = -0.0` exactly above an element at `x_el = 0`, `y = y_el`.
- Symptom: found by the randomised oracle test: MATLAB keeps that (pixel, element) entry, pyproteus drops it.
- Cause: `atan2(0, -0) = pi` in IEEE 754 / NumPy, so the angle exceeds the threshold. The sign of zero is not part of the D-13 classes (as B-20); not investigated further in MATLAB (D-12).
- Workaround: none needed; the randomised test normalises `-0.0` to `+0.0` (`tests/oracle/test_das.py::general_case`). A pixel exactly on an element is degenerate anyway.

## B-90 — MATLAB `VOXELISE` errors when a mesh bound is equidistant from two grid lines (observation, for M4)
- Where: `mesh-voxelisation/Mesh_voxelisation/VOXELISE.m` (`VOXELISEinternal`, `meshXminp`...`meshYmaxp = find(abs(gridCO - meshmin) == min(...))`), called by `define_medium.m` with `EmbedVessel`.
- Symptom: a facet bound exactly half-way between two grid coordinates gives two indices, and the ray loop `for loopY = meshYminp:meshYmaxp` fails with "Colon operands must be real scalars". Found with a synthetic box STL in `tests/oracle/test_medium_define.py` (faces now 0.3 dx past a node).
- Impact: real meshes rarely hit an exact tie; the M4 port should pick one index (first) and note the difference.
- Resolved (2026-11-24, PR #19): `pyproteus.geometry.voxelise` does not use this nearest-grid-line range (it never excludes a ray a facet can cross), so ties raise no error; result equals MATLAB's once the tie is broken (`test_mesh_bound_halfway_between_grid_lines`). Divergence in PARITY.md (Geometry).

## B-101 — MATLAB PROTEUS DAS time axis: depth-dependent timing error of a point scatterer (observation, open)
- Where: `delay-and-sum/initialize_das_parameters.m` / `DAS_reconstruction.m` time axis applied to RF from `main_RF` (hybrid and full paths), oracle 8d37938.
- Symptom: a small bubble on the axis is imaged off its true two-way time by ≈ −26 ns at 5 mm and ≈ +8 ns at 7 mm (16 elements, 1-mm element height, no lens, homogeneous lossless medium, 51 MHz simulation, plane wave). Across one grid cell at 5 mm it varies by ±3 ns, with a jump where the nearest grid node changes (interpolation-stencil effect, not nearest-node snapping, which would give ±35 ns).
- Known contributions, each of the size of the 4 ns Q-100 term: the bubble radiates ≈ the second derivative of the asymmetric two-way pulse (envelope peak moved by ≈ −9 ns); bubble resonance group delay (estimated +5 to +7 ns); element-height path excess (≈ +4 to +6 ns, depth dependent). The remaining depth dependence behaves like near-field/diffraction pulse-shape change (aperture near field ≈ 9 mm).
- Cause: not established; the Q-100 one-sample term (4 ns) cannot be resolved against these.
- Next: far field, several depths, a linear (density) scatterer, and the expected waveform (d²V or cross-correlation) as reference, once the hybrid path is ported (M3). Scripts: `tools/investigations/q100_run.py` (driver), `q100_point_scatterer.m`, `q100_analyse.py`.

## B-130 — End-to-end RF vs MATLAB: 1.01e-4 × max on the default case, just above the D-13 1e-4 class (closed: D-24)
- Where: `tests/oracle/test_end_to_end_rf.py` (default P4-1 settings, 6 fixed bubbles, double precision, `step_control="shared"`).
- Measured: RF 1.01e-4 × max (shared), 6.0e-5 (independent); curved C1-6D 6.0e-5 / 5.3e-5; P4-1 `no_dispersion` (5 elements) 1.00e-4 / 5.9e-5. Propagation + RF from MATLAB's own mass source: 2.2e-13, so the difference is entirely the bubble mass source (2.1–2.4e-4 × max vs MATLAB, inside the D-22 bubble class of 1e-3).
- Cause: independent ODE solvers (D-12/D-22); a 1e-4 end-to-end class is not consistent with a 1e-3 bubble class.
- Status: closed by D-24 (developer): the end-to-end RF class is 1e-3 × max|RF| (the D-22 bubble class); the propagation + RF stage stays at 1e-9 from MATLAB's mass source.

## B-170 — `run_simulation` solver `'3D'`: k-wave-python python backend, no movie (divergence)
- Where: `pyproteus.acoustic.simulation.run_simulation` (`run_simulation.m`, `sim_setup.m` `Solver = '3D'`).
- MATLAB: `kspaceFirstOrder3D` (MATLAB-native solver) with `RecordMovie` (sim_setup sets `record_movie = true` for `'3D'`).
- pyproteus: k-wave-python's `python` backend (NumPy, in-process, `alpha_mode` dropped as on every backend, D-9); `record_movie` is ignored with a warning (no movie writer). Parity is against `kspaceFirstOrder3DC` (D-10): the python backend is within the k-Wave class of it (measured 5.1e-7 full source, 4.2e-7 self-sense). MATLAB-native `3D` is not compared (it honours `alpha_mode`, B-14).
- Status: by design (D-15); PARITY.md.

## B-171 — `update_source` with a single-precision mass source: one float32 ulp (divergence)
- Where: `pyproteus.acoustic.full.update_source` (`update_source.m:27`).
- MATLAB divides the single `mass_source` by the voxel volume in single precision, then converts to double; pyproteus divides in float64. Measured differences ≤ 1.04e-7 relative (176 of 49720 values), compared at 2^-23; double mass sources agree at 1e-9.
- Status: by design (D-12, D-15); PARITY.md.

## B-172 — self-sense delta function uses the global grid's full size (quirk Q-170, reproduced)
- Where: `pyproteus.acoustic.full.compute_self_sense_pressure` (`compute_self_sense_pressure.m:35`).
- Effect: ~0.2 % on the self-sensed pressure versus the local grid's own delta function (QUIRKS.md Q-170).
- Status: reproduced (Phase A); fix proposed for after parity.

## B-173 — self-sense impulse-response mode drops the local nonlinearity (by design, D-27)
- Where: `pyproteus.acoustic.full.compute_self_sense_pressure` (default `impulse_response=True`).
- Effect: exact for `BonA = 0`; with `BonA = 6` relative difference to the strict loop 4.5e-6 at a 5.9 kPa self-sense peak, 4.7e-5 at 59 kPa (above the k-Wave class from ~10 kPa).
- Status: developer decision D-27 (default on, `impulse_response=False` for strict-parity runs); PARITY.md.

## B-174 — homogeneous self-sense option changes results (opt-in, D-27)
- Where: `compute_self_sense_pressure(..., homogeneous=True)`.
- Effect: 4.8e-3 (Inhomogeneity 0.02) and 1.2e-2 (0.05) relative to the heterogeneous crop; up to 3.8e-4 PML-reflection residual even in a homogeneous medium (20-voxel core). Off by default; RF impact to be measured in M3 wave 2.
- Cost: one Green run per distinct local medium value set. With PROTEUS's per-voxel Inhomogeneity every bubble is distinct, so the option makes as many runs as the default mode and caches one 17³ x Nt float32 tensor per bubble (~98 MB at Nt = 5000). It only pays off for piecewise-constant media; keying on background (pre-inhomogeneity) or quantized values would fix that and is proposed to the main session (changes results further).
- Status: by design (D-27).



## B-160 — `check_ground_truth_data`: no folder side effect, all mismatches listed (divergence, no result change)
- Where: `pyproteus.acoustic.setup.check_ground_truth_data`.
- MATLAB always creates the results folder and saves `FlowSimulationParameters.mat` there; its error names only the last failing check. pyproteus writes nothing unless `savedir` is given (then copies the file), raises `GroundTruthMismatch` with MATLAB's message and `.parameters` listing every mismatch. Distribution vectors are compared flattened; MATLAB would broadcast a row against a column and fail in `||`.
- Test: `tests/oracle/test_frames_setup.py::test_check_ground_truth_data` (messages and warnings identical on 16 cases, incl. exact binary ties at the 6th significant digit, 500.0625 and 500.1875: MATLAB `num2str(x,6)` and Python `%.6g` both round half to even; the test asserts the expected outcome so the tie cases cannot pass vacuously).

## B-161 — `input_handling`: start frame after end frame raises; no GPU reset (divergence)
- Where: `pyproteus.acoustic.setup.input_handling`.
- MATLAB accepts `StartFrame > EndFrame` (`main_RF` then runs no frame and saves nothing, silently); pyproteus raises `ValueError`. `end_frame = Inf` means "to the last frame", as in MATLAB. MATLAB calls `gpuDevice(n+1)` (selects and resets the GPU) for `varargin{4}`; pyproteus only sets `DeviceNumber` (passed to the CUDA binary / CuPy) and rejects negative numbers.
- Test: `test_input_handling_start_after_end`, unit `test_input_handling`.

## B-162 — `sim_setup`: binary path is the resolved file; no MATLAB path entries (divergence)
- Where: `pyproteus.acoustic.setup.sim_setup` / `make_run_config`.
- `BINARY_PATH` is the binary file found by `backends.kwave.binary_path` (MATLAB: the folder); `savedir`, `GroundTruthPath`, `MicrobubblePath` are not in `run_param` (explicit arguments instead); `GeometriesPath` only when given; extra keys `backend` ('python'/'cpp') and `device` ('cpu'/'gpu'). An unknown `Solver` raises (MATLAB fails later on the undefined `run_param`). Other fields equal (oracle test).

## B-163 — `sim_startup`: absolute run folders (divergence)
- Where: `pyproteus.acoustic.setup.sim_startup`.
- MATLAB `fullfile(PATHS.GroundTruthPath, groundtruthfolder)` concatenates an absolute `groundtruthfolder` onto the base folder; pyproteus (`Path / absolute`) uses the absolute path. Without base folders (the default), the arguments are used as given. Not oracle-tested: MATLAB's `sim_startup` runs the real `path_setup`, which creates folders in the oracle checkout.

## B-164 — RF output and medium cache formats (D-25; divergence, no result change)
- Where: `pyproteus.io.frames` (`RFWriter`, `RFFile`, `save_medium_cache`, `load_medium_cache`).
- RF is written to one HDF5 file per run, not `Frame_<m>.mat`; the k-Wave medium to `medium.h5` with a settings fingerprint, not `medium.mat`. Both MATLAB formats stay readable (oracle-tested). Deleted or replaced frames do not shrink an HDF5 file (`h5repack` compacts it). A process holding the file open blocks writes (HDF5 lock); the writer retries for `lock_timeout` seconds. One writer per file: MATLAB's several-GPUs-into-one-folder workflow (different frame ranges per process) has no HDF5 equivalent yet; D-28 (M5): one file per process (`rf_<start>-<end>.h5`), readers take a list or folder, optional merge tool. See `docs/PARITY.md`, "Run setup and run data".

## B-165 — Local failure of `tests/unit/test_kwave.py::test_cpp_binary_command_line` (open, not from this change)
- Seen only in serial runs: the same test passes under `pytest -n 6`.
- Where: the test monkeypatches `pyproteus.backends.kwave.subprocess.run` with a fake that requires `env=`; on this Mac another call goes through `subprocess.check_output` (which calls `run` without `env`) during `kspace_first_order`, so the fake raises `TypeError`. Fails with and without the sandbox; files not touched by M3-B. To check in CI and fix in the k-Wave adapter's tests (fake should accept `**kwargs`, or patch only the binary call).

## B-166 — `Continue` also skips frames already written (divergence, no result change)
- Where: `pyproteus.acoustic.setup.frames_to_simulate`, `RunSetup.replace_frames`.
- MATLAB `Continue` (`varargin{1}`) only reloads `medium.mat`; every frame of `StartFrame..EndFrame` is recomputed. pyproteus also skips the frames already in the RF file, so an interrupted run continues where it stopped. Without `Continue` the range is recomputed and replaces earlier frames, frames outside it are kept (as MATLAB's files). Test: `tests/unit/test_frames_setup.py::test_resume_through_setup_run`.

## B-150 — `update_sensor_fast.m` with a non-empty input mask: weight columns index the new points only (MATLAB bug, not reproduced)
- Where: `acoustic-module/update_sensor_fast.m` (oracle 8d37938), weights branch: `j` comes from `ismember(mask_idx_local, unique(mask_idx_local))`, i.e. positions among the nodes of the points just added, while the sensor data rows follow `find(sensor.mask)` of the whole updated mask. `update_sensor.m` uses `intersect(find(sensor.mask), ...)` (correct). The weight matrix is `max(i) × max(j)` in both, so its width also depends on the input mask.
- Symptom: weights computed onto a pre-filled mask point at the wrong sensor rows (fast) or have fewer columns than mask points (both). Never reached in PROTEUS: every call that computes weights (`define_sensor_transducer`, `define_sensor_MB`) starts from an empty mask; `define_sensor_MB_all` accumulates masks with `mask_only = true`. Also: when the fast version falls back to the loop for memory (> 2 GiB estimate) it ignores `Grid.threshold`.
- pyproteus: one implementation (`pyproteus.acoustic.update_sensor`, `update_sensor_fast` is an alias) with `update_sensor.m`'s semantics; weights always `N_points × nnz(mask)`; `update_sensor` takes `threshold` from the keyword, else `Grid.threshold`, else 4, on every path; `define_sensor_MB`/`define_sensor_MB_all` pass 4 as MATLAB (they call `update_sensor.m`, which ignores `Grid.threshold`). Same results as both MATLAB versions whenever the input mask is empty.
- Test: `tests/oracle/test_sensor.py::test_update_sensor_existing_mask` (pyproteus = `update_sensor.m`; `update_sensor_fast.m` shown to differ), `test_update_sensor` (both MATLAB versions, empty mask), `test_update_sensor_threshold`.

## B-151 — Unknown `Transmit.SeqPulse` / `Acquisition.PulsingScheme` raise (input validation, D-15)
- Where: `define_source_transducer.m` (`switch Transmit.SeqPulse`: any other string transmits on every element unchanged); `main_RF.m` (unknown `PulsingScheme` leaves `sequence` undefined, error later).
- pyproteus: `define_source_transducer` raises `ValueError` unless `SeqPulse` is one of `odd`, `even`, `all`, `plus`, `minus`, `pulse`, `full` (`SEQ_PULSES`); `pulse_sequence(scheme)` raises for an unknown scheme. Results unchanged for every valid value.
- Test: `tests/oracle/test_source.py::test_seq_pulse_semantics`, `test_pulse_sequence`.

## B-180 — `main_RF`: medium draws from an explicit stream; frames read once; first-run mask over the frames still to compute (divergence, no result change)
- Where: `pyproteus.acoustic.main.main_RF` / `prepare_simulation` (`main_RF.m`).
- MATLAB draws the medium inhomogeneity from the global stream in whatever state it is; pyproteus from `rng` (default `MatlabRNG(0)`, MATLAB's start-up stream; `rng(seed,'twister')` ↔ `MatlabRNG(seed)`). The seed goes into the medium-cache fingerprint. MATLAB reads each ground-truth frame once per pulse (twice in all); pyproteus once per pulse loop. `define_sensor_MB_all` covers the frames still to compute (B-166), not all of `StartFrame..EndFrame`: the recorded points are the same, k-Wave's field does not depend on the mask.
- `Continue` with no `medium.h5` creates (and, with `Medium.Save`, saves) the medium with a warning (MATLAB errors on the missing `medium.mat`); the fingerprint includes the seed and the stream position, so an advanced `rng` does not reuse a cache; a cache built from other settings raises `MediumCacheMismatch` (MATLAB loads it unchecked).
- Test: `tests/oracle/test_main_rf.py` (same RF as MATLAB with `rng(seed)` ↔ `MatlabRNG(seed)`), `tests/unit/test_simulators.py::test_main_rf_hybrid_resume`.

## B-181 — `hybrid_simulator`: Kramers–Kronig reference frequency = transmit centre frequency (D-23; divergence for `AttenuationB ≤ 0.9` only)
- Where: `pyproteus.acoustic.simulators.hybrid_simulator` → `run_simulation_homogeneous(..., reference_frequency=Transmit.CenterFrequency)`, both the interaction and the receive stage.
- MATLAB leaves the reference frequency undefined (NaN field) and fails for `0 < AttenuationB ≤ 1` with dispersion; for `|AttenuationB − 1| < 0.1` (`no_dispersion`) and `AttenuationB > 1` the value is unused, so results are unchanged wherever MATLAB runs. Test: `tests/unit/test_simulators.py::test_hybrid_simulator_wiring`.

## B-182 — `full_simulator`: self-sense mode and bubble step control are options (D-27, D-22)
- Where: `pyproteus.acoustic.simulators.full_simulator(self_sense=..., step_control=..., self_sense_jobs=...)`, passed through by `main_RF`.
- Default `self_sense="impulse_response"`: one impulse response per bubble per frame and pulse (a `SelfSenseCache` per `full_simulator` call), reused over the interaction iterations; `"strict"` is MATLAB; `"green"` the opt-in homogeneous Green's function (B-186). `step_control` defaults to `"independent"` (D-22); MATLAB's batches are `"shared"`.
- Measured vs MATLAB `main_RF` (bubble part, see B-184): strict / impulse response: tiny 4.0e-4 / 4.8e-4, small 1.4e-4 / 1.7e-4 (class 1e-3). Test: `tests/oracle/test_main_rf.py::test_main_rf_full`.

## B-183 — `main_pressure_field`: HDF5 output, no ground truth (divergence, no result change)
- Where: `pyproteus.acoustic.main.main_pressure_field` (`main_pressure_field.m`).
- MATLAB saves `pressure_maps.mat` (`sensor_data_xy`, `sensor_data_xz`, `Grid`) and always `medium.mat` (with `Medium.Save`). pyproteus returns a `PressureMaps` (`xy_p_max/min` `Nx × Ny`, `xz_p_max/min` `Nx × Nz`, `iy`, `iz`, grid) and writes `pressure_maps.h5` and `medium.h5`; `save=False` writes nothing. Planes as MATLAB (first index of `min |y|`, `min |z|`). Same k-Wave run as MATLAB (one `p_max`/`p_min` run on the two-plane mask), so no separate oracle test: the source, sensor and `run_simulation` are oracle-tested; unit test `tests/unit/test_simulators.py::test_main_pressure_field_tiny`.

## B-184 — End-to-end RF parity is measured on the bubble part too (test method)
- Where: `tests/oracle/test_main_rf.py`, `tests/oracle/main_rf_case.py`, shim `tests/oracle/shims/transmit_only_rf.m`.
- The element RF is dominated by the transducer's own transmit (direct cross-talk ~1e3 × the bubble echoes), so `max|ΔRF|/max|RF|` (D-24 as written) is ≤ 4.6e-7 whatever the bubbles do. The test also checks `RF − RF_transmit` of each implementation (MATLAB's transmit-only RF from the shim) against the same 1e-3 class (oracle run 2026-11-27, 77 passed): tiny hybrid 2.8e-4 (shared and independent steps), small hybrid 3.1e-4 / 1.6e-4, tiny full 4.0e-4 (strict) / 4.8e-4 (impulse response), small full 1.4e-4 / 1.7e-4; RF ≤ 4.6e-7 × max. This is the bubble mass-source class of D-22 (B-130: 2.1–2.4e-4 in M2), the transmit-only RF agrees to 3.9e-7. The bubble-bubble interaction term (`RF(N_int=1) − RF(N_int=0)`) is 2.8 % (tiny) and 3.6 % (small) of the echo, so an interaction bug would exceed the class.

## B-185 — Q-100 is an off-by-one (PPW 4/6/8 stage decomposition); the k-Wave correction itself is short by ≈ 0.05–0.1 dt (finding; fix in 1.x per D-18)
- Where: `pyproteus.reconstruction.time_to_peak` / `das_time_axis` (`DAS_reconstruction.m`, `initialize_das_parameters.m`); study `tools/m3/q100_far_field.py`.
- Method: homogeneous lossless linear medium, 8-element P4-1 (2.4 mm, height 1 mm, no lens), plane wave, scatterers on the axis at 5–23 mm (far field). Each stage against an exact homogeneous Green's-function reference, sub-sample cross-correlation: (A) transmit k-Wave run, pressure at the scatterers vs the integration points emitting the unshifted `PressureSignal`; (B) hybrid receive (gridded propagation + `compute_RF`) vs exact propagation to the integration points; (C) full receive (k-Wave from a point mass source). PROTEUS's DAS axis assumes the chain is early by `kwave = dx/(2c) + dt` (hybrid) or `+ 3/2 dt` (full) and the echo peak `timeToPeak` after the time origin, where the RF time axis is 0-based (Q-100), i.e. the peak is at `(I−1)/Fs`.
- Measured (7 depths; ± = standard error over depths, per-depth spread 1–4.5 ns from the scatterer's position in its cell). Residual DAS time error, hybrid / full:

  | PPW | dt | chain early by | `kwave` | residual with `(I−1)/Fs` | with `I/Fs` |
  |---|---|---|---|---|---|
  | 4 | 28.8 ns | 80.9 / 96.6 ns | 78.8 / 93.3 | −2.1 ± 1.0 / −3.4 ± 1.5 | −6.1 / −7.4 |
  | 6 | 19.2 ns | 53.8 / 63.3 ns | 52.6 / 62.2 | −1.2 ± 1.1 / −1.1 ± 1.7 | −5.2 / −5.1 |
  | 8 | 14.4 ns | 40.1 / 48.1 ns | 39.4 / 46.6 | −0.7 ± 0.4 / −1.4 ± 0.4 | −4.7 / −5.4 |

  The hybrid receive stage is exact to ~1 ns (gridded distances).
- Reading: the `(I−1)/Fs` residual scales with the grid (≈ −0.07 dt) and extrapolates to +0.7 ns (hybrid) / +0.5 ns (full) at dt → 0; the `I/Fs` residual extrapolates to ≈ −3.4 ns and is 12–15 standard errors from zero at PPW 8. A correction made of `dx` and `dt` terms cannot absorb a fixed 4 ns at every grid, so the extra transmit sample is an off-by-one, not a compensation. Separately, the k-Wave correction is short by ≈ 0.05–0.1 `dt`. An end-to-end DAS of an ideal reflector (echo = delayed copy of the incident pressure) shows the 3 µm shift between `I` and `I−1` exactly, but its depth trend (±15 µm from the far-field waveform and the incoherent envelope sum) is larger, which is why the stage decomposition decides.
- Proposed (1.x, D-18; not applied): `timeToPeak = (I−1)/Fs` with `V_ref` components resampled to one rate, and the k-Wave correction derived or calibrated per grid (e.g. from stage A on the run's own grid). Q-100 stays reproduced in 1.0.

## B-186 — Green's-function self-sense: RF impact (measurement, opt-in stays off)
- Where: `full_simulator(self_sense="green")` (D-27); study `tools/m3/green_self_sense.py` (full path, 8 elements, PPW 6, 8 bubbles, 2 interactions; RF bubble part vs `"strict"`).
- Measured, RF bubble part relative to `"strict"` (max over elements and time), wall time on the Mac (18 cores; partly concurrent with other runs, so only indicative):

  | Medium | `impulse_response` (default) | `green` | strict / IR / green time |
  |---|---|---|---|
  | Inhomogeneity 0.02 (GUI default) | 1.8e-4 | **1.7e-3** | 238 / 130 / 90 s |
  | Inhomogeneity 0 | 1.3e-4 | 1.3e-4 | 194 / 133 / 70 s |

- Reading: with the default per-voxel inhomogeneity the Green's-function mode leaves the 1e-3 end-to-end class (the local medium is taken homogeneous at the bubble's voxel, 4.8e-3 on the self term, M3-C), while in a homogeneous (or piecewise-constant, e.g. a uniform vessel) medium it matches the default mode. Keep it opt-in (D-27); recommended only for media without per-voxel inhomogeneity. The default impulse-response mode stays within 2e-4 of strict on the RF (the bubble ODE amplifies the 1e-6-level self-sense difference, still 5× inside the class).

## B-187 — GPU: the exact homogeneous path beats the gridded one (D-31: exact by default on GPU)
- Where: `hybrid_simulator` receive stage (`run_param.gridded = true`, from `hybrid_simulator.m`), `propagate_homogeneous` on CuPy.
- M2 cluster run (Quadro RTX 6000, single): speedup over the CPU ×8.7 gridded and ×64 exact on the 1000-bubble / 864-point benchmark; on the GPU the exact path is faster in absolute terms (the gridded kernel loops over sources in small blocks). `gridded` is a CPU speed device of PROTEUS that also rounds each distance to the time grid (±dt/2 per element, B-185 stage B).
- Decided (D-31, applied in this PR): with `DATA_CAST = 'gpuArray-*'` the receive stage uses exact distances by default (`gridded=False`), keeping `gridded=True` on the CPU and as an option; changes results by the rounding only (≤ 1 ns mean timing, per-element ±dt/2). Developer measures it with `tools/m3/gpu_medium_case.py` on the cluster before release.


## B-188 — k-wave-python's Linux k-Wave binaries need Ubuntu 22.04 libraries (cluster GPU run exits 127)
- Where: `kspaceFirstOrder-CUDA` and `-OMP` v1.4.1, auto-downloaded by k-wave-python 0.6.2 into `kwave/bin/linux`; found on the M3 medium case on the cluster (`gpu_medium_case.py run --device gpu`): `error while loading shared libraries: libhdf5_serial_hl.so.100`.
- Cause: both binaries are built on Ubuntu 22.04 and link Ubuntu's renamed HDF5 1.10 (`libhdf5_serial.so.103`, `libhdf5_serial_hl.so.100`, symbols versioned `HDF5_SERIAL_1.8.7`) and need glibc ≥ 2.35; the CUDA binary also links CUDA 13's `libnvrtc.so.13` and `libnvJitLink.so.13` (driver ≥ 580). Not a pyproteus logic bug; results unchanged.
- Fix: `tools/m3/setup_linux_libs.sh` makes a gitignored conda prefix with conda-forge HDF5 1.10.6 (same sonames, unversioned symbols: ld.so only warns "no version information available"), symlinks under the Ubuntu names, and `cuda-nvrtc`/`libnvjitlink` for CUDA 13.0; wrappers `tools/m3/bin/kspaceFirstOrder-{OMP,CUDA}` put it on `LD_LIBRARY_PATH` (Linux twin of D-10). `gpu_medium_case.py run` uses them on Linux when the prefix exists; `_run_cpp` adds a hint to the error when the loader cannot find a library. `prepare` now resolves FOLDER to an absolute path (MATLAB's cwd differs). Tests: `test_missing_shared_library_error_points_to_setup`, `test_linux_wrapper_execs_named_binary_with_libs`.
- Cluster rerun: libraries load, then HDF5 aborts (`Headers are 1.10.7, library is 1.10.6`, SIGABRT); conda-forge has no 1.10.7, and 1.10.6/1.10.7 share sonames and ABI, so the wrapper sets `HDF5_DISABLE_VERSION_CHECK=2` (an existing value wins).
- Review: the whole prefix `lib` goes on `LD_LIBRARY_PATH` (conda's newer libstdc++/libgomp shadow the system ones); a symlink-only shim was rejected because `$ORIGIN` would then point at the shim and HDF5's own deps (openssl 1.1, libcurl) would not resolve.
- Confirmed on the cluster (2026-11-30): with the wrappers both binaries run; medium case GPU vs CPU 6.2e-7 (after B-189). A cluster with glibc < 2.35 or an older driver cannot run these binaries at all (would need a container or a k-Wave build from source).

## B-189 — `main_RF` hybrid on GPU: CuPy receive pressure passed to `np.asarray` (cluster TypeError)
- Where: `acoustic/main.py` `main_RF`, `sensor_data = {"p": data_trans["p"] + np.asarray(sd["p"])}`; with `Solver = '3DG'` (`DATA_CAST = 'gpuArray-single'`) `hybrid_simulator` returns the receive pressure as a CuPy array (MATLAB: a gpuArray), and CuPy refuses implicit conversion. Found on the M3 medium case on the cluster right after B-188.
- Fix: `to_numpy(sd["p"])` (MATLAB `gather`); `compute_RF` moves it back to the device for `DATA_CAST_RF = 'gpuArray-*'` as before. Results unchanged.
- Test: `test_main_rf_gpu_path_end_to_end` runs `main_RF` with Solver 3DG on the tiny case, k-Wave on the in-process CPU backend and the CuPy stand-in for propagation and RF; RF equals the CPU run within 1e-5 × max (fails with the TypeError before the fix). The earlier CuPy tests covered `propagate_homogeneous`/`compute_RF` alone, not `main_RF`.

## B-190 — GPU vs CPU bubble part 1.3e-4 on the medium case: float32 RF floor (finding; class open)
- Where: `tools/m3/gpu_medium_case.py compare`, cluster 2026-11-30 (Quadro RTX 6000, hybrid, exact receive both devices). Total RF 6.2e-7 × max (class 1e-5); transmit-only RF 5.9e-7; bubble part (RF − transmit-only RF, relative to its max) 1.26e-4 (frame 1), 1.03e-4 (frame 2); max|RF| / max|bubble| ≈ 750–820.
- Reading: `rf.h5` and the transmit-only RF are float32 (`DATA_CAST_RF 'single'`, as MATLAB); the bubble part is a difference of four float32-rounded arrays, each rounding up to eps/2 × 800 ≈ 5e-5 of max|bubble|, so up to ≈ 2e-4 in all; the GPU/CPU transmit difference (5.9e-7 × max|T| ≈ 5e-4 of max|bubble|) also cancels only partly between the main_RF and the transmit-only runs (different time windows). 1.3e-4 is within that floor: no sign of a CPU/GPU difference in the bubble path, but it cannot be measured below ~1e-4 this way.
- Open (main session): the GPU-vs-CPU class of the bubble part is not defined; the script passes it at D-24's 1e-3 (the MATLAB bubble-part parity reached ≤ 4.8e-4, B-184). A tighter check would need double RF (`DATA_CAST_RF 'double'` on both devices) or the bubble mass sources/receive pressure compared before RF.

## B-200 — `ode23` event semantics: sign changes incl. to/from zero (behaviour as MATLAB, documented)
- Where: `pyproteus.numerics.ode23` (`Events`), used by M4 streamlines (`exitVesselFcn`: voxel index > 0 inside, 0 outside, a piecewise-constant event function).
- Found by the oracle: MATLAB reports a 0 → nonzero transition as an event (`step-event-backward-tspan`: g goes 0 → 1, MATLAB stops at the jump), so an event is a change of sign (−1, 0, +1) between step ends, direction = sign of that change along the integration; an event function exactly zero at `t0` fires when it leaves zero but does not stop the integration (`zero-at-t0`), while a terminal event later in the first step does stop (`terminal-in-first-step`). Implemented that way.
- Own choices: location by Illinois regula falsi with a bisection safeguard (piecewise-constant g converges to the jump, `te` = bracket end with the new sign, `16 eps` bracket); a component that reaches exactly 0 through an event and goes on to the opposite sign is one crossing, going back is a new event (e.g. re-entering a vessel). Not compared with MATLAB (needs an exact zero at a step end).
- Tests: `tests/oracle/test_ode23.py::test_events_match_matlab` (11 cases incl. voxel exits), unit `tests/unit/test_ode23.py`.

## B-201 — `ode23` safety factor 0.8, not ode45's 0.9 (finding, design choice)
- Where: `pyproteus.numerics.ode23` step controller.
- With 0.9 the global error against the DOP853 reference was systematically ~1.4× MATLAB's (≈ 12 % fewer steps) and two oracle cases left the D-13 class vs the reference. 0.8 is one of the standard factors in Hairer, Nørsett & Wanner §II.4; with it the errors vs the reference are ≤ 85 % of the bound. No other controller constant was changed.

## B-202 — eps-sized last step after accumulated round-off (fixed)
- Where: step landing rule (`1.01·h ≥ remaining` and `remaining ≤ MaxStep`), `numerics.ode45` and `numerics.ode23`.
- Symptom: with steps of exactly `MaxStep` (e.g. constant RHS, `InitialStep = MaxStep = 0.1` on `[0, 1]`) the sum 0.1 × 10 falls 1e-16 short of `tf`; the remaining distance exceeds `MaxStep` by an ulp, the step is not the landing step, and a 1e-16 last step follows: the output has `tf` twice (to print precision).
- Fix: also land when the leftover would be below the smallest step (`MaxStep` exceeded by < `hmin`), in `numerics.ode23`, `numerics.ode45` and `microbubble.solver.dopri5_batch` (developer, PR #43). Tests: `test_no_eps_sized_last_step` in `tests/unit/test_ode23.py` and `test_ode45.py`.

## B-203 — `ode23` oracle cases: 10·RelTol class only for well-conditioned problems (test design)
- Where: `tests/oracle/test_ode23.py` case list.
- A 3rd-order method accumulates more global error than ode45: on a growing mode (λ = 17 integrated backwards over 3 s) and a 4.8-period rotation at RelTol 1e-6, MATLAB's own ode23 is 5× and 3× outside the D-13 bound against the reference. Those cases were shortened (λ ≤ 5 over 1.5 s; ω = 6 over 1 s); pyproteus vs MATLAB stays ≤ 21 % of the bound on all cases. PROTEUS streamlines run at the default RelTol 1e-3 with `MaxStep` below a voxel transit, where the voxel cases sit well inside the class.

## B-204 — PROTEUS ode23 settings are coarse on nearest-voxel fields (finding)
- Where: streamline integration at PROTEUS settings (`RelTol` 1e-3 default, `MaxStep` ≈ half a voxel transit from `get_step_size`), `numerics.ode23`/`ode23_batch` and MATLAB `ode23` alike.
- Measured on the synthetic voxel tube (Poiseuille + swirl, 2000 bubbles): against the exact solution (`numerics.cell_crossing`), 132 bubbles (6.6 %) leave the domain more than 1 ms late, worst 23 ms and 2 voxels in position. The error test only sees steps that straddle a velocity jump, so it does not bound the trajectory error. Tightened ode23 (`RelTol` 1e-9, `MaxStep` 1e-4) converges to `cell_crossing` within 5e-9 s.
- On converging faces (sliding) ode23 needs ~1/RelTol steps: 6730 steps at 1e-4, against 10 face crossings for `cell_crossing` (`tests/unit/test_tracers.py::test_converging_face_slides_filippov`).
- Consequence (D-32): parity runs reproduce PROTEUS including this error; `cell_crossing` is the accurate option for the steady nearest-voxel field.

## B-210 — PROTEUS `randi_weighted` needs the Curve Fitting Toolbox (`subplus`); pyproteus has no such dependency (difference)
- Where: `streamline-module/private/randi_weighted.m:11` (`find(subplus(Pcml - x),1)`), used by `draw_start_position` for the inlet density.
- Symptom: without the toolbox licence MATLAB errors with "subplus requires Curve Fitting Toolbox" (here: the oracle MATLAB lacks it).
- Port: `pyproteus.flow.randi_weighted` is a binary search on the cumulative sum (`searchsorted(..., side="right")`, the first entry above the uniform draw); same draws as MATLAB for the same uniform stream. Oracle tests use the test-only shim `tests/oracle/shims/subplus.m` (`max(x,0)`, documented definition). D-15.
- Test: `tests/oracle/test_flow.py::test_randi_weighted_same_stream`, `test_draw_start_position_same_stream[True-*]`.

## B-211 — grid → cell lookup is a sorted-index search, not a sparse vector (design change, same results)
- Where: `pyproteus.flow.vessel.VesselGrid` / `get_vtu_indices` vs `load_vessel_data.m` (`Grid.vtu_indices = sparse(ind, 1, 1:N, NX*NY*NZ, 1)`) and `get_vtu_indices.m`.
- Change (D-15): keep the sorted linear indices of the occupied cells and their list index; look queries up with `searchsorted`. Memory ∝ number of cells instead of the bounding-box voxel count; no SciPy sparse; results identical on every grid node and query tested (ties at .5, outside, NaN/±Inf).
- Conventions: 0-based list index, `-1` outside (MATLAB: 1-based, `0`). `exit_vessel_fcn` still returns MATLAB's value (1-based index, zero outside) because the ODE event needs a zero crossing.
- Two cells on one grid point: MATLAB `sparse` silently adds their indices (a meaningless index); `build_vessel` raises `ValueError`.
- Test: `tests/oracle/test_flow.py::test_load_vessel_data`, `test_get_vtu_indices_and_velocity`, `test_exit_vessel_fcn`; `tests/unit/test_flow.py`.

## B-212 — `vtu.mat` v7.3 is read with h5py, only the first cell vertex (design change, same results)
- Where: `pyproteus.flow.matfile.read_vtu_mat` vs `load_vessel_data.m` (`load(filename,'vtuStruct')`).
- PROTEUS loads the whole struct (points, all cell vertices, every cell field; 0.7 GB renal tree, 2.8 GB mouse brain on disk). pyproteus reads `points`, the velocity field and only row 0 of `cells` from the HDF5 file (MATLAB arrays are stored transposed). Small v5 files (the synthetic test file) go through SciPy.
- D-15 proposal (not built): a direct VTU reader (meshio) would remove the `vtu2matlab` step (alphaShape, vtkToolbox, MATLAB) and the 2.8 GB `.mat`; cell connectivity and `cellData` come straight from the `.vtu`. Needs only `meshio`; the zero-velocity filter and grid construction in `build_vessel` stay as they are.


## B-220 — meshio `TimeSeriesWriter` writes the HDF5 file into the working directory (tooling quirk)
- `TimeSeriesWriter(path)` creates `<stem>.h5` relative to the cwd, not next to the XDMF file, and references it by bare name. A file written elsewhere is unreadable by any reader that resolves paths against the XDMF location. Tests `chdir` into `tmp_path`. Reading is unaffected (meshio resolves relative to the XDMF).

## B-221 — meshio XDMF reader needs a `<Time>` per step and ignores `TimeType`/hyperslab time lists (limitation)
- `TimeSeriesReader.read_data` raises if a step has no `<Time Value=...>`; time given as a `TimeType="List"` or an `Information` element is not supported. `read_flow_source` raises a clear `ValueError` naming the step. Not seen in dolfinx/ParaView exports; add an own parser (h5py + ElementTree) only if a real file needs it.

## B-222 — meshio reads whole datasets per step, no spatial slicing (design limit)
- `read_data(k)` reads each attribute dataset completely (`f[()]`) and re-reads nothing else, so memory per call is one step (as intended). A step stored as many small spatial chunks decompresses slowly; whole-step chunking is the recommended layout. Points/cells are read once and kept in `FlowSource`. Revisit with an h5py slice reader only if profiling on a real series shows a cost.

## B-230 — `backpropagation`: the batch integrators have no last step, so `end_velocity` is estimated differently (design difference)
- PROTEUS takes `end_velocity` from the last two `ode23` outputs (finite difference over the final step, which depends on the step sequence and ends on the event interpolation). `ode23_batch`, `cell_crossing` and `rk4_cfl` return only the output grid and the exit point, so `backpropagation(integrator=...)` uses the mean in-vessel velocity at the six axis neighbours (± one cell) of the exit point. Only the direction of the mean is used (inlet normal), and the oracle test checks axis, sign and 20 % magnitude of the mean for the serial path. Serial `ode23` keeps the finite difference.

## B-231 — acquisition times of PROTEUS must be increasing in (frame, pulse) order (limitation, as PROTEUS)
- `generate_streamlines.m` passes the `NPulses×NFrames` times in column-major order (pulses of a frame first) to `ode23`, which needs a monotone `tspan`. With `NumberOfPulses · TimeBetweenPulses ≥ 1/FrameRate` MATLAB errors inside `ode23`; `generate_streamlines` raises a `ValueError` naming the condition before integrating.

## B-232 — `generate_streamlines`: one extra start-position draw per bubble (quirk, kept for the random stream)
- After the last streamline segment MATLAB still draws a new inlet position (`track_bubble`, line 279) that is never used. The serial path (`integrator="ode23"`) draws it too, so `MatlabRNG(seed)` stays in step with `rng(seed)` for the following bubbles; the batch integrators don't (their stream is not PROTEUS' anyway).


## B-225 — mesh-backed fields: the flow domain is the mesh, not `v ≠ 0` (design difference; PROTEUS path unchanged)
- Where: `pyproteus.flow.mesh.MeshFlowField`, `flow.resample.resample_to_grid`, `flow.field.GridFlowField(inside_mask=...)` vs `load_vessel_data.m` (drops zero-velocity cells, so a wall cell is a hole).
- New backends (D-15 additions, design note §8 decision 5): every mesh cell is inside, including wall cells with zero velocity; velocity is 0 outside. `resample_to_grid` takes the domain from mesh containment and stores it as an explicit `inside_mask` on the `GridFlowField` (all inside nodes are cells, zero velocities included). `GridFlowField(vessel, grid)` without a mask is unchanged (PROTEUS rule, `test_flow.py` untouched).
- Effect: bubbles near walls stay in the domain on the new backends where PROTEUS would restart them; only when a run selects a mesh backend [R].
- Caution for wiring the tracking: a resampled `vessel` (`resample_to_grid`) lists zero-velocity wall nodes as cells, so `draw_start_position` on it could seed bubbles in walls and `get_step_size`'s percentile could pick speed 0. Use an explicit inlet and a step size from nonzero speeds when the streamlines run on resampled fields.
- Test: `tests/unit/test_flow_mesh.py::test_wall_cells_with_zero_velocity_are_inside`, `test_resample_concave_domain_uses_containment_not_velocity`, `test_grid_flow_field_mask_validation_and_default`.

## B-226 — point location on unstructured meshes: bucket grid, no Delaunay; tolerance and tie rule (design)
- Where: `pyproteus.flow.mesh.UnstructuredMesh.locate`.
- `scipy.spatial.Delaunay.find_simplex` re-triangulates the vertices and fills concave regions (an L-shaped domain: about half of the notch is "inside"), so it is not used. Instead: multi-level uniform bucket grids over the cell bounding boxes (level size `b0·4^L`, `b0` = median cell size, a cell goes to the level nearest its size: bounded work for any size ratio), sparse CSR buckets (memory ∝ cell-bucket overlaps, not the bounding box), bounding-box prefilter, exact test vectorised over (point, candidate) pairs: barycentric with precomputed inverses on tetrahedra, Newton (≤ 20 iterations, step ≤ 1e-10, local coordinates) on hexahedra/wedges.
- Inside = reference coordinates within `tol` = 1e-10 of the element: faces, edges, vertices are inside. Several containing cells (shared faces): the deepest one, depths within `tol` count as 0 so a point on a shared face goes to the lowest cell index (deterministic also on oblique faces; cell data on a face takes the lower cell's value). Degenerate cells (|det| ≤ 1e-12·scale³, needles with aspect > ~1e6) never contain; Newton non-convergence counts as outside (seen only for points outside a cell where the extrapolated map folds). NaN/±Inf query points are outside; non-finite cell vertices raise.
- Limits: candidates per query grow with aspect × obliquity for tilted anisotropic cells (bounding boxes; boundary-layer prisms on a curved wall); a domain/cell size ratio > 2^20 clips the bucket size (keys within int64) and makes queries slow there. Locate batches are split so that ≤ 4e6 (point, candidate) pairs are in memory; the build refuses > 5e7 cell-bucket entries. A one-entry cache returns the previous `Location` for an identical batch of ≤ 16 points (velocity + inside in one integrator step).
- Measured (M-series Mac): 1e6 tetrahedra build 0.9 s, 1e6 queries 2.5–4 s (tets/hexes), one point ≈ 50 µs per call (the serial integrator calls it per step; batch calls are the fast path).
- Test: `test_flow_mesh.py::test_irregular_delaunay_mesh_against_find_simplex` (independent locator on a convex random mesh), `test_concave_l_domain`, `test_anisotropic_cells` (100:1), `test_multiscale_graded_mesh_levels_and_brute_force` (100:1 size grading), `test_points_on_faces_edges_vertices`, `test_outside_points`, `test_speed_1e5_points_on_1e5_cells`.

## B-227 — cell types: curved `tetra10` is rejected (limitation; `pyramid` added in W2-G)
- Where: `pyproteus.flow.mesh.CELL_NODES`.
- Supported: `tetra`, `hexahedron`, `wedge` (linear/trilinear/linear×linear interpolation of point data) and straight-edged `tetra10` (quadratic, the Taylor–Hood P2 velocity; mid-edge nodes must sit at edge midpoints in VTK/meshio order, which also catches a foreign node order). Curved `tetra10` raises `ValueError`. 2026-11-30 (W2-G): `pyramid` supported with VTK's collapsed-hexahedron functions (linear fields exact; the map is singular at the apex itself, where Newton does not converge and the point is reported outside; test `test_pyramids_of_a_cube`).
- Test: `test_flow_mesh.py::test_tetra10_quadratic_poiseuille_exact`, `test_curved_tetra10_rejected`, `test_errors`.

## B-228 — mesh and resampled fields interpolate differently from the PROTEUS nearest voxel (difference, new backends only)
- Where: `MeshFlowField` (point data: shape-function interpolation; cell data: piecewise constant), `resample_to_grid` (nearest voxel of side `h` on top of the mesh field).
- Point data reproduce linear fields to 1e-12 (quadratic on `tetra10`); cell data equal PROTEUS' constant-per-cell model. The resampled field adds an error ≤ `|∇u| h √3/2` and moves the boundary by up to `h √3/2`; memory ∝ bounding box / h³ (1 byte per node for the mask, ~64 bytes per inside node). On the synthetic pipe (cubic cells, cell data) the mesh field, its resampling at the cell size and `GridFlowField` agree exactly away from voxel faces. Selecting either backend changes results vs PROTEUS [R]; the PROTEUS path is unchanged.
- Test: `test_flow_mesh.py::test_mesh_and_resample_agree_with_grid_flow_field_on_synthetic_pipe`, `test_resample_matches_mesh_within_h`.

## B-229 — `TimeInterpolator`: period convention, C⁰ in time, out-of-range times raise (design)
- Where: `pyproteus.flow.timefield.TimeInterpolator`.
- Linear in time between stored steps, LRU window of 2 lazily loaded steps (`load(k)` returns a velocity array on a fixed `UnstructuredMesh`, located once per call, or any steady `FlowField`). Periodic: `period=None` means the last stored step is the cycle end (same state as step 0, `period = t_last − t0`); `period > t_last − t0` adds the closing interval back to step 0 (cycle stored without its end point). Non-periodic: `ValueError` outside `[t0, t_last]` (no silent clamping). One step = steady. The velocity is only C⁰ at stored steps: cap the integrator step at a fraction of the data step and restart at step boundaries (design note §4) when wiring the tracking.
- Test: `test_flow_mesh.py::test_time_interpolation_linear_exact_steps_and_laziness`, `test_time_interpolation_periodic_wrap`, `test_time_interpolation_over_flow_fields_and_single_step`.

## B-233 — `ode23` exit point at exactly an acquisition time is dropped (measure-zero difference)
- `_ode23_serial` removes the event row from the output; MATLAB's `intersect(t, acquisitionTimes)` would keep it if `te` equals an acquisition time bit for bit. Not reachable in practice (`te` is a located root). The failed-integration branch of `generate_streamlines` only fires for the batch integrators (`ode23` raises).

## B-240 — `rk4_cfl` crawls when a stage leaves the domain (fixed in `rk4_cfl`, 2026-11-30)
- Where: `pyproteus.numerics.tracers.rk4_cfl` with a field that is 0 outside (every `FlowField`), near an outlet.
- Symptom: a bubble one step from the outlet took millions of tiny steps (one `rk4_cfl` call ran for minutes).
- Cause: RK4 stages past the boundary see velocity 0; the step control reads that as a steep velocity gradient (`h * L > cfl`) and rejects the step down to `hmin`, so the exit event never fires.
- Workaround: `flow.trajectories` evaluates outside stage points at the closest point just inside the boundary (continuous extension); the exit event then fires normally. Fix (m4/flow-followups): `rk4_cfl` accepts a step whose end or last stage point crosses a terminal event once it is ≤ cfl/4 cells; that step follows the start velocity (Euler, linear interpolant for the event), exit accurate to O((cfl/4·cell)²L). The engine workaround was removed. Tests: `test_tracers.py::test_rk4_exit_with_zero_velocity_outside_does_not_crawl`, `test_rk4_exit_accuracy_in_accelerating_flow`.

## B-241 — VOXELISE misses grid rays through mesh edges or vertices (observation)
- Where: `pyproteus.geometry.voxelise` (port of `VOXELISE.m`) used by `Boundary.vessel_mask(method="voxelise")`.
- Symptom: on a flow mesh whose nodes lie on a grid line (y = 0 through the pipe nodes), that whole line is outside; 4 % of the grid wrong on the test pipe.
- Cause: a ray through a shared edge is counted ambiguously; the same in MATLAB (parity path unchanged).
- Workaround: `method="locate"` (exact point location, slower) or a grid not aligned with mesh nodes. Test: `test_vessel_mask_from_mesh` (shifted grid; locate vs voxelise ≥ 99.5 %).

## B-242 — `draw_random_radii` fails for a single-radius distribution (workaround)
- Where: `pyproteus.flow.sampling.draw_random_radii` (port; `interp1` needs two points after `unique` of the cdf). MATLAB's `interp1` errors as well.
- Workaround: `flow.trajectories.draw_random_radii` returns the radius directly when one probability is non-zero; the port is unchanged.

## B-243 — meshio 5.3.5 cannot read back its own ASCII `gmsh22` file with vector point data (upstream)
- Symptom: `ValueError: cannot reshape array of size 1` in `meshio/gmsh/common.py`. Binary `gmsh22` and Gmsh 4.1 files read fine. Test writes binary (`test_gmsh_physical_groups`).

## B-244 — flow-based inlet/outlet detection: cap rim triangles with zero flux (fixed)
- Where: `flow.boundary.build_boundary`.
- Symptom: a cap triangle whose three nodes lie on the no-slip rim has u·n = 0 and was labelled wall.
- Fix: open patches grow over edge-adjacent coplanar (normals within ~2.5°) untagged triangles. When the user gives `inlets=`/`outlets=`, untagged faces outside them are walls (no flow detection). Test: `test_pipe_inlet_outlet_detected`.

## B-245 — OpenFOAM reader scope (limitation)
- Where: `flow._openfoam`. ASCII `polyMesh` (plain or `.gz`, `faceList` and `faceCompactList`); binary cases raise with a hint (`foamFormatConvert -ascii` or `foamToVTK`). Cells rebuilt from faces as tetra/hexahedron/wedge/pyramid; general polyhedra raise (D-33). The `0/` directory is skipped when later times exist (initial conditions). Fields are cell data (piecewise constant on the mesh). Incompressible solvers store kinematic pressure p/ρ: set `Placement(pressure_scale=ρ)`. Cell reconstruction is a Python loop (~1 M cells/20–60 s, not profiled on large cases).

## B-246 — SimVascular sample: one saved step only (observation)
- Where: svMultiPhysics `tests/cases/fluid/pipe_RCR_3d` (BSD-3-Clause, downloaded with the developer's OK to `PYPROTEUS_FLOW_SAMPLES_PATH`, default `~/.cache/pyproteus/flow-samples`).
- The public svMultiPhysics test cases keep one result step (`result_002.vtu`); no small public unsteady SimVascular series was found (Vascular Model Repository results are not scriptable). The unsteady validation is the synthetic Womersley series; the real case checks the format (faces via `GlobalNodeID`, time step from `solver.xml`, cm-g-s placement), boundary roles and tracking. At step 2 the inlet and outlet fluxes differ by 15 % (start-up transient in the data, not the reader). Test: `test_svmultiphysics_pipe_sample` (skips without the sample).
- Update 2026-12-16: VMR results can be downloaded by script and come as one multi-step VTU per simulation (B-333); pulsatile validation on VMR 0140_H_CORO_KD in `docs/dev/flow-pulsatile-validation.md`.

## B-247 — re-entry into reversed inflow loops (fixed; reviewer finding)
- Where: `flow.trajectories` / `flow.seeding.InletInjector` when the total inlet inflow is ≤ 0 at the exit time (pulsatile flow reversal).
- Symptom: the bubble is injected where the inlet flow points outwards, exits at once and is re-injected: thousands of re-entries per bubble and interval.
- Fix: re-entries per bubble per frame interval are capped (`max_reentries=10`); past it the bubble is held for the rest of the interval (counted in `stats["frozen"]`, warning). The injector warns once when it falls back to static weights. Physical fix later: a re-entry delay until inflow resumes (`Reentry.delay`). Test: `test_reversed_inflow_does_not_cascade`.

## B-248 — period detection of a stored cycle is a heuristic (design)
- Where: `flow.model.MeshSeriesField._detect_period` (`periodic=True, period=None`).
- Rule: step 0 vs the last step (cycle stored with its end point) against step 0 vs the quadratic extrapolation of the last three steps (stored without it); the closer wins, a warning when within a factor 2. Coarse series (≲ 10 steps per cycle) or cycles starting in a flat phase can be ambiguous: pass `period=`. Tests: `test_period_detection_tolerates_imperfect_cycles`, `test_periodic_detection_and_series_limits`.
- Also from the review: open-patch growth now only takes rim triangles between an opening and a surface bend, so a port in a flat wall does not swallow the wall (B-244, `test_port_in_flat_wall_is_not_swallowed`); one-sided overrides warn; SimVascular `GlobalNodeID` bounds checked; OpenFOAM kinematic pressure warned; a passed `Generator`'s state is recorded in `seeds`. Not changed (documented): the CFL length is the start cell's shortest edge per frame interval (graded meshes: `cell_size="min"` or a length); OpenFOAM cell data stay piecewise constant (no cell-to-point averaging yet).

## B-260 — no Python way to derive the run settings (fixed)
- Where: `config.default_settings()` → `main_RF`. Symptom: the defaults lack `Geometry.Domain` limits, `SimulationParameters.SamplingRate`/`GridSize`, `Transmit.Delays`/`Apodization` (MainGUI `updateParameters` + `write_to_file` computed them); every oracle case got them from MATLAB.
- Fix: `pyproteus.config.update_derived_settings(settings)` (`compute_simulation_domain`, `update_simulation_parameters`, grid size, delays); `tests/oracle/test_derived_settings.py` compares with MATLAB (domain, vertices, centre, sampling rate, grid size, delays).

## B-261 — pipeline bubble-part error close to the class limit (open, informative)
- Where: `tests/oracle/test_pipeline.py`. Pulse inversion, 9–10 bubbles, `step_control="shared"`: bubble part (RF − transmit-only RF) differs by 4.2e-4 … 8.8e-4 of its maximum (class 1e-3, D-24); the tiny/small M3 cases gave 1e-4–3e-4. Total RF error 2.6e-7. The test gates at 1e-3; a different box or seed may exceed it (hypothesis: the pulse-inversion difference of ~10 echoes concentrates the D-22 per-bubble class).

## B-262 — `default_settings()` fails when `pyproteus.medium` is imported first (fixed)
- Symptom: a fresh process running `from pyproteus.config import default_settings; default_settings()` raised `ImportError: cannot import name 'define_medium' from partially initialized module` (`reset_medium` → `pyproteus.medium` → `define_medium` → `pyproteus.acoustic` → `acoustic.main` → `pyproteus.medium`). Only worked after `import pyproteus.acoustic`.
- Fix: `medium/define.py` imports `acoustic._struct` inside `define_medium`. Covered by `test_default_settings_in_fresh_process` (subprocess).

## B-280 — TOML writes leaves before sub-tables, so struct field order changes (accepted)
- Where: `config.toml_io`. A TOML table needs its plain keys before its sub-tables, so `Microbubble` (`Type, Number, Advanced, Gas{...}, ThermalModel, ...`) is written as `Type, Number, Advanced, ThermalModel, ..., Gas`. The values, dtypes and shapes survive exactly (`tests/unit/test_toml_io.py::test_settings_toml_json_roundtrip`, compares trees); only the order of fields in `to_tree()`/`.mat` output differs. Nothing reads the order.
- Handling: documented in `docs/CLI.md`. If order ever matters, store an `__order__` key per table.

## B-281 — worker memory beyond the arrays is an empirical term (open, informative)
- Where: `estimate.estimate_memory`, `PYTHON_BASE_BYTES`, `BUBBLE_STAGE_BYTES_PER_SAMPLE`.
- Observation: on the tiny case (72×48×50, 20 bubbles, k-Wave binary) the Python worker peaks at 312–329 MB: 135 MB after imports, then +170 MB in the first frame, which no array of the model explains (the bubble ODE stage grows ≈ 1.4 MB per bubble at 3500 samples, ≈ 400 B per bubble and sample). Measured per case: estimate/measured (Python + k-Wave) = 1.10, 0.99, 1.00 for 5, 20, 60 bubbles. The k-Wave line agrees with the binary's peak RSS within 5 % from 0.6 to 5.8 M points (108 B/point + 20 MB).
- Open: the 170 MB and the 400 B/sample are constants, not derived; large grids and long runs may show other terms (GPU path unmeasured: no CUDA here). Check on the cluster with `pyproteus estimate` vs the job's peak.

## B-282 — time estimate covers the hybrid pipeline only (open)
- Where: `estimate.calibrate_time`. Timed: the first k-Wave runs (slope over 4 and 12 steps of the real grid, one sensor voxel) and `hybrid_simulator` on 4 and 8 synthetic bubbles, linear in the bubble count (a lower bound where bubble-to-bubble propagation dominates). Not timed: the full simulation's per-frame k-Wave runs (`HybridSimulation = false`), the self-sense stage, RF, HDF5 I/O, medium creation, and the k-Wave time with the real sensor count (one voxel vs thousands).
- 37 M-point renal-tree default: 339 ms/step, 22 min estimated; not compared with a full run yet.


## B-283 — review findings of PR 56 left open (open)
- Fixed in the PR: resume refuses a run folder holding other settings; `jobs` import errors no longer fall back silently; fallback quiet and notes ignored workers/devices; import reads each frame file once and writes nothing before everything is read; resume test checks frames are kept; TypeError/AttributeError reported as `error:`; non-hybrid time printed as a lower bound.
- Open: (a) full-simulation memory (per-frame k-Wave runs, source arrays, mass-source stage) and time are not modelled; (b) without `--ground-truth` the sensor-voxel bound can be the whole core grid, and transducer/bubble masks are double counted; (c) k-Wave constants measured on macOS, one sensor voxel, ≤ 5.8 M points, no CUDA; sensor output buffer n_sensor × nt not in the k-Wave line; (d) derived fields (`Domain`, `GridSize`, `Delays`) in an edited resolved `settings.toml` are not re-derived; (e) `--devices`/`--workers` consistency not validated; (f) RAM from `sysconf` ignores cgroup/Slurm limits; calibration is on by default (login-node risk); (g) non-ASCII output (`×`, `→`) on cp1252 Windows pipes; (h) TOML: DEL character escape, long tagged values on one line.

## B-290 — single classes compute in float32/complex64; the linear phase is reduced exactly (divergence, D-15)
- Where: `acoustic.homogeneous` (`_spectral_factor`, `_split_cycles`, `_Kernel`, `_source_spectra`), `acoustic.rf.compute_RF`; `DATA_CAST`/`DATA_CAST_RF` `'single'` and `'gpuArray-single'` (M5 piece C).
- MATLAB: with a single mass source (and `DATA_CAST_RF` single) everything after the cast is single: distances, `exp(-r.*alpha - 2*pi*1i*r.*(f./c))`, FFTs, delays `exp(-2*pi*1i*delays*f)`. pyproteus computed in float64 and rounded the output (M2–M4).
- Now: float32/complex64 end to end in both kernels and on both devices, one code path with double (`real_dtype`/`complex_dtype`). Only small arrays (one value per sensor-source pair, integration point or frequency) are prepared in float64 on the host and rounded.
- Divergence: a float32 product `r·f/c` (MATLAB single) carries ~1e-7 × the phase, i.e. 1e-4–1e-3 rad at Nyquist for cm distances; emulated on a 4.5 cm / 62.5 MHz case it is 1e-5-class from the double result, missing the single class (1e-6). pyproteus splits the slope `u = r·df/c0` (cycles per bin) into terms `u_j` (multiples of `2^-(j·s)`, `s = 24 − bits(n_freq−1)`) whose products `k·u_j` are exact in float32 and reduced modulo one cycle without error, plus a residual with `k·|u_res| ≤ 1/2`; the phase is reduced once more after the dispersive remainder `r·(f/c(f) − f/c0)` is added. One term up to `n_freq = 2^12`, two up to `2^16`, three up to `2^20` (more beyond; a `ValueError` past `2^24`). Measured phase-factor error vs the exact value: 3.9e-7 (n_freq 1501), 4.2e-7 (20001), 5.8e-7 (65537–100001), 1.0e-6 (1e6); a direct float32 product gives > 1e-4 (review of PR 60 found the first version, one term only, degrading to 1.7e-5 at 20001). Same for the lens delays in `compute_RF` (`u = τ/(N dt)`). Cost: a few float32 passes over the block, no float64 on the device. `exp(iφ)` as `cos + i sin` (NumPy's complex64 `exp` is not vectorised: 3.5× slower than float32 `cos`+`sin`).
- Measured (`tests/unit/test_single_precision.py`, 60 bubbles in a 4 × 2 × 1 cm box, 48 sensors, 62.5 MHz, Nt 1500): float32 vs float64 1.7e-7 × max (propagation, exact and gridded; Nt 1500; 1.5e-7 at Nt 6000); the MATLAB-style float32 product (emulated: float32 `r` × complex64 `K`) gives 5.2e-4 on 20 of those bubbles. `compute_RF` float32 vs float64 8.1e-7 × max (element pressure) with lens delays up to 1.5 µs across 5 points (1.3e-7 without delays): the delayed points partly cancel and the float32 phase floor is ~1.5 ulp of a phase in [−π, π] (3.8e-7 rad); under the class but with little margin. The impulse-response step of `compute_RF` runs on the host (as MATLAB, after `gather`), so GPU RF timings include that host round trip. CPU speed-up ≈ 2× (propagation), memory of the kernel temporaries halved (estimate updated).
- Finding for the main session: MATLAB's own single kernel is therefore ~1e-4–1e-3 × max from its double result at cm distances (the oracle cases use mm distances, where it is 8e-7). pyproteus single vs MATLAB single on realistic geometries is bounded by that MATLAB error, not by pyproteus (true before this change as well, when pyproteus computed in float64): within the end-to-end class (1e-3, D-24) but not the 1e-5 single class of the stage tests.
- Oracle (MATLAB single): see the LOG entry of 2026-12-01 (M5 piece C).

## B-291 — float32 vs float64 must be compared relative to the field's peak, not a window tail (test note)
- Where: `tests/unit/test_homogeneous.py::test_run_simulation_homogeneous_struct_api` (`problem(2)`, `Nt = 150`).
- What: the 150-sample window held only the onset of an arrival 1e8 × larger than the in-window maximum; float32 rounding of the spectra is relative to the whole (cropped) field, so `max|Δ| / max|p_window|` was 8.6e-6 while the error relative to the field's peak is 1.2e-7. The test now uses `Nt = 400` (arrivals in the window). The MATLAB oracle single cases (`test_homogeneous.py`, `test_rf.py`, `test_main_rf.py`) pass at their 1e-5 class with float32 kernels. Not a kernel issue; the single class (1e-6) is relative to the field's peak, as for MATLAB single.

## B-292 — `test_calibrate_time_tiny` flaked on a shared CI runner (fixed in the test)
- Two k-Wave calibrations of the tiny grid gave 34.6 s vs 6.8 s on GitHub ubuntu py3.11 (PR 60; locally 9.6–12 s); the test now checks positive/finite and a 10× factor under `CI`, 3× locally.

## B-270 — multi-process runs: per-worker state that can change bits (by design, documented)
- Where: `pyproteus.jobs.run` with `workers > 1` or `devices`.
- What: (1) each CPU worker runs the k-Wave binary with `-t threads_per_worker` (default cpu_count // workers) while a single-process `main_RF` uses the binary default; this can change the full path's per-bubble runs at the float32 level (within the k-Wave class). With the in-process k-Wave backend, jobs + merge are bit-equal to `main_RF` (`tests/unit/test_jobs.py`); on the binary they agree within the binary's own run-to-run noise (B-271, `test_jobs_equal_main_rf`). (2) The CPU fallback of `compute_RF_data` after a GPU out-of-memory error sticks for the rest of a process: per worker instead of per run.
- Status: by design; no fix planned.

## B-271 — the k-Wave binary is not repeatable run to run (open, informative)
- Where: `kspaceFirstOrder-OMP` (D-10) on the full path (per-bubble self-sense runs), seen on the small oracle case (8 el., 12 bubbles, AM).
- Symptom: two identical `main_RF(..., num_threads=n)` runs on the same machine give RF differing by up to 3.5e-7 × max (n = 2) and 2.9e-7 × max (n = 1); float32 data (`DATA_CAST = 'single'`).
- Cause (likely, not confirmed): FFTW plans chosen by timing (`FFTW_MEASURE`), so the transform algorithm and its rounding can change between runs. Not related to the job model.
- Effect: far inside the k-Wave class (1e-5) and D-24. Bit-equality tests use the in-process backend; binary-backed comparisons use the k-Wave class.

## B-300 — `run --devices` with a CPU solver ran silently on the CPU (fixed)
- Where: `pyproteus run --devices 0` (found by `tools/validate_install.py` on the Mac, 2026-12-01). `--devices` only sets `CUDA_VISIBLE_DEVICES` and `DEVICE_NUM`; the GPU kernels are chosen by `SimulationParameters.Solver = "3DG"` (`DATA_CAST = gpuArray-single`), so with `3D`/`3DC` the run used the CPU and printed `devices=[0]` with no warning.
- Fix: the CLI refuses `--devices` unless the resolved settings have `Solver = "3DG"` (`error: --devices needs the GPU solver ...`). New `run --gridded-receive/--exact-receive` (passes `gridded_receive` of `jobs.run`) so a CPU run can use the GPU's exact receive distances (D-31): the validation compares GPU and CPU on equal terms.
- Test: `test_run_devices_need_gpu_solver`, `test_run_passes_options_to_jobs`.

## B-301 — validation case: the bundled macOS k-Wave binary does not start; `3D` hides it (workaround)
- Where: `tools/validate_install.py` on macOS arm64 without Homebrew fftw/hdf5: `dyld: Library not loaded: /opt/homebrew/opt/fftw/lib/libfftw3f.3.dylib`; `pyproteus run`/`estimate` with `Solver = "3DC"` then exit 1 with that loader text. The default tiny settings use `Solver = "3D"` (in-process k-Wave), which never starts the binary and passed.
- Handling: the script probes the binary with `--version` (and the CUDA binary when a GPU is present), falls back to the D-10 wrapper (macOS) or `tools/m3/bin` (Linux, B-188) and reports which it used; otherwise the environment step fails with the setup command. The CLI itself only prints the loader message (a friendlier error is a design item for the main session).

## B-302 — the k-Wave binary result differs between runs and machines at 1e-6 × max (informative, B-271)
- Where: `tools/validate_install.py`, stored reference vs a fresh Mac run: 4.3e-7 to 8.5e-7 × max (limit 1e-3); same-machine workers=2, resume and merge runs gave 0 in some validation runs and 4.3e-7 (resume) in another, because every `run` repeats the k-Wave transmit run (B-271). The same-machine limit is therefore 1e-5 × max (k-Wave class), the cross-machine limit the end-to-end 1e-3.

## B-303 — `binary_path` never found k-wave-python's Windows binaries (fixed)
- Where: `backends/kwave.py::binary_path`; k-wave-python 0.6.2 installs `kspaceFirstOrder-omp.exe` / `kspaceFirstOrder-cuda.exe` on Windows, the code looked for `kspaceFirstOrder-OMP` / `-CUDA` (found in the PR review, not yet run on Windows).
- Fix: a folder or a path without `.exe` also tries `<name>.exe` and the lower-case Windows name. Test `test_binary_path_windows_names`. Other Windows issues (DLLs, `--version`) show up in the developer's Windows run.

## B-310 — `compat` switch: scoping, workers and resume identity (design notes, D-41)
- Where: `pyproteus.config.compat`, `acoustic.main`, `jobs.runner`, `io.frames`.
- The mode is a `ContextVar` (per thread/context) over a process default. Code that starts threads (`acoustic.full` self-sense jobs) resolves its options before starting them; spawned job workers get the mode from the pickled `RFRun.compat` (`simulate_frame` runs in it). `Settings.compat` survives `model_copy`, `setup_run` and the run folder's `settings.toml`.
- Resume and caches: in the default mode the jobs run identity, the RF file's comparable settings and the medium fingerprint are unchanged, so run folders and `rf.h5` files written before the switch resume. A native run adds `compat`/`rng` to the identity, `compat` to the comparable settings and `pml_rounding` to the medium fingerprint (a native and a matlab run never share frames or a medium cache). The DAS matrix cache key includes the Q-102 flag (the Q-100 change is in `t`, already in the key).
- Test: `tests/unit/test_compat.py`, `tests/unit/test_cli.py::test_run_passes_options_to_jobs`, `test_estimate_compat_native_grid`, `test_settings_new_writes_compat`.

## B-311 — `main_pressure_field` had no end-to-end oracle test (fixed: test added)
- Where: 1.0 mode audit (`docs/dev/v1-mode-audit.md`, G1). Only the k-Wave sensor setup of the mode was compared (`test_kwave_backend.py[pressure_field]`).
- Fix: `tests/oracle/test_main_pressure_field.py` runs MATLAB `main_pressure_field.m` unchanged and the port on the same settings (tiny 4-element and small 8-element linear cases): the four maps agree to 2.9e-7 and 8.6e-7 × max (k-Wave class 1e-5).

## B-312 — mode audit: `main_RF` end to end only on linear arrays with Standard/AM (fixed)
- Where: `tests/oracle/test_main_rf.py`, `test_pipeline.py` (G2). Curved arrays and Pulse inversion are compared piece by piece (`test_source.py`, `test_sensor.py`, `test_kwave_backend.py`, `test_end_to_end_rf.py` with C1-6D), not through the frame loop. GPU (G3), the standalone microbubble demo (G4) and `write_video`/GUI plots (G5) are listed in the audit.
- Fixed (2026-12-03): `test_main_rf.py::test_main_rf_curved_and_pulse_inversion`:
  - Cases: C1-6D with 5 elements, hybrid; P4-1 pulse inversion, hybrid; C1-6D + pulse inversion, full path.
  - Result: total RF ≤ 3.7e-7 × max, bubble part ≤ 2.6e-4 (class 1e-3).
  - `main_rf_case.Case` gained `transducer`.
  - G3: waits for the developer's GPU benchmarks on the cluster.
  - G4: Python redesign proposed in the audit.

## B-313 — CPU gridded receive and nearest-voxel grid velocity under `compat="native"` (decided, fixed)
- Where: `simulators.hybrid_simulator(gridded_receive=)` (D-31) and `flow.GridFlowField(interpolation=)` (D-37). Both MATLAB copies are less precise than the native alternative.
- Developer decision (2026-12-02): (1) native uses exact receive distances on the CPU (option `exact_cpu_receive`; `gridded_receive=True` / `--gridded-receive` keeps the faster rounded path). (2) Native grid velocity is trilinear + `rk4_cfl` if it costs at most ≈ 2× or the streamline step stays under ≈ 10 % of a run.
- Benchmark (`benchmarks/streamline_native.py`, renal tree, M-series Mac, CPU shared with an oracle run): geometry load 12 s (both). 100 bubbles × 100 frames: nearest + `cell_crossing` 1.75 s, trilinear + `rk4_cfl` 13.3 s (7.6×). 1000 bubbles × 200 frames at 500 Hz: 6.97 s vs 102.9 s (14.8×). `pyproteus estimate` of `main_RF` on the default renal-tree settings with 1000 bubbles × 200 frames: ≥ 12 h 43 min on one worker (k-Wave 44 min + bubble stage ≥ 12 h, a lower bound). Streamlines incl. load = 115 s = 0.25 % of the run (100 × 100: ≈ 0.4 % of ≈ 80 min).
- Outcome: the 2× criterion fails, the 10 % criterion holds by a wide margin, so native's default is trilinear + `rk4_cfl` (option `grid_velocity`; `interpolation="nearest"` keeps `cell_crossing`). `resample_to_grid` (general flow) stays nearest explicitly. `pyproteus streamlines --compat` added. Tests: `test_compat.py::test_native_cpu_receive_is_exact`, `test_streamlines.py::test_native_grid_velocity_is_trilinear`.

## B-314 — parity recording: what the report measures (informative)
- Where: `tests/parity.py`, `tests/conftest.py` (`--parity-json`), `tools/parity_report.py`.
- Recorded automatically in oracle tests: `np.testing.assert_allclose` (worst element's `|a-d| / (atol + rtol|d|)`), `np.testing.assert_array_equal` (unequal elements), `helpers.assert_rel` (`max|a-e| / max|e|` vs `rel`); explicitly: the tests' own criteria (`parity.record`, `parity.bounded`) in the k-Wave, homogeneous, RF, mass-source, bubble, ODE, DAS-single, transmit, geometry and end-to-end tests. Tests that check structure only (shapes, errors raised, warnings) have no recorded comparison and show "no recorded comparison" in the report. Recording runs before the assertion and never raises.

## B-315 — full oracle run for the parity report (informative)
- Where: `docs/parity-report.md` (`tools/parity_report.py --run`, then `--merge` of a partial re-run).
- Full run (MATLAB R2025a, oracle 8d37938, `compat="matlab"`): 1074 passed, 28 skipped, 3 xfailed (B-12), 1 failed in 70 min. The failure was `test_main_rf_full[strict-small-full]`: the k-Wave binary got SIGTERM (-15) from outside the test while another session ran the real-data tests on the same machine. The re-run, with `PYPROTEUS_GEOMETRIES_PATH` set so that the geometry tests run too, passed (75 passed, 1 skipped by design).
- Merged report: 1096 passed, 0 failed, 10 skipped, 33 725 recorded comparisons; every module ≤ its tolerance (worst ratio 0.91, `test_full_pieces`, k-Wave class).

## B-320 — real-data RF: the bubble-part error relative to the bubble part is 1.2–1.9e-3 on renal and brain (closed by D-42: gated on the total RF max)
- Where: `tests/oracle/test_real_data.py::test_rf_bubble_part`, `tools/v1/run_case.py` (3 frames, pulse inversion, hybrid, PPW 4, 32 elements).
- Resolution (developer, 2026-12-02, D-42): the bubble-part error (each code's transmit-only RF removed) is gated relative to the total RF maximum, ≤ 1e-3: measured 4.4e-7 (renal), 3.5e-7 (brain), 2.4e-7 (pipe). The error relative to the bubble part is a logged diagnostic (1.9e-3, 1.2e-3, 1.3e-4 in the last run; run to run 1.2–2.1e-3 for renal). B-320 is closed with this.
- The transmit-stage difference itself (below) stays an observation, not a gate.
- Measured: total RF error 5.6e-7 (renal), 7.0e-7 (brain), 4.4e-7 (pipe) × max, class 1e-3 met by 3 orders. Bubble part: renal 8.9e-4 … 2.1e-3 (1.86e-3 in the first run, 2.09e-3 in the last: run-to-run), brain 7.5e-4 … 1.42e-3 (diagnostic: bubbles 3.1e-4 and 3.7e-4 of the RF), pipe 1.6e-4 … 2.5e-4 (bubbles 2.0e-3 of the RF: gated, passes). M4 small case 8.8e-4.
- Source, part 1 (found): the error is a bubble-independent floor of the k-Wave stage divided by the bubble fraction: total error / bubble fraction = 1.4e-3 (renal), 1.9e-3 (brain), 2.7e-4 (pipe) against the measured 1.9e-3, 1.4e-3, 2.5e-4. It does not grow with bubble count (the pipe has 60 bubbles and passes). The transmit-only RF (no bubbles) already differs between MATLAB and pyproteus by 4.4e-7 (renal), 7.0e-7 (brain), 5.5e-7 (pipe) × max.
- Source, part 2 (pyproteus side, `tools/v1/noise_floor.py`, renal_ci): four identical pyproteus transmit-only runs differ pairwise by at most 1.2e-7 (pulse 0) and 2.2e-7 (pulse 1) × max (k-Wave binary repeatability, B-302); two identical full pyproteus `main_RF` runs differ by 4.6e-4 in the bubble-part measure (a quarter of the 1.9e-3). So the binary's own noise explains 1–2e-7 of the 4–7e-7 cross-code transmit difference; the rest (≈ 2–5e-7 × max) is a systematic difference of the bubble-free stage between the codes, not found yet. Candidates, not tested: source/medium arrays rounded to float32 at different points (pyproteus: float64 then cast when the input file is written, `backends/kwave.py`), transducer source mapping/apodisation weights, receive impulse-response filtering. Possible follow-up (not needed for the gate; reads MATLAB k-Wave's written input HDF5 as data, no internals): diff the two codes' k-Wave input files for the transmit-only run.
- End-to-end DAS image difference (3e-4 renal/pipe, 6.1e-3 brain; no D-13 class, test bound 1e-2) follows from the RF difference through the beamformer.

## B-321 — brain ground truth: one position differs by 4e-10 m after a long ode23 path (resolved by class: 1e-9 m)
- Where: `brain_ci` (mouse brain): 1 of 40 bubbles, one entry (last pulse of the last frame, stream number 2 after outlet re-entry): 4.1e-10 m = 3.2e-3 of the brain mesh cell (1.28e-7 m). All other positions, stream numbers, radii and velocities equal to 1e-12. Renal tree 6.6e-13 cells and pipe 2.2e-13 cells.
- Decision (user, 2026-12-02, D-42 amended): the ground-truth position tolerance is 1e-9 m absolute (replaces 1e-9 cells); brain passes.
- Cause: ode23 step selection (`RelTol` 1e-3 error control) amplifies rounding differences over a long streamline; same stream, same RNG. Not probed (D-12). 4e-10 m is λ/2e5 at 18 MHz: no acoustic effect.

## B-322 — v1 one-frame cases: MATLAB returns a 2-D DAS image (fixed)
- Where: `tools/v1/run_case.py pipe_full --frames 1` (2026-12-12): all stages ran, then the DAS comparison raised a broadcast error, (124,250,1) vs (124,250). MATLAB drops a trailing singleton dimension, so `DAS_reconstruction` returns 2-D for one frame.
- Fix: `cases.matlab_das` returns `np.atleast_3d` of the image. `run_case` now writes `<case>_result.json` before the DAS stage, so an error there keeps the RF numbers. Test tooling only; pyproteus itself is unchanged.

## B-323 — brain_full DAS, same RF through both beamformers: one pixel at depth 0 differs (closed: ulp tie, Q-243)
- Where: `brain_full --frames 1` (2026-12-12), image 303 × 767. Every pixel matches to ≤ 1e-8 × peak except one: row 0 (depth 0), column 550. There MATLAB gives exactly 0 (−Inf dB), and pyproteus gives 1.2e-4 × peak (−78 dB). Row 0 is almost all −Inf in both (MATLAB 1145 −Inf pixels, pyproteus 1144). The gate is 1e-6 (D-18); brain_ci passed at 6.4e-8.
- Cause (investigated 2026-12-12): the apodization angle in `compute_das_matrix.m` is `alpha = atan(|y_el - Y| / X)`. At depth `X = 0` it is `atan(Inf) = pi/2`, above the pi/3 threshold, so the element is excluded. The exception is a pixel exactly on an element: there it is `atan(0/0) = NaN`, `NaN > pi/3` is false, and that one element is kept. Pixel y = 2.85 mm coincides with element 92 of the L22-14v to 4e-19 m, one ulp. The pixel axis comes from the colon operator, and the two codes' axes differ at the ulp, so this exact match lands differently in each: pyproteus keeps the element, MATLAB drops it. This is an ulp tie in a degenerate pixel (on the transducer face, depth exactly 0). Under D-12 it is not to be reproduced.
- Decision (user, 2026-12-12): closed as an ulp tie, recorded as Q-243. The real-data DAS check (`tools/v1/cases.py`) leaves out pixels at depth exactly 0. pyproteus is unchanged.

## B-324 — brain_full DAS end to end: 2.3e-2 × peak, over the 1e-2 bound (explained: pulse inversion amplifies the k-Wave floor)
- Where: `brain_full --frames 1`. The RF per pulse matches to 7.1e-7 × max. After pulse inversion, the summed RF is only 8.6e-6 of a pulse's peak, so the same absolute error becomes 10 % of the summed RF; in the image it is 2.3e-2 × peak. pipe_full: summed RF 1.8e-4 of peak, error 3.5e-3. Same mechanism as B-320 (k-Wave floor ≈ 5e-7 × max divided by the signal fraction).
- End to end has no parity class of its own (v1-real-data: "none (bound 1e-2)"). Proposed: report it as a diagnostic, with the summed-RF fraction next to it; developer to decide.

## B-330 — `pyproteus streamlines --flow` placed the ground truth twice (fixed)
- Where: `cli/main.py` (`streamlines --flow`), with `main_RF`/`pyproteus run` (`acoustic.setup.transform_microbubbles`).
- Symptom: with settings whose derived `Geometry.Center` is set (any file from `settings new`), `run` found no bubble in the grid and failed (`cannot reshape array of size 0`, B-331). The ground truth held positions already in the simulation frame.
- Cause: the command built the flow placement with `Placement.from_geometry` (scale, `BoundingBox.Center`, `Rotation`, `Center`), and `main_RF` applies the same placement to the ground truth again (PROTEUS convention: ground truth in the vessel frame). The validation case and the CLI test used an identity placement (centre 0, rotation eye, derived fields stored), which hid it.
- Fix: the command applies only the unit (`Placement(length_scale=STLunit)`); the ground truth stays in the vessel frame, in metres, and `main_RF` places it like the STL. Test: `tests/unit/test_cli.py::test_streamlines_general_flow_vessel_frame` (rotation and a real `Center`; fails on the old code). Python users of `load_flow` do the same (`examples/01_hybrid_rf.ipynb`).

## B-331 — a frame with no bubble in the grid crashes the RF simulation (fixed)
- Where: `acoustic.simulators.hybrid_simulator` → `homogeneous.propagate_homogeneous` (`mass_source.reshape(0, -1)`), hybrid path only; the full path already worked.
- Symptom: `ValueError: cannot reshape array of size 0 into shape (0,newaxis)` when all bubbles of a frame/pulse are outside the grid (e.g. after they leave the bounding box).
- Fix (2026-12-22): without bubbles `hybrid_simulator` returns zeros, so the RF of that frame is the transmit and tissue echo alone; `full_simulator` skips the interaction runs. Checked in `test_main_rf_frames_without_bubbles`: other frames bit-equal, hybrid and full agree within 1e-6 × max, same through a run folder. MATLAB's `hybrid_simulator.m` returns the same zeros (`tests/oracle/test_empty_frame.py`).
- The earlier attempt's failure in `compute_RF` (0 rows in the transducer data) did not reproduce.
- New warning when no bubble of any frame to simulate is in the grid: this crash was also how a misplaced ground truth showed up (B-330).

## B-332 — period detection picks the closed cycle on the VMR 0140 coronary series (fixed, D-43)
- Where: `flow.model.MeshSeriesField._detect_period` (`periodic=True, period=None`, B-248), VMR 0140_H_CORO_KD rigid (svPost, steps 4000…4950 every 50, dt 0.000603 s; heart cycle 0.603 s from `coronaryModel.txt`: one cycle stored without its end point).
- Symptom: detected period 0.57285 s (= t_last − t0, "last step repeats the first") instead of 0.603 s, and no warning. The closing interval 4950 → 5000 ≡ 4000 is in flat late diastole: step 0 vs the last step differs by 1.6 % of the max speed, the quadratic extrapolation of the last three steps misses step 0 by 4.3 %, so "closed" wins by more than the factor 2 that triggers the warning.
- Fix (developer's choice, D-43): the closing change is compared with the neighbouring step changes |u₁−u₀| and |u_last−u_last−1| (here 0.128 and 0.016): closed when below 0.25× the smaller (`PERIOD_CLOSED_RATIO`), a warning up to 0.5× (`PERIOD_AMBIGUOUS`), open otherwise; identical within `PERIOD_MATCH_TOL` stays closed. VMR 0140: ratio 1.0 → 0.603 s, no warning. Changes `period=None` results where the old rule and the new one disagree. Tests: `test_vmr_period_detection`, `test_period_detection_cycle_starting_in_a_flat_phase` (synthetic cardiac-like cycle with a diastolic ripple: fails on the old rule), existing `test_period_detection_tolerates_imperfect_cycles` and `test_periodic_detection_and_series_limits` unchanged.
- Review of the fix (two silent wrong verdicts left): an open cycle whose peak falls between the last and first steps makes them nearly equal (taken as closed); a closed cycle at rest at both ends whose end point is off by a little has a closing change equal to the last step change (taken as open). Revised rule (D-43 amended): norms are the largest pointwise speed of the difference (was the largest component); closed silently below 0.25× the smaller neighbour, open silently between 0.5× and 4× it (`PERIOD_JUMP`), otherwise unsure (open, warning). Second opinion with four steps or more: the last three steps extrapolated one step forward and the first three one step back (quadratic) against both hypotheses (next step u₀ and previous u_last when stored without the end point; u₁ and u_last−1 with it). An error ratio below 0.25 (`PERIOD_EXTRAPOLATION_RATIO`) settles an unsure first test or overrides a sure one with a warning; below 0.65 (`PERIOD_EXTRAPOLATION_VETO`) against a sure verdict it only warns. A sine at 12 phases, open and closed, 5–40 steps: never wrong without a warning (was 3 silent errors at 5–8 steps with the veto at 0.5; the flat-phase test warns from 0.8). Two steps that differ: open with a warning. VMR 0140 (Euclidean): closing change 0.030 m/s, neighbours 0.280 and 0.045 (0.65× the smaller), extrapolation errors 1.18 vs 1.34 (no opinion) → 0.603 s, no warning. Tests: `test_period_detection_extremum_at_the_seam`, `test_period_detection_flat_start_with_perturbed_end_warns`, `test_period_detection_two_steps_warns`, `test_period_detection_never_silently_wrong_on_a_sine` (all fail on the first D-43 rule). The 8-step Womersley fixture is genuinely unsure (closing change 0.41× the smaller neighbour, extrapolation 0.38): tests that use it now pass `period=`.

## B-333 — svPost's one-file multi-step VTU was not readable (fixed)
- Where: `flow.source.read_flow_source`; Vascular Model Repository results (`svresults/<model>/*_VTU.zip`) and svPost `-all` output hold all steps in one `.vtu` as `velocity_04000`, `pressure_04000`, … arrays. The reader expected one numbered file per step (it read the file as one steady snapshot with 140 arrays).
- Fix: `flow._vtkxml.LazyVTU` (memory-mapped appended data, one array decoded per call; inline/ascii files parsed whole) and `source._open_multistep_vtu`: steps from `<name>_<digits>` arrays stored at ≥ 2 steps, a series only if one such base is a 3-vector (split components `Velocity_0..2` or region arrays `Material_1/2` stay a snapshot), steps lacking a base skipped with a warning, duplicate step numbers raise; detection reads the tags only (`_vtu_header_arrays`, streamed); fields under their base names, decoded on first access (`_LazyFields`, last two steps kept), time = step × `dt` (argument or `solver.inp` next to the file), faces from `surfaces=` or a `mesh-surfaces` folder next to it. A results folder holding one such file opens the same way. On VMR 0140 (151 MB, 106 k points, 583 k tets): header + mesh 0.07 s, one step's velocity 7 ms. Tests: `test_multistep_vtu_reader` (raw, zlib, 3-block zlib, lzma + base64 + UInt64 + big-endian, base64 raw appended, meshio inline; permuted `GlobalNodeID`; surface cells between tet runs; a per-cell step array), `test_multistep_vtu_decodes_only_what_is_read`, `test_suffixed_arrays_without_a_vector_series_are_a_snapshot`, `test_incomplete_steps_are_skipped_and_duplicates_raise`.
- Found on the way (pre-existing, open): `source._sv_surfaces_dir` searches the folder, its parent and grandparent and their subfolders (`*/mesh-surfaces`), so a results file far from its project can pick up another project's faces; it then fails loudly (`GlobalNodeID` not found) unless the node ids happen to fit. Pass `surfaces=` for real data.
- B-246 update: VMR results are scriptable after all (index `https://www.vascularmodel.com/dataset/dataset-svresults.csv`, files `svresults/<model>/<file>.zip`, 174 time-resolved 3D volume results); the pulsatile validation uses 0140_H_CORO_KD.

## B-334 — 20 stored steps per cycle: linear and cubic time interpolation give different pathlines (warning added, D-43)
- Where: VMR 0140 (one cycle of 0.603 s stored every 30 ms). In systole the velocity changes by 40–58 % of the max between stored steps.
- Numbers (300 bubbles, 100 Hz, compared up to their first re-entry, median 0.1 s tracked, median path 28.5 mm): end-point distance linear vs cubic median 0.89 mm = 3.3 % of the path, p95 31 %, max 36 mm (bubbles that take another branch). Not a code issue: the data under-resolve the systolic upstroke; either interpolation is a guess between samples. For quantitative work, store more steps (svPost every 5–10 solver steps) or treat the spread as uncertainty. Test: `test_vmr_linear_vs_cubic`.
- Warning (developer's request): `generate_trajectories` measures the largest velocity change between consecutive stored steps over the run's CFD window, relative to the peak speed of all steps read so far (`MeshSeriesField.step_change`), records it as `settings["flow_step_change"]` and warns above 0.25 (`COARSE_STEP_CHANGE`); VMR 0140: 0.56. After review: the window is the exact list of stored intervals the run's CFD times meet (`MeshSeriesField.intervals`, wrapping through the closing interval; was sampled at half the step), at most 64 of them are read (evenly spread; a 1000-step series and a short window reads only its own steps), from the last to the first so that the run's first steps stay cached; the peak is the series' (load_flow's detection reads steps across it), not the window's, so a flow starting from rest does not warn in its quiet start; norms are pointwise speeds of the difference. Tests: `test_flow_intervals_and_step_change_window`, `test_step_change_from_rest_and_reads`. The quantity that matters is the saved CFD step against the flow's own changes, not the solver step or the PRF: the tracker integrates continuously between saved steps, and a bubble moves µm between pulses. Test: `test_coarse_flow_series_warns`.

## B-335 — hybrid propagation runs out of GPU memory on a shared node (fixed)
- Where: `acoustic.main._simulate_frame` (hybrid) → `homogeneous.run_simulation_homogeneous` on CuPy; `estimate` hybrid rows; the CUDA k-Wave binary in `estimate`/`run`.
- Symptom (cluster node, 3 × 24 GB, other users' jobs on the GPUs): Fig. 11 brain (102,265 transducer voxels × 7,057 steps, 500 bubbles) failed in the receive propagation with `cupy.cuda.memory.OutOfMemoryError` (292 MB more after 9.7 GB). `estimate` had said 11.1 GB device in total, but the k-Wave part (5.0 GB) is a separate process; it put 5.4 GB on the device for the bubble echo. Part II Fig. 4 and P4-1 failed in k-Wave itself ("Memory allocation: Failed") with an error that did not name the cause, and `estimate` always calibrated on GPU 0.
- Causes: (1) the previous pulse's propagated field (`sd`, 2.9 GB here) stayed referenced while the next pulse's was computed, so two fields sat on the device (on the CPU path, in RAM); (2) the output was put on the device whenever it was below `MaxGpuElements` (2^30 elements), whatever the free memory; (3) no recovery from an out-of-memory error.
- Fix: `del sd` after gathering; on the GPU the output goes to the host when it would take more than half the device's free memory (`GPU_OUTPUT_SHARE`, CuPy's cached blocks counted as free); a CuPy out-of-memory error is retried once with the output on the host and `MaxArrayElements / 8` (`ResourceWarning`), then a `RuntimeError` gives the GPU, its free memory and what to do. Results are unchanged up to rounding (block sizes only). `estimate`: the echo is counted once on the device (one pulse) and twice on the host (gathered field and sum); the receive-stage temporaries scale with the field size within `MaxArrayElements` (on the CPU too: hybrid CPU estimates rise, the receive stage was not counted before); `--device N` chooses the calibration GPU. k-Wave's "Not enough memory" now comes with advice naming the GPU.
- Review: the retry drops the first attempt's output and collects garbage before releasing CuPy's pool; cuFFT/cuBLAS `*_ALLOC_FAILED` and `cudaErrorMemoryAllocation` count as out of memory; the retry block size never exceeds `MaxArrayElements`; the interaction stage's device field is freed before the receive stage. One bubble's gridded field is not split, so the retry cannot help when that field alone does not fit (the error says so).
- Tests: `test_gpu_output_goes_to_the_host_when_the_device_is_nearly_full` (+ `test_is_device_oom_recognises_cupy_allocation_failures`, `test_retry_blocks_never_grow_beyond_max_array_elements`), `test_device_oom_is_retried_on_the_host_with_smaller_blocks`, `test_device_oom_twice_says_how_much_memory_was_free`, `test_other_device_errors_are_not_retried` (fake CuPy), `test_hybrid_echo_counted_once_on_the_device_and_twice_on_the_host`, `test_out_of_memory_hint_names_the_gpu`. The real-GPU check is the next cluster run of Fig. 11 brain.

## B-337 — editing pressure, cycles or frequency in a settings file did not change the simulated pulse (fixed)
- Where: `config.derived.update_derived_settings`, `config.toml_io`, `jobs.runner`, `estimate`. The settings hold inputs (`Transmit.AcousticPressure`, `NumberOfCycles`, `Transducer.Type`, tissue names, `MeanRadius`/`PDI`, `Medium.Inhomogeneity`) and values computed from them (`Transmit.PressureSignal`, probe data, tissue values, size table, speed-of-sound extrema). Only the computed ones are simulated; MATLAB's GUI recomputes them on each change, pyproteus never did.
- Symptom: `settings new`, then 400 kPa or 8 cycles in the file: the run still used 200 kPa and 2 cycles, without a message. Same in Python after `s.Transmit.AcousticPressure = ...`.
- Fix (`config.consistency`): absent computed fields are filled in; present and consistent ones (relative 1e-6) are kept bit for bit, so parity runs do not change; contradicting ones raise `StaleSettingsError` naming the fields; `refresh_settings` / `pyproteus settings refresh` recompute them. User data (`Custom` types, `Load ...`) are never touched. `settings new` no longer writes computed values.
- Consequence: any earlier run whose settings were edited after `default_settings()` / `settings new` in one of these fields used the old value; its declared value is wrong, not the simulation. Check with `settings validate`.
- Also checked in `acoustic.setup.setup_run`, so a direct `main_RF`/`main_pressure_field` call refuses stale values too. A probe, tissue or gas name counts as stale when at least two non-zero values are those of another entry and most values are present (a few values typed into a short file are the user's own; so is an unlisted name with all its values); refresh replaces only those and keeps the user's own values and a loaded impulse response.
- Found by the check: `tools/v1/figures/cases.py` `p2_fig4/monodisperse` had its own size table under `Type = "SonoVue"` (now `"Custom"`, same simulation); the oracle helper `main_rf_case.matlab_settings` edited `Inhomogeneity` without its speed-of-sound limits (now recomputed in MATLAB, so the grid of the cases with another inhomogeneity changes on both sides).
- Tests: `tests/unit/test_settings_consistency.py`, `test_paper_figures.py`, `tests/oracle/test_derived_settings.py` (settings computed by MATLAB pass unchanged); `test_cli.py::test_run_status_merge_end_to_end` and `examples/02_full_vs_hybrid.ipynb` had the same trap (now `refresh_settings`).

## B-338 — native images about 26 µm too deep: DAS still corrected a delay the native source removed (fixed)
- Where: `reconstruction.beamform.das_time_axis`, the only place with the k-Wave correction; used by `das_reconstruction` and, through `initialize_das_parameters`, by `das_reconstruction_general`.
- Cause: PROTEUS's transmit leaves `dx/(2c)` early (velocity source on the staggered grid, Q-150) and its DAS adds `dx/(2c)` back. The native source (`staggered_source`) has no such head start, but DAS still added the term. The RF is right; `"matlab"` mode is not affected.
- Measured (`tools/v1/native_depth_offset.py`: P4-1 cut to 8 elements, lossless linear medium, ideal point reflectors at 5–11 mm, PPW 6, `dx/(2c)` = 33.3 ns; against the same chain with exact Green's functions). "Time left" = what the DAS axis assumes minus the measured lag; the depth error is `c/2` times that:

  | RF | chain early by | time left before | after | depth error before → after | image peak before → after |
  |---|---|---|---|---|---|
  | native, hybrid | 16.9 ns | 36.0 ns | 2.7 ns | +27.7 → +2.1 µm | +20.4 → −5.5 µm |
  | native, full | 27.2 ns | 35.5 ns | 2.2 ns | +27.3 → +1.7 µm | +17.1 → −6.5 µm |
  | matlab, hybrid | 53.1 ns | −4.2 ns | −4.2 ns | −3.3 µm, unchanged | −6.5 µm, unchanged |
  | matlab, full | 63.6 ns | −4.9 ns | −4.9 ns | −3.8 µm, unchanged | −8.5 µm, unchanged |

  The image peak (envelope maximum on a fine axial line) scatters by up to ± 8 µm over the depths, so the timing row is the sharper one. The `"matlab"` rows include Q-100's extra transmit sample (4 ns).
- Fix: `das_time_axis(..., native_source=True)` leaves out `dx/(2c)`; the `dt` (hybrid) and `3/2 dt` (full) terms stay. The reconstructions take the flag from the settings stored in the RF file (`rf_has_native_source`), not from the ambient mode, the `compat` argument or settings passed by hand. MATLAB results folders and files without a `compat` keep PROTEUS's correction.
- A `"matlab"` run with an explicit `Transducer.SourceType = 'dipole'` or `'monopole'` has the same shift, in PROTEUS too; it is reproduced, not fixed.
- On-grid transducers (`TransducerOnGrid = true`, native): the half-cell shift ended on a rounding tie between two grid nodes, so the source moved by 0 or by a whole cell depending on the grid, never by half. `define_source_transducer` no longer shifts them under `"native"` and DAS keeps `dx/(2c)`. Depth error of a point target from the transmit timing (tiny test case, PPW × 1.37, where the source moved a whole cell): 77.0 → 2.8 µm. This changes the RF of native on-grid runs on such grids: simulate them again. An explicit `SourceType` behaves as before (so `'dipole'` + native + on the grid stays inaccurate: the tie remains, and DAS keeps `dx/(2c)`).
- Resume and merge: those runs have the same settings before and after the fix, so `RFWriter` stamps native on-grid files (root attribute `native_on_grid_source`). Resuming (`main_RF`, `jobs.run`, before anything is computed) or merging a file without the stamp raises; it can still be read and beamformed. All other files, `"matlab"` ones included, carry no stamp and resume as before. Tests: `tests/unit/test_rf_source_marker.py`.
- Not measured: strongly curved on-grid arrays, RCA and custom arrays, monopole timing. Depth of the full simulation: measured with its receive stage (k-Wave from a point source), not through `full_simulator` with bubbles.
- Other native RF files written before the fix need no new simulation: beamform them again.
- Tests: `tests/unit/test_das_native_source.py` (both terms, hybrid and full; the file decides; depth of a point target with a real k-Wave transmit in both modes and on the grid).
