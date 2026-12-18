# Phase B plan: pyproteus' own physics validation and CI

Status: plan for review (2026-12-18), nothing implemented. Scope: MILESTONES "Phase B" and "1.1: native release" (D-2, D-41), ROADMAP §4 (Phase B paragraph) and §14.

Phase B replaces "agrees with MATLAB PROTEUS" by "agrees with physics, with itself and with its own frozen past". The oracle tests (303 tests in `tests/oracle/`) stop gating at 1.1, when `compat="matlab"`, `MatlabRNG` and other parity-only code go. What must hold before then: every stage has at least one independent physical reference, the pipeline has frozen native references, and CPU and CUDA agree.

Clean-room rule: every reference below is a closed form or a published benchmark, cited from papers and books. None comes from MathWorks or k-Wave MATLAB source.

## 0. Principles

- **Independent references.** A physics test computes its expected value with code that does not call the function under test: closed forms, or independent quadrature (e.g. a Rayleigh integral evaluated in the test). It never uses "the same formula again".
- **Tolerances from the physics, not from what passes.** Each tolerance below is justified by a known error term: discretisation (PPW), linearisation (O(x) at small amplitude), solver tolerance, PML reflection or statistics. Tolerances that a test cannot justify are not allowed.
- **Order before levels.** Where an error term is known, test the observed convergence order (Roache 1998, *Verification and Validation in Computational Science and Engineering*). It catches bugs that a single loose tolerance misses.
- **Stages one at a time, then the chain.** One test per stage with injected inputs (unit tier), then one semi-analytical end-to-end chain.
- **Physics first, references last.** Analytical tests land before the 1.1 result-changing fixes (Q-100 timing, `pml_rounding="floor"`, DAS linear default, native RNG). They make those fixes safe. Frozen references are generated after the fixes, otherwise they are regenerated at once.

## 1. Coverage map

Legend: **O** = oracle only; **A** = analytical/physical reference in `tests/unit`; **P** = property/invariance tests (shapes, batch, block, dtype); **S** = smoke/wiring only; **–** = none. "Gap at 1.1" = what is left unchecked once the oracle stops gating.

| Stage / module | Physics | Current validation (unit + gpu) | Gap at 1.1 |
|---|---|---|---|
| `numerics` (rounding, sort, interp, colon, trig, spectral, convn) | — | P (some Hypothesis in `test_numerics.py`), O for MATLAB semantics | small: MATLAB-semantics tests become house-convention tests; few property tests on interpolation and spectral helpers |
| `numerics.ode45/ode23/ode23_batch` | Dormand–Prince 5(4), Bogacki–Shampine 3(2) | **A** strong: exact solutions, error vs tolerance scaling, dense-output order, events (`test_ode45.py`, `test_ode23.py`) | none (keep) |
| `numerics.tracers` (cell_crossing, rk4_cfl) | exact cell crossing, RK4 | **A**: exact straight lines, RK4 4th order in CFL, exit events, Filippov sliding | none (keep) |
| `config` (models, TOML/JSON/.mat IO, derived) | — | P (round trips, validation), O for MATLAB defaults | settings-schema snapshot, public API snapshot, round-trip property tests |
| `data` (tissue table, impulse-response fits, transducer models, shell fits) | measured constants | O (converted from PROTEUS, hashes in `MANIFEST.json`) | physical-range sanity checks; hashes already guard changes |
| `geometry` (STL, voxelisation) | point-in-mesh | **A**/P: box mask, sphere volume and symmetry, ties, open meshes | volume convergence order (small) |
| `medium` (define, truncated normal, voxelize) | property maps, speckle background | P + A (truncnorm against SciPy `truncnorm.ppf`), O for maps | physical-range check of maps, KS test of the background after the native RNG |
| `transducer` (geometry, delays, domain, impulse response) | array geometry, focusing delays, band-pass response | P (invariants, curved arrays), A (SOS vs zpk reference), O for most values | **delay laws vs textbook formulas** (focus, plane wave, curved), impulse-response band edges |
| `transmit` (signals) | tri-level, cosine pulses, voltage → pressure | P/S, O | spectrum checks (centre frequency, bandwidth) |
| `acoustic.grid`, `transducer_integration` | grid sizing, integration points, travel times | P, A (travel times by hand on a linear array), O | small |
| `acoustic.source/sensor` (band-limited delta, sinc interpolation, masks) | off-grid source/sensor representation | P (delta sums to one, chunking, F/C order), A (source delay = full FFT), O | **off-grid point source accuracy in k-Wave** (Wise et al. 2019) |
| `backends.kwave` (k-wave-python adapter, C++ binary) | k-space PSTD | P (row order, scaling refusals), cpp vs python backend agreement, O | **no k-Wave result is compared with physics**: point source vs Green's function, attenuation/dispersion, reciprocity, interface, arrival time |
| `acoustic.homogeneous` (Green's propagation, power law + Kramers–Kronig) | free-field Green's function, causal power-law absorption | **A**: lossless Green's function, two-distance transfer function with KK phase, D-23 cases, no wrap; P (batch, dtype, memory) | gridded-mode error order; mirror symmetry |
| `microbubble.model/dynamics/solver` (Marmottant RP, Segers fits, Prosperetti thermal) | linearised RP resonance and damping, thermal damping, shell buckling | A (Minnaert limit; DOP853 rtol 1e-13 reference; linear scaling with pressure), P (batch invariance, failures) | **shell resonance and damping (linear transfer function)**, ring-down, κ limits, compression-only, Segers fit sanity |
| `acoustic.mass_source` | `m = 4πρR²Ṙ`, resampling and filtering | P (shape, float32, batch independence), O for values | **mass source ↔ scattered-pressure identity**, linear-chain check |
| `microbubble.single` (single-bubble simulator) | scattered pressure `ρ(R²R̈+2RṘ²)/r` | A (scatter formula), S (main.m defaults) | linear scattering amplitude vs closed form |
| `acoustic.rf` (receive integration, delays, impulse response) | band-limited fractional delay, convolution | **A**: integer and fractional delays, convolution; P (block size, dtypes, GPU OOM fallback) | small |
| `acoustic.full` (self-sense, Green tensor, impulse-response cache) | k-Wave LTI system | P (translation invariance, impulse mode = strict when linear, homogeneous = per-bubble), O | reciprocity, symmetry (with the k-Wave tests) |
| `acoustic.simulators/main/setup/recording`, `io.frames` | pipeline | S (wiring, resume, tiny `main_pressure_field`), O (`main_RF` parity) | **semi-analytical end-to-end chain**, frozen native references, symmetry |
| `reconstruction` (DAS, general, beamform, TGC) | delay-and-sum | A (brute-force matrix, linear interpolation error, point scatterer at its position, linear PSF closer to continuous DAS, TGC formula), P (block, cache, streaming) | **PSF width vs λF#**, axial width vs pulse length, sub-sample peak position |
| `flow` (meshes, readers, placement, boundary, trajectories, streamlines) | Poiseuille, Womersley, divergence-free transport | **A**: Poiseuille and Womersley pathlines, flux-weighted injection, closest point, period detection; P (rotation placement, seeding); real-data validation as a tool (`docs/dev/flow-pulsatile-validation.md`) | **concentration conservation** (uniform stays uniform), count conservation with re-entry, flux balance on a bifurcation, seed and chunk invariance |
| `jobs`, `cli`, `estimate`, `io` (HDF5 run folder) | — | P/S (resume, merge, CLI, memory bounds); `tools/validate_install.py` with `tools/validation/reference.npz` | format fixtures (old files stay readable), regression references |
| GPU (CuPy propagation, RF, DAS; CUDA k-Wave) | — | `tests/gpu/test_cupy_parity.py` (7 tests: CuPy = NumPy, single vs double, blocks, device choice); `validate_install --gpu on` | CUDA vs OMP k-Wave binary, GPU DAS, GPU regression references; a fixed pre-release procedure |

Summary: the ODE, tracer, homogeneous-propagation, RF and flow kernels already have good analytical tests, often written as "Phase B" checks during Phase A. The large gaps are:
1. Nothing checks k-Wave results against physics.
2. Bubble shell resonance and damping (only the Minnaert limit).
3. The transducer field (directivity, focusing, plane-wave timing).
4. DAS resolution.
5. An end-to-end chain with a known answer.
6. Native frozen references (the MATLAB references were never published, `reference_registry.txt` has no `base_url`).

## 2. Candidate tests

Runtime classes: **U** = unit, seconds, every PR. **M** = medium, minutes on CPU with the k-Wave OMP binary; nightly, and on PRs that touch the stage. **G** = GPU or cluster only, pre-release. **Must** = must land before oracle tests stop gating.

### 2.1 Microbubble dynamics

| # | Test | Physical reference | Quantity compared | Tolerance (why) | Class | Bug class caught | Must |
|---|---|---|---|---|---|---|---|
| MB-1 | Linear resonance of a coated bubble | Linearised Marmottant RP: `ω0² = (3κP0 + (3κ−1)2σ0/R0 + 4χ/R0)/(ρR0²)` (Marmottant et al., JASA 118:3499, 2005; Overvelde et al., UMB 36:2080, 2010). Isothermal and adiabatic thermal models so κ is constant | Peak frequency of the steady-state response to 1 kPa tone bursts over a frequency sweep, against the closed form, and against `get_eq_param` | 1 % (amplitude x ≈ 1e-3: nonlinear shift O(x²) ≪ 1 %; frequency step of the sweep 0.25 %) | U | wrong χ/σ/κ terms, unit slips (µm/m), wrong density or P0, swapped shell parameters | ✔ |
| MB-2 | Linear damping and transfer function | Damped-oscillator transfer function with viscous `4μ/(ρR0²)`, shell `4κs/(ρR0³)`, radiation `ω²R0/c`, thermal (Prosperetti) terms (Prosperetti, JASA 61:17, 1977; Overvelde 2010) | \|x(f)\| against \|H(f)\| over 0.3–3 f0; −3 dB width | 3 % in amplitude at resonance, 5 % in width (radiation term frequency-dependent; O(x) nonlinearity) | U | dropped or doubled damping terms (missing `4κs/R0³`), sign of the radiation term, `nu` vs `mu` confusion | ✔ |
| MB-3 | Free ring-down | Same linear oscillator: `ωd = ω0·sqrt(1−ζ²)`, logarithmic decrement `2πζ/sqrt(1−ζ²)` | Ring-down frequency and decrement after a short pulse | 2 % | U | same as MB-2, independent of the forcing interpolation (`pchip`) | |
| MB-4 | Thermal model limits | Prosperetti 1977 / Prosperetti, Crum & Commander, JASA 83:502, 1988: κ → 1 (isothermal) at low Péclet number, κ → γ (adiabatic) at high; thermal damping → 0 at both ends | `calc_thermal_damp` over R0·f across six decades | 1e-3 relative at the ends; monotone in between | U | wrong Péclet definition, units of the thermal diffusivity | ✔ |
| MB-5 | Minnaert limit | Minnaert, Phil. Mag. 16:235, 1933 | Exists (`test_minnaert_limit`); keep | — | U | — | ✔ (exists) |
| MB-6 | Compression-only behaviour | Buckled Marmottant shell (σ0 = 0) compresses more than it expands (de Jong et al., UMB 33:653, 2007; Marmottant 2005) | Ratio of maximum compression to expansion at 50 kPa | Qualitative: ratio > 1.5 at σ0 = 0, ≈ 1 (±10 %) for a free-gas bubble (no shell) | U | buckling and rupture branches swapped, σ(R) regimes off by one | |
| MB-7 | Shell fit sanity (Segers poly and table) | Segers et al., Soft Matter 14:9550, 2018: σ(R) continuous, 0 ≤ σ ≤ σ_water, non-decreasing with area in the elastic range; `σ(R0) = σ0` | `calc_surface_tension`, `find_A_m0`, the χ estimate from the slope | 1e-9 at the anchor points; properties over a dense radius grid | U | broken interpolation table, wrong area normalisation | |
| MB-8 | Solver-tolerance proportionality | Global error ∝ tolerance for an adaptive 5(4) pair (Hairer, Nørsett & Wanner, *Solving ODEs I*, 1993) | Error against the DOP853 reference at RelTol 1e-6, 1e-8 | Error ratio within a factor 10 of 100 | U | tolerances not passed through, step control bypassed | |
| MB-9 | Scattered pressure ↔ mass source identity | Monopole: `p_s(r,t) = ṁ(t−r/c)/(4πr)` with `m = 4πρR²Ṙ`, equal to `ρ(R²R̈+2RṘ²)/r` (Leighton, *The Acoustic Bubble*, 1994) | `mass_source` output, differentiated and propagated, vs `single.calc_scatter` from the same R(t) | 1e-3 × max (the filter and resampling of the mass source are band-limited) | U | 4π, ρ or sign errors, wrong time axis after resampling | ✔ |
| MB-10 | Linear scattering amplitude | `|p_s|/|p_i| = (R0/r)/|(ω0/ω)² − 1 − iδ|` (Leighton 1994) | Single-bubble simulator echo at 1 kPa vs closed form at three frequencies | 3 % | U | end-to-end single-bubble chain | |
| MB-11 | Seeds, batches, blocks | Determinism | Exists (batch-independent bitwise, block size); add: per-bubble response independent of the size distribution draw of the other bubbles | bitwise | U | parallel or batch dependence returning | ✔ (mostly exists) |

Church (JASA 97:1510, 1995) and Hoff (Hoff, Sontum & Hovem, JASA 107:2272, 2000) shells are **not implemented** (models: Marmottant, Segers, SegersTable). If they are added, MB-1/MB-2 apply with their linear shell terms (Hoff 2000 gives `4χ`-type stiffness from shear modulus and thickness), at no extra design cost.

### 2.2 Propagation (homogeneous Green's path and k-Wave)

| # | Test | Physical reference | Quantity compared | Tolerance (why) | Class | Bug class caught | Must |
|---|---|---|---|---|---|---|---|
| AC-1 | Homogeneous Green's path | `p = m'(t−r/c)/(4πr)`; power law + KK dispersion (Szabo, JASA 96:491, 1994; Waters, Mobley & Miller, IEEE TUFFC 52:822, 2005) | Exists (`test_homogeneous.py`); keep | — | U | — | ✔ (exists) |
| AC-2 | Gridded receive error order | Rounding distances to `dx` gives a first-order phase error | RMS error vs exact receive for dx, dx/2, dx/4 | Observed order 1 ± 0.2 | U | wrong grid spacing or offset in gridded mode (D-31) | |
| AC-3 | k-Wave point source vs Green's function | Free-field Green's function convolved with the band-limited source; k-space PSTD is exact in time for homogeneous lossless media (Tabei, Mast & Waag, JASA 111:53, 2002; Treeby & Cox, J. Biomed. Opt. 15:021314, 2010); off-grid band-limited representation (Wise et al., JASA 146:278, 2019). Comparable to benchmark BM1 of Aubry et al., JASA 152:1003, 2022 | Time trace at 6 sensors (on- and off-grid, 10–40 λ) through the adapter: L2 error in the arrival window | 1 % L2 on-grid, 2 % off-grid at PPW ≥ 6, sensors ≥ 10 cells from the PML (PML reflection ≲ −40 dB; band-limited interpolation error) | M | source scaling (`source_scale`, 2c·dt/dx), F/C row order, units of the mass source, time permutation workarounds (B-10) | ✔ |
| AC-4 | Arrival time in k-Wave | Same; arrival `t = r/c` | Sub-sample arrival time from cross-correlation with the analytic trace | ≤ 0.02 dt. **xfail (strict) until Q-100/B-185 is fixed (D-30)**, then gating | M | time-origin offsets (the Q-100 class: off-by-one sample, k-Wave correction short by 0.05–0.1 dt) | ✔ |
| AC-5 | Spherical spreading (energy) | Lossless: `r²∫p²dt` constant | Ratio at r1, r2, r3 | 1 % | M | PML or absorption left on, amplitude scaling with distance | |
| AC-6 | Power-law attenuation and dispersion in k-Wave | `α(f) = α0·f^y` and phase velocity from the KK relation of the fractional-Laplacian model (Treeby & Cox, JASA 127:2741, 2010) | Spectral ratio between sensors at r1, r2: fitted α0 and y; phase velocity at 3 frequencies; for y = 1.1, 1.5, 2 | 3 % on α(f) in the −20 dB band, 0.1 % on c(f) | M | dB/(MHz^y cm) ↔ Np conversion, `alpha_mode` handling (D-9), wrong y, absorption maps not passed | ✔ |
| AC-7 | Grid convergence | Spectral PSTD convergence with PPW | AC-3 error at PPW 3, 4, 6, 8 | Monotone decrease; error at PPW 6 < 1 % | M | PPW computed from the wrong frequency, grid sizing rules (`optimize_grid_size`) | |
| AC-8 | Reciprocity | Acoustic reciprocity theorem (Pierce, *Acoustics*, 1989; Kinsler et al., *Fundamentals of Acoustics*, 4th ed., 2000) | Mass source at A / sensor at B vs swapped, in a heterogeneous medium (random speckle + a vessel) | 1e-4 relative to max (single-precision k-Wave, interpolation symmetric) | M | source ↔ sensor scaling mismatch, F/C transposition of medium maps, asymmetric interpolation weights | ✔ |
| AC-9 | Normal-incidence interface | `R = (Z2−Z1)/(Z2+Z1)`, `T = 2Z2/(Z1+Z2)` (Kinsler et al. 2000) | Reflected and transmitted plane-wave amplitudes at a grid-aligned interface (blood/tissue contrast and a strong contrast) | 2 % (staircase-free for a grid-aligned plane) | M | density and sound-speed maps swapped, units, maps not reaching the binary | |
| AC-10 | Mirror symmetry | Symmetric array, scatterer on the axis of symmetry | Channel i vs N+1−i; homogeneous path and k-Wave path | 1e-9 relative (homogeneous), 1e-5 (k-Wave, odd symmetric grid) | U (homog.) / M (k-Wave) | F/C ordering, off-by-one element centres, sign of lateral axis | ✔ |
| AC-11 | Steering symmetry | ±θ plane waves mirror each other | RF and image for +θ vs mirrored −θ | as AC-10 | U / M | sign of steering angle, delay reference | |
| AC-12 | Translation invariance of self-sense | Homogeneous medium | Exists (`test_self_sense_python_backend_translation_invariant`); keep | — | M | — | (exists) |

Time reversal adds little over AC-8 on the same code paths; not proposed.

### 2.3 Transducer and transmit

| # | Test | Physical reference | Quantity compared | Tolerance (why) | Class | Bug class caught | Must |
|---|---|---|---|---|---|---|---|
| TX-1 | Delay laws | Focus: `τ_i = (|F| − |F − x_i|)/c`; plane wave: `τ_i = x_i·sinθ/c`; curved arrays from the centre of curvature (Szabo, *Diagnostic Ultrasound Imaging: Inside Out*, 2nd ed., 2014) | `transducer.delays`, integration delays | 1e-12 s | U | sign, reference element, curved-array centre | ✔ |
| TX-2 | Plane-wave arrival in the transmitted field | `t(x,z) = (x sinθ + z cosθ)/c + t0` | Arrival time over a grid of points in the k-Wave transmit field | ≤ 0.05 dt (after Q-100 fix; xfail before) | M | transmit delays applied with the wrong sign or origin, source mask misplaced | ✔ |
| TX-3 | Element directivity | Rayleigh–Sommerfeld integral of a baffled strip; far field `sinc(k w sinθ / 2)`, soft-baffle obliquity (Selfridge, Kino & Khuri-Yakub, Appl. Phys. Lett. 37:35, 1980) | k-Wave field of one element on an arc vs an independent fine quadrature of the Rayleigh integral in the test | 5 % for \|θ\| ≤ 30°, at the centre frequency | M | element width/height swapped, normal direction, integration density, apodization | |
| TX-4 | Focal gain and focal position | Focused aperture field (O'Neil, JASA 21:516, 1949); focal shift towards the array at low Fresnel number (Lucas & Muir, JASA 72:1289, 1982) | Peak position and gain on axis vs the Rayleigh quadrature | Position within λ/2, gain 5 % | M | elevation lens handling, focus units, delays per integration point | |
| TX-5 | Impulse response band | Band-pass design: −6 dB edges at the specified bandwidth; group delay of the SOS filter | `estimate_impulse_response` magnitude response | 2 % on the band edges | U | bandwidth definition (−3/−6 dB) slips, sampling-rate errors | |
| TX-6 | Pulse spectra | Tri-level/cosine pulse: centre frequency and number of cycles | Spectral centroid and −6 dB bandwidth | 1 % | U | cycles vs half-cycles, sampling-rate mix-ups | |

### 2.4 Reconstruction (DAS)

| # | Test | Physical reference | Quantity compared | Tolerance (why) | Class | Bug class caught | Must |
|---|---|---|---|---|---|---|---|
| DAS-1 | Lateral PSF width | Single plane wave, receive aperture D = z/F#: lateral −6 dB width ≈ 1.21 λF# (one-way sinc); with many compounded angles it tends to the two-way 0.89 λF# (Montaldo et al., IEEE TUFFC 56:489, 2009; Szabo 2014) | FWHM of a point scatterer from synthetic RF (analytic echoes) at 3 depths and 2 F-numbers | 10 % (broadband pulse; finite element count) | U | F-number aperture logic, apodization, pixel grid units | ✔ |
| DAS-2 | Axial PSF width | Two-way pulse envelope: axial FWHM = c·τ_env/2 | FWHM along depth | 10 % | U | factor 2 in the two-way time ↔ depth mapping, wrong c | ✔ |
| DAS-3 | Peak position | Scatterer at a known position | Sub-sample peak position (upsampled, linear interpolation) | Axial ≤ c/(4 Fs), lateral ≤ λ/8 | U | time-origin offsets (Q-100 class), t(1) handling, element centre | ✔ |
| DAS-4 | Simulated point scatterer | AC-3 + DAS-1/2/3 on a hybrid-path RF (one bubble, linear regime) | Same metrics on the reconstructed image | 15 % width, peak as DAS-3 | M | the chain from RF file to image (frame layout, sampling, TGC) | |
| DAS-5 | PICMUS point phantom (optional) | Published plane-wave benchmark and metrics (Liebgott et al., IEEE IUS 2016) | FWHM and contrast metrics against the published DAS reference values | As published (±10 %) | M (download) | DAS against external data, not our own simulator | |

### 2.5 Flow and ground truth

| # | Test | Physical reference | Quantity compared | Tolerance (why) | Class | Bug class caught | Must |
|---|---|---|---|---|---|---|---|
| FL-1 | Poiseuille and Womersley pathlines | Poiseuille; Womersley, J. Physiol. 127:553, 1955 | Exists (`test_poiseuille_trajectories`, `test_womersley_pathlines`); keep | — | U | — | ✔ (exists) |
| FL-2 | Concentration conservation | A divergence-free flow conserves a uniform concentration (Liouville / incompressible transport) | Radial and axial histograms of bubble positions after one transit time, uniform start, re-entry on | χ² test at p > 1e-3 with a fixed seed (deterministic, so not flaky) | U | non-uniform re-entry, wrong flux weighting, wall slide piling bubbles up, volume-weighted seeding errors | ✔ |
| FL-3 | Count conservation | Constant N with outlet re-entry (D-34, D-35) | Bubble count per frame | exact | U | lost or duplicated bubbles | ✔ |
| FL-4 | Flux balance | Mass conservation: Σ inflow = Σ outflow on a synthetic bifurcation (Murray-law branches) | Mesh flux per boundary role; injection rate per inlet vs its flux share | 1e-9 (synthetic field); injection share within binomial 3σ | U | boundary role detection, area weighting | |
| FL-5 | Seed and chunk invariance | Determinism | Same seed → identical ground truth; split over workers or chunks → identical; different seed → different | bitwise | U | parallel randomness (Q-quirks fixed in 1.x), state leaks | ✔ |
| FL-6 | Time interpolation of series | Linear interpolation between stored steps is exact for a linear-in-time field | Pathlines in a field `u(t) = a + b t` | 1e-9 | U | off-by-one step indexing, period offset | |

### 2.6 Semi-analytical end-to-end chain

| # | Test | Physical reference | Quantity compared | Tolerance (why) | Class | Bug class caught | Must |
|---|---|---|---|---|---|---|---|
| E2E-1 | Linear single-bubble RF, injected incident pressure | Incident pressure injected through the API. Expected RF built in the test from closed forms: linear bubble transfer function (MB-2) × Green's function with KK dispersion to every integration point (AC-1) × receive impulse response × element weights | RF of each element | 2 % × max (O(x) nonlinearity at 1 kPa ≲ 0.5 %; ODE and resampling ≲ 0.1 %) | U | stage hand-offs: mass-source time axis, sampling-rate conversions, element integration weights, impulse response applied twice or never | ✔ |
| E2E-2 | Same through `hybrid_simulator` with k-Wave transmit | Transmit pressure at the bubble taken from AC-3/TX-2-validated k-Wave; then as E2E-1 | RF | 3 % × max | M | the full hybrid path including recording window and frame IO | ✔ |
| E2E-3 | Hybrid vs full simulator, linear medium | Both model the same physics for a homogeneous linear medium (impulse-response mode is exact there, already a unit test for one piece) | RF of the two simulators on a tiny case | 2 % × max (gridded mass source in the full path) | M | divergence between the two simulators | |

### 2.7 Code behaviour (unit and property)

| # | Test | Reference | Tolerance | Class | Bug class caught | Must |
|---|---|---|---|---|---|---|
| CB-1 | Settings schema snapshot | JSON schema exported from the Pydantic models, committed; a diff fails unless CHANGELOG has a "Settings" entry | exact | U | silent settings renames, default changes | ✔ |
| CB-2 | Public API snapshot | `__all__` of each subpackage and CLI `--help` tree, committed | exact | U | accidental API breaks before PyPI | ✔ |
| CB-3 | Round trips (Hypothesis) | TOML ↔ model ↔ JSON ↔ model, `.mat` import | equality | U | lossy IO, units in converters | ✔ |
| CB-4 | Format fixtures | Small committed files of each released format (`rf.h5`, `ground_truth.h5`, run-folder `settings.toml`, MATLAB `Frame_N.mat`) stay readable | exact | U | breaking readers for old outputs | ✔ |
| CB-5 | Property tests for leaf functions | Hypothesis on interpolation (in range = linear exactness, out of range = NaN policy), spectral helpers (irfft round trip), geometry invariants (curved arrays), grid sizing (largest prime factor bound) | float class | U | edge cases (empty, size 1, odd/non-square) | |
| CB-6 | Dimensional scaling | Scale lengths and times by s: homogeneous field shape unchanged, amplitude ∝ 1/s | 1e-9 | U | hidden unit constants (mm vs m) | |
| CB-7 | Dtype and device contracts | float32 classes stay float32 on device; outputs dtypes per `DATA_CAST` | exists (`test_single_precision.py`); keep | U | — | (exists) |

### 2.8 CPU vs CUDA

| # | Test | Quantity | Tolerance (D-13) | Class | Must |
|---|---|---|---|---|---|
| GPU-1 | CuPy propagation and RF vs NumPy | Exists (`tests/gpu/test_cupy_parity.py`) | 1e-9 double, 1e-6 single | G | ✔ (exists) |
| GPU-2 | GPU DAS vs CPU DAS | Image | 1e-6 (single class, D-18) | G | ✔ |
| GPU-3 | CUDA k-Wave binary vs OMP binary | Sensor data on the small case | 1e-5 × max (k-Wave class; cuFFT vs FFTW) | G | ✔ |
| GPU-4 | Physics tests AC-3, AC-4, E2E-2 on the CUDA binary | As their CPU versions | same | G | |
| GPU-5 | GPU regression references (§3, R7-G) | RF and image | k-Wave class | G | |
| GPU-6 | `validate_install --gpu on` | Exists (step 7) | 1e-5 × max | G | ✔ (exists) |

## 3. Frozen regression references

Purpose: catch any unintended change in results, after the analytical tests have checked that the results are right. They replace the MATLAB references. Infrastructure exists to reuse: the pooch registry, loader and HDF5 format in `pyproteus.io.reference` / `reference_format`, and `tools/validation/reference.npz` (97 KB, used by `validate_install`).

**Cases**

| Id | Case | Content | Size (float32, compressed) | Where | Tier |
|---|---|---|---|---|---|
| R1 | Synthetic Poiseuille pipe (today's `tools/validation/reference.npz`) | ground truth, RF | ~100 KB | repo | PR |
| R2 | Bubbles | 64 bubbles across the size distribution; Marmottant, Segers poly, Segers table; three thermal models; fixed incident pulse → R(t), mass source | ~300 KB | repo | PR |
| R3 | Trajectories | cell_crossing on a PROTEUS-style grid; rk4_cfl on P1-tet pipe, hex Womersley, pulsatile series; positions per frame | ~200 KB | repo | PR |
| R4 | DAS | synthetic RF → images: nearest, linear, general linear, curved | ~100 KB | repo | PR |
| R5 | Hybrid tiny (`examples/example_case.py` quick) | ground truth, RF, image | ~400 KB | repo | PR (ubuntu, OMP binary) |
| R6 | Full tiny (self-sense strict, impulse cache, homogeneous mode) | RF | ~300 KB | repo | nightly |
| R7 | Small and medium hybrid/full runs, renal-tree pipeline, real-data pipelines, paper figures (Part I Fig. 7, Fig. 10/11 bundles) | as produced | 10–500 MB | Zenodo | nightly (CPU ones) / pre-release (R7-G, GPU) |

**Budget.** Repo: ≤ 2 MB in total under `tests/data/regression/`, ≤ 500 KB per file, no Git LFS. Zenodo: one versioned record per pyproteus minor release (concept DOI in `CITATION.cff`), ≤ 2 GB. The repo holds only names and SHA-256 hashes in a new `regression_registry.txt`, separate from the MATLAB `reference_registry.txt`.

**Format.** HDF5 through `reference_format`, new kind `regression` (no `matlab_class` attributes). Attributes: pyproteus version and git SHA, platform, NumPy/SciPy/k-wave-python versions, the generating command, the settings TOML embedded, and **a tolerance per dataset**.

**Tolerance rule.** Per dataset, `max(class floor, 10 × spread)`, where the spread is measured across the CI matrix (3 OSes) when the reference is created. Class floors:
- deterministic float: 1e-9 relative;
- k-Wave stage: 1e-5 × max (the binary is not repeatable across threads, B-271);
- bubble ODE: 1e-6 × max (same solver; falls back to the D-22 class only if platforms take different step sequences, recorded as such);
- integers after rounding: ≥ 99.9 % equal, plus the float class downstream.

References are generated by a CI workflow (`workflow_dispatch`) and downloaded as an artifact, not on a developer machine, so the creation run is reproducible and the spread is measured.

**Update rule.**
1. Only `tools/regression/update.py <id>` writes references. It prints the old → new maximum difference per dataset.
2. A PR that changes any reference or the registry must add a CHANGELOG entry under "Changed results" naming the reference id, the cause and the printed difference. `tools/check_reference_changelog.py` (lint job) fails otherwise.
3. All analytical tests must still pass in that PR. A reference is never updated just to make a failing test pass.
4. Zenodo: a new record version per minor release that changed R7. Patch releases do not change references.

## 4. CI layout

| Tier | Trigger | Runners | Content | Budget |
|---|---|---|---|---|
| 0 lint | every PR, push | ubuntu | ruff, bans (below), personal-path check, reference ↔ CHANGELOG check, schema/API snapshots | 2 min |
| 1 PR | every PR (code paths) | today's matrix (ubuntu 3.11–3.13, windows 3.12, macos-15 3.12) | unit + property + U-class physics (`-m "not slow and not physics_medium and not gpu"`), repo regression R1–R4 | ≤ 15 min per job (the job limit is 20 min today) |
| 1b PR, k-Wave | every PR | ubuntu 3.12 with the OMP binary (composite action from today's `notebooks` setup, B-188) | R5, notebooks (existing job) | ≤ 15 min |
| 2 medium | nightly on `main` if it changed; PRs touching `acoustic/`, `backends/`, `microbubble/`, `reconstruction/`, `transducer/` (path filter); `workflow_dispatch` | ubuntu 3.12 with the OMP binary | M-class physics (AC-3…AC-11, TX-2…TX-4, DAS-4/5, E2E-2/3), R6, Zenodo R7 CPU cases (pooch cache) | ≤ 60 min |
| weekly | as today (Monday) | full 3 OS × 3 Python matrix | tier 1 + tier 2 on ubuntu | as today |
| 3 pre-release GPU | by hand before each release tag | university GPU node (D-16) | `pytest -m gpu`, GPU-class physics (GPU-1…GPU-5), `validate_install --gpu on`; JSON report | ~1 h on one GPU |

New markers: `physics` (U class, collected by default), `physics_medium` (M class), `regression`. `slow` stays for non-physics long tests.

**Oracle tests.** They move to an archived, non-gating state at the 1.1 "drop parity" PR. They cannot run against a main without `compat="matlab"` and `MatlabRNG`. Recommendation: keep them runnable at the `v1.0.x` tag (with `docs/parity-report.md` as the record), and remove `tests/oracle/` and `tools/export_reference/` from main in the same PR (open question 1). GitHub runners never ran them anyway (no MATLAB), so CI loses nothing; the developer's machine stops running them.

**Bans (`tools/check_bans.py`).**

| Ban | Today's reason | Phase B | Why |
|---|---|---|---|
| `np.round`/`around`/`rint`/`.round()`/builtin `round` → `numerics.matlab_round` | MATLAB rounds halves away from zero | **Keep**, reworded as a house convention (helper renamed `round_half_away`, alias kept) | Ties do occur in index maths (B-323 depth-0 DAS tie, voxel ties). One convention across the code keeps results stable; the reason is no longer MATLAB |
| `sort`/`argsort` without `kind="stable"` | MATLAB sort is stable | **Keep** | Stability is what makes results independent of batch and block order (D-22). Guards correctness |
| `np.interp` | clamps outside the range (MATLAB: NaN) | **Keep** | Silent clamping is a correctness hazard; the helper forces an explicit out-of-range policy |
| `floor(x + 0.5)` / `int(x + 0.5)` | wrong for negative halves | **Keep** | Correctness, independent of MATLAB |
| CLAUDE.md "column-major indexing helpers" | MATLAB linear indices | **Go** (rule, not a lint) | Column-major order stays only in `.mat`/k-Wave interop; native code uses C order |
| CLAUDE.md "symmetric ifft" | MATLAB `ifft(...,'symmetric')` | **Go** | `irfft` is the native form |
| CLAUDE.md "MATLAB function names in snake_case; settings models accept MATLAB field names" | parity | **Go** with the Pythonic API work (1.1 MILESTONES item); the `.mat` importer keeps the field-name map | |

**CPU vs CUDA on the GPU node.** No self-hosted runner: GitHub advises against self-hosted runners on public repositories (a pull request from a fork could run code on university hardware). Instead, a generic `tools/release_check.py` (no host names, no scheduler lines) runs tier 3 and writes `release_check_<version>.json`/`.md`. The developer runs it on a GPU node in an interactive allocation; the scheduler line stays in the shared notes (memory: no machine scripts on main). The summary row goes into `docs/dev/hardware-validation.md` and the report is attached to the GitHub release. The release checklist in MILESTONES gets a "tier 3 report attached" item. GPU regression references (R7-G) are generated by the same tool with `--update`.

## 5. Implementation plan

Ordered so that the physics tests land **before** the 1.1 result-changing fixes, and the frozen references **after** them. Estimates are session-days (one session, including reviewer pass), without developer GPU time.

| Step | Branch | Content | Depends on | Estimate |
|---|---|---|---|---|
| B0 | `phaseb/infra` | Markers (`physics`, `physics_medium`, `regression`); `tests/physics/` package with independent helpers (`analytic.py`: Green's function, Rayleigh-integral quadrature, linear bubble transfer function, FWHM/peak metrics); k-Wave binary fixture; composite action for the Linux OMP binary (from the `notebooks` job); `physics-medium` workflow skeleton (nightly + path filter + dispatch) | — | 0.5 |
| B1 | `phaseb/bubble` | MB-1…MB-4, MB-6…MB-10 | B0 | 1.0 |
| B2 | `phaseb/chain` | E2E-1, AC-2, AC-10/11 (homogeneous), CB-6, TX-1, TX-5, TX-6 | B0, B1 helpers | 1.0 |
| B3 | `phaseb/kwave` | AC-3…AC-9, AC-10/11 on k-Wave (AC-4 and TX-2 xfail-strict until Q-100); turn on the nightly workflow | B0 | 1.5 |
| B4 | `phaseb/transducer-das` | TX-2…TX-4, DAS-1…DAS-4, E2E-2, E2E-3 | B3 | 1.5 |
| B5 | `phaseb/flow` | FL-2…FL-6 | B0 | 0.75 |
| B6 | `phaseb/api` | CB-1…CB-5 (schema and API snapshots, Hypothesis round trips, format fixtures) | — | 1.0 |
| — | (1.1 code work, not Phase B) | Q-100 fix (D-30) → AC-4/TX-2 become gating; `pml_rounding="floor"`, DAS linear default, native RNG, compat removal | B1–B5 green | — |
| B7 | `phaseb/regression` | `regression` kind, `tools/regression/{generate,update}.py`, generation workflow, R1–R6 in repo, `regression_registry.txt`, `check_reference_changelog.py`; R7 list and Zenodo draft metadata (record created by the developer) | 1.1 fixes merged | 1.5 |
| B8 | `phaseb/gpu` | GPU-2…GPU-5, `tools/release_check.py`, release checklist item; developer's GPU run | B3, B4, B7 | 0.5 + developer run |
| B9 | `phaseb/switch` | Archive the oracle tests (tag, remove from main), bans reworded, CLAUDE.md/CONTRIBUTING/CONTEXT updates (Phase A rules → Phase B rules), MILESTONES ticks | B7, B8, 1.1 drop-parity PR | 0.5 |
| (opt) | `phaseb/picmus` | DAS-5 with the PICMUS data (pooch, nightly) | B4, developer's OK on the download | 0.5 |

Total ≈ 9.75 session-days (+0.5 optional). B1, B5 and B6 are independent and can run in parallel (≤ 2 sessions at a time). B3 → B4 is sequential.

Runtime check before B3 lands: AC-3…AC-9 on a 64³–96³ grid with the OMP binary should take ≈ 10–20 s each on a 2-core GitHub runner, extrapolated from the notebooks job's quick case. Measure on the first PR, and shrink grids (or move tests to weekly) if tier 2 goes over 60 min.

**Must-have set before oracle tests stop gating:**
- bubbles: MB-1, MB-2, MB-4, MB-9;
- propagation: AC-3, AC-4 (after the Q-100 fix), AC-6, AC-8, AC-10;
- transducer: TX-1, TX-2;
- DAS: DAS-1…DAS-3;
- flow: FL-2, FL-3, FL-5;
- chain: E2E-1, E2E-2;
- code: CB-1…CB-4;
- GPU: GPU-2, GPU-3;
- regression references R1–R6.

The existing analytical tests marked "exists" stay as they are.

## 6. Open questions for the developer

1. **Oracle tests after 1.1:** keep them runnable only at the `v1.0.x` tag and remove `tests/oracle/` and `tools/export_reference/` from main (recommended), or keep them on main as a skipped, archived folder?
2. **MATLAB references on Zenodo:** nothing was ever published (`reference_registry.txt` has no `base_url`). Publish one archival MATLAB record as 1.0 parity evidence, or skip it and rely on `docs/parity-report.md`?
3. **GPU tier:** a manual pre-release run with `tools/release_check.py` (recommended), or a self-hosted runner on the cluster (security risk for a public repo; university IT policy)?
4. **Regression tolerance rule:** accept "max(class floor, 10 × measured cross-platform spread)", with references generated on CI runners rather than on the Mac?
5. **Q-100 (D-30):** OK to land AC-4/TX-2 as strict xfail now and make them gating with the Q-100 fix in 1.1? Or should the Q-100 fix come first?
6. **Rounding ban:** keep half-away-from-zero as the house rounding convention after 1.1 (recommended), or switch to NumPy's half-to-even and drop the ban (results move at exact ties, reference update needed)?
7. **Church/Hoff shells:** they are not implemented. Add them in 1.1 (MB-1/MB-2 then cover them), later, or never?
8. **PICMUS (DAS-5):** OK to download the PICMUS simulation dataset in the nightly job (external data, cached by pooch)? Or keep DAS validation to our own synthetic and simulated cases?
