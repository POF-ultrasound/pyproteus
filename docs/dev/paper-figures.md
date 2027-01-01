# 1.0: which T-UFFC figure to reproduce

The PROTEUS paper is in two parts (IEEE T-UFFC 72(7), July 2025): Part I, *Numerical Methods*
(Blanken et al., [10.1109/TUFFC.2024.3427850](https://doi.org/10.1109/TUFFC.2024.3427850)) and
Part II, *Imaging Applications* (Heiles et al.,
[10.1109/TUFFC.2025.3566437](https://doi.org/10.1109/TUFFC.2025.3566437)). The figure list below
comes from the open-access TU Delft copies of both (figure captions and the text around them; the
figures themselves were not compared). D-41 asked for one figure; the developer has since chosen all of the ones below (see "Decision").

Notation: "modes" = pyproteus run modes (hybrid = semi-analytical pipeline, full = numerical
pipeline, DAS, streamlines). Run times are estimates for the development Mac (18 cores, CPU k-Wave) from the
v1 real-data cases (`docs/dev/real-data.md`) and the paper's own Fig. 9; the paper ran on a
Quadro RTX 6000.

## Decision (2026-12-02, developer)
Reproduce all three, on the cluster, in this priority; none is run in PR #63, the figure work is a wave-2 piece:
1. **Part I Fig. 10** (hybrid vs full pipeline, 1 / 3 / 30 %) and **Part I Fig. 7** (radial response of one bubble), first;
2. then **Part II Fig. 4** (AM imaging of 10 polydisperse vs monodisperse bubbles, renal branch) and **Part I Fig. 11** (brain arteriole, L22-14v).

## Settings of the published figures (2026-12-22)

From the text, tables and axes of the papers (Part II as in chapter 5 of Blanken's 2024 thesis). `cases.py` uses these.

| | Fig. 10 | Fig. 11b | Fig. 11c | Part II Fig. 4 |
|---|---|---|---|---|
| Probe | P4-1 | 9L-D | L22-14v | P4-1 |
| Pulse | 2 cycles, 2.5 MHz, 200 kPa | 5.3 MHz, 200 kPa | 18 MHz, 500 kPa | 2.5 MHz, 200 kPa (assumed) |
| Scheme | AMPI | not stated | not stated | AM |
| Vessel, start depth | renal, 25 mm | renal, 9 mm (image) | brain, 5 mm (image) | renal, 52 mm (image) |
| Bubbles | 10 | 2000 | 500 | 10 and 1000, poly- and monodisperse |
| Inhomogeneity | 0, 2, 5 % | 0 | 0 | 2 % |
| Grid | λ/8 | λ/8 (we: λ/6, 24 GB GPU) | λ/6 | λ/8 (assumed) |
| Pipeline | both | hybrid (assumed) | hybrid (assumed) | hybrid |

- Tissue for all (Table II): 1540 m/s, 1000 kg/m³, 0.75 dB/(MHz^1.5 cm); blood 1584 m/s, 1060 kg/m³,
  0.14 dB/(MHz^1.5 cm). Today's PROTEUS defaults for blood are 1575, 1055 and 0.15 with exponent 1.21.
- Part II Fig. 4: the probe, this depth and λ/8 give a 1000 × 432 × 270 grid, Part I's deep-imaging grid is
  1024 × 432 × 270. Monodisperse: 2.14 µm, PDI 5 %,
  perfluorobutane (what PROTEUS sets for this type; SonoVue: sulfur hexafluoride).
- Assumed everywhere but Fig. 10: 2 cycles (default). Assumed everywhere: default Marmottant shell and no
  bubble-bubble interactions. Part II used the measured shell curve for its ULM example.
- Fig. 11: "not stated" is covered by an AM run, whose full pulse alone is the single-pulse image. At λ/2 on the CPU, the AM
  images look like the published ones (vessel shape, bright corners in the brain image); the single-pulse ones don't. The vessels are rotated
  as in the images; for the renal tree the lateral side was a guess, and the λ/2 image agrees with it.
- Fig. 11a needs the pipe flow, which is not shipped.
- Fig. 9: the same tissue, 7.5 cm deep, 1 cycle, **two frames**.

## Status per figure (1.0 piece C, 2026-12-04; earlier settings)

Scripts in `tools/paper_figures/`: `cases.py` (run definitions), `bundle.py` (settings of every run + shared
ground truth + vessel files; no MATLAB), `fig07.py`, `fig10.py` (RF metric and figure), `images.py` (DAS images
with the ground truth), notebook `examples/paper_figures.ipynb`. A bundle runs on any node with the
`pyproteus run` line of each run in its `runs.json` (`--seed 7 --gridded-receive`, MATLAB's receive rounding).
The settings of each figure, with what the papers leave open, are in the next table.

| Fig. | State | Runs | Grid (with PML) | `estimate` per run: GPU / host / disk |
|---|---|---|---|---|
| I-7 | **done** (local, 0.1 s): R from 2.14 to 3.37 / 0.94 µm, echo spectrum peak 2.1 MHz; MATLAB `main.m` chain on the same pulse: 0.08 (R) / 0.27 (Rdot) of the bubble class | – | – | – |
| I-10 | **done** (2026-12-24): 6.6 / 3.3 / 27 % at 0 / 2 / 5 % | 6 + 2 at half the time step | 640 × 432 × 270 (75 M) | 8 / 11–20 / 2–15 GB |
| I-11 brain | **done** (2026-12-24, λ/6) | 1 | 432 × 960 × 180 (75 M) | 11 / 22 / 17 GB |
| I-11 renal | **done** (2026-12-24, λ/6) | 1 | 540 × 972 × 180 (94 M) | 14 / 34 / 49 GB |
| II-4 | **done** (2026-12-24, λ/8) | 4 | 1000 × 432 × 270 (117 M) | 15 / 25 / 29 GB |

`estimate`'s device memory was 1.3–1.7× low on the GPU node (`docs/dev/scaling-benchmark.md`), so II-4 needs a nearly
empty 24 GB GPU. For a GPU with 9-10 GB free, `bundle.py --ppw` gives coarser grids of at most 58 M points: brain 5.5,
renal 5, II-4 6, I-10 7 points per wavelength. Say so next to a figure made this way (tried 2026-12-23: Fig. 10 gives 5.6 / 2.4 / 27 %, the images look the same).
Run times on an empty GPU: Fig. 10 35-65 min per run (up to 90 at half the time step), brain 61, renal 94, II-4 71-88 min. The largest k-Wave run of Fig. 10 took 7.8 GB.

**Fig. 7** (`python tools/paper_figures/fig07.py [--matlab]`): `microbubble-simulator/main.m` ported
(`pyproteus.microbubble.single_bubble_response`, `get_pulse`, `calc_scatter`, `spectrum`; oracle test
`tests/oracle/test_single_bubble.py`). Paper caption: 2.14 µm, 1.7 MHz, 250 kPa; the 1 cycle, the Segers shell
(σ₀ = 10 mN/m) and the Prosperetti damping are `main.m`'s (`main.m` itself uses 200 kPa). Open: confirm the
cycles and shell against the paper's Fig. 7 text.

**Fig. 10** (`bundle.py fig10`, then `fig10.py <bundle>`): MainGUI defaults (renal tree at 25 mm, P4-1 96
elements, 2.5 MHz 2-cycle three-level 200 kPa, 10 SonoVue bubbles, 0 bubble interactions) with PPW 8, AMPI
(3 pulses), 1 frame (default 10), inhomogeneity 0 / 2 / 5 %; one ground truth (`streamlines --seed 10`) and one medium seed
(7) for all six. Metric: RMS(hybrid − full)/max|full| over elements, samples and pulses, on the raw pulses, on
the AMPI sum (pulse 1 + 2 + 3, as the beamformer combines them) and, as the headline, on the AMPI sum from
0.8 × the two-way time to the vessel box on (the sum still holds the transmit's AMPI residue at the start,
larger than the bubble echoes). Both pipelines share the tissue simulation, so the raw pulses agree to ~1e-6
and only the bubble part differs. Local check of the chain (bundle → six runs → `fig10.py`) at PPW 2 on the
Mac CPU (6 runs, 6–24 min each), inhomogeneity 0 / 2 / 5 %: gated AMPI 7 / 12 / 19 % (rises with the
inhomogeneity, as the paper's 1 / 3 / 30 %), ungated AMPI 1.8 / 1.8 / 0.8 %, raw pulses 9e-7 / 7e-7 / 3e-7 — a λ/2 grid is far too coarse for the
full pipeline's bubble sources, so these numbers only show that the tools work, not the figure. Open: (1) the paper's grid is
1024 × 432 × 270; ours has the same lateral and elevation size but 640 deep (the derived domain ends 2λ below
the vessel box): did the paper extend the domain in depth (`Domain.Manual`)? (2) which signal the 1/3/30 %
refer to (raw RF, AMPI-combined, bubble part only); (3) number of frames; (4) the runs use gridded receive
(`--gridded-receive`, MATLAB's rounding, which only the hybrid path has) and 0 bubble interactions (MainGUI
default), so the hybrid − full difference also holds the receive rounding and the bubble–bubble scattering the
full pipeline includes; an exact-receive hybrid run (the GPU default, D-31) is the cheap extra that separates
the first (launch notes).

**Results (2026-12-24):** all runs are done with the published settings; figures, numbers and caveats in [proteus-comparison.md](../proteus-comparison.md).

## Part I (numerical methods)

| Fig. | Shows | Needs | Cost | Validates | Feasible |
|---|---|---|---|---|---|
| 1 | Module flowchart | – | – | – | no (diagram) |
| 2 | CFD flow velocities and pressures of the three geometries | Zenodo VTU (renal, brain: have; pipe: not shipped) | minutes (plot) | mesh readers, `GroundTruth` | partly (pipe CFD missing) |
| 3 | 50 trajectories in the renal tree and the brain arteriole, pipe | streamline module only | minutes | streamlines (already matched to MATLAB at 1e-9) | yes, but not a physics result |
| 4 | P4-1 transmit/receive impulse responses and measured pressure maps | the authors' hydrophone measurements (not shipped) | – | impulse-response estimate | no (data) |
| 5, 6 | Pipeline diagrams, sensor-point placement | – | – | – | no / trivial |
| **7** | **Radial response R(t) of one 2.14 µm bubble, 1.7 MHz, 250 kPa, and its spectrum** | settings only (Marmottant, measured surface-tension curve: not shipped, MATLAB default) | seconds | bubble ODE (clean-room ode45 port, M2), spectrum | yes, trivial |
| 8 | RF of 10³ bubbles (backscatter) and its spectrum | hybrid mode, pipe geometry (generated) | minutes–hour (CPU) | nonlinear scatter, harmonics | yes, qualitative |
| 9 | Run time vs bubbles / interactions / pulsing scheme (P4-1 on RTX 6000) | GPU, both pipelines | hours (GPU) | timing, not behaviour | no (hardware dependent) |
| **10** | **Hybrid vs full pipeline, RMS(difference)/max of the RF, three tissue inhomogeneities: 1 %, 3 %, 30 %** | renal tree (have), P4-1, 10 polydisperse bubbles, AMPI, 120 M grid points (λ/8), 2 pipelines × 3 inhomogeneities = 6 runs | hours on GPU; CPU not attempted (6 simulations of a 120 M-point grid) | hybrid vs full simulators (D-22/M3), medium random draws, AMPI | yes, GPU |
| 11 | Reconstructed images of the pipe (25 000 bubbles, P4-1), renal tree (9L-D, 2000), brain (L22-14v, 500) | all three geometries, DAS | hours–days (GPU); brain is the cheapest | whole pipeline + DAS, visual | partly (pipe CFD not shipped: our generated pipe differs from theirs) |

## Part II (imaging applications)

| Fig. | Shows | Needs | Cost | Validates |
|---|---|---|---|---|
| 1 | Module summary (compiled from Part I data) | – | – | no |
| 2 | 1000 resonant bubbles, plane-wave images with 4 pulsing schemes (single, AM, PI, AMPI) | pipe/brain-like geometry, polydisperse, DAS | hours (GPU) | pulsing schemes, DAS |
| 3 | RCA 3-D simulation, 16 + 16 angle OPW of the vasculature | RCA transducer (supported), 3-D DAS (`DAS_reconstruction_general`) | days (GPU), large | RCA, general DAS |
| **4** | **AM imaging of 10 polydisperse vs 10 monodisperse bubbles in the renal branch; ground-truth locations** | renal tree (have), L12-3-class transducer, AM, DAS | tens of minutes–hours | AM scheme, bubble-size effect, ground truth vs image |
| 5 | Cascaded wave imaging (L12-3, dual-polarity trains) | custom transmit waveforms | hours | transmit signals |
| 6 | Vector flow imaging: parabolic pipe flow, 10 000 bubbles, 500 frames, SVD + PIV, Re 5000 | a 20 mm pipe with Poiseuille/CFD flow (we generate pipes), many frames | days (GPU) | flow generation, whole pipeline; needs PIV code |
| 7 | ULM: renal branch, 15 bubbles per frame, 15 000 frames at 100 Hz, mono vs polydisperse, density/velocity maps, power Doppler | the renal tree, 15 000 frames, ULM tracking code (not part of PROTEUS) | weeks | scale demo |

## Recommendation

**Part I, Fig. 10** (hybrid vs full pipeline), as the validation figure, with **Part I, Fig. 7** as
a free add-on (one bubble, seconds).

Why Fig. 10:

- It has numbers to compare with, not only a picture: RMS difference / max amplitude of **1 %**
  (homogeneous), **3 %** (2 % inhomogeneity) and **30 %** (5 % inhomogeneity). Reproducing the trend
  (and the order of magnitude of each value) shows that pyproteus's two simulators behave like the
  published ones. The values depend on the medium's random draw, so the comparison is "same order,
  same trend", not the exact digits.
- It uses what parity already covers (renal tree, `main_RF` in both modes, AMPI, the medium's
  inhomogeneity) and needs no data we lack. Only P4-1 and ten bubbles; the cost is the 120 M-point
  grid.
- It is also a MATLAB cross-check: run the same six cases through MATLAB PROTEUS with the oracle
  commands and compare the six differences with ours (same RNG, so they should agree far better than
  with the paper).

Costs and modes: both pipelines (`hybrid=True/False`), `Medium.Inhomogeneity` ∈ {0, 0.02, 0.05},
polydisperse bubbles (the shipped distribution), renal tree at 25 mm, 2.5 MHz 2-cycle 200 kPa,
AMPI (3 pulses), a few frames. On the developer's GPU it should be a few hours; on the development Mac's CPU a 120 M-point grid
was not tried (the M3 medium case ran 515 s on CPU vs 87 s on the cluster GPU for a much smaller
grid), so use the cluster. A scaled-down version (grid λ/4, ~15 M points) is possible here but its
run time has not been measured. Fig. 10 on GPU also needs the "medium case on GPU" check of M3 to be
done first (it is, `tools/validation/gpu_medium_case.py`, see MILESTONES).

Alternatives, by what the developer wants shown:

- **Part II, Fig. 4** (AM, 10 polydisperse vs monodisperse bubbles, renal branch): the cheapest
  image-type figure, and ground truth vs image is a clear visual; the weakest on numbers.
- **Part I, Fig. 11c** (mouse-brain arteriole, L22-14v, 500 bubbles): cheapest of the three
  reconstructed images; tests the brain geometry end to end, but only qualitatively.
