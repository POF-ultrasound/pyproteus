# 1.0: which T-UFFC figure to reproduce

The PROTEUS paper is in two parts (IEEE T-UFFC 72(7), July 2025): Part I, *Numerical Methods*
(Blanken et al., [10.1109/TUFFC.2024.3427850](https://doi.org/10.1109/TUFFC.2024.3427850)) and
Part II, *Imaging Applications* (Heiles et al.,
[10.1109/TUFFC.2025.3566437](https://doi.org/10.1109/TUFFC.2025.3566437)). The figure list below
comes from the open-access TU Delft copies of both (figure captions and the text around them; the
figures themselves were not compared). D-41 asked for one figure; the developer has since chosen all of the ones below (see "Decision").

Notation: "modes" = pyproteus run modes (hybrid = semi-analytical pipeline, full = numerical
pipeline, DAS, streamlines). Run times are estimates for this Mac (18 cores, CPU k-Wave) from the
v1 real-data cases (`docs/dev/v1-real-data.md`) and the paper's own Fig. 9; the paper ran on a
Quadro RTX 6000.

## Decision (2026-12-02, developer)
Reproduce all three, on the cluster, in this priority; none is run in PR #63, the figure work is a wave-2 piece:
1. **Part I Fig. 10** (hybrid vs full pipeline, 1 / 3 / 30 %) and **Part I Fig. 7** (radial response of one bubble), first;
2. then **Part II Fig. 4** (AM imaging of 10 polydisperse vs monodisperse bubbles, renal branch) and **Part I Fig. 11** (brain arteriole, L22-14v).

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
AMPI (3 pulses), a few frames. On the developer's GPU it should be a few hours; on this Mac's CPU a 120 M-point grid
was not tried (the M3 medium case ran 515 s on CPU vs 87 s on the cluster GPU for a much smaller
grid), so use the cluster. A scaled-down version (grid λ/4, ~15 M points) is possible here but its
run time has not been measured. Fig. 10 on GPU also needs the "medium case on GPU" check of M3 to be
done first (it is, `tools/m3/gpu_medium_case.py`, see MILESTONES).

Alternatives, by what the developer wants shown:

- **Part II, Fig. 4** (AM, 10 polydisperse vs monodisperse bubbles, renal branch): the cheapest
  image-type figure, and ground truth vs image is a clear visual; the weakest on numbers.
- **Part I, Fig. 11c** (mouse-brain arteriole, L22-14v, 500 bubbles): cheapest of the three
  reconstructed images; tests the brain geometry end to end, but only qualitatively.
