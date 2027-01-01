# pyproteus next to the original PROTEUS

Full-size runs of pyproteus (December 2026, before the `v1.0.0` tag) compared with MATLAB PROTEUS or with the figures of the
PROTEUS papers (Part I: [10.1109/TUFFC.2024.3427850](https://doi.org/10.1109/TUFFC.2024.3427850), Part II:
[10.1109/TUFFC.2025.3566437](https://doi.org/10.1109/TUFFC.2025.3566437)). This page keeps the evidence of the
parity release: later versions may differ on purpose, so add new results, don't replace these.

The module-by-module tests against MATLAB are in the [parity report](parity-report.md). The runs below take
minutes to hours on a GPU and are not part of CI. "Hybrid" is the paper's semi-analytical pipeline, "full" its
numerical one. GPU: Quadro RTX 6000 (24 GB) in a shared node, the model used for the published run times.

| Check | Compared with | Result |
|---|---|---|
| [RF on three real geometries](#rf-on-three-real-geometries-gpu) | MATLAB PROTEUS, same settings and bubbles | pass: ≤ 9.4e-7 of the maximum (limit 1e-3) |
| [Part I Fig. 10](#part-i-fig-10-hybrid-against-full) | MATLAB PROTEUS (0 %), published figure | pass against MATLAB: ≤ 9.6e-7 of the maximum per pulse, same hybrid-full difference (6.5 %, pyproteus 6.6 %). Published: 2 and 5 % agree, the homogeneous 1 % is reproduced by neither code (B-336) |
| [Part I Fig. 9](#part-i-fig-9-run-times) | published figure | estimated: hybrid 0.8× the published time at 100 bubbles, 1.3× at 1000, up to 3.5× at 10,000; full 0.4–0.9× |
| [Part I Fig. 11, Part II Fig. 4](#images-part-i-fig-11-part-ii-fig-4) | published figures (by eye), bubble positions | echoes lie on the bubbles; monodisperse bubbles 7 dB brighter |

## RF on three real geometries (GPU)

Hybrid pipeline, 1 frame, 2 pulses. Largest RF difference divided by the largest RF value:

| Case | GPU against MATLAB (limit 1e-3) | GPU against pyproteus on the CPU (limit 1e-5) |
|---|---|---|
| Renal tree | 9.4e-7 | 7.5e-7 |
| Mouse-brain arteriole | 8.0e-7 | 4.7e-7 |
| Pipe | 6.7e-7 | 7.0e-7 |

Cases: [real-data.md](dev/real-data.md). Redo: `tools/real_data/bundle.py`, `pyproteus run`, `tools/real_data/compare_rf.py`.

## Part I Fig. 10: hybrid against full

![Fig. 10](dev/figures/fig10_paper.png)

P4-1, renal tree, 10 bubbles, AMPI. RMS(hybrid − full) / max|full| per channel, 36–52 µs, median over the
channels:

| Tissue inhomogeneity | pyproteus (range over channels) | MATLAB PROTEUS, same inputs | Published |
|---|---|---|---|
| 0 % | 6.6 % (5.8–7.8) | 6.5 % (5.8–7.7) | 1 % |
| 2 % | 3.3 % (2.0–5.3) | not run | 3 % |
| 5 % | 27 % (19–37) | not run | 30 % |

**Against MATLAB PROTEUS.** The 0 % case was run through the original code (commit 8d37938, k-Wave 1.4.1, R2020b) on
the same grid and GPU. The RF of each pulse agrees to 9.6e-7 of its maximum, in both pipelines. After the AMPI sum,
which cancels nearly all of the signal, the two codes differ by 0.2 % per channel (same measure as the table), and the
hybrid is 19.0 ns late in both. The only change to PROTEUS kept its receive arrays in RAM, to fit the GPU.

**The homogeneous case.** The hybrid echo arrives about 19 ns late. Half a time step (7 ns) and k-Wave's time-step
error in the attenuation (about 7 ns at this depth) make k-Wave early; blood on the way back, which the hybrid pipeline
ignores, adds 0–6 ns. For the loudest bubbles this predicts 14–18 ns and we measure 14–16 (runs with today's blood values). MATLAB PROTEUS with k-Wave's own
solver gives the same delay for a single source (up to 12 mm, homogeneous). Removing
the 19 ns from the hybrid signal leaves 3.1 %, still above the published 1 %. The published curves show only about 4 ns, which neither code gives. The k-Wave version is not the reason: 1.3 (the paper's) and 1.4.1 give identical results for the
single source.

Halving the time step takes the delay from 19.0 to 13.5 ns and the difference from 6.6 to 5.2 %, which confirms the time-step part of the cause.
It does not explain the published 1 %: extrapolated to a zero time step, about 4 % would remain. MATLAB PROTEUS on the same inputs gives the same difference and the same
delay (table above; also on a λ/2 grid: 14.7 against 14.6 %, 19.5 ns in both), so this is how PROTEUS behaves, not an error of the port. What remains is a difference in the paper's code or settings that we can't see
(B-336 in [BUGS.md](dev/BUGS.md)).

Settings are the paper's (blood 1584 m/s, 1060 kg/m³; λ/8). With the blood values of today's PROTEUS (1575 m/s, 1055 kg/m³) the numbers
are the same within 0.2 percentage points. The published grid is deeper (1024 against 640 points), and the values depend on the random draws of tissue and
bubbles. Data: [fig10.json](dev/figures/fig10.json). Redo: `tools/paper_figures/bundle.py fig10`, `pyproteus run`,
`tools/paper_figures/fig10.py <bundle>`.

## Part I Fig. 9: run times

![Fig. 9](dev/figures/fig9_paper.png)

The pyproteus bars are **estimates**, not whole runs: measured costs per step, added up as the pipelines use
them, for 2 frames as published. Bars are the best case seen on the shared node, whiskers its usual load. They leave out start-up, file writing
and the final RF step. The PROTEUS values were read off the published figure (about ±10 %), and the published
number of time steps is not given, so it is inferred from the depth.

![Run times](dev/figures/runtimes.png)

(a) Whole runs on the shared node took 1.2–5.6× their best-case estimate. (b) Estimates for more frames. Data:
[fig9_bench.json](dev/figures/fig9_bench.json). Redo: `tools/bench/fig9_bench.py` on the GPU, then
`python tools/paper_figures/runtimes.py --bench docs/dev/figures/fig9_bench.json`.

## Images: Part I Fig. 11, Part II Fig. 4

Run with the published settings as far as the papers state them; what is assumed is listed in
[paper-figures.md](dev/paper-figures.md). The comparison with the published images is by eye. The bubble positions
are our own random draw.

![Fig. 11 brain](dev/figures/fig11_brain.png)

**Part I Fig. 11c**, mouse-brain arteriole: L22-14v, 18 MHz, 500 kPa, 500 bubbles, λ/6. The paper doesn't state its pulsing scheme,
so both candidates are shown, 40 dB below the brightest echo of the vessel.

![Fig. 11 renal](dev/figures/fig11_renal.png)

**Part I Fig. 11b**, renal tree: 9L-D, 5.3 MHz, 200 kPa, 2000 bubbles. λ/6 instead of the published λ/8, which does not fit a 24 GB GPU.

In both, the brightest echo is within 0.12 mm of a bubble. The images end where our simulated domain ends (5.5 and 23 mm); the published axes go on to 6 and 30 mm.

![Part II Fig. 4](dev/figures/part2_fig4.png)

**Part II Fig. 4**, renal tree at 52 mm: P4-1, 2.5 MHz, 200 kPa, 2 % inhomogeneity, amplitude modulation, λ/8; all images on one 60 dB scale.
The brightest echo is within 0.5 mm of a bubble (the wavelength is 0.6 mm). Monodisperse bubbles (2.14 µm) give a peak 7 dB above the polydisperse ones, with 10 and with 1000 bubbles.

Redo: `tools/paper_figures/bundle.py fig11_brain`, `fig11_renal` or `p2_fig4`, `pyproteus run`,
`tools/paper_figures/images.py <bundle>`.
