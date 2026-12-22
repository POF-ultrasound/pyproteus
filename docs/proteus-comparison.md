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
| [Part I Fig. 10](#part-i-fig-10-hybrid-against-full) | published figure | 2 and 5 % agree; homogeneous case 6.4 % instead of 1 %, mostly a delay that MATLAB PROTEUS also has (B-336). Rerun with the paper's blood values pending |
| [Part I Fig. 9](#part-i-fig-9-run-times) | published figure | estimated: hybrid 0.8× the published time at 100 bubbles, 1.3× at 1000, up to 3.5× at 10,000; full 0.4–0.9× |
| [Part I Fig. 11 (brain), Part II Fig. 4](#images-part-i-fig-11-brain-part-ii-fig-4) | bubble positions | echoes lie on the bubbles; run with draft settings, reruns with the published ones pending |

## RF on three real geometries (GPU)

Hybrid pipeline, 1 frame, 2 pulses. Largest RF difference divided by the largest RF value:

| Case | GPU against MATLAB (limit 1e-3) | GPU against pyproteus on the CPU (limit 1e-5) |
|---|---|---|
| Renal tree | 9.4e-7 | 7.5e-7 |
| Mouse-brain arteriole | 8.0e-7 | 4.7e-7 |
| Pipe | 6.7e-7 | 7.0e-7 |

Cases: [v1-real-data.md](dev/v1-real-data.md). Redo: `tools/v1/bundle.py`, `pyproteus run`, `tools/v1/compare_rf.py`.

## Part I Fig. 10: hybrid against full

![Fig. 10](dev/figures/fig10_paper.png)

P4-1, renal tree, 10 bubbles, AMPI. RMS(hybrid − full) / max|full| per channel, 36–52 µs, median over the
channels:

| Tissue inhomogeneity | pyproteus (range over channels) | Published |
|---|---|---|
| 0 % | 6.4 % (5.6–7.5) | 1 % |
| 2 % | 3.3 % (2.0–5.1) | 3 % |
| 5 % | 27 % (19–37) | 30 % |

**The homogeneous case.** The hybrid echo arrives about 19 ns late. Half a time step (7 ns) and k-Wave's time-step
error in the attenuation (about 7 ns at this depth) make k-Wave early; blood on the way back, which the hybrid pipeline
ignores, adds 0–6 ns. For the loudest bubbles this predicts 14–18 ns and we measure 14–16. MATLAB PROTEUS with k-Wave's own
solver gives the same delay for a single source (up to 12 mm, homogeneous). Removing
17.5 ns from the hybrid signal leaves 3.0 %, still above the published 1 %. The published curves show only about 4 ns, which neither code gives. The k-Wave version is not the reason: 1.3 (the paper's) and 1.4.1 give identical results for the
single source. What remains is a difference in the paper's code or settings that we can't see (B-336 in [BUGS.md](dev/BUGS.md)).

These runs used the blood values of today's PROTEUS (1575 m/s, 1055 kg/m³), not those of the paper (1584 m/s,
1060 kg/m³). The published grid is deeper (1024 against 640 points), and the values depend on the random draws of tissue and
bubbles. Data: [fig10.json](dev/figures/fig10.json). Redo: `tools/v1/figures/bundle.py fig10`, `pyproteus run`,
`tools/v1/figures/fig10.py <bundle>`.

## Part I Fig. 9: run times

![Fig. 9](dev/figures/fig9_paper.png)

The pyproteus bars are **estimates**, not whole runs: measured costs per step, added up as the pipelines use
them, for 2 frames as published. Bars are the best case seen on the shared node, whiskers its usual load. They leave out start-up, file writing
and the final RF step. The PROTEUS values were read off the published figure (about ±10 %), and the published
number of time steps is not given, so it is inferred from the depth.

![Run times](dev/figures/runtimes.png)

(a) Whole runs on the shared node took 1.2–5.6× their best-case estimate. (b) Estimates for more frames. Data:
[fig9_bench.json](dev/figures/fig9_bench.json). Redo: `tools/bench/fig9_bench.py` on the GPU, then
`python tools/v1/figures/runtimes.py --bench docs/dev/figures/fig9_bench.json`.

## Images: Part I Fig. 11 (brain), Part II Fig. 4

**Draft settings, to be replaced.** These runs show that the chain works up to the image. They used other pressures, depths,
probes and tissue than the papers; `cases.py` now has the published settings
([v1-paper-figure.md](dev/v1-paper-figure.md)).

![Fig. 11 brain](dev/figures/fig11_brain.png)

Mouse-brain arteriole, L22-14v, 500 bubbles, pulse inversion, cropped to the bubbles.

![Part II Fig. 4](dev/figures/part2_fig4.png)

Ten bubbles in the renal tree, amplitude modulation: SonoVue sizes (left) and all 2.14 µm (right), each image on its own
40 dB scale. In both, the brightest spot is on a bubble.

Redo: `tools/v1/figures/bundle.py fig11_brain`, `fig11_renal` or `p2_fig4`, `pyproteus run`,
`tools/v1/figures/images.py <bundle>`.
