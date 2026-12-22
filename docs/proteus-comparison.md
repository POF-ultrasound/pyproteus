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
| [Part I Fig. 10](#part-i-fig-10-hybrid-against-full) | published figure | same order and strong rise at 5 %; homogeneous case 6.4 % instead of 1 % (open, B-336) |
| [Part I Fig. 9](#part-i-fig-9-run-times) | published figure | estimated: hybrid similar (slower at 10,000 bubbles without interactions), full 2–5× faster |
| [Part I Fig. 11 (brain), Part II Fig. 4](#images-part-i-fig-11-brain-part-ii-fig-4) | bubble positions; not measured against the published images | echoes lie on the bubbles; parameters still to be confirmed |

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

The homogeneous case differs because the hybrid echo arrives about 19 ns late. About 17.5 ns of that is explained
(time-step offsets and the blood path, B-336 in [BUGS.md](dev/BUGS.md)); removing 17.5 ns gives 3.0 %. Whether MATLAB
PROTEUS shows the same delay on this case has not been checked. The published grid is deeper (1024 against 640 points), and the
values depend on the random draw of the tissue. Data: [fig10.json](dev/figures/fig10.json). Redo:
`tools/v1/figures/bundle.py fig10`, `pyproteus run`, `tools/v1/figures/fig10.py <bundle>`.

## Part I Fig. 9: run times

![Fig. 9](dev/figures/fig9_paper.png)

The pyproteus bars are **estimates**, not whole runs: measured costs per step, added up as the pipelines use
them. Bars are the best case seen on the shared node, whiskers its usual load. They leave out start-up, file writing
and the final RF step. The PROTEUS values were read off the published figure (about ±10 %), and the published
number of time steps is not given, so it is inferred from the depth.

![Run times](dev/figures/runtimes.png)

(a) Whole runs on the shared node took 1.2–5.6× their best-case estimate. (b) Estimates for more frames. Data:
[fig9_bench.json](dev/figures/fig9_bench.json). Redo: `tools/bench/fig9_bench.py` on the GPU, then
`python tools/v1/figures/runtimes.py --bench docs/dev/figures/fig9_bench.json`.

## Images: Part I Fig. 11 (brain), Part II Fig. 4

![Fig. 11 brain](dev/figures/fig11_brain.png)

Mouse-brain arteriole, L22-14v, 500 bubbles, pulse inversion, cropped to the bubbles.

![Part II Fig. 4](dev/figures/part2_fig4.png)

Ten bubbles in the renal tree, amplitude modulation: SonoVue sizes (left) and all 2.14 µm (right), each image on its own
40 dB scale. In both, the brightest spot is on a bubble.

These two show that the whole chain works up to the image. They don't reproduce the published images yet: transducer,
pulses and depths are drafts, listed in [v1-paper-figure.md](dev/v1-paper-figure.md). Redo:
`tools/v1/figures/bundle.py fig11_brain` or `p2_fig4`, `pyproteus run`, `tools/v1/figures/images.py <bundle>`.
