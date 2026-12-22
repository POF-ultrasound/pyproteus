# Overview in pictures

pyproteus simulates an ultrasound scan of blood vessels that contain microbubbles, from the flow in the vessel to
the image on the screen. Because you choose where every bubble is, you can compare the image with the truth.

## What is simulated

<div class="wide" markdown>
![Animation: a plane wave leaves the probe, crosses the tissue and the vessel, each bubble radiates an echo, and the probe elements receive the echoes](assets/figures/scene-light.svg#only-light)
![Animation: a plane wave leaves the probe, crosses the tissue and the vessel, each bubble radiates an echo, and the probe elements receive the echoes](assets/figures/scene-dark.svg#only-dark)
</div>

1. The probe sends a pressure wave into the tissue. k-Wave computes how it travels.
2. The wave makes every microbubble in the vessel grow and shrink. A bubble is far from linear: its echo contains
   frequencies that the probe never sent, which is what contrast imaging looks for.
3. The echoes of the bubbles and of the tissue reach the probe. The result is one signal per element (RF data), as
   on a research scanner.

## One bubble

<div class="wide" markdown>
![Animation: the driving pressure and the radius of one bubble over 4 microseconds, with the bubble drawn growing and shrinking](assets/figures/bubble-light.svg#only-light)
![Animation: the driving pressure and the radius of one bubble over 4 microseconds, with the bubble drawn growing and shrinking](assets/figures/bubble-dark.svg#only-dark)
</div>

This is the bubble model the full simulation uses, run on its own: a coated bubble of 2.14 µm in radius, driven by a one-cycle
pulse at 1.7 MHz and 250 kPa, as the P4-1 probe would send it. It expands more than it shrinks and keeps ringing after the pulse. The
settings are those of Fig. 7 of [PROTEUS Part I](references.md#proteus). It takes a fraction of a second:
[Bubble stage](guide/bubbles.md#single-bubble-microbubblesingle_bubble_response) and
[notebook 05](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/05_single_bubble.ipynb).

## The pipeline

<div class="wide" markdown>
![Pipeline: vessel and flow give bubble tracks; settings give the tissue, probe and pulse; one k-Wave run per pulse gives the pressure at each bubble; then every frame computes bubble response, propagation back to the probe and element signals; the RF file is beamformed into images](assets/figures/pipeline-light.svg#only-light)
![Pipeline: vessel and flow give bubble tracks; settings give the tissue, probe and pulse; one k-Wave run per pulse gives the pressure at each bubble; then every frame computes bubble response, propagation back to the probe and element signals; the RF file is beamformed into images](assets/figures/pipeline-dark.svg#only-dark)
</div>

The colour shows what runs each step. In hybrid simulation all frames share the k-Wave runs, so extra frames or
bubbles mostly add work in row 3. Details per step: [User guide](guide/index.md).

| You want | Run mode | What it skips |
|---|---|---|
| RF data and images of moving bubbles | [hybrid](getting-started/run-modes.md) (default) | k-Wave on the way back |
| The same with k-Wave in both directions | full | nothing; slowest |
| Only the transmit field | pressure field | bubbles and RF |
| Only the bubble positions | `pyproteus streamlines` | all acoustics |
| Only the image | delay-and-sum on an existing RF file | the simulation |

## Where it runs

<div class="wide" markdown>
![Main process and workers run on the CPU, CuPy arrays and the k-Wave CUDA binary on the GPU, and all exchange files through the run folder on disk](assets/figures/hardware-light.svg#only-light)
![Main process and workers run on the CPU, CuPy arrays and the k-Wave CUDA binary on the GPU, and all exchange files through the run folder on disk](assets/figures/hardware-dark.svg#only-dark)
</div>

A laptop is enough for small cases. Large ones need an NVIDIA GPU, because the k-Wave grid can hold 100 million points. macOS runs on the CPU only.
More: [Hardware, GPU and workers](guide/hardware.md) and [Performance](performance.md).

## Can you trust it?

Every module is compared with the original MATLAB PROTEUS, and the largest difference stays below the limit set for it:
[Validation](validation.md) has the plots and the sources.
