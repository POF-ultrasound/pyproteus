"""Cost model behind docs/dev/performance-scaling.md (figure docs/dev/figures/cost_scaling.png).

Case: 1000 frames at 500 fps, P4-1 chirp, 100 x 50 x 20 mm, hybrid, sensor on grid, no flow.
Inputs from `pyproteus estimate` on an Apple M5 Pro (18 cores, 48 GB), 2026-12-02, machine shared:
k-Wave 2.011 s/step x 7593 steps; bubble stage 3.08 s + 0.316 s per bubble per frame (one core);
memory from the estimate tool. GPU and parallel figures are projections (about 2x either way):
replace the constants with values calibrated on the target machine.
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FRAMES = 1000
STEPS = 7593
RAM_GB = 128.0  # host RAM assumed per machine
N = np.array([100, 300, 1000, 3000, 10000])
FIXED_GB, PER_BUBBLE_GB, PER_BUBBLE_FRAME_GB = 11.2, 8.6e-3, 2.24e-5
A_S, B_S = 3.08, 0.316  # bubble stage: s per frame, s per bubble per frame (Mac core)
CPU_SHARE = 0.2  # mass source + ODE; the rest is receive propagation
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
OUT = "docs/dev/figures/cost_scaling.png"


def chunks(n: np.ndarray) -> np.ndarray:
    """Frame chunks (one k-Wave run each) forced by host RAM with today's code."""
    per_chunk = np.floor((RAM_GB - FIXED_GB - PER_BUBBLE_GB * n) / (PER_BUBBLE_FRAME_GB * n))
    return np.ceil(FRAMES / np.clip(per_chunk, 1, FRAMES))


def label_end(ax, x: float, y: float, text: str) -> None:
    ax.annotate(
        text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
        color="#191919",
    )  # fmt: skip


def plot(ax, x, y, style, color, label) -> None:
    ax.plot(x, y, style, color=color, lw=2, ms=7, mec="white", mew=1.5, label=label)


def today(ax) -> None:
    gpu24 = B_S * (CPU_SHARE + (1 - CPU_SHARE) / 20)
    gpu96 = B_S * (CPU_SHARE / 1.3 + (1 - CPU_SHARE) / 40)
    for label, step_s, b, color in [
        ("CPU, M5 Pro (measured)", 2.011, B_S, BLUE),
        ("24 GB RTX GPU (projected)", 0.30, gpu24, ORANGE),
        ("96 GB GPU (projected)", 0.12, gpu96, AQUA),
    ]:
        t = chunks(N) * step_s * STEPS / 3600 + FRAMES * (A_S + b * N) / 3600
        plot(ax, N, t, "-o", color, label)
        label_end(ax, N[-1], t[-1], f"{t[-1]:.0f} h")
    ax.set(title="Today's code, 1 worker", ylabel="wall time [hours]", ylim=(1, 3000))


def memory(ax) -> None:
    host = FIXED_GB + PER_BUBBLE_GB * N + PER_BUBBLE_FRAME_GB * N * FRAMES
    lazy = FIXED_GB + np.minimum(PER_BUBBLE_GB * N, 4.0)
    disk = 3.7 + PER_BUBBLE_FRAME_GB * N * FRAMES
    gpu = np.array([12.6, 12.7, 12.8, 13.1, 13.5])
    for label, y, color, style in [
        ("host RAM, one run today", host, BLUE, "-o"),
        ("host RAM, lazy read + bubble blocks (proposed)", lazy, AQUA, "-s"),
        ("disk, k-Wave files of one run", disk, YELLOW, "-^"),
        ("GPU memory (k-Wave)", gpu, ORANGE, "-D"),
    ]:
        plot(ax, N, y, style, color, label)
        label_end(ax, N[-1], y[-1], f"{y[-1]:.0f} GB")
    ax.axhline(RAM_GB, color="#666666", lw=1, ls="--")
    ax.text(1100, RAM_GB * 0.8, "128 GB RAM (assumed)", fontsize=8, color="#666666")
    ax.set(title="Memory and disk per run", ylabel="GB")
    ticks = [10, 20, 50, 100, 200, 500]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])


def best_case(ax) -> None:
    """Lower bound with the transmit-field cache: k-Wave once, frames spread over workers."""
    configs = [
        ("CPU only, M5 Pro, 16 workers", 2.011, None, 11.0, BLUE),
        ("1x 24 GB GPU + 16 cores", 0.30, 20.0, 16 / 1.3, ORANGE),
        ("1x 96 GB GPU + 24 cores", 0.12, 40.0, 24.0, AQUA),
        ("4x 24 GB GPU + 64 cores (cluster)", 0.30, 80.0, 64 / 1.3, YELLOW),
    ]
    for label, step_s, gpu_speed, cores, color in configs:
        kwave = step_s * STEPS / 3600
        if gpu_speed is None:
            t = kwave + FRAMES * (A_S + B_S * N) / cores / 3600
        else:
            cpu = FRAMES * N * B_S * CPU_SHARE / cores
            gpu = FRAMES * N * B_S * (1 - CPU_SHARE) / gpu_speed
            t = kwave + (np.maximum(cpu, gpu) + FRAMES * A_S / cores) / 3600
        plot(ax, N, t, "-o", color, label)
        label_end(ax, N[-1], t[-1], f"{t[-1]:.1f} h")
    ax.set(
        title="Best case, ideal parallel (projected)", ylabel="wall time [hours]", ylim=(0.1, 300)
    )


def main() -> None:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    today(axs[0])
    memory(axs[1])
    best_case(axs[2])
    for ax in axs:
        ax.set(xscale="log", yscale="log", xlabel="microbubbles per frame")
        ax.set_xticks(N)
        ax.set_xticklabels([f"{n:,}" for n in N])
        ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(
        "1000 frames at 500 fps, P4-1 chirp, 100 x 50 x 20 mm, hybrid (sensor on grid), "
        "1 transmit per frame",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)


if __name__ == "__main__":
    main()
