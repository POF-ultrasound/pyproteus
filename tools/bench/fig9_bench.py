"""Unit costs behind the run times of Part I Fig. 9, measured on a shared node.

    python tools/bench/fig9_bench.py --out fig9_bench.json --device 1 [--rounds 5]
    python tools/bench/fig9_bench.py --out x.json --solver 3DC --ppw 2 --rounds 1  # smoke test

A whole run on a shared node measures the neighbours. Other jobs can only add time, so this script
times each building block in short probes, repeats all of them in ``--rounds`` rounds and keeps
every sample: the minimum is the cost on a (nearly) free node, the median the usual cost there.
``tools/paper_figures/runtimes.py`` adds the blocks up as the two pipelines call them.

Blocks, on the Fig. 10 case (P4-1, renal tree domain, PPW 8, single precision):

- ``kwave``: s per time step of the full grid (as ``pyproteus estimate``: slope, without start-up),
  keyed by grid points; on a GPU with too little free memory for it, of the same domain at a lower
  PPW (0.42 x the points at PPW 6; ``runtimes.py`` scales by grid points);
- ``mass_poly``, ``mass_mono``: bubble ODE and mass source, n bubbles over the one-way
  window (their length follows the driving pressure, not the propagation window);
- ``receive``: analytic propagation of n bubbles to the transducer voxels;
- ``pairs``: analytic propagation from n bubbles to n bubbles (one interaction order);
- ``self_sense``, ``self_sense_first``: local k-Wave runs of n bubbles (numerical pipeline,
  interactions only) over the interaction and the one-way window: start-up and cost per step.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_figures"))

MONO_RADIUS = 2.14e-6


def build(solver: str, ppw: float, device: int):
    """Everything the probes need, from the Fig. 10 settings."""
    import cases

    from pyproteus import estimate as E
    from pyproteus.acoustic.grid import define_grid
    from pyproteus.acoustic.source import preprocess_transmit
    from pyproteus.acoustic.transducer_integration import (
        compute_travel_times,
        get_transducer_integration_delays,
        get_transducer_integration_points,
    )
    from pyproteus.backends.kwave import KGrid, binary_path

    fig = cases.FIGURES["fig10"]
    settings = E.resolve_settings(cases.build_settings(fig, fig.runs[0], solver=solver, ppw=ppw))
    q = E.estimate_memory(settings).quantities
    setup = E._setup(settings, device)
    s = setup.settings
    grid = define_grid(s.SimulationParameters, s.Geometry)
    T = get_transducer_integration_delays(
        get_transducer_integration_points(s.Transducer, grid), s.Medium
    )
    rp = compute_travel_times(setup.run_param, s.Geometry, s.Medium, T, s.Transmit)
    rp["PML"] = grid.PML
    rp["record_movie"] = False
    if rp.get("BINARY_PATH") is None:
        rp["BINARY_PATH"] = str(binary_path("gpu" if solver == "3DG" else "cpu"))
    kgrid = KGrid(grid.shape, (grid.dx, grid.dy, grid.dz), grid.dt, q["steps_first_run"])
    transmit = preprocess_transmit(s.Transmit, s.Medium, kgrid)
    idx = np.flatnonzero(E._transducer_mask(T, grid).reshape(-1, order="F"))
    i, j, k = np.unravel_index(idx, grid.shape, order="F")
    voxels = np.column_stack([grid.x[i], grid.y[j], grid.z[k]])
    return SimpleNamespace(
        settings=settings, s=s, q=q, grid=grid, rp=rp, transmit=transmit, voxels=voxels,
        device=device,
    )  # fmt: skip


def bubbles(c, n: int, radius: float | None = None):
    """``n`` random bubbles in the vessel box (SonoVue radii, or all ``radius``) and their drive."""
    rng = np.random.default_rng(n)
    lo = np.array([float(c.s.Geometry.startDepth), -6e-3, -4e-3])
    hi = np.array([lo[0] + 0.012, 6e-3, 4e-3])
    d = c.s.Microbubble.Distribution
    r, p = np.ravel(d.Radii).astype(float), np.ravel(d.Probabilities).astype(float)
    radii = np.full(n, radius) if radius else rng.choice(r, size=n, p=p / p.sum())
    t = np.arange(c.q["steps_first_run"]) * c.grid.dt
    f0 = float(c.s.Transmit.CenterFrequency)
    pulse = 2e5 * np.sin(2 * np.pi * f0 * t) * np.exp(-(((t - 3 / f0) * f0 / 1.5) ** 2))
    return lo + rng.random((n, 3)) * (hi - lo), radii, np.tile(pulse.astype(np.float32), (n, 1))


def kgrid(c, nt: int):
    k_max = np.pi / c.grid.dt / float(c.s.Medium.SpeedOfSoundMinimum)
    return SimpleNamespace(dt=c.grid.dt, Nt=nt, k_max=k_max)


def medium(c, shape=(1, 1, 1)) -> dict:
    m = c.s.Medium
    return {
        "sound_speed": np.full(shape, float(m.SpeedOfSound)),
        "density": np.full(shape, float(m.Density)),
        "BonA": np.full(shape, float(m.BonA)),
        "alpha_coeff": np.full(shape, float(m.AttenuationA)),
        "alpha_power": float(m.AttenuationB),
    }


def mass_source(c, n: int, radius: float | None = None):
    from pyproteus.acoustic.simulators import _mass_source

    pts, radii, drive = bubbles(c, n, radius)
    ms = _mass_source(
        drive, {"radii": radii}, kgrid(c, c.q["steps_receive"]), c.s.Medium, c.s.Microbubble,
        c.transmit, "independent", c.rp,
    )  # fmt: skip
    return pts, ms


def propagate(c, pts, ms, sensors, nt: int) -> None:
    from pyproteus.acoustic.homogeneous import run_simulation_homogeneous, to_numpy

    to_numpy(
        run_simulation_homogeneous(
            {**c.rp, "gridded": False},
            kgrid(c, nt),
            medium(c),
            {"mass_source": ms, "points": pts},
            {"points": sensors},
            reference_frequency=float(c.s.Transmit.CenterFrequency),
        )["p"]
    )


def self_sense(c, pts, ms, med, nt: int) -> None:
    from pyproteus.acoustic.full import compute_self_sense_pressure
    from pyproteus.acoustic.simulators import self_sense_support
    from pyproteus.backends.kwave import KGrid
    from pyproteus.medium.voxelize import voxelize_media_points

    vox = voxelize_media_points(pts, c.grid)
    g = c.grid
    compute_self_sense_pressure(
        KGrid(g.shape, (g.dx, g.dy, g.dz), g.dt, nt),
        g, vox.index, vox.points, ms, med, self_sense_support(c.s.Medium, c.transmit, g), c.rp,
    )  # fmt: skip


def kwave_probe(settings, device: int) -> tuple:
    from pyproteus import estimate as E

    q = E.estimate_memory(settings).quantities

    def run() -> float:
        return E._kwave_step_time(settings, q, (10, 40), lambda m: None, None, None, 1, device)

    return "kwave", int(q["grid_points_full"]), run


def smaller_kwave_probe(solver: str, ppw: float, device: int) -> tuple:
    """The k-Wave probe on the same domain at 3/4 of the points per wavelength."""
    import cases

    from pyproteus import estimate as E

    fig = cases.FIGURES["fig10"]
    s = cases.build_settings(fig, fig.runs[0], solver=solver, ppw=0.75 * ppw)
    return kwave_probe(E.resolve_settings(s), device)


def out_of_memory(exc: Exception) -> bool:
    """k-Wave's or CuPy's (``run_simulation_homogeneous`` retries once) out-of-memory error."""
    from pyproteus.acoustic.homogeneous import is_device_oom

    return is_device_oom(exc) or ("not enough" in str(exc).lower() and "memory" in str(exc))


def probes(c, small: bool) -> list:
    """``(name, n, function)``; the mass sources of the propagation probes are made beforehand."""
    nt1, nt2, nt3 = (c.q[f"steps_{k}"] for k in ("first_run", "bubble_stage", "receive"))
    out = [kwave_probe(c.settings, c.device)]
    for n in (16, 32) if small else (64, 256):
        out.append(("mass_poly", n, lambda n=n: mass_source(c, n)))
        out.append(("mass_mono", n, lambda n=n: mass_source(c, n, MONO_RADIUS)))
    for n in (2, 4) if small else (8, 32):
        a = mass_source(c, n)
        out.append(("receive", n, lambda a=a: propagate(c, *a, c.voxels, nt3)))
    for n in (16, 32) if small else (300, 1000, 3000):
        p, m = mass_source(c, 16)  # the propagation cost does not depend on the signal
        reps = -(-n // 16)
        rng = np.random.default_rng(1)
        p = (np.tile(p, (reps, 1)) + rng.normal(0, 1e-3, (16 * reps, 3)))[:n]
        a = (p, np.tile(m, (reps, 1))[:n])
        out.append(("pairs", n, lambda a=a: propagate(c, *a, a[0], nt2)))
    med = medium(c, c.grid.shape)
    for n in (1, 2) if small else (2, 6):
        a = mass_source(c, n)
        out.append(("self_sense", n, lambda a=a: self_sense(c, *a, med, nt2)))
        out.append(("self_sense_first", n, lambda a=a: self_sense(c, *a, med, nt1)))
    return out


def free_cupy_cache(device: int) -> str:
    """Give CuPy's cached memory back to the GPU; the free memory then, as text."""
    from pyproteus.acoustic.homogeneous import device_free_bytes, release_device_memory

    try:
        import cupy
    except ImportError:  # CPU
        return ""
    with cupy.cuda.Device(device):
        cupy.fft.config.get_plan_cache().clear()  # cached FFT plans hold work areas
        release_device_memory(cupy)
        return f" ({(device_free_bytes(cupy) or 0) / 2**30:.1f} GB free on GPU {device})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--ppw", type=float, default=8.0)
    ap.add_argument("--solver", default="3DG", choices=("3DG", "3DC"))
    a = ap.parse_args()
    start = time.perf_counter()

    def say(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    say("set-up: grid, transducer")
    c = build(a.solver, a.ppw, a.device)
    keys = (
        "grid_points_full", "steps_first_run", "steps_bubble_stage", "steps_receive",
    )  # fmt: skip
    rep = {
        "solver": a.solver, "ppw": a.ppw, "load": os.getloadavg()[0],
        "case": {**{k: int(c.q[k]) for k in keys}, "transducer_voxels": len(c.voxels)},
        "samples": {},
    }  # fmt: skip
    say("set-up: test bubbles and their echoes")
    todo = probes(c, small=a.ppw < 6)
    for i, (name, n, f) in enumerate(todo[1:], 1):  # imports, FFT plans, first GPU use: not timed
        say(f"warm-up {i}/{len(todo) - 1} (not timed): {name}, n={n}")
        try:
            f()
        except Exception as exc:
            if not out_of_memory(exc):
                raise
            say("  not enough GPU memory now; tried again in round 1")
    ppw = a.ppw
    for r in range(a.rounds):
        for i in range(len(todo)):
            while True:
                name, n, f = todo[i]
                # k-Wave is another process: it needs the memory CuPy keeps
                k_wave = name == "kwave" or name.startswith("self_sense")
                free = free_cupy_cache(a.device) if k_wave else ""
                say(f"round {r + 1}/{a.rounds}, probe {i + 1}/{len(todo)}: {name}, n={n}{free}")
                t0 = time.perf_counter()
                try:
                    value = f()
                except Exception as exc:
                    if not out_of_memory(exc):
                        raise
                    if name == "kwave" and ppw == a.ppw:
                        say("  not enough GPU memory for the full grid: using a smaller one")
                        ppw *= 0.75
                        todo[i] = smaller_kwave_probe(a.solver, a.ppw, a.device)
                        continue
                    say("  not enough GPU memory now: skipped in this round")
                    break
                dt = float(value) if name == "kwave" else time.perf_counter() - t0
                rep["samples"].setdefault(name, {}).setdefault(str(n), []).append(dt)
                break
        a.out.write_text(json.dumps(rep, indent=1))  # after every round: a stopped run is usable
        say(f"round {r + 1}/{a.rounds} done, saved to {a.out}")
    for name, by_n in rep["samples"].items():
        for n, v in by_n.items():
            print(f"{name:>10} n={n:>5}: min {min(v):9.4f} s, median {np.median(v):9.4f} s")


if __name__ == "__main__":
    main()
