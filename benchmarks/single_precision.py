"""Benchmark: single (float32/complex64) vs double kernels of the propagation and ``compute_RF``.

Times ``run_simulation_homogeneous`` (exact and gridded distances) and ``compute_RF`` on a
PROTEUS-like problem (bubbles in a 4 × 2 × 1 cm box in front of a linear array, 62.5 MHz) for
``DATA_CAST`` ``'single'``/``'double'`` (CPU) or ``'gpuArray-single'``/``'gpuArray-double'``
(GPU, CuPy), and reports the single result's error relative to the double one (class 1e-6).

    python benchmarks/single_precision.py                 # CPU
    python benchmarks/single_precision.py --device gpu    # CuPy, device 0
    python benchmarks/single_precision.py --bubbles 1000 --elements 128 --repeat 3

Timings are the best of ``--repeat`` runs after one warm-up run. On the GPU, ``compute_RF`` includes
the host round trip of its impulse-response step (done on the host, as MATLAB).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.sparse as sp

from pyproteus.acoustic import compute_RF, run_simulation_homogeneous
from pyproteus.acoustic.homogeneous import to_numpy

FS = 62.5e6
DT = 1 / FS
C0 = 1540.0
MEDIUM = {"density": 1000.0, "sound_speed": C0, "alpha_coeff": 0.5, "alpha_power": 1.1}


def problem(n_bubbles: int, nt: int, n_el: int, n_int: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(nt) * DT
    t0 = rng.uniform(2e-6, 0.4 * nt * DT, (n_bubbles, 1))
    f0 = rng.uniform(2e6, 4e6, (n_bubbles, 1))
    env = np.exp(-(((t - t0) / 4e-7) ** 2))
    ms = rng.uniform(0.2, 2.0, (n_bubbles, 1)) * 1e-12 * env * np.sin(2 * np.pi * f0 * (t - t0))
    pts = np.column_stack(
        [
            rng.uniform(5e-3, 45e-3, n_bubbles),
            rng.uniform(-10e-3, 10e-3, n_bubbles),
            rng.uniform(-0.5e-3, 0.5e-3, n_bubbles),
        ]
    )
    ip = np.zeros((n_el, n_int, 3))
    ip[:, :, 1] = ((np.arange(n_el) - (n_el - 1) / 2) * 0.3e-3)[:, None]
    ip[:, :, 2] = np.linspace(-2e-3, 2e-3, n_int)[None, :]
    T = {
        "integration_points": ip,
        "integration_receive_apodization": np.ones((n_el, n_int)),
        "integration_receive_delays": np.tile(np.linspace(0, 1e-6, n_int), (n_el, 1)),
        "integration_weights": 1.0,
        "ReceiveImpulseResponse": np.sin(np.linspace(0, 6 * np.pi, 250)) * np.hanning(250),
        "SamplingRate": 250e6,
    }
    # sensors = integration points (column-major (element, point) order), identity weights
    sensors = ip.transpose(1, 0, 2).reshape(-1, 3)
    W = sp.identity(n_el * n_int, format="csr")
    return ms, pts, sensors, T, W


def best(fn, repeat: int) -> tuple[float, object]:
    out = fn()  # warm-up (FFT plans, kernel compilation)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times), out


def rel(a, b) -> float:
    a, b = to_numpy(a).astype(float), to_numpy(b).astype(float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--device-num", type=int, default=0)
    ap.add_argument("--bubbles", type=int, default=300)
    ap.add_argument("--nt", type=int, default=1500)
    ap.add_argument("--elements", type=int, default=96)
    ap.add_argument("--points", type=int, default=5, help="integration points per element")
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args(argv)

    ms, pts, sensors, T, W = problem(args.bubbles, args.nt, args.elements, args.points)
    prefix = "gpuArray-" if args.device == "gpu" else ""
    sync = (lambda: None) if args.device == "cpu" else _cuda_sync
    print(
        f"device {args.device}, {args.bubbles} bubbles, Nt {args.nt}, "
        f"{args.elements} elements × {args.points} points"
    )
    print(f"{'stage':<26}{'double [s]':>12}{'single [s]':>12}{'speed-up':>10}{'rel err':>10}")
    p_by = {}
    for gridded in (False, True):
        res = {}
        for prec, dtype in (("double", np.float64), ("single", np.float32)):
            rp = {
                "DATA_CAST": prefix + prec,
                "DEVICE_NUM": args.device_num,
                "gridded": gridded,
            }
            src = {"points": pts, "mass_source": ms.astype(dtype)}

            def run(rp=rp, src=src):
                p = run_simulation_homogeneous(
                    rp, {"dt": DT, "Nt": args.nt}, MEDIUM, src, {"points": sensors}
                )["p"]
                sync()
                return p

            res[prec] = best(run, args.repeat)
        name = "propagation " + ("gridded" if gridded else "exact")
        _row(name, res)
        p_by[gridded] = res
    p32 = to_numpy(p_by[False]["single"][1])
    p64 = to_numpy(p_by[False]["double"][1])
    res = {}
    for prec, p in (("double", p64), ("single", p32)):

        def rf(prec=prec, p=p):
            return compute_RF(T, {"p": p}, W, {"dt": DT}, {"DATA_CAST_RF": prefix + prec})

        res[prec] = best(rf, args.repeat)
    _row("compute_RF", res)


def _row(name: str, res: dict) -> None:
    t64, p64 = res["double"]
    t32, p32 = res["single"]
    assert to_numpy(p32).dtype == np.float32 and to_numpy(p64).dtype == np.float64
    print(f"{name:<26}{t64:>12.3f}{t32:>12.3f}{t64 / t32:>9.1f}×{rel(p32, p64):>10.1e}")


def _cuda_sync() -> None:
    import cupy

    cupy.cuda.Device().synchronize()


if __name__ == "__main__":
    main()
