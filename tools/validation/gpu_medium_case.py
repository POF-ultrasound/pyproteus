"""Medium case on GPU: main_RF on the CUDA k-Wave binary + CuPy vs the CPU run.

Four steps; only the GPU runs need the cluster (D-16).

1. ``prepare`` (local, needs the MATLAB shared session 'pyp' or a MATLAB Engine):
   writes the medium-case settings (``medium.mat``) and a MATLAB ground truth
   (``gt/medium``) into FOLDER. Copy FOLDER to the cluster.
2. ``run --device cpu|gpu [--path hybrid|full]``: pyproteus ``main_RF`` on
   FOLDER, Solver ``3DC`` (OMP binary, NumPy propagation) or ``3DG`` (CUDA
   binary, CuPy propagation on ``--device-number``); output
   ``FOLDER/<device>_<path>/rf.h5`` and the wall time in ``timing.json``.
   ``--gridded off`` (default) runs both devices with exact receive distances
   (the D-31 GPU default), so the comparison sees only CPU/GPU differences;
   ``--gridded on`` adds a gridded run (``<device>_<path>_on``) for the D-31 timing.
3. ``transmit --device cpu|gpu``: transmit-only RF (no bubbles, same medium) in
   ``FOLDER/transmit_<device>.npy``; the transmit is ~1e3 x the echoes (B-184).
4. ``compare``: RF GPU vs CPU per frame and pulse relative to max|RF| (pass
   ≤ 1e-5, k-Wave class: FFTW vs cuFFT in single precision dominate; propagation
   and RF alone are at 1e-6, D-13/M2) and, with step 3 done on both devices, the
   bubble part RF - transmit-only RF relative to its own max (pass ≤ 1e-3, D-24;
   a value above 1e-5 is reported).

Medium case: P4-1 with 32 elements (9.4 mm), PPW 6, bounding box
10 × 6 × 2 mm from 10 mm depth, 200 bubbles, 2 frames, 2 interactions,
Standard pulsing, GUI-default medium (Inhomogeneity 0.02, BonA 6, 0.75 dB/cm/MHz^1.5).

Cluster commands (from the repository root, env with pyproteus[dev] + cupy).
Once per checkout, ``sh tools/kwave_binaries/setup_linux.sh``: k-wave-python's Linux
binaries need Ubuntu 22.04's HDF5 and CUDA 13 libraries (B-188); ``run`` then
uses the wrappers in ``tools/kwave_binaries/bin/linux`` automatically.

    python tools/validation/gpu_medium_case.py run FOLDER --device gpu --device-number 0
    python tools/validation/gpu_medium_case.py run FOLDER --device cpu  # or copy cpu_hybrid/
    python tools/validation/gpu_medium_case.py transmit FOLDER --device gpu --device-number 0
    python tools/validation/gpu_medium_case.py transmit FOLDER --device cpu
    python tools/validation/gpu_medium_case.py compare FOLDER
    python tools/validation/gpu_medium_case.py run FOLDER --device gpu --gridded on   # D-31 timing
    python tools/validation/gpu_medium_case.py run FOLDER --device gpu --path full  # slow
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

MEDIUM = dict(
    name="medium",
    n_el=32,
    element_height=4e-3,
    ppw=6.0,
    start_depth=10e-3,
    diagonal=(10e-3, 6e-3, 2e-3),
    n_interactions=2,
    n_mb=200,
    n_frames=2,
)
HERE = Path(__file__).resolve().parent
KWAVE = HERE.parent / "kwave_binaries"
LINUX_LIBS = KWAVE / ".kwave-libs-linux"  # made by setup_linux.sh (B-188)
LINUX_WRAPPERS = KWAVE / "bin" / "linux"
SEED = 7  # MatlabRNG seed of the medium (run and transmit alike)
BUBBLE_CLASS = 1e-3  # D-24 end-to-end RF class; the bubble ODE amplifies k-Wave's 1e-6 level


def prepare(folder: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.oracle.main_rf_case import Case, matlab_settings, write_ground_truth

    from validation.oracle_rf_case import ORACLE, engine

    folder = folder.expanduser().resolve()  # MATLAB's cwd is not ours
    folder.mkdir(parents=True, exist_ok=True)
    eng = engine()
    case = Case(**MEDIUM)
    matlab_settings(eng, ORACLE, case)
    eng.eval(f"save('{folder / 'medium.mat'}', '-struct', 'S');", nargout=0)
    write_ground_truth(eng, folder / "gt" / "medium", case)
    eng.eval("clear S", nargout=0)
    (folder / "case.json").write_text(json.dumps(MEDIUM, indent=1))
    print(f"prepared {folder}")


def _settings(folder: Path, device: str, path: str):
    from pyproteus.acoustic.setup import load_settings

    s = load_settings(folder / "medium.mat")
    s.SimulationParameters.Solver = "3DG" if device == "gpu" else "3DC"
    s.SimulationParameters.HybridSimulation = path == "hybrid"
    return s


def _binary(device: str, binary: str | None) -> tuple[str | None, dict]:
    """k-Wave binary and its environment: D-10 wrapper on the Mac, B-188 wrappers on Linux."""
    if device == "cpu" and sys.platform == "darwin" and binary is None:
        sys.path.insert(0, str(HERE.parent))
        from kwave_oracle import runners as kt  # D-10 wrapper on the Mac

        return str(kt.WRAPPER), {"binary_env": kt.binary_env()}
    if (
        sys.platform.startswith("linux")
        and binary is None
        and not os.environ.get("PYPROTEUS_KWAVE_BINARY")
        and (LINUX_LIBS / "lib" / "libhdf5_serial_hl.so.100").exists()  # setup completed
    ):
        import kwave  # B-188: Ubuntu-built binaries, libraries from setup_linux.sh

        env = {"KWAVE_BINARY_DIR": str(kwave.BINARY_PATH), "KWAVE_LIBS": str(LINUX_LIBS / "lib")}
        return str(LINUX_WRAPPERS), {"binary_env": env}
    return binary, {}


def run(
    folder: Path, device: str, path: str, device_number: int, binary: str | None, gridded: str
) -> None:
    from pyproteus.acoustic import main_RF
    from pyproteus.numerics import MatlabRNG

    s = _settings(folder, device, path)
    binary, kw = _binary(device, binary)
    out = folder / f"{device}_{path}" if gridded == "off" else folder / f"{device}_{path}_{gridded}"
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main_RF(
            s,
            folder / "gt" / "medium",
            out,
            gridded_receive={"auto": None, "on": True, "off": False}[gridded],
            rng=MatlabRNG(SEED),
            binary_path=binary,
            device_number=device_number if device == "gpu" else None,
            **kw,
        )
    dt = time.time() - t0
    (out / "timing.json").write_text(json.dumps({"seconds": dt, "device": device, "path": path}))
    print(f"{device} {path}: {dt:.1f} s -> {out / 'rf.h5'}")


def transmit(folder: Path, device: str, device_number: int, binary: str | None) -> None:
    """Transmit-only RF (no bubbles) on DEVICE, one k-Wave run per pulse: transmit_<device>.npy."""
    sys.path.insert(0, str(HERE.parents[1]))
    from tests.oracle.main_rf_case import transmit_only_rf

    binary, kw = _binary(device, binary)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = transmit_only_rf(
            _settings(folder, device, "hybrid"),
            folder / "gt" / "medium",
            binary_path=binary,
            seed=SEED,  # same medium as ``run``
            device_number=device_number if device == "gpu" else None,
            **kw,
        )
    out = folder / f"transmit_{device}.npy"
    np.save(out, np.stack(t))
    print(f"{device} transmit only: {time.time() - t0:.1f} s -> {out}")


def compare(folder: Path, path: str) -> int:
    """Total RF at the k-Wave class (1e-5); bubble part (RF - transmit-only RF) reported."""
    from pyproteus.io.frames import RFFile

    cpu = list(RFFile(folder / f"cpu_{path}" / "rf.h5"))
    gpu = list(RFFile(folder / f"gpu_{path}" / "rf.h5"))
    tc, tg = (folder / f"transmit_{d}.npy" for d in ("cpu", "gpu"))
    t_cpu, t_gpu = (np.load(f) if tc.is_file() and tg.is_file() else None for f in (tc, tg))
    worst = worst_bubble = 0.0
    for a, b in zip(cpu, gpu, strict=True):
        for k, (x, y) in enumerate(zip(a.rf, b.rf, strict=True)):
            x, y = np.asarray(x, float), np.asarray(y, float)
            e = np.abs(x - y).max() / np.abs(x).max()
            worst = max(worst, e)
            line = f"frame {a.frame} pulse {k + 1}: max|GPU-CPU|/max|CPU| = {e:.2e}"
            if t_cpu is not None:
                bx, by = x - t_cpu[k], y - t_gpu[k]
                eb = np.abs(bx - by).max() / np.abs(bx).max()
                worst_bubble = max(worst_bubble, eb)
                ratio = np.abs(x).max() / np.abs(bx).max()
                floor = ratio * np.finfo(np.float32).eps / 2  # rf.h5 stores float32
                line += f", bubble part {eb:.2e} (max|RF|/max|bubble| = {ratio:.0f}, "
                line += f"float32 floor ~{floor:.0e})"
            print(line)
    if t_cpu is not None:
        et = np.abs(t_cpu - t_gpu).max() / np.abs(t_cpu).max()
        print(f"transmit only: max|GPU-CPU|/max|CPU| = {et:.2e}")
    else:
        print("bubble part: not checked (run the 'transmit' step on both devices)")
    for d in ("cpu", "gpu"):
        t = folder / f"{d}_{path}" / "timing.json"
        if t.is_file():
            print(d, json.loads(t.read_text())["seconds"], "s")
    ok = worst <= 1e-5 and worst_bubble <= BUBBLE_CLASS
    print("PASS" if ok else "FAIL", f"(total {worst:.2e}, class 1e-5", end="")
    if t_cpu is not None:
        print(f"; bubble part {worst_bubble:.2e}, class {BUBBLE_CLASS:g}", end="")
        if worst_bubble > 1e-5:
            print(", above the k-Wave class: report it", end="")
    print(")")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["prepare", "run", "transmit", "compare"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    ap.add_argument("--path", choices=["hybrid", "full"], default="hybrid")
    ap.add_argument("--device-number", type=int, default=0)
    ap.add_argument(
        "--gridded",
        choices=["off", "on", "auto"],
        default="off",
        help="hybrid receive distances: off = exact (GPU default, both "
        "devices alike for the comparison), on = gridded (PROTEUS), auto = exact on the GPU, "
        "gridded on the CPU",
    )
    ap.add_argument("--binary", default=None, help="k-Wave binary (default: k-wave-python's)")
    a = ap.parse_args()
    if a.step == "prepare":
        prepare(a.folder)
    elif a.step == "run":
        run(a.folder, a.device, a.path, a.device_number, a.binary, a.gridded)
    elif a.step == "transmit":
        transmit(a.folder, a.device, a.device_number, a.binary)
    else:
        sys.exit(compare(a.folder, a.path))
