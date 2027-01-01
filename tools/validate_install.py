"""Validate a pyproteus install on this machine.

    python tools/validate_install.py [--out DIR] [--workers N] [--gpu auto|on|off] [--update-reference]

Run it from a checkout (it needs ``tools/validation/reference.npz`` and the pipe-mesh helper of
``tests/unit/flow_cases.py``). It reports the platform, Python, NumPy, CuPy, GPU and k-Wave binary
status, then runs one small case through the real command line (``python -m pyproteus``):

1. ``settings new`` / ``settings validate`` and ``estimate``;
2. ``streamlines`` through a synthetic Poiseuille pipe (no download) -> compared with the stored
   reference ground truth;
3. ``run`` with one worker -> ``rf.h5`` compared with the stored reference RF (end-to-end class
   1e-3 x max; the same-binary figure is reported too);
4. ``run`` with N workers -> must equal the one-worker RF (1e-5 x max, k-Wave class: the binary is not repeatable);
5. an interrupted ``run`` (killed after the first finished frames), ``status``, then the resume ->
   must equal the one-worker RF and skip the finished frames;
6. ``run --keep-parts``, ``rf.h5`` removed, ``merge`` -> must equal the one-worker RF;
7. with CuPy and a CUDA device (``Solver = "3DG"``): ``run --devices 0`` (and all devices) ->
   compared with a CPU run using exact receive distances (``--exact-receive``, as the GPU)
   at the single-precision GPU class (1e-5 x max here; 1e-6 for the kernel alone).

Writes ``validation_report.json`` and ``validation_report.md`` into ``--out`` (default
``pyproteus_validation_<host>``) and exits 1 if a step failed. Nothing is downloaded.
``--update-reference`` (developers only) rewrites ``tools/validation/reference.npz`` from this
machine's one-worker run.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tools" / "validation" / "reference.npz"
if str(ROOT / "src") not in sys.path and (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: case definition (fixed: the stored reference belongs to it)
N_FRAMES = 12
N_BUBBLES = 12
SEED_FLOW = 3
SEED_RUN = 0
TOL_REFERENCE = 1e-3  # end-to-end RF vs the stored reference (other machine, other binary build)
TOL_GT = 1e-9  # ground truth vs the stored reference (relative to max |position|)
TOL_SAME = 1e-5  # same machine, same code path (workers, resume, merge): the k-Wave binary is not repeatable run to run (B-271), 1e-6 seen
TOL_GPU = 1e-5  # GPU vs CPU RF, single precision (kernel alone: 1e-6)

PASS, FAIL, SKIP, WARN = "pass", "fail", "skip", "warn"


# =============================================================================== environment


def _ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MemStatus()
        st.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
        return st.ullTotalPhys / 1e9
    except Exception:
        return None


def _version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def environment() -> dict[str, Any]:
    """Platform, packages, GPU and k-Wave binary status (never raises)."""
    os.environ.setdefault("KWAVE_PYTHON", sys.executable)  # for the k-Wave wrapper scripts
    env: dict[str, Any] = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "ram_gb": float(f"{_ram_gb() or 0:.1f}") or None,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
    }
    for pkg in (
        "pyproteus",
        "numpy",
        "scipy",
        "h5py",
        "pydantic",
        "typer",
        "k-wave-python",
        "meshio",
        "threadpoolctl",
        "cupy-cuda12x",
        "cupy-cuda11x",
        "cupy",
    ):
        v = _version(pkg)
        if v:
            env[pkg] = v
    try:
        import pyproteus

        env["pyproteus_path"] = str(Path(pyproteus.__file__).parent)
    except Exception as exc:
        env["pyproteus_import_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from pyproteus.backends.kwave import binary_path

        p = binary_path()
        env["kwave_binary"] = str(p)
        env["kwave_binary_exists"] = p.exists()
    except Exception as exc:
        env["kwave_binary"] = None
        env["kwave_binary_error"] = f"{type(exc).__name__}: {exc}"
    if env.get("kwave_binary_exists"):
        ok, msg = probe_binary(env["kwave_binary"])
        # fallbacks when the bundled binary cannot load its libraries: macOS D-10 wrapper
        # (tools/kwave_binaries/setup_macos.sh), Linux B-188 wrappers (tools/kwave_binaries/setup_linux.sh)
        wrappers = {
            "darwin": ROOT / "tools" / "kwave_binaries" / "bin" / "macos",
            "linux": ROOT / "tools" / "kwave_binaries" / "bin" / "linux",
        }
        wdir = wrappers.get(sys.platform)
        if not ok and wdir is not None and (wdir / "kspaceFirstOrder-OMP").is_file():
            ok2, msg2 = probe_binary(wdir / "kspaceFirstOrder-OMP")
            if ok2:
                os.environ["PYPROTEUS_KWAVE_BINARY"] = str(
                    wdir if sys.platform == "linux" else wdir / "kspaceFirstOrder-OMP"
                )
                env["kwave_binary"] = str(wdir / "kspaceFirstOrder-OMP")
                msg = f"bundled binary does not start; using the wrapper in {wdir} ({msg2})"
                ok = True
        env["kwave_binary_runs"] = ok
        env["kwave_binary_probe"] = msg
        if gpus():
            try:
                from pyproteus.backends.kwave import binary_path as _bp

                cuda = _bp("gpu")
                env["kwave_cuda_binary"] = str(cuda)
                ok_c, msg_c = probe_binary(cuda)
                wc = ROOT / "tools" / "kwave_binaries" / "bin" / "linux" / "kspaceFirstOrder-CUDA"
                if not ok_c and sys.platform == "linux" and wc.is_file():
                    ok_w, msg_w = probe_binary(wc)
                    if ok_w:
                        os.environ["PYPROTEUS_KWAVE_BINARY"] = str(wc.parent)
                        ok_c, msg_c = (
                            True,
                            f"bundled CUDA binary does not start; using {wc} ({msg_w})",
                        )
                env["kwave_cuda_binary_runs"], env["kwave_cuda_binary_probe"] = ok_c, msg_c
            except Exception as exc:
                env["kwave_cuda_binary_runs"] = False
                env["kwave_cuda_binary_probe"] = f"{type(exc).__name__}: {exc}"
    env["PYPROTEUS_KWAVE_BINARY"] = os.environ.get("PYPROTEUS_KWAVE_BINARY")
    env["gpus"] = gpus()
    smi = shutil.which("nvidia-smi")
    if smi:
        with contextlib.suppress(Exception):
            out = subprocess.run(
                [smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            env["nvidia_smi"] = out.stdout.strip().splitlines()
    return env


def probe_binary(path: str | Path) -> tuple[bool, str]:
    """Start the k-Wave binary with ``--version``: catches missing shared libraries."""
    try:
        r = subprocess.run(
            [str(path), "--version"], capture_output=True, text=True, timeout=60, check=False
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    text = (r.stdout + r.stderr).strip()
    ok = (
        "kspaceFirstOrder" in text
        and "Library not loaded" not in text
        and "error while loading" not in text
    )
    return ok, text.splitlines()[0][:200] if text else f"exit {r.returncode}, no output"


def gpus() -> list[dict[str, Any]]:
    """CUDA devices CuPy can use (empty without CuPy or a device)."""
    try:
        import cupy
    except Exception:
        return []
    try:
        out = []
        for i in range(cupy.cuda.runtime.getDeviceCount()):
            p = cupy.cuda.runtime.getDeviceProperties(i)
            name = p["name"].decode() if isinstance(p["name"], bytes) else str(p["name"])
            out.append(
                {
                    "index": i,
                    "name": name,
                    "memory_gb": float(f"{p['totalGlobalMem'] / 1e9:.1f}"),
                    "compute_capability": f"{p['major']}.{p['minor']}",
                }
            )
        return out
    except Exception as exc:
        return [{"error": f"{type(exc).__name__}: {exc}"}]


# =============================================================================== helpers


class Report:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.steps: list[dict[str, Any]] = []
        self.numbers: dict[str, Any] = {}

    def add(self, name: str, status: str, seconds: float, detail: str = "") -> None:
        self.steps.append(
            {"step": name, "status": status, "seconds": float(f"{seconds:.1f}"), "detail": detail}
        )
        print(f"[{status.upper():4s}] {name} ({seconds:.1f} s) {detail}", flush=True)

    @property
    def ok(self) -> bool:
        return all(s["status"] != FAIL for s in self.steps)


def cli(args: list[object], log: Path, env: dict[str, str] | None = None, timeout: float = 3600):
    """Run ``python -m pyproteus ARGS``; stdout+stderr go to ``log``. Returns the result."""
    cmd = [sys.executable, "-m", "pyproteus", *map(str, args)]
    full_env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
        ),
        **(env or {}),
    }
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=full_env,
        timeout=timeout,
        check=False,
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        f"$ {' '.join(cmd)}\n[exit {res.returncode}]\n--- stdout\n{res.stdout}"
        f"--- stderr\n{res.stderr}",
        encoding="utf-8",
    )
    return res


def rf_arrays(path: Path) -> dict[int, Any]:
    from pyproteus.io.frames import RFFileSet

    f = RFFileSet(path)
    return {n: [a for a in f.read_frame(n, bubbles=False).rf] for n in sorted(f.frames)}


def rel_diff(a: dict[int, Any], b: dict[int, Any]) -> float:
    """Max over frames and pulses of ``max|a-b| / max|b|`` (inf if the frames differ)."""
    import numpy as np

    if sorted(a) != sorted(b):
        return float("inf")
    worst = 0.0
    for n in a:
        for x, y in zip(a[n], b[n], strict=True):
            if x.shape != y.shape:
                return float("inf")
            scale = float(np.abs(y).max()) or 1.0
            worst = max(worst, float(np.abs(x.astype(float) - y.astype(float)).max()) / scale)
    return worst


def write_case(work: Path) -> tuple[Path, Path]:
    """The case settings (TOML) and the synthetic pipe mesh (VTU) of the validation."""
    import meshio
    import numpy as np
    from tests.unit.flow_cases import pipe_mesh, poiseuille

    from pyproteus.config import save_settings_toml
    from pyproteus.config.json_io import load_settings_json

    pts, cells = pipe_mesh(radius=1e-3, length=4e-3, n=4, nz=6, kind="tetra")
    mesh = meshio.Mesh(pts, cells, point_data={"u": poiseuille(pts, 1e-3, 0.2)})
    vtu = work / "pipe.vtu"
    meshio.write(vtu, mesh)
    s = load_settings_json(ROOT / "tests" / "unit" / "data" / "main_rf_tiny.json")
    s.Microbubble.Number = float(N_BUBBLES)
    s.Acquisition.NumberOfFrames = float(N_FRAMES)
    s.Acquisition.NumberOfPulses = 1.0
    s.Acquisition.FrameRate = 100.0
    s.Acquisition.TimeBetweenPulses = 1e-3
    s.Geometry.Rotation = np.eye(3)  # the pipe is where it is: identity placement
    s.Geometry.STLunit = 1.0
    s.Geometry.Center = np.zeros((3, 1))
    s.Geometry.BoundingBox.Center = np.zeros((3, 1))
    s.SimulationParameters.Solver = "3DC"  # CPU: the k-Wave OMP binary
    toml = work / "case.toml"
    save_settings_toml(s, toml)
    s.SimulationParameters.Solver = "3DG"  # GPU: the k-Wave CUDA binary + CuPy
    save_settings_toml(s, work / "case_gpu.toml")
    return toml, vtu


def wait_for_frames(run_dir: Path, proc: subprocess.Popen, n: int, timeout: float) -> int:
    """Poll ``run.log`` until ``n`` frames are logged done (or the process ends)."""
    log = run_dir / "run.log"
    t0, seen = time.time(), 0
    while time.time() - t0 < timeout and proc.poll() is None:
        with contextlib.suppress(OSError):
            seen = sum(
                " done in " in line
                for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
            )
        if seen >= n:
            break
        time.sleep(0.02)
    return seen


def kill(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False
        )
    else:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


# =============================================================================== the steps


def timed(rep: Report, name: str, fn) -> Any:
    t0 = time.perf_counter()
    try:
        status, detail, value = fn()
    except Exception as exc:
        rep.add(name, FAIL, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}")
        (rep.out / "logs").mkdir(exist_ok=True)
        (rep.out / "logs" / f"{name.replace(' ', '_')}_traceback.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        return None
    rep.add(name, status, time.perf_counter() - t0, detail)
    return value


def run_validation(args: argparse.Namespace) -> Report:
    import numpy as np

    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        if not (out / "validation_report.json").is_file():
            raise SystemExit(
                f"{out} exists and is not an earlier validation folder; give an empty or new --out"
            )
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    rep = Report(out)
    env = environment()
    rep.numbers["environment"] = env
    print(json.dumps({k: v for k, v in env.items() if k != "nvidia_smi"}, indent=1), flush=True)

    ref = None
    if REFERENCE.is_file():
        ref = np.load(REFERENCE)
    elif not args.update_reference:
        rep.add("reference", FAIL, 0.0, f"{REFERENCE} missing (checkout incomplete)")
        return rep

    def check_env():
        problems = [k for k in ("pyproteus_import_error", "kwave_binary_error") if k in env]
        if problems:
            return FAIL, "; ".join(str(env[k]) for k in problems), None
        if not env.get("kwave_binary_exists"):
            return FAIL, f"k-Wave binary missing: {env.get('kwave_binary')}", None
        if not env.get("kwave_binary_runs"):
            hint = (
                "macOS: `sh tools/kwave_binaries/setup_macos.sh` (or `brew install fftw hdf5 zlib libomp`)"
                if sys.platform == "darwin"
                else "Linux: `sh tools/kwave_binaries/setup_linux.sh`"
                if sys.platform == "linux"
                else "see docs/dev/hardware-validation.md"
            )
            return (
                FAIL,
                f"k-Wave binary does not start: {env.get('kwave_binary_probe')}. {hint}",
                None,
            )
        return PASS, f"{env['platform']}, Python {env['python']}, numpy {env.get('numpy')}", None

    if timed(rep, "environment", check_env) is None and not rep.ok:
        return rep

    work = out / "case"
    work.mkdir()

    def make_case():
        toml, vtu = write_case(work)
        return PASS, f"{N_FRAMES} frames, {N_BUBBLES} bubbles, synthetic pipe", (toml, vtu)

    made = timed(rep, "case files", make_case)
    if made is None:
        return rep
    toml, vtu = made

    def settings_cmds():
        new = work / "defaults.toml"
        r1 = cli(["settings", "new", new], logs / "settings_new.log")
        r2 = cli(["settings", "validate", new], logs / "settings_validate_defaults.log")
        r3 = cli(["settings", "validate", toml], logs / "settings_validate_case.log")
        bad = [r.returncode for r in (r1, r2, r3) if r.returncode]
        return (FAIL, f"exit codes {bad}", None) if bad else (PASS, "", None)

    timed(rep, "settings new/validate", settings_cmds)

    def estimate_cmd():
        r = cli(["estimate", toml, "--workers", args.workers], logs / "estimate.log")
        if r.returncode:
            return FAIL, f"exit {r.returncode}: {r.stderr.strip()[-200:]}", None
        tail = [ln for ln in r.stdout.splitlines() if "total" in ln.lower()][-2:]
        return PASS, " | ".join(t.strip() for t in tail), None

    timed(rep, "estimate", estimate_cmd)

    gt = work / "ground_truth.h5"

    def streamlines():
        r = cli(
            ["streamlines", toml, "--flow", vtu, "--out", gt, "--seed", SEED_FLOW],
            logs / "streamlines.log",
        )
        if r.returncode:
            return FAIL, f"exit {r.returncode}: {r.stderr.strip()[-300:]}", None
        from pyproteus.io import read_ground_truth

        pos = np.asarray(read_ground_truth(gt).positions)
        rep.numbers["gt_positions_shape"] = list(pos.shape)
        if ref is None:
            return PASS, f"positions {pos.shape}", pos
        d = float(np.abs(pos - ref["positions"]).max() / np.abs(ref["positions"]).max())
        rep.numbers["gt_vs_reference"] = d
        return (PASS if d <= TOL_GT else FAIL), f"vs reference {d:.2e} (limit {TOL_GT:g})", pos

    if timed(rep, "streamlines", streamlines) is None:
        return rep

    def do_run(label: str, extra: list[object], run_dir: Path, settings: Path = toml):
        r = cli(
            ["run", settings, "--ground-truth", gt, "--out", run_dir, "--seed", SEED_RUN, *extra],
            logs / f"run_{label}.log",
            timeout=7200,
        )
        return r

    cpu_dir = work / "run_cpu_w1"
    cpu_rf: dict[int, Any] = {}

    def run_w1():
        nonlocal cpu_rf
        r = do_run("w1", ["--workers", 1], cpu_dir)
        if r.returncode:
            return FAIL, f"exit {r.returncode}: {r.stderr.strip()[-300:]}", None
        cpu_rf = rf_arrays(cpu_dir / "rf.h5")
        if sorted(cpu_rf) != list(range(1, N_FRAMES + 1)):
            return FAIL, f"frames {sorted(cpu_rf)}", None
        finite = all(
            np.isfinite(a).all() and np.abs(a).max() > 0 for v in cpu_rf.values() for a in v
        )
        if not finite:
            return FAIL, "RF has NaN or is all zero", None
        timing = json.loads((cpu_dir / "timing.json").read_text())["runs"][-1]
        rep.numbers["w1_timing_s"] = {k: timing.get(k) for k in ("shared_s", "jobs_s", "total_s")}
        if ref is None:
            return PASS, "no reference", True
        refrf = {n: [ref[f"rf_{n}"]] for n in range(1, N_FRAMES + 1)}
        d = rel_diff(cpu_rf, refrf)
        rep.numbers["rf_vs_reference"] = d
        st = PASS if d <= TOL_REFERENCE else FAIL
        return (
            st,
            f"vs reference {d:.2e} x max (limit {TOL_REFERENCE:g}); {timing['total_s']:.1f} s",
            True,
        )

    if timed(rep, "run workers=1", run_w1) is None or not cpu_rf:
        return rep

    def run_wn():
        d_dir = work / "run_cpu_wn"
        r = do_run("wn", ["--workers", args.workers], d_dir)
        if r.returncode:
            return FAIL, f"exit {r.returncode}: {r.stderr.strip()[-300:]}", None
        d = rel_diff(rf_arrays(d_dir / "rf.h5"), cpu_rf)
        rep.numbers["workers_n_vs_1"] = d
        t = json.loads((d_dir / "timing.json").read_text())["runs"][-1]
        st = PASS if d <= TOL_SAME else FAIL
        return (
            st,
            f"workers={args.workers} vs 1: {d:.2e} x max (limit {TOL_SAME:g}); {t['total_s']:.1f} s",
            True,
        )

    timed(rep, f"run workers={args.workers}", run_wn)

    def resume():
        rdir = work / "run_resume"
        cmd = [
            sys.executable,
            "-m",
            "pyproteus",
            "run",
            str(toml),
            "--ground-truth",
            str(gt),
            "--out",
            str(rdir),
            "--seed",
            str(SEED_RUN),
            "--workers",
            "1",
        ]
        popen_kw: dict[str, Any] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        with open(logs / "run_interrupted.log", "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, **popen_kw)
            seen = wait_for_frames(rdir, proc, 2, timeout=1800)
            finished_early = proc.poll() is not None
            kill(proc)
        if finished_early:
            return (
                WARN,
                f"run ended before it could be interrupted ({seen} frames): resume untested",
                None,
            )
        st = cli(["status", rdir], logs / "status_interrupted.log")
        if st.returncode or "frame(s) finished" not in st.stdout:
            return (
                FAIL,
                f"status failed: {st.stdout.strip()[-200:]} {st.stderr.strip()[-200:]}",
                None,
            )
        r = do_run("resumed", ["--workers", 1], rdir)
        if r.returncode:
            return FAIL, f"resume exit {r.returncode}: {r.stderr.strip()[-300:]}", None
        log_text = (rdir / "run.log").read_text(encoding="utf-8", errors="replace")
        skipped = [
            ln for ln in log_text.splitlines() if "resume:" in ln and "already written" in ln
        ]
        d = rel_diff(rf_arrays(rdir / "rf.h5"), cpu_rf)
        rep.numbers["resume_vs_uninterrupted"] = d
        detail = f"killed after {seen} frame(s) ({st.stdout.splitlines()[0].split(': ')[-1]}); {d:.2e} x max"
        if d > TOL_SAME:
            return FAIL, detail, None
        if list(rdir.glob("*.corrupt")):
            return (
                WARN,
                detail + "; the kill tore a part file (quarantined): rerun the script",
                None,
            )
        n_skipped = int(re.search(r"resume: (\d+) frame", skipped[-1]).group(1)) if skipped else 0
        if n_skipped < max(1, seen - 1):
            return FAIL, detail + f"; only {n_skipped} finished frame(s) skipped", None
        return PASS, detail + "; " + skipped[-1].split("] ")[-1], True

    timed(rep, "interrupt + resume", resume)

    def merge_cmd():
        mdir = work / "run_merge"
        r = do_run("keepparts", ["--workers", args.workers, "--keep-parts"], mdir)
        if r.returncode:
            return FAIL, f"exit {r.returncode}: {r.stderr.strip()[-300:]}", None
        parts = sorted(p.name for p in mdir.glob("rf_*.h5"))
        if not parts:
            return FAIL, "no part files kept", None
        (mdir / "rf.h5").unlink()
        m = cli(["merge", mdir], logs / "merge.log")
        if m.returncode:
            return FAIL, f"merge exit {m.returncode}: {m.stderr.strip()[-300:]}", None
        d = rel_diff(rf_arrays(mdir / "rf.h5"), cpu_rf)
        rep.numbers["merge_vs_1"] = d
        return (
            (PASS if d <= TOL_SAME else FAIL),
            f"{len(parts)} part(s) -> rf.h5, {d:.2e} x max",
            True,
        )

    timed(rep, "merge", merge_cmd)

    # ---------------------------------------------------------------- GPU
    devs = [g for g in env["gpus"] if "index" in g]
    want = args.gpu
    if want == "off" or (want == "auto" and not devs):
        why = "--gpu off" if want == "off" else "no CuPy/CUDA device"
        rep.add("run on GPU", SKIP, 0.0, why)
    elif not devs:
        rep.add("run on GPU", FAIL, 0.0, f"--gpu on, but CuPy sees no CUDA device: {env['gpus']}")
    elif not env.get("kwave_cuda_binary_runs"):
        rep.add(
            "run on GPU",
            FAIL,
            0.0,
            f"CUDA k-Wave binary does not start: {env.get('kwave_cuda_binary_probe')} "
            "(Linux: `sh tools/kwave_binaries/setup_linux.sh`; needs driver >= 580)",
        )
    else:
        cpu_exact: dict[int, Any] = {}

        def run_cpu_exact():
            # the GPU receives with exact distances (D-31): compare with the CPU doing the same
            cdir = work / "run_cpu_exact"
            r = do_run("cpu_exact", ["--workers", 1, "--exact-receive"], cdir)
            if r.returncode:
                return FAIL, f"exit {r.returncode}: {r.stderr.strip()[-300:]}", None
            cpu_exact.update(rf_arrays(cdir / "rf.h5"))
            d = rel_diff(cpu_exact, cpu_rf)
            rep.numbers["cpu_exact_vs_gridded"] = d
            return PASS, f"exact vs gridded receive on the CPU: {d:.2e} x max (info)", True

        def run_gpu(idx: str, label: str):
            gdir = work / f"run_gpu_{label}"
            r = do_run(
                f"gpu_{label}",
                ["--workers", len(idx.split(",")), "--devices", idx],
                gdir,
                settings=work / "case_gpu.toml",
            )
            if r.returncode:
                return FAIL, f"exit {r.returncode}: {r.stderr.strip()[-300:]}", None
            d = rel_diff(rf_arrays(gdir / "rf.h5"), cpu_exact)
            t = json.loads((gdir / "timing.json").read_text())["runs"][-1]
            rep.numbers[f"gpu_{label}_vs_cpu"] = d
            rep.numbers[f"gpu_{label}_timing_s"] = {
                k: t.get(k) for k in ("shared_s", "jobs_s", "total_s")
            }
            ratio = rep.numbers["w1_timing_s"]["jobs_s"] / max(t["jobs_s"], 1e-9)
            if d == 0.0:  # cuFFT vs FFTW, CUDA vs OMP binary: identical means the GPU was not used
                return (
                    FAIL,
                    f"devices {idx}: identical to the CPU run, the GPU path did not run",
                    None,
                )
            return (
                (PASS if d <= TOL_GPU else FAIL),
                (
                    f"devices {idx}: {d:.2e} x max vs CPU exact (limit {TOL_GPU:g}); frames {t['jobs_s']:.1f} s"
                    f" (CPU/GPU {ratio:.1f}x, tiny case: not representative)"
                ),
                True,
            )

        timed(rep, "run on CPU, exact receive", run_cpu_exact)
        if not cpu_exact:
            return rep
        timed(rep, "run on GPU 0", lambda: run_gpu("0", "0"))
        if len(devs) > 1:
            all_idx = ",".join(str(g["index"]) for g in devs)
            timed(rep, f"run on GPUs {all_idx}", lambda: run_gpu(all_idx, "all"))

    # ---------------------------------------------------------------- reference update
    if args.update_reference and rep.ok:
        pos = np.asarray(__import__("pyproteus.io", fromlist=["x"]).read_ground_truth(gt).positions)
        arrays = {"positions": pos}
        arrays.update({f"rf_{n}": cpu_rf[n][0] for n in cpu_rf})
        arrays["meta"] = np.array(
            json.dumps(
                {
                    "generated": dt.date.today().isoformat(),
                    "platform": env["platform"],
                    "pyproteus": env.get("pyproteus"),
                    "k-wave-python": env.get("k-wave-python"),
                    "n_frames": N_FRAMES,
                }
            )
        )
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(REFERENCE, **arrays)
        rep.add("update reference", PASS, 0.0, f"wrote {REFERENCE}")
    return rep


def write_report(rep: Report) -> None:
    env = rep.numbers["environment"]
    rep.numbers["finished_utc"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    rep.numbers["ok"] = rep.ok
    (rep.out / "validation_report.json").write_text(
        json.dumps(
            {"environment": env, "steps": rep.steps, "numbers": rep.numbers}, indent=1, default=str
        ),
        encoding="utf-8",
    )
    lines = [
        f"# pyproteus validation: {env['host']}",
        "",
        f"**{'PASS' if rep.ok else 'FAIL'}** at {rep.numbers['finished_utc']}",
        "",
        "| Item | Value |",
        "|---|---|",
    ]
    for k in (
        "platform",
        "machine",
        "python",
        "cpu_count",
        "ram_gb",
        "conda_env",
        "pyproteus",
        "numpy",
        "scipy",
        "h5py",
        "k-wave-python",
        "meshio",
        "cupy-cuda12x",
        "cupy-cuda11x",
        "kwave_binary",
        "kwave_binary_probe",
        "kwave_binary_error",
        "kwave_cuda_binary",
        "kwave_cuda_binary_probe",
    ):
        if env.get(k) is not None:
            lines.append(f"| {k} | {env[k]} |")
    for g in env["gpus"]:
        lines.append(f"| GPU | {g} |")
    lines += ["", "| Step | Status | Time [s] | Detail |", "|---|---|---|---|"]
    lines += [
        f"| {s['step']} | {s['status']} | {s['seconds']} | {s['detail']} |" for s in rep.steps
    ]
    (rep.out / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--out",
        default=f"pyproteus_validation_{socket.gethostname()}",
        help="report and work folder (replaced if it exists)",
    )
    ap.add_argument("--workers", type=int, default=2, help="processes of the multi-worker run")
    ap.add_argument("--gpu", choices=["auto", "on", "off"], default="auto")
    ap.add_argument(
        "--update-reference", action="store_true", help="developers: rewrite the reference"
    )
    args = ap.parse_args()
    try:
        rep = run_validation(args)
    except KeyboardInterrupt:
        print("interrupted")
        return 130
    write_report(rep)
    print(f"\nreport: {rep.out / 'validation_report.md'}  ({'PASS' if rep.ok else 'FAIL'})")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
