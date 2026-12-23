"""Typer app of the ``pyproteus`` command (see :mod:`pyproteus.cli`)."""

# ruff: noqa: E501

from __future__ import annotations

import functools
import math
import os
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer

from pyproteus import __version__

__all__ = ["app", "main"]

F = TypeVar("F", bound=Callable[..., Any])

app = typer.Typer(
    name="pyproteus",
    help="PROTEUS contrast-enhanced ultrasound simulator: settings, ground truth, RF simulation.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)
settings_app = typer.Typer(help="Create, show and check settings files.", no_args_is_help=True)
app.add_typer(settings_app, name="settings")

_SETTINGS_ARG = Annotated[Path, typer.Argument(help="Settings file (.toml or .json).")]
_GEOMETRIES = Annotated[
    Path | None,
    typer.Option(
        "--geometries-path",
        envvar="PYPROTEUS_GEOMETRIES_PATH",
        help="Folder holding the vessel geometries (STL, vtu.mat, inlet.mat).",
    ),
]

_EXPECTED = (
    ValueError, KeyError, OSError, ImportError, RuntimeError, NotImplementedError, TypeError,
    AttributeError,
)  # fmt: skip


class CliError(Exception):
    """An error to report as ``error: message`` (exit code 1) without a traceback."""


def fail(message: str, code: int = 1) -> typer.Exit:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code)


def info(message: str) -> None:
    typer.echo(message, err=True)


def handled(fn: F) -> F:
    """Turn expected errors into ``error: ...`` (set ``PYPROTEUS_DEBUG=1`` for the traceback)."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (typer.Exit, typer.Abort):
            raise
        except (CliError, *_EXPECTED) as exc:
            if os.environ.get("PYPROTEUS_DEBUG"):
                traceback.print_exc()
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            raise fail(
                f"{type(exc).__name__}: {msg}" if not isinstance(exc, CliError) else str(exc)
            ) from exc

    return wrapper  # type: ignore[return-value]


def _version(value: bool) -> None:
    if value:
        typer.echo(f"pyproteus {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """PROTEUS contrast-enhanced ultrasound simulator."""


# ------------------------------------------------------------------ helpers


def load_any(path: Path) -> Any:
    """Settings from ``.toml`` or ``.json`` (``.mat`` → hint to ``import-matlab``)."""
    from pyproteus.config import load_settings_json, load_settings_toml

    if not path.is_file():
        raise CliError(f"settings file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".toml":
        return load_settings_toml(path)
    if ext == ".json":
        return load_settings_json(path)
    if ext == ".mat":
        raise CliError(
            f"{path.name} is a MATLAB settings file: convert it first with "
            f"`pyproteus import-matlab {path} --out <dir>`"
        )
    raise CliError(f"unknown settings format {ext!r} (use .toml or .json)")


def resolved(settings: Any, geometries_path: Path | None = None) -> Any:
    from pyproteus.estimate import resolve_settings

    s = resolve_settings(settings)
    if geometries_path is not None:
        s = s.model_copy(deep=True)
        s.Geometry.GeometriesPath = str(geometries_path)
    return s


def _scalar(v: Any) -> float:
    import numpy as np

    return float(np.asarray(v, dtype=float).reshape(-1)[0])


def _check_overwrite(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise CliError(f"{path} exists (use --force to overwrite)")


def _devices(value: str | None) -> list[int] | None:
    if value is None or not value.strip():
        return None
    try:
        return [int(x) for x in value.split(",") if x.strip() != ""]
    except ValueError:
        raise CliError(
            f"--devices must be comma-separated integers like 0,1, got {value!r}"
        ) from None


_COMPAT = Annotated[
    str | None,
    typer.Option(
        "--compat",
        help='"matlab" (MATLAB PROTEUS parity, the 1.0 default) or "native" (Python fixes and '
        "faster paths, D-41). Default: the settings' compat, else matlab.",
    ),
]


def _check_compat_option(value: str | None) -> str | None:
    from pyproteus.config.compat import COMPAT_VALUES

    if value is not None and value not in COMPAT_VALUES:
        raise CliError(f"--compat must be one of {', '.join(COMPAT_VALUES)}, got {value!r}")
    return value


# ----------------------------------------------------------------- settings


@settings_app.command("new")
@handled
def settings_new(
    path: Annotated[Path, typer.Argument(help="File to write.")] = Path("settings.toml"),
    geometry: Annotated[
        str, typer.Option(help="Vessel geometry folder name (e.g. renal_tree, ...).")
    ] = "renal_tree",
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write the default settings (MainGUI defaults) as a commented TOML file."""
    from pyproteus.config import default_settings
    from pyproteus.config.toml_io import save_editable_toml

    _check_overwrite(path, force)
    s = default_settings(geometry)
    s.compat = "matlab"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_editable_toml(s, path)
    info(f"wrote {path}")


@settings_app.command("refresh")
@handled
def settings_refresh(
    path: _SETTINGS_ARG,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="File to write (default: PATH, old one kept as .bak)."),
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite --out or the .bak.")] = False,
) -> None:
    """Recompute what follows from the edited values (pulse signals, tables, probe values, ...).

    Use it when a command says the settings contradict each other. Your own data is kept
    (Custom types, loaded delays); comments you added to the file are not.
    """
    from pyproteus.config import refresh_settings
    from pyproteus.config.toml_io import save_editable_toml

    s = refresh_settings(load_any(path))
    target = out if out is not None else path
    if target.suffix.lower() != ".toml":
        raise CliError("settings refresh writes TOML: pass --out FILE.toml")
    if out is not None:
        _check_overwrite(target, force)
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        backup = path.with_name(path.name + ".bak")
        _check_overwrite(backup, force)
        backup.write_bytes(path.read_bytes())
        info(f"previous file kept as {backup}")
    save_editable_toml(s, target)
    info(f"wrote {target}")


@settings_app.command("show")
@handled
def settings_show(
    path: _SETTINGS_ARG,
    group: Annotated[str | None, typer.Option(help="Only this group, e.g. Transducer.")] = None,
    format: Annotated[str, typer.Option("--format", help="toml or json.")] = "toml",
    derived: Annotated[
        bool, typer.Option("--derived", help="Fill in the derived fields first.")
    ] = False,
) -> None:
    """Print a settings file (optionally one group, optionally with the derived fields)."""
    from pyproteus.config import Settings, settings_to_json
    from pyproteus.config.toml_io import settings_to_toml

    if format not in ("toml", "json"):
        raise CliError("--format must be toml or json")
    s = load_any(path)
    if derived:
        s = resolved(s)
    if group is not None:
        if group not in Settings.GROUPS:
            raise CliError(f"unknown group {group!r}; groups: {', '.join(Settings.GROUPS)}")
        s = Settings(**{group: getattr(s, group)})
    typer.echo(settings_to_toml(s) if format == "toml" else settings_to_json(s), nl=False)


@settings_app.command("validate")
@handled
def settings_validate(
    path: _SETTINGS_ARG,
    geometries_path: _GEOMETRIES = None,
) -> None:
    """Check that a settings file is complete and builds a runnable configuration."""
    from pyproteus.acoustic.grid import define_grid
    from pyproteus.acoustic.setup import setup_run
    from pyproteus.config import Settings
    from pyproteus.config.compat import compat_mode

    s = load_any(path)
    missing = [g for g in Settings.GROUPS if getattr(s, g) is None]
    if missing:
        raise CliError(f"missing settings groups: {', '.join(missing)}")
    s = resolved(s, geometries_path)
    setup = setup_run(s, "", "", resolve_binary=False, check_ground_truth=False)
    with compat_mode(s.compat):
        grid = define_grid(s.SimulationParameters, s.Geometry)
    info(
        f"{path}: OK — grid {grid.shape} + PML {tuple(grid.full_size)}, dt = {grid.dt:.3g} s, "
        f"{len(setup.sequence)} pulse(s) per frame, frames {setup.frames()[0]}..{setup.frames()[-1]}, "
        f"solver {s.SimulationParameters.Solver}"
    )


# ---------------------------------------------------------------------- run


@app.command()
@handled
def run(
    settings: _SETTINGS_ARG,
    ground_truth: Annotated[
        Path | None,
        typer.Option(
            "--ground-truth", help="Ground-truth HDF5 (default: <run dir>/ground_truth.h5)."
        ),
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Run folder (default: ./<settings name>_run).")
    ] = None,
    mode: Annotated[str, typer.Option(help="rf or pressure-field.")] = "rf",
    workers: Annotated[int, typer.Option(min=1, help="Parallel worker processes.")] = 1,
    devices: Annotated[
        str | None, typer.Option(help="GPU indices, one worker each, e.g. 0,1 (default: CPU).")
    ] = None,
    no_resume: Annotated[
        bool,
        typer.Option("--no-resume", help="Recompute finished frames instead of skipping them."),
    ] = False,
    seed: Annotated[int, typer.Option(help="Random seed of the acoustic medium.")] = 0,
    keep_parts: Annotated[
        bool, typer.Option("--keep-parts", help="Keep the per-process rf_<a>-<b>.h5 after merging.")
    ] = False,
    gridded_receive: Annotated[
        bool | None,
        typer.Option(
            "--gridded-receive/--exact-receive",
            help="Round the receive distances to the time grid (default: on the CPU, off on "
            "the GPU and under --compat native, D-31). --exact-receive on the CPU gives the "
            "GPU's result.",
        ),
    ] = None,
    geometries_path: _GEOMETRIES = None,
    compat: _COMPAT = None,
) -> None:
    """Simulate the RF data (or the pressure field) of a settings file into a run folder.

    A run folder holds settings.toml, ground_truth.h5, the RF (rf.h5), run.log and timing.json.
    Frames already in it are skipped on a restart; settings that differ from the stored run are
    refused (use --no-resume or a new --out).
    """
    from pyproteus import jobs

    if mode not in ("rf", "pressure-field"):
        raise CliError("--mode must be rf or pressure-field")
    s = resolved(load_any(settings))
    run_dir = out if out is not None else Path(f"{settings.stem}_run")
    dev = _devices(devices)
    if dev is not None and any(d < 0 for d in dev):
        raise CliError("--devices must be non-negative GPU indices")
    if dev is not None and str(s.SimulationParameters.Solver) != "3DG":
        raise CliError(
            '--devices needs the GPU solver: set SimulationParameters.Solver = "3DG" '
            f"(the settings have {str(s.SimulationParameters.Solver)!r}, which runs on the CPU)"
        )
    if mode == "rf":
        gt = ground_truth if ground_truth is not None else run_dir / "ground_truth.h5"
        if not gt.exists():
            raise CliError(
                f"no ground truth at {gt}: pass --ground-truth FILE.h5 (make one with "
                "`pyproteus streamlines` or `pyproteus import-matlab`)"
            )
    info(f"run folder: {run_dir}")
    t0 = time.perf_counter()
    result = jobs.run(
        s,
        run_dir,
        ground_truth=ground_truth if mode == "rf" else None,
        mode=mode.replace("-", "_"),
        workers=workers,
        devices=dev,
        resume=not no_resume,
        seed=seed,
        keep_parts=keep_parts,
        gridded_receive=gridded_receive,
        geometries_path=geometries_path,
        compat=_check_compat_option(compat),
        verbose=True,
    )
    info(
        f"{len(result.completed)} job(s) computed, {len(result.skipped)} already done, "
        f"{time.perf_counter() - t0:.1f} s"
    )
    out_file = result.pressure_maps if mode == "pressure-field" else result.output
    if out_file is None:
        raise CliError(
            f"not finished: {len(result.jobs) - len(result.completed) - len(result.skipped)} job(s) left"
        )
    typer.echo(str(out_file))


@app.command()
@handled
def status(
    run_dir: Annotated[Path, typer.Argument(help="Run folder.")],
) -> None:
    """Show which frames of a run folder are finished."""
    from pyproteus.jobs import RunFolder, plan

    rd = RunFolder(run_dir)
    if not run_dir.is_dir() or not (rd.settings.is_file() or rd.settings_json.is_file()):
        raise CliError(f"{run_dir} is not a run folder (no settings.toml)")
    jobs_ = plan(rd.read_settings())
    done = rd.completed_frames()
    todo = [j.frame for j in jobs_ if j.frame not in done]
    typer.echo(f"{run_dir}: {len(jobs_) - len(todo)}/{len(jobs_)} frame(s) finished")
    typer.echo(f"RF: {', '.join(p.name for p in rd.rf_files()) or 'none yet'}")
    if todo:
        typer.echo(f"to do: frames {todo[0]}..{todo[-1]} ({len(todo)}); `pyproteus run` resumes")


@app.command()
@handled
def merge(
    run_dir: Annotated[Path, typer.Argument(help="Run folder.")],
    keep_parts: Annotated[bool, typer.Option("--keep-parts", help="Keep the part files.")] = False,
) -> None:
    """Merge the per-process rf_<a>-<b>.h5 files of a run folder into rf.h5."""
    from pyproteus.jobs import merge as merge_run

    typer.echo(str(merge_run(run_dir, keep_parts=keep_parts)))


# -------------------------------------------------------------- streamlines


@app.command()
@handled
def streamlines(
    settings: _SETTINGS_ARG,
    out: Annotated[Path, typer.Option("--out", help="Ground-truth HDF5 to write.")] = Path(
        "ground_truth.h5"
    ),
    geometries_path: _GEOMETRIES = None,
    flow: Annotated[
        list[Path] | None,
        typer.Option(
            "--flow",
            help="General flow: a mesh/solution file or folder (VTU, XDMF, Gmsh, OpenFOAM, ...); "
            "repeat for a time series. Default: the PROTEUS geometry of the settings.",
        ),
    ] = None,
    seed: Annotated[int | None, typer.Option(help="Random seed (recorded in the file).")] = None,
    integrator: Annotated[
        str | None,
        typer.Option(help="PROTEUS geometry: ode23, ode23_batch, cell_crossing, rk4_cfl."),
    ] = None,
    velocity: Annotated[str | None, typer.Option(help="Flow: velocity field name.")] = None,
    pressure: Annotated[str | None, typer.Option(help="Flow: pressure field name.")] = None,
    length_scale: Annotated[
        float | None, typer.Option(help="Flow: length unit of the file in metres (cm: 0.01).")
    ] = None,
    periodic: Annotated[bool, typer.Option(help="Flow: the time series repeats.")] = False,
    period: Annotated[float | None, typer.Option(help="Flow: period [s].")] = None,
    inlets: Annotated[str | None, typer.Option(help="Flow: inlet tags, comma separated.")] = None,
    outlets: Annotated[str | None, typer.Option(help="Flow: outlet tags, comma separated.")] = None,
    walls: Annotated[str | None, typer.Option(help="Flow: wall tags, comma separated.")] = None,
    warmup: Annotated[float, typer.Option(help="Flow: seconds of tracking before frame 1.")] = 0.0,
    compat: _COMPAT = None,
) -> None:
    """Track the bubbles through the flow and write the ground truth (HDF5)."""
    import numpy as np

    from pyproteus.config.compat import compat_mode
    from pyproteus.io import write_ground_truth

    s = resolved(load_any(settings), geometries_path)
    if compat is not None:
        s.compat = _check_compat_option(compat)
    mb, acq = s.Microbubble, s.Acquisition
    dist = mb.Distribution
    size_distribution = (
        np.asarray(dist.Probabilities, dtype=float).ravel(),
        np.asarray(dist.Radii, dtype=float).ravel(),
    )
    common = dict(
        n_pulses=int(_scalar(acq.NumberOfPulses)),
        n_frames=int(_scalar(acq.NumberOfFrames)),
        frame_rate=_scalar(acq.FrameRate),
        time_between_pulses=_scalar(acq.TimeBetweenPulses),
        size_distribution=size_distribution,
    )
    n_bubbles = int(_scalar(mb.Number))
    last = [-1]

    def progress(done: int, total: int) -> None:
        pct = int(100 * done / max(total, 1))
        if pct // 10 != last[0] // 10 or done == total:
            info(f"  tracking: {done}/{total} ({pct}%)")
        last[0] = pct

    t0 = time.perf_counter()
    if flow:
        from pyproteus.flow import Placement, generate_trajectories, load_flow

        # The ground truth stays in the vessel frame (metres), as PROTEUS streamlines:
        # main_RF places it like the STL (BoundingBox.Center, Rotation, Center), so only
        # the unit is applied here (B-330).
        placement = Placement(length_scale=_scalar(s.Geometry.STLunit or 1.0))
        if length_scale is not None:
            from dataclasses import replace

            placement = replace(placement, length_scale=length_scale)

        def split(v: str | None) -> list[str] | None:
            return None if v is None else [x.strip() for x in v.split(",") if x.strip()]

        info(f"loading flow: {', '.join(map(str, flow))}")
        model = load_flow(
            flow[0] if len(flow) == 1 else list(flow),
            placement=placement,
            velocity=velocity,
            pressure=pressure,
            periodic=periodic,
            period=period,
            inlets=split(inlets),
            outlets=split(outlets),
            walls=split(walls),
        )
        gt = generate_trajectories(
            model, n_bubbles=n_bubbles, warmup=warmup, rng=seed, progress=progress, **common
        )
    else:
        from pyproteus.flow import generate_streamlines_from_folder

        if geometries_path is None:
            raise CliError(
                "no geometry: pass --geometries-path FOLDER (or set PYPROTEUS_GEOMETRIES_PATH), "
                "or --flow FILE for a general flow"
            )
        folder = Path(geometries_path) / str(s.Geometry.Folder)
        if not folder.is_dir():
            raise CliError(f"geometry folder not found: {folder}")
        kw: dict[str, Any] = {}
        if integrator is not None:
            kw["integrator"] = integrator
        info(f"PROTEUS geometry: {folder}")
        with compat_mode(s.compat):  # grid velocity: nearest voxel or trilinear (B-313)
            gt = generate_streamlines_from_folder(
                folder, n_bubbles=n_bubbles, rng=seed, progress=progress, **common, **kw
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    write_ground_truth(out, gt)
    info(
        f"{gt.n_bubbles} bubbles × {gt.n_frames} frames × {gt.n_pulses} pulse(s) in "
        f"{time.perf_counter() - t0:.1f} s"
    )
    typer.echo(str(out))


# ----------------------------------------------------------------- estimate


@app.command()
@handled
def estimate(
    settings: _SETTINGS_ARG,
    ground_truth: Annotated[
        Path | None,
        typer.Option("--ground-truth", help="Exact bubble count and sensor voxels from this file."),
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Workers to size the totals for.")] = 1,
    time_run: Annotated[
        bool, typer.Option("--time/--no-time", help="Calibrate the time with a short run.")
    ] = True,
    device: Annotated[
        int | None,
        typer.Option(
            "--device",
            min=0,
            help="GPU to calibrate on (default: the settings' device, usually 0); "
            "pick one with enough free memory on a shared node. GPU solver (3DG) only.",
        ),
    ] = None,
    geometries_path: _GEOMETRIES = None,
    compat: _COMPAT = None,
) -> None:
    """Memory per worker (exact) and run time (from a short calibration run on this machine)."""
    from pyproteus.estimate import calibrate_time, estimate_memory, format_bytes

    s = resolved(load_any(settings), geometries_path)
    if compat is not None:
        s.compat = _check_compat_option(compat)
    est = estimate_memory(s, ground_truth=ground_truth)
    q = est.quantities
    typer.echo(
        f"grid {q['core_grid']} + PML = {q['full_grid']} ({q['grid_points_full']:,} points), "
        f"dt = {q['dt']:.3g} s, k-Wave steps {q['steps_kwave']:,}"
    )
    typer.echo(
        f"{q['frames']} frame(s) × {q['pulses_per_frame']} pulse(s), {q['bubbles_per_pulse']} bubbles ({q['basis']}), "
        f"{'hybrid' if q['hybrid'] else 'full'} simulation, solver device {q['device']}"
    )
    typer.echo("")
    typer.echo(f"{'memory (per worker)':<46}{'where':<6}{'size':>12}")
    for it in est.items:
        typer.echo(f"  {it.name:<44}{it.where:<6}{format_bytes(it.nbytes):>12}")
    typer.echo(f"  {'total host RAM':<44}{'cpu':<6}{format_bytes(est.cpu_bytes):>12}")
    if est.gpu_bytes:
        typer.echo(f"  {'total device memory':<44}{'gpu':<6}{format_bytes(est.gpu_bytes):>12}")
    typer.echo(f"  {'temporary files':<44}{'disk':<6}{format_bytes(est.disk_bytes):>12}")
    if workers > 1:
        typer.echo(
            f"  × {workers} workers: {format_bytes(workers * est.cpu_bytes)} RAM"
            + (f", {format_bytes(est.gpu_bytes)} per GPU" if est.gpu_bytes else "")
        )
    ram = _physical_memory()
    if ram:
        typer.echo(
            f"\nthis machine: {format_bytes(ram)} RAM → up to {est.max_workers(ram_bytes=ram)} "
            "worker(s) by memory"
        )
    if time_run:
        typer.echo("\ncalibrating time ...")
        est.time = calibrate_time(
            s, est, progress=info, ground_truth=ground_truth, device_number=device
        )
        t = est.time
        scaled = ""  # worker scaling is measured, not assumed: tools/bench/scaling.py
        typer.echo(
            f"k-Wave {t.kwave_seconds_per_step * 1e3:.1f} ms/step → {_hms(t.kwave_seconds)}"
            f"; bubble stage {_hms(t.bubble_seconds)}; "
            f"{'total' if q['hybrid'] else 'LOWER BOUND (first runs only)'} {_hms(t.total_seconds)} on 1 worker{scaled}"
        )
        if q["hybrid"] and q["frames"] > 1:
            from pyproteus.estimate import worker_speedup

            for w in (2, 4):
                if w <= q["frames"]:
                    total = t.kwave_seconds + t.bubble_seconds / worker_speedup(q["frames"], w)
                    typer.echo(
                        f"  with {w} workers: ~{_hms(total)} (frame jobs ×{worker_speedup(q['frames'], w):.1f})"
                    )
        for n in t.notes:
            typer.echo(f"note: {n}")


def _physical_memory() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def _hms(seconds: float) -> str:
    s = math.ceil(seconds)
    if s < 90:
        return f"{seconds:.1f} s"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {sec:02d} s"


# ------------------------------------------------------------------- sweep


@app.command()
@handled
def sweep(
    spec: Annotated[
        Path, typer.Argument(help="Sweep spec (.toml), see docs/dev/dataset-sweep.md.")
    ],
    out: Annotated[
        Path | None, typer.Option("--out", help="Dataset folder (default: ./<spec name>_dataset).")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the sample count and cost estimate only.")
    ] = False,
    calibrate: Annotated[
        bool,
        typer.Option(
            "--calibrate", help="Dry run: add a time estimate from a short calibration run."
        ),
    ] = False,
    workers: Annotated[
        int | None,
        typer.Option(min=1, help="Worker processes per point (default: the spec's [run])."),
    ] = None,
    devices: Annotated[
        str | None,
        typer.Option(help="GPU indices, one worker each, e.g. 0,1 (default: the spec's)."),
    ] = None,
    points: Annotated[
        str | None,
        typer.Option(help="Only these settings points: 'a:b' (b excluded) or '0,3,5'."),
    ] = None,
    fail_fast: Annotated[
        bool, typer.Option("--fail-fast", help="Stop at the first failed point.")
    ] = False,
) -> None:
    """Simulate a dataset: grid / random sampling over settings fields, one run folder per point.

    Each settings point is a run folder whose frames are its samples (they share the k-Wave
    transmit run). Restarting resumes: finished points are skipped, unfinished frames recomputed.
    """
    from pyproteus.dataset import describe_sweep, load_spec, read_manifest, run_sweep
    from pyproteus.estimate import format_bytes

    if not spec.is_file():
        raise CliError(f"spec file not found: {spec}")
    sp = load_spec(spec)
    if dry_run:
        d = describe_sweep(sp, calibrate=calibrate, progress=info)
        typer.echo(
            f"{d['points']} settings point(s) × {d['realizations']} realisation(s) = "
            f"{d['samples']} sample(s), {d['frames']} frame(s) ({d['frames_per_sample']} per sample)"
        )
        if "cost_error" in d:
            typer.echo(f"cost estimate unavailable: {d['cost_error']}")
            return
        typer.echo(
            f"k-Wave transmit runs: {d['transmit_runs']} (without reuse: "
            f"{d['transmit_runs_without_reuse']}); k-Wave work {d['kwave_work']:.3g} point-steps "
            f"({d['cost_basis']}, extrapolated)"
        )
        mem = f"memory per worker: up to {format_bytes(d['max_cpu_bytes'])} RAM"
        if d["max_gpu_bytes"]:
            mem += f", {format_bytes(d['max_gpu_bytes'])} GPU"
        typer.echo(mem + f", {format_bytes(d['max_disk_bytes'])} temporary disk")
        if "seconds_one_worker" in d:
            typer.echo(
                f"time on 1 worker (rough: point 0 calibrated, scaled by work): {_hms(d['seconds_one_worker'])}"
            )
        return
    out_dir = out if out is not None else Path(f"{spec.stem}_dataset")
    sel: list[int] | None = None
    if points:
        if ":" in points:
            a, b = points.split(":", 1)
            sel = list(range(int(a or 0), int(b) if b else sp.n_points))
        else:
            sel = [int(x) for x in points.split(",") if x.strip()]
    info(f"dataset folder: {out_dir}")
    res = run_sweep(
        spec,
        out_dir,
        points=sel,
        fail_fast=fail_fast,
        progress=info,
        workers=workers,
        devices=_devices(devices),
    )
    counts = read_manifest(out_dir).counts
    info(
        f"{len(res.done)} sample(s) computed, {len(res.skipped)} already done, "
        f"{len(res.failed)} failed; dataset: {counts}"
    )
    if res.failed:
        raise CliError(f"{len(res.failed)} sample(s) failed (errors in {out_dir}/status.jsonl)")
    typer.echo(str(out_dir))


@app.command("sweep-status")
@handled
def sweep_status(
    out: Annotated[Path, typer.Argument(help="Dataset folder written by `pyproteus sweep`.")],
) -> None:
    """Show how many samples of a dataset are done, running, failed or still planned."""
    from pyproteus.dataset import read_manifest

    man = read_manifest(out)
    counts = man.counts
    typer.echo(f"{out}: {man.header.get('n_samples', len(man.samples))} sample(s): {counts}")
    for s in man.by_status("failed")[:10]:
        typer.echo(f"  sample {s['index']} ({s['group']}): {s.get('error', '')}")


# ------------------------------------------------------------ import-matlab


@app.command("import-matlab")
@handled
def import_matlab(
    settings: Annotated[Path, typer.Argument(help="MATLAB settings file (.mat).")],
    ground_truth: Annotated[
        Path | None,
        typer.Option(
            "--ground-truth",
            help="MATLAB ground-truth folder (FlowSimulationParameters.mat, Frame_<m>.mat).",
        ),
    ] = None,
    out: Annotated[Path, typer.Option("--out", help="Folder to write into.")] = Path("."),
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing files.")] = False,
) -> None:
    """Convert MATLAB PROTEUS files: settings .mat → settings.toml, Frame_N.mat → ground_truth.h5."""
    from pyproteus.config import load_settings_mat
    from pyproteus.config.toml_io import default_comments, save_settings_toml
    from pyproteus.io import write_ground_truth

    from .matlab_import import import_ground_truth_folder

    if not settings.is_file():
        raise CliError(f"settings file not found: {settings}")
    toml_path, h5_path = out / "settings.toml", out / "ground_truth.h5"
    _check_overwrite(toml_path, force)
    if ground_truth is not None:
        _check_overwrite(h5_path, force)
    s = load_settings_mat(settings)
    gt = import_ground_truth_folder(ground_truth) if ground_truth is not None else None
    out.mkdir(parents=True, exist_ok=True)  # nothing is written before everything is read
    save_settings_toml(
        s, toml_path, default_comments(), header=f"# imported from {settings.name}\n"
    )
    info(f"wrote {toml_path}")
    if gt is not None:
        write_ground_truth(h5_path, gt)
        info(
            f"wrote {h5_path} ({gt.n_bubbles} bubbles × {gt.n_frames} frames × {gt.n_pulses} pulses)"
        )


def main() -> None:
    """Console-script entry point."""
    app(prog_name="pyproteus")


if __name__ == "__main__":  # pragma: no cover
    main()
