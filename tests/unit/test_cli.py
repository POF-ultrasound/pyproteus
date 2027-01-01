"""``pyproteus`` command line (Typer ``CliRunner``)."""

from __future__ import annotations

import json
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io

pytest.importorskip("kwave")
typer_testing = pytest.importorskip("typer.testing")

from pyproteus.cli import app  # noqa: E402
from pyproteus.config import (  # noqa: E402
    load_settings_json,
    load_settings_toml,
    refresh_settings,
    save_settings_toml,
)
from pyproteus.io import read_ground_truth  # noqa: E402
from tests.unit.test_simulators import _write_ground_truth  # noqa: E402

TINY = Path(__file__).parent / "data" / "main_rf_tiny.json"
runner = typer_testing.CliRunner()


def invoke(*args: object, ok: bool = True):
    res = runner.invoke(app, [str(a) for a in args])
    if ok:
        assert res.exit_code == 0, res.output
    return res


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Tiny settings (TOML), a MATLAB ground-truth folder and its HDF5 import."""
    root = tmp_path_factory.mktemp("cli")
    s = load_settings_json(TINY)
    toml = root / "tiny.toml"
    save_settings_toml(s, toml)
    folder = root / "matlab_gt"
    n_frames, n_mb = int(s.Acquisition.NumberOfFrames), int(s.Microbubble.Number)
    _write_ground_truth(folder, s, n_frames, n_mb)
    h5 = root / "imported" / "ground_truth.h5"
    mat = root / "tiny.mat"
    scipy.io.savemat(mat, s.to_tree())
    invoke("import-matlab", mat, "--ground-truth", folder, "--out", h5.parent)
    return types.SimpleNamespace(root=root, settings=s, toml=toml, folder=folder, h5=h5, mat=mat)


# ------------------------------------------------------------------- basics


@pytest.mark.parametrize(
    "cmd",
    [
        [],
        ["run"],
        ["streamlines"],
        ["estimate"],
        ["import-matlab"],
        ["settings"],
        ["settings", "new"],
        ["settings", "show"],
        ["settings", "validate"],
        ["status"],
        ["merge"],
    ],
)
def test_help_everywhere(cmd) -> None:
    out = invoke(*cmd, "--help").output
    assert "Usage: pyproteus" in out and "--help" in out


def test_version() -> None:
    assert invoke("--version").output.startswith("pyproteus ")


def test_no_args_shows_help() -> None:
    res = runner.invoke(app, [])
    assert "Commands" in res.output


# ------------------------------------------------------------------ settings


def test_settings_new_show_validate(tmp_path: Path) -> None:
    f = tmp_path / "s.toml"
    invoke("settings", "new", f)
    text = f.read_text()
    assert "# Courant number" in text and "[Transducer]" in text
    res = invoke("settings", "new", f, ok=False)  # no silent overwrite
    assert res.exit_code == 1 and "--force" in res.output
    invoke("settings", "new", f, "--force")

    out = invoke("settings", "show", f, "--group", "Acquisition").output
    assert "[Acquisition]" in out and "[Transducer]" not in out
    assert '"Transducer"' in invoke("settings", "show", f, "--format", "json").output
    derived = invoke("settings", "show", f, "--derived", "--group", "SimulationParameters").output
    assert "GridSize" in derived
    assert "GridSize" not in invoke("settings", "show", f, "--group", "SimulationParameters").output
    assert "unknown group" in invoke("settings", "show", f, "--group", "Nope", ok=False).output

    res = invoke("settings", "validate", f)
    assert "OK" in res.output and "grid" in res.output


def test_settings_errors(tmp_path: Path) -> None:
    res = invoke("settings", "validate", tmp_path / "missing.toml", ok=False)
    assert res.exit_code == 1 and "not found" in res.output
    mat = tmp_path / "a.mat"
    mat.write_bytes(b"")
    res = invoke("settings", "show", mat, ok=False)
    assert "import-matlab" in res.output
    bad = tmp_path / "bad.toml"
    bad.write_text("[Transducer\n")
    res = invoke("settings", "validate", bad, ok=False)
    assert res.exit_code == 1 and "invalid TOML" in res.output
    partial = tmp_path / "partial.toml"
    partial.write_text("[Transducer]\nType = 'P4-1'\n")
    res = invoke("settings", "validate", partial, ok=False)
    assert "missing settings groups" in res.output
    other = tmp_path / "s.txt"
    other.write_text("x")
    assert "unknown settings format" in invoke("settings", "show", other, ok=False).output


# -------------------------------------------------------------- import-matlab


def test_import_matlab(tiny, tmp_path: Path) -> None:
    out = tiny.h5.parent
    back = load_settings_toml(out / "settings.toml")
    ref = tiny.settings
    for g in ("Transducer", "Transmit", "Microbubble", "Geometry"):
        a, b = getattr(ref, g).to_tree(), getattr(back, g).to_tree()
        assert set(a) == set(b), g
    assert float(back.Transmit.CenterFrequency) == float(ref.Transmit.CenterFrequency)
    np.testing.assert_array_equal(back.Geometry.Domain.Vertices, ref.Geometry.Domain.Vertices)
    assert back.Transmit.LateralFocus == np.inf

    gt = read_ground_truth(tiny.h5)
    n_frames, n_mb = int(ref.Acquisition.NumberOfFrames), int(ref.Microbubble.Number)
    assert gt.positions.shape == (1, n_frames, n_mb, 3)
    assert gt.frame_rate == float(ref.Acquisition.FrameRate)
    # same numbers as the Frame_<m>.mat files
    for m in range(1, n_frames + 1):
        mat = scipy.io.loadmat(
            tiny.folder / f"Frame_{m}.mat", squeeze_me=False, struct_as_record=False
        )["Frame"][0, 0]
        pulse = mat.Pulse1[0, 0]
        np.testing.assert_array_equal(gt.positions[0, m - 1], pulse.Points)
        np.testing.assert_array_equal(gt.radii[0, m - 1], pulse.Radius.ravel())
    np.testing.assert_allclose(gt.acquisition_times[0], np.arange(n_frames) / gt.frame_rate)
    assert gt.size_distribution is not None

    res = invoke("import-matlab", tiny.mat, "--out", out, ok=False)
    assert res.exit_code == 1 and "exists" in res.output
    invoke("import-matlab", tiny.mat, "--out", tmp_path / "again")
    assert not (tmp_path / "again" / "ground_truth.h5").exists()


def test_import_matlab_errors(tiny, tmp_path: Path) -> None:
    res = invoke("import-matlab", tmp_path / "no.mat", "--out", tmp_path, ok=False)
    assert "not found" in res.output
    partial = tmp_path / "gt"
    partial.mkdir()
    for f in tiny.folder.glob("*.mat"):
        if f.name != "Frame_2.mat":
            (partial / f.name).write_bytes(f.read_bytes())
    res = invoke(
        "import-matlab", tiny.mat, "--ground-truth", partial, "--out", tmp_path / "o", ok=False
    )
    assert res.exit_code == 1 and "Frame_2.mat" in res.output


# ----------------------------------------------------------------------- run


def test_run_requires_ground_truth(tiny, tmp_path: Path) -> None:
    res = invoke("run", tiny.toml, "--out", tmp_path / "r", ok=False)
    assert res.exit_code == 1 and "no ground truth" in res.output
    assert not (tmp_path / "r").exists()
    res = invoke(
        "run", tiny.toml, "--ground-truth", tmp_path / "x.h5", "--out", tmp_path / "r", ok=False
    )
    assert "no ground truth" in res.output
    assert "--mode" in invoke("run", tiny.toml, "--mode", "x", ok=False).output
    assert "--devices" in invoke("run", tiny.toml, "--devices", "a", ok=False).output
    assert "non-negative" in invoke("run", tiny.toml, "--devices", "-1", ok=False).output


def test_run_devices_need_gpu_solver(tiny, tmp_path: Path) -> None:
    """B-300: ``--devices`` with a CPU solver used to run silently on the CPU."""
    res = invoke("run", tiny.toml, "--ground-truth", tiny.h5, "--devices", "0", ok=False)
    assert res.exit_code == 1 and '"3DG"' in res.output and "'3D'" in res.output


def test_run_passes_options_to_jobs(tiny, tmp_path: Path, monkeypatch) -> None:
    import pyproteus.jobs as jobs

    calls = []

    def fake_run(settings, run_dir, **kw):
        calls.append((settings, run_dir, kw))
        return types.SimpleNamespace(
            completed=[], skipped=[], jobs=[], output=Path(run_dir) / "rf.h5",
            pressure_maps=Path(run_dir) / "pressure_maps.h5",
        )  # fmt: skip

    monkeypatch.setattr(jobs, "run", fake_run)
    run_dir = tmp_path / "r"
    gpu = load_settings_toml(tiny.toml)
    gpu.SimulationParameters.Solver = "3DG"
    gpu_toml = tmp_path / "gpu.toml"
    save_settings_toml(gpu, gpu_toml)
    res = invoke(
        "run", gpu_toml, "--ground-truth", tiny.h5, "--out", run_dir, "--workers", "3",
        "--devices", "0,1", "--no-resume", "--seed", "4", "--keep-parts", "--exact-receive",
    )  # fmt: skip
    ((settings, got_dir, kw),) = calls
    assert got_dir == run_dir
    assert callable(kw.pop("on_progress"))
    assert kw == {
        "ground_truth": tiny.h5, "mode": "rf", "workers": 3, "devices": [0, 1], "resume": False,
        "seed": 4, "keep_parts": True, "gridded_receive": False, "geometries_path": None,
        "compat": None, "verbose": True,
    }  # fmt: skip
    assert settings.SimulationParameters.GridSize is not None  # derived settings resolved
    assert res.output.strip().endswith(str(run_dir / "rf.h5"))
    invoke("run", tiny.toml, "--out", run_dir, "--mode", "pressure-field")
    assert calls[-1][2]["mode"] == "pressure_field" and calls[-1][2]["ground_truth"] is None
    invoke("run", tiny.toml, "--ground-truth", tiny.h5, "--out", run_dir, "--compat", "native")
    assert calls[-1][2]["compat"] == "native"
    res = invoke("run", tiny.toml, "--ground-truth", tiny.h5, "--compat", "fast", ok=False)
    assert res.exit_code == 1 and "--compat must be one of matlab, native" in res.output


@pytest.mark.slow
def test_run_status_merge_end_to_end(tiny, tmp_path: Path) -> None:
    """``run`` → run folder → rf.h5 with the job executor; resume; refuse other settings."""
    from pyproteus.io.frames import RFFile

    run_dir = tmp_path / "run"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = invoke("run", tiny.toml, "--ground-truth", tiny.h5, "--out", run_dir)
    rf = run_dir / "rf.h5"
    assert res.output.strip().endswith(str(rf))
    for name in (
        "settings.toml",
        "ground_truth.h5",
        "run.json",
        "run.log",
        "timing.json",
        "progress.json",
    ):
        assert (run_dir / name).is_file(), name
    assert load_settings_toml(run_dir / "settings.toml").Transmit.Delays is not None
    frames = list(RFFile(rf))
    assert [f.frame for f in frames] == [1, 2]
    assert all(np.isfinite(f.rf[0]).all() and np.abs(f.rf[0]).max() > 0 for f in frames)

    st = invoke("status", run_dir).output
    assert "2/2 frame(s) finished" in st and "rf.h5" in st
    assert str(rf) in invoke("merge", run_dir).output

    before = [f.rf[0].copy() for f in RFFile(rf)]
    again = invoke("run", tiny.toml, "--out", run_dir)  # ground truth already in the folder
    assert "0 job(s) computed, 2 already done" in again.output
    for a, f in zip(before, RFFile(rf), strict=True):
        np.testing.assert_array_equal(a, f.rf[0])

    other = load_settings_toml(tiny.toml)
    other.Transmit.AcousticPressure = 1e5
    f2 = tiny.root / "other.toml"
    save_settings_toml(refresh_settings(other), f2)
    res = invoke("run", f2, "--out", run_dir, ok=False)
    assert res.exit_code == 1 and "differ" in res.output


def test_status_of_a_live_and_a_broken_run(tiny, tmp_path: Path, monkeypatch) -> None:
    """A running run is described from progress.json; its HDF5 files are not opened."""
    from datetime import UTC, datetime, timedelta

    from pyproteus.jobs import RunFolder

    (tmp_path / "settings.toml").write_bytes(Path(tiny.toml).read_bytes())
    now = datetime.now(UTC)
    worker = {"worker": 0, "frame": None, "step": "transmit pulse 1 of 1", "percent": 35.0,
              "step_left_s": 90.0}  # fmt: skip
    state = {
        "format": 1, "state": "running", "mode": "rf", "host": "node", "pid": 7, "error": None,
        "started_utc": now.isoformat(), "updated_utc": now.isoformat(), "stage": "shared",
        "frames": {"total": 2, "done": 0, "left_s": None}, "workers": [worker],
    }  # fmt: skip
    file = tmp_path / "progress.json"
    file.write_text(json.dumps(state))
    with monkeypatch.context() as m:
        m.setattr(RunFolder, "completed_frames", lambda self: pytest.fail("opened the RF files"))
        out = invoke("status", tmp_path).output
    assert "running since" in out and "transmit pulse 1 of 1, 35 %, about 2 min left" in out
    for change, text in (
        ({"state": "failed", "error": "RuntimeError: a\nlast line"}, "failed: last line"),
        ({"state": "stopped"}, "was stopped"),
        ({"updated_utc": (now - timedelta(hours=2)).isoformat()}, "no sign of life for 2 h 0"),
    ):
        file.write_text(json.dumps({**state, **change}))
        out = invoke("status", tmp_path).output
        assert text in out and "0/2 frame(s) finished" in out


def test_status_errors(tmp_path: Path) -> None:
    assert "not a run folder" in invoke("status", tmp_path, ok=False).output


# ---------------------------------------------------------------- streamlines


def test_streamlines_needs_geometry(tiny, tmp_path: Path) -> None:
    res = invoke("streamlines", tiny.toml, "--out", tmp_path / "g.h5", ok=False)
    assert res.exit_code == 1 and "--geometries-path" in res.output
    res = invoke(
        "streamlines", tiny.toml, "--out", tmp_path / "g.h5", "--geometries-path", tmp_path,
        ok=False,
    )  # fmt: skip
    assert "geometry folder not found" in res.output


def test_streamlines_general_flow(tiny, tmp_path: Path) -> None:
    meshio = pytest.importorskip("meshio")
    from tests.unit.flow_cases import pipe_mesh, poiseuille

    pts, cells = pipe_mesh(radius=1e-3, length=4e-3, n=4, nz=6, kind="tetra")
    mesh = meshio.Mesh(pts, cells, point_data={"u": poiseuille(pts, 1e-3, 0.2)})
    vtu = tmp_path / "pipe.vtu"
    meshio.write(vtu, mesh)
    s = load_settings_json(TINY)
    s.Microbubble.Number = 12.0
    s.Acquisition.NumberOfFrames = 3.0
    s.Acquisition.NumberOfPulses = 2.0
    s.Acquisition.FrameRate = 100.0
    s.Acquisition.TimeBetweenPulses = 1e-3
    # place the pipe where it is (identity placement): no rotation, centre at the origin
    s.Geometry.Rotation = np.eye(3)
    s.Geometry.STLunit = 1.0
    s.Geometry.Center = np.zeros((3, 1))
    s.Geometry.BoundingBox.Center = np.zeros((3, 1))
    f = tmp_path / "flow.toml"
    save_settings_toml(s, f)
    out = tmp_path / "gt.h5"
    res = invoke("streamlines", f, "--flow", vtu, "--out", out, "--seed", 3)
    assert str(out) in res.output
    gt = read_ground_truth(out)
    assert gt.positions.shape == (2, 3, 12, 3) and np.isfinite(gt.positions).all()
    assert gt.size_distribution is not None
    np.testing.assert_array_equal(
        read_ground_truth(out).positions,
        read_ground_truth(_again(f, vtu, tmp_path / "gt2.h5")).positions,
    )  # same seed, same bubbles


def test_streamlines_general_flow_vessel_frame(tiny, tmp_path: Path) -> None:
    """B-330: the ground truth is in the vessel frame; main_RF applies the placement.

    With derived settings (``Geometry.Center`` set) and a rotation, the positions must not
    be placed: only ``STLunit`` scales them (here mm -> m)."""
    meshio = pytest.importorskip("meshio")
    from pyproteus.acoustic.setup import transform_microbubbles
    from pyproteus.config import update_derived_settings
    from pyproteus.flow import rotation_matrix
    from tests.unit.flow_cases import pipe_mesh, poiseuille

    pts, cells = pipe_mesh(radius=1e-3, length=4e-3, n=4, nz=6, kind="tetra")
    mesh = meshio.Mesh(pts * 1e3, cells, point_data={"u": poiseuille(pts, 1e-3, 0.2) * 1e3})
    vtu = tmp_path / "pipe_mm.vtu"
    meshio.write(vtu, mesh)
    s = load_settings_json(TINY)
    s.Microbubble.Number = 8.0
    s.Acquisition.NumberOfFrames = 2.0
    s.Acquisition.NumberOfPulses = 1.0
    s.Acquisition.FrameRate = 100.0
    s.Geometry.Rotation = rotation_matrix([90, 0, 0])  # pipe axis z -> y (lateral)
    s.Geometry.STLunit = 1e-3
    s.Geometry.BoundingBox.Center = np.array([[0.0], [0.0], [2e-3]])
    s = update_derived_settings(s)
    assert float(s.Geometry.Center[0, 0]) > 1e-3  # a real placement (start depth)
    f = tmp_path / "flow.toml"
    save_settings_toml(s, f)
    out = tmp_path / "gt.h5"
    invoke("streamlines", f, "--flow", vtu, "--out", out, "--seed", 3)
    p = read_ground_truth(out).positions.reshape(-1, 3)
    assert np.hypot(p[:, 0], p[:, 1]).max() <= 1e-3 * (1 + 1e-9)  # vessel frame, metres
    assert p[:, 2].min() >= -1e-12 and p[:, 2].max() <= 4e-3 + 1e-12
    placed = transform_microbubbles(
        {"Points": p, "Velocity": np.zeros_like(p), "Radius": np.ones(len(p))}, s.Geometry
    )["points"]
    d = s.Geometry.Domain
    assert (placed[:, 0] > d.Xmin).all() and (placed[:, 0] < d.Xmax).all()


def _again(settings: Path, vtu: Path, out: Path) -> Path:
    invoke("streamlines", settings, "--flow", vtu, "--out", out, "--seed", 3)
    return out


# ------------------------------------------------------------------ estimate


def test_estimate_memory_only(tiny) -> None:
    out = invoke("estimate", tiny.toml, "--no-time", "--workers", "4").output
    assert "k-Wave grid fields" in out and "total host RAM" in out and "4 workers" in out


def test_estimate_compat_native_grid(tiny) -> None:
    """``--compat native`` flips the PML rounding (Q-90): the core grid can change size."""
    out = invoke("estimate", tiny.toml, "--no-time", "--compat", "native").output
    assert "total host RAM" in out
    assert "(42, 18, 20)" in out  # floor PML (Q-1); matlab: (42, 16, 18)
    assert "(42, 16, 18)" in invoke("estimate", tiny.toml, "--no-time").output
    assert invoke("estimate", tiny.toml, "--no-time", "--compat", "x", ok=False).exit_code == 1


def test_validate_follows_settings_compat(tiny, tmp_path: Path) -> None:
    s = load_settings_toml(tiny.toml)
    s.compat = "native"
    f = tmp_path / "native.toml"
    save_settings_toml(s, f)
    assert "grid (42, 18, 20)" in invoke("settings", "validate", f).output  # floor PML (Q-1)
    assert "grid (42, 16, 18)" in invoke("settings", "validate", tiny.toml).output


def test_settings_new_writes_compat(tmp_path: Path) -> None:
    f = tmp_path / "s.toml"
    invoke("settings", "new", f)
    text = f.read_text()
    assert text.splitlines()[text.splitlines().index('compat = "matlab"') - 1].startswith("# ")
    assert load_settings_toml(f).compat == "matlab"


def test_estimate_with_ground_truth_folder(tiny) -> None:
    out = invoke("estimate", tiny.toml, "--no-time", "--ground-truth", tiny.folder).output
    assert "ground truth" in out


@pytest.mark.slow
def test_estimate_time(tiny) -> None:
    out = invoke("estimate", tiny.toml).output
    assert "ms/step" in out and "total" in out
