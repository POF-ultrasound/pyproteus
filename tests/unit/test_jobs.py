"""Job model, run folder and local executor (``pyproteus.jobs``, M5).

The end-to-end tests run the tiny ``main_RF`` case of ``test_simulators.py``
(in-process k-Wave backend, no binary, no MATLAB) and check that jobs + merge
give the single-process ``main_RF`` RF bit for bit, after a crash and resume,
and with 2 spawned workers.
"""

from __future__ import annotations

import copy
import json
import pickle
import shutil
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from pyproteus import jobs
from pyproteus.config.json_io import load_settings_json
from pyproteus.jobs import Job, partition, plan
from pyproteus.jobs.executor import THREAD_ENV_VARS, worker_env
from pyproteus.jobs.folder import part_name

DATA = Path(__file__).parent / "data"
TINY = DATA / "main_rf_tiny.json"


# ------------------------------------------------------------------ fast units


def test_plan_frames_and_pulses() -> None:
    s = load_settings_json(TINY)
    s.Acquisition.NumberOfFrames = 5.0
    s.Acquisition.PulsingScheme = "Pulse inversion"
    js = plan(s)
    assert [j.frame for j in js] == [1, 2, 3, 4, 5]
    assert all(len(j.pulses) == 2 for j in js) and js[0].id == "frame_1"
    s.Acquisition.StartFrame, s.Acquisition.EndFrame = 2.0, 4.0
    assert [j.frame for j in plan(s)] == [2, 3, 4]
    s.Acquisition.EndFrame = 6.0
    with pytest.raises(ValueError, match="outside"):
        plan(s)
    (pf,) = plan(s, mode="pressure_field")
    assert pf.kind == "pressure_field" and pf.id == "pressure_field"
    with pytest.raises(ValueError, match="mode"):
        plan(s, mode="bmode")


@pytest.mark.parametrize(
    ("n_jobs", "n", "sizes"),
    [(5, 2, [3, 2]), (5, 1, [5]), (2, 4, [1, 1]), (7, 3, [3, 2, 2]), (1, 1, [1])],
)
def test_partition_contiguous(n_jobs, n, sizes) -> None:
    js = [Job(m) for m in range(3, 3 + n_jobs)]
    chunks = partition(list(reversed(js)), n)
    assert [len(c) for c in chunks] == sizes
    assert [j for c in chunks for j in c] == js  # contiguous, in order
    with pytest.raises(ValueError):
        partition(js, 0)


def test_part_name_and_worker_env() -> None:
    assert part_name(3, 12, 120) == "rf_003-012.h5"
    assert part_name(1, 1, 1) == "rf_1-1.h5"
    env = worker_env(2, 3)
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert all(env[k] == "3" for k in THREAD_ENV_VARS)
    assert worker_env(None, None) == {}


def _write_rf(path: Path, settings, frames: list[int], num_frames: int, value: float = 0.0):
    from pyproteus.io.frames import RFWriter

    w = RFWriter(path, settings=settings, sequence=("Standard",), num_frames=num_frames)
    for m in frames:
        w.write_frame(m, [np.full((2, 3), m + value, np.float32)], 1e-8, attrs={"job": f"f{m}"})
    return path


def test_readers_take_lists_and_folders(tmp_path) -> None:
    from pyproteus.io.frames import RFFile, RFFileSet, iter_rf_source, merge_rf_files, open_rf
    from pyproteus.reconstruction import load_rf_data

    s = load_settings_json(TINY)
    a = _write_rf(tmp_path / "rf_1-2.h5", s, [1, 2], 4)
    b = _write_rf(tmp_path / "rf_3-4.h5", s, [3, 4], 4)
    for source in ([b, a], tmp_path):
        rf = open_rf(source)
        assert isinstance(rf, RFFileSet) and rf.frames == [1, 2, 3, 4]
        assert [f.frame for f in iter_rf_source(source)] == [1, 2, 3, 4]
        stack = load_rf_data(source)
        assert stack.shape == (2, 3, 4) and np.array_equal(stack[0, 0], [1, 2, 3, 4])
    assert isinstance(open_rf(a), RFFile)
    with h5py.File(a) as f:
        assert f["frames/Frame_1"].attrs["job"] == "f1"

    out = merge_rf_files(tmp_path, tmp_path / "rf.h5")
    merged = RFFile(out)
    from pyproteus.config.json_io import settings_to_json

    assert merged.frames == [1, 2, 3, 4]
    assert settings_to_json(merged.settings) == settings_to_json(s)
    for m in merged.frames:
        assert np.array_equal(merged.read_frame(m).rf[0], RFFileSet([a, b]).read_frame(m).rf[0])
    # folder: rf.h5 first, a frame in several files is read from the first
    assert open_rf(tmp_path).file_of(3).path == out

    other = copy.deepcopy(s)
    other.Medium.Inhomogeneity = 0.5
    c = _write_rf(tmp_path / "x" / "rf_1-1.h5", other, [1], 4)
    with pytest.raises(ValueError, match="settings"):
        RFFileSet([a, c])
    with pytest.raises(FileNotFoundError):
        open_rf(tmp_path / "empty_list_target_missing.h5")


def _ground_truth(seed: int):
    from pyproteus.io import GroundTruth

    rng = np.random.default_rng(seed)
    n_p, n_f, n_b = 1, 2, 3
    return GroundTruth(
        positions=rng.random((n_p, n_f, n_b, 3)) * 1e-3,
        velocities=np.zeros((n_p, n_f, n_b, 3)),
        radii=np.full((n_p, n_f, n_b), 2e-6),
        stream_numbers=np.ones((n_p, n_f, n_b)),
        acquisition_times=np.arange(n_f, dtype=float)[None, :] / 100.0,
        frame_rate=100.0,
        time_between_pulses=1e-4,
    )


def test_ground_truth_placement(tmp_path) -> None:
    from pyproteus.io import write_ground_truth
    from pyproteus.jobs.folder import RunFolder, ground_truth_fingerprint
    from pyproteus.jobs.runner import _place_ground_truth

    rd = RunFolder(tmp_path / "run")
    rd.make()
    with pytest.raises(FileNotFoundError):
        _place_ground_truth(rd, None, has_frames=False)
    path, fp = _place_ground_truth(rd, _ground_truth(1), has_frames=False)
    assert path == rd.ground_truth and fp == ground_truth_fingerprint(path)
    assert _place_ground_truth(rd, _ground_truth(1), has_frames=True) == (path, fp)  # same data
    assert _place_ground_truth(rd, None, has_frames=True) == (path, fp)
    with pytest.raises(ValueError, match="differs"):
        _place_ground_truth(rd, _ground_truth(2), has_frames=True)
    assert ground_truth_fingerprint(rd.ground_truth) == fp  # the stored one is kept
    other = write_ground_truth(tmp_path / "other.h5", _ground_truth(2))
    path2, fp2 = _place_ground_truth(rd, other, has_frames=False)  # nothing computed yet
    assert path2 == rd.ground_truth and fp2 != fp and not list(rd.cache.glob("*.new.h5"))


# ------------------------------------------------------------------ end to end

pytest.importorskip("kwave")

from tests.unit.test_simulators import _write_ground_truth  # noqa: E402


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """Tiny case with 3 frames and its single-process main_RF reference."""
    from pyproteus.acoustic import main_RF
    from pyproteus.io.frames import RFFile

    root = tmp_path_factory.mktemp("jobs")
    s = load_settings_json(TINY)
    s.Acquisition.NumberOfFrames = 3.0
    _write_ground_truth(root / "gt", s, 3, int(s.Microbubble.Number))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = RFFile(main_RF(s, root / "gt", root / "ref", verbose=False))
    return root, s, {f.frame: f for f in ref}


def _run(root, s, name, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return jobs.run(s, root / name, ground_truth=root / "gt", **kw)


def _assert_equal_to_ref(rf_source, ref) -> None:
    from pyproteus.io.frames import open_rf

    rf = open_rf(rf_source)
    assert rf.frames == sorted(ref)
    for m in rf.frames:
        got, want = rf.read_frame(m), ref[m]
        assert got.dt == want.dt
        for a, b in zip(got.rf, want.rf, strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)  # bit-equal
        for ga, wa in zip(got.bubbles, want.bubbles, strict=True):
            assert ga.keys() == wa.keys()
            for k in ga:
                np.testing.assert_array_equal(ga[k], wa[k])


@pytest.mark.slow
def test_run_equals_main_rf(case) -> None:
    root, s, ref = case
    res = _run(root, s, "one")
    rd = res.run_dir
    assert res.done and len(res.completed) == 3 and not res.skipped and not res.parts
    assert res.output == rd / "rf.h5"
    _assert_equal_to_ref(res.output, ref)
    for name in ("settings.toml", "run.json", "run.log", "timing.json", "cache/context.pkl"):
        assert (rd / name).is_file(), name
    # the first k-Wave run stays on disk, the pickle refers to it (workers read their rows)
    ctx = pickle.loads((rd / "cache/context.pkl").read_bytes())["run"]
    assert [r.on_disk and r.mb is None and r.exists() for r in ctx.first] == [True]
    assert (rd / "cache/recording/first_1_mb.npy").is_file()
    assert ctx.first[0].nt_mb < ctx.first[0].nt  # bubbles: the one-way window only
    manifest = json.loads((rd / "run.json").read_text())
    assert manifest["seed"] == 0 and "pyproteus" in manifest["versions"]
    timing = json.loads((rd / "timing.json").read_text())["runs"][-1]
    assert set(timing["jobs"]) == {"1", "2", "3"} and timing["shared_s"] > 0
    with h5py.File(res.output) as f:
        assert json.loads(f.attrs["versions"])["pyproteus"] and f.attrs["seed"] == 0
        g = f["frames/Frame_2"]
        assert g.attrs["job"] == "frame_2" and g.attrs["elapsed_s"] > 0 and "host" in g.attrs

    # nothing left: returns without the shared stage
    again = _run(root, s, "one")
    assert not again.completed and len(again.skipped) == 3 and again.output == res.output


@pytest.mark.slow
def test_missing_recording_rebuilds_the_shared_stage(case) -> None:
    root, s, ref = case
    res = _run(root, s, "rebuild")
    rd = res.run_dir
    shutil.rmtree(rd / "cache/recording")
    (rd / "rf.h5").unlink()
    again = _run(root, s, "rebuild")
    assert again.done and len(again.completed) == 3
    assert (rd / "cache/recording/first_1_trans.npy").is_file()  # the shared stage ran again
    _assert_equal_to_ref(again.output, ref)


@pytest.mark.slow
def test_resume_after_crash(case, monkeypatch) -> None:
    from pyproteus.acoustic import main as main_mod

    root, s, ref = case
    real = main_mod.simulate_frame

    def crash_on_2(run, frame):
        if frame == 2:
            raise KeyboardInterrupt("simulated crash")
        return real(run, frame)

    monkeypatch.setattr(main_mod, "simulate_frame", crash_on_2)
    with pytest.raises(KeyboardInterrupt):
        _run(root, s, "crash")
    rd = root / "crash"
    live = jobs.read_progress(rd)
    assert live["state"] == "stopped" and live["frames"]["done"] == 1
    assert live["workers"][0]["frame"] == 2
    assert not (rd / "rf.h5").exists()
    (part,) = rd.glob("rf_*.h5")
    from pyproteus.io.frames import RFFile

    assert RFFile(part).frames == [1]

    monkeypatch.setattr(main_mod, "simulate_frame", real)

    def no_prepare(*a, **k):
        raise AssertionError("the cached shared stage must be reused")

    monkeypatch.setattr(main_mod, "prepare_rf_run", no_prepare)
    res = _run(root, s, "crash")
    assert [j.frame for j in res.skipped] == [1] and [j.frame for j in res.completed] == [2, 3]
    _assert_equal_to_ref(res.output, ref)
    assert not list(rd.glob("rf_*.h5"))  # merged and removed


@pytest.mark.slow
def test_two_spawned_workers_equal_one(case) -> None:
    root, s, ref = case
    res = _run(root, s, "two", workers=2, merge_parts=False)
    rd = res.run_dir
    assert [p.name for p in res.parts] == ["rf_1-2.h5", "rf_3-3.h5"] and res.output is None
    _assert_equal_to_ref(rd, ref)  # readers take the folder of parts
    reports = sorted(rd.glob("cache/worker_*.json"))
    assert len(reports) == 2
    for r in reports:
        rep = json.loads(r.read_text())
        assert rep["status"] == "done" and rep["spec"]["threads"] >= 1
    live = jobs.read_progress(rd)  # counted from what the workers reported
    assert live["state"] == "finished" and live["frames"]["done"] == 3
    out = jobs.merge(rd, keep_parts=True)
    _assert_equal_to_ref(out, ref)
    assert len(list(rd.glob("rf_*.h5"))) == 2
    jobs.merge(rd)
    assert not list(rd.glob("rf_*.h5"))
    _assert_equal_to_ref(rd, ref)


@pytest.mark.slow
def test_resume_refuses_other_ground_truth(case, tmp_path) -> None:
    import shutil

    root, s, _ = case
    gt = tmp_path / "gt"
    shutil.copytree(root / "gt", gt)
    s1 = copy.deepcopy(s)
    s1.Acquisition.EndFrame = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = jobs.run(s1, tmp_path / "run", ground_truth=gt)
        assert [j.frame for j in first.completed] == [1] and first.output is not None
        _write_ground_truth(gt, s, 3, int(s.Microbubble.Number), seed=99)  # other bubbles
        with pytest.raises(ValueError, match="ground truth differ"):
            jobs.run(s, tmp_path / "run", ground_truth=gt)
        res = jobs.run(s, tmp_path / "run", ground_truth=gt, resume=False)
    assert res.done and len(res.completed) == 3 and not res.skipped


@pytest.mark.slow
def test_resume_checks_seed_settings_and_unreadable_parts(case, tmp_path) -> None:
    root, s, ref = case
    s1 = copy.deepcopy(s)
    s1.Acquisition.EndFrame = 1.0
    run_dir = tmp_path / "run"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jobs.run(s1, run_dir, ground_truth=root / "gt", merge_parts=False)
        with pytest.raises(ValueError, match="seed"):
            jobs.run(s, run_dir, ground_truth=root / "gt", seed=1)
        other = copy.deepcopy(s)
        other.Medium.Inhomogeneity = 0.5
        with pytest.raises(ValueError, match="settings"):
            jobs.run(other, run_dir, ground_truth=root / "gt")
        with pytest.raises(ValueError, match="options"):
            jobs.run(s, run_dir, ground_truth=root / "gt", step_control="shared")
        # a part torn by a killed process: set aside, its frames recomputed
        (part,) = run_dir.glob("rf_*.h5")
        part.write_bytes(b"not an HDF5 file")
        res = jobs.run(s, run_dir, ground_truth=root / "gt", workers=5)  # more workers than frames
    assert (run_dir / (part.name + ".corrupt")).is_file()
    assert [j.frame for j in res.completed] == [1, 2, 3]
    _assert_equal_to_ref(res.output, ref)


@pytest.mark.slow
def test_pressure_field_mode(case) -> None:
    root, s, _ = case
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = jobs.run(s, root / "pf", mode="pressure_field")
        again = jobs.run(s, root / "pf", mode="pressure_field")
    assert res.pressure_maps.is_file() and len(res.completed) == 1
    assert again.skipped and not again.completed
    with h5py.File(res.pressure_maps) as f:
        assert f["xy/p_max"].shape[0] > 0
