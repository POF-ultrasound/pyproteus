"""Memory bounds of the RF pipeline: lazy first-run recording, bubble blocks, threaded propagation.

Every change here must keep results bit-equal to the unbounded path (performance-scaling.md).
"""

from __future__ import annotations

import pickle
import warnings
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from pyproteus import config
from pyproteus.acoustic import homogeneous as hom
from pyproteus.acoustic import mass_source as ms
from pyproteus.acoustic.recording import RecordingWriter, SensorRecording
from pyproteus.acoustic.sensor import extract_sensor_data
from pyproteus.backends.kwave import read_cpp_output
from pyproteus.numerics import parallel

# ---------------------------------------------------------------------------- recording


def _layout(seed: int = 0, n_sensor: int = 57, nt: int = 41):
    """Sensor rows of a combined mask: bubble voxels, transducer voxels, one voxel in both."""
    rng = np.random.default_rng(seed)
    mask_idx = np.sort(rng.choice(10_000, n_sensor, replace=False), kind="stable")
    trans = mask_idx[::3]
    mb_all = np.setdiff1d(mask_idx, trans)
    mb_all = np.union1d(mb_all, trans[:1])  # a bubble on a transducer voxel
    p = rng.standard_normal((n_sensor, nt)).astype(np.float32)
    return mask_idx, trans, mb_all, p


def _blocks(p: np.ndarray, nb: int):
    for t0 in range(0, p.shape[1], nb):
        yield t0, p[:, t0 : t0 + nb]


@pytest.mark.parametrize("on_disk", [False, True])
@pytest.mark.parametrize("nb", [1, 7, 23, 41, 100])  # block edges before, at and after nt1
def test_recording_extract_equals_extract_sensor_data(tmp_path, on_disk, nb) -> None:
    mask_idx, trans, mb_all, p = _layout()
    nt, nt1 = p.shape[1], 23
    dt = 1e-8
    writer = RecordingWriter(
        mask_idx, mb_all, trans, nt1, directory=tmp_path if on_disk else None,
        name="first_1", block_bytes=4 * 57 * 3,  # 3 rows per gather group
    )  # fmt: skip
    rec = writer(_blocks(p, nb), *p.shape)
    assert rec.on_disk == on_disk and rec.nt == nt and rec.nt_mb == nt1
    assert rec.nbytes == 4 * (mb_all.size * nt1 + trans.size * nt)
    if on_disk:  # pickles the paths only; another process reads the files
        rec = pickle.loads(pickle.dumps(rec))
        assert rec.mb is None and rec.exists()
        assert not list(tmp_path.glob(".tiles_*")) and not list(tmp_path.glob("*.partial"))
    rng = np.random.default_rng(1)
    for frame in (mb_all, rng.choice(mb_all, 5, replace=False), mb_all[:0], trans[:1]):
        for n_keep in (nt1, nt1 - 4):
            want = extract_sensor_data(
                {"p": p}, mask_idx, trans, frame, {"tr": [(n_keep - 1) * dt]}, {"dt": dt}
            )
            got = rec.extract(trans, frame, n_keep)
            for g, w in zip(got, want, strict=True):
                assert g["p"].dtype == w["p"].dtype
                np.testing.assert_array_equal(g["p"], w["p"])
    # a subset of the transducer voxels
    got = rec.extract(trans[2:9], mb_all[:3], nt1)[1]["p"]
    np.testing.assert_array_equal(got, p[np.isin(mask_idx, trans[2:9])])


def test_recording_errors_and_full_mode(tmp_path) -> None:
    mask_idx, trans, mb_all, p = _layout(2)
    rec = RecordingWriter(mask_idx, mb_all, trans, 10**6, directory=tmp_path).from_array(p)
    assert rec.nt_mb == p.shape[1]  # never more than the run
    with pytest.raises(IndexError, match="samples of sensor data"):
        rec.extract(trans, mb_all, p.shape[1] + 1)
    with pytest.raises(ValueError, match="not recorded"):
        rec.extract(trans, [10_001], 3)
    # full simulation: the sensor holds the bubbles only
    rec2 = RecordingWriter(mb_all, mb_all, trans, 5).from_array(p[: mb_all.size])
    a, b = rec2.extract(trans, mb_all, 5)
    np.testing.assert_array_equal(a["p"], p[: mb_all.size, :5])
    assert b["p"].shape == (1, p.shape[1])  # the bubble on the transducer voxel
    rec.delete()
    assert not rec.exists()


def _kwave_file(path, p: np.ndarray) -> None:
    """A k-Wave output file: (1, Nt, n_sensor), one gzip chunk per time step."""
    with h5py.File(path, "w") as f:
        f.create_dataset("p", data=p.T[None], chunks=(1, 1, p.shape[0]), compression="gzip")
        f.create_dataset("p_max", data=p.max(axis=1)[None, None])


def test_read_cpp_output_streams_time_blocks(tmp_path) -> None:
    mask_idx, trans, mb_all, p = _layout(3, nt=50)
    out = tmp_path / "out.h5"
    _kwave_file(out, p)
    whole = read_cpp_output(str(out), ("p", "p_max"), *p.shape)
    np.testing.assert_array_equal(whole["p"], p)
    seen = []

    class Sink(RecordingWriter):
        def __call__(self, blocks, n_sensor, nt):
            def spy():
                for t0, b in blocks:
                    seen.append((t0, b.shape[1]))
                    yield t0, b

            return super().__call__(spy(), n_sensor, nt)

    sink = Sink(mask_idx, mb_all, trans, 20, directory=tmp_path / "rec", block_bytes=4 * 57 * 8)
    res = read_cpp_output(str(out), ("p", "p_max"), *p.shape, p_sink=sink)
    assert isinstance(res["p"], SensorRecording)
    np.testing.assert_array_equal(res["p_max"], whole["p_max"])
    assert seen[0] == (0, 8) and sum(n for _, n in seen) == 50  # 8-sample time blocks
    a, b = res["p"].extract(trans, mb_all, 20)
    np.testing.assert_array_equal(a["p"], p[np.isin(mask_idx, mb_all), :20])
    np.testing.assert_array_equal(b["p"], p[np.isin(mask_idx, trans)])


# ---------------------------------------------------------------------------- bubble blocks


def _pulse(t, f0, amp, n=3.0):
    return amp * np.sin(2 * np.pi * f0 * t) * np.exp(-(((t - n / f0) * f0 / 1.5) ** 2))


@pytest.mark.parametrize("step_control", ["independent", "shared"])
def test_mass_source_blocks_are_bit_equal(step_control) -> None:
    med, mbs = config.reset_medium(), config.reset_microbubble()
    tt = np.arange(0, 2e-6, 1 / 40e6)
    rng = np.random.default_rng(4)
    amps = rng.uniform(2e4, 1e5, 11)
    sp = np.vstack([_pulse(tt, 2.5e6, a) for a in amps]).astype(np.float32)
    r = rng.choice([1.5e-6, 2e-6, 3e-6], 11)  # ties: the radius order must be kept across blocks
    kg = SimpleNamespace(dt=1 / 40e6, k_max=np.pi / 1e-4)
    tx = SimpleNamespace(CenterFrequency=2.5e6)
    kw = {"batch_size": 2, "step_control": step_control}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = ms.compute_bubble_mass_source(sp, r, kg, med, mbs, tx, **kw)
        for block in (1, 2, 3, 5, 10, 11, "auto"):  # 1 and 3 round to 2 and 2
            got = ms.compute_bubble_mass_source(sp, r, kg, med, mbs, tx, block_size=block, **kw)
            assert got.dtype == ref.dtype
            np.testing.assert_array_equal(got, ref)


def test_mass_source_blocks_keep_failures() -> None:
    med, mbs = config.reset_medium(), config.reset_microbubble()
    tt = np.arange(0, 2e-6, 1 / 40e6)
    sp = np.vstack([_pulse(tt, 2.5e6, a) for a in (5e4, 1e5, 8e4, 6e4)])
    sp[2, 20:] = np.nan
    kg = SimpleNamespace(dt=1 / 40e6, k_max=np.pi / 1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ms.BubbleIntegrationError) as exc:
            ms.compute_bubble_mass_source(
                sp, [3e-6, 2e-6, 1e-6, 2.5e-6], kg, med, mbs,
                SimpleNamespace(CenterFrequency=2.5e6), batch_size=1, block_size=1,
            )  # fmt: skip
    assert [f.index for f in exc.value.failures] == [2]
    m = exc.value.mass_source
    assert np.all(np.isnan(m[2])) and np.all(np.isfinite(m[[0, 1, 3]]))


def test_block_size_helpers() -> None:
    order = np.arange(10)
    assert [b.size for b in ms._bubble_blocks(order, 3, None)] == [10]
    assert [b.size for b in ms._bubble_blocks(order, 3, 7)] == [6, 4]  # multiple of the batch
    assert [b.size for b in ms._bubble_blocks(order, 3, 1)] == [3, 3, 3, 1]
    assert ms._bubble_blocks(order[:0], 3, 4) == []
    assert ms.resolve_block_size(None) == "auto" and ms.resolve_block_size(0.0) == "auto"
    assert ms.resolve_block_size(np.array([[200.0]])) == 200
    for bad in (-1, 2.5, np.nan):
        with pytest.raises(ValueError, match="BubbleBlockSize"):
            ms.resolve_block_size(bad)
    per = ms.BYTES_PER_BUBBLE_SAMPLE * 1000
    assert ms.default_block_size(1000, available=int(400 * per), workers=1) == 100
    assert ms.default_block_size(1000, available=int(400 * per), workers=4) == 25
    assert ms.default_block_size(500, kwave_samples=500, available=int(400 * per), workers=1) == 100
    assert ms.default_block_size(1000, available=1) == ms.DEFAULT_BATCH_SIZE
    assert ms.default_block_size(1000, available=0) == ms.FALLBACK_BLOCK_SIZE
    assert ms.available_memory() is None or ms.available_memory() > 0


def test_block_size_setting_reaches_the_mass_source(monkeypatch) -> None:
    from pyproteus.acoustic import simulators

    seen = []
    monkeypatch.setattr(
        simulators, "compute_bubble_mass_source",
        lambda *a, block_size=None, **k: seen.append(block_size) or np.zeros((1, 3)),
    )  # fmt: skip
    mb = {"radii": [1e-6]}
    simulators._mass_source(None, mb, None, None, None, None, "independent", {})
    simulators._mass_source(
        None, mb, None, None, None, None, "independent", {"BubbleBlockSize": 30}
    )
    assert seen == ["auto", 30]


def test_setup_run_passes_bubble_block_size() -> None:
    from pyproteus.io.frames import RUN_CONTROL_FIELDS

    assert (
        "BubbleBlockSize" in RUN_CONTROL_FIELDS["SimulationParameters"]
    )  # does not change results
    sp = config.reset_simulation_parameters()
    assert not sp.isfield("BubbleBlockSize")
    sp.BubbleBlockSize = 64.0
    assert sp.isfield("BubbleBlockSize")


# ---------------------------------------------------------------------------- threads


def test_thread_helpers() -> None:
    assert parallel.thread_map(lambda x: x * x, range(20), threads=4) == [x * x for x in range(20)]
    nested = parallel.thread_map(
        lambda x: parallel.thread_map(lambda y: x + y, range(3), threads=3), range(4), threads=4
    )
    assert nested == [[x, x + 1, x + 2] for x in range(4)]
    assert parallel.row_blocks(10, 3) == [slice(0, 4), slice(4, 8), slice(8, 10)]
    assert parallel.row_blocks(10, 8, min_rows=4) == [slice(0, 5), slice(5, 10)]
    assert parallel.row_blocks(0, 4) == []
    with pytest.raises(ZeroDivisionError):
        parallel.thread_map(lambda x: 1 / x, [1, 0, 2], threads=2)


def test_thread_count_sources(monkeypatch) -> None:
    monkeypatch.setattr(parallel, "_THREADS", None)
    monkeypatch.setenv("PYPROTEUS_NUM_THREADS", "3")
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    assert parallel.get_num_threads() == 3
    monkeypatch.delenv("PYPROTEUS_NUM_THREADS")
    assert parallel.get_num_threads() == 5  # the job runner's per-worker budget
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert parallel.get_num_threads() == parallel.cpu_count()
    parallel.set_num_threads(2)
    assert parallel.get_num_threads() == 2
    parallel.set_num_threads(None)
    with pytest.raises(ValueError):
        parallel.set_num_threads(0)


def test_limit_threads_caps_the_pool(monkeypatch) -> None:
    from pyproteus.jobs.executor import limit_threads

    monkeypatch.setattr(parallel, "_THREADS", None)
    limit_threads(3)
    assert parallel.get_num_threads() == 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gridded_propagation_bit_equal_over_threads(monkeypatch, dtype) -> None:
    rng = np.random.default_rng(5)
    nt, n_src, n_sen = 300, 3, 400
    t = np.arange(nt) * 2e-8
    msrc = (_pulse(t, 5e6, 1.0)[None, :] * rng.uniform(0.5, 2, (n_src, 1))).astype(dtype)
    src = 1e-3 * rng.random((n_src, 3))
    sen = 1e-3 * (rng.random((n_sen, 3)) * np.array([1, 4, 1]) + np.array([3, 0, 0]))
    sen[7] = src[1]  # zero distance to one source
    med = {"c": 1540.0, "a": 0.75, "b": 1.5}
    kw = {"dt": 2e-8, "nt": nt, "medium": med, "gridded": True, "dtype": dtype}
    monkeypatch.setattr(hom, "MIN_THREAD_ELEMENTS", 64)  # force many small tasks
    out = {}
    for threads in (1, 2, 7):
        parallel.set_num_threads(threads)
        try:
            out[threads] = hom.propagate_homogeneous(
                msrc, src, sen, max_array_elements=40_000, **kw
            )
        finally:
            parallel.set_num_threads(None)
    assert out[1].dtype == dtype
    np.testing.assert_array_equal(out[1], out[2])
    np.testing.assert_array_equal(out[1], out[7])


def test_mass_source_blocks_float64_and_single_column_block() -> None:
    """float64 pressures: only the output interpolation sees fewer columns, so blocks agree to
    the last bits (no amplification through the ODE)."""
    med, mbs = config.reset_medium(), config.reset_microbubble()
    tt = np.arange(0, 2e-6, 1 / 40e6)
    sp = np.vstack([_pulse(tt, 2.5e6, a) for a in np.linspace(2e4, 1e5, 7)])
    r = np.full(7, 2e-6)
    kg = SimpleNamespace(dt=1 / 40e6, k_max=np.pi / 1e-4)
    tx = SimpleNamespace(CenterFrequency=2.5e6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = ms.compute_bubble_mass_source(sp, r, kg, med, mbs, tx, batch_size=2)
        got = ms.compute_bubble_mass_source(sp, r, kg, med, mbs, tx, batch_size=2, block_size=2)
    assert got.dtype == np.float64  # blocks 2, 2, 2, 1 (the last one a single column)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-14 * np.abs(ref).max())


def test_recording_exists_checks_completeness_and_empty_sets(tmp_path) -> None:
    mask_idx, trans, mb_all, p = _layout(6)
    rec = RecordingWriter(mask_idx, mb_all, trans, 9, directory=tmp_path).from_array(p)
    assert rec.exists()
    with open(rec.path_trans, "r+b") as f:  # truncated (copied by hand, disk full)
        f.truncate(f.seek(0, 2) - 4)
    assert not rec.exists()
    # full simulation on disk: no transducer rows
    full = RecordingWriter(mb_all, mb_all, [], 9, directory=tmp_path / "full").from_array(
        p[: mb_all.size]
    )
    assert full.exists() and full.trans_idx.size == 0
    a, b = full.extract([], mb_all[:4], 9)
    np.testing.assert_array_equal(a["p"], p[:4, :9])
    assert b["p"].shape == (0, p.shape[1])
