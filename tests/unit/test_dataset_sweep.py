"""``pyproteus.dataset``: sweep spec, seeds, manifest, resumable runs (mocked jobs.run)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyproteus.acoustic.source import pulse_sequence
from pyproteus.config import default_settings, save_settings_toml
from pyproteus.dataset import (
    SweepSpec,
    apply_overrides,
    concatenate_ground_truths,
    describe_sweep,
    load_spec,
    plan_sweep,
    read_manifest,
    run_sweep,
)
from pyproteus.dataset.manifest import STATUS_FILE, append_status
from pyproteus.io.frames import RFWriter
from pyproteus.io.groundtruth import GroundTruth, read_ground_truth, write_ground_truth

# ------------------------------------------------------------------ helpers


def base_settings():
    s = default_settings()
    s.Acquisition.PulsingScheme = "Pulse inversion"
    s.Acquisition.NumberOfPulses = 2.0
    s.Microbubble.Number = 5.0
    return s


def fake_gt(settings, seed: int) -> GroundTruth:
    """Random bubbles (no flow): the shape main_RF expects, seeded."""
    rng = np.random.default_rng(seed)
    p = int(settings.Acquisition.NumberOfPulses)
    f = int(settings.Acquisition.NumberOfFrames)
    n = int(settings.Microbubble.Number)
    fr = float(settings.Acquisition.FrameRate)
    return GroundTruth(
        positions=rng.uniform(-1e-3, 1e-3, (p, f, n, 3)),
        velocities=np.zeros((p, f, n, 3)),
        radii=np.full((p, f, n), 2e-6),
        stream_numbers=np.ones((p, f, n), dtype=np.int64),
        acquisition_times=np.arange(f)[None, :] / fr + np.zeros((p, 1)),
        frame_rate=fr,
        time_between_pulses=0.0,
        seeds={"seed": int(seed)},
    )


class FakeRun:
    """Stands in for pyproteus.jobs.run: writes ground_truth.h5 and an rf.h5 of the right
    layout (rf = medium seed + frame + pulse, so tests can check what went where)."""

    def __init__(self, fail_points=()):
        self.calls: list[dict] = []
        self.fail_points = set(fail_points)

    def __call__(self, settings, run_dir, *, ground_truth=None, seed=0, **kw):
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.calls.append({"run_dir": run_dir, "seed": seed, "gt": ground_truth, **kw})
        if run_dir.name in self.fail_points:
            raise RuntimeError(f"boom in {run_dir.name}")
        gt_path = run_dir / "ground_truth.h5"
        if ground_truth is not None:
            write_ground_truth(gt_path, ground_truth)
        gt = read_ground_truth(gt_path)
        n_frames = int(settings.Acquisition.NumberOfFrames)
        assert gt.n_frames == n_frames
        seq = pulse_sequence(settings.Acquisition.PulsingScheme)
        w = RFWriter(
            run_dir / "rf.h5", settings=settings, sequence=seq, num_frames=n_frames, mode="resume"
        )
        timing = {"jobs": {}, "shared_s": 4.0}
        for m in range(1, n_frames + 1):
            if m in w.completed_frames():
                continue
            rf = [np.full((3, 7), seed % 1000 + 10 * m + k, np.float32) for k in range(len(seq))]
            mbs = [
                {"points": gt.positions[k, m - 1], "radii": gt.radii[k, m - 1][:, None]}
                for k in range(len(seq))
            ]
            w.write_frame(m, rf, 1e-7, mbs)
            timing["jobs"][str(m)] = 1.0
        return SimpleNamespace(output=run_dir / "rf.h5", timing=timing)


def make_spec(**kw) -> SweepSpec:
    args = dict(
        base=base_settings(),
        grid={"Transmit.CenterFrequency": [2.5e6, 3.0e6]},
        random={"Microbubble.Number": {"int_uniform": [3, 6]}},
        random_samples=2,
        realizations=3,
        seed=11,
        ground_truth=fake_gt,
    )
    args.update(kw)
    return SweepSpec(**args)


# ------------------------------------------------------------------ sampling and seeds


def test_counts_and_grid_order() -> None:
    sp = make_spec(random={}, random_samples=1, grid={"Transmit.CenterFrequency": [1e6, 2e6],
                   "Medium.SpeedOfSound": [1500.0, 1540.0, 1580.0]})  # fmt: skip
    assert (sp.n_points, sp.n_samples) == (6, 18)
    combos = [tuple(p.overrides.values()) for p in sp.points()]
    assert combos[:4] == [(1e6, 1500.0), (1e6, 1540.0), (1e6, 1580.0), (2e6, 1500.0)]


def test_sampling_is_deterministic_and_seed_dependent() -> None:
    a, b, c = make_spec(), make_spec(), make_spec(seed=12)
    assert a.points() == b.points() and a.samples() == b.samples()
    assert [p.overrides for p in a.points()] != [p.overrides for p in c.points()] or [
        p.medium_seed for p in a.points()
    ] != [p.medium_seed for p in c.points()]
    seeds = [s.ground_truth_seed for s in a.samples()]
    assert len(set(seeds)) == len(seeds)
    assert len({p.medium_seed for p in a.points()}) == a.n_points
    assert [s.frames for s in a.samples_of(1)] == [(1,), (2,), (3,)]


def test_growing_the_sweep_keeps_earlier_draws() -> None:
    small = make_spec(random_samples=2, realizations=2)
    big = make_spec(random_samples=5, realizations=4)
    for p in small.points():
        q = big.point(p.grid_index * 5 + p.draw)
        assert (q.overrides, q.medium_seed) == (p.overrides, p.medium_seed)
        gt_small = [s.ground_truth_seed for s in small.samples_of(p.index)]
        gt_big = [s.ground_truth_seed for s in big.samples_of(q.index)][:2]
        assert gt_small == gt_big


def test_seeds_follow_values_not_positions() -> None:
    """Adding grid values (any axis), reordering them or adding a random axis keeps the
    draws and seeds of the combinations already there."""
    a = make_spec(
        grid={"Transmit.CenterFrequency": [2.5e6, 3.0e6], "Medium.SpeedOfSound": [1500.0]}
    )
    b = make_spec(
        grid={
            "Transmit.CenterFrequency": [3.0e6, 2.0e6, 2.5e6],
            "Medium.SpeedOfSound": [1540.0, 1500.0],
        },
        random={
            "Microbubble.Number": {"int_uniform": [3, 6]},
            "Medium.Density": {"uniform": [900, 1100]},
        },
    )

    def key(sp, p):
        o = sp.point(p).overrides
        return (o["Transmit.CenterFrequency"], o["Medium.SpeedOfSound"], sp.point(p).draw)

    by_key = {key(b, p.index): p.index for p in b.points()}
    for p in a.points():
        q = by_key[key(a, p.index)]
        assert b.point(q).overrides["Microbubble.Number"] == p.overrides["Microbubble.Number"]
        assert b.point(q).medium_seed == p.medium_seed
        assert [s.ground_truth_seed for s in b.samples_of(q)] == [
            s.ground_truth_seed for s in a.samples_of(p.index)
        ]
    assert max(s.ground_truth_seed for s in b.samples()) >= 2**32  # 64-bit seeds


def test_fixed_medium_seed_and_int_values() -> None:
    sp = make_spec(medium_seed=7, grid={"Transducer.NumberOfElements": [16, 32]})
    assert {p.medium_seed for p in sp.points()} == {7}
    s = sp.point_settings(1)
    assert (
        float(s.Transducer.NumberOfElements) == 16.0 or float(s.Transducer.NumberOfElements) == 32.0
    )
    assert sp.point(sp.random_samples).overrides["Transducer.NumberOfElements"] == 32


@given(
    seed=st.integers(0, 2**32 - 1),
    lo=st.floats(1e-3, 1e3),
    span=st.floats(0, 1e3),
    ilo=st.integers(-5, 5),
    ispan=st.integers(0, 5),
)
def test_random_draws_stay_in_bounds(seed, lo, span, ilo, ispan) -> None:
    sp = make_spec(
        grid={},
        random={
            "Medium.SpeedOfSound": {"uniform": [lo, lo + span]},
            "Transmit.CenterFrequency": {"loguniform": [lo, lo + span]},
            "Microbubble.Number": {"int_uniform": [ilo, ilo + ispan]},
            "Acquisition.PulsingScheme": {"choice": ["Standard", "Pulse inversion"]},
        },
        random_samples=3,
        seed=seed,
    )
    for p in sp.points():
        o = p.overrides
        assert lo <= o["Medium.SpeedOfSound"] <= lo + span
        assert lo * (1 - 1e-12) <= o["Transmit.CenterFrequency"] <= (lo + span) * (1 + 1e-12)
        assert ilo <= o["Microbubble.Number"] <= ilo + ispan
        assert isinstance(o["Microbubble.Number"], int)
        assert o["Acquisition.PulsingScheme"] in ("Standard", "Pulse inversion")


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"grid": {"Transducer.Nope": [1]}}, "no field 'Nope'"),
        ({"grid": {"transducer.CenterFrequency": [1]}}, "unknown settings group"),
        ({"grid": {"Transducer": [1]}}, "Group.Field"),
        ({"random": {"Medium.SpeedOfSound": {"gauss": [1, 2]}}}, "distribution"),
        ({"random": {"Medium.SpeedOfSound": {"uniform": [2, 1]}}}, "high < low"),
        ({"random": {}, "random_samples": 3}, "needs \\[random\\]"),
        ({"realizations": 0}, "positive integer"),
        ({"grid": {"Acquisition.NumberOfFrames": [1, 2]}}, "set by the sweep"),
        (
            {
                "grid": {"Geometry.BoundingBox": [1]},
                "random": {"Geometry.BoundingBox.Center": {"choice": [1]}},
            },
            "sub-fields",
        ),
        ({"medium_seed": -1}, "medium_seed"),
        (
            {
                "grid": {"Medium.SpeedOfSound": [1]},
                "random": {"Medium.SpeedOfSound": {"uniform": [1, 2]}},
            },
            "twice",
        ),
    ],
)
def test_bad_specs(kw, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        make_spec(**kw).validate()


def test_overrides_redo_derived_fields() -> None:
    from pyproteus.config import update_derived_settings

    base = update_derived_settings(base_settings())
    s = apply_overrides(
        base, {"Transmit.CenterFrequency": 2 * float(base.Transmit.CenterFrequency)}
    )
    assert float(s.SimulationParameters.GridSize) == pytest.approx(
        float(base.SimulationParameters.GridSize) / 2
    )
    assert float(base.Transmit.CenterFrequency) != float(s.Transmit.CenterFrequency)


# ------------------------------------------------------------------ overrides are simulated (B-337)


def _at(s, path: str):
    for name in path.split("."):
        s = getattr(s, name)
    return s


GAUSS = {"Microbubble.Type": "Gaussian"}


@pytest.mark.parametrize(
    "path, values, extra, seen",
    [
        ("Transmit.AcousticPressure", [1e5, 4e5], {},
         lambda s: -np.min(s.Transmit.PressureSignal)),
        ("Transmit.NumberOfCycles", [4, 8], {},
         lambda s: s.Transmit.VoltageSignal.size * s.Transmit.CenterFrequency / 250e6),
        ("Transmit.CenterFrequency", [2e6, 4e6], {},
         lambda s: 2 * 250e6 / s.Transmit.VoltageSignal.size),
        ("Transducer.NumberOfElements", [32, 64], {}, lambda s: s.Transmit.Delays.size),
        ("Medium.SpeedOfSound", [1480.0, 1500.0], {},
         lambda s: s.Medium.SpeedOfSoundMinimum
         / (1 - s.Medium.Inhomogeneity * s.Medium.InhomogeneityCutoff)),
        ("Microbubble.Distribution.MeanRadius", [1e-6, 2e-6], GAUSS,
         lambda s: s.Microbubble.Distribution.Radii.ravel()[
             np.argmax(s.Microbubble.Distribution.Probabilities)]),
    ],
)  # fmt: skip
def test_swept_value_is_the_simulated_one(tmp_path: Path, path, values, extra, seen) -> None:
    """The settings given to jobs.run hold signals and tables of the manifest's value."""
    base = apply_overrides(base_settings(), extra)  # complete: computed fields present
    runs = {}

    def run(settings, run_dir, **kw):
        runs[Path(run_dir).name] = settings
        return FakeRun()(settings, run_dir, **kw)

    sp = make_spec(base=base, grid={path: values}, random={}, random_samples=1, realizations=1)
    assert not run_sweep(sp, tmp_path, run_fn=run).failed
    for rec in read_manifest(tmp_path).samples:
        s = runs[Path(rec["group"]).name]
        assert float(seen(s)) == pytest.approx(rec["overrides"][path], rel=0.01)
        assert float(_at(s, path)) == rec["overrides"][path]


@pytest.mark.parametrize(
    "path, value, struct, field, want",
    [
        ("Transducer.Type", "L22-14v", "Transducer", "Pitch", 100e-6),
        ("Medium.Tissue", "Fat", "Medium", "SpeedOfSound", 1450.0),
        ("Medium.Vessel.Tissue", "Water", "Medium.Vessel", "Temperature", 293.0),
    ],
)
def test_swept_name_brings_its_values(path, value, struct, field, want) -> None:
    s = apply_overrides(base_settings(), {path: value})
    assert float(getattr(_at(s, struct), field)) == pytest.approx(want)


@pytest.mark.parametrize(
    "overrides",
    [
        {"Transmit.AcousticPressure": 2e5},  # the base's own value is fine
        {"Transmit.LateralFocus": 0.04, "Transmit.Angle": 5.0},
        {"Transmit.LateralFocus": float("inf")},
        {"Transducer.Type": "C1-6D", "Transducer.Radius": 0.06},
        {"Microbubble.Shell.Elasticity": 1.0, "Microbubble.Shell.InitialSurfaceTension": 0.02},
        {"Microbubble.Advanced": True, "Microbubble.Shell.Viscosity": 1e-9},
        {"Transducer.BandwidthLow": 1.2e6, "Transducer.BandwidthHigh": 4e6},
    ],
)
def test_simulated_overrides_are_accepted(overrides) -> None:
    s = apply_overrides(base_settings(), overrides)
    for path, v in overrides.items():
        assert _at(s, path) == v


def test_pdi_changes_the_size_table() -> None:
    a, b = (
        apply_overrides(base_settings(), {**GAUSS, "Microbubble.Distribution.PDI": v})
        for v in (3.0, 9.0)
    )

    def spread(s):
        d = s.Microbubble.Distribution
        r, w = d.Radii.ravel(), d.Probabilities.ravel() / d.Probabilities.sum()
        return np.sqrt(np.sum(w * (r - np.sum(r * w)) ** 2))

    assert spread(b) > 1.5 * spread(a)


@pytest.mark.parametrize(
    "overrides, check",
    [
        ({"Transducer.Type": "L22-14v", "Transducer.NumberOfElements": 32},
         lambda s: (s.Transducer.NumberOfElements, s.Transducer.Pitch) == (32, 100e-6)
         and s.Transmit.Delays.size == 32),
        # the old probe's own pitch, asked for explicitly
        ({"Transducer.Type": "L22-14v", "Transducer.Pitch": 295e-6},
         lambda s: s.Transducer.Pitch == 295e-6 and s.Transducer.NumberOfElements == 128),
        ({"Microbubble.Type": "Custom", "Microbubble.Distribution.Radii": [1e-6, 2e-6],
          "Microbubble.Distribution.Probabilities": [0.5, 0.5]},
         lambda s: s.Microbubble.Distribution.Radii.size == 2),
        ({"Transmit.DelayType": "Load delays", "Transmit.Delays": [1e-7] * 96},
         lambda s: np.all(s.Transmit.Delays == 1e-7)),
        ({"Transducer.ImpulseResponseType": "Load file",
          "Transducer.TransmitImpulseResponse": [0.0, 1.0, -1.0, 0.0]},
         lambda s: s.Transducer.TransmitImpulseResponse.size == 4
         and s.Transmit.PressureSignal.size == s.Transmit.VoltageSignal.size + 3),
        ({"Transmit.Type": "Custom (pressure)", "Transmit.AcousticPressure": 3e5,
          "Transmit.PressureSignal": [0.0, 1.0, -1.0, 0.0]},
         lambda s: np.allclose(s.Transmit.PressureSignal, [[0, 3e5, -3e5, 0]])),
    ],
)  # fmt: skip
def test_own_data_and_combined_overrides_in_any_order(overrides, check) -> None:
    for items in (list(overrides.items()), list(overrides.items())[::-1]):
        assert check(apply_overrides(base_settings(), dict(items)))


@pytest.mark.parametrize(
    "overrides, msg",
    [
        ({"Transmit.PressureSignal": [0.0, 1.0, -1.0]}, "PressureSignal: computed"),
        ({"Transmit.Delays": [1e-6] * 96}, "Delays: computed"),
        ({"Microbubble.Distribution.Radii": [1e-6, 2e-6]}, "Radii: computed"),
        ({"SimulationParameters.GridSize": 1e-4}, "GridSize: computed"),
        ({"Medium.SpeedOfSoundMaximum": 1700.0}, "SpeedOfSoundMaximum: computed"),
        ({"Transmit.MechanicalIndex": 0.4}, "MechanicalIndex: computed"),
        ({"Microbubble.Distribution.MeanRadius": 1e-6}, "changes nothing"),
        ({"Microbubble.Type": "BR-14"}, "changes nothing"),  # same table as SonoVue
        ({"Transmit.VoltageAmplitude": 20.0}, "changes nothing"),
        ({"Microbubble.Distribution.MeanRadius": 2.14e-6}, "changes nothing"),  # the base's
        ({"Microbubble.Distribution": {"MeanRadius": 1e-6, "PDI": 5.0}}, "group of fields"),
        ({"Transducer.CenterFrequency": 6e6}, "Transmit.CenterFrequency"),
        ({"Geometry.Domain.Manual": True}, "six limits"),
        ({"SimulationParameters.IndependentVariable": "Sampling rate"}, "SamplingRate"),
        ({"Transducer.Radius": 0.05}, "curved"),
        ({"Microbubble.Shell.Model": "Segers", "Microbubble.Shell.Elasticity": 1.0}, "Marmottant"),
        ({"Microbubble.Shell.Viscosity": 1e-9}, "Advanced"),
        ({"Transmit.DelayType": "No delays", "Transmit.LateralFocus": 0.04}, "No delays"),
    ],
)
@pytest.mark.filterwarnings("ignore::pyproteus.config.UnusedSettingWarning")
def test_overrides_that_would_not_be_simulated_are_refused(overrides, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        apply_overrides(base_settings(), overrides)


def test_derive_false_takes_values_as_given() -> None:
    from pyproteus.config import StaleSettingsError, update_derived_settings

    base = update_derived_settings(base_settings())
    s = apply_overrides(base, {"Microbubble.Number": 9}, derive=False)
    np.testing.assert_array_equal(s.Transmit.PressureSignal, base.Transmit.PressureSignal)
    for path, v in (("Transmit.AcousticPressure", 4e5), ("SimulationParameters.CFL", 0.2)):
        with pytest.raises(StaleSettingsError):
            apply_overrides(base, {path: v}, derive=False)
    both = {
        "Transmit.AcousticPressure": 4e5,
        "Transmit.PressureSignal": (2 * base.Transmit.PressureSignal).tolist(),
    }
    assert np.min(
        apply_overrides(base, both, derive=False).Transmit.PressureSignal
    ) == pytest.approx(-4e5)


def test_stale_base_is_refused_not_repaired() -> None:
    from pyproteus.config import StaleSettingsError

    s = base_settings()
    s.Transmit.PressureSignal = 3 * s.Transmit.PressureSignal  # own data, wrong type
    with pytest.raises(StaleSettingsError, match="PressureSignal"):
        apply_overrides(s, {"Transmit.NumberOfCycles": 4})


def test_refused_grid_value_stops_the_sweep_at_planning(tmp_path: Path) -> None:
    sp = make_spec(random={}, random_samples=1,
                   grid={"Transmit.CenterFrequency": [2e6, 3e6],
                         "Microbubble.Type": ["SonoVue", "BR-14"]})  # fmt: skip
    with pytest.raises(ValueError, match="changes nothing"):
        plan_sweep(sp, tmp_path / "d")
    assert not (tmp_path / "d").exists()
    with pytest.raises(ValueError, match="ground-truth file"):
        make_spec(ground_truth={"file": "gt.h5"}, realizations=1,
                  grid={"Microbubble.Distribution.MeanRadius": [1e-6]})  # fmt: skip


def test_point_settings_use_the_run_compat_and_pass_the_run_check(tmp_path: Path) -> None:
    from pyproteus.config import complete_settings

    sp = make_spec(grid={"Transmit.AcousticPressure": [1e5, 4e5]})
    s = sp.point_settings(0)
    assert s.compat == "native" and complete_settings(s) is s
    assert make_spec(run={"compat": "matlab"}).point_settings(0).compat == "matlab"
    with pytest.raises(ValueError, match="compat"):
        run_sweep(sp, tmp_path, run_fn=FakeRun(), compat="matlab")


def test_point_settings_frames() -> None:
    sp = make_spec()
    s = sp.point_settings(3, frames=6)
    assert float(s.Acquisition.NumberOfFrames) == 6
    assert float(s.Transmit.CenterFrequency) == sp.point(3).overrides["Transmit.CenterFrequency"]


def test_load_spec_toml(tmp_path: Path) -> None:
    save_settings_toml(base_settings(), tmp_path / "base.toml")
    (tmp_path / "s.toml").write_text(
        textwrap.dedent(
            """
            [sweep]
            base = "base.toml"
            seed = 3
            realizations = 2
            random_samples = 4

            [grid]
            "Transmit.CenterFrequency" = { linspace = [2e6, 3e6, 3] }

            [random]
            "Microbubble.Number" = { int_uniform = [2, 4] }

            [ground_truth]
            file = "gt.h5"

            [run]
            workers = 2
            """
        )
    )
    sp = load_spec(tmp_path / "s.toml")
    assert sp.n_points == 12 and sp.n_samples == 24
    assert sp.grid[0].values == (2e6, 2.5e6, 3e6)
    sp.validate()
    assert sp.path("gt.h5") == tmp_path / "gt.h5"
    # run-control options do not change the identity
    sp2 = load_spec(tmp_path / "s.toml")
    sp2.run["workers"] = 8
    assert sp.hash() == sp2.hash()
    sp2.run["compat"] = "matlab"
    assert sp.hash() != sp2.hash()
    h = sp.hash()
    (tmp_path / "gt.h5").write_bytes(b"12345")  # a ground-truth file appears / changes
    assert load_spec(tmp_path / "s.toml").hash() != h
    (tmp_path / "bad.toml").write_text('[sweep]\nbase = "base.toml"\nsedd = 1\n')
    with pytest.raises(ValueError, match="unknown \\[sweep\\] keys"):
        load_spec(tmp_path / "bad.toml")


# ------------------------------------------------------------------ ground truth


def test_concatenate_ground_truths() -> None:
    s = base_settings()
    s.Acquisition.NumberOfFrames = 2.0
    parts = [fake_gt(s, k) for k in range(3)]
    gt = concatenate_ground_truths(parts, [0, 1, 2])
    assert gt.positions.shape == (2, 6, 5, 3)
    np.testing.assert_array_equal(gt.positions[:, 2:4], parts[1].positions)
    assert np.all(np.diff(gt.acquisition_times[0]) > 0)
    assert gt.seeds["samples"] == [0, 1, 2]
    s.Microbubble.Number = 4.0
    with pytest.raises(ValueError, match="bubbles"):
        concatenate_ground_truths([parts[0], fake_gt(s, 9)], [0, 9])


# ------------------------------------------------------------------ manifest


def test_manifest_round_trip(tmp_path: Path) -> None:
    sp = make_spec()
    man = plan_sweep(sp, tmp_path)
    assert len(man.samples) == sp.n_samples == man.header["n_samples"]
    rec = man.samples[4]
    s = sp.samples()[4]
    assert rec["seeds"]["ground_truth"] == s.ground_truth_seed
    assert rec["frames"] == list(s.frames) and rec["point"] == s.point
    assert rec["overrides"] == sp.point(s.point).overrides
    assert "pyproteus" in man.header["versions"] and "cpu_count" in man.header["hardware"]
    assert "host" not in json.dumps(man.header["hardware"])
    assert man.counts == {"planned": sp.n_samples}
    append_status(tmp_path, [0, 1], "running")
    append_status(tmp_path, [0], "done", timing={"frames_s": 1.5})
    append_status(tmp_path, [1], "failed", error="x")
    with open(tmp_path / STATUS_FILE, "a") as f:
        f.write('{"sample": 2, "sta')  # torn line of a killed process
    append_status(tmp_path, [3], "done")  # must survive the torn line
    man = read_manifest(tmp_path)
    assert man.status(0) == "done" and man.samples[0]["timing"] == {"frames_s": 1.5}
    assert man.status(1) == "failed" and man.samples[1]["error"] == "x"
    assert man.status(2) == "planned" and man.status(3) == "done"
    # same spec: reused; another spec: refused
    assert plan_sweep(make_spec(), tmp_path).status(0) == "done"
    with pytest.raises(ValueError, match="another sweep spec"):
        plan_sweep(make_spec(seed=99), tmp_path)


# ------------------------------------------------------------------ running (mocked jobs.run)


def test_run_sweep_groups_and_resume(tmp_path: Path) -> None:
    sp = make_spec()
    fake = FakeRun()
    res = run_sweep(sp, tmp_path, run_fn=fake, workers=2)
    assert sorted(res.done) == list(range(sp.n_samples)) and not res.failed
    assert len(fake.calls) == sp.n_points  # one run (one transmit stage) per point
    call = fake.calls[1]
    assert call["seed"] == sp.point(1).medium_seed
    assert call["compat"] == "native" and call["workers"] == 2
    assert call["gt"] is None  # the sweep stores the group's ground truth first
    gt = read_ground_truth(call["run_dir"] / "ground_truth.h5")
    assert gt.n_frames == sp.realizations  # realisations concatenated along frames
    assert gt.seeds["samples"] == [s.ground_truth_seed for s in sp.samples_of(1)]
    np.testing.assert_array_equal(
        gt.positions[:, 1:2],
        fake_gt(sp.point_settings(1), sp.samples_of(1)[1].ground_truth_seed).positions,
    )
    man = read_manifest(tmp_path)
    assert man.counts == {"done": sp.n_samples}
    assert man.samples[0]["timing"] == {"frames_s": 1.0, "shared_share_s": 4.0 / 3}
    # resume: nothing recomputed
    res2 = run_sweep(sp, tmp_path, run_fn=fake)
    assert len(fake.calls) == sp.n_points and sorted(res2.skipped) == list(range(sp.n_samples))


def test_run_sweep_failure_then_resume(tmp_path: Path) -> None:
    sp = make_spec()
    calls = []

    def gt_fn(settings, seed):
        calls.append(seed)
        return fake_gt(settings, seed)

    sp.ground_truth = gt_fn
    res = run_sweep(sp, tmp_path, run_fn=FakeRun(fail_points={"p0001"}))
    assert sorted(res.failed) == [s.index for s in sp.samples_of(1)]
    man = read_manifest(tmp_path)
    assert man.status(3) == "failed" and "boom" in man.samples[3]["error"]
    n_gt = len(calls)
    fake = FakeRun()
    res = run_sweep(sp, tmp_path, run_fn=fake)
    assert sorted(res.done) == [s.index for s in sp.samples_of(1)]
    assert [c["run_dir"].name for c in fake.calls] == ["p0001"]
    assert len(calls) == n_gt  # stored ground truth reused, not redrawn
    assert read_manifest(tmp_path).counts == {"done": sp.n_samples}
    with pytest.raises(RuntimeError, match="boom"):
        run_sweep(make_spec(seed=5), tmp_path / "other", run_fn=FakeRun({"p0000"}), fail_fast=True)


def test_run_sweep_points_subset_and_checks(tmp_path: Path) -> None:
    sp = make_spec()
    fake = FakeRun()
    res = run_sweep(sp, tmp_path, run_fn=fake, points=[2])
    assert sorted(res.done) == [s.index for s in sp.samples_of(2)]
    assert read_manifest(tmp_path).counts["planned"] == sp.n_samples - sp.realizations
    with pytest.raises(IndexError):
        run_sweep(sp, tmp_path, run_fn=fake, points=[99])
    with pytest.raises(ValueError, match="seed"):
        run_sweep(make_spec(run={"seed": 1}), tmp_path / "x", run_fn=fake)
    bad = make_spec(ground_truth=_two_frames)
    res = run_sweep(bad, tmp_path / "y", run_fn=fake)
    man = read_manifest(tmp_path / "y")
    assert res.failed and "frames_per_sample" in man.samples[0]["error"]


def _two_frames(settings, seed):
    s = settings.model_copy(deep=True)
    s.Acquisition.NumberOfFrames = 2.0
    return fake_gt(s, seed)


def test_describe_counts() -> None:
    d = describe_sweep(make_spec(), cost=False)
    assert d == {
        "points": 4, "samples": 12, "groups": 4, "frames": 12, "realizations": 3,
        "frames_per_sample": 1,
    }  # fmt: skip


def test_cli_sweep_dry_run_and_status(tmp_path: Path, monkeypatch) -> None:
    import typer.testing

    from pyproteus.cli.main import app

    save_settings_toml(base_settings(), tmp_path / "base.toml")
    (tmp_path / "s.toml").write_text(
        '[sweep]\nbase = "base.toml"\nrealizations = 2\n'
        '[grid]\n"Transmit.CenterFrequency" = [2e6, 3e6]\n'
    )
    monkeypatch.setattr(
        "pyproteus.estimate.estimate_memory",
        lambda s, **k: (_ for _ in ()).throw(OSError("no geometry here")),
    )
    r = typer.testing.CliRunner().invoke(app, ["sweep", str(tmp_path / "s.toml"), "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "2 settings point(s) × 2 realisation(s) = 4 sample(s)" in r.output
    assert "cost estimate unavailable" in r.output
    sp = load_spec(tmp_path / "s.toml")
    sp.ground_truth = fake_gt
    run_sweep(sp, tmp_path / "ds", run_fn=FakeRun())
    r = typer.testing.CliRunner().invoke(app, ["sweep-status", str(tmp_path / "ds")])
    assert r.exit_code == 0 and "'done': 4" in r.output


def test_flow_ground_truth_is_seeded(tmp_path: Path) -> None:
    """``[ground_truth] flow``: the example pipe (VTU), a few bubbles, one frame."""
    pytest.importorskip("meshio")
    import importlib.util

    from pyproteus.dataset import make_ground_truth_fn

    path = Path(__file__).resolve().parents[2] / "examples" / "example_case.py"
    spec = importlib.util.spec_from_file_location("example_case", path)
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    case.write_pipe_geometry(tmp_path)
    s = case.tiny_settings(n_frames=1, n_bubbles=4, pulsing_scheme="Standard", derived=False)
    fn = make_ground_truth_fn(
        {"flow": "pipe/pipe.vtu", "velocity": "velocity"}, lambda p: tmp_path / p
    )
    a, b, c = fn(s, 1), fn(s, 1), fn(s, 2)
    assert a.positions.shape == (1, 1, 4, 3)
    np.testing.assert_array_equal(a.positions, b.positions)
    assert not np.array_equal(a.positions, c.positions)
    with pytest.raises(ValueError, match="exactly one"):
        make_ground_truth_fn({"flow": "x", "file": "y"})


def test_unknown_run_option_refused_before_planning(tmp_path: Path) -> None:
    def strict_run(settings, run_dir, *, ground_truth=None, seed=0, compat=None, workers=1):
        raise AssertionError("not reached")

    with pytest.raises(ValueError, match="unknown \\[run\\] options \\['bogus'\\]"):
        run_sweep(make_spec(run={"bogus": 1}), tmp_path / "d", run_fn=strict_run)
    assert not (tmp_path / "d").exists()
