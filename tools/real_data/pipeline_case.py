"""The full pipeline (geometry → streamlines → RF) on a small renal-tree case.

One case, run through MATLAB PROTEUS and pyproteus (used by ``tests/oracle/test_pipeline.py``
and the command line below)::

    PYTHONPATH=src:. python tools/real_data/pipeline_case.py <work_dir> [--no-embed] [--skip-matlab]

Steps (``PipelineCase``):

1. settings: MainGUI defaults with the renal tree geometry (rotation, STL), a small box of the
   vessel tree as the simulation region (``box`` m cube at ``box_center``), a 4-element
   transducer, low PPW;
2. ground truth: MATLAB ``generate_streamlines`` (``rng(flow_seed)``) and pyproteus
   ``generate_streamlines_from_folder(integrator="ode23", rng=MatlabRNG(flow_seed))``;
3. RF: MATLAB ``main_RF`` on the MATLAB ground truth, pyproteus ``main_RF`` on the pyproteus
   ground truth (HDF5, D-38).

Needs ``renal_tree/vtu.mat`` + ``maa.stl`` under ``PYPROTEUS_GEOMETRIES_PATH``
(``tools/fetch_geometries.py --vtu``).
"""

# ruff: noqa: E501
from __future__ import annotations

import dataclasses
import os
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tests.oracle.main_rf_case import Case, matlab_settings, write_local_paths
from tests.oracle.test_acoustic_grid import update_settings

from pyproteus.config import load_frame

#: lower-left cell of the vessel tree where ~25 % of the bubbles are (found with seed 5)
BOX_CENTER = (0.01317703, 0.00751481, 0.01100748)


@dataclass
class PipelineCase:
    """Settings of the small pipeline case (vessel frame positions in m)."""

    name: str = "renal_small"
    geometry: str = "renal_tree"
    flow_seed: int = 5
    seed: int = 7  # acoustic (medium draws)
    n_bubbles: int = 40
    n_frames: int = 2
    frame_rate: float = 250.0
    time_between_pulses: float = 1e-3
    scheme: str = "Pulse inversion"
    box: float = 4e-3
    box_center: tuple[float, float, float] = BOX_CENTER
    embed_vessel: bool = True
    n_el: int = 4
    element_height: float = 1.5e-3
    ppw: float = 3.0
    start_depth: float = 3e-3
    hybrid: bool = True
    n_interactions: int = 1
    #: folder holding ``<geometry>/`` (None: ``PYPROTEUS_GEOMETRIES_PATH``)
    geometries_path: Path | None = None
    transducer: str | None = None

    @property
    def gp(self) -> Path:
        root = self.geometries_path or geometries_root()
        assert root is not None, "set PYPROTEUS_GEOMETRIES_PATH"
        return Path(root)

    @property
    def n_seq(self) -> int:
        return {"Standard": 1, "Pulse inversion": 2}.get(self.scheme, 3)

    def acoustic_case(self) -> Case:
        return Case(
            name=self.name,
            n_el=self.n_el,
            element_height=self.element_height,
            ppw=self.ppw,
            start_depth=self.start_depth,
            diagonal=(self.box,) * 3,
            hybrid=self.hybrid,
            n_interactions=self.n_interactions,
            scheme=self.scheme,
            n_frames=self.n_frames,
            n_mb=self.n_bubbles,
            seed=self.seed,
            transducer=self.transducer,
        )


def geometries_root() -> Path | None:
    root = os.environ.get("PYPROTEUS_GEOMETRIES_PATH")
    return Path(root) if root else None


def have_geometry(name: str = "renal_tree") -> bool:
    root = geometries_root()
    return bool(root) and all(
        (root / name / f).is_file()  # type: ignore[operator]
        for f in ("vtu.mat", "inlet.mat", "GeometryProperties.mat", "maa.stl")
    )


def matlab_settings_file(eng: Any, oracle: Path, root: Path, case: PipelineCase) -> Path:
    """MATLAB settings struct of ``case`` saved as ``<root>/<name>.mat``."""
    gp = case.gp
    matlab_settings(eng, oracle, case.acoustic_case())
    c = case.box_center
    d = (case.box,) * 3
    eng.eval(
        textwrap.dedent(f"""
        S.Geometry = reset_geometry(struct('Folder','{case.geometry}'), struct('GeometriesPath','{gp}'));
        S.Geometry.BoundingBox.Diagonal = [{d[0]!r}; {d[1]!r}; {d[2]!r}];
        S.Geometry.startDepth = {case.start_depth!r};
        S.Geometry.Rotation = load(fullfile('{gp}','{case.geometry}','GeometryProperties.mat'),'Rotation').Rotation;
        S.Geometry.EmbedVessel = {str(case.embed_vessel).lower()};
        S.Geometry.BoundingBox.Center = [{c[0]!r}; {c[1]!r}; {c[2]!r}];
        S.Geometry.GeometriesPath = '{gp}';
        S.Acquisition.FrameRate = {case.frame_rate!r};
        S.Acquisition.TimeBetweenPulses = {case.time_between_pulses!r};
        """),
        nargout=0,
    )
    update_settings(eng, "S")
    f = root / f"{case.name}.mat"
    eng.eval(f"save('{f}', '-struct', 'S');", nargout=0)
    return f


def matlab_generate(eng: Any, root: Path, case: PipelineCase) -> Path:
    """MATLAB ``generate_streamlines`` on the settings in the workspace (``S``): the folder."""
    gp = case.gp
    out = root / "gt" / case.name
    out.parent.mkdir(parents=True, exist_ok=True)
    eng.eval(
        textwrap.dedent(f"""
        pyp_G__ = S.Geometry; pyp_G__.Folder = '{case.geometry}';
        pyp_P__.GeometriesPath = '{gp}'; pyp_P__.GroundTruthPath = '{out.parent}';
        rng({case.flow_seed}, 'twister');
        pyp_log__ = evalc("generate_streamlines(pyp_G__, S.Microbubble, S.Acquisition, pyp_P__, '{out.name}', false);");
        clear pyp_G__ pyp_P__ pyp_log__
        """),
        nargout=0,
    )
    return out


def read_matlab_gt(folder: Path, n_frames: int, n_pulses: int):
    """``(positions, velocities, radii, stream_numbers)`` as (pulses, frames, bubbles, …)."""
    pos, vel, rad, sn = [], [], [], []
    for m in range(1, n_frames + 1):
        tree = load_frame(folder, m, n_frames)
        pulses = [tree[f"Pulse{n}"] for n in range(1, n_pulses + 1)]
        pos.append([p["Points"] for p in pulses])
        vel.append([p["Velocity"] for p in pulses])
        rad.append([np.ravel(p["Radius"]) for p in pulses])
        sn.append([np.ravel(p["StreamNumber"]) for p in pulses])
    return tuple(np.swapaxes(np.asarray(a), 0, 1) for a in (pos, vel, rad, sn))


def python_generate(
    settings_file: Path, case: PipelineCase, *, integrator: str = "ode23", seed=None
):
    """pyproteus ground truth from the same settings (distribution, acquisition)."""
    from pyproteus.config import load_settings_mat as load_settings
    from pyproteus.flow import generate_streamlines_from_folder
    from pyproteus.numerics import MatlabRNG

    s = load_settings(settings_file)
    dist = s.Microbubble.Distribution
    if integrator == "ode23":
        rng = MatlabRNG(case.flow_seed)
    else:
        rng = case.flow_seed if seed is None else seed
    return generate_streamlines_from_folder(
        case.gp / case.geometry,
        n_bubbles=case.n_bubbles,
        n_pulses=case.n_seq,
        n_frames=case.n_frames,
        frame_rate=case.frame_rate,
        time_between_pulses=case.time_between_pulses,
        size_distribution=(np.ravel(dist.Probabilities), np.ravel(dist.Radii)),
        integrator=integrator,
        rng=rng,
    )


def ground_truth_errors(gt: Any, mat: tuple, cell: float = 6e-6) -> dict[str, Any]:
    """Per bubble: max position error (voxels) and whether the stream numbers agree."""
    mpos, _mvel, mrad, msn = mat
    err = np.linalg.norm(gt.positions - mpos, axis=-1) / cell  # (pulses, frames, bubbles)
    per = err.max(axis=(0, 1))
    same_sn = np.all(gt.stream_numbers == msn, axis=(0, 1))
    return {"err": per, "same_stream": same_sn, "radii_equal": np.array_equal(gt.radii, mrad)}


def local_paths_file(root: Path, oracle: Path, kt: Any, geometries: Path | None = None) -> Path:
    """``PROTEUS_LOCAL_PATHS`` as for the other oracle cases but with the real geometries folder."""
    f = write_local_paths(root, kt.KWAVE_MATLAB, kt.WRAPPER_DIR, oracle)
    gp = geometries or geometries_root()
    f.write_text(f.read_text().replace(str(oracle / "geometry_data"), str(gp)))
    return f


def python_rf(
    settings_file: Path, gt: Any, out: Path, case: PipelineCase, kt: Any, **kw: Any
) -> list:
    """pyproteus ``main_RF`` on a :class:`~pyproteus.io.GroundTruth` (written as HDF5)."""
    import warnings

    from pyproteus.acoustic import main_RF
    from pyproteus.io import write_ground_truth
    from pyproteus.io.frames import RFFile
    from pyproteus.numerics import MatlabRNG

    h5 = write_ground_truth(out / "gt.h5", gt) if hasattr(gt, "positions") else gt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rf = main_RF(
            settings_file,
            h5,
            out / "rf",
            rng=MatlabRNG(case.seed),
            binary_path=kt.WRAPPER,
            binary_env=kt.binary_env(),
            geometries_path=case.gp,
            verbose=False,
            **kw,
        )
    return list(RFFile(rf))


def replace(case: PipelineCase, **kw: Any) -> PipelineCase:
    return dataclasses.replace(case, **kw)


def rf_change(a: list, b: list, transmit: list[np.ndarray]) -> tuple[float, float]:
    """How far RF ``a`` is from RF ``b`` (lists of frames): ``max|a-b|`` relative to ``max|b|``
    and to the bubble part ``max|b - transmit|``, over frames and pulses."""
    tot, bub = [], []
    for fa, fb in zip(a, b, strict=True):
        for k, t in enumerate(transmit):
            x, y = np.asarray(fa.rf[k], float), np.asarray(fb.rf[k], float)
            tot.append(np.abs(x - y).max() / np.abs(y).max())
            bub.append(np.abs(x - y).max() / np.abs(y - t).max())
    return max(tot), max(bub)
