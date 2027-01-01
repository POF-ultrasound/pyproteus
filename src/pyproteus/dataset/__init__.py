"""Deep-learning datasets: parameter sweeps over settings (``pyproteus sweep``).

:class:`SweepSpec` (or a TOML spec, :func:`load_spec`) describes grid and random axes over
settings fields (MATLAB names); :func:`run_sweep` computes one :mod:`pyproteus.jobs` run
folder per settings point, whose frames are the point's samples (the k-Wave transmit run
is shared by them), and records every sample in a manifest (:func:`read_manifest`).
:class:`SweepDataset` reads the result (RF, DAS images, bubble positions);
``SweepDataset.torch()`` wraps it for PyTorch. Design: ``docs/dev/dataset-sweep.md``.
"""

from .groundtruth import concatenate_ground_truths, make_ground_truth_fn
from .manifest import Manifest, read_manifest
from .reader import OUTPUTS, SweepDataset, TorchSweepDataset
from .spec import Axis, Point, Sample, SweepSpec, apply_overrides, load_spec, spec_from_dict
from .sweep import SweepResult, beamform_group, describe_sweep, group_dir, plan_sweep, run_sweep

__all__ = [
    "OUTPUTS",
    "Axis",
    "Manifest",
    "Point",
    "Sample",
    "SweepDataset",
    "SweepResult",
    "SweepSpec",
    "TorchSweepDataset",
    "apply_overrides",
    "beamform_group",
    "concatenate_ground_truths",
    "describe_sweep",
    "group_dir",
    "load_spec",
    "make_ground_truth_fn",
    "plan_sweep",
    "read_manifest",
    "run_sweep",
    "spec_from_dict",
]
