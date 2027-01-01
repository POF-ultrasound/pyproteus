"""Run a simulation as independent, resumable jobs in one run folder (M5, D-28, D-40).

:func:`plan` splits a run into jobs (one per frame), :func:`run` computes them
in a run folder with a local pool of worker processes (one per GPU or per
group of CPU cores), and :func:`merge` joins the per-process RF files into
``rf.h5``. The readers (:func:`pyproteus.io.frames.open_rf`,
:func:`pyproteus.reconstruction.load_rf_data`, DAS) take the run folder too.
"""

from .folder import RunFolder, part_name
from .model import Job, Mode, RunResult, partition, plan
from .progress import read_progress
from .runner import merge, run

__all__ = [
    "Job",
    "Mode",
    "RunFolder",
    "RunResult",
    "merge",
    "part_name",
    "partition",
    "plan",
    "read_progress",
    "run",
]
