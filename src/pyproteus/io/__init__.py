"""Input/output: frozen MATLAB reference data (HDF5 format + pooch registry)."""

from .groundtruth import (
    GroundTruth,
    GroundTruthFile,
    export_matlab_frames,
    read_ground_truth,
    write_ground_truth,
)
from .reference import ReferenceDataUnavailable, ReferenceHashMismatch, fetch, load, registry
from .reference_format import (
    FunctionHandle,
    MatlabString,
    Reference,
    ReferenceFormatError,
    StructArray,
    read_reference,
    write_reference,
)

__all__ = [
    "FunctionHandle",
    "GroundTruth",
    "GroundTruthFile",
    "MatlabString",
    "Reference",
    "ReferenceDataUnavailable",
    "ReferenceFormatError",
    "ReferenceHashMismatch",
    "StructArray",
    "export_matlab_frames",
    "fetch",
    "load",
    "read_ground_truth",
    "read_reference",
    "registry",
    "write_ground_truth",
    "write_reference",
]
