"""Streamline module (M4): flow data on a Cartesian grid and the random draws.

Ports of the PROTEUS ``streamline-module/private`` helpers. ``generate_streamlines``
and the inlet preprocessing come on top of these.
"""

from pyproteus.flow.field import FlowField, GridFlowField, exit_event
from pyproteus.flow.mesh import Location, MeshFlowField, UnstructuredMesh
from pyproteus.flow.resample import resample_to_grid
from pyproteus.flow.sampling import draw_random_radii, draw_start_position, randi_weighted
from pyproteus.flow.source import FieldData, FlowSource, read_flow_source
from pyproteus.flow.synthetic import SyntheticVessel, synthetic_pipe
from pyproteus.flow.timefield import TimeInterpolator
from pyproteus.flow.vessel import (
    VesselGrid,
    VesselStruct,
    build_vessel,
    exit_vessel_fcn,
    get_step_size,
    get_velocity,
    get_vtu_indices,
    load_vessel_data,
)

__all__ = [
    "FieldData",
    "FlowField",
    "FlowSource",
    "GridFlowField",
    "Location",
    "MeshFlowField",
    "SyntheticVessel",
    "TimeInterpolator",
    "UnstructuredMesh",
    "VesselGrid",
    "VesselStruct",
    "build_vessel",
    "draw_random_radii",
    "draw_start_position",
    "exit_event",
    "exit_vessel_fcn",
    "get_step_size",
    "get_velocity",
    "get_vtu_indices",
    "load_vessel_data",
    "randi_weighted",
    "read_flow_source",

    "resample_to_grid",

    "synthetic_pipe",
]
