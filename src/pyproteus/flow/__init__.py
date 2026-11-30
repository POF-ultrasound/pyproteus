"""Flow module (M4): PROTEUS streamline path and the general mesh-flow engine.

PROTEUS path: grid flow data, random draws, :func:`generate_streamlines` and the
inlet preprocessing (ports of ``streamline-module``). General flow (D-33..D-38):
readers (:func:`read_flow_source`), placement, boundary, seeding and
:func:`generate_trajectories` on a :func:`load_flow` model.
"""

from pyproteus.flow.boundary import Boundary, Plane, boundary_faces, build_boundary
from pyproteus.flow.field import FlowField, GridFlowField, NegatedField, exit_event
from pyproteus.flow.mesh import Location, MeshFlowField, UnstructuredMesh
from pyproteus.flow.model import FlowModel, MeshSeriesField, load_flow
from pyproteus.flow.placement import Placement, rotation_matrix
from pyproteus.flow.preprocess import (
    Backpropagation,
    backpropagation,
    filter_points,
    filter_points_proximity,
    get_probability_density,
    points_to_distribution,
    smooth_distribution,
)
from pyproteus.flow.resample import resample_to_grid
from pyproteus.flow.sampling import draw_random_radii, draw_start_position, randi_weighted
from pyproteus.flow.seeding import InletInjector, bubble_count, uniform_in_volume
from pyproteus.flow.source import (
    FieldData,
    FieldMap,
    FlowSource,
    detect_field_names,
    read_flow_source,
)
from pyproteus.flow.streamlines import (
    acquisition_times,
    generate_streamlines,
    generate_streamlines_from_folder,
    integrate_field,
)
from pyproteus.flow.synthetic import SyntheticVessel, synthetic_pipe
from pyproteus.flow.timefield import TimeInterpolator
from pyproteus.flow.trajectories import Reentry, generate_trajectories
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
    "Backpropagation",
    "Boundary",
    "FieldData",
    "FieldMap",
    "FlowField",
    "FlowModel",
    "FlowSource",
    "GridFlowField",
    "InletInjector",
    "Location",
    "MeshFlowField",
    "MeshSeriesField",
    "NegatedField",
    "Placement",
    "Plane",
    "Reentry",
    "SyntheticVessel",
    "TimeInterpolator",
    "UnstructuredMesh",
    "VesselGrid",
    "VesselStruct",
    "acquisition_times",
    "backpropagation",
    "boundary_faces",
    "bubble_count",
    "build_boundary",
    "build_vessel",
    "detect_field_names",
    "draw_random_radii",
    "draw_start_position",
    "exit_event",
    "exit_vessel_fcn",
    "filter_points",
    "filter_points_proximity",
    "generate_streamlines",
    "generate_streamlines_from_folder",
    "generate_trajectories",
    "get_probability_density",
    "get_step_size",
    "get_velocity",
    "get_vtu_indices",
    "integrate_field",
    "load_flow",
    "load_vessel_data",
    "points_to_distribution",
    "randi_weighted",
    "read_flow_source",
    "resample_to_grid",
    "rotation_matrix",
    "smooth_distribution",
    "synthetic_pipe",
    "uniform_in_volume",
]
