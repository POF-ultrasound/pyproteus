"""Inlet preprocessing of the streamline module: ports of PROTEUS ``backpropagation.m``,
``filter_points.m``, ``get_probability_density.m`` and the helpers
``filter_points_proximity.m``, ``points_to_distribution.m``, ``smooth_distribution.m``
(Nathan Blanken, University of Twente, 2023, MIT).

The three PROTEUS scripts pick files with ``uigetfile`` and save ``.mat`` files; here they are
functions of arrays. The chain is

1. :func:`backpropagation`: bubbles started in the bulk are followed *against* the flow to
   the inlet; their end points sample the inlet surface;
2. :func:`filter_points`: keep the end points that lie on the inlet plane
   (and decide the inlet normal);
3. :func:`get_probability_density`: histogram, smooth and renormalise them into the
   inlet cell list that :func:`~pyproteus.flow.generate_streamlines` draws from.

Indices are 0-based; ``normal_axis`` is 0, 1 or 2 (MATLAB 1..3).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from pyproteus.flow._rng import Rng, as_rng
from pyproteus.flow.field import FlowField, GridFlowField, NegatedField
from pyproteus.flow.sampling import draw_start_position
from pyproteus.flow.streamlines import Integrator, integrate_field
from pyproteus.flow.vessel import (
    VesselGrid,
    VesselStruct,
    exit_vessel_fcn,
    get_step_size,
    get_vtu_indices,
)
from pyproteus.numerics import convn, matlab_round, ode23

__all__ = [
    "Backpropagation",
    "backpropagation",
    "filter_points",
    "filter_points_proximity",
    "get_probability_density",
    "points_to_distribution",
    "smooth_distribution",
]


# --------------------------------------------------------------------------
# backpropagation
# --------------------------------------------------------------------------


@dataclass
class Backpropagation:
    """Result of :func:`backpropagation` (the ``backpropagation_points.mat`` variables).

    ``points`` are the end points (N×3), ``t_end`` the end times, ``end_velocity`` the
    flow velocity estimate at the end (of the *reversed* flow, as PROTEUS), ``t_max`` the
    integration time; ``points_start`` the starting points; ``max_step`` the ODE step
    limit used (``None`` if not set).
    """

    points: np.ndarray
    t_end: np.ndarray
    end_velocity: np.ndarray
    t_max: float
    points_start: np.ndarray
    max_step: float | None = None


def _probe_velocity(field: FlowField, ye: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Mean velocity of the field at the axis neighbours (± ``reach``) of exit points ``ye`` that
    lie inside: stands in for the last-step finite difference of the serial ``ode23``."""
    acc = np.zeros_like(ye)
    cnt = np.zeros(ye.shape[0])
    for d in range(3):
        for sgn in (-1.0, 1.0):
            p = ye.copy()
            p[:, d] += sgn * reach[d]
            ins = field.inside(p, 0.0)
            acc[ins] += field.velocity(p[ins], 0.0)
            cnt += ins
    return acc / np.maximum(cnt, 1)[:, None]


def backpropagation(
    field: GridFlowField,
    *,
    n_streamlines: int = 10_000,
    velocity_percentile: float = 0.95,
    step_tolerance: float = 5.0,
    frame_rate: float = 250.0,
    number_of_frames: int = 5000,
    integrator: Integrator = "ode23",
    ode_options: Mapping[str, Any] | None = None,
    bulk: Any = None,
    rng: Rng | int | None = None,
) -> Backpropagation:
    """Follow ``n_streamlines`` bubbles started in the bulk backwards to the inlet
    (``backpropagation.m``).

    The reversed flow carries each bubble until it leaves the vessel or for
    ``Tmax = (number_of_frames - 1) / frame_rate``. ``max_step`` of the serial ``ode23`` is
    ``get_step_size(velocity_percentile, step_tolerance)`` as PROTEUS. ``integrator`` as
    :func:`~pyproteus.flow.integrate_field` (``"cell_crossing"`` needs no tolerance and is
    exact on the grid; the batch integrators only return the end point, so their
    ``end_velocity`` is the mean in-vessel velocity at the six neighbours of the exit point
    rather than the last finite-difference step of ``ode23``; only its direction is used).
    """
    bulk = field.vessel if bulk is None else bulk
    rng = as_rng(rng)
    t_max = (number_of_frames - 1) / frame_rate
    max_step = get_step_size(field.vessel, velocity_percentile, step_tolerance)
    rev = field.negated() if isinstance(field, GridFlowField) else NegatedField(field)
    opts = dict(ode_options or {})
    opts["MaxStep"] = max_step
    t_out = np.array([0.0, t_max])

    if integrator == "ode23":
        # one bubble at a time in MATLAB's order of draws; the last step gives the end velocity
        starts = np.zeros((n_streamlines, 3))
        pts = np.zeros((n_streamlines, 3))
        endv = np.zeros((n_streamlines, 3))
        tend = np.zeros(n_streamlines)
        grid = field.grid
        o = dict(opts)
        o["Events"] = lambda t, y: exit_vessel_fcn(t, y, grid)
        for k in range(n_streamlines):
            y0 = draw_start_position(1, bulk, rng)[0]
            res = ode23(lambda t, y: rev.velocity(y.reshape(1, 3), t)[0], t_out, y0, o)
            t, Y = np.asarray(res.t), np.asarray(res.y)
            starts[k], pts[k], tend[k] = y0, Y[-1], t[-1]
            if t.size > 1:
                endv[k] = (Y[-1] - Y[-2]) / (t[-1] - t[-2])
        return Backpropagation(pts, tend, endv, t_max, starts, max_step)

    starts = draw_start_position(n_streamlines, bulk, rng)
    res = integrate_field(
        rev, starts, t_out, integrator=integrator, ode_options=opts, max_step=max_step
    )
    exited = res.ie >= 0
    pts = np.where(exited[:, None], res.ye, res.y[:, -1])
    tend = np.where(exited, res.te, t_max)
    endv = np.zeros_like(pts)
    if exited.any():
        endv[exited] = _probe_velocity(rev, pts[exited], np.asarray(field.spacing))
    return Backpropagation(pts, tend, endv, t_max, starts, max_step)


# --------------------------------------------------------------------------
# filter_points
# --------------------------------------------------------------------------


def filter_points_proximity(points: ArrayLike, proximity: float) -> np.ndarray:
    """Drop the points whose nearest other point is farther than ``proximity``
    (``filter_points_proximity.m``; a k-d tree instead of the M×M distance matrix).

    A single point is kept (MATLAB compares ``NaN > proximity``). Coincident points
    are each other's neighbours at distance 0.
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[~np.isnan(pts).any(axis=1)]  # MATLAB's min skips NaN distances
    if pts.shape[0] < 2:
        return pts
    dist = cKDTree(pts).query(pts, k=2)[0][:, 1]
    return pts[~(dist > proximity)]


def _mode(values: np.ndarray) -> float:
    """MATLAB ``mode``: most frequent value, the smallest on ties."""
    u, c = np.unique(values, return_counts=True)
    return float(u[np.argmax(c)])


def _axis_normal(axis: int, sign: float) -> np.ndarray:
    n = np.zeros(3)
    n[axis] = sign
    return n


def filter_points(
    bp: Backpropagation,
    vessel: VesselStruct,
    grid: VesselGrid,
    inlet_diameter: float,
    inlet_normal: ArrayLike | None = None,
    proximity_factor: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Inlet points from the end points of the backpropagation (``filter_points.m``).

    Returns ``(points, inlet_normal)``. The inlet normal (a signed Cartesian unit
    vector) is first taken from the mean reversed end velocity; a given
    ``inlet_normal`` that differs is replaced with a warning (PROTEUS overwrites
    ``vtuProperties.inletNormal``); after the spatial filters it is estimated again from the
    axis with the least point spread (same sign) and replaced if different.
    """
    points, t_end, end_velocity = bp.points, bp.t_end, bp.end_velocity

    # METHOD 1: the major component of the mean reversed end velocity
    V = np.mean(-end_velocity, axis=0)
    axis = int(np.argmax(np.abs(V)))
    normal = _axis_normal(axis, np.sign(V[axis]))
    if inlet_normal is not None and not np.array_equal(
        normal, np.asarray(inlet_normal, dtype=float).ravel()
    ):
        warnings.warn("Inlet normal discrepancy. Overwriting new inlet normal.", stacklevel=2)
    # (without a given normal PROTEUS stores this one without a warning)

    # streamlines ended before Tmax reached the inlet; move back into the vessel by half a cell
    points = points[t_end < bp.t_max]
    points = points + 0.5 * vessel.cellsize * normal

    points = points[get_vtu_indices(points, grid) >= 0]

    maxdist = inlet_diameter * proximity_factor
    points = filter_points_proximity(points, maxdist)
    points = points[np.linalg.norm(points - points.mean(axis=0), axis=1) <= 2 * inlet_diameter]

    # METHOD 2: the axis along which the points spread least
    axis = int(np.argmin(np.std(points, axis=0, ddof=1)))
    new_normal = _axis_normal(axis, np.sign(V[axis]))
    if not np.array_equal(new_normal, normal):
        warnings.warn("Inlet normal discrepancy. Overwriting new inlet normal.", stacklevel=2)
    normal = new_normal

    # round onto the grid along the normal and keep the plane with most points
    idx = get_vtu_indices(points, grid)
    if (idx < 0).any():  # MATLAB errors on index 0
        raise ValueError("filter_points: a point left the vessel after filtering")
    points = points.copy()
    points[:, axis] = vessel.points[idx, axis]
    plane = _mode(points[:, axis])
    points = points[np.abs(points[:, axis] - plane) <= vessel.cellsize[axis] / 2]

    points = points[np.linalg.norm(points - points.mean(axis=0), axis=1) <= inlet_diameter]
    return points, normal


# --------------------------------------------------------------------------
# distribution
# --------------------------------------------------------------------------


def points_to_distribution(
    points: ArrayLike, grid: VesselGrid, normal_axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """2-D histogram of ``points`` on the grid plane they lie in (``points_to_distribution.m``).

    Returns ``(grid_coordinates, count)``: the bin centres (K×3, column-major order of the
    plane) and the counts as a 3-D array with a singleton axis ``normal_axis``. The plane is
    the grid layer nearest to the mean coordinate along the normal. Bins are the
    grid cells; the last bin is closed on the right (``histcounts2``).
    """
    pts = np.asarray(points, dtype=np.float64)
    axes = [grid.X, grid.Y, grid.Z]
    steps = [grid.dX, grid.dY, grid.dZ]
    edges = [np.append(a, a[-1] + h) - h / 2 for a, h in zip(axes, steps, strict=True)]

    i = int(matlab_round((pts[:, normal_axis].mean() - axes[normal_axis][0]) / steps[normal_axis]))
    if not 0 <= i < axes[normal_axis].size:
        raise IndexError("the points are outside the grid along the normal axis")
    centres = list(axes)
    centres[normal_axis] = axes[normal_axis][i : i + 1]
    in_plane = [d for d in range(3) if d != normal_axis]

    mx, my, mz = np.meshgrid(*centres, indexing="ij")
    coords = np.column_stack([mx.ravel(order="F"), my.ravel(order="F"), mz.ravel(order="F")])
    h, _, _ = np.histogram2d(
        pts[:, in_plane[0]], pts[:, in_plane[1]], bins=[edges[in_plane[0]], edges[in_plane[1]]]
    )
    shape = tuple(c.size for c in centres)
    return coords, h.reshape(shape, order="F")


def smooth_distribution(P: ArrayLike, conv_kernel_size: int, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a distribution on a plane stored as a 3-D array with a
    singleton axis (``smooth_distribution.m``): ``convn(P, kernel, 'same')``, renormalised
    to unit sum. The kernel is ``conv_kernel_size`` wide along the two plane axes."""
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 3:
        raise ValueError("P must be a 3-D array with one singleton axis")
    ones = [d for d in range(3) if P.shape[d] == 1]
    normal_axis = ones[0] if ones else 0
    if conv_kernel_size % 2 == 0:
        raise ValueError("conv_kernel_size must be odd")
    half = (conv_kernel_size - 1) // 2
    ax = [np.arange(-half, half + 1) if d != normal_axis else np.array([0]) for d in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    K = np.exp(-0.5 * (X**2 + Y**2 + Z**2) / sigma**2)
    K /= K.sum()
    out = convn(P, K, "same")
    return out / out.sum()


def get_probability_density(
    points: ArrayLike,
    vessel: VesselStruct,
    grid: VesselGrid,
    inlet_normal: ArrayLike,
    conv_kernel_size: int = 21,
    sigma: float = 3.0,
    nonzero_velocity: Literal["x_component", "any"] | None = None,
) -> VesselStruct:
    """Smooth inlet probability density from inlet points (``get_probability_density.m``).

    Histogram the points on the inlet plane, smooth with a Gaussian, mask to the vessel and
    renormalise. Returns the inlet as a :class:`VesselStruct` (``points`` of the cells with
    non-zero density and velocity, ``density``, ``cellsize`` with 0 along the normal).

    ``nonzero_velocity="x_component"`` reproduces PROTEUS, whose ``logical(velocities(ind))``
    indexes the N×3 velocity array linearly and so tests the **x component** only (Q-230):
    inlets whose flow is not along x lose their cells with ``v_x == 0``. ``"any"`` tests
    the speed. Default from the compat mode (D-41): ``"x_component"`` under ``"matlab"``,
    ``"any"`` under ``"native"``.
    """
    from pyproteus.config.compat import resolve

    nonzero_velocity = resolve("nonzero_velocity", nonzero_velocity)
    normal = np.asarray(inlet_normal, dtype=float).ravel()
    normal_axis = int(np.flatnonzero(normal)[0])
    grid_points, density = points_to_distribution(points, grid, normal_axis)
    density = smooth_distribution(density, conv_kernel_size, sigma)

    ind = get_vtu_indices(grid_points, grid)
    inside = ind >= 0
    density = density * inside.reshape(density.shape, order="F")
    density = density / density.sum()

    pts = grid_points[inside]
    dens = density.ravel(order="F")[inside]
    ind = ind[inside]
    vel = vessel.velocities[ind]
    moving = vel[:, 0] != 0 if nonzero_velocity == "x_component" else np.any(vel != 0, axis=1)
    pts, dens = pts[moving], dens[moving]
    keep = dens != 0
    pts, dens = pts[keep], dens[keep]
    dens = dens / dens.sum()

    cellsize = np.array(vessel.cellsize, dtype=float)
    cellsize[normal_axis] = 0.0
    return VesselStruct(points=pts, cellsize=cellsize, density=dens)
