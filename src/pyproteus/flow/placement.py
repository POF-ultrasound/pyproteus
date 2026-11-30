"""Placement of a flow solution in the simulation frame, and unit scaling (D-33).

CFD results come in their own frame and units (SimVascular: cm, cm/s, dyn/cm²;
OpenFOAM incompressible: m, m/s and kinematic pressure p/ρ). A
:class:`Placement` maps them to the acquisition frame in SI units, the same way
``define_medium`` places a vessel STL (``Geometry.STLunit``, ``BoundingBox.Center``,
``Rotation``, ``Center``; :func:`pyproteus.geometry.place_vessel_mesh`)::

    x_sim = R (length_scale * x_file - origin) + center
    v_sim = velocity_scale * R v_file
    p_sim = pressure_scale * p_file + pressure_offset
    t_sim = time_scale * t_file

so a flow mesh and the vessel STL placed with the same settings coincide.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["Placement", "rotation_matrix"]


def rotation_matrix(angles: ArrayLike, order: str = "xyz", degrees: bool = True) -> np.ndarray:
    """Rotation matrix of extrinsic rotations about the axes in ``order``.

    ``rotation_matrix([a, b, c], "xyz")`` rotates by ``a`` about x, then ``b``
    about the fixed y axis, then ``c`` about the fixed z axis
    (``R = Rz(c) Ry(b) Rx(a)``), for column vectors.
    """
    ang = np.asarray(angles, dtype=np.float64).ravel()
    if ang.size != len(order) or set(order) - set("xyz"):
        raise ValueError(f"need one angle per axis in {order!r}, got {ang.size}")
    if degrees:
        ang = np.deg2rad(ang)
    r = np.eye(3)
    for a, ax in zip(ang, order, strict=True):
        c, s = np.cos(a), np.sin(a)
        i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[ax]
        m = np.eye(3)
        m[i, i] = m[j, j] = c
        m[i, j], m[j, i] = -s, s
        r = m @ r
    return r


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if isinstance(obj, Mapping) and n in obj:
            return obj[n]
        if not isinstance(obj, Mapping) and getattr(obj, n, None) is not None:
            return getattr(obj, n)
    return default


@dataclass(frozen=True)
class Placement:
    """Frame and units of a flow solution (see the module docstring).

    ``origin`` is in metres (after ``length_scale``) or ``"bbox_center"`` (the
    centre of the scaled mesh bounding box, as ``BoundingBox.Center``).
    ``rotation`` is a 3×3 matrix (column vectors) or three angles in degrees
    about x, y, z (:func:`rotation_matrix`). ``velocity_scale`` defaults to
    ``length_scale / time_scale`` (consistent units).
    """

    length_scale: float = 1.0
    origin: Any = field(default_factory=lambda: np.zeros(3))
    rotation: Any = field(default_factory=lambda: np.eye(3))
    center: Any = field(default_factory=lambda: np.zeros(3))
    velocity_scale: float | None = None
    pressure_scale: float = 1.0
    pressure_offset: float = 0.0
    time_scale: float = 1.0

    def __post_init__(self) -> None:
        r = np.asarray(self.rotation, dtype=np.float64)
        if r.size == 3:
            r = rotation_matrix(r)
        r = r.reshape(3, 3)
        if not np.allclose(r @ r.T, np.eye(3), atol=1e-9) or np.linalg.det(r) < 0:
            raise ValueError("rotation must be a proper rotation matrix")
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "center", np.asarray(self.center, dtype=float).reshape(3))
        if not (isinstance(self.origin, str) and self.origin == "bbox_center"):
            object.__setattr__(self, "origin", np.asarray(self.origin, dtype=float).reshape(3))
        for name in ("length_scale", "time_scale"):
            if not float(getattr(self, name)) > 0:
                raise ValueError(f"{name} must be positive")

    # ---------------------------------------------------------------- builders
    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | Any | None) -> Placement:
        """From a mapping or object with snake_case or MATLAB-style names.

        Accepted: ``length_scale``/``LengthScale``/``Scale``/``STLunit``, ``origin``/
        ``Origin``, ``rotation``/``Rotation``, ``center``/``Center``,
        ``velocity_scale``/``VelocityScale``, ``pressure_scale``/``PressureScale``,
        ``pressure_offset``/``PressureOffset``, ``time_scale``/``TimeScale``.
        """
        if settings is None:
            return cls()
        if isinstance(settings, Placement):
            return settings
        kw: dict[str, Any] = {}
        for key, names in {
            "length_scale": ("length_scale", "LengthScale", "Scale", "STLunit"),
            "origin": ("origin", "Origin"),
            "rotation": ("rotation", "Rotation"),
            "center": ("center", "Center"),
            "velocity_scale": ("velocity_scale", "VelocityScale"),
            "pressure_scale": ("pressure_scale", "PressureScale"),
            "pressure_offset": ("pressure_offset", "PressureOffset"),
            "time_scale": ("time_scale", "TimeScale"),
        }.items():
            v = _get(settings, *names)
            if v is not None:
                kw[key] = (
                    v
                    if key in ("origin", "rotation", "center")
                    else float(np.asarray(v).ravel()[0])
                )
        return cls(**kw)

    @classmethod
    def from_geometry(cls, geometry: Any, **kwargs: Any) -> Placement:
        """The placement ``define_medium`` gives the vessel STL of a PROTEUS ``Geometry``
        (``STLunit``, ``BoundingBox.Center``, ``Rotation``, ``Center``)."""
        bbox = _get(geometry, "BoundingBox")
        origin = _get(bbox, "Center") if bbox is not None else None
        rot = _get(geometry, "Rotation")
        return cls(
            length_scale=float(np.asarray(_get(geometry, "STLunit", default=1.0)).ravel()[0]),
            origin=np.zeros(3) if origin is None else origin,
            rotation=np.eye(3) if rot is None else rot,
            center=_get(geometry, "Center", default=np.zeros(3)),
            **kwargs,
        )

    # ------------------------------------------------------------------ apply
    @property
    def vscale(self) -> float:
        if self.velocity_scale is not None:
            return float(self.velocity_scale)
        return float(self.length_scale) / float(self.time_scale)

    def resolve(self, points: ArrayLike) -> Placement:
        """A copy with ``origin="bbox_center"`` replaced by its value for ``points``."""
        if not isinstance(self.origin, str):
            return self
        p = np.asarray(points, dtype=float) * float(self.length_scale)
        o = 0.5 * (p.min(axis=0) + p.max(axis=0))
        return Placement(**{**self.__dict__, "origin": o})

    def apply_points(self, points: ArrayLike) -> np.ndarray:
        if isinstance(self.origin, str):
            return self.resolve(points).apply_points(points)
        p = np.asarray(points, dtype=float) * float(self.length_scale) - self.origin
        return np.einsum("ij,nj->ni", self.rotation, p) + self.center

    def inverse_points(self, points: ArrayLike) -> np.ndarray:
        if isinstance(self.origin, str):
            raise ValueError("resolve() the placement before inverting it")
        p = np.einsum("ji,nj->ni", self.rotation, np.asarray(points, dtype=float) - self.center)
        return (p + self.origin) / float(self.length_scale)

    def apply_vectors(self, v: ArrayLike) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        return (
            np.einsum("ij,nj->ni", self.rotation, v.reshape(-1, 3)).reshape(v.shape) * self.vscale
        )

    def apply_pressure(self, p: ArrayLike) -> np.ndarray:
        return np.asarray(p, dtype=float) * float(self.pressure_scale) + float(self.pressure_offset)

    def apply_times(self, t: ArrayLike) -> np.ndarray:
        return np.asarray(t, dtype=float) * float(self.time_scale)

    def to_dict(self) -> dict[str, Any]:
        """JSON-able settings (for the ground-truth file)."""
        o = self.origin if isinstance(self.origin, str) else self.origin.tolist()
        return {
            "length_scale": float(self.length_scale),
            "origin": o,
            "rotation": self.rotation.tolist(),
            "center": self.center.tolist(),
            "velocity_scale": self.vscale,
            "pressure_scale": float(self.pressure_scale),
            "pressure_offset": float(self.pressure_offset),
            "time_scale": float(self.time_scale),
        }
