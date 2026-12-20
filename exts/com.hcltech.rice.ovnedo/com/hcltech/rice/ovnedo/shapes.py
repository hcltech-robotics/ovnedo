"""Rigid collision shapes shared by the USD reader and the NeDO solver."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

KINDS = {"box": 0, "sphere": 1, "capsule": 2, "plane": 3, "mesh": 4}


@dataclass(frozen=True)
class Collider:
    """Local pose in xyz + xyzw. Use body -1 for a static shape.

    Provide half extents for boxes, a radius for spheres, or a radius and
    cylinder half-height for capsules. Capsules and plane normals use local
    +Z. Mesh vertices are in local metres, with outward triangle winding.
    """

    body: int | str | None
    pose: Sequence[float]
    kind: str
    size: Sequence[float] = ()
    mesh: tuple | None = None

    def dimensions(self):
        count = {"box": 3, "sphere": 1, "capsule": 2, "plane": 0, "mesh": 0}.get(self.kind)
        if count is None or len(self.size) != count:
            raise ValueError(f"Unexpected collider type or size for {self.kind}")
        if count and (not np.isfinite(self.size).all() or min(self.size) <= 0):
            raise ValueError(f"Expected positive dimensions for {self.kind}")
        if (self.kind == "mesh") != (self.mesh is not None):
            raise ValueError("Only mesh shapes take a pair of vertex and index arrays")
        return [*self.size, *([0.0] * (3 - count))]


def closed_mesh(points, faces):
    """Verify a closed, consistently wound, non-degenerate triangle collider."""
    verts = np.ascontiguousarray(points, dtype=np.float32)
    tri = np.asarray(faces)
    if (
        verts.ndim != 2
        or verts.shape[1] != 3
        or not np.isfinite(verts).all()
        or tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or tri.min() < 0
        or tri.max() >= len(verts)
    ):
        raise ValueError("Invalid rigid mesh vertices or triangle indices")
    a, b, c = verts[tri].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    if (np.linalg.norm(normal, axis=1) <= 1.0e-12).any():
        raise ValueError("Degenerate rigid mesh triangle")
    edges = np.column_stack((tri.ravel(), np.roll(tri, 1, axis=1).ravel()))
    _, index, count = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if (count != 2).any() or np.bincount(
        index.ravel(), weights=np.sign(edges[:, 1].astype(np.int64) - edges[:, 0].astype(np.int64))
    ).any():
        raise ValueError("Use a closed, consistently oriented collider or request a convex hull")
    if ((a - verts.mean(0)) * normal).sum() < 0:
        tri = tri[:, [0, 2, 1]]
    return verts, np.ascontiguousarray(tri, dtype=np.int32)
