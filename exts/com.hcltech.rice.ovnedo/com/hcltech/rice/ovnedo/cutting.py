"""Conforming world-space plane cuts for triangle and tetrahedral meshes."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Cut:
    """Use parents to transfer cell fields and interpolate() for nodal fields."""

    elements: np.ndarray
    parents: np.ndarray
    pairs: np.ndarray
    nodes: np.ndarray
    weight: np.ndarray
    source_count: int

    def interpolate(self, values):
        values = np.asarray(values)
        n = self.source_count
        if values.ndim == 0 or len(values) != n:
            raise ValueError(f"Expected {n} nodal values before the cut")
        # Original indices stay put. Only the new edge and seam nodes
        # need interpolation, even for a vector or matrix field.
        data = np.empty((len(self.nodes), *values.shape[1:]), dtype=np.result_type(values, self.weight))
        data[:n] = values
        a, b = values[self.nodes[n:].T]
        t = self.weight[n:].reshape((-1,) + (1,) * (a.ndim - 1))
        data[n:] = a + (b - a) * t
        return data

    def pins(self, indices):
        # A new point on a fixed edge inherits its boundary condition.
        mask = np.zeros(len(self.nodes), dtype=bool)
        n = self.source_count
        fixed = np.asarray(indices, dtype=np.intp)
        if np.any((fixed < 0) | (fixed >= n)):
            raise ValueError("Pinned node outside the original mesh")
        mask[fixed] = True
        a, b = self.nodes[n:].T
        mask[n:] = mask[a] & mask[b]
        return np.flatnonzero(mask).astype(np.int32)


def surface(tets):
    # Group by opposite corner so each index column is contiguous.
    corners = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    faces = tets.T[corners.T].reshape(3, -1).T
    stride = int(faces.max(initial=0)) + 1
    if stride > 1 << 21:
        _, first, n = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
        if np.any(n > 2):
            raise ValueError("A tetrahedral face has more than two incident cells")
        return faces[first[n == 1]]

    i, j, k = faces.T
    lo = np.minimum(np.minimum(i, j), k)
    hi = np.maximum(np.maximum(i, j), k)
    mid = i + j + k - lo - hi
    keys = (lo.astype(np.int64) * stride + mid) * stride + hi
    order = keys.argsort(kind="stable")
    keys = keys[order]
    if np.any(keys[2:] == keys[:-2]):
        raise ValueError("A tetrahedral face has more than two incident cells")
    # Retain the winding of each unpaired boundary face.
    single = np.ones(len(keys), dtype=bool)
    different = keys[1:] != keys[:-1]
    single[1:] = different
    single[:-1] &= different
    return faces[order[single]]


def split(points, elements, point, normal, tolerance=None):
    """Intersect the current shape. Keep the edge coordinates for the rest shape."""
    x = np.asarray(points, dtype=np.float64)
    cells = np.asarray(elements, dtype=np.int32)
    origin, n = np.asarray(point, dtype=float), np.asarray(normal, dtype=float)
    if origin.shape != (3,) or n.shape != (3,) or not np.isfinite([origin, n]).all():
        raise ValueError("Use finite world-space xyz coordinates for the cut plane")
    length = np.linalg.norm(n)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Choose a nonzero plane normal")
    n = n / length
    if tolerance is None:
        tolerance = 8 * np.finfo(np.float32).eps * np.ptp(x, axis=0).max()
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Use a finite nonnegative tolerance in metres")
    height = (x - origin) @ n
    sign = np.where(np.abs(height) <= tolerance, 0, np.sign(height)).astype(np.int8)
    signs = np.ascontiguousarray(sign[cells.T])
    low, high = signs.min(0), signs.max(0)
    if not (np.any(low < 0) and np.any(high > 0)):
        raise ValueError("Draw a line through the mesh to separate two sides")
    if np.any((low == 0) & (high == 0)):
        raise ValueError("Move the plane off the coplanar element")

    # Split every incident simplex in the same edge order. This preserves
    # winding and gives adjacent tetrahedra the same diagonal on a cut face.
    # Only intersected elements enter the loop (at most four edge passes).
    crossing = (low < 0) & (high > 0)
    source = np.flatnonzero(crossing)
    parts = cells[source]
    pairs = np.array(list(combinations(range(cells.shape[1]), 2)))
    ends = parts[:, pairs]
    cuts = sign[ends[:, :, 0]] * sign[ends[:, :, 1]] < 0
    i, j = np.sort(ends[cuts], axis=1).T
    keys, inverse = np.unique(i.astype(np.int64) * len(x) + j, return_inverse=True)
    a, b = np.divmod(keys, len(x))
    t = height[a] / (height[a] - height[b])
    if np.any((t <= 0) | (t >= 1)):
        raise ValueError("Move the cut away from a vertex or increase its tolerance")
    ids = np.full(cuts.shape, -1, dtype=np.int32)
    ids[cuts] = inverse.ravel()
    owners = np.arange(len(source))
    for slot in ids.argsort(axis=1).T[::-1]:
        edge = slot[owners]
        index = ids[owners, edge]
        left, right = pairs[edge].T
        rows = np.arange(len(parts))
        # After an earlier split a child may no longer contain this
        # edge. Original corners retain their slots in each child.
        hit = (index >= 0) & (parts[rows, left] < len(x)) & (parts[rows, right] < len(x))
        if not hit.any():
            break
        node = len(x) + index[hit]
        child = parts[hit]
        child[np.arange(len(child)), left[hit]] = node
        parts[rows[hit], right[hit]] = node
        parts = np.vstack((parts, child))
        owners = np.concatenate((owners, owners[hit]))

    # Each half owns its own nodes on the cut. Usually only the new
    # elements need remapping. Include untouched cells if a cut hits an
    # existing corner, which may be shared across the plane.
    uncut = np.flatnonzero(~crossing)
    parents = np.concatenate((uncut, source[owners])).astype(np.int32)
    sides = np.r_[sign, np.zeros(len(keys), dtype=np.int8)]
    result = np.vstack((cells[uncut], parts))
    pos = sides[parts].max(1) > 0
    affected = result[len(uncut) :]
    shared = np.arange(len(x), len(sides), dtype=np.int32)
    if (sign == 0).any():
        affected = result
        pos = np.r_[high[uncut] > 0, pos]
        used = np.zeros((2, len(sides)), dtype=bool)
        used[0, result[pos]] = True
        used[1, result[~pos]] = True
        shared = np.flatnonzero(used[0] & used[1]).astype(np.int32)
    if not len(shared):
        raise ValueError("The plane passes between disconnected pieces")
    remap = np.arange(len(sides), dtype=np.int32)
    remap[shared] = len(sides) + np.arange(len(shared))
    affected[pos] = remap[affected[pos]]
    pairs = np.column_stack((shared, remap[shared]))
    nodes = np.empty((len(sides) + len(shared), 2), dtype=np.int32)
    nodes[: len(x)] = np.arange(len(x), dtype=np.int32)[:, None]
    nodes[len(x) : len(sides)] = np.column_stack((a, b))
    nodes[len(sides) :] = nodes[shared]
    weight = np.zeros(len(nodes))
    weight[len(x) : len(sides)] = t
    weight[len(sides) :] = weight[shared]
    return Cut(result, parents, pairs, nodes, weight, len(x))
