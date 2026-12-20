"""CUDA constraints applied to learned proposals before collision truncation."""

import torch
import warp as wp

from .nedo.collision.dat import _init_projection_impl
from .nedo.warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _measure_edges(
    p: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    limit: wp.array[float],
    filter_weight: wp.array[float],
    count: wp.array[int],
    correction: wp.array[wp.vec3],
    weight: wp.array[wp.vec2],
    active: int,
):
    e = wp.tid()
    edge = edges[e]
    i, j = edge[0], edge[1]
    d = p[j] - p[i]
    length = wp.length(d)
    cap = wp.float32(0.0)
    change = wp.float32(0.0)
    if length > limit[e]:
        cap = 1.0 - limit[e] / length
        wp.atomic_add(count, i, 1)
        wp.atomic_add(count, j, 1)
    if active != 0 and length > 1.0e-10:
        # A translation, rotation or zero update produces no contribution.
        previous = wp.length(origin[j] - origin[i])
        change = filter_weight[e] * (1.0 - previous / length)
    correction[e] = d
    weight[e] = wp.vec2(cap, change)


@wp.func
def _relax(
    i: int,
    p: wp.array[wp.vec3],
    offsets: wp.array[int],
    incident: wp.array[wp.vec2i],
    inv_mass: wp.array[float],
    count: wp.array[int],
    correction: wp.array[wp.vec3],
    weight: wp.array[wp.vec2],
    strength: float,
    filter_active: int,
):
    wi = inv_mass[i]
    # With the strain filter off, only endpoints of overextended edges move.
    if wi == 0.0 or (filter_active == 0 and count[i] == 0):
        return
    # Sum small increments locally before adding to world-space coordinates.
    # Integer counts are the only atomics in this sweep. Each thread gathers
    # incident edges in a stable order and updates exactly one vertex.
    total = wp.vec3(0.0)
    for k in range(offsets[i], offsets[i + 1]):
        link = incident[k]
        j = link[0]
        e = link[1] >> 1
        w = weight[e]
        if w[0] > 0.0 or w[1] != 0.0:
            scale = w[1]
            if w[0] > 0.0:
                scale += w[0] * strength / float(wp.max(count[i], count[j]))
            # Opposite central impulses conserve free-pair momentum.
            if (link[1] & 1) != 0:
                scale = -scale
            total += correction[e] * (scale * wi / (wi + inv_mass[j]))
    p[i] = p[i] + total


@wp.kernel
def _relax_edges(
    p: wp.array[wp.vec3],
    offsets: wp.array[int],
    incident: wp.array[wp.vec2i],
    inv_mass: wp.array[float],
    count: wp.array[int],
    correction: wp.array[wp.vec3],
    weight: wp.array[wp.vec2],
    strength: float,
    filter_active: int,
):
    _relax(wp.tid(), p, offsets, incident, inv_mass, count, correction, weight, strength, filter_active)


@wp.kernel(grid_stride=False, module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _relax_and_project(
    reference: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_boxes: wp.array[wp.vec4i],
    fractions: wp.array[float],
    refresh: wp.array[wp.int32],
    stats: wp.array[wp.int32],
    n: int,
    offsets: wp.array[int],
    incident: wp.array[wp.vec2i],
    inv_mass: wp.array[float],
    count: wp.array[int],
    correction: wp.array[wp.vec3],
    weight: wp.array[wp.vec2],
    strength: float,
    filter_active: int,
):
    i = wp.tid()
    # All neighbor contributions are read from the edge buffers. The projection
    # reads only this thread's new position. Padded lanes join the warp reduction.
    if i < n:
        _relax(i, proposed, offsets, incident, inv_mass, count, correction, weight, strength, filter_active)
    _init_projection_impl(
        i, n, reference, proposed, origin, displacement, vert_boxes, fractions, refresh, stats
    )


class StrainLimiter:
    """One mass-weighted Jacobi sweep over the proposal before NeDO DAT."""

    def __init__(self, model, extension, strength, strain_filter=0.0):
        edges = model.edges.long()
        self.edge_count = len(edges)
        self.edges = from_torch(edges.int().contiguous(), dtype=wp.vec2i)
        self.limit = from_torch(model.rest_edge_length * (1.0 + extension if extension else float("inf")))
        self.inv_mass = torch.empty_like(model.vertex_mass)
        self.update_mask(model)
        self.mass = from_torch(self.inv_mass)
        self.active = bool(strain_filter)
        degree = torch.bincount(edges.ravel(), minlength=len(model.rest))
        slots = torch.argsort(edges.ravel(), stable=True)
        offsets = torch.cat((degree.new_zeros(1), degree.cumsum(0)))
        neighbors = edges.ravel()[slots ^ 1]
        self.offsets = from_torch(offsets.int())
        self.incident = from_torch(torch.stack((neighbors, slots), dim=1).int(), dtype=wp.vec2i)
        self.filter_weight = from_torch(strain_filter / degree[edges].amax(1).float())
        device = str(model.rest.device)
        self.count = wp.empty(len(model.rest), dtype=wp.int32, device=device)
        self.delta = wp.empty(len(edges), dtype=wp.vec3, device=device)
        self.weight = wp.empty(len(edges), dtype=wp.vec2, device=device)
        self.strength = strength

    def update_mask(self, model):
        self.inv_mass.copy_(torch.where(model.pinned, 0.0, model.vertex_mass.reciprocal()))

    def apply(self, positions, origin=None, *, project=False):
        p = from_torch(positions, dtype=wp.vec3)
        old = from_torch(origin, dtype=wp.vec3) if origin is not None else p
        stream = warp_stream(positions.device)
        self.count.zero_()
        wp.launch(
            _measure_edges,
            self.edge_count,
            [
                p,
                old,
                self.edges,
                self.limit,
                self.filter_weight,
                self.count,
                self.delta,
                self.weight,
                int(self.active and origin is not None),
            ],
            block_dim=64,
            stream=stream,
        )
        args = [
            self.offsets,
            self.incident,
            self.mass,
            self.count,
            self.delta,
            self.weight,
            self.strength,
            int(self.active and origin is not None),
        ]
        if project:
            return _relax_and_project, args
        wp.launch(
            _relax_edges,
            len(positions),
            [p, *args],
            block_dim=32,
            stream=stream,
        )
