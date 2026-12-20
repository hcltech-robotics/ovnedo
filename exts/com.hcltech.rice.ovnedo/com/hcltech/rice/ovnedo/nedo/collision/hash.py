# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
"""Fixed-capacity CUDA collision queries for triangular and tetrahedral boundaries."""

from dataclasses import replace

import torch
import triton

from ..config import SolverConfig
from ..state import ContactPairs
from .counting import CountingEngine


class GridQuery:
    def __init__(self, detector, positions, radius, epsilon, capacities):
        model = detector.model
        self.positions = positions.contiguous().clone()
        self.radius = radius
        self.epsilon = epsilon
        faces = model.faces.int().contiguous()
        edges = model.edges.int().contiguous()
        # Avoid reserving more contacts than there are distinct pairs on
        # a small mesh. Keep explicit reserves and any retry allocations.
        nv, nf, ne = len(positions), len(faces), len(edges)
        vt_cap = max(capacities[0], min(max(nv * 64, 131072), 4_194_304, nv * nf))
        ee_cap = max(capacities[1], min(max(ne * 64, 262144), 8_388_608, ne * (ne - 1) // 2))
        self.capacities = vt_cap, ee_cap
        filters = getattr(detector, "_counting_filters", None)
        self.counting = CountingEngine(
            positions,
            faces,
            edges,
            model.vertex_triangle_filter,
            model.edge_edge_filter,
            radius,
            epsilon,
            self.capacities,
            cached_filters=filters,
        )
        if filters is None:
            detector._counting_filters = (self.counting.vt_flt, self.counting.ee_flt)
        self.calculate = self.counting.bind(self.positions, detector.edge_launch)

    def run(self, positions):
        self.positions.copy_(positions)
        self.calculate()
        vt_cand, ee_cand, vt, ee = self.counting.scalars[2:6].tolist()
        limit = self.counting.cand_cap
        vt_required = vt_cand if vt_cand > limit else vt
        ee_required = ee_cand if ee_cand > limit else ee
        return vt, vt_required, ee, ee_required


class Detector:
    """Cache the query and size the collision buffers during initialization."""

    def __init__(self, model, config: SolverConfig):
        self.model = model
        self.config = config
        self.edge_launch = None
        self.query = None
        self.query_key = None

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None):
        eps = self.config.edge_eps if edge_eps is None else edge_eps
        key = (radius, eps, positions.device, positions.shape)
        if key != self.query_key:
            capacities = self.config.grid_row_reserve or (0, 0)
            self.query = GridQuery(self, positions, radius, eps, capacities)
            self.query_key = key
        query = self.query
        vt, vt_max, ee, ee_max = query.run(positions)
        if vt_max > query.capacities[0] or ee_max > query.capacities[1]:
            sizes = tuple(
                max(cap, triton.next_power_of_2(size))
                for cap, size in zip(query.capacities, (vt_max, ee_max))
            )
            query = GridQuery(self, positions, radius, eps, sizes)
            self.query = query
            vt, vt_max, ee, ee_max = query.run(positions)
        if vt_max > query.capacities[0] or ee_max > query.capacities[1]:
            raise RuntimeError("Contact query exceeded the enlarged buffers")
        return query.counting.pairs(vt, ee)

    @torch.no_grad()
    def exclude_rest_contacts(self, radius: float, seam=None):
        pairs = Detector(self.model, self.config).detect(self.model.rest, radius)
        nf, ne = len(self.model.faces), len(self.model.edges)
        vertices, faces = pairs.vertex_ids.long(), pairs.face_ids.long()
        ea, eb = pairs.edge_a.long(), pairs.edge_b.long()
        if seam is not None:
            # Suppress only pre-existing pairs incident on a cut. Remote
            # layers retain their original self-contact behavior.
            if hasattr(self, "surface_ids"):
                seam = seam[self.surface_ids]
            vt_mask = seam[vertices] | seam[self.model.faces[faces]].any(1)
            vertices, faces = vertices[vt_mask], faces[vt_mask]
            edge_mask = seam[self.model.edges].any(1)
            ee_mask = edge_mask[ea] | edge_mask[eb]
            ea, eb = ea[ee_mask], eb[ee_mask]
        vt = vertices * nf + faces
        ee = torch.cat((ea * ne + eb, eb * ne + ea))
        self.model = replace(
            self.model,
            vertex_triangle_filter=torch.cat((self.model.vertex_triangle_filter, vt)).unique(sorted=True),
            edge_edge_filter=torch.cat((self.model.edge_edge_filter, ee)).unique(sorted=True),
        )


class SurfaceDetector(Detector):
    """Run contact queries only on boundary vertices of a tetrahedral mesh."""

    def __init__(self, model, config: SolverConfig | None = None):
        ids = model.faces.unique()
        local = torch.full((len(model.rest),), -1, dtype=torch.long, device=ids.device)
        local[ids] = torch.arange(len(ids), device=ids.device)
        keys, nf = model.vertex_triangle_filter, len(model.faces)
        local_vt = (local[keys // nf] * nf + keys % nf).sort().values
        surface_model = replace(
            model,
            rest=model.rest[ids].contiguous(),
            faces=local[model.faces].contiguous(),
            edges=local[model.edges].contiguous(),
            vertex_triangle_filter=local_vt,
        )
        super().__init__(surface_model, config)
        self.surface_ids = ids.to(torch.int32).contiguous()
        rest_radius = self.config.rest_exclusion_radius
        if rest_radius > 0.0:
            self.exclude_rest_contacts(rest_radius)

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None) -> ContactPairs:
        surface = positions[self.surface_ids]
        pairs = super().detect(surface, radius, edge_eps=edge_eps)
        return ContactPairs(
            self.surface_ids[pairs.vertex_ids],
            pairs.face_ids,
            pairs.edge_a,
            pairs.edge_b,
            bucket_ends=pairs.bucket_ends,
            bucket_radius=pairs.bucket_radius,
        )
