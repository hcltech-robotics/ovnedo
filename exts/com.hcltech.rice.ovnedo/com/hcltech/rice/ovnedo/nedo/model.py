# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .collision.topology import contact_filter_keys, mesh_topology
from .config import Material, PhysicsConfig, TetMaterial


@dataclass
class Model:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    bending_indices: torch.Tensor
    bending_weight: torch.Tensor
    dm_inverse: torch.Tensor
    face_area: torch.Tensor
    vertex_mass: torch.Tensor
    rest_edge_length: torch.Tensor
    pinned: torch.Tensor
    vertex_triangle_filter: torch.Tensor
    edge_edge_filter: torch.Tensor
    material: Material
    config: PhysicsConfig
    tets: torch.Tensor | None = None
    tet_dm_inverse: torch.Tensor | None = None
    tet_volume: torch.Tensor | None = None
    tet_material: TetMaterial | None = None
    graph_edges: torch.Tensor | None = None


class ModelBuilder:
    """Precompute cloth rest geometry, topology, and collision filters for reusable Model builds."""

    def __init__(self, rest, faces, *, pinned=None):
        self.rest = rest
        self.faces = faces
        self.pinned = pinned

    def build(self, material, config, *, cut_pairs=None, self_contact=True) -> Model:
        geometry, vertex_area, hinge_length = self._build_geometry()
        vt_filter, ee_filter = contact_filter_keys(
            geometry["faces"], geometry["edges"], len(self.rest), cut_pairs, enabled=self_contact
        )
        return Model(
            **geometry,
            vertex_mass=vertex_area * material.density,
            bending_weight=material.edge_ke * hinge_length,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=material,
            config=config,
        )

    def _build_geometry(self):
        rest = self.rest.detach().clone()
        faces = self.faces.to(device=rest.device, dtype=torch.long).clone()
        triangles = rest[faces]
        first = triangles[:, 1] - triangles[:, 0]
        second = triangles[:, 2] - triangles[:, 0]
        cross = torch.cross(first, second, dim=-1)
        area = 0.5 * cross.norm(dim=-1)
        if (area <= 1e-12).any():
            raise ValueError("rest triangles must have positive area")

        basis0 = F.normalize(first, dim=-1)
        basis1 = F.normalize(torch.cross(F.normalize(cross, dim=-1), basis0, dim=-1), dim=-1)
        dm = torch.stack((basis0, basis1), dim=-2) @ torch.stack((first, second), dim=-1)

        vertex_area = rest.new_zeros(len(rest))
        for corner in range(3):
            vertex_area.index_add_(0, faces[:, corner], area / 3)

        edges, face_pairs, shared_edges = mesh_topology(faces)
        hinge_faces = faces[face_pairs]
        opposite = hinge_faces[
            (hinge_faces != shared_edges[:, None, :1]) & (hinge_faces != shared_edges[:, None, 1:])
        ].reshape(-1, 2)
        bending_indices = torch.cat((opposite, shared_edges), dim=-1)
        hinge_length = (rest[shared_edges[:, 1]] - rest[shared_edges[:, 0]]).norm(dim=-1)

        if self.pinned is None:
            pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            pinned = self.pinned.to(device=rest.device, dtype=torch.bool).clone()

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": bending_indices,
            "dm_inverse": torch.linalg.inv(dm),
            "face_area": area,
            "rest_edge_length": (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1),
            "pinned": pinned,
        }
        return geometry, vertex_area, hinge_length


def _unique_edges(cells: torch.Tensor) -> torch.Tensor:
    # Mesh indices fit in int32. Sorting one key per edge keeps the same
    # lexicographic order without a row-wise sort and deduplication.
    n = cells.shape[1]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    i, j = cells[:, pairs].unbind(-1)
    key = ((torch.minimum(i, j) << 32) | torch.maximum(i, j)).unique()
    return torch.stack((key >> 32, key & 0xFFFFFFFF), dim=1)


class TetModelBuilder:
    """Precompute tetrahedral rest geometry, surface topology, and collision filters."""

    def __init__(self, rest, tets, *, pinned=None):
        self.rest = rest
        self.tets = tets
        self.pinned = pinned

    def build(self, material, config, *, cut_pairs=None, self_contact=True) -> Model:
        geometry, vertex_volume = self._build_geometry()
        vt_filter, ee_filter = contact_filter_keys(
            geometry["faces"], geometry["edges"], len(self.rest), cut_pairs, enabled=self_contact
        )
        cloth_material = Material(friction=material.friction, cloth_friction=material.cloth_friction)
        vertex_mass = vertex_volume * material.density
        return Model(
            **geometry,
            vertex_mass=vertex_mass,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=cloth_material,
            config=config,
            tet_material=material,
        )

    def _build_geometry(self):
        rest = self.rest.detach().clone()
        tets = self.tets.to(device=rest.device, dtype=torch.long).clone()
        corners = rest[tets]
        dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
        volume = torch.linalg.det(dm.double()).to(rest.dtype) / 6.0
        if (volume <= 0).any():
            raise ValueError("rest tetrahedra must have positive volume")

        vertex_volume = rest.new_zeros(len(rest))
        for corner in range(4):
            vertex_volume.index_add_(0, tets[:, corner], volume / 4.0)
        if (vertex_volume <= 0).any():
            raise ValueError("every vertex must belong to a tetrahedron")

        # Boundary triangles belong to a single tetrahedron; winding points outward.
        faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        ids = faces.sort(dim=1).values
        if len(rest) <= 1 << 21:
            # Three 21-bit indices still fit in a signed 64-bit key.
            ids = (ids[:, 0] << 42) | (ids[:, 1] << 21) | ids[:, 2]
            _, inverse, counts = ids.unique(return_inverse=True, return_counts=True)
        else:
            _, inverse, counts = ids.unique(dim=0, return_inverse=True, return_counts=True)
        boundary = counts[inverse] == 1
        faces = faces[boundary]
        edges = _unique_edges(faces)
        graph_edges = _unique_edges(tets)

        if self.pinned is None:
            pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            pinned = self.pinned.to(device=rest.device, dtype=torch.bool).clone()

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": tets.new_empty((0, 4)),
            "bending_weight": rest.new_empty(0),
            "dm_inverse": torch.eye(2, dtype=rest.dtype, device=rest.device)
            .expand(len(faces), 2, 2)
            .contiguous(),
            "face_area": rest.new_zeros(len(faces)),
            "rest_edge_length": (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1),
            "pinned": pinned,
            "tets": tets,
            "tet_dm_inverse": torch.linalg.inv(dm.double()).to(rest.dtype).contiguous(),
            "tet_volume": volume,
            "graph_edges": graph_edges,
        }
        return geometry, vertex_volume
