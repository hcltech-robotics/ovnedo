# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ContactPlanes:
    collision_points: torch.Tensor
    collision_displacement: torch.Tensor
    collision_normals: torch.Tensor

    def clone(self) -> "ContactPlanes":
        return ContactPlanes(
            self.collision_points.clone(),
            self.collision_displacement.clone(),
            self.collision_normals.clone(),
        )


@dataclass(frozen=True)
class ContactPairs:
    vertex_ids: torch.Tensor
    face_ids: torch.Tensor
    edge_a: torch.Tensor
    edge_b: torch.Tensor
    bucket_ends: torch.Tensor | None = None
    bucket_radius: float = 0.0

    def tensors(self):
        return (self.vertex_ids, self.face_ids, self.edge_a, self.edge_b)


@dataclass(frozen=True)
class Control:
    body_current: torch.Tensor
    body_next: torch.Tensor


@dataclass
class History:
    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor

    @classmethod
    def zeros(cls, like: torch.Tensor, initial_scale: float = 1e-4) -> "History":
        return cls(
            torch.zeros_like(like),
            torch.zeros_like(like),
            like.new_full((*like.shape[:-2], 1, 3), math.log(initial_scale)),
        )

    def clone(self) -> "History":
        return History(self.last_gradient.clone(), self.last_update.clone(), self.log_scale.clone())


@dataclass(frozen=True)
class ContactSnapshot:
    reference: torch.Tensor
    contacts: ContactPairs


@dataclass
class State:
    positions: torch.Tensor
    velocity: torch.Tensor
    previous_velocity: torch.Tensor | None = None
    history: History | None = None
    candidate: torch.Tensor | None = None
    inertial: torch.Tensor | None = None
    iteration: int = 0
    collision_snapshot: ContactSnapshot | None = None
    body_contact: ContactPlanes | None = None
