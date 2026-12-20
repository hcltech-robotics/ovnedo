"""Temporary kinematic handle on a connected patch of a live deformable."""

from operator import index

import numpy as np
import torch
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager


class Grab:
    """Call move with a world position, then release to restore free motion."""

    def __init__(self, body, vertex):
        if body.handle is not None:
            raise RuntimeError("Release the active grab first")
        solver = body.solver
        vertex = index(vertex)
        x = body.get_simulation_nodal_positions()[0].cpu().numpy()
        cells = body.get_simulation_element_indices()[0].cpu().numpy()
        targets = solver.nodal_targets()
        free = targets[0, :, 3].cpu().numpy() == 1
        if not 0 <= vertex < len(x) or not free[vertex]:
            raise ValueError("Choose a free vertex")
        ring = np.unique(cells[(cells == vertex).any(axis=1)])
        lengths = np.linalg.norm(x[ring[ring != vertex]] - x[vertex], axis=1)
        # Limit motion per physics tick so a fast mouse drag cannot teleport
        # the patch. Use only incident cells to avoid catching a second layer.
        self.limit = max(float(np.median(lengths)) * 0.1, 1e-7)
        rows = ring[free[ring]]
        self.start = x[vertex].astype(float)
        self.offset = np.zeros(3)
        self.goal = np.zeros(3)
        self.body = body
        self.rows = torch.as_tensor(rows, device=solver.device)
        self.original = targets[0, self.rows].clone()
        self.ids = solver.inverse[self.rows]
        self.motion = self.original.new_zeros(3)
        targets[0, self.rows, :3] = torch.as_tensor(x[rows], device=solver.device)
        targets[0, self.rows, 3] = 0
        self.callback = None
        body.handle = self
        try:
            solver.set_nodal_targets(targets)
            self.rest = solver._nodal_buffer().goals[self.ids]
            self.callback = SimulationManager.register_callback(
                self._advance, SimulationEvent.PHYSICS_PRE_STEP
            )
        except Exception:
            self.release()
            raise

    def move(self, position):
        if self.body is None:
            raise RuntimeError("This grab has been released")
        point = np.asarray(position, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Expected a finite world-space xyz target")
        self.goal = point - self.start

    def _advance(self, dt, context):
        delta = self.goal - self.offset
        distance = np.linalg.norm(delta)
        if distance < 1e-10:
            return
        self.offset += delta * min(1.0, self.limit / distance)
        x, y, z = self.offset
        self.motion.copy_(torch.as_tensor([x, z, -y], dtype=torch.float32), non_blocking=True)
        self.body.solver._nodal_buffer().goals.index_copy_(0, self.ids, self.rest + self.motion)

    def release(self):
        if self.body is None:
            return
        if self.callback is not None:
            SimulationManager.deregister_callback(self.callback)
            self.callback = None
        body, self.body = self.body, None
        body.handle = None
        if body.is_valid():
            targets = body.solver.nodal_targets()
            targets[0, self.rows] = self.original
            body.solver.set_nodal_targets(targets)
