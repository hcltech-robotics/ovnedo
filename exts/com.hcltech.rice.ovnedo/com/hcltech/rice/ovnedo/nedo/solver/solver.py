# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
import math

import torch
import warp as wp

from ..collision import DAT, Detector, SurfaceDetector
from ..energy import Energy, TetEnergy
from ..nn.fused import FusedOptimizer
from ..nn.network import MeshGraph
from ..state import ContactPairs, ContactSnapshot, Control, State
from ..warp_utils import KernelLauncher, warp_stream

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


@wp.kernel(enable_backward=False)
def _predict_step(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    pinned: wp.array[wp.bool],
    goals: wp.array[wp.vec3],
    fraction: float,
    current: wp.array[wp.vec3],
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    i = wp.tid()
    if pinned[i]:
        # Interpolate the goal over the remaining substeps. Inertial and
        # predicted positions both satisfy the kinematic boundary condition.
        p = positions[i]
        q = goals[i]
        goal = q if fraction == 1.0 else p + fraction * (q - p)
        current[i] = goal
        inertial[i] = goal
        target[i] = goal
        return
    v = velocity[i]
    inert = positions[i] + vel_scale * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        target[i] = inert
    elif mode == 2:
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


class Solver:
    """Time-stepper optimizing the incremental potential with a learned graph optimizer."""

    def __init__(self, model, network, *, config, nodal, body_query=None):
        self.model = model
        self.network = network
        self.config = config
        self.nodal = nodal
        self._launcher = KernelLauncher()
        volumetric = model.tets is not None
        base_energy = Energy(model, self.config)
        self.energy = TetEnergy(base_energy) if volumetric else base_energy
        self.detector = None
        if self.config.dat or model.config.cloth_contact_stiffness:
            self.detector = (SurfaceDetector if volumetric else Detector)(model, self.config)
        self.body_query = body_query
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=model.rest.device) for _ in range(4))
        )

        loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
        graph_edges = model.edges if model.graph_edges is None else model.graph_edges
        edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
        graph = MeshGraph.build(edges, len(model.rest))
        self.optimizer = FusedOptimizer(network, graph, len(model.rest))
        if self.config.dat:
            self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma)
            # Cap learned log_scale to DAT's single-step displacement radius to prevent runaway scale feedback.
            self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)
        else:
            self.dat = None
            self.max_log_scale = None

    @torch.no_grad()
    def detect(self, reference) -> ContactSnapshot:
        reference = reference.detach().contiguous().clone()
        contacts = self.detector.detect(
            reference,
            self.config.query_radius,
        )
        return ContactSnapshot(reference, contacts)

    def _truncate(self, state, proposed):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current)
        projected = projection.positions
        if projection.needs_refresh[0]:
            state.collision_snapshot = self.detect(projected)
        return projected

    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        if target_out is None:
            target_out = (
                inertial_out if (mode == 0 or gravity_step == 0.0) else torch.empty_like(state.positions)
            )
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _predict_step,
                len(state.positions),
                [
                    (state.positions, wp.vec3),
                    (state.velocity, wp.vec3),
                    (prev_vel, wp.vec3),
                    float(dt * damping),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    self.nodal.pins,
                    (self.nodal.goals, wp.vec3),
                    self.nodal.fraction,
                    (self.nodal.current, wp.vec3),
                    (inertial_out, wp.vec3),
                    (target_out, wp.vec3),
                ],
            )
        return inertial_out, target_out

    @torch.no_grad()
    def prepare(self, state: State, control: Control):
        if self.body_query is not None:
            state.body_contact = self.body_query.query(
                state.positions, control.body_next, control.body_current
            )
        else:
            state.body_contact = None
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, target = self.predict(state, control)
        if self.dat is None:
            if self.model.config.cloth_contact_stiffness == 0.0:
                state.collision_snapshot = ContactSnapshot(target.detach(), self._empty_pairs)
            else:
                state.collision_snapshot = self.detect(target)
            state.candidate = target.detach()
        else:
            if not self.config.reuse_contacts or state.collision_snapshot is None:
                state.collision_snapshot = self.detect(state.positions)
            if target is not state.inertial:
                state.candidate = state.positions.detach()
                for _ in range(8):
                    projection = self.dat.project(state.collision_snapshot, target, state.candidate)
                    state.candidate = projection.positions.detach()
                    if not projection.needs_refresh[0]:
                        break
                    state.collision_snapshot = self.detect(state.candidate)
            else:
                state.candidate = self._truncate(state, state.inertial).detach()
        state.iteration = 0
        if state.history is None:
            state.history = self.network.initial_history(state.positions[None])
