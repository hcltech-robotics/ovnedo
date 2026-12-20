# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
"""Resident NeDO solver graph with device-side contact refresh."""

from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision.counting import _bucket_prefix_impl
from ..collision.dat import _truncate
from ..state import ContactPairs, ContactPlanes, ContactSnapshot, State
from ..warp_utils import from_torch, stream_from_torch

# Status buffer layout shared between Python and captured Warp kernels.
ITER_INDEX = wp.constant(0)
_REFRESH = wp.constant(1)
_LIMIT = wp.constant(2)
_UPDATED = wp.constant(3)
_VT_COUNT = wp.constant(4)
_EE_COUNT = wp.constant(5)
_OVERFLOW = wp.constant(6)
_STATUS_SIZE = 7


@wp.func
def _reset_step_status(
    status: wp.array[int],
    prepare_pending: wp.array[int],
    finish_flag: wp.array[int],
    condition: wp.array[int],
    limit: int,
):
    if status[_REFRESH] != 0:
        status[_OVERFLOW] = 1
    if status[_OVERFLOW] == 0:
        status[ITER_INDEX] = 0
        status[_REFRESH] = 0
        status[_LIMIT] = limit
        status[_UPDATED] = 0
        prepare_pending[0] = 1
        # Each substep begins here. A failed capacity check in prepare()
        # clears this flag on the device before the iteration loop.
        condition[0] = 1
        finish_flag[0] = 1
    else:
        prepare_pending[0] = 0
        status[ITER_INDEX] = limit
        condition[0] = 0
        finish_flag[0] = 0


@wp.kernel(enable_backward=False)
def _maybe_finish(
    candidate: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    status: wp.array[int],
    finish_flag: wp.array[int],
    dt: float,
    total_iters: int,
):
    if finish_flag[0] == 0 or status[ITER_INDEX] != total_iters or status[_REFRESH] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) / dt
    positions[i] = candidate[i]


@wp.func
def _store(
    i: int,
    prev: wp.vec3,
    x: wp.vec3,
    gradient: wp.array[wp.vec3],
    scale: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    log_scale: wp.array[wp.vec3],
    status: wp.array[int],
    condition: wp.array[int],
    refresh: wp.array[int],
    max_log_scale: float,
):
    last_update[i] = x - prev
    last_gradient[i] = gradient[i]
    positions[i] = x
    if i < log_scale.shape[0]:
        s = scale[i]
        log_scale[i] = wp.vec3(
            wp.min(s[0], max_log_scale),
            wp.min(s[1], max_log_scale),
            wp.min(s[2], max_log_scale),
        )
    if i == 0 and condition[0] != 0:
        status[ITER_INDEX] += 1
        status[_REFRESH] = refresh[0]
        condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT] and status[_REFRESH] == 0)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _truncate_and_store(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    fractions: wp.array[float],
    radius: float,
    positions: wp.array[wp.vec3],
    refresh_radius: float,
    moved_start: int,
    refresh: wp.array[wp.int32],
    stats: wp.array[wp.int32],
    gradient: wp.array[wp.vec3],
    scale: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    log_scale: wp.array[wp.vec3],
    status: wp.array[int],
    condition: wp.array[int],
    host_refresh: wp.array[int],
    max_log_scale: float,
):
    i = wp.tid()
    old = current[i]
    _truncate(
        i,
        reference,
        current,
        displacement,
        fractions,
        radius,
        positions,
        refresh_radius,
        moved_start,
        refresh,
        stats,
    )
    _store(
        i,
        old,
        positions[i],
        gradient,
        scale,
        positions,
        last_gradient,
        last_update,
        log_scale,
        status,
        condition,
        host_refresh,
        max_log_scale,
    )


@wp.kernel
def _accept(
    previous: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    gradient: wp.array[wp.vec3],
    scale: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    log_scale: wp.array[wp.vec3],
    status: wp.array[int],
    condition: wp.array[int],
    refresh: wp.array[int],
    max_log_scale: float,
):
    i = wp.tid()
    _store(
        i,
        previous[i],
        proposed[i],
        gradient,
        scale,
        positions,
        last_gradient,
        last_update,
        log_scale,
        status,
        condition,
        refresh,
        max_log_scale,
    )


@wp.kernel(enable_backward=False)
def _check_capacity(
    counts: wp.array[int],
    candidate_capacity: int,
    vertex_capacity: int,
    edge_capacity: int,
    starts: wp.array[int],
    ends: wp.array[int],
    status: wp.array[int],
    condition: wp.array[int],
):
    # Test both the broad-phase scratch and the narrower of the source
    # and destination buffers before publishing any part of the snapshot.
    vt_total = counts[4]
    ee_total = counts[5]
    fits = counts[2] <= candidate_capacity and counts[3] <= candidate_capacity
    fits = fits and vt_total <= vertex_capacity and ee_total <= edge_capacity
    if not fits or status[_REFRESH] != 0 or status[_OVERFLOW] != 0:
        status[_REFRESH] = 1
        condition[0] = 0
        return
    status[_UPDATED] = 1
    status[_VT_COUNT] = vt_total
    status[_EE_COUNT] = ee_total
    _bucket_prefix_impl(0, counts, starts, ends)


@wp.kernel(enable_backward=False)
def _predictor_init(
    refresh: wp.array[int], remaining: wp.array[int], status: wp.array[int], cond: wp.array[int]
):
    remaining[0] = 7
    cond[0] = wp.int32(refresh[0] != 0 and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _predictor_advance(
    refresh: wp.array[int], remaining: wp.array[int], status: wp.array[int], cond: wp.array[int]
):
    remaining[0] -= 1
    cond[0] = wp.int32(refresh[0] != 0 and remaining[0] > 0 and status[_REFRESH] == 0)


class IterationGraph:
    """Resident state for the deformable solver and its CUDA graph."""

    def __init__(self, solver, state, control):
        # Keep the lifetime of graph pools tied to the owning solver.
        self.solver = proxy(solver)
        self.network = solver.optimizer

        self._init_state(solver, state, control)
        self._init_contact_buffers(solver, state)
        self._capture_graph(state, control)

    def _init_state(self, solver, state, control):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
        )
        self.body: ContactPlanes | None = None
        if state.body_contact is not None:
            contact = state.body_contact
            self.body = contact.clone()

        self.energy = solver.energy

    def _init_contact_buffers(self, solver, state):
        device = state.positions.device
        raw = state.collision_snapshot.contacts
        vt_reserve, ee_reserve = solver.config.graph_pair_reserve or (0, 0)
        headroom = 8 if getattr(solver.detector, "surface_ids", None) is not None else 4
        vt_cap = max(headroom * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 131072, vt_reserve)
        ee_cap = max(headroom * triton.next_power_of_2(max(len(raw.edge_a), 1)), 262144, ee_reserve)
        if solver.dat is None:
            vt_cap = ee_cap = 0
        else:
            # Only complete snapshots within both capacities can be published.
            query_vt, query_ee = solver.detector.query.capacities
            vt_cap = min(vt_cap, query_vt)
            ee_cap = min(ee_cap, query_ee)
        self.bucket_ends = torch.zeros(32, dtype=torch.int32, device=device)
        self.bucket_ends_wp = wp.from_torch(self.bucket_ends)
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            bucket_ends=self.bucket_ends,
            bucket_radius=float(solver.config.query_radius),
        )
        self.snapshot = ContactSnapshot(state.collision_snapshot.reference.clone(), self.pairs)

        self.status = torch.zeros(_STATUS_SIZE, dtype=torch.int32, device=device)
        self.pair_counts = self.status[_VT_COUNT : _EE_COUNT + 1]
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        self.no_refresh = torch.zeros_like(self.condition)
        self.prepare_pending = torch.zeros_like(self.condition)
        self.finish_flag = torch.zeros_like(self.condition)

        self.status_wp = wp.from_torch(self.status)
        self.condition_wp = wp.from_torch(self.condition)
        self.prepare_pending_wp = wp.from_torch(self.prepare_pending)
        self.finish_flag_wp = wp.from_torch(self.finish_flag)

        if (
            solver.config.initialization != "inertial"
            and solver.model.config.gravity != 0.0
            and solver.dat is not None
        ):
            self.pred_remaining = torch.zeros_like(self.condition)
            self.pred_cond = torch.zeros_like(self.condition)
            self.pred_target = torch.empty_like(state.positions)
            self.pred_remaining_wp = wp.from_torch(self.pred_remaining)
            self.pred_cond_wp = wp.from_torch(self.pred_cond)
        else:
            self.pred_target = None

        self.surface_ids = getattr(solver.detector, "surface_ids", None)
        self.surface_ids_wp = None if self.surface_ids is None else wp.from_torch(self.surface_ids)

        # The startup query owns reusable scratch. Its output was copied into
        # the initial snapshot before any captured step can overwrite it.
        self.query = solver.detector.query if solver.dat is not None else None
        if self.query is not None:
            self.copy_pairs = self.query.counting.bind_copy(
                self.pairs,
                self.status_wp,
                self.surface_ids_wp,
                self.state.candidate,
                self.snapshot.reference,
            )
        self.no_cloth_contact = solver.dat is None and solver.model.config.cloth_contact_stiffness == 0.0
        self.prepare_in_graph = (
            self.query is not None and solver.config.reuse_contacts
        ) or self.no_cloth_contact

    def _capture_graph(self, state, control):
        device = state.positions.device
        self.load(state, control)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        warp_stream = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            self._warmup(state, control)
        torch.cuda.current_stream(device).wait_stream(stream)
        # Private pool keeps temporary allocations valid across conditional captures.
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(self.graph, stream=stream),
            torch.cuda.use_mem_pool(self.pool),
            wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False),
        ):
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                self._capture_body(warp_stream)
            finally:
                self.wp_graph = wp.capture_end(stream=warp_stream)

    def _launch_finish(self):
        state = self.state
        wp.launch(
            _maybe_finish,
            len(state.positions),
            inputs=[
                from_torch(state.candidate, dtype=wp.vec3),
                from_torch(state.positions, dtype=wp.vec3),
                from_torch(state.velocity, dtype=wp.vec3),
                from_torch(state.previous_velocity, dtype=wp.vec3),
                self.status_wp,
                self.finish_flag_wp,
                float(self.solver.model.config.dt),
                int(self.solver.config.iterations),
            ],
        )

    def _warmup(self, state, control):
        if self.prepare_in_graph:
            self.prepare()
            if self.pred_target is not None:
                self._predictor_step()
        self.load(state, control)
        self.iteration()
        if self.query is not None:
            self.refresh()
        self.finish_flag.zero_()
        self._launch_finish()
        self.load(state, control)

    def _capture_body(self, warp_stream):
        if self.prepare_in_graph:
            wp.capture_if(self.prepare_pending_wp, self.prepare, stream=warp_stream)
        wp.capture_while(self.condition_wp, self.iteration, stream=warp_stream)
        self._launch_finish()

    def load_snapshot(self, snapshot):
        contacts = snapshot.contacts
        self.snapshot.reference.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors()):
            dst[: len(src)].copy_(src)
        self.status[_VT_COUNT].fill_(len(contacts.vertex_ids))
        self.status[_EE_COUNT].fill_(len(contacts.edge_a))
        if contacts.bucket_ends is not None and contacts.bucket_radius == self.pairs.bucket_radius:
            self.bucket_ends.copy_(contacts.bucket_ends)
        else:
            self.bucket_ends[:16].fill_(len(contacts.vertex_ids))
            self.bucket_ends[16:].fill_(len(contacts.edge_a))

    def load_controls(self, control):
        targets = [self.control.body_current, self.control.body_next]
        sources = [control.body_current, control.body_next]
        torch._foreach_copy_(targets, sources)

    def load(self, state, control):
        targets = [
            self.state.positions,
            self.state.velocity,
            self.state.previous_velocity,
            self.state.history.last_gradient,
            self.state.history.last_update,
            self.state.history.log_scale,
            self.state.candidate,
            self.state.inertial,
        ]
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        sources = [
            state.positions,
            state.velocity,
            prev_vel,
            state.history.last_gradient,
            state.history.last_update,
            state.history.log_scale,
            state.candidate,
            state.inertial,
        ]
        if self.body is not None:
            contact = state.body_contact
            targets.extend(
                (self.body.collision_points, self.body.collision_displacement, self.body.collision_normals)
            )
            sources.extend(
                (contact.collision_points, contact.collision_displacement, contact.collision_normals)
            )
        torch._foreach_copy_(targets, sources)
        self.load_controls(control)
        self.status[ITER_INDEX].fill_(state.iteration)
        self.status[_UPDATED].zero_()
        self.prepare_pending.zero_()
        self.finish_flag.zero_()
        self.load_snapshot(state.collision_snapshot)

    def prepare(self):
        state = self.state
        solver = self.solver
        control = self.control
        if solver.body_query is not None:
            solver.body_query.query_into(
                state.positions,
                control.body_next,
                control.body_current,
                self.body,
            )
        if solver.dat is None:
            solver.predict(state, control, inertial_out=state.inertial, target_out=state.candidate)
            return
        target = state.inertial if self.pred_target is None else self.pred_target
        solver.predict(state, control, inertial_out=state.inertial, target_out=target)
        projection = solver.dat.project(
            self.snapshot,
            target,
            state.positions,
            pair_counts=self.pair_counts,
            positions_out=state.candidate,
        )
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        if self.pred_target is not None:
            wp.launch(
                _predictor_init,
                1,
                inputs=[
                    wp.from_torch(projection.needs_refresh),
                    self.pred_remaining_wp,
                    self.status_wp,
                    self.pred_cond_wp,
                ],
            )
            wp.capture_while(self.pred_cond_wp, self._predictor_step)

    def _predictor_step(self):
        # The last projection kernel reads and writes only its own vertex.
        projection = self.solver.dat.project(
            self.snapshot,
            self.pred_target,
            self.state.candidate,
            pair_counts=self.pair_counts,
            positions_out=self.state.candidate,
        )
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        wp.launch(
            _predictor_advance,
            1,
            inputs=[
                wp.from_torch(projection.needs_refresh),
                self.pred_remaining_wp,
                self.status_wp,
                self.pred_cond_wp,
            ],
        )

    projection_init = None

    def iteration(self):
        state = self.state
        solver = self.solver
        current = state.candidate
        gradient = self.energy.gradient(
            current,
            state.inertial,
            state.positions,
            self.body,
            cloth_pairs=self.pairs,
            pair_counts=self.pair_counts,
            reference=self.snapshot.reference,
        )
        proposal, history = self.proposal(gradient)
        if solver.dat is not None and self.query is not None:
            arrays = [
                from_torch(x.reshape(-1, 3), dtype=wp.vec3)
                for x in (
                    history.last_gradient,
                    history.log_scale,
                    state.history.last_gradient,
                    state.history.last_update,
                    state.history.log_scale,
                )
            ]
            scale = 1.0e30 if solver.max_log_scale is None else solver.max_log_scale
            args = [*arrays, self.status_wp, self.condition_wp, wp.from_torch(self.no_refresh), float(scale)]
            projection = solver.dat.project(
                self.snapshot,
                proposal,
                current,
                pair_counts=self.pair_counts,
                positions_out=current,
                initialize=self.projection_init,
                finalize=(_truncate_and_store, args),
            )
            wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
            return
        arrays = [
            from_torch(tensor.reshape(-1, 3), dtype=wp.vec3)
            for tensor in (
                current,
                proposal,
                history.last_gradient,
                history.log_scale,
                state.candidate,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
            )
        ]
        max_log_scale = 1.0e30 if solver.max_log_scale is None else solver.max_log_scale
        wp.launch(
            _accept,
            len(current),
            inputs=[
                *arrays,
                self.status_wp,
                self.condition_wp,
                wp.from_torch(self.no_refresh),
                float(max_log_scale),
            ],
            block_dim=64,
        )

    def refresh(self):
        if self.surface_ids is not None:
            torch.index_select(self.state.candidate, 0, self.surface_ids, out=self.query.positions)
        else:
            self.query.positions.copy_(self.state.candidate)
        self.query.calculate()
        counting = self.query.counting
        wp.launch(
            _check_capacity,
            1,
            inputs=[
                wp.from_torch(counting.scalars),
                counting.cand_cap,
                min(len(self.pairs.vertex_ids), counting.vt_cap),
                min(len(self.pairs.edge_a), counting.ee_cap),
                wp.from_torch(counting.bcur),
                self.bucket_ends_wp,
                self.status_wp,
                self.condition_wp,
            ],
            block_dim=32,
        )
        self.copy_pairs()
