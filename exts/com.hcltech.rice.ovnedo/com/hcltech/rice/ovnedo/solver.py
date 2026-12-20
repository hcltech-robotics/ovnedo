"""Persistent GPU state and CUDA graph integration for Isaac Sim."""

import hashlib
import io
import math
from weakref import WeakValueDictionary

import torch
import warp as wp

from . import BUNDLE, CHECKPOINT, WEIGHTS_SHA256
from . import kernels as k
from .constraints import StrainLimiter
from .nedo import (
    ContactPlanes,
    Control,
    InferenceWeights,
    Material,
    ModelBuilder,
    PhysicsConfig,
    Solver,
    State,
    TetMaterial,
    TetModelBuilder,
)
from .nedo.collision.topology import morton_mesh_permutation
from .nedo.config import SolverConfig
from .nedo.solver.graph import (
    _OVERFLOW,
    _REFRESH,
    ITER_INDEX,
    IterationGraph,
)
from .nedo.warp_utils import from_torch, warp_stream
from .shapes import KINDS, closed_mesh
from .targets import NodalTargets


def _vec(x):
    return from_torch(x, dtype=wp.vec3)


def _tf(x):
    return from_torch(x, dtype=wp.transform)


class RigidContacts:
    """Rigid shape queries in the captured step, with a dedicated all-box path."""

    def __init__(self, owner, local_pose, dimensions, shapes):
        self.components = range(len(owner))
        self.owner = from_torch(owner)
        self.offset = _tf(local_pose)
        self.dimensions = _vec(dimensions)
        self.meshes = []
        self.kernel, self.extra = k.box_planes, ()
        if any(s.kind != "box" for s in shapes):
            device = str(owner.device)
            mesh_ids = [0] * len(shapes)
            for i, s in enumerate(shapes):
                if s.mesh is not None:
                    verts, faces = closed_mesh(*s.mesh)
                    mesh = wp.Mesh(
                        points=wp.array(verts, dtype=wp.vec3, device=device),
                        indices=wp.array(faces.ravel(), dtype=wp.int32, device=device),
                    )
                    self.meshes.append(mesh)
                    mesh_ids[i] = mesh.id
            self.kernel = k.shape_planes
            self.extra = (
                wp.array([KINDS[s.kind] for s in shapes], dtype=wp.int32, device=device),
                wp.array(mesh_ids, dtype=wp.uint64, device=device),
            )

    def query(self, candidate, body_next, body_current):
        shape = (len(candidate), len(self.components), 3)
        output = ContactPlanes(*(candidate.new_empty(shape) for _ in range(3)))
        self.query_into(candidate, body_next, body_current, output)
        return output

    def query_into(self, candidate, body_next, body_current, target):
        args = [
            _vec(candidate),
            _tf(body_current),
            _tf(body_next),
            self.owner,
            self.offset,
            self.dimensions,
            *self.extra,
            _vec(target.collision_points),
            _vec(target.collision_displacement),
            _vec(target.collision_normals),
        ]
        wp.launch(
            self.kernel,
            (len(candidate), len(self.components)),
            inputs=args,
            stream=warp_stream(candidate.device),
        )


class _ResidentGraph(IterationGraph):
    """Capture all NeDO substeps in one CUDA graph per PhysX tick.

    Only the incoming poses are external. No graph-owned pointers are swapped.
    Keep overflow sticky so asynchronous replay cannot silently skip updates.
    """

    def __init__(self, solver, initial, control, incoming, settings, host):
        self.guard_limit = settings.guard_max_vertices
        self.warm_start_floor = math.log(settings.step_scale_floor) if settings.step_scale_floor else None
        self.incoming = incoming
        self.friction_memory = settings.friction_memory
        self.feedback = settings.feedback
        self.substeps = settings.substeps
        self.host = host
        self.wrenches = incoming.new_zeros((2, len(incoming), 3))
        self.forces, self.torques = self.wrenches.unbind()
        super().__init__(solver, initial, control)
        if not self.prepare_in_graph:
            raise RuntimeError("NeDO did not capture the contact pipeline")

    def _init_state(self, solver, state, control):
        super()._init_state(solver, state, control)
        # Cuts can leave slivers at any resolution. In zero gravity the
        # learned update can also drift on an otherwise stationary mesh.
        if self.guard_limit and (
            solver.cut or solver.model.config.gravity == 0.0 or len(solver.model.rest) <= self.guard_limit
        ):
            from .stability import Safeguard

            solver.guard = Safeguard(solver.model, self.energy, self.body)
            self.energy = solver.guard
        self.anchors = (
            torch.zeros_like(self.body.collision_normals)
            if self.body is not None and self.friction_memory and solver.model.material.friction
            else None
        )

    def load(self, state, control):
        if self.anchors is not None:
            self.anchors.zero_()
        super().load(state, control)

    def _slip_args(self):
        return [
            _vec(self.body.collision_normals),
            _vec(self.body.collision_points),
            _vec(self.body.collision_displacement),
            _vec(self.anchors),
            self.solver.body_query.owner,
            _tf(self.control.body_next),
            self.solver.model.config.body_contact_radius,
        ]

    def proposal(self, gradient):
        solver = self.solver
        proposal, history = self.network(
            gradient=gradient[None],
            history=self.state.history,
            pinned=solver.model.pinned,
            origin=self.state.candidate,
            targets=solver.nodal.current,
        )
        x = proposal[0]
        if solver.guard is not None:
            # The fused proposal already set the prescribed vertices. The
            # residual correction leaves those vertices untouched.
            solver.guard.constrain(x)
        if solver.limiter is not None:
            self.projection_init = solver.limiter.apply(
                x, self.state.candidate, project=solver.dat is not None and self.query is not None
            )
        return x, history

    def prepare(self):
        super().prepare()
        if self.warm_start_floor is not None:
            # On stiff solids the pooled scale can decay to exp(-20), below
            # float32 resolution at world coordinates. Restart the scale
            # once per substep without clipping convergence inside the solve.
            self.state.history.log_scale.clamp_min_(self.warm_start_floor)
        if self.anchors is not None:
            wp.launch(
                k.restore_slip,
                self.anchors.shape[:2],
                inputs=[_vec(self.state.positions), *self._slip_args(), self.friction_memory],
            )

    def _prologue(self, substep=0):
        fraction = 1.0 / (self.substeps - substep)
        self.solver.nodal.fraction = fraction
        wp.launch(
            k.begin_substep,
            max(1, len(self.incoming)),
            inputs=[
                _tf(self.incoming),
                _tf(self.control.body_current),
                _tf(self.control.body_next),
                fraction,
                _vec(self.forces),
                _vec(self.torques),
                int(substep == 0 and self.feedback),
                self.status_wp,
                self.prepare_pending_wp,
                self.finish_flag_wp,
                self.condition_wp,
                self.solver.config.iterations,
            ],
            block_dim=32,
        )

    def _feedback(self):
        apply = self.feedback and len(self.incoming) > 0
        if self.body is None or (not apply and self.anchors is None):
            return
        model = self.solver.model
        cfg = model.config
        query = self.solver.body_query
        wp.launch(
            k.finish_contacts,
            (len(self.state.positions), len(query.components)),
            inputs=[
                _vec(self.state.positions),
                _vec(self.state.velocity),
                _vec(self.body.collision_points),
                _vec(self.body.collision_displacement),
                _vec(self.body.collision_normals),
                _vec(self.anchors) if self.anchors is not None else None,
                int(apply),
                query.owner,
                _tf(self.control.body_next),
                cfg.dt,
                cfg.body_contact_radius,
                cfg.body_contact_stiffness,
                model.material.friction,
                cfg.friction_eps,
                self.status_wp,
                _vec(self.forces),
                _vec(self.torques),
            ],
        )

    def _warmup(self, state, control):
        self._prologue()
        super()._warmup(state, control)
        self._feedback()
        self._average()
        self.forces.zero_()
        self.torques.zero_()

    def _average(self):
        if self.feedback and len(self.incoming) and self.substeps > 1:
            wp.launch(
                k.average_wrenches,
                len(self.incoming),
                inputs=[
                    self.status_wp,
                    _vec(self.forces),
                    _vec(self.torques),
                    1.0 / self.substeps,
                ],
            )

    def _solve(self):
        self.prepare()
        for _ in range(self.solver.config.iterations):
            self.iteration()

    def _capture_body(self, warp_stream):
        if self.host is not None:
            self.incoming.copy_(self.host[0], non_blocking=True)
        # Unroll only during capture. Each replay interpolates across the
        # rigid tick and returns the time-averaged wrench for the next tick.
        for substep in range(self.substeps):
            self._prologue(substep)
            # Bound capture memory for long or heavily substepped solves.
            if self.solver.config.iterations * self.substeps <= 16:
                self._solve()
                self._launch_finish()
            else:
                super()._capture_body(warp_stream)
            self._feedback()
        self._average()
        if self.host is not None:
            self.host[1].copy_(self.wrenches, non_blocking=True)


def _tune_launches(solver, device):
    """Profiled Blackwell schedule. Preserve precision, iteration and pair counts."""
    sm = wp.get_device(str(device)).sm_count
    count = len(solver.model.rest)
    if torch.cuda.get_device_capability(device) != (12, 0) or sm < 128:
        return "default"
    from .schedule import BLOCKS

    # Clip and contact kernels iterate to the device-side count.
    # Size their worker grids for the mesh rather than its worst-case reserve.
    energy = getattr(solver.energy, "base", solver.energy)
    if solver.dat is not None:
        blocks = min(2 * sm, max(8, (count + 7) // 8))
        solver.dat.launcher.max_blocks = blocks
        solver.dat.launcher.blocks = BLOCKS
        solver.detector.edge_launch = (sm * 512, 512)
        energy.paired = True
        energy.contact_launch_size = blocks * 512
    energy.launcher.blocks = BLOCKS

    net = solver.optimizer
    if net.block == 32 and net.padded % 64 == 0:
        net.block_degree = net.block_degree.reshape(-1, 2).amax(1).contiguous()
        net.block = 64
        net.warps = 4
    net.update_stages = 3
    return f"sm120-{net.block}x{net.warps}-stages3-warp"


def _graph_stack():
    # Some Kit contexts start with a very small thread stack. A taken
    # conditional CUDA graph node (including DAT refresh) needs a stack.
    from cuda.bindings import driver

    limit = driver.CUlimit.CU_LIMIT_STACK_SIZE
    status, size = driver.cuCtxGetLimit(limit)
    if not status and size < 128:
        (status,) = driver.cuCtxSetLimit(limit, 128)
    if status:
        raise RuntimeError(f"Cannot provision the CUDA graph stack ({status})")


_networks = WeakValueDictionary()


def _network(device):
    # Share only immutable weights. A stream owns its copies until the
    # last binding closes, including across live topology changes.
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    network = _networks.get(key)
    if network is None:
        path = BUNDLE / CHECKPOINT
        data = path.read_bytes() if path.is_file() else b""
        if hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256:
            raise RuntimeError("Run install.py to install the NeDO checkpoint.")
        weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        network = InferenceWeights(weights, device)
        _networks[key] = network
    return network


def _native(vertices):
    return torch.stack((vertices[:, 0], vertices[:, 2], -vertices[:, 1]), dim=1)


class _ConstrainedSolver(Solver):
    limiter = None
    guard = None

    def predict(self, state, control, **kwargs):
        inertial, target = super().predict(state, control, **kwargs)
        if self.guard is not None:
            if target is inertial:
                target = inertial.clone()
            self.guard.predict(inertial, state.positions, target)
        return inertial, target


class Deformable:
    """One GPU cloth or tetrahedral solid with a fixed topology and a live pose buffer.

    Arrays use Z-up metres and original USD vertex order at the public boundary.
    Each collider references a row of poses, or -1 for a static world-space shape.
    """

    @torch.no_grad()
    def __init__(
        self, vertices, elements, *, poses, colliders, settings, device, pinned, host=None, cut_pairs=()
    ):
        self.settings = settings
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type != "cuda" or not wp.get_device(str(self.device)).is_cuda:
            raise ValueError("ovnedo requires a CUDA device")
        self._stream = torch.cuda.current_stream(self.device)
        with (
            torch.cuda.device(self.device),
            wp.ScopedDevice(str(self.device)),
            wp.ScopedStream(warp_stream(self.device)),
        ):
            _graph_stack()
            self._build(vertices, elements, poses, colliders, pinned, host, cut_pairs)

    def _build(self, vertices, elements, poses, shapes, pinned, host, cut_pairs):
        cfg, dev = self.settings, self.device

        def tensor(data, dtype=torch.float32):
            return torch.as_tensor(data, device=dev, dtype=dtype).contiguous()

        def indices(data):
            raw = torch.as_tensor(data, device=dev)
            if raw.numel() and (raw.is_floating_point() or raw.is_complex() or raw.dtype == torch.bool):
                raise ValueError("Connectivity, pin and body indices must be integers")
            return raw.to(dtype=torch.int64).contiguous()

        x = tensor(vertices)
        elem = indices(elements)
        if x.ndim != 2 or x.shape[1] != 3 or not x.numel() or not torch.isfinite(x).all():
            raise ValueError("Expected a finite [n,3] rest mesh")
        if elem.ndim != 2 or elem.shape[1] not in (3, 4) or not len(elem):
            raise ValueError("Expected triangle or tetrahedral connectivity")
        if elem.min() < 0 or elem.max() >= len(x) or len(elem.unique()) != len(x):
            raise ValueError("Connectivity must cover the vertex array exactly")
        rest = _native(x)
        order, inverse, sorted_elements = morton_mesh_permutation(rest, elem)
        self.inverse = inverse
        rest = rest[order]
        elem = inverse[elem][sorted_elements]
        mask = torch.zeros(len(rest), dtype=torch.bool, device=dev)
        ids = indices(pinned)
        if ids.ndim != 1 or (len(ids) and (ids.min() < 0 or ids.max() >= len(x))):
            raise ValueError("Invalid pin index")
        mask[inverse[ids]] = True
        phys = PhysicsConfig(
            dt=cfg.dt / cfg.substeps,
            gravity=cfg.gravity,
            damping_rate=cfg.damping_rate,
            body_contact_radius=cfg.body_radius,
            cloth_contact_radius=cfg.self_radius,
            body_contact_stiffness=cfg.body_stiffness,
            cloth_contact_stiffness=cfg.self_stiffness if cfg.self_contact else 0.0,
        )
        solve = SolverConfig(
            iterations=cfg.iterations,
            dat=cfg.self_contact,
            query_radius=cfg.query_radius,
            reuse_contacts=True,
            graph_pair_reserve=(262144, 524288),
            grid_row_reserve=(512, 768),
        )
        if elem.shape[1] == 3:
            material = Material(cfg.density, cfg.shear, cfg.area, cfg.bend, cfg.friction, cfg.self_friction)
            builder = ModelBuilder(rest, elem, pinned=mask)
        else:
            material = TetMaterial(
                cfg.density, cfg.young_modulus, cfg.poisson, cfg.friction, cfg.self_friction
            )
            builder = TetModelBuilder(rest, elem, pinned=mask)
        links = None
        if len(cut_pairs):
            # Opposite corners of a fresh cut are coincident. Exclude only
            # their shared incident primitives from self-contact.
            pairs = indices(cut_pairs)
            if pairs.numel() % 2 or pairs.min() < 0 or pairs.max() >= len(x):
                raise ValueError("Invalid nedo:cutPairs on this mesh")
            pairs = pairs.reshape(-1, 2)
            if (pairs[:, 0] == pairs[:, 1]).any():
                raise ValueError("Invalid nedo:cutPairs on this mesh")
            if not torch.allclose(x[pairs[:, 0]], x[pairs[:, 1]], rtol=1e-5, atol=1e-6):
                raise ValueError("Cut pairs must share their rest positions")
            links = inverse[pairs]
        model = builder.build(material, phys, cut_pairs=links, self_contact=cfg.self_contact)
        if poses is None:
            poses = torch.empty((0, 7), device=dev)
        if (
            not isinstance(poses, torch.Tensor)
            or poses.device != dev
            or poses.dtype != torch.float32
            or poses.ndim != 2
            or poses.shape[1] != 7
            or not poses.is_contiguous()
            or not torch.isfinite(poses).all()
            or (len(poses) and abs(poses[:, 3:].norm(dim=1) - 1).max() > 1.0e-4)
        ):
            raise ValueError("poses must be a contiguous finite float32 [bodies,7] CUDA tensor")
        contact = None
        if shapes:
            owners = indices([s.body for s in shapes])
            offsets = tensor([list(s.pose) for s in shapes])
            dimensions = tensor([s.dimensions() for s in shapes])
            if (
                owners.min() < -1
                or owners.max() >= len(poses)
                or offsets.shape != (len(shapes), 7)
                or not torch.isfinite(offsets).all()
                or not torch.isfinite(dimensions).all()
                or abs(offsets[:, 3:].norm(dim=1) - 1).max() > 1.0e-4
            ):
                raise ValueError("Invalid collider owner, local pose or dimensions")
            contact = RigidContacts(owners.int(), offsets, dimensions, shapes)
        self._solver = _ConstrainedSolver(
            model,
            _network(dev),
            config=solve,
            body_query=contact,
            nodal=NodalTargets(model, inverse),
        )
        self._solver.cut = bool(len(cut_pairs))
        if self._solver.cut and cfg.self_contact:
            seam = torch.zeros_like(mask)
            seam[inverse[pairs.flatten()]] = True
            self._solver.detector.exclude_rest_contacts(cfg.self_radius, seam)
        if self._solver.dat is None:
            # Keep the same finite log-scale ceiling even when the scene
            # intentionally turns off self-contact and DAT.
            self._solver.max_log_scale = math.log(0.5 * solve.dat_gamma * solve.query_radius)
        if cfg.strain_limit or cfg.strain_filter:
            if model.tets is not None:
                raise ValueError("The edge strain limiter is only defined on cloth")
            self._solver.limiter = StrainLimiter(
                model, cfg.strain_limit, cfg.strain_strength, cfg.strain_filter
            )
        self.schedule = _tune_launches(self._solver, dev) if cfg.tune else "default"
        control = Control(poses.clone(), poses.clone())
        initial = State(rest.clone(), torch.zeros_like(rest))
        self._solver.prepare(initial, control)
        self._graph = _ResidentGraph(self._solver, initial, control, poses, cfg, host)
        self._initial_history = initial.history
        self._replay = self._graph.graph.replay
        self._positions = torch.empty_like(x)
        self._velocities = torch.empty_like(x)
        self._unpack = []
        for source, target in (
            (self._graph.state.positions, self._positions),
            (self._graph.state.velocity, self._velocities),
        ):
            self._unpack.append(
                wp.launch(
                    k.unpack,
                    len(x),
                    inputs=[_vec(source), from_torch(inverse), _vec(target)],
                    stream=warp_stream(dev),
                    record_cmd=True,
                )
            )
        self.frame = 0

    @property
    def forces(self):
        return self._graph.forces

    @property
    def torques(self):
        return self._graph.torques

    def step(self):
        """Enqueue one fixed tick on the construction stream. Check before consuming a rollout."""
        if torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("Use the same CUDA stream that constructed the solver")
        self._replay()
        self.frame += 1

    @torch.no_grad()
    def set_state(self, *, positions=None, velocities=None):
        """Edit nodal state between steps, preserving the graph buffers.

        Supply full [nodes,3] arrays in Isaac world coordinates and original
        vertex order. Omitted fields are unchanged. A discontinuous state
        edit invalidates optimizer and friction history and pending wrenches.
        """
        if positions is None and velocities is None:
            return
        if torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("Write state on the construction stream")
        graph = self._graph
        state = graph.state
        solver = self._solver
        self.check()

        def internal(data, old):
            if data is None:
                return None
            value = torch.as_tensor(data, dtype=torch.float32, device=self.device)
            if value.shape != old.shape or not torch.isfinite(value).all():
                raise ValueError("Supply finite [nodes,3] state in original vertex order")
            target = torch.empty_like(old)
            target.index_copy_(0, self.inverse, _native(value))
            if not torch.allclose(
                target[solver.model.pinned], old[solver.model.pinned], rtol=0.0, atol=1.0e-6
            ):
                raise ValueError("Cannot edit pinned nodes")
            return target

        with wp.ScopedDevice(str(self.device)), wp.ScopedStream(warp_stream(self.device)):
            new_x = internal(positions, state.positions)
            new_v = internal(velocities, state.velocity)
            if new_x is not None:
                state.candidate.copy_(new_x)
                if graph.query is not None:
                    graph.refresh()
                    self.check()
                state.positions.copy_(new_x)
            if new_v is not None:
                state.velocity.copy_(new_v)
            state.previous_velocity.copy_(state.velocity)
            start = self._initial_history
            state.history.last_gradient.copy_(start.last_gradient)
            state.history.last_update.copy_(start.last_update)
            state.history.log_scale.copy_(start.log_scale)
            if graph.anchors is not None:
                graph.anchors.zero_()
            graph.wrenches.zero_()
            if graph.host is not None:
                graph.host[1].zero_()

    def _nodal_buffer(self):
        if torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("Access kinematic controls on the construction stream")
        return self._solver.nodal

    def nodal_targets(self):
        """Read [1,nodes,4] goals in world coordinates. Zero in w prescribes a node."""
        return self._nodal_buffer().read()

    @torch.no_grad()
    def set_nodal_targets(self, values):
        """Change nodal control after construction, keeping the captured graph."""
        self._nodal_buffer().write(values)
        if self._solver.limiter is not None:
            self._solver.limiter.update_mask(self._solver.model)
        if self._solver.guard is not None:
            self._solver.guard.update_diagonal(self._solver.model)

    def check(self):
        """Synchronize and check contact capacity and finite state."""
        flags = self._graph.status.tolist()
        if (
            flags[_OVERFLOW]
            or flags[_REFRESH]
            or (self.frame and flags[ITER_INDEX] != self.settings.iterations)
        ):
            raise RuntimeError(f"NeDO contact capacity exceeded at or before step {self.frame}.")
        if not (
            torch.isfinite(self._graph.state.positions).all()
            & torch.isfinite(self._graph.state.velocity).all()
        ):
            raise FloatingPointError(f"Nonfinite positions at step {self.frame}")

    def positions(self):
        """Borrow a reusable [n,3] CUDA tensor, overwritten on the next read."""
        self._unpack[0].launch()
        return self._positions

    def velocities(self):
        self._unpack[1].launch()
        return self._velocities
