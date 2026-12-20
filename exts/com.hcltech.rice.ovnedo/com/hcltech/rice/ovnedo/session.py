"""Isaac Sim binding. Keep rigid dynamics and controls in PhysX."""

import math
from dataclasses import replace

import torch
import warp as wp
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

from . import usd
from .solver import Deformable


class _Bodies:
    """Alias GPU rigid views or transfer the small pose and wrench arrays for CPU PhysX."""

    def __init__(self, sim, prim, shapes):
        self.views = []
        self.index = {}
        self.device = str(sim.device)
        self.cpu = self.device == "cpu"
        self.cloth_device = f"cuda:{torch.cuda.current_device()}" if self.cpu else self.device
        self.host = self.stream = None
        root = prim.GetRelationship("nedo:articulation").GetTargets()
        if root:
            if len(root) != 1:
                raise ValueError("Use one articulation per NeDO binding")
            art = sim.create_articulation_view(str(root[0]))
            if not art or art.count != 1:
                raise ValueError(f"Expected one live articulation at {root[0]}")
            # Links may be nested or have names disambiguated by the tensor API.
            self._add(art, art.get_link_transforms, [str(path) for path in art.link_paths[0]])
        paths = {s.body for s in shapes if s.body is not None}
        other = sorted(paths - self.index.keys())
        if other:
            rigid = sim.create_rigid_body_view(other)
            if not rigid or rigid.count != len(other):
                raise ValueError(f"Rigid paths did not resolve uniquely: {other}")
            self._add(rigid, rigid.get_transforms, list(map(str, rigid.prim_paths)))
        self.poses = None
        if self.views:
            if len(self.views) == 1:
                self.poses = self.views[0][2]
            else:
                self.poses = torch.cat([v[2] for v in self.views], dim=0)
            if self.cpu:
                self.poses = self.poses.to(self.cloth_device)
        self.colliders = [replace(s, body=self.index[s.body] if s.body else -1) for s in shapes]
        self.wrenches = []

    def _add(self, view, get, names):
        poses = wp.to_torch(get()).reshape(-1, 7)
        start = len(self.index)
        if len(poses) != len(names) or len(set(names)) != len(names) or self.index.keys() & set(names):
            raise RuntimeError("Pose view must have exactly one row per body path")
        self.index.update({name: start + i for i, name in enumerate(names)})
        ids = wp.array(list(range(view.count)), device=self.device, dtype=wp.int32)
        self.views.append((view, get, poses, slice(start, start + len(names)), ids))

    def exchange(self, feedback):
        if feedback and self.cpu and self.views:
            self.stream = torch.cuda.current_stream(self.cloth_device)
            self.host = (
                torch.empty_like(self.poses, device="cpu", pin_memory=True),
                torch.zeros((2, len(self.poses), 3), dtype=self.poses.dtype, device="cpu", pin_memory=True),
            )
        return self.host

    def wait(self):
        if self.stream is not None:
            self.stream.synchronize()

    def read(self):
        for _, get, cache, rows, _ in self.views:
            values = get()
            if values.ptr != cache.data_ptr():
                raise RuntimeError("PhysX pose buffer changed. Rebind after resetting the stage.")
            # With feedback the previous pre-step has already waited for
            # the graph. Without that barrier keep the synchronous upload.
            if self.host is not None:
                self.host[0][rows].copy_(cache)
            elif self.cpu or len(self.views) > 1:
                self.poses[rows].copy_(cache)

    def connect(self, solver):
        if solver.settings.feedback and self.views:
            targets = self.host[1] if self.host is not None else (solver.forces, solver.torques)
            for view, _, _, rows, ids in self.views:
                force, torque = [
                    wp.from_torch(x[rows].view(view.count, -1, 3) if hasattr(view, "max_links") else x[rows])
                    for x in targets
                ]
                self.wrenches.append((view, force, torque, ids))

    def apply(self):
        self.wait()
        for view, force, torque, ids in self.wrenches:
            view.apply_forces_and_torques_at_position(force, torque, None, ids, True)


class Binding:
    handle = None

    def grab(self, vertex):
        """Hold a free node and its incident patch. Release the returned handle when done."""
        from .grab import Grab

        return Grab(self, vertex)

    def __init__(self, sim, prim, dt):
        self.path = str(prim.GetPath())
        x, cells, self.world_to_local = usd.geometry(prim)
        self.shape = (1, len(x), 3)
        self.count = 1
        self.prim_paths = [self.path]
        self.max_simulation_nodes_per_body = len(x)
        self.max_simulation_elements_per_body, self.num_nodes_per_element = cells.shape
        self.bodies = _Bodies(sim, prim, usd.collision_shapes(prim))
        settings = usd.parameters(prim, dt)
        pins = list(prim.GetAttribute("nedo:pinned").Get() or [])
        self._solver = Deformable(
            x,
            cells,
            device=self.bodies.cloth_device,
            settings=settings,
            poses=self.bodies.poses,
            host=self.bodies.exchange(settings.feedback),
            colliders=self.bodies.colliders,
            cut_pairs=prim.GetCustomDataByKey("nedo:cutPairs") or (),
            pinned=pins,
        )
        self.bodies.connect(self.solver)
        self.device = str(self.solver.device)
        self._cells = torch.as_tensor(cells, device=self.device, dtype=torch.int32).unsqueeze(0)

    def is_valid(self):
        return self._solver is not None

    @property
    def solver(self):
        if not self.is_valid():
            raise RuntimeError("Reacquire the deformable view after cutting or stopping")
        return self._solver

    def _close(self):
        if self.handle is not None:
            self.handle.release()
        if self.bodies is not None:
            self.bodies.wait()
        self._cells = self._solver = self.bodies = None

    def get_simulation_element_indices(self):
        if not self.is_valid():
            raise RuntimeError("Reacquire the deformable view after cutting or stopping")
        return self._cells

    def get_simulation_nodal_positions(self):
        return self.solver.positions().unsqueeze(0)

    def get_simulation_nodal_velocities(self):
        return self.solver.velocities().unsqueeze(0)

    def _values(self, values, indices):
        from .backends import _nodes

        return _nodes(values, indices, self.shape, self.solver.device)[0]

    def set_simulation_nodal_positions(self, values, indices=None):
        self.solver.set_state(positions=self._values(values, indices))
        from .extension import runtime

        if runtime().presenter:
            runtime().presenter.frame = -1

    def set_simulation_nodal_velocities(self, values, indices=None):
        self.solver.set_state(velocities=self._values(values, indices))

    def get_simulation_nodal_kinematic_targets(self):
        return self.solver.nodal_targets()

    def set_simulation_nodal_kinematic_targets(self, values, indices=None):
        from .backends import _nodes

        if self.handle is not None:
            raise RuntimeError("Release the active grab before replacing nodal targets")
        data = _nodes(values, indices, (*self.shape[:2], 4), self.device)
        self.solver.set_nodal_targets(data)


class Session:
    """Own and release all callbacks for a stage. Build after Physics Setup."""

    def __init__(self, stage, dt, *, check_every=30):
        sim = SimulationManager.get_physics_simulation_view()
        if SimulationManager.get_active_physics_engine() != "physx" or not sim:
            raise RuntimeError("Initialize the Isaac Sim PhysX engine before binding NeDO")
        if not torch.cuda.is_available():
            raise RuntimeError("The NeDO solver requires a CUDA GPU")
        bindings = {str(p.GetPath()): Binding(sim, p, dt) for p in usd.bound_meshes(stage)}
        self._activate(bindings, dt, check_every)

    def _activate(self, bindings, dt, check_every):
        self.dt = dt
        self.error = None
        self.frame = 0
        self.check_every = check_every
        self.bindings = bindings
        if not self.bindings:
            raise ValueError("No mesh on this stage has nedo:enabled")
        self._ids = []
        try:
            if any(b.bodies.wrenches for b in self.bindings.values()):
                # CPU controllers can issue their targets while CUDA finishes the
                # last cloth step. Apply its reaction before the same rigid tick.
                order = int(any(b.bodies.cpu for b in self.bindings.values()))
                self._ids.append(
                    SimulationManager.register_callback(
                        self._pre, SimulationEvent.PHYSICS_PRE_STEP, order=order
                    )
                )
            self._ids.append(
                SimulationManager.register_callback(self._post, SimulationEvent.PHYSICS_POST_STEP)
            )
        except Exception:
            self.close()
            raise

    def _pre(self, dt, context):
        if self.error or not self.frame:
            return
        try:
            for b in self.bindings.values():
                b.bodies.apply()
        except Exception as exc:
            self.error = exc
            raise

    def _post(self, dt, context):
        if self.error:
            return
        try:
            if not math.isclose(dt, self.dt, rel_tol=1.0e-5):
                raise RuntimeError(f"Physics timestep changed from {self.dt} to {dt}. Rebind NeDO.")
            for b in self.bindings.values():
                b.bodies.read()
                b.solver.step()
            self.frame += 1
            if self.check_every and self.frame % self.check_every == 0:
                self.check()
        except Exception as exc:
            self.error = exc
            raise

    def check(self):
        if self.error:
            raise RuntimeError("ovnedo callback failed") from self.error
        for b in self.bindings.values():
            b.solver.check()

    def close(self):
        for uid in self._ids:
            SimulationManager.deregister_callback(uid)
        self._ids.clear()
        for binding in self.bindings.values():
            binding._close()
        self.bindings.clear()
