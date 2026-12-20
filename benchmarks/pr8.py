"""Time Newton-Neural PR #8 with the same live PhysX arm and feedback as ovnedo."""

import os
import sys
from importlib.machinery import PathFinder
from importlib.metadata import DistributionFinder, MetadataPathFinder
from pathlib import Path

import torch
import warp as wp
from com.hcltech.rice.ovnedo.session import Binding, Session, _Bodies
from com.hcltech.rice.ovnedo.settings import Settings
from franka import DT, LINKS
from isaacsim.core.simulation_manager import SimulationManager as SM

SITE = Path(__file__).resolve().with_name("pip_prebundle")


class _NewtonPackages:
    """Resolve only the two comparison packages ahead of Kit's own Newton."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname.partition(".")[0] in ("newton", "newton_neural"):
            return PathFinder.find_spec(fullname, [str(SITE)] if path is None else path)
        return None

    @staticmethod
    def find_distributions(context=None):
        if context is not None and context.name in ("newton", "newton-neural"):
            return MetadataPathFinder.find_distributions(
                DistributionFinder.Context(name=context.name, path=[str(SITE)])
            )
        return ()


def _packages():
    if not (SITE / "newton_neural").is_dir():
        raise RuntimeError("Install benchmarks/requirements.txt into benchmarks/pip_prebundle first.")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    sys.meta_path.insert(0, _NewtonPackages)
    sys.path.insert(0, str(SITE))
    import newton
    import newton_neural

    if newton.__version__ != "1.8.0" or not all(
        Path(module.__file__).resolve().is_relative_to(SITE) for module in (newton, newton_neural)
    ):
        raise RuntimeError("Run the PR comparison with its pinned dependencies in a fresh process.")
    return newton, newton_neural.nedo.SolverNeDO


class NewtonSession(Session):
    def __init__(self, prim, fold):
        binding = _NewtonBinding(prim, fold)
        self._activate({str(prim.GetPath()): binding}, DT, 30)


class _NewtonBinding(Binding):
    def __init__(self, prim, fold):
        self.bodies = _Bodies(SM.get_physics_simulation_view(), prim, ())
        if [Path(p).name for p in self.bodies.index] != LINKS:
            raise RuntimeError("Unexpected Franka link order")
        self._solver = _NewtonFold(fold, self.bodies.poses[-3:])
        self.bodies.connect(self.solver)


VERTEX_CAP = 128
EDGE_CAP = 256


def transform(p):
    return wp.transform(wp.vec3(*map(float, p[:3])), wp.quat(*map(float, p[3:])))


@wp.kernel(enable_backward=False)
def _check_rows(counts: wp.array[int], limit: int, overflow: wp.array[int], index: int):
    i = wp.tid()
    wp.atomic_max(overflow, index, counts[i])
    if counts[i] > limit:
        wp.atomic_max(overflow, 0, counts[i] - limit)


@wp.kernel(enable_backward=False)
def _reactions(
    limit: wp.array[int],
    shape: wp.array[int],
    body: wp.array[int],
    com: wp.array[wp.vec3],
    x: wp.array[wp.transform],
    wrenches: wp.array[wp.spatial_vector],
    offset: int,
    finger: int,
    overflow: wp.array[int],
    forces: wp.array[wp.vec3],
    torques: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= limit[0] or overflow[0] != 0:
        return
    b = body[shape[i]]
    if b < 0:
        return
    # Newton exports world wrenches about each body's COM. PhysX consumes
    # these about the origin of the link transform.
    f = wp.spatial_top(wrenches[i + offset])
    tau = wp.spatial_bottom(wrenches[i + offset]) + wp.cross(wp.quat_rotate(x[b].q, com[b]), f)
    if wp.isfinite(f) and wp.isfinite(tau):
        wp.atomic_add(forces, b + finger, f)
        wp.atomic_add(torques, b + finger, tau)


class _NewtonFold:
    def __init__(self, fold, live):
        newton, SolverNeDO = _packages()
        self.settings = Settings(iterations=5, feedback=True)
        initial = live.cpu().numpy()
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        gripper = {
            name: b.add_body(xform=transform(pose), label=name, is_kinematic=True)
            for name, pose in zip(LINKS[-3:], initial)
        }
        # Newton combines contact stiffness arithmetically and friction
        # geometrically. Match .8 / 1000 against a sheet with .3 / 300.
        cfg = b.ShapeConfig()
        cfg.ke = 1700.0
        cfg.kd = 0.0
        cfg.mu = 0.8**2 / 0.3
        cfg.margin = 0.0
        for box in fold.boxes:
            b.add_shape_box(
                gripper.get(box.link, -1),
                xform=transform([*box.center, *box.xyzw]),
                hx=float(box.half[0]),
                hy=float(box.half[1]),
                hz=float(box.half[2]),
                cfg=cfg,
            )
        b.add_cloth_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=fold.vertices,
            indices=fold.triangles.ravel(),
            density=0.4,
            tri_ke=25.0,
            tri_ka=40.0,
            tri_kd=0.0,
            edge_ke=0.001,
            edge_kd=0.0,
            particle_radius=0.008,
        )
        b.color()
        model = b.finalize(device="cuda:0")
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 300.0, 0.0, 0.3
        pipeline = newton.CollisionPipeline(
            model,
            soft_contact_gap=0.007,
            include_static_kinematic_pairs=False,
            soft_contact_max=len(fold.vertices) * len(fold.boxes),
        )
        self.model = model
        self.solver = SolverNeDO(
            model,
            iterations=self.settings.iterations,
            integrate_with_external_rigid_solver=True,
            particle_enable_self_contact=True,
            particle_self_contact_detector="spatial_hashing",
            particle_self_contact_margin=0.002,
            particle_self_contact_gap=0.005,
            particle_topological_contact_filter_threshold=1,
            particle_vertex_contact_buffer_size=VERTEX_CAP,
            particle_edge_contact_buffer_size=EDGE_CAP,
            precision="fp16",
            compile=True,
            collision_pipeline=pipeline,
        )
        self.a = model.state()
        self.b = model.state()
        self.control = model.control()
        self.poses = wp.from_torch(live, dtype=wp.transform)
        self.observables = self.solver.observables(["contact_f"])
        self.overflow = wp.zeros(4, dtype=wp.int32, device=model.device)
        self.f = wp.zeros(len(LINKS), dtype=wp.vec3, device=model.device)
        self.tau = wp.zeros_like(self.f)
        self.forces = wp.to_torch(self.f)
        self.torques = wp.to_torch(self.tau)
        self.stream = wp.stream_from_torch(torch.cuda.current_stream())
        self._tick()
        wp.synchronize()
        with wp.ScopedCapture(device=model.device) as capture:
            self._tick()
        self.graph = capture.graph
        self.a.assign(self.model.state())
        self.b.assign(self.a)
        self.solver.reset(self.a)
        self.overflow.zero_()
        self.f.zero_()
        self.tau.zero_()
        wp.synchronize()

    def _tick(self):
        wp.copy(self.b.body_q, self.poses)
        self.a.clear_forces()
        self.solver.step(self.a, self.b, self.control, None, DT, observables=self.observables)
        c = self.solver.contacts
        info = self.solver.trimesh_collision_info
        for index, (counts, size) in enumerate(
            (
                (info.vertex_colliding_triangles_count, VERTEX_CAP),
                (info.edge_colliding_edges_count, EDGE_CAP),
                (c.soft_contact_count, c.soft_contact_max),
            ),
            1,
        ):
            wp.launch(_check_rows, len(counts), inputs=[counts, size, self.overflow, index])
        self.f.zero_()
        self.tau.zero_()
        wp.launch(
            _reactions,
            c.soft_contact_max,
            inputs=[
                c.soft_contact_count,
                c.soft_contact_shape,
                self.model.shape_body,
                self.model.body_com,
                self.b.body_q,
                self.observables.contact_f,
                c.rigid_contact_max,
                len(LINKS) - 3,
                self.overflow,
                self.f,
                self.tau,
            ],
        )
        self.a.assign(self.b)

    def step(self):
        wp.capture_launch(self.graph, stream=self.stream)

    def positions(self):
        return wp.to_torch(self.a.particle_q)

    def velocities(self):
        return wp.to_torch(self.a.particle_qd)

    def check(self):
        peaks = wp.to_torch(self.overflow).tolist()
        if peaks[0]:
            raise RuntimeError(f"Newton contact buffer overflow, peak counts {peaks[1:]}")
        if not torch.isfinite(self.positions()).all():
            raise FloatingPointError("Newton returned nonfinite positions")
