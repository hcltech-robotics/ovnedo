# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
import torch
import warp as wp

from ..config import SolverConfig
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .kernels import (
    build_primitive_boxes,
    cloth_both_gradient,
    cloth_ee_gradient,
    cloth_vt_gradient,
    elastic_boxes,
    elasticity_gradient,
    vertex_gradient,
    vertex_gradient4,
)


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


class Energy:
    """Physical incremental potential and analytical gradients."""

    paired = False

    def __init__(self, model, solver_config: SolverConfig | None = None):
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        self.contact_launch_size = sm_count * 12 * 256
        self.has_cloth_elasticity = model.tets is None

        dev = model.rest.device
        self._empty_grad_table = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_grad_table, dtype=wp.vec3)
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_boxes = from_torch(torch.empty((0, 4), dtype=torch.int32, device=dev), dtype=wp.vec4i)
        self._drift_stats = torch.tensor(
            [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0, 0],
            dtype=torch.int32,
            device=dev,
        )
        self._drift_stats_wp = from_torch(self._drift_stats)
        self._vert_boxes = torch.empty((len(model.rest), 4), dtype=torch.int32, device=dev)
        self._face_boxes = torch.empty((len(model.faces), 4), dtype=torch.int32, device=dev)
        self._edge_boxes = torch.empty((len(model.edges), 4), dtype=torch.int32, device=dev)
        self._vert_boxes_wp = from_torch(self._vert_boxes, dtype=wp.vec4i)
        self._face_boxes_wp = from_torch(self._face_boxes, dtype=wp.vec4i)
        self._edge_boxes_wp = from_torch(self._edge_boxes, dtype=wp.vec4i)

        # Keep backing int32 tensors alive for static Warp array views.
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse,
            model.face_area,
            model.bending_indices.int().contiguous(),
            model.bending_weight,
            model.edges.int().contiguous(),
        )
        self.static = [from_torch(tensor) for tensor in self._static_tensors]

    @torch.no_grad()
    def gradient(
        self,
        candidate,
        inertial,
        current,
        body_contact=None,
        *,
        cloth_pairs,
        cloth_stiffness=None,
        body_stiffness=None,
        pair_counts=None,
        reference=None,
    ):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = torch.empty_like(candidate)
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x = (candidate, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)

        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            parallel = (
                self.paired and body_contact is not None and body_contact.collision_points.shape[1] >= 4
            )
            self.launcher.launch(
                vertex_gradient4 if parallel else vertex_gradient,
                ((len(candidate) * 4 + 31) // 32) * 32 if parallel else len(candidate),
                inputs=[
                    x,
                    inertia,
                    previous,
                    mass,
                    config.dt,
                    config.gravity,
                    *body,
                    config.body_contact_radius,
                    body_k,
                    material.friction,
                    epsilon,
                    grad_arg,
                    self._drift_stats_wp,
                ],
            )
            elastic_count = (
                max(len(model.faces), len(model.bending_indices)) if self.has_cloth_elasticity else 0
            )
            fuse = bool(
                elastic_count
                and cloth_pairs is not None
                and cloth_k
                and self.paired
                and (len(cloth_pairs.vertex_ids) or len(cloth_pairs.edge_a))
            )
            if elastic_count and not fuse:
                self.launcher.launch(
                    elasticity_gradient,
                    elastic_count,
                    inputs=[
                        x,
                        faces,
                        dm,
                        area,
                        hinges,
                        bending_weight,
                        material.tri_ke,
                        bulk,
                        slope,
                        grad_arg,
                    ],
                )
            if cloth_pairs is not None and cloth_k != 0.0:
                counts = self._empty_counts if pair_counts is None else pair_counts
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                use_buckets = (
                    cloth_pairs.bucket_ends is not None
                    and cloth_pairs.bucket_radius > 0.0
                    and reference is not None
                    and len(reference) == len(candidate)
                )
                ref_arg = (reference, wp.vec3) if use_buckets else self._empty_grad_1d
                b_ends = cloth_pairs.bucket_ends if use_buckets else self._empty_counts
                b_rad = float(cloth_pairs.bucket_radius) if use_buckets else 0.0
                if vt_cap or ee_cap:
                    v_boxes = self._vert_boxes_wp if vt_cap else self._empty_boxes
                    f_boxes = self._face_boxes_wp if vt_cap else self._empty_boxes
                    e_boxes = self._edge_boxes_wp if ee_cap else self._empty_boxes
                    prim_raw = max(
                        elastic_count if fuse else 0,
                        len(candidate) if (use_buckets or vt_cap) else 0,
                        len(model.faces) if vt_cap else 0,
                        len(model.edges) if ee_cap else 0,
                    )
                    prim_dim = ((prim_raw + 255) // 256) * 256
                    inputs = [
                        x,
                        ref_arg,
                        faces,
                        edges,
                        v_boxes,
                        f_boxes,
                        e_boxes,
                        config.cloth_contact_radius,
                        self._drift_stats_wp,
                    ]
                    if fuse:
                        prim_dim *= 4
                        inputs.extend(
                            [dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, grad_arg]
                        )
                    self.launcher.launch(
                        elastic_boxes if fuse else build_primitive_boxes, prim_dim, inputs=inputs
                    )
                if vt_cap and ee_cap and self.paired:
                    stride = ((self.contact_launch_size // 2 + 31) // 32) * 32
                    self.launcher.launch(
                        cloth_both_gradient,
                        stride * 3,
                        inputs=[
                            x,
                            previous,
                            faces,
                            edges,
                            v_boxes,
                            f_boxes,
                            e_boxes,
                            cloth_pairs.vertex_ids,
                            cloth_pairs.face_ids,
                            cloth_pairs.edge_a,
                            cloth_pairs.edge_b,
                            config.cloth_contact_radius,
                            cloth_k,
                            cloth_friction,
                            epsilon,
                            self.solver_config.edge_eps,
                            counts,
                            self._drift_stats_wp,
                            b_ends,
                            b_rad,
                            stride,
                            grad_arg,
                        ],
                    )
                    return gradient
                if vt_cap:
                    stride = min(vt_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_vt_gradient,
                        stride,
                        inputs=[
                            x,
                            previous,
                            faces,
                            v_boxes,
                            f_boxes,
                            cloth_pairs.vertex_ids,
                            cloth_pairs.face_ids,
                            config.cloth_contact_radius,
                            cloth_k,
                            cloth_friction,
                            epsilon,
                            counts,
                            self._drift_stats_wp,
                            b_ends,
                            b_rad,
                            stride,
                            grad_arg,
                        ],
                    )
                if ee_cap:
                    stride = min(ee_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_ee_gradient,
                        stride,
                        inputs=[
                            x,
                            previous,
                            edges,
                            e_boxes,
                            cloth_pairs.edge_a,
                            cloth_pairs.edge_b,
                            config.cloth_contact_radius,
                            cloth_k,
                            cloth_friction,
                            epsilon,
                            self.solver_config.edge_eps,
                            counts,
                            self._drift_stats_wp,
                            b_ends,
                            b_rad,
                            stride,
                            grad_arg,
                        ],
                    )
        return gradient
