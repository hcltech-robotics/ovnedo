"""Safeguard learned updates on small or coarsely discretized deformables.

The network pools across the mesh to estimate the update scale. With very
few free nodes that estimate can grow even as the force residual vanishes.
Use an implicit predictor, then bound displacement relative to a local
preconditioned residual. The full NeDO energy, network, history and DAT
projection still run at each iteration.
"""

import torch
import warp as wp

from .nedo.energy.contact import contact_potential, friction_work
from .nedo.warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.func
def _slide(free: wp.vec3, capacity: float, eps: float):
    """Proximal map of NeDO's smoothed Coulomb friction on a tangent plane."""
    length = wp.length(free)
    if length < 1.0e-12:
        return wp.vec3(0.0)
    distance = length - capacity
    if distance < eps:
        # Solve d + c (d/e)(2 - d/e) = length on [0, e].
        # Rationalization avoids cancellation as the displacement vanishes.
        h = eps + 2.0 * capacity
        distance = 2.0 * eps * length / (h + wp.sqrt(wp.max(0.0, h * h - 4.0 * capacity * length)))
    return (distance / length) * free


@wp.kernel
def _safeguard(
    x: wp.array[wp.vec3],
    gradient: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    mass: wp.array[float],
    fixed: wp.array[wp.bool],
    diagonal: wp.array[float],
    points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
    radius: float,
    stiffness: float,
    friction: float,
    epsilon: float,
    dt: float,
    gravity: float,
    predictor: int,
):
    i = wp.tid()
    if fixed[i]:
        return
    p = x[i]
    k = mass[i] / (dt * dt)
    g = wp.vec3(0.0)
    if predictor != 0:
        # x is the damped inertial target. The vertical axis in NeDO is Y.
        p = p - wp.vec3(0.0, gravity * dt * dt, 0.0)
    else:
        g = gradient[i]
        k += diagonal[i]

    # Treat the deepest rigid contact implicitly. All remaining contacts,
    # elasticity, gravity and inertia still contribute to the full residual.
    gap = float(radius)
    key = wp.int32(-1)
    for j in range(points.shape[1]):
        distance = wp.dot(p - points[i, j], normals[i, j])
        if distance < gap:
            gap = distance
            key = j
    step = -g / k
    if key != -1:
        n = normals[i, key]
        gn = wp.dot(n, g)
        u = p - previous[i] - motion[i, key]
        tangent = u - wp.dot(n, u) * n
        load = wp.float32(0.0)
        shear = wp.vec3(0.0)
        if predictor == 0:
            # Remove the current rigid load before inserting the implicit one.
            _, load = contact_potential(gap, radius, stiffness)
            _, shear = friction_work(u, n, friction * load, epsilon)
        free = tangent - (g - gn * n - shear) / k
        q = radius - gap + (gn + load) / k
        depth = q
        if q > 0.0:
            depth = 2.0 * q / (1.0 + wp.sqrt(1.0 + 4.0 * q * stiffness / (radius * k)))
        force = stiffness * wp.max(0.0, depth) * wp.max(0.0, depth) / radius
        slide = _slide(free, friction * force / k, epsilon)
        step = (radius - gap - depth) * n + slide - tangent
    if predictor == 0:
        # Retain the learned proposal inside the trust region. Its radius
        # shrinks with the residual, including at stationary equilibrium.
        delta = proposed[i] - p - step
        step += delta * wp.min(1.0, 0.5 * wp.length(step) / wp.max(1.0e-15, wp.length(delta)))
    proposed[i] = p + step


def _diagonal(model):
    """Lumped rest stiffness from linear shape gradients of a P1 simplex."""
    result = torch.zeros_like(model.vertex_mass)

    def accumulate(ids, gradients, weights):
        # Under-relax Jacobi updates using the off-diagonal coupling
        # between free vertices. Pinned neighbors contribute no increment.
        length = gradients.norm(dim=-1)
        free = length.masked_fill(model.pinned[ids.long()], 0.0)
        lumped = 0.5 * (length + free.sum(1, keepdim=True))
        stiffness = weights[:, None] * length * lumped
        result.index_add_(0, ids.ravel().long(), stiffness.ravel())

    if model.tets is None:
        ids = model.faces
        dm = model.dm_inverse.reshape(len(ids), 2, 2)
        weights = model.face_area * (2 * model.material.tri_ke + model.material.tri_ka)
    else:
        ids = model.tets
        dm = model.tet_dm_inverse.reshape(len(ids), 3, 3)
        mu, lam = model.tet_material.lame
        weights = model.tet_volume * (2 * mu + lam)
    gradient = torch.cat((-dm.sum(1, keepdim=True), dm), dim=1)
    accumulate(ids, gradient, weights)
    if len(model.bending_indices):
        # The angle gradient of each free corner has length equal to
        # its inverse height. The two edge endpoints share the reaction.
        hinges = model.bending_indices.long()
        i, j, k, other = model.rest[hinges].unbind(1)
        edge = other - k
        norm2 = (edge * edge).sum(1, keepdim=True)

        def corner(offset, sign):
            normal = torch.linalg.cross(edge, offset) * sign
            distance = (edge * offset).sum(1, keepdim=True) / norm2
            grad = normal * norm2.sqrt() / normal.square().sum(1, keepdim=True).clamp_min(1.0e-18)
            return grad, distance

        a, s = corner(i - k, 1)
        b, t = corner(j - k, -1)
        end = -s * a - t * b
        gradients = torch.stack((a, b, -a - b - end, end), 1)
        accumulate(hinges, gradients, model.bending_weight)
    return result


class Safeguard:
    """Capture one predictor and one proposal correction in the solver graph."""

    def __init__(self, model, energy, planes):
        self.energy = energy
        self.pair = None
        self.material = model.material
        self.cfg = model.config
        self.diagonal = _diagonal(model)
        self.resident = [
            from_torch(model.vertex_mass),
            from_torch(model.pinned),
            from_torch(self.diagonal),
        ]
        if planes is None:
            empty = wp.empty((len(model.rest), 0), dtype=wp.vec3, device=str(model.rest.device))
            self.resident.extend([empty] * 3)
        else:
            self.resident.extend(
                from_torch(t, dtype=wp.vec3)
                for t in (planes.collision_points, planes.collision_displacement, planes.collision_normals)
            )

    def update_diagonal(self, model):
        # Mask changes alter free-neighbor coupling. Keep the graph pointer.
        self.diagonal.copy_(_diagonal(model))

    def gradient(self, candidate, inertial, current, *args, **kwargs):
        # The existing iteration graph calls energy.gradient immediately
        # before inference. Borrow its residual without an additional pass.
        g = self.energy.gradient(candidate, inertial, current, *args, **kwargs)
        self.pair = (candidate, g, current)
        return g

    def constrain(self, proposed):
        if self.pair is not None:
            args, self.pair = self.pair, None
            self._launch(*args, proposed, False)

    def predict(self, inertial, previous, target):
        self._launch(inertial, inertial, previous, target, True)

    def _launch(self, x, g, old, target, predictor):
        cfg = self.cfg
        wp.launch(
            _safeguard,
            len(x),
            inputs=[
                *[from_torch(t, dtype=wp.vec3) for t in (x, g, old, target)],
                *self.resident,
                cfg.body_contact_radius,
                cfg.body_contact_stiffness,
                self.material.friction,
                cfg.friction_eps * cfg.dt,
                cfg.dt,
                cfg.gravity,
                int(predictor),
            ],
            stream=warp_stream(x.device),
            block_dim=64,
        )
