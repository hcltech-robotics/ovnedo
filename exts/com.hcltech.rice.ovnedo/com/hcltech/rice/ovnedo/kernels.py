"""GPU bridge. Positions are in metres. PhysX transforms use xyzw quaternions."""

import warp as wp

from .nedo.energy.contact import contact_potential, friction_work
from .nedo.solver.graph import _OVERFLOW, _REFRESH, _reset_step_status

wp.set_module_options({"enable_backward": False})


@wp.func
def to_isaac(v: wp.vec3):
    return wp.vec3(v[0], -v[2], v[1])


@wp.func
def to_nedo(v: wp.vec3):
    return wp.vec3(v[0], v[2], -v[1])


@wp.kernel
def unpack(values: wp.array[wp.vec3], inverse: wp.array[wp.int64], dst: wp.array[wp.vec3]):
    i = wp.tid()
    dst[i] = to_isaac(values[inverse[i]])


@wp.func
def box_surface(local: wp.vec3, half: wp.vec3):
    """Closest point and outward unit normal, including interior face projection."""
    closest = wp.min(wp.max(local, -half), half)
    diff = local - closest
    d2 = wp.length_sq(diff)
    if d2 > 1.0e-16:
        return closest, diff / wp.sqrt(d2)
    distance = half - wp.abs(local)
    axis = wp.int32(0)
    if distance[1] < distance[axis]:
        axis = 1
    if distance[2] < distance[axis]:
        axis = 2
    normal = wp.vec3(0.0)
    normal[axis] = wp.where(local[axis] < 0.0, -1.0, 1.0)
    closest[axis] = half[axis] * normal[axis]
    return closest, normal


@wp.kernel
def box_planes(
    vertices: wp.array[wp.vec3],
    old: wp.array[wp.transform],
    next_pose: wp.array[wp.transform],
    owners: wp.array[wp.int32],
    offsets: wp.array[wp.transform],
    half: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
):
    # Each thread writes one linearized plane. Preserve all simultaneous
    # contacts, including points pinched between overlapping contact skins.
    i, j = wp.tid()
    owner = owners[j]
    box = offsets[j]
    if owner >= 0:
        box = next_pose[owner] * box
    vertex = to_isaac(vertices[i])
    local = wp.quat_rotate_inv(box.q, vertex - box.p)
    p, n = box_surface(local, half[j])
    world = wp.transform_point(box, p)
    delta = wp.vec3(0.0)
    if owner >= 0:
        delta = world - wp.transform_point(old[owner], wp.transform_point(offsets[j], p))
    points[i, j] = to_nedo(world)
    motion[i, j] = to_nedo(delta)
    normals[i, j] = to_nedo(wp.quat_rotate(box.q, n))


@wp.kernel
def begin_substep(
    incoming: wp.array[wp.transform],
    previous: wp.array[wp.transform],
    current: wp.array[wp.transform],
    fraction: float,
    forces: wp.array[wp.vec3],
    torques: wp.array[wp.vec3],
    clear: int,
    status: wp.array[int],
    prepare_pending: wp.array[int],
    finish_flag: wp.array[int],
    condition: wp.array[int],
    iterations: int,
):
    i = wp.tid()
    if i == 0:
        _reset_step_status(status, prepare_pending, finish_flag, condition, iterations)
    if i >= incoming.shape[0]:
        return
    if clear:
        forces[i] = wp.vec3(0.0)
        torques[i] = wp.vec3(0.0)
    start = current[i]
    end = incoming[i]
    previous[i] = start
    if fraction == 1.0:
        current[i] = end
    else:
        current[i] = wp.transform(wp.lerp(start.p, end.p, fraction), wp.quat_slerp(start.q, end.q, fraction))


@wp.kernel
def average_wrenches(
    status: wp.array[int], forces: wp.array[wp.vec3], torques: wp.array[wp.vec3], weight: float
):
    i = wp.tid()
    if status[_OVERFLOW] != 0 or status[_REFRESH] != 0:
        forces[i] = wp.vec3(0.0)
        torques[i] = wp.vec3(0.0)
    else:
        forces[i] = forces[i] * weight
        torques[i] = torques[i] * weight


@wp.kernel
def finish_contacts(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    old_points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
    anchors: wp.array2d[wp.vec3],
    feedback: int,
    owners: wp.array[wp.int32],
    poses: wp.array[wp.transform],
    dt: float,
    radius: float,
    stiffness: float,
    friction: float,
    eps: float,
    status: wp.array[int],
    forces: wp.array[wp.vec3],
    torques: wp.array[wp.vec3],
):
    """Retain slip and accumulate each link's reaction about its origin."""
    i, j = wp.tid()
    if status[_OVERFLOW] != 0 or status[_REFRESH] != 0:
        return
    body = owners[j]
    n = normals[i, j]
    p = old_points[i, j]
    gap = wp.dot(x[i] - p, n)
    if anchors.shape[0] > 0:
        d = wp.vec3(0.0)
        if gap < radius:
            u = dt * v[i] - motion[i, j]
            t = u - wp.dot(n, u) * n
            d = t * wp.min(1.0, dt * eps / wp.max(1.0e-12, wp.length(t)))
            if body >= 0:
                d = to_nedo(wp.quat_rotate_inv(poses[body].q, to_isaac(d)))
        anchors[i, j] = d
    if body < 0 or feedback == 0:
        return
    _, load = contact_potential(gap, radius, stiffness)
    if load > 0.0 and wp.isfinite(load) and wp.isfinite(v[i]):
        relative = v[i] * dt - motion[i, j]
        _, tangent = friction_work(relative, n, friction * load, dt * eps)
        f = to_isaac(tangent - n * load)
        wp.atomic_add(forces, body, f)
        wp.atomic_add(torques, body, wp.cross(to_isaac(p) - poses[body].p, f))


@wp.func
def _rigid_surface(local: wp.vec3, kind: int, size: wp.vec3, mesh: wp.uint64):
    if kind == 0:
        p, n = box_surface(local, size)
        return p, n
    if kind == 1 or kind == 2:
        # A sphere is a capsule with a zero-length line segment.
        axis = wp.vec3(0.0, 0.0, wp.clamp(local[2], -size[1], size[1]))
        radial = local - axis
        normal = wp.vec3(1.0, 0.0, 0.0)
        if wp.length_sq(radial) > 1.0e-16:
            normal = wp.normalize(radial)
        return axis + size[0] * normal, normal
    if kind == 3:
        return wp.vec3(local[0], local[1], 0.0), wp.vec3(0.0, 0.0, 1.0)
    # The BVH lives in the rigid body's local frame. Moving bodies never
    # require uploading new vertices or refitting a tree.
    query = wp.mesh_query_point_sign_parity(mesh, local, 1.0e8)
    if query.result:
        hit = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        delta = local - hit
        if wp.length_sq(delta) > 1.0e-14:
            return hit, query.sign * wp.normalize(delta)
        return hit, wp.mesh_eval_face_normal(mesh, query.face)
    up = wp.vec3(0.0, 0.0, 1.0)
    return local - 1.0e8 * up, up


@wp.kernel
def shape_planes(
    vertices: wp.array[wp.vec3],
    old: wp.array[wp.transform],
    next_pose: wp.array[wp.transform],
    owners: wp.array[wp.int32],
    offsets: wp.array[wp.transform],
    dimensions: wp.array[wp.vec3],
    kinds: wp.array[wp.int32],
    meshes: wp.array[wp.uint64],
    points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
):
    i, j = wp.tid()
    owner = owners[j]
    pose = offsets[j]
    if owner >= 0:
        pose = next_pose[owner] * pose
    local = wp.quat_rotate_inv(pose.q, to_isaac(vertices[i]) - pose.p)
    p, n = _rigid_surface(local, kinds[j], dimensions[j], meshes[j])
    world = wp.transform_point(pose, p)
    delta = wp.vec3(0.0)
    if owner >= 0:
        delta = world - wp.transform_point(old[owner], wp.transform_point(offsets[j], p))
    points[i, j] = to_nedo(world)
    motion[i, j] = to_nedo(delta)
    normals[i, j] = to_nedo(wp.quat_rotate(pose.q, n))


# Friction is still bounded by mu times normal load. Carry a fraction of
# the previous contact's elastic slip, expressed in the rigid body's frame.
# Only the tangential displacement changes. A separated contact has no memory.
@wp.kernel(enable_backward=False)
def restore_slip(
    positions: wp.array[wp.vec3],
    normals: wp.array2d[wp.vec3],
    points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    anchors: wp.array2d[wp.vec3],
    owners: wp.array[int],
    poses: wp.array[wp.transform],
    radius: float,
    weight: float,
):
    i, j = wp.tid()
    if wp.dot(positions[i] - points[i, j], normals[i, j]) < radius:
        d = anchors[i, j]
        if owners[j] >= 0:
            d = to_nedo(wp.quat_rotate(poses[owners[j]].q, to_isaac(d)))
        motion[i, j] -= weight * (d - wp.dot(d, normals[i, j]) * normals[i, j])
