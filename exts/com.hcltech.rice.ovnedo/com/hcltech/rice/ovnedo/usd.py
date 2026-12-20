"""OpenUSD bindings for assigning a NeDO owner to a mesh before Play."""

from dataclasses import fields
from math import ceil
from operator import index

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .settings import Settings
from .shapes import Collider, closed_mesh


def _check_owner(prim):
    if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.TetMesh)):
        raise TypeError("NeDO requires a triangle Mesh or TetMesh")
    if (
        prim.HasAPI(UsdPhysics.RigidBodyAPI)
        or prim.HasAPI(UsdPhysics.CollisionAPI)
        or any("Deformable" in schema or "ParticleCloth" in schema for schema in prim.GetAppliedSchemas())
    ):
        raise ValueError(f"{prim.GetPath()} already has a physics owner. Bind NeDO to a plain mesh.")
    parent = prim.GetParent()
    while parent and not parent.IsPseudoRoot():
        if parent.HasAPI(UsdPhysics.RigidBodyAPI) or any(
            "DeformableBody" in s for s in parent.GetAppliedSchemas()
        ):
            raise ValueError(f"Physics-owned parent {parent.GetPath()} would double-transform this asset")
        parent = parent.GetParent()


def bind(prim, *, colliders=(), articulation=None, pinned=(), **options):
    """Author persistent settings and relationships. This does not change the stage physics engine."""
    points, _, _ = geometry(prim)
    colliders = [Sdf.Path(str(p)) for p in colliders]
    if len(set(colliders)) != len(colliders) or prim.GetPath() in colliders:
        raise ValueError("List each rigid collider exactly once and exclude the deformable")
    shapes = collision_shapes(prim, paths=colliders)
    if articulation:
        target = prim.GetStage().GetPrimAtPath(articulation)
        if not target or not any(s.body and s.body.startswith(str(articulation) + "/") for s in shapes):
            raise ValueError("The articulation needs at least one collider on a link")
    pinned = [index(i) for i in pinned]
    if len(set(pinned)) != len(pinned) or any(i < 0 or i >= len(points) for i in pinned):
        raise ValueError("Pins must be unique, valid rest vertex indices")
    if "dt" in options:
        raise ValueError("Set the rigid timestep on the PhysicsScene and choose NeDO substeps")
    if prim.IsA(UsdGeom.TetMesh):
        options.setdefault("density", 1000.0)
    params = Settings(**options)
    for name, value in vars(params).items():
        if name == "dt":
            continue
        if name in ("gravity", "substeps") and name not in options:
            # A referenced asset may still supply a value after clearing the
            # local opinion. Block that value when returning to automatic mode.
            attr = prim.GetAttribute("nedo:" + name)
            if attr and attr.HasValue():
                attr.Block()
            continue
        typ = {int: Sdf.ValueTypeNames.Int, bool: Sdf.ValueTypeNames.Bool}.get(
            Settings.__annotations__[name], Sdf.ValueTypeNames.Double
        )
        prim.CreateAttribute("nedo:" + name, typ).Set(value)
    prim.CreateAttribute("nedo:pinned", Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray(list(pinned)))
    # Do not dirty or override inherited relationship lists on a solver
    # toggle. Fabric treats redundant USD relationship notices as attributes.
    for key, paths in (
        ("nedo:colliders", colliders),
        ("nedo:articulation", [Sdf.Path(str(articulation))] if articulation else []),
    ):
        rel = prim.GetRelationship(key)
        if not rel:
            rel = prim.CreateRelationship(key)
        if rel.GetTargets() != paths:
            rel.SetTargets(paths)
    prim.CreateAttribute("nedo:enabled", Sdf.ValueTypeNames.Bool).Set(True)


def disable(prim):
    """Disable this solver on the next Play. Keep material and collider settings."""
    if not prim.HasAttribute("nedo:enabled"):
        raise ValueError(f"{prim.GetPath()} has no NeDO binding")
    prim.GetAttribute("nedo:enabled").Set(False)


def bound_meshes(stage):
    for prim in stage.Traverse():
        if prim.HasAttribute("nedo:enabled") and prim.GetAttribute("nedo:enabled").Get():
            yield prim


def parameters(prim, dt):
    data = {}
    for f in fields(Settings):
        attr = prim.GetAttribute("nedo:" + f.name)
        if attr and f.name != "dt" and attr.HasValue():
            data[f.name] = attr.Get()
    if "substeps" not in data:
        data["substeps"] = max(1, ceil(dt * 300 - 1.0e-4))
    if "gravity" not in data:
        scene = next(
            (UsdPhysics.Scene(p) for p in prim.GetStage().Traverse() if p.IsA(UsdPhysics.Scene)), None
        )
        if scene:
            direction = np.asarray(scene.GetGravityDirectionAttr().Get())
            magnitude = scene.GetGravityMagnitudeAttr().Get()
            if (
                magnitude
                and np.linalg.norm(direction)
                and (np.linalg.norm(direction[:2]) > 1.0e-6 or direction[2] >= 0)
            ):
                raise ValueError("Use gravity along -Z or override nedo:gravity explicitly")
            if magnitude is not None and magnitude >= 0 and np.isfinite(magnitude):
                data["gravity"] = float(magnitude)
    return Settings(dt=dt, **data)


def geometry(prim):
    _check_owner(prim)
    stage = prim.GetStage()
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Use a Z-up stage in metres")
    pts = np.asarray(prim.GetAttribute("points").Get(), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError(f"Expected rest points at {prim.GetPath()}")
    if prim.IsA(UsdGeom.Mesh):
        counts = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
        if not counts.size or np.any(counts != 3):
            raise ValueError(f"Triangulate {prim.GetPath()} before binding the solver")
        cells = np.array(prim.GetAttribute("faceVertexIndices").Get(), dtype=np.int64).reshape(-1, 3)
    else:
        cells = np.array(prim.GetAttribute("tetVertexIndices").Get(), dtype=np.int64).reshape(-1, 4)
        if prim.GetAttribute("orientation").Get() == "leftHanded":
            cells[:, [0, 1]] = cells[:, [1, 0]]
    if (
        not len(cells)
        or cells.min() < 0
        or cells.max() >= len(pts)
        or not np.bincount(cells.ravel(), minlength=len(pts)).all()
    ):
        raise ValueError("Connectivity must reference every rest vertex and no other indices")
    if prim.IsA(UsdGeom.Mesh) and len(cells) != counts.size:
        raise ValueError("Mismatched face counts")
    matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) <= 0:
        raise ValueError("Singular or mirrored rest transform")
    xyz = (pts @ matrix[:3, :3] + matrix[3, :3]).astype(np.float32)
    # Reject unusable rest shapes here so the Property editor can undo the edit.
    edges = xyz[cells[:, 1:]] - xyz[cells[:, :1]]
    normal = np.cross(edges[:, 0], edges[:, 1])
    if np.any(~np.isfinite(normal)) or np.any(np.all(normal == 0, axis=1)):
        raise ValueError(f"Degenerate rest geometry at {prim.GetPath()}")
    if cells.shape[1] == 4 and np.any(np.einsum("ij,ij->i", normal, edges[:, 2]) <= 0):
        raise ValueError(f"Expected positively oriented tetrahedra at {prim.GetPath()}")
    return xyz, cells, np.linalg.inv(matrix)


def _hull_or_triangles(obj, scale):
    points = np.asarray(obj.GetAttribute("points").Get()) * scale
    if obj.GetAttribute("physics:approximation").Get() == "convexHull":
        hull = ConvexHull(points)
        faces = hull.simplices.copy()
        a, b, c = points[faces].transpose(1, 0, 2)
        flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
        faces[flip] = faces[flip][:, [0, 2, 1]]
    else:
        if np.any(np.asarray(obj.GetAttribute("faceVertexCounts").Get()) != 3):
            raise ValueError(f"Triangulate the collision mesh at {obj.GetPath()}")
        faces = np.asarray(obj.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    return closed_mesh(points, faces)


def _primitive(obj, scale, body, orientation, center):
    path = obj.GetPath()
    mesh = None
    if obj.IsA(UsdGeom.Cube):
        kind = "box"
        size = scale * float(UsdGeom.Cube(obj).GetSizeAttr().Get()) * 0.5
    elif obj.IsA(UsdGeom.Sphere):
        if not np.allclose(scale, scale[0]):
            raise ValueError(f"Non-uniform sphere scale at {path}")
        kind = "sphere"
        size = (scale[0] * obj.GetAttribute("radius").Get(),)
    elif obj.IsA(UsdGeom.Plane) or obj.IsA(UsdGeom.Capsule):
        axis = "XYZ".index(obj.GetAttribute("axis").Get())
        align = ([0.0, np.pi / 2, 0.0], [-np.pi / 2, 0.0, 0.0], [0.0, 0.0, 0.0])[axis]
        orientation = orientation * Rotation.from_rotvec(align)
        if obj.IsA(UsdGeom.Plane):
            kind = "plane"
            size = ()
        else:
            kind = "capsule"
            r = np.delete(scale, axis)
            if not np.isclose(r[0], r[1]):
                raise ValueError(f"Non-circular capsule at {path}")
            size = (
                r[0] * obj.GetAttribute("radius").Get(),
                scale[axis] * obj.GetAttribute("height").Get() * 0.5,
            )
    elif obj.IsA(UsdGeom.Mesh):
        if obj.HasAttribute("nedo:enabled") and obj.GetAttribute("nedo:enabled").Get():
            raise ValueError("A deformable cannot also be a rigid collider")
        kind = "mesh"
        size = ()
        mesh = _hull_or_triangles(obj, scale)
    else:
        raise ValueError(f"Unsupported collision geometry {obj.GetTypeName()} at {path}")
    shape = Collider(body, np.r_[center, orientation.as_quat()], kind, size, mesh)
    shape.dimensions()
    return shape


def collision_shapes(prim, paths=None):
    cache = UsdGeom.XformCache()
    shapes = []
    if paths is None:
        paths = prim.GetRelationship("nedo:colliders").GetTargets()
    for path in paths:
        obj = prim.GetStage().GetPrimAtPath(path)
        if not obj:
            raise ValueError(f"No rigid shape at {path}")
        owner = obj
        while not owner.IsPseudoRoot() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        xform = np.array(cache.GetLocalToWorldTransform(obj))
        body = None
        if not owner.IsPseudoRoot():
            body = str(owner.GetPath())
            # Strip the rigid pose but not its authored scale.
            ref = np.array(cache.GetLocalToWorldTransform(owner))
            if np.linalg.det(ref[:3, :3]) <= 0:
                raise ValueError(f"Singular or mirrored body at {body}")
            ref[:3, :3] /= np.linalg.norm(ref[:3, :3], axis=1, keepdims=True)
            xform = xform @ np.linalg.inv(ref)
        scale = np.linalg.norm(xform[:3, :3], axis=1)
        if not np.all(scale > 0):
            raise ValueError(f"Singular collider {path}")
        rotation = xform[:3, :3] / scale[:, None]
        if np.max(np.abs(rotation @ rotation.T - np.eye(3))) > 1.0e-5:
            raise ValueError(f"Sheared collider {path}")
        if np.linalg.det(rotation) < 0:
            raise ValueError(f"Mirrored rigid shape at {path}")
        shapes.append(_primitive(obj, scale, body, Rotation.from_matrix(rotation.T), xform[3, :3]))
    return shapes
