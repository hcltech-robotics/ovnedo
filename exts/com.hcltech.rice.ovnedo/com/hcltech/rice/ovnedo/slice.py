"""USD topology changes and live state transfer for a plane cut."""

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

from . import usd
from .backends import _atomic_edit, _stopped, get_solver, view
from .cutting import split, surface


def _attributes(prim, cells, result):
    # Per-corner fields need the original face, even when two faces share a node.
    def transfer(attr, mode, field=None):
        if mode == "constant" or not attr.HasAuthoredValue():
            return
        if attr.ValueMightBeTimeVarying():
            raise ValueError(f"Cannot cut animated data on {attr.GetName()}")
        raw = field.ComputeFlattened() if field else attr.Get()
        data = np.asarray(raw)
        if not data.size:
            return
        if mode in ("vertex", "varying") and data.dtype.kind == "f":
            values = result.interpolate(data)
        elif cells.shape[1] == 3 and mode == "uniform":
            values = data[result.parents]
        elif cells.shape[1] == 3 and mode == "faceVarying" and data.dtype.kind == "f":
            rows = result.elements.ravel()
            parent = np.repeat(result.parents, 3)
            corner = result.nodes[rows, :, None] == cells[parent, None, :]
            a, b = data[parent[:, None] * 3 + corner.argmax(-1)].transpose(1, 0, *range(2, data.ndim + 1))
            values = a + (b - a) * result.weight[rows].reshape((-1,) + (1,) * (a.ndim - 1))
        else:
            raise ValueError(f"Cannot interpolate {attr.GetName()} across the cut")
        if attr.GetName() in ("normals", "primvars:normals"):
            values = values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)
        if field and field.IsIndexed():
            field.BlockIndices()
        attr.Set(type(raw).FromNumpy(np.ascontiguousarray(values, dtype=data.dtype)))

    for field in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
        if field.GetInterpolation() != "constant" and field.GetAttr().HasAuthoredValue():
            if field.GetElementSize() != 1 or field.ValueMightBeTimeVarying():
                raise ValueError(f"Cannot transfer {field.GetPrimvarName()} across the cut")
            transfer(field.GetAttr(), field.GetInterpolation(), field)
    obj = UsdGeom.PointBased(prim)
    transfer(obj.GetNormalsAttr(), obj.GetNormalsInterpolation())
    transfer(obj.GetVelocitiesAttr(), "vertex")
    transfer(obj.GetAccelerationsAttr(), "vertex")
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
        ids = subset.GetIndicesAttr()
        if (
            cells.shape[1] != 3
            or subset.GetElementTypeAttr().Get() != "face"
            or ids.ValueMightBeTimeVarying()
        ):
            raise ValueError("Cutting supports static triangle face subsets")
        keep = np.flatnonzero(np.isin(result.parents, ids.Get())).astype(np.int32)
        ids.Set(Vt.IntArray.FromNumpy(keep))


def _author(prim, cells, result):
    for name in (
        "points",
        "faceVertexCounts",
        "faceVertexIndices",
        "tetVertexIndices",
        "surfaceFaceVertexIndices",
    ):
        attr = prim.GetAttribute(name)
        if attr and attr.ValueMightBeTimeVarying():
            raise ValueError("Cut a mesh with static rest topology")
    if any(prim.GetAttribute(k).Get() for k in ("creaseIndices", "cornerIndices", "holeIndices")):
        raise ValueError("Remove creases, corners and holes before cutting")
    _attributes(prim, cells, result)
    points = prim.GetAttribute("points")
    rest = result.interpolate(np.asarray(points.Get(), dtype=float)).astype(np.float32)
    points.Set(Vt.Vec3fArray.FromNumpy(rest))
    children = result.elements
    if cells.shape[1] == 3:
        mesh = UsdGeom.Mesh(prim)
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(children.ravel()))
        counts = np.full(len(children), 3, dtype=np.int32)
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts))
        mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    else:
        obj = UsdGeom.TetMesh(prim)
        faces = surface(children)
        if obj.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            children = children[:, [1, 0, 2, 3]]
            faces = faces[:, [1, 0, 2]]
        obj.GetTetVertexIndicesAttr().Set(Vt.Vec4iArray.FromNumpy(np.ascontiguousarray(children)))
        obj.GetSurfaceFaceVertexIndicesAttr().Set(Vt.Vec3iArray.FromNumpy(np.ascontiguousarray(faces)))
    pins = prim.GetAttribute("nedo:pinned")
    before = pins.Get() or []
    after = result.pins(before)
    if not np.array_equal(before, after):
        pins.Set(Vt.IntArray.FromNumpy(after))
    # Paired seam nodes are topology metadata. Only the USD binding needs
    # this map when constructing the next solver, including after a reload.
    key = "nedo:cutPairs"
    old = np.asarray(prim.GetCustomDataByKey(key) or [], dtype=np.int32).reshape(-1, 2)
    pairs = np.vstack((old, result.pairs)).ravel()
    prim.SetCustomDataByKey(key, Vt.IntArray.FromNumpy(pairs))
    if not np.array_equal(prim.GetCustomDataByKey(key), pairs):
        raise ValueError("A stronger USD layer overrides the cut pairs")
    _, actual, _ = usd.geometry(prim)
    if not np.array_equal(actual, result.elements) or not np.array_equal(np.asarray(points.Get()), rest):
        raise ValueError("A stronger USD layer overrides the new topology")


def _rebind(prim, old, result, positions):
    from isaacsim.core.simulation_manager import SimulationManager

    from .session import Binding

    velocities = old.get_simulation_nodal_velocities()[0].cpu().numpy()
    targets = old.get_simulation_nodal_kinematic_targets()[0].cpu().numpy()
    goals = result.interpolate(targets)
    n = result.source_count
    goals[n:, 3] = targets[result.nodes[n:], 3].max(1)
    new = Binding(SimulationManager.get_physics_simulation_view(), prim, old.solver.settings.dt)
    # Restore the live state before locking targets, which may have moved
    # away from the original pins during playback.
    free = new.get_simulation_nodal_kinematic_targets()
    free[..., 3] = 1
    new.solver.set_nodal_targets(free)
    new.solver.set_state(positions=result.interpolate(positions), velocities=result.interpolate(velocities))
    new.set_simulation_nodal_kinematic_targets(goals[None])
    if old.solver.settings.feedback:
        new.solver.forces.copy_(old.solver.forces)
        new.solver.torques.copy_(old.solver.torques)
        if new.bodies.host is not None:
            new.bodies.host[1].copy_(old.bodies.host[1])
    return new


def cut(prim, point, normal, *, tolerance=None):
    """Slice a NeDO Mesh or TetMesh with a plane in world metres.

    A stopped edit changes the rest mesh. During simulation only the current
    run changes. Reacquire the view after a cut. The result maps old nodes
    and cells to the new topology.
    """
    import omni.usd

    from .extension import runtime

    if get_solver(prim) != "nedo":
        raise ValueError("Select a NeDO deformable to cut")
    stage = prim.GetStage()
    active = runtime()
    rest, cells, _ = usd.geometry(prim)
    if not active.session or stage != omni.usd.get_context().get_stage():
        _stopped(prim)
        result = split(rest, cells, point, normal, tolerance)
        with _atomic_edit(stage):
            _author(prim, cells, result)
        return result

    old = view(prim)
    if old.handle is not None:
        raise RuntimeError("Release the active grab before cutting")
    old.solver.check()
    x = old.get_simulation_nodal_positions()[0].cpu().numpy()
    result = split(x, cells, point, normal, tolerance)
    # Keep live edits in a private session sublayer. Removing it restores
    # the original mesh without touching other edits made during playback.
    session = stage.GetSessionLayer()
    layer = Sdf.Layer.CreateAnonymous("ovnedo-cut.usda")
    session.subLayerPaths.insert(0, layer.identifier)
    bindings = active.session.bindings
    try:
        with Usd.EditContext(stage, layer):
            _author(prim, cells, result)
        new = _rebind(prim, old, result, x)
        bindings[old.path] = new
        if active.presenter:
            from .fabric import Presenter

            replacement = Presenter(stage, active.session)
            replacement.update()
            active.presenter.close(restore=False)
            active.presenter = replacement
    except Exception:
        bindings[old.path] = old
        session.subLayerPaths.remove(layer.identifier)
        if active.presenter:
            active.presenter.frame = -1
        raise
    active.cuts.append((session, layer))
    old._close()
    return result
