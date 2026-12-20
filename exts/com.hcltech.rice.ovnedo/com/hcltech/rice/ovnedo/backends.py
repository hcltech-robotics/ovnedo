"""Select a deformable solver on a stopped USD stage and borrow its live state."""

from contextlib import contextmanager
from dataclasses import fields

import numpy as np
from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from . import usd
from .settings import Settings

# Keep authored values and material bindings on the same prim between runs.
# Removing an applied schema here deliberately leaves its properties intact.
_BASE = "OmniPhysicsDeformableBodyAPI"
_SURFACE = "OmniPhysicsSurfaceDeformableSimAPI"
_VOLUME = "OmniPhysicsVolumeDeformableSimAPI"
_SCHEMAS = (
    _BASE,
    _SURFACE,
    _VOLUME,
    "PhysxBaseDeformableBodyAPI",
    "PhysxSurfaceDeformableBodyAPI",
    "PhysxCollisionAPI",
    "PhysicsCollisionAPI",
)


def _stopped(prim):
    import omni.timeline
    import omni.usd

    if not prim or not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.TetMesh)):
        raise TypeError("Choose one triangle Mesh or TetMesh")
    if prim.IsInstanceProxy() or not prim.GetStage().GetEditTarget().GetLayer().permissionToEdit:
        raise ValueError("Select an editable deformable prim")
    if prim.GetStage() == omni.usd.get_context().get_stage():
        from .extension import _active

        if not omni.timeline.get_timeline_interface().is_stopped() or (
            _active and (_active.session or _active.native_views)
        ):
            raise RuntimeError("Stop simulation before switching the deformable solver")


def get_solver(prim):
    """Return 'nedo', 'physx' or 'off'. Reject double ownership."""
    nedo = prim.GetAttribute("nedo:enabled").Get()
    stock = prim.HasAPI(_BASE)
    if stock and nedo:
        raise ValueError(f"Double physics ownership on {prim.GetPath()}")
    if stock and not prim.HasAPI(_VOLUME if prim.IsA(UsdGeom.TetMesh) else _SURFACE):
        raise ValueError("Select a single simulation mesh. Hierarchical PhysX assets require conversion.")
    return "physx" if stock else "nedo" if nedo else "off"


def _articulation(stage, paths):
    roots = set()
    for path in paths:
        obj = stage.GetPrimAtPath(path)
        while obj and not obj.IsPseudoRoot():
            if obj.HasAPI(UsdPhysics.ArticulationRootAPI):
                roots.add(str(obj.GetPath()))
                break
            obj = obj.GetParent()
    if len(roots) > 1:
        raise ValueError("Select colliders from at most one articulation")
    return next(iter(roots), None)


def rigid_shapes(prim):
    """Find active rigid/static collision shapes for first-time binding."""
    return [
        p.GetPath()
        for p in prim.GetStage().Traverse()
        if p != prim
        and p.HasAPI(UsdPhysics.CollisionAPI)
        and not p.HasAPI(_BASE)
        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ]


def _read_options(prim):
    options = {}
    for f in fields(Settings):
        attr = prim.GetAttribute("nedo:" + f.name)
        if f.name != "dt" and attr and attr.HasValue():
            options[f.name] = attr.Get()
    return options


def _material(prim):
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    return mat.GetPrim() if mat else None


def _from_physx(prim):
    # Convert only quantities with a matching interpretation. Physical
    # friction combination, bending and contact discretization can differ.
    material = _material(prim)
    options = {}
    n = prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get()
    enabled = prim.GetAttribute("physxDeformableBody:selfCollision").Get()
    if enabled is not None:
        options["self_contact"] = enabled
    if n:
        options["iterations"] = int(n)
    if not material or not material.HasAPI("OmniPhysicsDeformableMaterialAPI"):
        return options

    def value(key):
        return material.GetAttribute("omniphysics:" + key).Get()

    density, young, nu = value("density"), value("youngsModulus"), value("poissonsRatio")
    if prim.IsA(UsdGeom.TetMesh):
        if young and young > 0:
            options["young_modulus"] = young
        if nu is not None:
            options["poisson"] = nu
    else:
        thickness = value("surfaceThickness") or 0.001
        if density:
            density *= thickness
        if young and young > 0 and nu is not None and 0 <= nu < 0.5:
            mu = young * thickness / (2 * (1 + nu))
            options.update(shear=mu, area=2 * mu * nu / (1 - nu))
    if density and density > 0:
        options["density"] = density
    friction = value("dynamicFriction")
    if friction is not None:
        options["self_friction"] = friction
    return options


def _enable_native(prim):
    from omni.physx.scripts import deformableUtils, physicsUtils
    from pxr import PhysxSchema

    saved = prim.GetAttribute("nedo:physxSchemas").Get()
    if saved:
        if not set(saved).issubset(_SCHEMAS) or _BASE not in saved:
            raise ValueError("Invalid saved deformable schemas")
        for schema in saved:
            if not prim.ApplyAPI(schema):
                raise RuntimeError(f"Cannot restore {schema}")
        _check_rest(prim)
        return
    stage = prim.GetStage()
    path = prim.GetPath()
    cfg = usd.parameters(prim, 1 / 300)
    volume = prim.IsA(UsdGeom.TetMesh)
    create = (
        deformableUtils.set_physics_volume_deformable_body
        if volume
        else deformableUtils.set_physics_surface_deformable_body
    )
    if not create(stage, path):
        raise RuntimeError(f"Cannot apply native deformable schemas to {path}")
    prim.ApplyAPI("PhysxBaseDeformableBodyAPI" if volume else "PhysxSurfaceDeformableBodyAPI")
    prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(cfg.iterations)
    prim.GetAttribute("physxDeformableBody:selfCollision").Set(cfg.self_contact)
    col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    if volume:
        # Account for a falling solid crossing the contact shell between
        # 300 Hz ticks. Match the NeDO rigid skin at rest.
        col.CreateRestOffsetAttr(cfg.body_radius)
        col.CreateContactOffsetAttr(max(1.5 * cfg.self_radius, cfg.body_radius + 0.010))
    else:
        col.CreateRestOffsetAttr(cfg.self_radius / 2)
        col.CreateContactOffsetAttr(1.5 * cfg.self_radius)
    existing = _material(prim)
    if existing and existing.HasAPI("OmniPhysicsDeformableMaterialAPI"):
        return
    mat = path.AppendChild("DeformableMaterial")
    if stage.GetPrimAtPath(mat):
        raise ValueError(f"Material path is in use at {mat}")
    params = {"dynamic_friction": cfg.self_friction, "static_friction": cfg.self_friction}
    if volume:
        ok = deformableUtils.add_deformable_material(
            stage,
            mat,
            density=cfg.density,
            youngs_modulus=cfg.young_modulus,
            poissons_ratio=cfg.poisson,
            **params,
        )
    else:
        t = cfg.self_radius
        if not cfg.shear:
            raise ValueError("Native conversion requires positive shear stiffness")
        nu = cfg.area / (2 * cfg.shear + cfg.area)
        if nu >= 0.5:
            raise ValueError(
                "PhysX surface conversion requires area stiffness below twice the shear stiffness"
            )
        ok = deformableUtils.add_surface_deformable_material(
            stage,
            mat,
            density=cfg.density / t,
            youngs_modulus=2 * cfg.shear * (1 + nu) / t,
            poissons_ratio=nu,
            surface_thickness=t,
            surface_bend_stiffness=cfg.bend * 1.5e7,
            **params,
        )
    if not ok:
        raise RuntimeError(f"Cannot author material for {path}")
    physicsUtils.add_physics_material_to_prim(stage, prim, mat)


def _check_rest(prim):
    volume = prim.IsA(UsdGeom.TetMesh)
    for key, attr in (
        ("omniphysics:restShapePoints", "points"),
        (
            "omniphysics:restTetVtxIndices" if volume else "omniphysics:restTriVtxIndices",
            "tetVertexIndices" if volume else "faceVertexIndices",
        ),
    ):
        rest = prim.GetAttribute(key).Get()
        if (
            rest is not None
            and len(rest)
            and not np.array_equal(
                np.asarray(rest).ravel(), np.asarray(prim.GetAttribute(attr).Get()).ravel()
            )
        ):
            raise ValueError(
                "Switching requires the same rest and simulation mesh. Reset or rebind the asset."
            )


def _disable_native(prim):
    _check_rest(prim)
    saved = [name for name in _SCHEMAS if name in prim.GetAppliedSchemas()]
    prim.CreateAttribute("nedo:physxSchemas", Sdf.ValueTypeNames.TokenArray).Set(Vt.TokenArray(saved))
    for name in reversed(saved):
        prim.RemoveAPI(name)
    if prim.HasAPI(_BASE) or prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("Edit target cannot override the existing physics owner")


@contextmanager
def _atomic_edit(stage):
    # Switching is rare. One layer snapshot covers overrides, added materials
    # and schema list operations, including an initially empty session layer.
    layer = stage.GetEditTarget().GetLayer()
    backup = Sdf.Layer.CreateAnonymous()
    backup.TransferContent(layer)
    try:
        yield
    except Exception:
        layer.TransferContent(backup)
        raise


def set_solver(prim, solver, *, colliders=None, articulation=None, pinned=None, **options):
    """Switch one stopped Mesh/TetMesh. Omitted settings survive round trips.

    On the first binding, colliders=None discovers rigid shapes. An explicit
    empty list disables contacts for NeDO. PhysX follows its own scene filters.
    """
    _stopped(prim)
    if solver not in ("nedo", "physx", "off"):
        raise ValueError("Choose nedo, physx or off")
    source = get_solver(prim)
    if source == solver and not options and colliders is None and articulation is None and pinned is None:
        return prim
    stage = prim.GetStage()
    with _atomic_edit(stage):
        params = _read_options(prim)
        if not params and (source == "physx" or prim.GetAttribute("nedo:physxSchemas").Get()):
            params = _from_physx(prim)
        if source == "physx":
            _disable_native(prim)
        if solver == "off":
            if source == "nedo":
                usd.disable(prim)
        else:
            relation = prim.GetRelationship("nedo:colliders")
            if colliders is None:
                colliders = relation.GetTargets() if relation else rigid_shapes(prim)
                if articulation is None:
                    roots = prim.GetRelationship("nedo:articulation").GetTargets()
                    articulation = roots[0] if roots else None
            colliders = list(colliders)
            if articulation is None:
                articulation = _articulation(stage, colliders)
            if pinned is None:
                pinned = prim.GetAttribute("nedo:pinned").Get() or ()
            if prim.IsA(UsdGeom.Mesh):
                params.setdefault("friction_memory", 0.85)
                params.setdefault("strain_limit", 0.85)
                params.setdefault("strain_strength", 0.16)
            params.setdefault("feedback", True)
            params.update(options)
            if params.get("substeps") is None:
                params.pop("substeps", None)
            usd.bind(prim, colliders=colliders, articulation=articulation, pinned=pinned, **params)
            if solver == "physx":
                usd.disable(prim)
                _enable_native(prim)
                if "iterations" in options:
                    attr = prim.GetAttribute("physxDeformableBody:solverPositionIterationCount")
                    if attr:
                        attr.Set(options["iterations"])
        if get_solver(prim) != solver:
            raise RuntimeError("Cannot author solver in this USD edit target")
    return prim


def _nodes(values, indices, shape, device):
    """Normalize a single-mesh tensor API write before changing either solver."""
    import torch
    import warp as wp

    def as_tensor(x):
        return wp.to_torch(x) if isinstance(x, wp.array) else torch.as_tensor(x)

    if indices is not None:
        ids = as_tensor(indices)
        if ids.shape != (1,) or ids.dtype not in (torch.int32, torch.int64) or int(ids[0]) != 0:
            raise ValueError("A single-mesh view accepts only body index [0]")
    data = as_tensor(values)
    if tuple(data.shape) != tuple(shape) or not data.is_floating_point() or not torch.isfinite(data).all():
        raise ValueError(f"Expected a finite floating-point array of shape {tuple(shape)}")
    if shape[-1] == 4 and not ((data[..., 3] == 0) | (data[..., 3] == 1)).all():
        raise ValueError("Set the fourth component to 0 for controlled nodes or 1 for free nodes")
    result = data.detach().to(device=device, dtype=torch.float32).contiguous()
    if not torch.isfinite(result).all():
        raise ValueError("Values exceed the float32 state range")
    return result


class _NativeView:
    def __init__(self, prim):
        from isaacsim.core.simulation_manager import SimulationManager as SM

        sim = SM.get_physics_simulation_view()
        if not sim:
            raise RuntimeError("Initialize simulation before requesting the nodal view")
        self.device = str(sim.device)
        self.shape = (1, len(prim.GetAttribute("points").Get()), 3)
        factory = (
            sim.create_volume_deformable_body_view
            if prim.IsA(UsdGeom.TetMesh)
            else sim.create_surface_deformable_body_view
        )
        self._view = factory(str(prim.GetPath()))
        if not self._view or self._view.count != 1:
            raise RuntimeError(f"Cannot find a live PhysX deformable at {prim.GetPath()}")
        self.count = self.view.count
        self.prim_paths = self.view.prim_paths
        self.max_simulation_nodes_per_body = self.view.max_simulation_nodes_per_body
        self.max_simulation_elements_per_body = self.view.max_simulation_elements_per_body
        self.num_nodes_per_element = self.view.num_nodes_per_element
        self._goals = None
        self._callbacks = []
        self.error = None

    def is_valid(self):
        return self._view is not None

    @property
    def view(self):
        if not self.is_valid():
            raise RuntimeError("Reacquire the deformable view after Stop")
        return self._view

    def get_simulation_element_indices(self):
        import warp as wp

        return wp.to_torch(self.view.get_simulation_element_indices())

    def get_simulation_nodal_positions(self):
        import warp as wp

        return wp.to_torch(self.view.get_simulation_nodal_positions())

    def get_simulation_nodal_velocities(self):
        import warp as wp

        return wp.to_torch(self.view.get_simulation_nodal_velocities())

    def _write(self, fn, values, indices, channels=3):
        import warp as wp

        data = _nodes(values, indices, (*self.shape[:2], channels), self.device)
        ids = wp.array([0], device=self.device, dtype=wp.int32)
        fn(wp.from_torch(data), ids)

    def set_simulation_nodal_positions(self, values, indices=None):
        self._write(self.view.set_simulation_nodal_positions, values, indices)

    def set_simulation_nodal_velocities(self, values, indices=None):
        self._write(self.view.set_simulation_nodal_velocities, values, indices)

    def get_simulation_nodal_kinematic_targets(self):
        import torch

        if not self.is_valid():
            raise RuntimeError("Reacquire the deformable view after Stop")

        if self._goals is None:
            pos = self.get_simulation_nodal_positions()
            return torch.cat((pos, torch.ones_like(pos[..., :1])), dim=-1)
        return self._goals.clone()

    def set_simulation_nodal_kinematic_targets(self, values, indices=None):
        """Reversible boundary conditions for the public single-mesh view.

        In Isaac 6.2, the raw PhysX volume tensor can report w=1 after
        release while the vertex still has zero inverse mass. Keep vertices
        dynamic and project only controlled nodes at the step boundaries.
        This also works for surfaces. An ordinary PhysX run has no callbacks.
        """
        import warp as wp
        from isaacsim.core.simulation_manager import SimulationEvent
        from isaacsim.core.simulation_manager import SimulationManager as SM

        if not self.is_valid():
            raise RuntimeError("Reacquire the deformable view after Stop")
        goals = _nodes(values, indices, (*self.shape[:2], 4), self.device).clone()
        self._goals = goals
        self._fixed = goals[..., 3:] == 0
        if not self._fixed.any():
            self._unbind()
        elif not self._callbacks:
            self._ids = wp.array([0], device=self.device, dtype=wp.int32)
            try:
                self._callbacks.append(SM.register_callback(self._pre, SimulationEvent.PHYSICS_PRE_STEP))
                self._callbacks.append(SM.register_callback(self._post, SimulationEvent.PHYSICS_POST_STEP))
            except Exception:
                self._unbind()
                raise

    def _pre(self, dt, context):
        import torch
        import warp as wp

        if self.error is not None:
            return
        try:
            self._speed = (self._goals[..., :3] - self.get_simulation_nodal_positions()) / dt
            v = torch.where(self._fixed, self._speed, self.get_simulation_nodal_velocities())
            self.view.set_simulation_nodal_velocities(wp.from_torch(v), self._ids)
        except Exception as exc:
            self.error = exc
            raise

    def _post(self, dt, context):
        import torch
        import warp as wp

        if self.error is not None:
            return
        try:
            x = torch.where(self._fixed, self._goals[..., :3], self.get_simulation_nodal_positions())
            v = torch.where(self._fixed, self._speed, self.get_simulation_nodal_velocities())
            self.view.set_simulation_nodal_positions(wp.from_torch(x), self._ids)
            self.view.set_simulation_nodal_velocities(wp.from_torch(v), self._ids)
        except Exception as exc:
            self.error = exc
            raise

    def _unbind(self):
        from isaacsim.core.simulation_manager import SimulationManager as SM

        for uid in self._callbacks:
            SM.deregister_callback(uid)
        self._callbacks.clear()

    def close(self):
        self._unbind()
        self._view = None
        self._goals = self._fixed = self._speed = self._ids = None


def _native_pins(prim):
    """Restore authored pins after each native simulation initialization."""
    from pxr import Usd

    body = view(prim)
    ids = list(prim.GetAttribute("nedo:pinned").Get())
    local = np.asarray(prim.GetAttribute("points").Get(), dtype=np.float64)
    if not ids or min(ids) < 0 or max(ids) >= len(local):
        raise ValueError(f"Invalid fixed nodes on {prim.GetPath()}")
    transform = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    targets = np.ones((1, len(local), 4), dtype=np.float32)
    targets[0, :, :3] = local @ transform[:3, :3] + transform[3, :3]
    targets[0, ids, 3] = 0.0
    body.set_simulation_nodal_kinematic_targets(targets)


def view(prim):
    """Borrow a [1, nodes, 3] world-space PyTorch view. Reacquire after a cut or restart."""
    import omni.usd

    from .extension import runtime

    context = omni.usd.get_context()
    active = runtime()
    if not prim or prim.GetStage() != context.get_stage():
        raise ValueError("Choose a deformable on the current Isaac stage")
    if active.stage_id is None or active.stage_id != context.get_stage_id():
        raise RuntimeError("Initialize simulation before requesting a deformable view")
    backend = get_solver(prim)
    if backend == "physx":
        views = active.native_views
        key = str(prim.GetPath())
        if key not in views:
            views[key] = _NativeView(prim)
        return views[key]
    session = active.session
    if backend == "nedo" and session:
        return session.bindings[str(prim.GetPath())]
    raise RuntimeError(f"No active deformable at {prim.GetPath()}")
