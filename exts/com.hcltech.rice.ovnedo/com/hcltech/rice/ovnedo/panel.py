"""A selection-aware deformable inspector in Kit's existing Property window."""

import asyncio

import carb
import omni.kit.app
import omni.kit.commands
import omni.kit.window.property as properties
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager as SM
from omni import ui
from omni.kit.property.usd import (
    PrimPathWidget,
    UsdPropertiesWidget,
    UsdPropertiesWidgetBuilder,
)
from omni.kit.usd_undo import UsdEditTargetUndo
from pxr import Usd, UsdGeom, UsdPhysics

from .backends import get_solver, set_solver

WIDGET = "com.hcltech.rice.ovnedo.deformable"
BACKENDS = ("off", "physx", "nedo")
NAMES = ("Off", "PhysX", "NeDO")
_NATIVE = "OmniPhysicsDeformableBodyAPI"


def _stopped():
    return omni.timeline.get_timeline_interface().is_stopped()


def _refresh():
    window = properties.get_window()
    if window:
        window.request_rebuild()


def _mesh(prim):
    return (
        prim
        and (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.TetMesh))
        and not prim.IsInstanceProxy()
        and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    )


def _notify(exc):
    message = str(exc)
    carb.log_warn("[ovnedo] " + message)
    try:
        import omni.kit.notification_manager as notify

        notify.post_notification(message, status=notify.NotificationStatus.WARNING, duration=5.0)
    except ImportError:
        pass


class _MeshEdit(omni.kit.commands.Command):
    """Record a stopped mesh edit on the original stage and edit target."""

    def __init__(self, prim_path):
        context = omni.usd.get_context()
        self._stage_id = context.get_stage_id()
        self._target = context.get_stage().GetEditTarget()
        self._path = prim_path
        self._undo = None

    def _stage(self):
        context = omni.usd.get_context()
        if self._stage_id != context.get_stage_id() or not _stopped():
            raise RuntimeError("Stop the simulation on the original stage to edit the mesh")
        return context.get_stage()

    def do(self):
        stage = self._stage()
        prim = stage.GetPrimAtPath(self._path)
        if not _mesh(prim):
            raise ValueError("Select an editable deformable mesh")
        undo = UsdEditTargetUndo(self._target)
        undo.reserve(prim.GetPath())
        with Usd.EditContext(stage, self._target):
            self._edit(prim)
        self._undo = undo
        _refresh()

    def undo(self):
        if self._undo is not None:
            self._stage()
            self._undo.undo()
            self._undo = None
            _refresh()


class OvnedoSetSolverCommand(_MeshEdit):
    def __init__(self, prim_path: str, solver: str):
        super().__init__(prim_path)
        self._solver = solver

    def _edit(self, prim):
        set_solver(prim, self._solver)


class OvnedoCutCommand(_MeshEdit):
    def __init__(self, prim_path: str, point: list, normal: list):
        super().__init__(prim_path)
        self._point = point
        self._normal = normal

    def _edit(self, prim):
        from .slice import cut

        cut(prim, self._point, self._normal)


def _candidate(objects):
    stage = objects.get("stage")
    paths = objects.get("prim_list", [])
    if not stage or len(paths) != 1 or not _stopped():
        return None
    return paths[0] if isinstance(paths[0], Usd.Prim) else stage.GetPrimAtPath(paths[0])


def _can_add(objects):
    prim = _candidate(objects)
    return bool(
        _mesh(prim)
        and not prim.GetAttribute("nedo:enabled").Get()
        and (prim.HasAPI(_NATIVE) or not prim.HasAPI(UsdPhysics.CollisionAPI))
    )


def fields(surface):
    # Native USD editors retain their normal property menus, change indicators,
    # animation, reset and undo semantics. Only the labels and grouping change.
    return {
        "NeDO": {"iterations": "Iterations", "substeps": "Substeps"},
        **(
            {
                "Fabric": {
                    "density": "Areal density (kg/m²)",
                    "shear": "Shear (N/m)",
                    "area": "Area stiffness (N/m)",
                    "bend": "Bending (N·m)",
                },
            }
            if surface
            else {
                "Solid": {
                    "density": "Density (kg/m³)",
                    "young_modulus": "Young's modulus (Pa)",
                    "poisson": "Poisson ratio",
                }
            }
        ),
        "Contact": {
            "self_contact": "Self-collision",
            "feedback": "Rigid feedback",
            "friction": "Friction",
            "self_friction": "Self friction",
            "body_radius": "Contact radius (m)",
            "self_radius": "Self radius (m)",
            "body_stiffness": "Rigid stiffness",
            "self_stiffness": "Self stiffness",
            "colliders": "Colliders",
        },
        "Constraints": {
            "pinned": "Fixed vertices",
            "articulation": "Articulation",
        },
        "Advanced": {
            "damping_rate": "Damping (1/s)",
            "query_radius": "Search radius (m)",
            "friction_memory": "Friction memory",
            "strain_limit": "Strain limit",
            "strain_strength": "Relaxation",
            "strain_filter": "Strain filter",
            "step_scale_floor": "Initial step floor (m)",
            "guard_max_vertices": "Guard threshold",
            "tune": "Tune kernels",
            "gravity": "Gravity (m/s²)",
        },
    }


class DeformableProperties(UsdPropertiesWidget):
    def __init__(self):
        super().__init__(title="Deformable", collapsed=False, multi_edit=False, maintain_property_order=True)
        self._controls = None
        self._solver_sub = None
        self._tool = None
        self._buttons = {}
        self._entries = {}
        self.groups = {}
        self._timeline = (
            omni.timeline.get_timeline_interface()
            .get_timeline_event_stream()
            .create_subscription_to_pop(self._state_changed, name="NeDO property edit state")
        )

    def add(self, payload):
        stage = payload.get_stage()
        if stage and len(payload) == 1:
            self._switch(stage.GetPrimAtPath(payload[0]), "nedo")

    def _switch(self, prim, backend):
        try:
            if backend == get_solver(prim):
                return
            path = str(prim.GetPath())
            ok, _ = omni.kit.commands.execute("OvnedoSetSolver", prim_path=path, solver=backend)
            if not ok:
                raise ValueError("Could not change the solver. Check the Isaac Sim Console.")
            if backend == "nedo" and not SM.is_fabric_enabled():
                SM.enable_fabric(True)
            asyncio.ensure_future(self._reveal(path))
        except (RuntimeError, ValueError, TypeError) as exc:
            _notify(exc)
            _refresh()

    async def _reveal(self, path):
        # Match Kit's Physics menu, which waits for the inspector to rebuild.
        for _ in range(5):
            await omni.kit.app.get_app().next_update_async()
        frame = self._collapsable_frame
        if frame and self._payload and len(self._payload) == 1 and str(self._payload[0]) == path:
            frame.collapsed = False
            frame.scroll_here_y(0.0)

    def _cancel(self):
        if self._tool is not None:
            self._tool.close()
            self._tool = None
        for mode, button in self._buttons.items():
            button.text = mode

    def _toggle(self, prim, mode):
        current = self._tool.mode if self._tool else None
        self._cancel()
        if mode != current:
            try:
                from .viewport import PointerTool

                self._tool = PointerTool(prim, mode, self._cancel, _notify)
                self._buttons[mode].text = "Exit " + mode
            except (ImportError, RuntimeError, ValueError, TypeError) as exc:
                _notify(exc)

    def _tools(self, prim):
        with ui.HStack(height=24, spacing=properties.HORIZONTAL_SPACING):
            UsdPropertiesWidgetBuilder.create_label("Viewport")
            for mode, tip in (
                ("Grab", "During playback, drag a free patch and release it. Right-click to exit."),
                ("Cut", "Draw a line to slice the whole mesh. Stop resets live cuts. Right-click to exit."),
            ):
                self._buttons[mode] = ui.Button(
                    "Exit " + mode if self._tool and self._tool.mode == mode else mode,
                    width=80,
                    height=24,
                    enabled=mode == "Cut" or not _stopped(),
                    tooltip=tip,
                    clicked_fn=lambda action=mode: self._toggle(prim, action),
                )

    def _state_changed(self, event):
        if event.type in (
            int(omni.timeline.TimelineEventType.PLAY),
            int(omni.timeline.TimelineEventType.STOP),
        ):
            enabled = _stopped()
            self._cancel()
            if self._controls is not None:
                self._controls.enabled = enabled
            if "Grab" in self._buttons:
                self._buttons["Grab"].enabled = not enabled
            for _, stack in self.groups.values():
                stack.enabled = enabled

    def _build_framestack(self, prefix, display_group):
        # Leave the native inspector headers operable while playing. Kit
        # disables only the editable property rows and the solver selection.
        frame, stack, identifier = super()._build_framestack(prefix, display_group)
        stack.enabled = _stopped()
        self.groups[display_group.name] = (frame, stack)
        return frame, stack, identifier

    def on_new_payload(self, payload):
        self._cancel()
        self._buttons.clear()
        if not super().on_new_payload(payload) or len(payload) != 1:
            return False
        prim = payload.get_stage().GetPrimAtPath(payload[0])
        if not _mesh(prim) or not (prim.HasAttribute("nedo:enabled") or prim.HasAPI(_NATIVE)):
            return False
        try:
            backend = get_solver(prim)
        except ValueError:
            return False
        self._entries = (
            {
                "nedo:" + key: (label, group)
                for group, props in fields(prim.IsA(UsdGeom.Mesh)).items()
                for key, label in props.items()
            }
            if backend == "nedo"
            else {}
        )
        return True

    def _filter_props_to_build(self, props):
        return [
            p
            for p in props
            if p.GetName() in self._entries and (not isinstance(p, Usd.Attribute) or p.HasValue())
        ]

    def _customize_props_layout(self, props):
        lookup = {p.prop_name: p for p in props}
        rows = []
        for name, (label, group) in self._entries.items():
            p = lookup.get(name)
            if p:
                p.override_display_name(label)
                p.override_display_group(group, collapsed=group in ("Contact", "Constraints", "Advanced"))
                rows.append(p)
        return rows

    def build_items(self):
        payload = self._payload
        if not payload or len(payload) != 1:
            return
        prim = payload.get_stage().GetPrimAtPath(payload[0])
        if not _mesh(prim):
            return
        backend = get_solver(prim)
        self._solver_sub = None
        with ui.VStack(height=0, spacing=properties.HORIZONTAL_SPACING):
            self._controls = None
            self.groups.clear()
            if not self._filter.name or self._filter.matches("Solver") or self._filter.matches("NeDO"):
                self._any_item_visible = True
                with ui.HStack(height=24, spacing=properties.HORIZONTAL_SPACING, enabled=_stopped()) as row:
                    self._controls = row
                    UsdPropertiesWidgetBuilder.create_label(
                        "Solver",
                        additional_label_kwargs={"tooltip": "Stop the timeline to change the solver"},
                    )
                    selector = ui.ComboBox(BACKENDS.index(backend), *NAMES, name="choices")

                def changed(model, _item):
                    if prim and _stopped():
                        self._switch(prim, BACKENDS[model.get_item_value_model().as_int])

                self._solver_sub = selector.model.subscribe_item_changed_fn(changed)
            if backend == "nedo":
                actions = ("NeDO", "Grab", "Cut", "Viewport")
                if not self._filter.name or any(self._filter.matches(name) for name in actions):
                    self._any_item_visible = True
                    self._tools(prim)
                super().build_items()

    def clean(self):
        self._cancel()
        self._buttons.clear()
        self._solver_sub = None
        self._controls = None
        self._timeline = None
        self.groups.clear()
        super().clean()


class Panel:
    """Register the inspector and the Property window's native Add action."""

    def __init__(self):
        window = properties.get_window()
        if window is None:
            raise RuntimeError("The Kit Property window is unavailable")
        self.widget = DeformableProperties()
        omni.kit.commands.register(OvnedoSetSolverCommand)
        omni.kit.commands.register(OvnedoCutCommand)
        window.register_widget("prim", WIDGET, self.widget)
        self._entry = PrimPathWidget.add_button_menu_entry(
            "Physics/NeDO Deformable", show_fn=_can_add, onclick_fn=self.widget.add
        )

    def close(self):
        if self._entry:
            PrimPathWidget.remove_button_menu_entry(self._entry)
        window = properties.get_window()
        if window:
            window.unregister_widget("prim", WIDGET)
        else:
            self.widget.clean()
        omni.kit.commands.unregister(OvnedoSetSolverCommand)
        omni.kit.commands.unregister(OvnedoCutCommand)
