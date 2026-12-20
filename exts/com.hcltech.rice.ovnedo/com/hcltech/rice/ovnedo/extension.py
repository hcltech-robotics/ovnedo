"""Kit owns the extension. Only opt-in prims receive simulation callbacks."""

import sys

import carb
import omni.ext
import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationEvent
from isaacsim.core.simulation_manager import SimulationManager as SM

from . import BUNDLE, CHECKPOINT

_active = None


def runtime():
    """Return the active extension so applications can borrow the live CUDA views."""
    if _active is None:
        raise RuntimeError("Enable com.hcltech.rice.ovnedo in the Kit extension manager")
    if _active.error is not None:
        raise RuntimeError("ovnedo failed") from _active.error
    if _active.session and _active.session.error:
        _active.session.check()
    for native in _active.native_views.values():
        if native.error:
            raise RuntimeError("PhysX boundary condition failed") from native.error
    return _active


class Extension(omni.ext.IExt):
    def on_startup(self, ext_id):
        global _active
        # Triton discovers GPU backends via importlib.metadata on sys.path.
        # Kit's fast importer alone does not expose distribution entry points.
        self._bundle = str(BUNDLE) if str(BUNDLE) not in sys.path else None
        if self._bundle:
            sys.path.append(self._bundle)
        self.error = None
        self.session = None
        self.presenter = None
        self.cuts = []
        self.native_views = {}
        self.stage_id = None
        self._update = None
        # SimulationManager clears registered callbacks when opening a new
        # stage. These two subscriptions must live for the whole extension.
        self._setup_subscription = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=SimulationEvent.SIMULATION_SETUP.value,
            observer_name="com.hcltech.rice.ovnedo.setup",
            on_event=self._setup,
        )
        self._stop_subscription = (
            omni.timeline.get_timeline_interface()
            .get_timeline_event_stream()
            .create_subscription_to_pop_by_type(int(omni.timeline.TimelineEventType.STOP), self._stop)
        )
        events = omni.usd.get_context().get_stage_event_stream()
        self._closing = events.create_subscription_to_pop_by_type(
            int(omni.usd.StageEventType.CLOSING), self._detach
        )
        self.panel = None
        if carb.settings.get_settings().get("/exts/com.hcltech.rice.ovnedo/show_properties"):
            try:
                from .panel import Panel
            except ImportError:
                carb.log_info("[ovnedo] No Kit UI. Using the Python and USD interfaces.")
            else:
                self.panel = Panel()
        _active = self

    def _setup(self, event):
        self.release()
        self.error = None
        try:
            context = omni.usd.get_context()
            stage = context.get_stage()
            self.stage_id = context.get_stage_id()
            enabled = False
            for p in stage.Traverse():
                if p.HasAttribute("nedo:enabled") and p.GetAttribute("nedo:enabled").Get():
                    enabled = True
                elif p.HasAttribute("nedo:pinned") and p.GetAttribute("nedo:pinned").Get():
                    from .backends import _native_pins, get_solver

                    if get_solver(p) == "physx":
                        _native_pins(p)
            if not enabled:
                return
            if not (BUNDLE / CHECKPOINT).is_file() or not (BUNDLE / "triton").is_dir():
                raise RuntimeError("Run install.py with Isaac Sim Python before starting NeDO.")
            scenes = SM.get_physics_scenes()
            if len(scenes) != 1:
                raise ValueError("ovnedo requires one PhysicsScene per stage")
            dt = scenes[0].get_dt()
            from .session import Session

            self.session = Session(stage, dt)
            if carb.settings.get_settings().get("/exts/com.hcltech.rice.ovnedo/publish_fabric"):
                from .fabric import Presenter

                self.presenter = Presenter(stage, self.session)
                self._update = (
                    omni.kit.app.get_app()
                    .get_update_event_stream()
                    .create_subscription_to_pop(self._display, name="ovnedo Fabric")
                )
        except Exception as exc:
            self.error = exc
            self.release()
            raise

    def _display(self, event):
        if self.error or self.presenter is None:
            return
        try:
            if self.session.error:
                self.session.check()
            self.presenter.update()
        except Exception as exc:
            self.error = exc
            raise

    def _stop(self, event):
        self.release()
        self.error = None

    def _detach(self, event):
        self.release(restore=False)
        self.error = None

    def release(self, restore=True):
        self.stage_id = None
        self._update = None
        for native in self.native_views.values():
            native.close()
        self.native_views.clear()
        presenter, self.presenter = self.presenter, None
        session, self.session = self.session, None
        if session:
            session.close()
        if presenter:
            presenter.close(restore=restore)

        for session_layer, cut in reversed(self.cuts):
            if cut.identifier in session_layer.subLayerPaths:
                session_layer.subLayerPaths.remove(cut.identifier)
        self.cuts.clear()

    def on_shutdown(self):
        global _active
        self._closing = None
        self._setup_subscription = None
        self._stop_subscription = None
        if self.panel:
            self.panel.close()
            self.panel = None
        self.release()
        if self._bundle and self._bundle in sys.path:
            sys.path.remove(self._bundle)
        _active = None
