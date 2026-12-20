"""Pointer tools scoped to the selected deformable in the active Kit viewport."""

import asyncio

import numpy as np
import omni.kit.commands
import omni.timeline
import omni.ui as ui

from .backends import view
from .cutting import surface


def _pick(body, pixel, matrix, rect):
    """Choose the nearest free corner of the frontmost triangle under the cursor."""
    x = body.get_simulation_nodal_positions()[0].cpu().numpy()
    cells = body.get_simulation_element_indices()[0].cpu().numpy()
    faces = cells if cells.shape[1] == 3 else surface(cells)
    free = body.get_simulation_nodal_kinematic_targets()[0, :, 3].cpu().numpy() == 1
    h = np.column_stack((x, np.ones(len(x)))) @ matrix
    valid = h[:, 3] > 1e-9
    q = h[:, :3] / np.where(valid, h[:, 3], 1.0)[:, None]
    xy = (q[:, :2] * (0.5, -0.5) + 0.5) * rect[2:] + rect[:2]
    a, b, c = xy[faces].transpose(1, 0, 2)
    u, v, w = b - a, c - a, pixel - a

    def det(p, r):
        return p[:, 0] * r[:, 1] - p[:, 1] * r[:, 0]

    area = det(u, v)
    ok = np.abs(area) > 1e-8
    i = det(w, v) / np.where(ok, area, 1)
    j = det(u, w) / np.where(ok, area, 1)
    hit = ok & valid[faces].all(1) & (i >= 0) & (j >= 0) & (i + j <= 1)
    distance = np.linalg.norm(xy - pixel, axis=1)
    if hit.any():
        z = (q[faces, 2] * np.stack((1 - i - j, i, j), axis=1)).sum(1)
        face = faces[np.argmin(np.where(hit, z, np.inf))]
        choices = face[free[face]]
    else:
        choices = np.flatnonzero(valid & free & (distance <= 10))
    if len(choices):
        node = choices[np.argmin(distance[choices])]
        return int(node), q[node, 2]
    return None


class PointerTool:
    def __init__(self, prim, mode, cancel, notify):
        from omni.kit.viewport.utility import disable_selection, get_active_viewport_window

        window = get_active_viewport_window()
        if not window:
            raise RuntimeError("Open a viewport to grab or cut a mesh")
        self.prim, self.mode = prim, mode
        self.cancel, self.notify = cancel, notify
        self.handle = self.start = None
        self.api = window.viewport_api
        self.guard = disable_selection(window)
        self.frame = window.get_frame("com.hcltech.rice.ovnedo.tools")
        self.frame.clear()
        with self.frame, ui.ZStack():
            self.guide = ui.ZStack(visible=False)
            with self.guide:
                self.a, self.b = ui.Placer(), ui.Placer()
                with self.a:
                    p = ui.Rectangle(width=3, height=3)
                with self.b:
                    q = ui.Rectangle(width=3, height=3)
                ui.FreeLine(
                    p, q, alignment=ui.Alignment.UNDEFINED, style={"color": 0xFFFFFFFF, "border_width": 2}
                )
            self.overlay = ui.Rectangle(
                opaque_for_mouse_events=True,
                mouse_pressed_fn=self._press,
                mouse_moved_fn=self._move,
                mouse_released_fn=self._up,
                style={"background_color": 0, "border_width": 0},
            )

    def _ndc(self, pixel):
        uv = (pixel - self.rect[:2]) / self.rect[2:]
        return np.array((2 * uv[0] - 1, 1 - 2 * uv[1]))

    def _world(self, pixel):
        h = np.array([*self._ndc(pixel), self.depth, 1]) @ self.inverse
        if abs(h[3]) < 1e-10:
            raise ValueError("Choose a point in front of the camera")
        return h[:3] / h[3]

    def _press(self, x, y, button, modifiers):
        if button == 1:
            # Kit cannot clear an overlay inside its own pointer event.
            asyncio.get_event_loop().call_soon(self.cancel)
            return
        if button != 0 or self.start is not None:
            return
        try:
            r = self.overlay
            self.rect = np.array(
                [r.screen_position_x, r.screen_position_y, r.computed_width, r.computed_height]
            )
            pixel = np.array([x, y])
            _, inside = self.api.map_ndc_to_texture_pixel(tuple(self._ndc(pixel)))
            if not inside:
                return
            self.matrix = np.array(self.api.world_to_ndc)
            if self.mode == "Grab":
                body = view(self.prim)
                hit = _pick(body, pixel, self.matrix, self.rect)
                if hit is None:
                    return
                node, self.depth = hit
                self.inverse = np.linalg.inv(self.matrix)
                self.origin = self._world(pixel)
                self.handle = body.grab(node)
            else:
                self.a.offset_x, self.a.offset_y = map(float, pixel - self.rect[:2])
                self.b.offset_x, self.b.offset_y = self.a.offset_x, self.a.offset_y
                self.guide.visible = True
            self.start = pixel
        except Exception as exc:
            self._release()
            self.notify(exc)

    def _move(self, x, y, *_):
        if self.start is None:
            return
        try:
            pixel = np.array([x, y])
            if self.handle:
                self.handle.move(self.handle.start + self._world(pixel) - self.origin)
            else:
                self.b.offset_x, self.b.offset_y = map(float, pixel - self.rect[:2])
        except Exception as exc:
            self._release()
            self.notify(exc)

    def _up(self, x, y, button, *_):
        if button != 0 or self.start is None:
            return
        start = self.start
        self._release()
        end = np.array([x, y])
        if self.mode != "Cut" or np.linalg.norm(end - start) < 5:
            return
        try:
            # Lift the drawn screen line to a world plane. This works for
            # orthographic and perspective cameras without a depth readback.
            a, b, c = np.cross([*self._ndc(start), 1], [*self._ndc(end), 1])
            plane = self.matrix @ [a, b, 0.0, c]
            normal = plane[:3]
            point = -plane[3] * normal / (normal @ normal)
            if omni.timeline.get_timeline_interface().is_stopped():
                ok, _ = omni.kit.commands.execute(
                    "OvnedoCut",
                    prim_path=str(self.prim.GetPath()),
                    point=point.tolist(),
                    normal=normal.tolist(),
                )
                if not ok:
                    raise ValueError("Draw a line through the selected mesh")
            else:
                from .slice import cut

                cut(self.prim, point, normal)
        except Exception as exc:
            self.notify(exc)

    def _release(self):
        self.start = None
        self.guide.visible = False
        if self.handle:
            self.handle.release()
            self.handle = None

    def close(self):
        self._release()
        self.frame.clear()
        self.guard = self.overlay = self.guide = self.frame = self.api = None
