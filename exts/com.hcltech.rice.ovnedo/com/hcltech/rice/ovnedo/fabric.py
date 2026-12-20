"""GPU presentation path, called once per rendered frame, never per solver iteration."""

import numpy as np
import usdrt
import warp as wp
from pxr import UsdGeom, UsdUtils

from .kernels import to_isaac
from .nedo.warp_utils import from_torch, warp_stream


@wp.kernel(enable_backward=False)
def _local_points(
    pos: wp.array[wp.vec3],
    inverse: wp.array[wp.int64],
    world_to_local: wp.mat44,
    local: wp.array[wp.vec3],
):
    i = wp.tid()
    local[i] = wp.transform_point(world_to_local, to_isaac(pos[inverse[i]]))


@wp.kernel(enable_backward=False)
def _smooth_normals(
    points: wp.array[wp.vec3],
    rows: wp.array[int],
    pairs: wp.array[wp.vec2i],
    normals: wp.array[wp.vec3],
):
    # Each vertex owns its sum. No per-frame scratch space or scatter atomics.
    i = wp.tid()
    p = points[i]
    total = wp.vec3(0.0)
    for k in range(rows[i], rows[i + 1]):
        edge = pairs[k]
        total += wp.cross(points[edge[0]] - p, points[edge[1]] - p)
    normals[i] = wp.normalize(total)


def _stencil(mesh, count, device):
    tri = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        tri = tri[:, [0, 2, 1]]
    vertices = tri.ravel()
    pairs = np.column_stack((np.roll(tri, -1, axis=1).ravel(), np.roll(tri, -2, axis=1).ravel()))
    rows = np.r_[0, np.bincount(vertices, minlength=count).cumsum()]
    return (
        wp.array(rows, dtype=wp.int32, device=device),
        wp.array(pairs[np.argsort(vertices, kind="stable")], dtype=wp.vec2i, device=device),
    )


class Presenter:
    def __init__(self, stage, session):
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        self.stage = usdrt.Usd.Stage.Attach(stage_id)
        self.objects = []
        self.stencils = []
        self.frame = -1
        self.session = session
        for path, b in session.bindings.items():
            solver = b.solver
            stream = warp_stream(solver.device)
            obj = self.stage.GetPrimAtPath(path)
            if not obj.IsValid():
                raise RuntimeError(f"Mesh {path} is missing from Fabric")
            attr = obj.GetAttribute("points")
            x = solver._graph.state.positions
            local = wp.empty(len(x), dtype=wp.vec3, device=str(solver.device))
            w2l = wp.mat44(*b.world_to_local.T.astype(np.float32).ravel())
            cmd = wp.launch(
                _local_points,
                len(x),
                inputs=[from_torch(x, dtype=wp.vec3), from_torch(solver.inverse), w2l, local],
                stream=stream,
                record_cmd=True,
            )
            prim = stage.GetPrimAtPath(path)
            rest = np.array(prim.GetAttribute("points").Get(), copy=True)
            self.objects.append((cmd, attr, local, rest, stream))
            self._normals(prim, obj, local, stream)
        self.streams = list({(s.device.ordinal, s.cuda_stream): s for _, _, _, _, s in self.objects}.values())

    def _normals(self, prim, obj, local, stream):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            normals = mesh.GetNormalsAttr().Get()
            if normals and mesh.GetNormalsInterpolation() in ("vertex", "varying"):
                if len(normals) != len(local):
                    raise ValueError(f"Expected one normal per point at {prim.GetPath()}")
                with wp.ScopedStream(stream):
                    adjacency = _stencil(mesh, len(local), stream.device)
                    self.stencils.append(adjacency)
                    out = wp.empty_like(local)
                    cmd = wp.launch(
                        _smooth_normals,
                        len(local),
                        inputs=[local, *adjacency, out],
                        stream=stream,
                        record_cmd=True,
                    )
                self.objects.append((cmd, obj.GetAttribute("normals"), out, np.array(normals), stream))

    def update(self):
        if self.frame == self.session.frame:
            return
        for cmd, _, _, _, _ in self.objects:
            cmd.launch()
        # USDRT consumes CUDA data on its own stream.
        for stream in self.streams:
            wp.synchronize_stream(stream)
        for _, attr, local, _, _ in self.objects:
            attr.Set(usdrt.Vt.Vec3fArray(local))
        self.frame = self.session.frame

    def close(self, restore=True):
        if restore:
            for _, attr, _, rest, _ in self.objects:
                if attr.IsValid():
                    attr.Set(usdrt.Vt.Vec3fArray(rest))
        self.objects.clear()
        self.stencils.clear()
        self.stage = None
