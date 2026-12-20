# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
"""Stable Neo-Hookean tetrahedral elasticity wrapped around the base physical energy."""

import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.func
def _tet_kinematics(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.mat33, t: int):
    i, j, k, fourth = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[fourth] - x[i]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    c0, c1, c2 = wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
    return i, j, k, fourth, f0, f1, f2, c0, c1, c2


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_gradient(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    gradient: wp.array[wp.vec3],
):
    t = wp.tid()
    dm = dm_inverse[t]
    i, j, k, fourth, f0, f1, f2, c0, c1, c2 = _tet_kinematics(x, tets, dm, t)
    pressure = lam * (wp.dot(f0, c0) - 1.0 - mu / lam)
    stress = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2)
    h = volume[t] * stress * wp.transpose(dm)
    gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
    gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
    gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
    wp.atomic_add(gradient, i, -gj - gk - gl)
    wp.atomic_add(gradient, j, gj)
    wp.atomic_add(gradient, k, gk)
    wp.atomic_add(gradient, fourth, gl)


class TetEnergy:
    """Add Stable Neo-Hookean tetrahedral elasticity to the base physical objective."""

    def __init__(self, base):
        wp.init()
        model = base.model
        self.base = base
        self.model = model
        self.mu, self.lam = model.tet_material.lame
        self.launcher = KernelLauncher()
        self._tets_i32 = model.tets.to(torch.int32).contiguous()
        self._dm_inv = model.tet_dm_inverse.contiguous()
        self._volume = model.tet_volume.contiguous()
        self._tets_wp = from_torch(self._tets_i32)
        self._dm_inv_wp = from_torch(self._dm_inv, dtype=wp.mat33)
        self._volume_wp = from_torch(self._volume)

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _tet_gradient,
                len(self._tets_i32),
                inputs=[
                    (candidate, wp.vec3),
                    self._tets_wp,
                    self._dm_inv_wp,
                    self._volume_wp,
                    self.mu,
                    self.lam,
                    (gradient, wp.vec3),
                ],
            )
        return gradient
