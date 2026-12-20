"""Capture-time block sizes for deformation and contact kernels on large SM120 devices."""

from .constraints import _relax_and_project
from .nedo.collision import dat
from .nedo.energy import kernels
from .nedo.solver.graph import _truncate_and_store

# Warp reductions require complete warps.
BLOCKS = {
    kernels.vertex_gradient4: 64,
    kernels.elastic_boxes: 64,
    kernels.vertex_gradient: 64,
    kernels.elasticity_gradient: 64,
    kernels.build_primitive_boxes: 64,
    kernels.cloth_vt_gradient: 32,
    kernels.cloth_both_gradient: 64,
    kernels.cloth_ee_gradient: 64,
    _relax_and_project: 64,
    dat._init_projection: 64,
    dat._build_prim_bounds: 64,
    _truncate_and_store: 64,
    dat._apply_truncation: 64,
    dat._clip_both: 64,
}
