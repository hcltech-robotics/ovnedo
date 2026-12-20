"""Serializable NeDO parameters. Safe to import in USD tools without CUDA."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    dt: float = 1 / 300
    iterations: int = 5
    substeps: int = 1
    tune: bool = True
    guard_max_vertices: int = 256
    density: float = 0.4
    shear: float = 25.0
    area: float = 40.0
    bend: float = 0.001
    friction: float = 0.8
    self_friction: float = 0.3
    body_radius: float = 0.008
    self_radius: float = 0.002
    query_radius: float = 0.007
    self_stiffness: float = 300.0
    body_stiffness: float = 1000.0
    gravity: float = 9.81
    feedback: bool = False
    young_modulus: float = 1.0e5
    poisson: float = 0.4
    self_contact: bool = True
    damping_rate: float = 0.0
    friction_memory: float = 0.0
    # Lower bound in metres on the *initial scale* of a substep.
    # The learned direction and actual displacement can still be zero.
    step_scale_floor: float = 0.0
    strain_filter: float = 0.0
    strain_limit: float = 0.0
    strain_strength: float = 1.0

    def __post_init__(self):
        import math

        for name, value in vars(self).items():
            if name in ("tune", "feedback", "self_contact"):
                if type(value) is not bool:
                    raise ValueError(f"{name} must be a boolean")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Expected a finite number for {name}")
        if type(self.guard_max_vertices) is not int or self.guard_max_vertices < 0:
            raise ValueError("guard_max_vertices must be a nonnegative integer")
        if not isinstance(self.iterations, int) or self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if not isinstance(self.substeps, int) or not (1 <= self.substeps <= 8):
            raise ValueError("substeps must be an integer from 1 through 8")
        if min(self.dt, self.density, self.body_radius, self.self_radius, self.young_modulus) <= 0:
            raise ValueError("dt, density, contact radii and Young's modulus must be positive")
        if self.query_radius <= self.self_radius:
            raise ValueError("query radius must exceed cloth contact radius")
        if not 0.0 <= self.friction_memory <= 1.0:
            raise ValueError("Friction memory must be in [0, 1]")
        if not 0.0 <= self.strain_filter <= 1.0:
            raise ValueError("Strain filter must be in [0, 1]")
        if not 0.0 <= self.step_scale_floor < self.query_radius:
            raise ValueError("Step scale floor must be nonnegative and below the contact query radius")
        if self.strain_limit < 0 or not 0 < self.strain_strength <= 1:
            raise ValueError("Expected nonnegative strain limit and relaxation in (0, 1]")
        if (
            min(
                self.shear,
                self.area,
                self.bend,
                self.friction,
                self.self_friction,
                self.self_stiffness,
                self.body_stiffness,
                self.gravity,
                self.damping_rate,
            )
            < 0
            or not -1.0 < self.poisson < 0.5
        ):
            raise ValueError("Invalid material or physics parameters")
