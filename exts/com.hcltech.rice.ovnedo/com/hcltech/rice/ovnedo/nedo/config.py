# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0  # N/m (includes thickness)
    tri_ka: float = 20.0
    edge_ke: float = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    friction: float = 0.6
    cloth_friction: float | None = None


@dataclass(frozen=True)
class TetMaterial:
    density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    friction: float = 0.6
    cloth_friction: float | None = None
    lame_shift: bool = True

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    reuse_contacts: bool = False
    dat: bool = False
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    rest_exclusion_radius: float = 0.0
    edge_eps: float = 1e-5
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None

    def __post_init__(self):
        if self.initialization not in ("inertial", "adaptive", "gravity"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if self.grid_row_reserve is not None:
            object.__setattr__(self, "grid_row_reserve", tuple(self.grid_row_reserve))
        if self.graph_pair_reserve is not None:
            object.__setattr__(self, "graph_pair_reserve", tuple(self.graph_pair_reserve))
