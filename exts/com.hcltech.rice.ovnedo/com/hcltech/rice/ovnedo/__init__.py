"""NeDO cloth and tetrahedral solids for Isaac Sim."""

from pathlib import Path

REVISION = "7fdfb8c074c44d8257089f992e37cb431ed58933"
CHECKPOINT = "2026-12-05.pt"
WEIGHTS_SHA256 = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"
BUNDLE = Path(__file__).resolve().parents[4] / "pip_prebundle"


def __getattr__(name):
    if name in {"set_solver", "get_solver", "view"}:
        from . import backends

        return getattr(backends, name)
    if name == "cut":
        from .slice import cut

        return cut
    raise AttributeError(name)
