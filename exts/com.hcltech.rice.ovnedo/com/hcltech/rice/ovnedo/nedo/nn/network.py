# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
from dataclasses import dataclass

import torch
from torch.nn.functional import pad

from ..state import History


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)


class InferenceWeights:
    """Packed weights shared by live meshes on one CUDA stream."""

    def __init__(self, checkpoint, device):
        config = checkpoint["config"]["network"]
        if config["width"] != 96 or config["depth"] != 1:
            raise ValueError("NeDO requires a width-96, depth-1 checkpoint")
        self.initial_scale = config["initial_scale"]
        state = checkpoint["network"]

        def linear(name, *, norm=None, rows=0, cols=0, dtype=torch.float16):
            weight = state[name + ".weight"].double().T
            bias = state[name + ".bias"].double()
            if norm:
                bias += state[norm + ".bias"].double() @ weight
                weight = state[norm + ".weight"].double()[:, None] * weight
            if rows or cols:
                extra = cols - weight.shape[1] if cols else 0
                weight = pad(weight, (0, extra, 0, rows - len(weight) if rows else 0))
                bias = pad(bias, (0, extra))
            return weight.to(dtype).contiguous().to(device), bias.float().to(device)

        self.encoder = (
            *linear("input_encoder.0", rows=16),
            *linear("input_encoder.2"),
            state["blocks.0.norm1.weight"].to(device),
            state["blocks.0.norm1.bias"].to(device),
        )
        self.update = (
            *linear("blocks.0.projection"),
            *linear("blocks.0.mlp.0", norm="blocks.0.norm2"),
            *linear("blocks.0.mlp.2"),
            *linear("direction_head.0", norm="output_norm"),
            *linear("direction_head.2", cols=16),
        )
        self.scale = (
            *linear("scale_head.0", norm="output_norm", rows=128, cols=128, dtype=torch.float32),
            *linear("scale_head.2", rows=128, cols=4, dtype=torch.float32),
        )

    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)
