"""Resident kinematic controls for one deformable mesh in Isaac node order."""

import torch


class NodalTargets:
    """An editable pin mask with no change to the captured tensor addresses."""

    def __init__(self, model, inverse):
        self.pins = model.pinned
        self.inverse = inverse
        self.goals = model.rest.clone()
        self.current = model.rest.clone()
        # Recorded as a scalar for each substep during CUDA graph capture.
        self.fraction = 1.0

    def read(self):
        x, y, z = self.goals.unbind(1)
        targets = torch.stack((x, -z, y, (~self.pins).to(x.dtype)), dim=-1)
        return targets.index_select(0, self.inverse).unsqueeze(0)

    def write(self, values):
        # The shared view has checked shape, dtype, flags and finite values.
        x, y, z, dynamic = values[0].unbind(1)
        self.goals.index_copy_(0, self.inverse, torch.stack((x, z, -y), dim=-1))
        self.pins.index_copy_(0, self.inverse, dynamic == 0.0)
