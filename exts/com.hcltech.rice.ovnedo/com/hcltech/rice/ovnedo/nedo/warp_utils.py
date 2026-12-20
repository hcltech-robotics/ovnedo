# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
from functools import lru_cache

import torch
import warp as wp


@lru_cache(maxsize=32)
def stream_from_torch(stream):
    return wp.stream_from_torch(stream)


@lru_cache(maxsize=16)
def device_from_torch(device):
    return wp.device_from_torch(device)


def warp_stream(device):
    if device.type != "cuda":
        return None
    return stream_from_torch(torch.cuda.current_stream(device))


def from_torch(tensor, *, dtype=None):
    # Kernel-only inputs can use the Warp descriptor directly. It keeps a
    # reference to the tensor for the duration of a recorded command.
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False, return_ctype=True)


def _to_warp_arg(value):
    if isinstance(value, torch.Tensor):
        return from_torch(value)
    if isinstance(value, tuple):
        tensor, dtype = value
        return from_torch(tensor, dtype=dtype)
    return value


def _arg_device(value):
    if isinstance(value, torch.Tensor):
        return device_from_torch(value.device)
    if isinstance(value, tuple):
        return device_from_torch(value[0].device)
    return value.device


class KernelLauncher:
    """Launch on the active Warp stream while building the resident CUDA graph."""

    def __init__(self, *, max_blocks=0):
        self.max_blocks = max_blocks
        self.blocks = {}

    def launch(self, kernel, count, inputs, *, device=None):
        dev = _arg_device(inputs[0]) if device is None else device
        wp.launch(
            kernel,
            count,
            inputs=[_to_warp_arg(v) for v in inputs],
            device=dev,
            stream=wp.get_stream(dev),
            block_dim=self.blocks.get(kernel, 256),
            max_blocks=self.max_blocks if kernel.grid_stride else 0,
        )
