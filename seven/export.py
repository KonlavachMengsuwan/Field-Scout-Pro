"""Export an evaluated Scout U-Net with a 1–16 channel dense 1×1 head."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

WIDTHS = (8, 16, 24, 40, 64, 80)
TRUNK = 387_568


def _check_conv(conv, ci, co, k):
    if not (isinstance(conv, nn.Conv2d) and conv.in_channels == ci
            and conv.out_channels == co and conv.kernel_size == (k, k)
            and conv.stride == (1, 1) and conv.dilation == (1, 1)
            and conv.padding == (k // 2, k // 2) and conv.padding_mode == "zeros"
            and conv.groups == 1):
        raise ValueError(f"Expected a {ci} to {co} channel {k}×{k} Scout convolution")


@torch.no_grad()
def pack(model) -> bytes:
    """Return little-endian binary16 bytes without changing training state or device."""
    model = deepcopy(model).cpu().float().eval()
    if len(model.down) != len(WIDTHS) or len(model.up) != len(WIDTHS) - 1:
        raise ValueError("Expected six encoder and five decoder stages")
    arrays = []

    def add(block, ci, co, k):
        if not (len(block) == 3 and isinstance(block[1], nn.BatchNorm2d)
                and isinstance(block[2], nn.ReLU)):
            raise ValueError("Expected Conv2d, BatchNorm2d and ReLU")
        _check_conv(block[0], ci, co, k)
        fused = fuse_conv_bn_eval(block[0], block[1])
        weights = fused.weight.detach().numpy()
        # SIMD kernels use [output block, ky, kx, input, 8 output lanes].
        packed = weights.reshape(co // 8, 8, ci, k, k).transpose(0, 3, 4, 2, 1)
        arrays.extend((fused.bias.detach().numpy(), packed))

    prev = 3
    for (first, second), c in zip(model.down, WIDTHS):
        add(first, prev, c, 3)
        add(second, c, c, 3)
        prev = c
    for (shrink, fuse, out), c in zip(model.up, reversed(WIDTHS[:-1])):
        add(shrink, prev, c, 1)
        add(fuse, 2 * c, c, 3)
        add(out, c, c, 3)
        prev = c
    channels = model.head.out_channels
    if not 1 <= channels <= 16 or model.head.bias is None:
        raise ValueError("Expected a biased head with 1 to 16 output channels")
    _check_conv(model.head, prev, channels, 1)
    arrays.extend((model.head.bias.detach().numpy(), model.head.weight.detach().numpy()))
    with np.errstate(over="ignore", invalid="ignore"):
        data = np.concatenate([a.ravel() for a in arrays]).astype("<f2")
    if data.size != TRUNK + 9 * channels or not np.isfinite(data).all():
        raise ValueError("Wrong packed size or non-finite float16 coefficient")
    return data.tobytes()
