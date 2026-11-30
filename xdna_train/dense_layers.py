"""Dense layers as 1x1 convolutions over a grid of 1x1 images.

`aten::linear` decomposes into addmm / matmul, and its backward into two mm
and a sum over the batch. No NPU engine runs those 2-D ops, so a classifier
head (ResNet / VGG fc layers) runs on the host between NPU stages. A Linear
of a [B, K] input is the same arithmetic as a 1x1 convolution of a
[B, K, 1, 1] input: each sample is one pixel. Here the xdna `aten::linear`
records that convolution on 4-D views, so autograd records the existing
`convolution_backward` (dX, dW, dB) and the planner lowers all of it to the
conv engine. The views share storage, so readers of the [*, N] result see
the convolution's output.

Only BFloat16 takes this route (the conv engine's dtype). Other dtypes keep
the composite decomposition below, which matches `aten::linear`'s own.
"""
from __future__ import annotations

import math
import os

import torch

_LIB = None
_STREAMING = False


def _composite(input, weight, bias):
    if input.dim() == 2 and bias is not None:
        return torch.addmm(bias, input, weight.t())
    out = torch.matmul(input, weight.t())
    return out if bias is None else out + bias


def _linear(input, weight, bias=None):
    if (input.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.dim() != 2
            or input.dim() < 1 or (bias is not None and bias.dtype != torch.bfloat16)):
        return _composite(input, weight, bias)
    if _STREAMING:
        from .streaming_linear import linear
        from .pixel_linear import flatten_image_shape
        return linear(input, weight, bias, flatten_image_shape(input))
    from .pixel_linear import linear_from_flatten
    mapped = linear_from_flatten(input, weight, bias)
    if mapped is not None:
        return mapped
    n, k = weight.shape
    lead = input.shape[:-1]
    b = math.prod(lead)
    # reshape keeps a view when the input is contiguous in its last dim (the
    # common case); otherwise it copies, as matmul's own reshape would.
    x = input.reshape(b, k, 1, 1)
    w = weight.reshape(n, k, 1, 1)
    y = torch.convolution(x, w, bias, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
    return y.view(*lead, n)


def install() -> None:
    """Route xdna `aten::linear` through the 1x1 convolution above."""
    global _LIB, _STREAMING
    if _LIB is not None:
        return
    _LIB = torch.library.Library("aten", "IMPL")
    # Development selection until the hardware equivalence gate. This uses
    # ordinary F.linear, not a parallel test-only implementation.
    _STREAMING = os.environ.get('XDNA_STREAMING_LINEAR') == '1'
    if _STREAMING:
        from .streaming_linear import install_autograd
        install_autograd()
    _LIB.impl("linear", _linear, "AutogradPrivateUse1")
