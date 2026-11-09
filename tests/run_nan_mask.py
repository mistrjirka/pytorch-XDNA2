#!/usr/bin/env python3
"""The act-backward epilogue's mask on NaN and infinite pre-activations.

torch's ReLU backward (threshold_backward on the result) passes dz where the
pre-activation z is NaN and gives exactly 0 where z <= 0; LeakyReLU's
(leaky_relu_backward on the input) takes dz * slope for a NaN z. The NPU
epilogue classifies z by its bits (conv3x3w_kernel.cc epilogue_half). z is a
leaf with NaN, +-inf and +-0 values; a conv's dX fused with the activation's
backward gives z.grad. Checked: NaN positions equal, exact zeros where the
mask is off, finite values within npu_tolerance.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_nan_mask.py
"""
import sys

import torch
import torch.nn.functional as F
import xdna_train
from npu_tolerance import within

xdna_train.register_xdna_device()
torch.manual_seed(0)
z0 = torch.randn(4, 128, 8, 8)
z0[0, :, 3, 3] = float("nan")
z0[1, 5, 2, 2] = float("nan")
z0[1, 6, 2, 2] = -float("nan")
z0[2, 7, 4, 4] = float("inf")
z0[2, 8, 4, 4] = -float("inf")
z0[3, 9, 1, 1] = 0.0
z0[3, 10, 1, 1] = -0.0
w = torch.randn(128, 128, 3, 3) * (2.0 / (9 * 128)) ** 0.5
failures = []


def grad(device, dtype, activation):
    z = z0.to(dtype).to(device).detach().requires_grad_()
    y = F.conv2d(activation(z), w.to(dtype).to(device), padding=1)
    y.float().sum().backward()
    return z.grad.cpu().float()


for name, activation in (("relu", F.relu), ("leaky", lambda v: F.leaky_relu(v, 0.2))):
    fp32 = grad("cpu", torch.float32, activation)
    bf16 = grad("cpu", torch.bfloat16, activation)
    before = xdna_train.allocator_stats()["lazy_graph_backward_chains"]
    got = grad("xdna", torch.bfloat16, activation)
    chains = xdna_train.allocator_stats()["lazy_graph_backward_chains"] - before
    nan_equal = bool(torch.equal(torch.isnan(got), torch.isnan(fp32)))
    off = (z0 <= 0) if name == "relu" else torch.zeros_like(z0, dtype=torch.bool)
    zeros_exact = bool((got[off] == 0).all())
    finite = ~torch.isnan(fp32)
    ok, error, bound = within(got[finite], bf16[finite], fp32[finite])
    good = chains > 0 and nan_equal and zeros_exact and ok
    print(f"{name}: backward chains {chains}, NaN positions equal {nan_equal}, "
          f"masked zeros exact {zeros_exact}, error {error:.4f} (bound {bound:.4f}) {'OK' if good else 'FAIL'}")
    if not good:
        failures.append(name)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
