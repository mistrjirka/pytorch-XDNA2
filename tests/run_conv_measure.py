#!/usr/bin/env python3
"""Measured conv placement (XDNA_CONV3X3W_MEASURE): the first forward calls
of a conv shape time the NPU and the CPU path, later calls and that conv's dX
take the faster one.  The cost model alone keeps lab04's stride-2 conv2 on
the CPU (11 ms there, 3.3 ms on the NPU in power-saver), and would put a
cin-3 stem on the NPU if forced (2.5x slower).  Both margins are wide, so the
choice does not depend on the power state.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv_measure.py
"""
import os
import sys

os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.pop("XDNA_CONV3X3W_FORCE", None)
os.environ.pop("XDNA_CONV3X3W_MEASURE", None)

import torch
import torch.nn.functional as F
import xdna_train
from xdna_train import device

xdna_train.register_xdna_device()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def npu_runs_per_call(x, w, stride, calls=9):
    """NPU conv runs of each forward + backward call (warm-up calls included)."""
    x = x.requires_grad_()
    runs = []
    for _ in range(calls):
        r0 = device._C.conv3x3w_npu_runs()
        F.conv2d(x, w, stride=stride, padding=1).float().square().mean().backward()
        xdna_train.synchronize()
        runs.append(device._C.conv3x3w_npu_runs() - r0)
    return runs


torch.manual_seed(0)
x = torch.randn(64, 128, 32, 32).bfloat16().to("xdna")
w = (torch.randn(128, 128, 3, 3) * 0.03).bfloat16().to("xdna").requires_grad_()
runs = npu_runs_per_call(x, w, 2)
# Calls 1-4 sample the NPU, 5-7 the CPU; from call 8 the decision holds.
# While the forward samples the CPU, the undecided dX still follows the cost model.
check("stride-2 conv: forward sampled on both", runs[2] > 0 and runs[5] == runs[2] - 1, str(runs))
check("stride-2 conv: then NPU (forward and dX)", runs[7] >= 2 and runs[8] >= 2, str(runs))

x3 = torch.randn(64, 3, 64, 64).bfloat16().to("xdna")
w3 = (torch.randn(64, 3, 3, 3) * 0.2).bfloat16().to("xdna").requires_grad_()
runs3 = npu_runs_per_call(x3, w3, 1)
check("cin-3 stem: then CPU", runs3[7] == 0 and runs3[8] == 0, str(runs3))
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
