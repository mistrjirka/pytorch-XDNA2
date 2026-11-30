#!/usr/bin/env python3
"""Completed raw dW stays on device until a surviving gradient gets a host read."""
import gc
import os
import time
import weakref

os.environ["XDNA_ASYNC_DW"] = "1"
os.environ["XDNA_LAZY_GRAPH"] = "1"
os.environ["XDNA_NPU_MODE"] = "2"
os.environ["XDNA_PROFILE_MAPPED_CPU"] = "1"
os.environ["XDNA_CONV3X3W_SYNC_BUILD"] = "1"

import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C
from npu_tolerance import within


def calls(name):
    return xdna_train.mapped_cpu_stats().get(name, {}).get("calls", 0)


torch.manual_seed(23)
# Reuse the existing deferred-batch fixture geometry and cached stream keys.
x_cpu = torch.randn(8, 128, 8, 8, dtype=torch.bfloat16)
w_cpu = torch.randn(128, 128, 3, 3, dtype=torch.bfloat16)
references = []
for dtype in (torch.bfloat16, torch.float32):
    w = w_cpu.to(dtype).clone().requires_grad_()
    F.conv2d(x_cpu.to(dtype), w, padding=1).sum().backward()
    references.append(w.grad.detach().clone())
del w

# Learn any non-catalogue scalar schemas without an NPU dispatch.
_C.set_npu_mode(0)
warm_weight = torch.nn.Parameter(w_cpu.to("xdna"))
F.conv2d(x_cpu.to("xdna"), warm_weight, padding=1).sum().backward()
xdna_train.synchronize()
del warm_weight
_C.set_npu_mode(2)

x = x_cpu.to("xdna")
weight = torch.nn.Parameter(w_cpu.to("xdna"))
before_complete = calls("npu_conv3x3w.dw.complete")
before_unpack = calls("npu_conv3x3w.dw.unpack")
_C.record_program_streams(True)
y = F.conv2d(x, weight, padding=1)
loss = y.sum()
loss.backward()
xdna_train.synchronize()

# Observe completion without asking for the gradient or retaining a device BO.
# This is a bounded wait for the planned helper, not another launch policy.
deadline = time.monotonic() + 5
while calls("npu_conv3x3w.dw.complete") == before_complete:
    if time.monotonic() >= deadline:
        raise AssertionError("planned raw dW did not complete within five seconds")
    time.sleep(0.01)
assert calls("npu_conv3x3w.dw.unpack") == before_unpack, "batch completion unpacked a host gradient"
records = _C.record_program_streams(False)
assert sum(stream["key"].startswith("dw:") for sub in records for stream in sub["streams"]) == 1
saved = weight.grad.detach()
owner = weakref.ref(weight)
del weight, y, loss
gc.collect()
assert owner() is None, "raw gradient reader retained the parameter"

_C.record_program_streams(True)
got = saved.cpu()
assert calls("npu_conv3x3w.dw.unpack") - before_unpack == 1, "host read did not convert exactly once"
ok, error, bound = within(got, *references)
assert ok, ("raw gradient", error, bound)
assert torch.equal(saved.cpu(), got), "repeated gradient read changed"
assert calls("npu_conv3x3w.dw.unpack") - before_unpack == 1, "repeated read converted again"
assert not any(stream["key"].startswith("dw:") for sub in _C.record_program_streams(False) for stream in sub["streams"])
print("RAW DW: device completion without unpack, collected parameter, one exact-repeat host read", flush=True)
