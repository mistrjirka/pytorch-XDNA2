#!/usr/bin/env python3
"""A convolution must wait for its host-produced bias without switching programs."""
import copy
import os

os.environ["XDNA_LAZY_GRAPH"] = "1"
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv2d(128, 128, 3, padding=1, bias=False) for _ in range(4)])

    def forward(self, x):
        a = F.leaky_relu(self.layers[0](x), 1.0)
        z = F.leaky_relu(self.layers[1](a), 1.0)
        bias = z.mean((0, 2, 3))
        y = F.conv2d(z, self.layers[2].weight, bias, padding=1)
        return self.layers[3](F.leaky_relu(y, 1.0))


torch.manual_seed(41)
model = Net().bfloat16()
reference = copy.deepcopy(model).float()
model = model.to("xdna")
x = torch.randn(2, 128, 8, 8).bfloat16()
with torch.no_grad():
    expected = reference(x.float())
    device_x = x.to("xdna")
    for _ in range(2):
        output = model(device_x)
        xdna_train.synchronize()
        output.cpu()
    before = _C.allocator_stats()
    for _ in range(2):
        _C.record_program_streams(True)
        output = model(device_x)
        xdna_train.synchronize()
        records = _C.record_program_streams(False)
        got = output.cpu().float()
        relative = (got - expected).square().mean().sqrt() / expected.square().mean().sqrt()
        assert float(relative) < 0.04, ("forward versus FP32", float(relative))
        chains = [record for record in records if record["phase"] == "npu_chain.fwd"]
        assert len(chains) >= 2, ("host bias did not split forward submissions", records)
        assert len({record["program"] for record in chains}) == 1, "host dependency forced a program switch"
    after = _C.allocator_stats()
    used = after["lazy_graph_declared_forward_boundary_windows"] - before["lazy_graph_declared_forward_boundary_windows"]
    assert used > 0, "global forward row layouts were not consumed"
print("FORWARD BIAS DEPENDENCY AND GLOBAL ROW LAYOUTS OK:", used,
      "validated uses, FP32 reference and two submissions on one program", flush=True)
