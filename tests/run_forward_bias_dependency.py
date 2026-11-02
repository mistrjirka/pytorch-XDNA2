#!/usr/bin/env python3
"""A convolution must wait for its host-produced bias without switching programs."""
import copy
import os

os.environ["XDNA_LAZY_GRAPH"] = "1"
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C


class Net(nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.raw = raw
        self.layers = nn.ModuleList([nn.Conv2d(128, 128, 3, padding=1, bias=False) for _ in range(4)])

    def forward(self, x):
        a = F.leaky_relu(self.layers[0](x), 1.0)
        z = self.layers[1](a)
        if not self.raw:
            z = F.leaky_relu(z, 1.0)
        bias = z.mean((0, 2, 3))
        y = F.conv2d(z, self.layers[2].weight, bias, padding=1)
        return self.layers[3](F.leaky_relu(y, 1.0))


def row_packs():
    return xdna_train.mapped_cpu_stats().get("npu_conv3x3w.src_rows", {}).get("calls", 0)


for raw in (True, False):
    torch.manual_seed(41)
    model = Net(raw).bfloat16()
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
        before, packs_before = _C.allocator_stats(), row_packs()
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
        saved = after["lazy_graph_published_row_bindings"] - before["lazy_graph_published_row_bindings"]
        packs = row_packs() - packs_before
        assert used > 0, "global forward row layouts were not consumed"
        if raw:
            assert saved == 2 and packs == 2, ("raw producer rows were repacked after a host read", saved, packs)
        else:
            assert saved == 0 and packs == 4, ("unsupported affine publication bypassed its old path", saved, packs)
    print("FORWARD BIAS DEPENDENCY AND GLOBAL ROW LAYOUTS OK:", "raw" if raw else "affine",
          used, "validated uses,", saved, "saved bindings,", packs, "packs, FP32 and one program", flush=True)
