#!/usr/bin/env python3
"""Convolution -> spatial mean sends broadcast dY directly to dW, without ReLU."""
import os
import sys
from pathlib import Path

os.environ["XDNA_PROFILE_MAPPED_CPU"] = "1"
import torch
import torch.nn.functional as F
import xdna_train

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npu_tolerance import within

xdna_train.register_xdna_device()
_C = xdna_train.device._C


def reference(x, w, g, dtype):
    weight = w.detach().to(dtype).requires_grad_(True)
    y = F.conv2d(x.to(dtype), weight, padding=1).mean((2, 3), keepdim=True)
    y.backward(g.to(dtype))
    return y.detach().float(), weight.grad.float()


for batch, channels, height, width in ((4, 64, 2, 3), (4, 192, 2, 3), (16, 512, 2, 2)):
    x = torch.randn(batch, 64, height, width, generator=torch.Generator().manual_seed(51)).bfloat16()
    w = (torch.randn(channels, 64, 3, 3, generator=torch.Generator().manual_seed(52)) * 0.04).bfloat16()
    device_x = x.to("xdna")
    weight = w.to("xdna").requires_grad_(True)
    for step in range(2):
        g = torch.randn(batch, channels, 1, 1, generator=torch.Generator().manual_seed(53 + step)).bfloat16()
        weight.grad = None
        xdna_train.reset_mapped_cpu_stats()
        _C.record_program_streams(True)
        try:
            y = F.conv2d(device_x, weight, padding=1).mean((2, 3), keepdim=True)
            y.backward(g.to("xdna"))
            actual, dw = y.detach().cpu().float(), weight.grad.cpu().float()
        finally:
            records = _C.record_program_streams(False)
        packs = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.dw.pack", {}).get("calls", 0)
        assert packs == 1, (channels, step, "only external image needs a dW pack", packs)
        streams = [s for record in records for s in record["streams"]]
        assert any(s.get("selectors", {}).get("unfold") == height for s in streams), (channels, step, records)
        assert any(s["family"] == "conv3x3w_dw" and "--d-rs" in s["arguments"] for s in streams), (channels, step, records)
        yb, db = reference(x, w, g, torch.bfloat16)
        yf, df = reference(x, w, g, torch.float32)
        for name, result, bf16, fp32 in (("output", actual, yb, yf), ("dW", dw, db, df)):
            ok, error, bound = within(result, bf16, fp32)
            assert ok, (channels, step, name, error, bound)
        print(f"C{channels} step{step}: broadcast dY direct, one image pack, CPU bounds OK", flush=True)
print("ALL OK", flush=True)
