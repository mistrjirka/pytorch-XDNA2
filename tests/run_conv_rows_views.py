#!/usr/bin/env python3
"""Channel-block views of multi-block NPU outputs need no CPU repack.

The child also checks a CPU-written rows result. Copying its source grid
must not leave it pointing to that source's NPU buffer.
"""
import os
import subprocess
import sys

# The per-op path (the step planner's fallback, and every op of a
# shape-learning first step): its own counters, not the planned chains'.
os.environ["XDNA_LAZY_GRAPH"] = "0"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_PROFILE_MAPPED_CPU", "1")
host_rows = len(sys.argv) > 1 and sys.argv[1] == "--host-rows"
if host_rows:
    os.environ["XDNA_CONV_DIRECT_INPUT"] = "0"
else:
    # Finish the child before acquiring the parent's NPU hardware context.
    subprocess.run([sys.executable, __file__, "--host-rows"], check=True)

import torch
import torch.nn.functional as F
import xdna_train
from xdna_train import device as D

xdna_train.register_xdna_device()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


for channels in (192, 256):
    for step in range(3):
        torch.manual_seed(31 + step)
        x = torch.randn(8, 64, 16, 16).bfloat16().to("xdna")
        w = (torch.randn(channels, 64, 3, 3) * 0.03).bfloat16().to("xdna")
        source = F.conv2d(x, w, padding=1)
        if host_rows:
            source = source + source
        views = ((0, 128), (128, 64)) if channels == 192 else ((0, 128), (128, 128), (192, 64))
        weights = [(torch.randn(64, count, 3, 3) * 0.03).bfloat16() for _, count in views]
        device_weights = [weight.to("xdna") for weight in weights]
        xdna_train.reset_mapped_cpu_stats()
        before = dict(xdna_train.allocator_stats())
        runs = D._C.conv3x3w_npu_runs()
        outputs = [F.conv2d(source[:, start:start + count], weight, padding=1)
                   for (start, count), weight in zip(views, device_weights)]
        after = xdna_train.allocator_stats()
        packs = xdna_train.mapped_cpu_stats().get("npu_conv3x3w.pack", {}).get("calls", 0)
        name = f"{'CPU' if host_rows else 'NPU'} rows C{channels} reuse {step}"
        check(name + " consumers ran on NPU", D._C.conv3x3w_npu_runs() - runs == len(views))
        check(name + " prologue reads the correct buffer",
              after["conv3x3w_prologue_runs"] - before["conv3x3w_prologue_runs"] ==
              (0 if host_rows else len(views)))
        check(name + " CPU pack only for CPU-owned rows", (packs > 0) == host_rows)
        if not host_rows:
            check(name + " no NCHW materialization", after["lazy_materialized"] == before["lazy_materialized"])
        source_cpu = source.cpu().float()
        errors = []
        for (start, count), weight, output in zip(views, weights, outputs):
            expected = F.conv2d(source_cpu[:, start:start + count], weight.float(), padding=1)
            errors.append(float((output.cpu().float() - expected).norm() / expected.norm().clamp_min(1e-12)))
        check(name + " values vs CPU", max(errors) < 0.025, f"worst relative error {max(errors):.5f}")

print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(bool(failures))
