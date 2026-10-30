#!/usr/bin/env python3
"""Stage 9 dX epilogue: conv1 -> BN1 -> act -> conv2 -> BN2 -> act -> conv3.
conv2's dY comes from BN2's rows backward and its dX feeds act's backward
directly, so it runs on the NPU with the epilogue (g and BN1's backward sums
on the core).  With a skip path (act's output also added to the result) the
gradient is a sum first, so the plain dX must run.  Gradients must match the
same run with the epilogue off (XDNA_CONV_EPILOGUE=0, a child process): the
only difference is the BatchNorm scale rounded to bf16 for the mask.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv_epilogue.py
"""
import os
import subprocess
import sys

# The per-op path (the step planner's fallback, and every op of a
# shape-learning first step): its own counters, not the planned chains'.
os.environ["XDNA_LAZY_GRAPH"] = "0"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_CONV3X3W_MIN_MACS", "0")
# The NPU dW: a CPU dW makes dY host-current, which drops the rows the
# epilogue dX reads.
os.environ.setdefault("XDNA_CONV3X3W_DW_MIN_MACS", "0")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import xdna_train  # noqa: E402

xdna_train.register_xdna_device()
CASES = [("leaky", True), ("relu", True), ("leaky skip", False)]


class Net(nn.Module):
    def __init__(self, relu, skip):
        super().__init__()
        act = nn.ReLU() if relu else nn.LeakyReLU(0.2)
        self.c1 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(128)
        self.a1 = act
        self.c2 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.n2 = nn.BatchNorm2d(128)
        self.a2 = act
        self.c3 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.skip = skip

    def forward(self, x):
        y = self.a1(self.n1(self.c1(x)))
        z = self.c3(self.a2(self.n2(self.c2(y))))
        return z + y if self.skip else z


def grads(name):
    torch.manual_seed(0)
    net = Net("relu" in name, "skip" in name).bfloat16().to("xdna")
    x = torch.randn(8, 128, 16, 16).bfloat16().to("xdna").requires_grad_()
    r = torch.randn(8, 128, 16, 16).bfloat16().to("xdna")
    e0 = xdna_train.allocator_stats()["conv_epilogue_runs"]
    (net(x) * r).sum().backward()
    out = {"dx": x.grad.cpu()}
    out.update({n: p.grad.cpu() for n, p in net.named_parameters()})
    return out, xdna_train.allocator_stats()["conv_epilogue_runs"] - e0


if len(sys.argv) > 1:  # child: the reference run, epilogue off
    torch.save({name: grads(name)[0] for name, _ in CASES}, sys.argv[1])
    sys.exit(0)

ref_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"xdna_epilogue_ref_{os.getpid()}.pt")
env = dict(os.environ, XDNA_CONV_EPILOGUE="0")
subprocess.run([sys.executable, __file__, ref_path], env=env, check=True)
refs = torch.load(ref_path)
os.unlink(ref_path)
failures = []
for name, want_epi in CASES:
    got, runs = grads(name)
    errs = {k: ((got[k].float() - refs[name][k].float()).norm() / refs[name][k].float().norm()).item()
            for k in got}
    worst = max(errs.values())
    ok = worst < 0.01 and (runs > 0) == want_epi
    print(f"{name}: epilogue runs {runs} (want {'>0' if want_epi else '0'}), worst grad rel vs off "
          f"{worst:.5f} {'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        failures.append(name)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
