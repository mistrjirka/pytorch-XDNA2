#!/usr/bin/env python3
"""P6: BatchNorm backward fused into its consumers.
conv1 -> BN1 -> act -> conv2 -> BN2 -> act -> conv3.  conv3's dX runs the
activation-backward epilogue, which also sums g and g * x, so BN2's backward
reads no tensor: its input gradient stays pending, and conv2's dX and dW apply
it on the NPU while they read g and x (conv3x3w / conv3x3w_dw --bn-rs).
conv2's dX also runs the epilogue for BN1, so BN1's gradient is pending too.
A gradient hook on conv2's output reads BN2's gradient on the CPU, which must
write it (the fallback).  Accuracy: against an fp32 CPU run, each gradient
must be about as close as in the eager run (a child process with
XDNA_LAZY_POINTWISE=0: no rows, so no pending values).  The bf16 chain is
~10 % off fp32 on the BatchNorm sums, so the two runs differ by a few percent
without either being worse.  The epilogue-off run is no reference: the CPU
activation backward sums g and g * x too, so its gradient is pending as well.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_bn_fused.py
"""
import os
import subprocess
import sys

os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_CONV3X3W_MIN_MACS", "0")
# The NPU dW: a CPU dW makes dY host-current, which writes the pending
# gradient on the CPU.
os.environ.setdefault("XDNA_CONV3X3W_DW_MIN_MACS", "0")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import xdna_train  # noqa: E402

xdna_train.register_xdna_device()
KEYS = ("bn_pending_created", "bn_pending_written", "conv_bn_dx_runs", "conv_bn_dw_runs")
# name -> (relu, hook on conv2's output, minimum fused dX runs, CPU writes)
CASES = {"leaky": (False, False, 2, 0), "relu": (True, False, 2, 0), "leaky hooked": (False, True, 1, 1)}


class Net(nn.Module):
    def __init__(self, relu, hooked):
        super().__init__()
        act = nn.ReLU() if relu else nn.LeakyReLU(0.2)
        self.c1 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(128)
        self.a1 = act
        self.c2 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.n2 = nn.BatchNorm2d(128)
        self.a2 = act
        self.c3 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.hooked = hooked
        self.seen = []

    def forward(self, x):
        y = self.a1(self.n1(self.c1(x)))
        h = self.c2(y)
        if self.hooked:  # a CPU reader of BN2's input gradient
            h.register_hook(lambda g: self.seen.append(g.float().sum().item()))
        return self.c3(self.a2(self.n2(h)))


def grads(name, device="xdna", dtype=torch.bfloat16):
    relu, hooked = CASES[name][:2]
    torch.manual_seed(0)
    net = Net(relu, hooked).to(dtype).to(device)
    x = torch.randn(8, 128, 16, 16).bfloat16().to(dtype).to(device).requires_grad_()
    r = torch.randn(8, 128, 16, 16).bfloat16().to(dtype).to(device)
    s0 = xdna_train.allocator_stats()
    (net(x) * r).sum().backward()
    out = {"dx": x.grad.float().cpu()}
    out.update({n: p.grad.float().cpu() for n, p in net.named_parameters()})
    s1 = xdna_train.allocator_stats()
    return out, {k: s1.get(k, 0) - s0.get(k, 0) for k in KEYS}


if len(sys.argv) > 1:  # child: the eager reference run
    torch.save({name: grads(name)[0] for name in CASES}, sys.argv[1])
    sys.exit(0)

ref_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"xdna_bn_fused_ref_{os.getpid()}.pt")
env = dict(os.environ, XDNA_LAZY_POINTWISE="0")
subprocess.run([sys.executable, __file__, ref_path], env=env, check=True)
eager = torch.load(ref_path)
os.unlink(ref_path)
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
failures = []
for name, (_, _, min_dx, writes) in CASES.items():
    exact = grads(name, "cpu", torch.float32)[0]
    got, n = grads(name)
    # Worst excess error over the eager run's, per gradient, vs fp32.
    excess = {k: rel(got[k], exact[k]) - 1.1 * rel(eager[name][k], exact[k]) for k in got}
    worst = max(excess, key=excess.get)
    ok = (excess[worst] < 0.005 and n["bn_pending_created"] >= 2 and n["conv_bn_dx_runs"] >= min_dx and
          n["conv_bn_dw_runs"] >= min_dx and n["bn_pending_written"] == writes)
    print(f"{name}: {n}, {worst} vs fp32 {rel(got[worst], exact[worst]):.4f} "
          f"(eager {rel(eager[name][worst], exact[worst]):.4f}) {'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        failures.append(name)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
