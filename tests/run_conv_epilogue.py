#!/usr/bin/env python3
"""Stage 9 dX epilogue: conv1 -> BN1 -> act -> conv2 -> BN2 -> act -> conv3.
conv2's dY comes from BN2's rows backward and its dX feeds act's backward
directly, so the planned backward chain computes it with the epilogue (g and
BN1's backward sums on the core).  With a skip path (act's output also added
to the result) the gradient is a sum first (a sum stage).  The reference is
the same run with the epilogue off (XDNA_CONV_EPILOGUE=0, a child process:
no backward chains, the backward runs per op and on the host); each
gradient's error vs CPU fp32 must be no worse than the reference's plus one
bf16 step (the two backwards round differently).

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_conv_epilogue.py
"""
import os
import subprocess
import sys

os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import xdna_train  # noqa: E402

xdna_train.register_xdna_device()
CASES = [("leaky", True), ("relu", True), ("leaky skip", True)]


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


def grads(name, device="xdna", dtype=torch.bfloat16):
    torch.manual_seed(0)
    net = Net("relu" in name, "skip" in name).bfloat16().to(device, dtype)
    x = torch.randn(8, 128, 16, 16).bfloat16().to(device, dtype).requires_grad_()
    r = torch.randn(8, 128, 16, 16).bfloat16().to(device, dtype)
    e0 = xdna_train.allocator_stats()["lazy_graph_backward_chains"]
    (net(x) * r).sum().backward()
    out = {"dx": x.grad.float().cpu()}
    out.update({n: p.grad.float().cpu() for n, p in net.named_parameters()})
    return out, xdna_train.allocator_stats()["lazy_graph_backward_chains"] - e0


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
    fp32, _ = grads(name, "cpu", torch.float32)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    # Worst excess of the chain's error over the reference's, vs CPU fp32.
    excess = {k: rel(got[k], fp32[k]) - rel(refs[name][k], fp32[k]) for k in got}
    worst = max(excess, key=excess.get)
    ok = excess[worst] <= 2.0 ** -8 and (runs > 0) == want_epi
    print(f"{name}: backward chains {runs} (want {'>0' if want_epi else '0'}), worst error excess over off "
          f"{100 * excess[worst]:.3f}% ({worst}: {100 * rel(got[worst], fp32[worst]):.3f}% vs fp32) "
          f"{'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        failures.append(name)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
