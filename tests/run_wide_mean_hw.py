#!/usr/bin/env python3
"""Hardware: a mean of a sum or combine stage wider than 64 channels.

The sum stream's reduce fragment sums each 64-channel plane into its own
channels (two planes per 128-channel block); the executor adds the blocks.
(y * y).mean() of conv outputs with 128 and 256 channels must be NPU mean
stages within 1 bf16 ulp of torch on the same NPU values (the NPU sums in
another order, in fp32 per core).

Run: PYTHONPATH=<repo> python tests/run_wide_mean_hw.py
"""
import sys

import torch
import torch.nn as nn
import xdna_train
from xdna_train.device import _C

xdna_train.register_xdna_device()
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(64, 128, 3, padding=1)
        self.b = nn.Conv2d(64, 256, 3, padding=1)

    def forward(self, x):
        ya, yb = self.a(x), self.b(x)
        return ya, yb, (ya * ya).mean(), (yb * yb).mean()


torch.manual_seed(0)
net = Net().to("xdna", torch.bfloat16)
x = torch.randn(2, 64, 16, 16, generator=torch.Generator().manual_seed(1)).bfloat16().to("xdna")
with torch.no_grad():
    for _ in range(2):
        out = net(x)
        [o.cpu() for o in out]
    xdna_train.set_npu_mode(0)  # the plan of one captured step (chains would reorder nodes)
    with xdna_train.lazy_graph_capture() as nodes:  # nodes arrive at the flush (the host read)
        [o.cpu() for o in net(x)]
    xdna_train.set_npu_mode(2)
    plan = _C.plan_step_graph(nodes)
    by_seq = {n["seq"]: n for n in nodes}
    means = {by_seq[seq]["args"][0]["sh"][1]: where for seq, op, where in plan["placement"] if op == "aten::mean."}
    check("128- and 256-channel means are NPU mean stages",
          all(means.get(c, "").endswith(" mean") for c in (128, 256)), str(means))
    before = xdna_train.allocator_stats()["lazy_graph_mean_stages"]
    ya, yb, ma, mb = net(x)
    # Read the means first: their flush holds conv, product and mean (a read
    # of y first would flush the conv alone and leave the mean to the host).
    got = (ma.cpu(), mb.cpu())
    ran = xdna_train.allocator_stats()["lazy_graph_mean_stages"] - before
    check("both means ran as NPU mean stages", ran == 2, str(ran))
    for c, y, m in ((128, ya, got[0]), (256, yb, got[1])):
        yc = y.cpu()
        want = (yc * yc).mean()
        ulp = abs(int(m.cpu().view(torch.int16)) - int(want.view(torch.int16)))
        check(f"{c}-channel mean within 1 bf16 ulp of torch", ulp <= 1, f"{float(m.cpu())} vs {float(want)}")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
