#!/usr/bin/env python3
"""Plan step 5, the optimizer engine on a stride-2 3x3 weight (a resnet
downsample block): its dW writes G into the state (conv3x3w_dw --s2
--g-state), the engine packs F in the forward's tap class order with the
split's prologue slots (adam.py --f-s2 3) and D as FromDx2's phase convs
with the 1x1 shortcut's objects (--d-s2), and the chains read both.  Per
step, from the step's own inputs: every conv weight's gradient vs FP32 on
the CPU (a wrong F, D or G layout gives ~100 %), every parameter and moment
vs torch's CPU fused Adam (as run_lazy_adam.py); steady steps fill no host
tensor of the stride-2 weight (its forward and dX read F and D).

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_adam_s2.py
"""
import os
import sys

os.environ.setdefault("XDNA_LAZY_GRAPH", "1")
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
STEPS = 5
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def ulps(a, b):
    """|a - b| in bf16 spacings at the larger magnitude (run_lazy_adam.py)."""
    a, b = a.double(), b.double()
    m = torch.maximum(a.abs(), b.abs()).clamp_min(1e-38)
    return (a - b).abs() / torch.exp2(torch.floor(torch.log2(m)) - 7)


class Net(nn.Module):
    """c1: the stride-2 3x3 (eligible), sc: the 1x1 stride-2 shortcut (host
    Adam), the skip from relu(add) as in resnet blocks."""
    def __init__(self):
        super().__init__()
        self.c0 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
        self.c1 = nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False)
        self.c2 = nn.Conv2d(256, 256, 3, padding=1, bias=False)
        self.sc = nn.Conv2d(128, 256, 1, stride=2, bias=False)
        self.c3 = nn.Conv2d(256, 128, 3, padding=1, bias=False)
        self.bn0, self.bn1, self.bn2, self.bns = (nn.BatchNorm2d(c) for c in (128, 256, 256, 256))

    def forward(self, x):
        a = F.relu(self.bn0(self.c0(x)) + x)
        h = F.relu(self.bn1(self.c1(a)))
        return self.c3(F.relu(self.bn2(self.c2(h)) + self.bns(self.sc(a))))


torch.manual_seed(0)
net = Net().bfloat16().to("xdna")
x = torch.randn(8, 128, 16, 16).bfloat16().to("xdna")
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
params = dict(net.named_parameters())
worst = {}
snap = None
for step in range(STEPS):
    opt.zero_grad(set_to_none=True)
    net(x).float().square().mean().backward()
    opt.step()
    if snap is not None:
        # Convs before BN + ReLU: bf16 mask flips give 8-13 % with the graph
        # off too; a wrong layout gave ~100 %.
        ref = Net().float()
        ref.load_state_dict({k: v.float() for k, v in snap["state"].items()})
        ref(x.cpu().float()).square().mean().backward()
        for n, tol in (("c0.weight", 0.3), ("c1.weight", 0.3), ("c2.weight", 0.3), ("c3.weight", 0.05)):
            g, r = params[n].grad.detach().cpu().float(), dict(ref.named_parameters())[n].grad
            rel = ((g - r).norm() / r.norm()).item()
            check(f"{n} grad step {step} vs fp32", rel < tol, f"rel {rel:.4f}")
        for n, p in params.items():
            pc, mc, vc, sc = (t.clone() for t in snap["opt"][n])
            gc = p.grad.detach().cpu().clone()
            torch._fused_adam_([pc], [gc], [mc], [vc], [], [sc + 1], lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0.0,
                               eps=1e-8, amsgrad=False, maximize=False)
            s = opt.state[p]
            for tag, got, ref_t in (("param", p, pc), ("exp_avg", s["exp_avg"], mc), ("exp_avg_sq", s["exp_avg_sq"], vc)):
                g_, r_ = got.detach().cpu().double(), ref_t.double()
                atol = 2.0 ** -16 * r_.square().mean().sqrt().item()
                uu = ulps(g_, r_)
                bad = ((uu > 1) & ((g_ - r_).abs() > atol)).sum().item()
                w = worst.get((n, tag), 0)
                worst[(n, tag)] = w + bad
    snap = {"state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            "opt": {n: [t.detach().cpu().clone() for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"],
                                                             opt.state[p]["step"])] for n, p in params.items()}}
for (n, tag), bad in sorted(worst.items()):
    check(f"{n} {tag} vs torch fused", bad == 0, f"{bad} values off, steps 2-{STEPS}")

# Steady steps: c1's forward and FromDx2 read F and D, so its tensors stay
# unfilled; c3's dX of the loss gradient runs in the backward chain (a dense
# dX of an outside dY) and reads its D. The flat arena steps the 8 BatchNorm
# parameters on the NPU and the CPU BatchNorm reads them back: 8 fills per step.
for i in range(4):
    if i == 1:
        h0 = xdna_train.allocator_stats()["npu_adam_host_fills"]
        f0, d0 = (xdna_train.allocator_stats()[k] for k in ("npu_adam_f_reads", "npu_adam_d_reads"))
    opt.zero_grad(set_to_none=True)
    loss = net(x).float().square().mean()
    loss.backward()
    opt.step()
    loss.item()
st = xdna_train.allocator_stats()
fills, f_reads, d_reads = st["npu_adam_host_fills"] - h0, st["npu_adam_f_reads"] - f0, st["npu_adam_d_reads"] - d0
# Per step F: c0 1 + c1 2 + c2 2 + c3 1 output blocks; D: c1 1 input block x 4 phases + c2 2 + c3 2.
check("steady steps read F and D, host fills only the BatchNorms'", fills == 3 * 8 and f_reads == 3 * 6 and d_reads == 3 * 8,
      f"fills {fills} (8 BN parameters), F reads {f_reads}, D reads {d_reads} in 3 steps")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
