#!/usr/bin/env python3
"""Plan step 4: nearest 2x upsample and channel cat in the chains.  Forward:
a conv reading a cat and / or upsample (lazy segments) runs in its chain, one
source per part with that part's prologue, an upsampled part first written
as full-grid rows by a merge run.  Backward: an activation backward whose
gradient is an upsample's backward of a conv's dX (FromUp: that dX block,
the split, the identity sum with the epilogue) or a channel slice of a dX
(the cat's backward, FromDx from that block).  Two nets: "unet" (upsample
then cat, its skip also pooled; a second cat without upsample), "style"
(cat then upsample, style_net's decoder).  Checked as tests/run_lazy_chain.py:
the chains ran, and every result is as close to FP32 as the graph-off path.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_upsample_cat.py
"""
import os
import subprocess
import sys
import tempfile

CHILD = os.environ.get("_UPCAT_CHILD")
os.environ["XDNA_LAZY_GRAPH"] = "0" if CHILD else "1"
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
STEPS = 3
cv = lambda a, b: nn.Conv2d(a, b, 3, padding=1, bias=False)
up = lambda v: F.interpolate(v, scale_factor=2.0, mode="nearest")
act = lambda v: F.leaky_relu(v, 0.2)


class Unet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem, self.conv1, self.conv2 = cv(128, 64), cv(64, 64), cv(64, 128)
        self.conv3, self.conv4, self.head = cv(192, 64), cv(128, 64), cv(64, 128)
        self.bn = nn.ModuleList(nn.BatchNorm2d(c) for c in (64, 128, 64, 64))

    def forward(self, x):
        s = self.stem(x)
        a = act(self.bn[0](self.conv1(s)))
        d = act(self.bn[1](self.conv2(F.max_pool2d(a, 2))))
        u = act(self.bn[2](self.conv3(torch.cat([up(d), a], 1))))
        return self.head(act(self.bn[3](self.conv4(torch.cat([u, s], 1)))))


class Style(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem, self.conv1, self.conv2, self.head = cv(128, 128), cv(128, 128), cv(256, 128), cv(128, 128)
        self.bn = nn.ModuleList(nn.BatchNorm2d(128) for _ in range(2))

    def forward(self, x):
        s = self.stem(x)
        a = act(self.bn[0](self.conv1(s)))
        return self.head(act(self.bn[1](self.conv2(up(torch.cat([a, s], 1))))))


NETS = {"unet": (Unet, (8, 128, 16, 16)), "style": (Style, (8, 128, 8, 8))}


def train(name, dev="xdna", dtype=torch.bfloat16):
    torch.manual_seed(0)
    cls, shape = NETS[name]
    net = cls().bfloat16()
    for m in net.modules():  # away from the init (gamma 1, beta 0)
        if isinstance(m, nn.BatchNorm2d):
            m.weight.data = (torch.randn(m.num_features) * 0.3 + 1).bfloat16()
            m.bias.data = (torch.randn(m.num_features) * 0.3).bfloat16()
    x = torch.randn(*shape).bfloat16()
    net, x = net.to(dev, dtype), x.to(dev, dtype)
    opt = torch.optim.Adam(net.parameters(), lr=0.0)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        y = net(x)
        loss = y.float().square().mean()
        loss.backward()
        out = {"y": y.detach().cpu().float()}
        out.update({n: p.grad.cpu().float() for n, p in net.named_parameters()})
        opt.step()
        loss.item()
    return out


if CHILD:
    torch.save(train(os.environ["_UPCAT_NET"]), CHILD)
    sys.exit(0)

failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).square().mean() / b.square().mean().clamp_min(1e-30)).sqrt().item()


# Per steady step (steps 2, 3): forward chains, backward chains, stages.
# unet: 16x16 stem / conv1 (4 stages), pool + 8x8 conv2 (4), 16x16 conv3
# (cat with an upsample: after the per-op upsample and cat, its own
# submission, 3), conv4 (cat) + head (4); backward: 16x16 conv4's act
# (FromDx of a slice) and conv3's, 8x8 conv2's act (FromUp), 16x16 conv1's
# (pool + cat slice), 8 stages.  style: 8x8 stem / conv1 (4), 16x16 conv2
# (upsampled cat) + head (4); backward: 16x16 conv2's act, 8x8 conv1's act
# (FromUp of a slice), 4 stages.
MIN = {"unet": (4, 3, 23), "style": (2, 2, 12)}
for name in NETS:
    # The reference first: while this process holds NPU contexts, a second
    # process may not get its own.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "off.pt")
        child = subprocess.run([sys.executable, __file__], env=dict(os.environ, _UPCAT_CHILD=path, _UPCAT_NET=name),
                               capture_output=True, text=True)
        if child.returncode != 0:
            print(child.stdout[-3000:], child.stderr[-3000:], sep="\n")
            sys.exit(1)
        ref = torch.load(path)
    fp32 = train(name, "cpu", torch.float32)
    s0 = xdna_train.allocator_stats()
    got = train(name)
    s1 = xdna_train.allocator_stats()
    d = {k: s1[k] - s0[k] for k in ("lazy_graph_chains", "lazy_graph_backward_chains", "lazy_graph_chain_stages")}
    fwd, bwd, stages = d["lazy_graph_chains"] - d["lazy_graph_backward_chains"], d["lazy_graph_backward_chains"], d[
        "lazy_graph_chain_stages"]
    f_min, b_min, s_min = MIN[name]
    # Step 1 records ops while it learns their shapes: partial chains may run.
    check(f"{name}: chains ran", fwd >= f_min * (STEPS - 1) and bwd >= b_min * (STEPS - 1) and stages >= s_min * (STEPS - 1),
          f"{fwd} forward, {bwd} backward, {stages} stages")
    for k in ref:
        if fp32[k].abs().max() < 1e-6:
            continue
        e, e_ref = rel(got[k], fp32[k]), rel(ref[k], fp32[k])
        check(f"{name}: {k} vs fp32", e <= 1.25 * e_ref + (0.005 if k == "y" else 0.02),
              f"chain {100 * e:.2f}% graph off {100 * e_ref:.2f}%")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
