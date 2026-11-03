#!/usr/bin/env python3
"""Plan step 4: nearest 2x upsample and channel cat in the chains.  Forward:
a conv reading a cat and / or upsample (lazy segments) runs in its chain, one
source per part with that part's prologue, an upsampled part first written
as full-grid rows by a merge run.  Backward: a dX read as channel slices
(the cat's backward) is a Dx stage, its rows the conv's result; an
upsample's backward read as slices an Up stage (split + identity sum); an
activation backward reads its block of those (FromSlice), or is an
upsample's backward of a dX (FromUp: the split of the Dx rows, the identity
sum with the epilogue), or an add of a slice and another gradient (one more
identity source: FromDx2 of a stride-2 conv, FromOutside).  Two nets:
"unet" (upsample then cat, its skip also pooled; a second cat without
upsample), "style" (cat then upsample, style_net's decoder and skips).  Checked as tests/run_lazy_chain.py:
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
os.environ.setdefault("XDNA_NPU_MODE", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C  # noqa: E402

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
    """style_net's skips: encoder e1 (stride-2 conv after it) and e2 feed the
    decoder's cats, so each one's gradient is an add of a slice of the
    decoder's cat gradient and an encoder conv's dX."""

    def __init__(self):
        super().__init__()
        self.c1, self.c2 = cv(128, 64), nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False)
        self.c3, self.c4, self.c5, self.head = cv(128, 128), cv(256, 128), cv(192, 64), cv(64, 128)
        self.bn = nn.ModuleList(nn.BatchNorm2d(c) for c in (64, 128, 128, 128, 64))

    def forward(self, x):
        e1 = act(self.bn[0](self.c1(x)))
        e2 = act(self.bn[1](self.c2(e1)))
        a = act(self.bn[2](self.c3(e2)))
        u = act(self.bn[3](self.c4(up(torch.cat([a, e2], 1)))))
        return self.head(act(self.bn[4](self.c5(torch.cat([u, e1], 1)))))


class SkipCat(nn.Module):
    """h feeds a cat, then a residual block (conv + skip), so its gradient is
    (dX + the skip's gradient) + a cat slice of a dX, the cat's arriving last
    (style_net's decoder): the residual sum is a sum stage, h's act backward
    an identity sum of its rows and the slice in the same submission (plan
    B2), not an identity of the host's sum in another one."""

    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.c3, self.c4, self.c5 = cv(128, 128), cv(128, 128), cv(128, 128), cv(256, 128), cv(128, 128)
        self.head = cv(128, 128)
        self.bn = nn.ModuleList(nn.BatchNorm2d(128) for _ in range(5))

    def forward(self, x):
        h = act(self.bn[0](self.c1(x)))
        e = act(self.bn[4](self.c5(x)))
        u = act(self.bn[3](self.c4(torch.cat([h, e], 1))))
        r = act(self.bn[2](self.c3(act(self.bn[1](self.c2(h))))) + h)
        return self.head(r + u)


NETS = {"unet": (Unet, (8, 128, 16, 16)), "style": (Style, (8, 128, 16, 16)), "skipcat": (SkipCat, (8, 128, 16, 16))}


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
# submission, 3), conv4 (cat) + head (4); backward: 16x16 conv4's act,
# conv4's dX (Dx: read as two slices), conv3's act (FromSlice), conv3's dX
# (Dx), 8x8 conv2's act (FromUp of the Dx rows), 16x16 conv1's (pool + cat
# slice), 10 stages.  style: 16x16 c1 (3), 8x8 c2 (stride 2) + c3 (6), 16x16
# c4 (upsampled cat, 3), c5 (cat) + head (4); backward: 16x16 the head
# conv's act, bn4, c5's dX (Dx), u's act (FromSlice), bn3 (5), 8x8 the
# upsample backward (Up), a's act (FromSlice), bn2 (3), e2's act (an add of
# the Up slice and c3's dX: FromOutside, 2), 16x16 e1's act (an add of the Dx
# slice and c2's stride-2 dX: FromDx2, 2).
# skipcat: 16x16 forward (c1..c4, 1 submission); backward one submission.
MIN = {"unet": (4, 3, 25), "style": (4, 4, 28), "skipcat": (1, 1, 10)}
# Run ALL reference children before the parent acquires any hardware context.
# Loading another model does not release the parent's cached contexts.
references = {}
for name in NETS:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "off.pt")
        child = subprocess.run([sys.executable, __file__], env=dict(os.environ, _UPCAT_CHILD=path, _UPCAT_NET=name),
                               capture_output=True, text=True)
        if child.returncode != 0:
            print(child.stdout[-3000:], child.stderr[-3000:], sep="\n")
            sys.exit(1)
        references[name] = torch.load(path)
for name in NETS:
    ref = references.pop(name)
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
# The plan of skipcat's step: h's act backward is one skip stage whose
# gradient terms include the cat slice (read from the Dx stage's rows).
# Captured in NPU mode 0: running chains would reorder the recorded nodes.
xdna_train.set_npu_mode(0)
torch.manual_seed(0)
net, x = SkipCat().to("xdna", torch.bfloat16), torch.randn(8, 128, 16, 16).to("xdna", torch.bfloat16)
for _ in range(2):
    net(x).float().square().mean().backward()
with xdna_train.lazy_graph_capture() as nodes:
    net(x).float().square().mean().backward()
    next(net.parameters()).grad.cpu()
plan = _C.plan_step_graph(nodes)
xdna_train.set_npu_mode(2)
forms = [(s["grad"], s.get("terms"), s.get("extras", 0)) for s in plan["stages"] if s["kind"] == "epi"]
check("skipcat: sum stage + cat slice as one identity sum", ("out", "rows+rows", 2) in forms, str(forms))
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
