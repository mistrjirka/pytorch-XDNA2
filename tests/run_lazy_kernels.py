#!/usr/bin/env python3
"""Plan step 4: convs of other kernel sizes in the chains.  A KxK conv of an
outside input with few channels (a 7x7 / 9x9 stem) is a 1x1 conv of its
im2col at the output grid (host rows, as any outside input).  A 4x4
stride-2 pad-1 conv reads its input's phase rows (a phase run) with the 4x4
tap table (conv3x3w --kernel 4); a stride-2 bias is a chunk of ones.  Checked as
tests/run_lazy_chain.py: the chains ran, and every result is as close to FP32
as the graph-off path.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_lazy_kernels.py
"""
import os
import subprocess
import sys
import tempfile

CHILD = os.environ.get("_KERN_CHILD")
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
act = lambda v: F.leaky_relu(v, 0.2)


class Resnet(nn.Module):
    """resnet18's stem: 7x7 stride 2 pad 3, BN, ReLU (its 3x3 s2 max pool
    is not a stage yet), then a 3x3 conv."""

    def __init__(self):
        super().__init__()
        self.stem, self.conv1, self.conv2 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), cv(64, 64), cv(64, 64)
        self.bn = nn.ModuleList(nn.BatchNorm2d(64) for _ in range(2))

    def forward(self, x):
        a = F.relu(self.bn[0](self.stem(x)))
        return self.conv2(F.relu(self.bn[1](self.conv1(a))))


class Style(nn.Module):
    """A style-transfer stem: 9x9 pad 4 with bias, BN, LeakyReLU, a 3x3 conv."""

    def __init__(self):
        super().__init__()
        self.stem, self.conv1 = nn.Conv2d(3, 64, 9, 1, 4), cv(64, 128)
        self.bn = nn.BatchNorm2d(64)

    def forward(self, x):
        return self.conv1(act(self.bn(self.stem(x))))


class Enc(nn.Module):
    """conv_autoencoder's encoder: 4x4 stride-2 pad-1 convs with bias (the
    first one of the image: an im2col stem), LeakyReLU, then a 3x3 head."""

    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Conv2d(3, 32, 4, 2, 1), nn.Conv2d(32, 64, 4, 2, 1), nn.Conv2d(64, 128, 4, 2, 1)
        self.head = cv(128, 128)

    def forward(self, x):
        return self.head(act(self.c3(act(self.c2(act(self.c1(x)))))))


class Auto(nn.Module):
    """benchmarks/model_zoo.py's conv_autoencoder: Enc's convs, then 4x4
    stride-2 transposed convs with bias, a sigmoid; linear activations
    (LeakyReLU slope 1, see FP32_TOL)."""

    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Conv2d(3, 32, 4, 2, 1), nn.Conv2d(32, 64, 4, 2, 1), nn.Conv2d(64, 128, 4, 2, 1)
        self.t1, self.t2 = nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.t3 = nn.ConvTranspose2d(32, 3, 4, 2, 1)

    def forward(self, x):
        lin = lambda v: F.leaky_relu(v, 1.0)
        e = lin(self.c3(lin(self.c2(lin(self.c1(x))))))
        return torch.sigmoid(self.t3(lin(self.t2(lin(self.t1(e))))))


class Wide(nn.Module):
    """resnet18's layer4 block at its 2x2 grid: 512 channels, so a dX with
    the skip reads 8 dY chunks + 2 identity chunks per 128-channel block, its
    input in parts (more than 8 chunks: shim BDs) with the act-backward
    epilogue."""

    def __init__(self):
        super().__init__()
        self.stem, self.c1, self.c2, self.head = cv(512, 512), cv(512, 512), cv(512, 512), cv(512, 512)
        self.bn = nn.ModuleList(nn.BatchNorm2d(512) for _ in range(3))

    def forward(self, x):
        s = F.relu(self.bn[0](self.stem(x)) + x)  # a block input is an add (BN with 2 readers: TODO)
        r = self.bn[2](self.c2(F.relu(self.bn[1](self.c1(s)))))
        return self.head(F.relu(r + s))


NETS = {"resnet": (Resnet, (8, 3, 32, 32)), "wide": (Wide, (32, 512, 2, 2)), "style": (Style, (8, 3, 16, 16)), "enc": (Enc, (8, 3, 64, 64)),
        "auto": (Auto, (8, 3, 64, 64))}
# The output's tolerance over graph off: graph off runs the 4x4 convs on the
# CPU (bf16 only), the chain on the NPU (bfp16 inputs, ~1 % per conv), so
# enc's output is checked with more room, and each of its convs against FP32
# from its own chain input (stage_check).
Y_TOL = {"resnet": 0.005, "wide": 0.005, "style": 0.005, "enc": 0.015}
# Graph off runs auto all on the CPU (no per-op NPU 4x4 / transposed conv),
# so its results are checked against FP32 alone: with linear activations
# every one within 3 % (the chain ~1 %: bfp16 inputs; a wrong tap, phase or
# kernel index gives ~100 %).  With LeakyReLU 0.2 the mask flips under that
# rounding add up over the layers (c1.weight 8 % vs graph off 3 %).
FP32_TOL = {"auto": 0.03}


def stage_check(name):
    """Every conv of enc against FP32 from its own (chain) input."""
    torch.manual_seed(0)
    net = NETS[name][0]().bfloat16()
    x = torch.randn(*NETS[name][1]).bfloat16()
    nd, xd = net.to("xdna"), x.to("xdna")
    convs = [nd.c1, nd.c2, nd.c3]
    for step in range(STEPS):
        e = [xd]
        for m in convs:
            e.append(act(m(e[-1])))
        e[-1].float().square().mean().item()
    for i, m in enumerate(convs):
        ref = act(F.conv2d(e[i].cpu().float(), m.weight.cpu().float(), m.bias.cpu().float(), 2, 1))
        err = rel(e[i + 1].cpu(), ref)
        check(f"{name}: c{i + 1} vs fp32 from its own input", err < 0.02, f"{100 * err:.2f}%")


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
    torch.save(train(os.environ["_KERN_NET"]), CHILD)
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
# resnet: stem + BN + ReLU + conv1 + BN + ReLU + conv2 (7); backward: the
# last conv's act and BN (2) up to the stem (its dW per op), 4 stages.
# style: stem + BN + act + conv1 (4); backward: the act's stage + BN (2).
# enc: 32x32 c1 (im2col) + act (2), 16x16 c2 (phase run) + act (2), 8x8 c3 +
# act + head (3); its backward per op (TODO: the 4x4 dX).
# wide: stem + BN + add + act, c1 + BN + act, c2 + BN + add + act, head
# (12); backward: head's act, BN2, c2's dX (8 dY chunks + 2 skip chunks per
# block, in parts), BN1, c1's dX, the stem's act + BN (6).
# auto: Enc's 3 (6), 16x16 t1 + act (2), 32x32 t2 + act (2), 64x64 t3 (1);
# backward: t3, t2, t1 (FromDxT: the split, the _f4 conv), c3, c2 (FromDx2),
# each a dX with the act backward, 5.
MIN = {"resnet": (1, 1, 9), "wide": (1, 1, 18), "style": (1, 1, 5), "enc": (3, 0, 7), "auto": (6, 5, 16)}
for name in NETS:
    # The reference first: while this process holds NPU contexts, a second
    # process may not get its own.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "off.pt")
        child = subprocess.run([sys.executable, __file__], env=dict(os.environ, _KERN_CHILD=path, _KERN_NET=name),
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
        ok = e <= FP32_TOL[name] if name in FP32_TOL else e <= 1.25 * e_ref + (Y_TOL[name] if k == "y" else 0.02)
        check(f"{name}: {k} vs fp32", ok, f"chain {100 * e:.2f}% graph off {100 * e_ref:.2f}%")
stage_check("enc")
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
