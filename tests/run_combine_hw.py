"""Products and differences on the combine engine (conv3x3w combine): lab04's mask blend.

usage: run_combine_hw.py PROGRAM_ROOT IRON_PYTHON
A 1x1 head conv exports tanh(o[:, :3]) and sigmoid(o[:, 3:4]) (planner
"unary" stages); their product broadcasts the 1-channel mask into the 3
channels, and t * t multiplies two equal-shape tensors. Both run as "add"
stages with a combine operation in the head's forward submission. Two
differences (t - blend, blend - target with an outside target) negate their
second operand's prologue. The blend's clamp is a unary export of
the combine stage. Operations with a constant ((t + 1) / 2, 1 - m,
t * std + mean with per-channel std and mean) are x's prologue times ones. The oracle
is torch's bf16 mul on the CPU applied to the t and m the NPU published: one
rounding of the exact product, so every value must be bit-equal. A host
fallback is exact too, so the executor's debug log must show no stage that
did not run.
"""
import os
from pathlib import Path
import sys

root, python = sys.argv[1:3]
os.environ["XDNA_LAZY_GRAPH_DEBUG"] = "1"
debug_log = Path(root).parent / "combine_debug.log"
debug_log.parent.mkdir(parents=True, exist_ok=True)
os.dup2(os.open(debug_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), 2)
print("debug log (stderr)", debug_log, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train import device
from xdna_tools.design_sources import program_source_identity

C = device._C
xdna_train.register_xdna_device()
repo = Path(__file__).resolve().parents[1]
C.configure_program_compiler(root, program_source_identity(repo / "xdna_train/_designs"),
                             [sys.executable, str(repo / "xdna_tools/_run_iron.py"), "--python", python,
                              str(repo / "xdna_train/_designs/program_streams.py")])
C.set_program_selection(True)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(64)
        self.out = nn.Conv2d(64, 4, 1)
        self.c2 = nn.Conv2d(64, 64, 3, padding=1)  # 64-channel operands: every prologue block

    def forward(self, x):
        o = self.out(F.leaky_relu(self.n1(self.c1(x)), 0.2))
        t, m = torch.tanh(o[:, :3]), torch.sigmoid(o[:, 3:4])
        blend = m * t
        # lab04's scalar pieces: (t + 1) / 2, 1 - m, t * std + mean (per channel).
        image = (t + 1) / 2
        keep = 1 - m
        shown = t * std + mean
        w = self.c2(x)
        half = w * 0.5
        # lab04's clamp of its blended output: a unary export of the combine stage.
        return t, m, blend.clamp(-1, 1), t * t, t - blend, blend - target, image, keep, shown, w, half, w - half


torch.manual_seed(0)
net = Head().to("xdna", torch.bfloat16)
opt = torch.optim.Adam(net.parameters(), 1e-3)
x = torch.randn(2, 64, 16, 16).bfloat16().to("xdna")
target = (torch.rand(2, 3, 16, 16) * 2 - 1).bfloat16().to("xdna")  # an outside operand
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).bfloat16().to("xdna")
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).bfloat16().to("xdna")
for step in range(4):
    opt.zero_grad()
    t, m, blend, square, rest, error, image, keep, shown, w, half, other = net(x)
    loss = (blend.float().mean() + square.float().mean() + rest.float().mean() + error.abs().float().mean()
            + image.float().mean() + keep.float().mean() + shown.float().mean() + half.float().mean()
            + other.float().mean())
    loss.backward()
    opt.step()
    print("step", step, "loss", loss.item(), flush=True)
# Bit-equal results also come from the host, so the plan must place all 11
# forward elementwise ops (2 products, 3 differences, 6 with a constant) on
# NPU add stages.
with xdna_train.lazy_graph_capture() as nodes:
    opt.zero_grad()
    t, m, blend, square, rest, error, image, keep, shown, w, half, other = net(x)
    loss = (blend.float().mean() + square.float().mean() + rest.float().mean() + error.abs().float().mean()
            + image.float().mean() + keep.float().mean() + shown.float().mean() + half.float().mean()
            + other.float().mean())
    loss.backward()
    opt.step()
    loss.item()
clamps = [w for _, op, w in C.plan_step_graph(nodes)["placement"] if op == "aten::clamp.out"]
assert clamps and all(w.endswith(" unary") for w in clamps), clamps
plan = C.plan_step_graph(nodes)
print([(op, w) for _, op, w in plan["placement"] if op.split(".")[0] in ("aten::mul", "aten::sub", "aten::div", "aten::add", "aten::rsub")], flush=True)
placed = [w for _, op, w in plan["placement"]
          if op.split(".")[0] in ("aten::mul", "aten::sub", "aten::div", "aten::add") and w.endswith(" add")]
print("elementwise NPU stages", len(placed), flush=True)
assert len(placed) >= 11, placed
tc, mc = t.cpu(), m.cpu()
bc = mc * tc  # blend below is the clamped blend; t - blend etc. use the product
checks = {"clamped blend": (blend.cpu(), bc.clamp(-1, 1)), "square": (square.cpu(), tc * tc), "difference": (rest.cpu(), tc - bc),
          "error": (error.cpu(), bc - target.cpu()), "image": (image.cpu(), (tc + 1) / 2),
          "keep": (keep.cpu(), 1 - mc), "shown": (shown.cpu(), tc * std.cpu() + mean.cpu()),
          "half": (half.cpu(), w.cpu() * 0.5), "wide difference": (other.cpu(), w.cpu() - w.cpu() * 0.5)}
mismatches = {name: int((got.view(torch.int16) != want.view(torch.int16)).sum()) for name, (got, want) in checks.items()}
stats = C.program_selection_stats()
print("mismatches", mismatches, stats, flush=True)
assert stats["selected"] > 0 and stats["failed_choices"] == 0, stats
assert not any(mismatches.values()), mismatches
skipped = [line for line in debug_log.read_text().splitlines() if "not run" in line]
assert not skipped, skipped
print("COMBINE PRODUCTS EXACT", flush=True)
