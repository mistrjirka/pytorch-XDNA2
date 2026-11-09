"""lab04's output head on the NPU: tanh and sigmoid of channel slices of one
conv as tagged exports of that conv's stream (planner "unary" stages), and
their backwards as tagged exports reading the saved outputs (planner
"activation_backward" stages with a unary mask).

usage: run_unary_head_hw.py PROGRAM_ROOT IRON_PYTHON [KERNEL]
KERNEL is the output conv's size: 1 (default, lab04's head, pad 0) or 3 (pad 1).
The oracle is torch on the CPU, applied to the conv output the same stream
publishes (its Copy export): the export arithmetic is checked without the
bfp16 weight rounding of the conv itself. The backward oracle is torch's
tanh_backward / sigmoid_backward on the CPU, applied to the gradient and saved
output the NPU stage read (tensor hooks). The gradient enters the stage through
the identity matmul, whose A operand is bfp16: the oracle rounds it the same way
(`identity_input`). All at most 1 bf16 ULP.
"""
import os
from pathlib import Path
import sys

# The executor reports a stage it does not run ("not run") only in its debug
# log, and a host fallback would still give exact numerics: keep the log
# (stderr, read before torch loads the backend) and require no such line.
root, python = sys.argv[1:3]
os.environ["XDNA_LAZY_GRAPH_DEBUG"] = "1"
debug_log = Path(root).parent / "unary_head_debug.log"
debug_log.parent.mkdir(parents=True, exist_ok=True)
os.dup2(os.open(debug_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), 2)
print("debug log (stderr)", debug_log, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train import device
from xdna_tools.design_sources import program_source_identity

kernel = int(sys.argv[3]) if len(sys.argv) > 3 else 1
assert kernel in (1, 3), kernel
C = device._C
xdna_train.register_xdna_device()
repo = Path(__file__).resolve().parents[1]
C.configure_program_compiler(root, program_source_identity(repo / "xdna_train/_designs"),
                             [sys.executable, str(repo / "xdna_tools/_run_iron.py"), "--python", python,
                              str(repo / "xdna_train/_designs/program_streams.py")])


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(64)
        self.out = nn.Conv2d(64, 4, kernel, padding=kernel // 2)

    def forward(self, x):
        o = self.out(F.leaky_relu(self.n1(self.c1(x)), 0.2))
        return o, torch.tanh(o[:, :3]), torch.sigmoid(o[:, 3:4])


def ordered(bits):
    v = bits.to(torch.int32) & 0xffff
    return torch.where(v & 0x8000 != 0, 0x8000 - (v & 0x7fff), 0x8000 + v)


def identity_input(x):
    """The identity pass's bfp16 A operand: per pixel, blocks of 8 channels
    share the block maximum's exponent with 7 bits below its leading bit,
    rounded to nearest even onto a two's-complement mantissa (-128..127): only
    a value rounding above +127 takes the next exponent (measured: the chip
    does not clamp to 127, and -127.5 stays as -128). Only the last step is
    compared: step 0 learns shapes and runs the backwards on the host, without
    this rounding. TODO: step 4's two-input elementwise engine reads the
    gradient raw; then drop this rounding from the oracle."""
    n, c, h, w = x.shape
    p = torch.zeros(n, (c + 7) // 8 * 8, h, w, dtype=torch.float64)
    p[:, :c] = x.double()
    p = p.view(n, -1, 8, h, w)
    top = p.abs().amax(dim=2, keepdim=True)
    e = torch.frexp(top).exponent - 7
    e = e + (torch.round(torch.ldexp(p, -e)) > 127).any(dim=2, keepdim=True).to(e.dtype)
    lsb = torch.ldexp(torch.ones_like(top), e)
    return (torch.round(p / lsb) * lsb).view(n, -1, h, w)[:, :c].bfloat16()


torch.manual_seed(0)
net = Head().to("xdna", torch.bfloat16)
opt = torch.optim.Adam(net.parameters(), 1e-3)
x = torch.randn(2, 64, 16, 16).bfloat16().to("xdna")
grads = {}


def keep(name):
    def hook(gradient):
        grads[name] = gradient
    return hook


for step in range(4):
    opt.zero_grad()
    o, t, s = net(x)
    # Incoming gradients of tanh / sigmoid, and their results (the gradients
    # of the slices of o they read).
    t.register_hook(keep("t"))
    s.register_hook(keep("s"))
    o.register_hook(keep("o"))
    loss = ((t.float() + 1) / 2).square().mean() + s.float().mean()
    loss.backward()
    opt.step()
    print("step", step, "loss", loss.item(), flush=True)
oc = o.cpu()
worst = {}
go = grads["o"].cpu()
tc, sc = t.cpu(), s.cpu()
for name, got, want in (("tanh", tc, torch.tanh(oc[:, :3])), ("sigmoid", sc, torch.sigmoid(oc[:, 3:4])),
                        ("tanh_backward", go[:, :3], torch.ops.aten.tanh_backward(identity_input(grads["t"].cpu()), tc)),
                        ("sigmoid_backward", go[:, 3:4], torch.ops.aten.sigmoid_backward(identity_input(grads["s"].cpu()), sc))):
    distance = (ordered(got.view(torch.int16)) - ordered(want.view(torch.int16))).abs()
    worst[name] = int(distance.max())
stats = C.program_selection_stats()
print("kernel", kernel, "max ulp", worst, stats, flush=True)
assert stats["selected"] > 0 and stats["failed_choices"] == 0, stats
assert all(v <= 1 for v in worst.values()), worst
skipped = [line for line in debug_log.read_text().splitlines() if "not run" in line]
assert not skipped, skipped
print("UNARY HEAD OK", flush=True)
