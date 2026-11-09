"""Exact division on the NPU: x / c equals CPU PyTorch's bf16 x / c.

usage: run_exact_division.py PROGRAM_ROOT IRON_PYTHON
A conv's output divided by constants whose reciprocal is not a bf16 value (a
Python 3, ImageNet's std as a [1, C, 1, 1] bf16 tensor, a 0-d count, (h -
0.5) / std as two stages), by a power of two, and +-inf and +-0 dividends
(the kernel's special path). Each runs as an x op c stage
whose prologue uses the divide mode (conv3x3w_kernel.cc divide,
exact_division.h). The oracle is torch's bf16 division on the CPU of the conv
output the NPU published: every value is bit-equal (NaN where torch has NaN),
except quotients below 2^-110 (the NPU flushes subnormal partial products:
TODO(number model)). A host fallback would be exact too, so the plan must
place every division on an NPU stage and the debug log must show no stage that
did not run.
"""
import os
from pathlib import Path
import sys

root, python = sys.argv[1:3]
os.environ["XDNA_LAZY_GRAPH_DEBUG"] = "1"
debug_log = Path(root).parent / "division_debug.log"
debug_log.parent.mkdir(parents=True, exist_ok=True)
os.dup2(os.open(debug_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), 2)
print("debug log (stderr)", debug_log, flush=True)

import torch
import torch.nn as nn
import xdna_train
from xdna_train import device
from xdna_tools.design_sources import program_source_identity

C = device._C
xdna_train.register_xdna_device()
repo = Path(__file__).resolve().parents[1]
C.configure_program_compiler(root, program_source_identity(repo / "xdna_train/_designs"),
                             [sys.executable, str(repo / "xdna_tools/_run_iron.py"), "--python", python,
                              str(repo / "xdna_train/_designs/program_streams.py")])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)

    def forward(self, x, std, count):
        h = self.c1(x)
        return h, {"/ 3": h / 3, "/ std": h / std, "/ count": h / count, "/ 4": h / 4,
                   "(h - 0.5) / std": (h - 0.5) / std,
                   # Dividends at the special path: +-inf (overflow) and +-0.
                   "h * 2^127 / 3": h * 2.0 ** 127 / 3, "h * 0 / -3": h * 0.0 / -3}


torch.manual_seed(0)
net = Net().to("xdna", torch.bfloat16)
x = torch.randn(4, 64, 16, 16)
x[1, 3, 5, 5] = float("inf")  # infinite and NaN conv outputs around it
x = x.to("xdna", torch.bfloat16)
std = (torch.rand(1, 64, 1, 1) * 0.3 + 0.1).to(torch.bfloat16)
count = torch.tensor(49152)
with torch.no_grad():
    for _ in range(2):  # the second step replays the cached plan
        with xdna_train.lazy_graph_capture() as nodes:
            h, outs = net(x, std.to("xdna"), count.to("xdna"))
            # Read every result inside the window: the capture holds only what flushes in it.
            hc, outs = h.cpu(), {name: q.cpu() for name, q in outs.items()}
placement = C.plan_step_graph(nodes)["placement"]
divisions = [w for _, op, w in placement if op.startswith("aten::div")]
print("divisions", divisions, flush=True)
failures = []
if len(divisions) != len(outs) or not all(w.endswith(" add") for w in divisions):
    failures.append(f"divisions not all NPU add stages: {divisions}")
wants = {"/ 3": hc / 3, "/ std": hc / std, "/ count": hc / count, "/ 4": hc / 4, "(h - 0.5) / std": (hc - 0.5) / std,
         "h * 2^127 / 3": hc * 2.0 ** 127 / 3, "h * 0 / -3": hc * 0.0 / -3}
for name, got in outs.items():
    want = wants[name]
    nan = torch.isnan(want)
    differ = (got.view(torch.int16) != want.view(torch.int16)) & ~(nan & torch.isnan(got))
    # Quotients the NPU flushes (subnormal partial products).
    differ &= ~(want.double().abs() < 2.0 ** -110)
    print(name, "differing", int(differ.sum()), "of", want.numel(), "NaN", int(nan.sum()),
          "inf", int(torch.isinf(want).sum()), "-0", int(((want == 0) & torch.signbit(want)).sum()), flush=True)
    if differ.any():
        where = differ.nonzero()[:4].tolist()
        failures.append(f"{name}: {[(i, float(got[tuple(i)]), float(want[tuple(i)])) for i in where]}")
stats = C.program_selection_stats()
print("program selection", stats, flush=True)
if not (stats["selected"] > 0 and stats["failed_choices"] == 0):
    failures.append(f"program selection {stats}")
skipped = [line for line in debug_log.read_text().splitlines() if "not run" in line]
if skipped:
    failures.append(f"skipped stages {skipped[:4]}")
print("ALL OK" if not failures else f"FAILED: {failures}", flush=True)
sys.exit(1 if failures else 0)
