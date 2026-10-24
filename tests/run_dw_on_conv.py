#!/usr/bin/env python3
"""Stage 10: conv3x3w weight gradients as the conv program's dW mode.

conv1 64->192 -> leaky -> conv2 192->64 -> leaky -> conv3 64->64 stride 2:
3 output chunks, 3 input chunks (a pass with a dropped chunk), a stride-2 dW
(phase input) and dY read from NPU rows; 7 dW-mode streams, conv1 and conv2
in two pieces.  Gradients must match the separate dW
program (XDNA_DW_ON_CONV=0, a child process: same bfp16 operands and fp32
sums), and the dW-mode passes must have run.

Run with the hardware Python: PYTHONPATH=<repo> python tests/run_dw_on_conv.py
"""
import os
import subprocess
import sys

os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
os.environ.setdefault("XDNA_CONV3X3W_FORCE", "1")
os.environ.setdefault("XDNA_CONV3X3W_MIN_MACS", "0")
os.environ.setdefault("XDNA_CONV3X3W_DW_MIN_MACS", "0")
os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_DW_ON_CONV", "1")
# 1-group pieces: conv1's 2 groups run as two pieces, the second one's
# operands moved by the instruction-stream address patch.
os.environ.setdefault("XDNA_DW_PIECE_GROUPS", "1")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import xdna_train  # noqa: E402

xdna_train.register_xdna_device()


def grads():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(64, 192, 3, padding=1, bias=False), nn.LeakyReLU(0.2),
                        nn.Conv2d(192, 64, 3, padding=1, bias=False), nn.LeakyReLU(0.2),
                        nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False)).bfloat16().to("xdna")
    x = torch.randn(8, 64, 16, 16).bfloat16().to("xdna")
    r = torch.randn(8, 64, 8, 8).bfloat16().to("xdna")
    n0 = xdna_train.allocator_stats()["dw_on_conv_runs"]
    (net(x) * r).sum().backward()
    out = {n: p.grad.cpu() for n, p in net.named_parameters()}
    return out, xdna_train.allocator_stats()["dw_on_conv_runs"] - n0


if len(sys.argv) > 1:  # child: the separate dW program
    torch.save(grads()[0], sys.argv[1])
    sys.exit(0)

ref_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"xdna_dw_on_conv_ref_{os.getpid()}.pt")
subprocess.run([sys.executable, __file__, ref_path], env=dict(os.environ, XDNA_DW_ON_CONV="0"),
               check=True)
ref = torch.load(ref_path)
os.unlink(ref_path)
got, runs = grads()
errs = {k: ((got[k].float() - ref[k].float()).norm() / ref[k].float().norm()).item() for k in got}
# Dispatches (input chunk pairs x output chunks x pieces): conv1 1 x 3 x 2,
# conv2 2 x 1 x 2 (16x16, 2 groups), conv3 (4 phase chunks, 1 group) 2 x 1 x 1.
ok = max(errs.values()) < 1e-3 and runs == 12
print(f"dW-mode dispatches {runs} (want 12), grad rel vs separate dW program "
      + " ".join(f"{k} {v:.2e}" for k, v in errs.items()), "OK" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
