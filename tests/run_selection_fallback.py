"""A compiler that cannot build a whole-step choice must not stop training."""
import json
import tempfile
from pathlib import Path

import torch
import xdna_train
from xdna_train import device
from xdna_tools.design_sources import program_source_identity

C = device._C
xdna_train.register_xdna_device()
repo = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as root:
    C.configure_program_compiler(root, program_source_identity(repo / "xdna_train/_designs"), ["/bin/false"])
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(128, 128, 3, padding=1, bias=False), torch.nn.ReLU(),
                                torch.nn.Conv2d(128, 128, 3, padding=1, bias=False)).to("xdna", torch.bfloat16)
    x = torch.ones(2, 128, 16, 16).to("xdna", torch.bfloat16)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    losses = []
    for _ in range(4):
        optimizer.zero_grad()
        loss = model(x).float().pow(2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
stats = C.program_selection_stats()
assert torch.tensor(losses).isfinite().all(), losses
assert losses[-1] < losses[0], losses
assert stats["failed_choices"] >= 1, "the failing compiler was never asked"
assert stats["selected"] == 0 and stats["weight_update"] == 0, stats
# No fixed programs exist (plan step 6): the chains of a structure without a
# chosen image run on the host, and training goes on.
print("WHOLE-STEP CHOICE FAILURE KEPT TRAINING", json.dumps(stats), flush=True)
