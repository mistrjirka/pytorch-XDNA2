"""Training on whole-step selected programs must keep the exact numerics."""
import json
from pathlib import Path
import sys

import torch
import xdna_train
from xdna_train import device
from xdna_tools.design_sources import program_source_identity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import model_zoo

baseline, root, python, name = sys.argv[1:5]
expected = json.loads(Path(baseline).read_text())[name]["losses"]
C = device._C
xdna_train.register_xdna_device()
repo = Path(__file__).resolve().parents[1]
C.configure_program_compiler(root, program_source_identity(repo / "xdna_train/_designs"),
                             [sys.executable, str(repo / "xdna_tools/_run_iron.py"), "--python", python,
                              str(repo / "xdna_train/_designs/program_streams.py")])
C.set_program_selection(True)
torch.manual_seed(0)
model, batch, loss_fn = model_zoo.MODELS[name]()
model = model.to("xdna", torch.bfloat16)
optimizer = torch.optim.Adam(model.parameters(), 1e-3)
x, y = batch(torch.Generator().manual_seed(0))
x = x.to("xdna", torch.bfloat16) if x.is_floating_point() else x.to("xdna")
y = y.to("xdna", torch.bfloat16) if y.is_floating_point() else y.to("xdna")
losses = []
for step in range(4):
    optimizer.zero_grad()
    loss = loss_fn(model(x).float(), y.float() if y.is_floating_point() else y)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
stats = C.program_selection_stats()
print(name, "losses", losses, "expected", expected, stats, flush=True)
assert stats["selected"] > 0, "no submission ran on a selected program"
assert stats["weight_update"] > 0, "no dW or optimizer stream ran on a selected program"
assert losses == expected, "selected programs changed the numerics"
print("SELECTED PROGRAMS EXACT", flush=True)
