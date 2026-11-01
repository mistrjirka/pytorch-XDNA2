"""Retiring idle images preserves real training state and uploaded replay BOs."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if len(sys.argv) == 1:
    # The controller owns no NPU context. Run each execution mode serially.
    with tempfile.TemporaryDirectory() as folder:
        for graph in ("0", "1"):
            before = Path(folder) / f"graph{graph}-baseline.pt"
            after = Path(folder) / f"graph{graph}-retired.pt"
            environment = {**os.environ, "XDNA_LAZY_GRAPH": graph}
            subprocess.run([sys.executable, __file__, str(before), "0"], env=environment, check=True, timeout=120)
            subprocess.run([sys.executable, __file__, str(after), "1", str(before)], env=environment, check=True, timeout=120)
    print("PRODUCTION CONTEXT LEASES AND RELOAD-SAFE TRAINING OK", flush=True)
    sys.exit(0)

os.environ.setdefault("XDNA_NPU_MODE", "2")
os.environ.setdefault("XDNA_CONV3X3W_SYNC_BUILD", "1")
import torch
import torch.nn as nn
import xdna_train
from xdna_train.device import _C

torch.manual_seed(29)
net = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
                    nn.Conv2d(128, 128, 3, padding=1, bias=False)).to("xdna", torch.bfloat16)
x = torch.randn(2, 128, 8, 8).to("xdna", torch.bfloat16)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
losses, retired = [], 0
start = xdna_train.allocator_stats()
for step in range(6):
    optimizer.zero_grad(set_to_none=True)
    loss = net(x).float().square().mean()
    value = loss.item()  # same explicit forward boundary in both executions
    if sys.argv[2] == "1":
        retired += _C.retire_idle_program_contexts()
    loss.backward()
    optimizer.step()
    xdna_train.synchronize()
    losses.append(value)
    if sys.argv[2] == "1":
        retired += _C.retire_idle_program_contexts()
end = xdna_train.allocator_stats()
state = {name: tensor.detach().cpu() for name, tensor in net.state_dict().items()}
for index, parameter in enumerate(net.parameters()):
    for name, tensor in optimizer.state[parameter].items():
        if isinstance(tensor, torch.Tensor):
            state[f"optimizer.{index}.{name}"] = tensor.detach().cpu()
result = {"losses": losses, "state": state, "retired": retired,
          "replays": end["lazy_graph_chain_replays"] - start["lazy_graph_chain_replays"]}
torch.save(result, sys.argv[1])
if len(sys.argv) > 3:
    reference = torch.load(sys.argv[3], weights_only=True)
    assert reference["losses"] == losses, (reference["losses"], losses)
    for name, value in reference["state"].items():
        assert torch.equal(value, state[name]), name
    assert retired > 0, "no production context retired"
    if os.environ["XDNA_LAZY_GRAPH"] == "1":
        assert result["replays"] > 0, result
    print(f"graph{os.environ['XDNA_LAZY_GRAPH']}: exact loss/state, {retired} retired contexts, {result['replays']} replays", flush=True)
