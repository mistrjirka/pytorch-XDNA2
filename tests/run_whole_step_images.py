"""Choose programs from declared whole-step schedules, with no emitted stream as a seed."""
import json
from pathlib import Path
import sys

import torch
import xdna_train
from xdna_train import device

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import model_zoo

C = device._C
NAMES = ["resnet18", "vgg11_128", "unet", "conv_autoencoder", "style_net"]


def record(path):
    xdna_train.register_xdna_device()
    results = {}
    for name in NAMES:
        torch.manual_seed(0)
        model, batch, loss_fn = model_zoo.MODELS[name]()
        model = model.to("xdna", torch.bfloat16)
        optimizer = torch.optim.Adam(model.parameters(), 1e-3)
        x, y = batch(torch.Generator().manual_seed(0))
        x = x.to("xdna", torch.bfloat16) if x.is_floating_point() else x.to("xdna")
        y = y.to("xdna", torch.bfloat16) if y.is_floating_point() else y.to("xdna")
        flushes = []
        for step in range(4):
            C.record_program_streams(step >= 2)
            optimizer.zero_grad()
            loss = loss_fn(model(x).float(), y.float() if y.is_floating_point() else y)
            loss.backward()
            optimizer.step()
            loss.item()
            C.record_program_streams(False)
            flushes.append(C.take_program_schedules())
        results[name] = flushes[-1]
        print(name, [len(f) for f in flushes[-1]], flush=True)
    Path(path).write_text(json.dumps(results))


def choose(path, root, python):
    from xdna_tools.design_sources import program_source_identity

    xdna_train.register_xdna_device()  # publishes the catalogue the requirements are checked against
    repo = Path(__file__).resolve().parents[1]
    source = program_source_identity(repo / "xdna_train/_designs")
    C.configure_program_compiler(str(root), source, [sys.executable, str(repo / "xdna_tools/_run_iron.py"), "--python", python,
                                                     str(repo / "xdna_train/_designs/program_streams.py")])
    schedules = json.loads(Path(path).read_text())
    for name, flushes in schedules.items():
        kernels = [{"profile": k["profile"], "capabilities": k["capabilities"]} for flush in flushes for k in flush]
        assert kernels, name
        plan = C.compile_program_images(kernels)
        print(name, "kernels", len(kernels), "status", plan["status"], "images", plan["images"], "boundaries", plan["boundaries"], flush=True)
        assert plan["status"] == "ready", (name, plan)
    print("DECLARED WHOLE-STEP SCHEDULE -> REAL PROGRAM CHOICE OK", flush=True)


if sys.argv[1] == "record":
    record(sys.argv[2])
else:
    choose(*sys.argv[2:5])
