#!/usr/bin/env python3
"""Three same-process ResNet18 prefix replicas; use the serial NPU supervisor."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('XDNA_LAZY_GRAPH', '1')

import torch
from torch import nn
from torchvision.models import resnet18


def fixture():
    torch.manual_seed(0)
    m = resnet18(num_classes=100)
    head = nn.Linear(m.layer1[0].conv2.out_channels, m.fc.out_features)
    with torch.no_grad():
        head.weight.copy_(m.fc.weight[:, :head.in_features])
        head.bias.copy_(m.fc.bias)
    model = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1[0], m.avgpool, nn.Flatten(), head)
    generator = torch.Generator().manual_seed(0)
    return model, torch.randn(32, 3, 64, 64, generator=generator), torch.randint(0, 100, (32,), generator=generator)


def steps(out, model, x, y, device, dtype, replica, synchronize, trace_state=None):
    model = copy.deepcopy(model).to(device, dtype)
    x, y = x.to(device, dtype), y.to(device)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for step in range(1, 5):
        print(f'DET begin {replica} {step}', flush=True)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x).float()
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        grads = None if trace_state is not None else {k: v.grad.detach().clone() for k, v in model.named_parameters()}
        optimizer.step()
        value = loss.item()
        synchronize()
        elapsed = time.perf_counter() - t0
        if trace_state is None:
            torch.save(dict(logits=logits.detach(), gradients=grads, loss=loss.detach(),
                            optimizer={k: {role: t.detach().clone() for role, t in optimizer.state[v].items()}
                                       for k, v in model.named_parameters()}), out / f'{replica}-{step}.pt')
        else:
            for name, p in model.named_parameters():
                state = optimizer.state[p]
                trace_state(name, [p, state['exp_avg'], state['exp_avg_sq']])
        print(f'DET end {replica} {step} loss={value:.9g} seconds={elapsed:.6f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpu-references', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model, x, y = fixture()
    if args.cpu_references:
        torch.save(dict(parameters=model.state_dict(), x=x, y=y), out / 'inputs.pt')
        for name, dtype in [('bf16', torch.bfloat16), ('fp32', torch.float32)]:
            steps(out, model, x, y, 'cpu', dtype, name, lambda: None)
        return

    # A single saved source of truth for CPU and all three hardware replicas.
    inputs = torch.load(out / 'inputs.pt', weights_only=True)
    model.load_state_dict(inputs['parameters'], strict=True)
    x, y = inputs['x'], inputs['y']
    import xdna_train
    from xdna_tools.design_sources import program_source_identity
    design = program_source_identity(Path(__file__).resolve().parents[1] / 'xdna_train/_designs')
    if design != '5a74d3e25dacdfcf':
        raise RuntimeError(f'expected build-C design, found {design}')
    os.environ['XDNA_DETERMINISM_FIXTURE_PAYLOAD'] = str(out / 'hardware-payload.bin')
    xdna_train.register_xdna_device()
    from xdna_train.device import _C
    xdna_train.set_npu_mode(2)
    (out / 'identity.json').write_text(json.dumps(dict(native=_C.__name__, design=design, cpu_threads=torch.get_num_threads())) + '\n')
    for replica in range(1, 4):
        steps(out, model, x, y, 'xdna', torch.bfloat16, replica, xdna_train.synchronize, _C.trace_determinism_state)


if __name__ == '__main__':
    main()
