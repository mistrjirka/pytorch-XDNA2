#!/usr/bin/env python3
"""Reduce exported unary rows without materializing their full tensors on host."""
import argparse
import json
import os
from pathlib import Path

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ.setdefault('XDNA_PROFILE_MAPPED_CPU', '1')

import torch
import torch.nn as nn
import xdna_train
from xdna_train.device import _C

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capture-only', type=Path)
args = parser.parse_args()
xdna_train.set_npu_mode(0 if args.capture_only else 2)
if args.capture_only:
    args.capture_only.mkdir()
torch.manual_seed(29)


def unary(source, operation):
    if operation == 'log_sigmoid':
        return torch.ops.aten.log_sigmoid_forward(source)[0]
    return getattr(source, operation)()


cases = [(channels, 'abs', total) for channels in (3, 65, 128) for total in (False, True)]
cases += [(3, 'tanh', False), (65, 'sigmoid', True), (3, 'log_sigmoid', False)]
for channels, operation, total in cases:
    conv = nn.Conv2d(64, channels, 1, bias=False).to('xdna', torch.bfloat16)
    x = torch.randn(8, 64, 16, 16).bfloat16().to('xdna')

    def step():
        with torch.no_grad():
            source = conv(x)
            value = unary(source, operation)
            reduced = value.sum(dtype=torch.float32) if total else value.mean()
            scalar = reduced.item()
        return source, value, scalar

    name = f'{operation}_{channels}_' + ('sum' if total else 'mean')
    if args.capture_only:
        with xdna_train.lazy_graph_capture() as graph:
            source, value, scalar = step()
        (args.capture_only / (name + '.json')).write_text(json.dumps(graph))
        plan = _C.plan_step_graph(graph)
        placements = [where for _, op, where in plan['placement'] if op in ('aten::sum.', 'aten::mean.')]
        assert placements and all(where.endswith(' mean') for where in placements), placements
        print(name, 'metadata captured', flush=True)
        continue

    step()  # Warm schema, constant rows and compiled program metadata.
    before = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)
    _C.record_program_streams(True)
    try:
        source, value, scalar = step()
    finally:
        records = _C.record_program_streams(False)
    after = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)
    assert after - before == 1, (name, 'a unary/reduction input crossed the host', after - before)
    streams = [stream for record in records for stream in record['streams']]
    assert any(stream['selectors'].get('reduce') for stream in streams), (name, streams)
    actual = value.cpu()
    raw = source.cpu()
    expected_value = unary(raw, operation)
    if operation != 'log_sigmoid':
        assert torch.equal(actual, expected_value), (name, 'unary values changed')
    # Use the actual NPU unary result, not the FP32 convolution, as the oracle.
    exact = actual.double().sum().item()
    if total:
        bound = 3e-6 * actual.double().abs().sum().item() + 1e-8
        assert abs(scalar - exact) <= bound, (name, scalar, exact, bound)
    else:
        expected = actual.mean()
        got = torch.tensor(scalar, dtype=torch.bfloat16)
        bits = lambda tensor: tensor.view(torch.int16).to(torch.int32).item()
        assert abs(bits(got) - bits(expected)) <= 1, (name, scalar, expected.item())
    print(name, 'NPU reduction OK, only the image packed', flush=True)
    _C.retire_idle_program_contexts()
print('ALL OK', flush=True)
