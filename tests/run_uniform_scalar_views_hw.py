"""Uniform rows read one scalar from larger device storage without image readback."""
import argparse
import json
import os
from pathlib import Path

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_PROFILE_MAPPED_CPU'] = '1'
os.environ['XDNA_PROFILE_FALLBACK'] = '1'

import torch
import xdna_train
from xdna_train.device import _C


def uniform_scalar_view(kind):
    parent = (head(x) if kind in ('published', 'live', 'readers') else
              torch.empty(2, 129, 8, 8, dtype=torch.bfloat16, device='xdna').fill_(-0.0)
              if kind == 'written' else external)
    coordinate = (0, 128, 2, 4) if kind == 'ready' else (1, 128, 6, 7) if kind == 'written' else (1, 2, 3, 4)
    scalar = parent[coordinate]
    old = parent.clone() if kind not in ('live', 'readers') else None
    denominator = torch.tensor(3, dtype=torch.int64) if kind == 'written' else torch.tensor(1.003, dtype=torch.float32)
    result = torch.div(scalar.expand(2, 3, 8, 8), denominator)
    checks, item = (), None
    if kind == 'live':
        # No host observer may materialize the parent before these scalar reads.
        constant = torch.tensor(0.25, dtype=torch.float32)
        checks = (scalar + constant, scalar - constant, scalar * constant, scalar.pow(2))
        old = parent.clone()
    elif kind == 'readers':
        neighbor = parent[1, 2, 3, 5]
        checks = (scalar.sqrt(), torch.addcmul(scalar, neighbor, scalar, value=0.125),
                  torch.addcdiv(scalar, neighbor, scalar, value=0.125),
                  torch.lerp(scalar, neighbor, 0.25), scalar.cpu())
        item = scalar.item()
        old = parent.clone()
    parent.fill_(7)
    xdna_train.synchronize()
    return old, parent, denominator, coordinate, result, checks, item


def bit_equal(actual, expected, label):
    assert actual.dtype == expected.dtype, (label, actual.dtype, expected.dtype)
    actual_bits = actual.contiguous().reshape(-1).view(torch.uint8)
    expected_bits = expected.contiguous().reshape(-1).view(torch.uint8)
    assert torch.equal(actual_bits, expected_bits), (label, actual, expected)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', action='append', choices=('published', 'written', 'ready', 'plain', 'live', 'readers'))
parser.add_argument('--streams', type=Path)
args = parser.parse_args()
if args.streams:
    args.streams.mkdir()
xdna_train.register_xdna_device()
torch.manual_seed(41)
x = torch.randn(2, 64, 8, 8).bfloat16().to('xdna')
head = torch.nn.Conv2d(64, 4, 1, bias=False).to('xdna', torch.bfloat16)
wide_head = torch.nn.Conv2d(64, 129, 1, bias=False).to('xdna', torch.bfloat16)
cases = args.case or ['published', 'written', 'ready', 'plain', 'live', 'readers']
external = None
with torch.no_grad():
    xdna_train.set_npu_mode(0)
    for kind in cases:
        if kind == 'ready':
            external = torch.zeros(1, 129, 4, 5, dtype=torch.bfloat16, device='xdna')
        elif kind == 'plain':
            external = torch.randn(2, 4, 8, 8).bfloat16().to('xdna')
        uniform_scalar_view(kind)
    xdna_train.set_npu_mode(2)
    for kind in cases:
        if kind == 'ready':
            external = wide_head(x[:1, :, :4, :5].contiguous())
            xdna_train.synchronize()
        elif kind == 'plain':
            external = torch.randn(2, 4, 8, 8).bfloat16().to('xdna')
            xdna_train.synchronize()
        before = _C.allocator_stats()
        packs = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)
        fills = xdna_train.fallback_stats().get('aten::fill_', {}).get('calls', 0)
        _C.record_program_streams(True)
        try:
            old, parent, denominator, coordinate, result, checks, item = uniform_scalar_view(kind)
        finally:
            records = _C.record_program_streams(False)
        if args.streams:
            (args.streams / (kind + '.json')).write_text(json.dumps(records, indent=1))
        scalar = old.cpu()[coordinate]
        expected = scalar.expand(2, 3, 8, 8) / denominator
        bit_equal(result.cpu(), expected, 'scalar view, original rank and exact division')
        if checks:
            if kind == 'readers':
                neighbor = old.cpu()[1, 2, 3, 5]
                references = (scalar.sqrt(), torch.addcmul(scalar, neighbor, scalar, value=0.125),
                              torch.addcdiv(scalar, neighbor, scalar, value=0.125),
                              torch.lerp(scalar, neighbor, 0.25), scalar)
                assert item == scalar.item(), 'exact scalar item'
            else:
                constant = torch.tensor(0.25, dtype=torch.float32)
                references = (scalar + constant, scalar - constant, scalar * constant, scalar.pow(2))
            for actual, reference in zip(checks, references, strict=True):
                bit_equal(actual.cpu(), reference, 'read-only scalar operation')
        bit_equal(parent.cpu(), torch.full_like(old.cpu(), 7), 'later parent version')
        if kind == 'written':
            bit_equal(old.cpu(), torch.full_like(old.cpu(), -0.0), 'negative-zero scalar parent')
        streams = [stream for record in records for stream in record['streams']]
        layouts = [stream for stream in streams if stream.get('selectors', {}).get('channel_layout')]
        assert len(layouts) == {'published': 2, 'written': 5, 'ready': 3, 'plain': 2, 'live': 2, 'readers': 2}[kind], records
        assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0) - packs == int(kind in ('published', 'live', 'readers')), 'scalar parent repacked'
        assert xdna_train.fallback_stats().get('aten::fill_', {}).get('calls', 0) == fills, 'parent fill ran on host'
        if kind != 'plain':
            bindings = _C.allocator_stats()['lazy_graph_published_row_bindings'] - before['lazy_graph_published_row_bindings']
            required = {'live': 6, 'readers': 13}.get(kind, 1)
            assert bindings >= required, ('scalar row publication not consumed', bindings, required)
        print('UNIFORM SCALAR VIEW EXACT', kind, flush=True)
print('UNIFORM SCALAR VIEWS HARDWARE COMPLETE', flush=True)
