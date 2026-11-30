"""Partial writes retain an earlier-flush parent through exact boundary rows."""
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


def copy_ready_channels(parent, source, ordered):
    old = parent.clone()
    original = source.clone()
    destination = parent[:, 127:129] if ordered else parent[:, :3]
    selected = source[:, :2] if ordered else source[:, 1:4]
    returned = torch.ops.aten._copy_from(selected, destination, False)
    between = parent.clone() if ordered else None
    if ordered:
        torch.ops.aten._copy_from(source[:, 3:4], parent[:, 63:64], False)
    source.fill_(7)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata == parent.untyped_storage()._cdata
    assert returned.shape == destination.shape and returned.storage_offset() == destination.storage_offset()
    return old, original, between


def bit_equal(actual, expected, label):
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), label


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', action='append', choices=('ready_prefix4', 'ready_ordered129'))
parser.add_argument('--streams', type=Path)
args = parser.parse_args()
if args.streams:
    args.streams.mkdir()
xdna_train.register_xdna_device()
torch.manual_seed(37)
x = torch.randn(2, 64, 8, 8).bfloat16().to('xdna')
head = torch.nn.Conv2d(64, 4, 1, bias=False).to('xdna', torch.bfloat16)
cases = [('ready_prefix4', 1, 4), ('ready_ordered129', 2, 129)]
if args.case:
    cases = [case for case in cases if case[0] in args.case]
with torch.no_grad():
    xdna_train.set_npu_mode(0)
    for _, batch, channels in cases:
        target = torch.empty(batch, channels, 8, 8, dtype=torch.bfloat16, device='xdna').fill_(-0.0)
        source = head(x[:batch])
        xdna_train.synchronize()
        copy_ready_channels(target, source, channels == 129)
    xdna_train.set_npu_mode(2)
    for name, batch, channels in cases:
        target = torch.empty(batch, channels, 8, 8, dtype=torch.bfloat16, device='xdna').fill_(-0.0)
        source = head(x[:batch])
        xdna_train.synchronize()
        before = _C.allocator_stats()
        packs = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)
        fills = xdna_train.fallback_stats().get('aten::fill_', {}).get('calls', 0)
        _C.record_program_streams(True)
        try:
            old, original, between = copy_ready_channels(target, source, channels == 129)
        finally:
            records = _C.record_program_streams(False)
        if args.streams:
            (args.streams / (name + '.json')).write_text(json.dumps(records, indent=1))
        expected = torch.full((batch, channels, 8, 8), -0.0, dtype=torch.bfloat16)
        bit_equal(old.cpu(), expected, 'reader before partial boundary write')
        previous_source = original.cpu()
        if channels == 129:
            expected[:, 127:129] = previous_source[:, :2]
            bit_equal(between.cpu(), expected, 'reader between boundary and written predecessors')
            expected[:, 63:64] = previous_source[:, 3:4]
        else:
            expected[:, :3] = previous_source[:, 1:4]
        bit_equal(target.cpu(), expected, 'exact boundary predecessor and ordered replacements')
        bit_equal(source.cpu(), torch.full_like(previous_source, 7), 'later source mutation')
        streams = [stream for record in records for stream in record['streams']]
        layouts = [stream for stream in streams if stream.get('selectors', {}).get('channel_layout')]
        assert len(layouts) == (7 if channels == 129 else 3), records
        assert sum('--saved 128' in stream['arguments'] for stream in layouts) == (4 if channels == 129 else 1), records
        assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0) == packs, 'ready parent repacked'
        assert xdna_train.fallback_stats().get('aten::fill_', {}).get('calls', 0) == fills, 'source fill ran on host'
        assert _C.allocator_stats()['lazy_graph_published_row_bindings'] > before['lazy_graph_published_row_bindings'], 'no boundary binding'
        print('READY COPY TARGET EXACT', name, flush=True)
print('READY COPY TARGET HARDWARE COMPLETE', flush=True)
