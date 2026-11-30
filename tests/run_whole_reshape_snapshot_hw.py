"""Exercise the captured zero/copy/clone/threshold/copy ordering on XDNA."""
import os

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_PROFILE_FALLBACK'] = '1'
os.environ['XDNA_PROFILE_MAPPED_CPU'] = '1'

import torch
import xdna_train
from xdna_train.device import _C


def bits_equal(actual, expected, label):
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), label


xdna_train.register_xdna_device()
xdna_train.set_npu_mode(2)
torch.manual_seed(317)
# The initial convolution supplies completed device rows, not a host-generated
# substitute for the first source in the captured sequence.
head = torch.nn.Conv2d(64, 4096, 1, bias=False).to('xdna', torch.bfloat16)
x = torch.randn(8, 64, 1, 1).bfloat16().to('xdna')
saved_input = torch.randn(8, 64, 1, 1).bfloat16().to('xdna')
with torch.no_grad():
    source = head(x)
    saved = torch.relu(head(saved_input))
    xdna_train.synchronize()
    # Read independent clones, not the row owners used in the measured graph.
    source_cpu = source.clone().cpu()
    saved_cpu = saved.clone().cpu()
    before = _C.allocator_stats()
    cpu_before = xdna_train.mapped_cpu_stats()
    fallback_before = xdna_train.fallback_stats()
    _C.record_program_streams(True)
    try:
        with xdna_train.lazy_graph_capture() as graph:
            flat = torch.empty(32768, device='xdna', dtype=torch.bfloat16)
            executions = _C.allocator_stats()['lazy_graph_executed']
            flat.zero_()
            assert _C.allocator_stats()['lazy_graph_executed'] == executions, 'zero flushed capture'
            torch.ops.aten._copy_from(source.view(8, 4096), flat.view(8, 4096), False)
            assert _C.allocator_stats()['lazy_graph_executed'] == executions, 'cold rank-2 copy flushed capture'
            target = torch.empty(8, 4096, 1, 1, device='xdna', dtype=torch.bfloat16)
            torch.ops.aten._copy_from(flat.view(8, 4096, 1, 1), target, False)
            assert _C.allocator_stats()['lazy_graph_executed'] == executions, 'rank-4 copy flushed capture'
            old = target.view(8, 4096).clone()
            replacement = torch.ops.aten.threshold_backward.default(old.view(8, 4096, 1, 1), saved, 0)
            torch.ops.aten._copy_from(replacement.view(8, 4096), target.view(8, 4096), False)
            xdna_train.synchronize()
    finally:
        records = _C.record_program_streams(False)
    after = _C.allocator_stats()
    cpu_after = xdna_train.mapped_cpu_stats()
    fallback_after = xdna_train.fallback_stats()

    def increased(after_stats, before_stats):
        return {name: entry['calls'] - before_stats.get(name, {}).get('calls', 0)
                for name, entry in after_stats.items()
                if entry.get('calls', 0) > before_stats.get(name, {}).get('calls', 0)}

    # Metadata-only views are allowed; any arithmetic fallback, host packing,
    # or host materialization during the measured sequence is not.
    metadata = {'aten::view', 'aten::_reshape_alias', 'aten::as_strided', 'aten::alias',
                'aten::detach', 'aten::size', 'aten::stride', 'aten::sym_size',
                'aten::sym_stride', 'aten::storage_offset', 'aten::numel', 'aten::is_contiguous'}
    fallback = increased(fallback_after, fallback_before)
    forbidden_fallback = {name: count for name, count in fallback.items()
                          if name.split('.')[0] not in metadata}
    assert not forbidden_fallback, ('host fallback', forbidden_fallback)
    mapped = increased(cpu_after, cpu_before)
    forbidden_mapped = {name: count for name, count in mapped.items()
                        if (name.startswith('aten::') and name.split('.')[0] not in metadata)
                        or name.startswith('lazy.write[') or 'cpu_mapped' in name
                        or name in {'npu_conv3x3w.src_rows', 'npu_chain.stem_pack',
                                    'npu_chain.coef_field_host', 'npu_conv3x3w.dw.pack',
                                    'npu_conv3x3w.dw.unpack'}}
    assert not forbidden_mapped, ('host arithmetic or row crossing', forbidden_mapped)
    assert after['lazy_materialized'] == before['lazy_materialized'], 'lazy value crossed to host'

    # Verify each graph event's own route; a single unrelated layout stream
    # or one aggregate binding cannot prove the four original writes.
    plan = _C.plan_step_graph(graph)
    for op, count in (('aten::zero_.', 1), ('aten::_copy_from.', 3), ('aten::threshold_backward.', 1)):
        places = [place for _, name, place in plan['placement'] if name == op]
        assert len(places) == count and all(not place.startswith('host') for place in places), (op, places, plan)
    streams = [stream for record in records for stream in record['streams']]
    blocks = (4096 + 127) // 128
    rasters = [stream for stream in streams if stream['family'] == 'halfword_copy'
               and stream['arguments'].startswith('--halfword-copy r,')]
    replay_counts = [int(stream['arguments'].split(' --raster-replay ')[1].split(':', 1)[0])
                     for stream in rasters]
    assert replay_counts == [blocks] * 4, ('missing per-write raster replays', replay_counts, records)
    assert after['lazy_graph_published_row_bindings'] > before['lazy_graph_published_row_bindings'], after
    expected = torch.ops.aten.threshold_backward.default(source_cpu, saved_cpu, 0)
    bits_equal(old.cpu().view_as(source_cpu), source_cpu, 'clone must retain the old rows')
    bits_equal(target.cpu(), expected, 'whole reshape writer must publish the new rows')
print('WHOLE RESHAPE SNAPSHOT COMPLETE', flush=True)
