"""Boundary normalization on rows, with old readers across staged alias writes."""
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
from xdna_train._designs.engine_catalogue import WINDOW_STREAM_FIELDS


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', type=int, action='append', choices=(3, 65))
parser.add_argument('--capture-only', type=Path)
parser.add_argument('--prepare-only', action='store_true')
args = parser.parse_args()
channels_to_test = args.case or (3, 65)
xdna_train.register_xdna_device()


def prepare_streams(channels):
    # These are the actual Sum descriptors for the fixed B2/H8/W8 fixture.
    # The compiler service selects their images and validates each real key.
    chunks = 1 if channels <= 64 else 2
    stride = chunks * 64
    sources = f'{chunks}:{stride},{chunks}:{stride}'

    def stream(combine=0, divide=False, clamp=False):
        key = f'g1_w10_c{chunks}_s{sources.replace(":", "x").replace(",", "-")}_p_a2'
        command = f'--groups 1 --wp 10 --chunks {chunks} --srcs {sources} --prologue 1 --add 2'
        selectors = dict.fromkeys(WINDOW_STREAM_FIELDS, 0)
        selectors.update(prologue=1, add=2, combine=combine, divide=int(divide), clamp=int(clamp))
        if clamp:
            key += '_z2c'
            command += ' --exports 2 --clamp 1'
        if combine:
            key += f'_l{combine}'
            command += f' --combine {combine}'
        if divide:
            key += '_D'
            command += ' --divide 1'
        return dict(family='conv3x3w', key=key, arguments=command, selectors=selectors)

    schedule = [stream(combine=256), stream(combine=256), stream(combine=256, divide=True),
                stream(clamp=channels == 3)]
    prepared = _C.compile_program_streams(schedule)
    assert prepared['status'] == 'ready', prepared
    print('BOUNDARY STREAMS READY', channels, flush=True)


if args.prepare_only:
    for channels in channels_to_test:
        prepare_streams(channels)
    raise SystemExit(0)


def bit_equal(actual, expected, label):
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), label


def run(channels):
    shape = (2, channels, 8, 8)
    source = ((torch.arange(2 * channels * 64).reshape(shape) % 15 - 7.5) / 8).bfloat16()
    scale = torch.tensor([0.25, 0.5, 0.75]).repeat((channels + 2) // 3)[:channels].reshape(1, channels, 1, 1).bfloat16()
    shift = torch.full((1, channels, 1, 1), 0.125, dtype=torch.bfloat16)
    divisor = torch.tensor([0.3, 0.7, 1.1]).repeat((channels + 2) // 3)[:channels].reshape(1, channels, 1, 1).bfloat16()
    x, scale_x, shift_x, divisor_x = [value.to('xdna') for value in (source, scale, shift, divisor)]
    target = torch.full(shape, -0.875, dtype=torch.bfloat16).to('xdna')
    multiplied = x * scale_x
    # This host reader occurs after the submission opener but before out=.
    # Publishing all stage results at the opener would overwrite its input.
    before = target.sin()
    torch.sub(multiplied, shift_x, out=target)
    saved = target.clone()
    torch.div(target, divisor_x, out=target)
    target.add_(target)
    result = target.clamp(-0.5, 0.5) if channels == 3 else target
    xdna_train.synchronize()
    expected_saved = source * scale - shift
    expected = expected_saved / divisor
    expected = expected + expected
    if channels == 3:
        expected = expected.clamp(-0.5, 0.5)
    return before, saved, result, expected_saved, expected


if args.capture_only:
    args.capture_only.mkdir()
xdna_train.set_npu_mode(0)
with torch.no_grad():
    for channels in channels_to_test:
        run(channels)  # Learn only this fixture's out=/host schemas on the CPU.
        with xdna_train.lazy_graph_capture() as graph:
            run(channels)
        plan = _C.plan_step_graph(graph)
        adds = [stage for stage in plan['stages'] if stage['kind'] == 'add']
        assert len(adds) == 4, plan['placement']
        assert len({stage['sub'] for stage in adds}) == 1, plan['placement']
        assert sum(stage['kind'] == 'unary' for stage in plan['stages']) == int(channels == 3), plan['placement']
        if args.capture_only:
            (args.capture_only / f'boundary{channels}.json').write_text(json.dumps(graph))
    if args.capture_only:
        print('BOUNDARY ELEMENTWISE METADATA COMPLETE', flush=True)
    else:
        xdna_train.set_npu_mode(2)
        for channels in channels_to_test:
            packs = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)
            fallbacks = {name: entry.get('calls', 0) for name, entry in xdna_train.fallback_stats().items()}
            _C.record_program_streams(True)
            try:
                before, saved, result, expected_saved, expected = run(channels)
            finally:
                records = _C.record_program_streams(False)
            streams = [stream for record in records for stream in record['streams']]
            assert len(streams) == 4, records
            assert sum(stream.get('selectors', {}).get('divide', 0) != 0 for stream in streams) == 1, records
            assert sum(stream.get('selectors', {}).get('clamp', 0) != 0 for stream in streams) == int(channels == 3), records
            bit_equal(before.cpu(), torch.full_like(expected, -0.875).sin(), 'old reader observed a future out= write')
            bit_equal(saved.cpu(), expected_saved, 'saved alias value changed after later writes')
            bit_equal(result.cpu(), expected, 'boundary normalization differs from CPU BF16')
            assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0) - packs == 1, 'intermediate tensor was host packed'
            for name, entry in xdna_train.fallback_stats().items():
                if name in ('aten::mul', 'aten::sub', 'aten::div', 'aten::add_', 'aten::clamp'):
                    assert entry.get('calls', 0) == fallbacks.get(name, 0), (name, entry)
            print('BOUNDARY ELEMENTWISE EXACT', channels, flush=True)
        print('BOUNDARY ELEMENTWISE HARDWARE COMPLETE', flush=True)
