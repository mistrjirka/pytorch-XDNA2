"""Convolution biases read updated device P without per-step parameter observers."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_CONV3X3W_SYNC_BUILD'] = '1'

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', choices=('pointwise', 'ordinary', 'stride4', 'transposed'), action='append')
parser.add_argument('--plan-only', type=Path)
parser.add_argument('--prepare-only', action='store_true')
parser.add_argument('--requirements', type=Path)
parser.add_argument('--observe-bias', action='store_true')
args = parser.parse_args()
if args.prepare_only != bool(args.requirements) or args.prepare_only and args.plan_only:
    parser.error('--prepare-only needs --requirements and cannot capture')

import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C

ROOT = Path(__file__).resolve().parents[1]
CASES = args.case or ('pointwise', 'ordinary', 'stride4', 'transposed')
if args.prepare_only:
    from xdna_train._designs.program_outcome import program_requirement
    bias_need = program_requirement(dict(schema=1, target='npu2', profile='broadcast_split_one_hot_v1',
                                        engines=[dict(engine='parameter_pack')]))
    schedules = json.loads(args.requirements.read_text())['schedules']
    assert schedules and all(schedules), 'empty captured schedule'
    seen = set()
    for schedule in schedules:
        # The capture intentionally cannot create device state. The existing
        # parameter-pack recipe supplies the later P-layout conversion need.
        # Input copies can precede this fixture's fixed identity convolution.
        if (any('window/engine/conv' in item['capabilities'] for item in schedule) and
                not any('parameter_pack' in item['capabilities'] for item in schedule)):
            producer = next(i for i, item in enumerate(schedule)
                            if 'window/engine/conv' in item['capabilities'])
            schedule = [*schedule[:producer + 1], bias_need, *schedule[producer + 1:]]
        identity = json.dumps(schedule, sort_keys=True)
        if identity in seen:
            continue
        seen.add(identity)
        prepared = _C.compile_program_images(schedule)
        assert prepared['status'] == 'ready', prepared
    print('BIAS MODEL IMAGES PREPARED', len(seen), flush=True)
    raise SystemExit(0)


def tensors(case, device):
    channels = 129 if case == 'ordinary' else 17 if case in ('stride4', 'transposed') else 4
    kernel = 1 if case == 'pointwise' else 3 if case == 'ordinary' else 4
    shape = (64, channels, kernel, kernel) if case == 'transposed' else (channels, 64, kernel, kernel)
    weight = torch.zeros(shape, dtype=torch.bfloat16).to(device)
    identity = torch.eye(64, dtype=torch.bfloat16).reshape(64, 64, 1, 1).to(device)
    x = torch.ones(2, 64, 8, 8, dtype=torch.bfloat16).to(device)
    bias = torch.nn.Parameter(torch.full((channels,), .5, dtype=torch.bfloat16).to(device))
    return x, identity, weight, bias


def forward(case, x, identity, weight, bias):
    x = F.conv2d(x, identity)
    if case == 'transposed':
        return F.conv_transpose2d(x, weight, bias, stride=2, padding=1)
    return F.conv2d(x, weight, bias, stride=2 if case == 'stride4' else 1,
                    padding=0 if case == 'pointwise' else 1)


def run(case):
    x, identity, weight, bias = tensors(case, 'xdna')
    reference = torch.nn.Parameter(torch.full((bias.numel(),), .5, dtype=torch.bfloat16))
    optimizer = torch.optim.Adam([bias], lr=.0625)
    reference_optimizer = torch.optim.Adam([reference], lr=.0625, fused=True)
    gradient = torch.full_like(reference, .25)
    for step in range(3):
        bias.grad = gradient.to('xdna')
        before = xdna_train.allocator_stats()
        with (xdna_train.lazy_graph_capture() if args.plan_only else nullcontext([])) as captured:
            with torch.no_grad():
                output = forward(case, x, identity, weight, bias)
            optimizer.step()
            xdna_train.synchronize()
        after = xdna_train.allocator_stats()
        if args.plan_only:
            plan = _C.plan_step_graph(captured)
            assert any(stage['kind'] == 'conv' for stage in plan['stages']), plan['placement']
            assert plan['optimizer_steps'][-1]['flat'] == [0], plan['optimizer_steps']
        else:
            assert after['npu_adam_flat_params'] - before['npu_adam_flat_params'] == 1, after
            assert after['lazy_graph_chains'] > before['lazy_graph_chains'], after
            if step:
                assert after['parameter_bias_streams'] - before['parameter_bias_streams'] == (bias.numel() + 127) // 128, after
                assert after['npu_adam_host_fills'] == before['npu_adam_host_fills'], (before, after)
        # Zero weights isolate the bias from convolution rounding and mask flips.
        got = output.detach().cpu().float()
        expected = reference.detach().float().view(1, -1, 1, 1).expand_as(got)
        torch.testing.assert_close(got, expected, rtol=.03, atol=0)
        reference.grad = gradient.clone()
        reference_optimizer.step()
        if args.observe_bias:
            torch.testing.assert_close(bias.detach().cpu(), reference.detach(), rtol=2**-7, atol=2**-16)
            if not args.plan_only:
                assert xdna_train.allocator_stats()['npu_adam_host_fills'] == after['npu_adam_host_fills'] + 1
        print(case, 'step', step + 1, 'bias_streams', after['parameter_bias_streams'] - before['parameter_bias_streams'],
              'host_fills', after['npu_adam_host_fills'] - before['npu_adam_host_fills'], flush=True)
    torch.testing.assert_close(bias.detach().cpu(), reference.detach(), rtol=2**-7, atol=2**-16)


capture_root = None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True, exist_ok=True)
    capture_root = tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    # One-node optimizer preparation may compile even in mode0. Keep the
    # deliberately unavailable compiler active during metadata warm-up too.
    _C.configure_program_compiler(capture_root.name, program_source_identity(ROOT / 'xdna_train/_designs'), ['/bin/false'])
torch.set_num_threads(4)
xdna_train.set_npu_mode(0)
for case in CASES:
    warm_x, warm_identity, warm_weight, warm_bias = tensors(case, 'xdna')
    warm_optimizer = torch.optim.Adam([warm_bias], lr=.0625)
    warm_bias.grad = torch.full_like(warm_bias, .25)
    with torch.no_grad():
        warm_output = forward(case, warm_x, warm_identity, warm_weight, warm_bias)
    warm_optimizer.step()
    xdna_train.synchronize()
    del warm_x, warm_identity, warm_weight, warm_bias, warm_optimizer, warm_output
print('BIAS HOST FALLBACK WARMED', flush=True)
xdna_train.set_npu_mode(2)
if args.plan_only:
    _C.record_submissions(True)
    _C.record_program_streams(True)
    _C.take_program_schedules()
for case in CASES:
    run(case)
if args.plan_only:
    schedules = [[{'profile': entry['profile'], 'capabilities': entry['capabilities']} for entry in schedule]
                 for schedule in _C.take_program_schedules() if schedule]
    assert schedules, 'missing actual model schedules'
    assert not _C.record_submissions(False), 'capture dispatched NPU work'
    _C.record_program_streams(False)
    stats = xdna_train.allocator_stats()
    for key in ('npu_adam_params', 'npu_adam_flat_params', 'lazy_graph_chains', 'lazy_graph_backward_chains', 'parameter_bias_streams'):
        assert stats[key] == 0, (key, stats)
    args.plan_only.write_text(json.dumps({'schedules': schedules}, indent=2))
    capture_root.cleanup()
    print('BIAS MODEL SCHEDULES CAPTURED WITHOUT NPU DISPATCH', len(schedules), flush=True)
else:
    print('CONVOLUTION BIAS DEVICE INPUTS OK', flush=True)
