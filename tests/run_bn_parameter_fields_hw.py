"""BatchNorm reads updated optimizer fields and retains old forward affines."""
import argparse
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_CONV3X3W_SYNC_BUILD'] = '1'
import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C
from npu_tolerance import within

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prepare-only', action='store_true')
parser.add_argument('--warm-only', action='store_true')
parser.add_argument('--plan-only', type=Path)
parser.add_argument('--requirements', type=Path)
parser.add_argument('--channels', type=int, choices=(32, 64, 128), action='append')
args = parser.parse_args()
selected_channels = args.channels or (64, 128)
if sum(bool(value) for value in (args.prepare_only, args.warm_only, args.plan_only)) > 1:
    parser.error('select one preparation, warm-up or capture mode')
if args.requirements and not args.prepare_only:
    parser.error('--requirements needs --prepare-only')

if args.prepare_only:
    from xdna_train._designs.program_outcome import program_requirement
    from xdna_tools.toolchain import managed_python
    if args.requirements:
        schedules = json.loads(args.requirements.read_text())['schedules']
        assert schedules and all(schedules), 'empty captured schedule'
        seen = set()
        for schedule in schedules:
            identity = json.dumps(schedule, sort_keys=True)
            if identity in seen:
                continue
            seen.add(identity)
            prepared = _C.compile_program_images(schedule)
            assert prepared['status'] == 'ready', prepared
    requirements = [program_requirement(dict(schema=1, target='npu2', profile='broadcast_split_one_hot_v1',
                    engines=[dict(engine=name)])) for name in ('state', 'parameter_pack')]
    result = _C.compile_program_images(requirements)
    assert result['status'] == 'ready', result
    iron = managed_python()
    if iron is None:
        raise RuntimeError('managed compiler unavailable')
    root = ROOT
    for image in result['images']:
        directory = Path(image['directory'])
        request = json.loads((directory / 'program.resources.json').read_text())['stream_contract']['request']
        engines = {entry['engine'] for entry in request['engines']}
        commands = []
        if 'parameter_pack' in engines:
            for values, width in sorted({(channels, 64 if channels <= 64 else 128) for channels in selected_channels}):
                for targets in (1, 2):
                    for offset in (0, 1024):
                        commands.append((f'parameter_pack_field_v{values}_w{width}_t{targets}_f{offset}_b0_n1.bin',
                                         ['parameter_pack', '--field-values', str(values), '--field-width', str(width),
                                          '--field-targets', str(targets), '--field-offset', str(offset),
                                          '--first', '0', '--count', '1']))
        if 'state' in engines:
            commands.append(('adam_n32_i0_o0_f0_d0.bin',
                             ['adam', '--chunks', '32', '--cin', '0', '--cout', '0', '--f-obs', '0', '--d-obs', '0']))
        for filename, command in commands:
            if (directory / filename).is_file():
                continue
            subprocess.run([sys.executable, str(root / 'xdna_tools/_run_iron.py'), '--python', str(iron),
                            str(root / 'xdna_train/_designs/program_streams.py'), '--out', str(directory.parent.parent),
                            '--request', json.dumps(request), *command], check=True)
    print('BATCHNORM FIELDS PREPARED', flush=True)
    raise SystemExit(0)


def model(channels):
    first = nn.Conv2d(channels, channels, 1, bias=False)
    last = nn.Conv2d(channels, channels, 1, bias=False)
    with torch.no_grad():
        nn.init.dirac_(first.weight)
        nn.init.dirac_(last.weight)
    first.requires_grad_(False)
    last.requires_grad_(False)
    norm = nn.BatchNorm2d(channels, track_running_stats=False)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(.75, 1.25, channels))
        norm.bias.copy_(torch.linspace(-.125, .125, channels))
    return nn.ModuleList([first, norm, last]).bfloat16()


def forward(net, x):
    normalized = net[1](net[0](x))
    return normalized, net[2](F.leaky_relu(normalized, .25))


def assert_accurate(name, got, bf16, fp32):
    ok, error, bound = within(got.float(), bf16.float(), fp32.float())
    assert ok, (name, error, bound)


def run(channels):
    torch.manual_seed(channels)
    net = model(channels)
    initial_weight = net[1].weight.detach().clone()
    # Exact BFP16 inputs with zero channel means keep activation-mask flips
    # out of this parameter-layout regression. The external gradient varies.
    base = torch.tensor([-2., -1., 1., 2.], dtype=torch.bfloat16).repeat(channels * 32).reshape(2, channels, 8, 8)
    gradient = torch.randn_like(base)
    reference_parameters = [p.detach().clone().requires_grad_() for p in net[1].parameters()]
    reference_optimizer = torch.optim.Adam(reference_parameters, lr=.025, fused=True)
    net = net.to('xdna')
    optimizer = torch.optim.Adam(net[1].parameters(), lr=.025)
    x = base.to('xdna').requires_grad_()
    device_gradient = gradient.to('xdna')
    previous = None
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        x.grad = None
        reference = model(channels)
        with torch.no_grad():
            for p, value in zip(reference[1].parameters(), reference_parameters):
                p.copy_(value)
        fp32 = copy.deepcopy(reference).float()
        xb, xf = base.detach().requires_grad_(), base.float().requires_grad_()
        zb, yb = forward(reference, xb)
        zf, yf = forward(fp32, xf)
        yb.backward(gradient)
        yf.backward(gradient.float())
        before = xdna_train.allocator_stats()
        with (xdna_train.lazy_graph_capture() if args.plan_only else nullcontext([])) as captured:
            normalized, y = forward(net, x)
            y.backward(device_gradient)
            optimizer.step()
            xdna_train.synchronize()
        if args.plan_only:
            plan = _C.plan_step_graph(captured)
            kinds = {stage['kind'] for stage in plan['stages']}
            assert {'bn', 'bnb'} <= kinds, (channels, kinds, plan['placement'])
            assert plan['optimizer_steps'][-1]['flat_fields'] == [0, 1], plan['optimizer_steps']
        after = xdna_train.allocator_stats()
        if step >= 3 and not args.plan_only:
            assert after['lazy_graph_backward_chains'] > before['lazy_graph_backward_chains'], after
            assert after['bn_device_parameter_gradients'] - before['bn_device_parameter_gradients'] == 2, after
            assert after['bn_device_saved_pairs'] - before['bn_device_saved_pairs'] == 1, after
            assert after['bn_device_exact_handoffs'] - before['bn_device_exact_handoffs'] == 1, after
            assert after['npu_adam_host_fills'] == before['npu_adam_host_fills'], (channels, step, before, after)
            assert after['coefficient_field_streams'] - before['coefficient_field_streams'] >= 3, after
            assert after['coefficient_fields_device'] - before['coefficient_fields_device'] >= 3, after
            assert after['bn_epilogue_device'] > before['bn_epilogue_device'], after
        assert_accurate('output', y.detach().cpu(), yb.detach(), yf.detach())
        assert_accurate('input gradient', x.grad.cpu(), xb.grad, xf.grad)
        if previous:
            value, bf, fp = previous
            assert_accurate('saved affine after another update', value.detach().cpu(), bf, fp)
        previous = (normalized, zb.detach().clone(), zf.detach().clone())
        # Observe gradients, not P. Reading P here would consume its pending
        # host fill and hide an unwanted parameter read in the next step.
        reference_optimizer.zero_grad(set_to_none=True)
        for actual, expected, bf, fp in zip(net[1].parameters(), reference_parameters,
                                            reference[1].parameters(), fp32[1].parameters(), strict=True):
            observed = actual.grad.detach().cpu()
            if step >= 3 and not args.plan_only:
                assert_accurate('BatchNorm parameter gradient', observed, bf.grad, fp.grad)
            expected.grad = observed.clone()
        reference_optimizer.step()
        print(f'C{channels} step {step+1}: fields={after["coefficient_field_streams"]-before["coefficient_field_streams"]} '
              f'epilogues={after["bn_epilogue_device"]-before["bn_epilogue_device"]} '
              f'host_fills={after["npu_adam_host_fills"]-before["npu_adam_host_fills"]}', flush=True)
    parameter_values = [p.detach().cpu() for p in net[1].parameters()]
    assert not torch.equal(parameter_values[0], initial_weight), 'optimizer did not change gamma'
    for actual, expected in zip(parameter_values, reference_parameters):
        torch.testing.assert_close(actual, expected.detach(), rtol=2**-7, atol=2**-16)
    value, bf, fp = previous
    assert_accurate('last saved affine', value.detach().cpu(), bf, fp)


torch.set_num_threads(4)
capture_root = None
if args.plan_only:
    from xdna_tools.design_sources import program_source_identity
    args.plan_only.parent.mkdir(parents=True, exist_ok=True)
    capture_root = tempfile.TemporaryDirectory(dir=args.plan_only.parent)
    # This fixture's per-op conv/BN/reduction fallbacks are CPU-only. The
    # existing failing-compiler test route exposes the real mode-2 metadata
    # without compiling guessed unions or adding a native capture switch.
    _C.configure_program_compiler(capture_root.name, program_source_identity(ROOT / 'xdna_train/_designs'), ['/bin/false'])
# Warm the same dispatcher metadata without creating a second NPU process.
xdna_train.set_npu_mode(0)
warm = model(64).to('xdna')
warm_x = torch.ones(2, 64, 8, 8, device='xdna', dtype=torch.bfloat16, requires_grad=True)
_, warm_y = forward(warm, warm_x)
warm_y.backward(torch.ones_like(warm_y))
torch.optim.Adam(warm[1].parameters(), lr=.025).step()
xdna_train.synchronize()
del warm, warm_x, warm_y
print('HOST AFFINE FALLBACK OK', flush=True)
if args.warm_only:
    raise SystemExit(0)
xdna_train.set_npu_mode(2)
if args.plan_only:
    _C.record_program_streams(True)
    _C.record_submissions(True)
    _C.take_program_schedules()
    capture_before = xdna_train.allocator_stats()
    choices_before = _C.program_selection_stats()
for channels in selected_channels:
    run(channels)
if args.plan_only:
    schedules = [[{'profile': item['profile'], 'capabilities': item['capabilities']} for item in schedule]
                 for schedule in _C.take_program_schedules() if schedule]
    assert len(schedules) >= len(selected_channels), 'every training structure must declare a nonempty schedule'
    assert not _C.record_submissions(False), 'plan capture dispatched a submission'
    _C.record_program_streams(False)
    capture_after = xdna_train.allocator_stats()
    choices_after = _C.program_selection_stats()
    for counter in ('lazy_graph_chains', 'lazy_graph_backward_chains', 'npu_adam_flat_params'):
        assert capture_after[counter] == capture_before[counter], (counter, capture_before, capture_after)
    for counter in ('selected', 'weight_update'):
        assert choices_after[counter] == choices_before[counter], choices_after
    args.plan_only.write_text(json.dumps({'schedules': schedules}, indent=2))
    capture_root.cleanup()
    print('EXACT PROGRAM SCHEDULES CAPTURED WITHOUT NPU DISPATCH', len(schedules), flush=True)
else:
    print('BATCHNORM PARAMETER FIELDS OK', flush=True)
