#!/usr/bin/env python3
"""Two actual wide-row candidates; no forced legacy path or physical retagging.

Root must inspect the retained actual plans/streams to establish incidence:
logical W65 is NOT proof of S>1 (stride-1 dW may use wide S1).
Normal execution makes two updates. Metadata modes are not residency passes.
Importing this module imports neither Torch nor the backend; --cpu-oracle-only
uses only CPU Torch. Native/image preparation and hardware execution belong to root.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
LARGE = (1, 64, 4, 130)
SMALL = (1, 64, 2, 65)
WEIGHT = (64, 64, 3, 3)


def expected_gradient(torch, case):
    # Products are 1/32; counts are <=130. All nine sums are BF16 exact.
    stride = 1 if case == 'pool_add' else 2
    height, width = SMALL[2:] if stride == 1 else LARGE[2:]
    counts = [[sum(0 <= oy * stride + ky - 1 < height and
                   0 <= ox * stride + kx - 1 < width
                   for oy in range(2) for ox in range(65))
               for kx in range(3)] for ky in range(3)]
    taps = torch.tensor(counts, dtype=torch.float32) / 32
    assert torch.equal(taps.bfloat16().float(), taps)
    return taps.bfloat16().reshape(1, 1, 3, 3).expand(WEIGHT).clone()


def adam(torch, state, gradient, step):
    torch._fused_adam_([state[0]], [gradient], [state[1]], [state[2]], [],
                       [torch.tensor(float(step))], lr=.125, beta1=.5,
                       beta2=.75, weight_decay=0., eps=1e-8,
                       amsgrad=False, maximize=False)


def cpu_oracle(torch, case):
    import torch.nn.functional as F
    identity = torch.eye(64, dtype=torch.bfloat16).reshape(64, 64, 1, 1)
    a = torch.full(LARGE, .125, dtype=torch.bfloat16)
    b = torch.full(SMALL, .125 if case == 'pool_add' else .25, dtype=torch.bfloat16)
    x, y = F.conv2d(a, identity), F.conv2d(b, identity)
    pooled = F.max_pool2d(x, 2, 2) if case == 'pool_add' else None
    source, dy, stride = (y, pooled + y, 1) if pooled is not None else (x, y, 2)
    weight = torch.full(WEIGHT, .75, dtype=torch.bfloat16)
    gradient = torch.ops.aten.convolution_backward(
        dy, source, weight, None, [stride, stride], [1, 1], [1, 1],
        False, [0, 0], 1, [False, True, False])[1]
    exact = expected_gradient(torch, case)
    torch.testing.assert_close(gradient, exact, rtol=0, atol=0)
    # Independent FP32 convolution-backward validates the analytic tap counts.
    fp32 = torch.ops.aten.convolution_backward(
        dy.float(), source.float(), weight.float(), None, [stride, stride],
        [1, 1], [1, 1], False, [0, 0], 1, [False, True, False])[1]
    torch.testing.assert_close(fp32, exact.float(), rtol=0, atol=0)
    state = [weight, torch.zeros_like(weight), torch.zeros_like(weight)]
    for step in (1, 2):
        adam(torch, state, exact, step)
    assert all(bool(torch.isfinite(value).all()) for value in state)
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('pool_add', 'stride2_dw'), required=True)
    parser.add_argument('--cpu-oracle-only', action='store_true')
    parser.add_argument('--combined-mask',action='store_true',help='also require original dX plus dW/Adam; default pipeline unchanged')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--plan-only', type=Path, help='false compiler before the complete pipeline; zero dispatch')
    modes.add_argument('--bootstrap-plan-only', type=Path, help='false compiler before just the two identity producers')
    modes.add_argument('--ready-source-plan-only', type=Path, help='real identity producers, then zero-dispatch consumer')
    parser.add_argument('--records', type=Path, help='all actual typed stream records, including on failure')
    parser.add_argument('--diagnostics', type=Path, help='graphs/plans/schedules and preobserver counters')
    args = parser.parse_args()
    if args.combined_mask and args.case!='pool_add':parser.error('combined-mask probe is bounded to original pool_add')
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_PROFILE_MAPPED_CPU='1', XDNA_LAZY_GRAPH='1')
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    gradient_reference = cpu_oracle(torch, args.case)
    if args.cpu_oracle_only:
        print(args.case, 'CPU BF16/FP32 tap oracle and two Adam updates PASS')
        return

    # No backend import above this boundary, including for CPU-only validation.
    import xdna_train
    from xdna_train.device import _C
    from xdna_tools.design_sources import program_source_identity

    metadata_path = args.plan_only or args.bootstrap_plan_only or args.ready_source_plan_only
    # Always retain evidence before assertions/observers, even with no output flags.
    evidence = Path(tempfile.mkdtemp(prefix='wide-row-' + args.case + '-'))
    records_path = args.records or evidence / 'records.json'
    diagnostics_path = args.diagnostics or evidence / 'diagnostics.json'
    print('records:', records_path, 'diagnostics:', diagnostics_path, flush=True)
    source_paths = ('tests/run_wide_row_frontier_hw.py',
                    'xdna_train/_native/torch_xdna_device.cpp',
                    'xdna_train/_native/chain_executor.inc',
                    'xdna_train/_native/step_planner.inc',
                    'xdna_train/_native/dw_stream.h',
                    'xdna_train/_native/forward_row_values.h',
                    'xdna_train/_native/window_stream.h')
    identities = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in source_paths}
    mapping = dict(case=args.case, identity_inputs=[list(LARGE), list(SMALL)],
                   weight=list(WEIGHT), stride=1 if args.case == 'pool_add' else 2,
                   padding=1, dilation=1, output_mask=[args.combined_mask, True, False],
                   dw_x='small identity output' if args.case == 'pool_add' else 'large identity output',
                   dw_dy='max_pool2d(large identity output,2,2) + small identity output'
                         if args.case == 'pool_add' else 'small identity output',
                   external=['a', 'b', 'identity weight', 'initial P/M/V', 'step scalar'],
                   internal=['identity X/Y', 'pool/add if applicable', 'dW gradient'],
                   incidence='UNVERIFIED: inspect actual plan/schedules/streams, not logical shape or host labels')
    phases, records = [], []
    status = {'stage': 'setup'}

    def save():
        payload = dict(source_mapping=mapping, source_sha256=identities, phases=phases, status=status)
        for path, value in ((records_path, records), (diagnostics_path, payload), (metadata_path, payload)):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value, indent=2))

    def execute(label, operation):
        before, cpu_before = xdna_train.allocator_stats(), xdna_train.mapped_cpu_stats()
        _C.record_program_streams(True)
        _C.record_submissions(True)
        graph = []
        started = time.monotonic()
        phase = dict(label=label, before=before, cpu_before=cpu_before)
        try:
            with xdna_train.lazy_graph_capture() as graph:
                result = operation()
            xdna_train.synchronize()
        except BaseException as exc:
            phase['execution_error'] = repr(exc)
            raise
        finally:
            actual = _C.record_program_streams(False)
            phase.update(elapsed=time.monotonic() - started, graph=graph, records=actual,
                         submissions=_C.record_submissions(False),
                         after=xdna_train.allocator_stats(), cpu_after=xdna_train.mapped_cpu_stats(),
                         schedules=_C.take_program_schedules())
            records.extend(actual)
            phases.append(phase)
            save()  # Raw evidence survives even a planner diagnostic failure.
            try:
                phase['plan'] = _C.plan_step_graph(graph) if graph else None
            except Exception as exc:
                phase['plan_error'] = repr(exc)
            save()
        return result, phase

    def producers():
        return F.conv2d(a, identity), F.conv2d(b, identity)

    combined_outputs,combined_references=[],[]

    def consume(x, y, step):
        pooled = F.max_pool2d(x, kernel_size=2, stride=2) if args.case == 'pool_add' else None
        source, dy, stride = (y, pooled + y, 1) if pooled is not None else (x, y, 2)
        backward = torch.ops.aten.convolution_backward(
            dy, source, state[0], None, [stride, stride], [1, 1], [1, 1],
            False, [0, 0], 1, [args.combined_mask, True, False])
        gradient=backward[1]
        if args.combined_mask:combined_outputs.append(backward[0])
        adam(torch, state, gradient, step)
        return x, y, pooled, dy, gradient

    def candidate(phase, with_producers=True):
        graph = phase['graph']
        backward = [node for node in graph if node['op'] == 'aten::convolution_backward_overrideable.']
        assert len(backward) == 1, ('lost original dW', graph)
        dy, source, weight = backward[0]['args'][:3]
        assert source['sh'] == list(SMALL if args.case == 'pool_add' else LARGE)
        assert dy['sh'] == list(SMALL) and weight['sh'] == list(WEIGHT)
        forward = [node for node in graph if node['op'] == 'aten::convolution_overrideable.']
        if with_producers:
            assert len(forward) == 2, ('lost identity producers', graph)
            for node, shape in zip(forward, (LARGE, SMALL)):
                assert node['args'][0]['sh'] == list(shape) and node['out'][0]['sh'] == list(shape)
                assert node['args'][1]['sh'] == [64, 64, 1, 1]
            assert forward[0]['args'][1]['s'] == forward[1]['args'][1]['s']
            assert source['s'] == forward[1 if args.case == 'pool_add' else 0]['out'][0]['s'], 'dW X became external'
        if args.case == 'pool_add':
            pools = [node for node in graph if node['op'].startswith('aten::max_pool2d_with_indices.')]
            adds = [node for node in graph if node['op'] == 'aten::add.Tensor']
            assert len(pools) == len(adds) == 1, ('lost original pool/add', graph)
            pool, add = pools[0], adds[0]
            assert pool['args'][0]['sh'] == list(LARGE) and pool['out'][0]['sh'] == list(SMALL)
            assert [value['s'] for value in add['args'][:2]] == [pool['out'][0]['s'], source['s']]
            assert dy['s'] == add['out'][0]['s'], 'dY lost functional add'
            if with_producers:
                assert pool['args'][0]['s'] == forward[0]['out'][0]['s']
        elif with_producers:
            assert dy['s'] == forward[1]['out'][0]['s'], 'dY became external'

    def no_dispatch(phase):
        assert not phase['records'] and not phase['submissions'], 'metadata dispatched work'
        for key in ('npu_adam_params', 'npu_adam_flat_params', 'lazy_graph_chains', 'lazy_graph_backward_chains'):
            assert phase['after'][key] == phase['before'][key], key

    def strict(phase, consumer=True, with_producers=True):
        before, after = phase['before'], phase['after']
        for key in ('lazy_consumed', 'lazy_materialized', 'npu_adam_host_fills'):
            assert after[key] == before[key], (phase['label'], key, before[key], after[key])
        # External input/identity weight FWD packing is allowed. BOTH dW
        # operands are internal, so unlike the composite fixture no dw.pack is allowed.
        forbidden = ('aten::add.Tensor', 'aten::add.lazy', 'aten::add.rows',
                     'aten::add.rows_mixed', 'aten::add.out',
                     'aten::max_pool2d_with_indices', 'aten::max_pool2d_with_indices.rows',
                     'aten::convolution.cpu_mapped', 'aten::convolution_backward.cpu_mapped',
                     'npu_conv3x3w.dw.pack', 'npu_conv3x3w.dw.unpack')
        for name in forbidden:
            delta = (phase['cpu_after'].get(name, {}).get('calls', 0) -
                     phase['cpu_before'].get(name, {}).get('calls', 0))
            assert delta == 0, (phase['label'], name, delta)
        streams = [stream for record in phase['records'] for stream in record['streams']]
        assert streams and phase['submissions'], ('no actual NPU work', phase['label'])
        if with_producers:
            assert after['lazy_graph_chain_stages'] - before['lazy_graph_chain_stages'] >= 2
            assert sum(stream['family'] == 'conv3x3w' for stream in streams) >= 2
        if consumer:
            assert sum(after[key] - before[key] for key in ('npu_adam_params', 'npu_adam_flat_params')) == 1
            assert any(stream['family'] == 'conv3x3w_dw' for stream in streams), 'no dW stream'
            assert any(stream['family'] == 'adam' for stream in streams), 'no Adam stream'
            if args.case == 'pool_add':
                assert any(stream['selectors'].get('pool', 0) or stream['selectors'].get('maxp', 0)
                           for stream in streams), 'no device pool selector'

    capture = None

    def disable_compilation():
        nonlocal capture
        capture = tempfile.TemporaryDirectory(prefix='false-compiler-', dir=evidence)
        _C.configure_program_compiler(capture.name, program_source_identity(ROOT / 'xdna_train/_designs'), ['/bin/false'])

    save()
    try:
        xdna_train.set_npu_mode(2)
        a = torch.full(LARGE, .125, dtype=torch.bfloat16).to('xdna')
        b = torch.full(SMALL, .125 if args.case == 'pool_add' else .25, dtype=torch.bfloat16).to('xdna')
        identity = torch.eye(64, dtype=torch.bfloat16).reshape(64, 64, 1, 1).to('xdna')
        reference = [torch.full(WEIGHT, .75, dtype=torch.bfloat16),
                     torch.zeros(WEIGHT, dtype=torch.bfloat16), torch.zeros(WEIGHT, dtype=torch.bfloat16)]
        state = [value.to('xdna') for value in reference]
        if args.plan_only or args.bootstrap_plan_only:
            disable_compilation()
        if args.bootstrap_plan_only:
            status['stage'] = 'bootstrap metadata'
            _, phase = execute(status['stage'], producers)
            no_dispatch(phase)
        elif args.ready_source_plan_only:
            status['stage'] = 'real identity bootstrap'
            ready, phase = execute(status['stage'], producers)
            strict(phase, consumer=False)
            disable_compilation()
            status['stage'] = 'one real-ready consumer metadata'
            _, phase = execute(status['stage'], lambda: consume(*ready, 1))
            candidate(phase, with_producers=False)
            no_dispatch(phase)
        else:
            for step in (1, 2):
                status['stage'] = 'original pipeline step ' + str(step)
                outputs, phase = execute(status['stage'], lambda: consume(*producers(), step))
                candidate(phase)
                if args.plan_only:
                    no_dispatch(phase)
                else:
                    strict(phase)
                if args.combined_mask:
                    if not args.plan_only:
                        assert phase['after']['lazy_graph_backward_chains']>phase['before']['lazy_graph_backward_chains'],'no actual NUP dX submission'
                    # Independent CPU dX uses the original CPU weight BEFORE this update.
                    reference_dx=torch.ops.aten.convolution_backward(
                        torch.full(SMALL,.25,dtype=torch.bfloat16),torch.full(SMALL,.125,dtype=torch.bfloat16),
                        reference[0],None,[1,1],[1,1],[1,1],False,[0,0],1,[True,False,False])[0]
                    combined_references.append(reference_dx)
                adam(torch, reference, gradient_reference, step)
            if not args.plan_only:
                # ALL residency diagnostics and stream records precede ANY observer.
                status['stage'] = 'observers after strict preobserver checks'
                save()
                error = (state[0].cpu().view(torch.int16).int() - reference[0].view(torch.int16).int()).abs()
                assert not bool((error > 1).any()), ('P ULP', int(error.max()))
                for actual, expected in ((state[1], reference[1]), (state[2], reference[2]),
                                         (outputs[4], gradient_reference)):
                    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
                x, y, pooled, dy, _ = outputs
                for actual, shape, value in ((x, LARGE, .125), (y, SMALL, .125 if args.case == 'pool_add' else .25),
                                             (dy, SMALL, .25)):
                    torch.testing.assert_close(actual.cpu(), torch.full(shape, value, dtype=torch.bfloat16), rtol=0, atol=0)
                if pooled is not None:
                    torch.testing.assert_close(pooled.cpu(), torch.full(SMALL, .125, dtype=torch.bfloat16), rtol=0, atol=0)
                if args.combined_mask:
                    assert len(combined_outputs)==len(combined_references)==2
                    cpu_before=xdna_train.mapped_cpu_stats();_C.record_program_streams(True)
                    try:
                        for actual,expected in zip(combined_outputs,combined_references):
                            torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0)
                    finally:
                        observer_records=_C.record_program_streams(False)
                    assert not observer_records,'dX observer recomputed device work'
                    cpu_after=xdna_train.mapped_cpu_stats()
                    for name in ('aten::add.rows','aten::add.Tensor','aten::convolution_backward.cpu_mapped','npu_conv3x3w.dw.pack'):
                        assert cpu_after.get(name,{}).get('calls',0)==cpu_before.get(name,{}).get('calls',0),(name,'dX observer used CPU recomputation')
        status['result'] = 'METADATA ONLY (incidence requires root inspection)' if metadata_path else 'STRICT TWO UPDATE NPU PASS'
        save()
        print(args.case, status['result'], flush=True)
    except BaseException as exc:
        status.update(result='FAIL', error=repr(exc))
        save()
        raise


if __name__ == '__main__':
    main()
