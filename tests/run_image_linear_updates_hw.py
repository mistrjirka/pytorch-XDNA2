#!/usr/bin/env python3
"""Ordinary image-flatten Linear, two full-root Adam updates, then a P consumer.

--cpu-oracle-only does not import the backend. Root owns actual NPU execution.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')

import torch
import torch.nn.functional as F
from npu_tolerance import within

SHAPE = (2, 512, 7, 7)
OUTPUTS = 192  # two output tiles; K=25088 makes dW traverse all 196 q tiles
NAMES = ('forward', 'dX', 'dW', 'dbias')
ADAM = dict(lr=1/32, beta1=.5, beta2=.75, weight_decay=0., eps=.125, amsgrad=False, maximize=False)


def fixture(dtype):
    k = SHAPE[1] * SHAPE[2] * SHAPE[3]
    o = torch.arange(OUTPUTS)
    weight = torch.zeros((OUTPUTS, k), dtype=dtype)
    weight[o, (383*o + 1) % k] = .5
    weight[o, k - 1 - 23*o] = -.25
    bias = (1 + (o % 9 - 4) / 128).to(dtype)
    # Batches, channels, pixels, outputs and successive steps all differ.
    # Initial convolution BFP groups are exact. Updated W need not be.
    x = [(((torch.arange(2*k).reshape(SHAPE) * 13 + s*3) % 17 - 8) / 64).to(dtype)
         for s in range(3)]
    dy = [(((torch.arange(2*OUTPUTS).reshape(2, OUTPUTS, 1, 1) * 7 + s*5) % 19 - 9) / 64).to(dtype)
          for s in range(3)]
    return (weight, bias), x, dy


def state(params):
    return tuple(tuple(torch.zeros_like(t) for t in params) for _ in range(2))


def update(params, grads, moments, step):
    m, v = moments
    steps = [torch.tensor(float(step)) for _ in params]  # permitted scalar controls
    torch._fused_adam_(list(params), list(grads), list(m), list(v), [], steps, **ADAM)


def reference(dtype):
    params, xs, dys = fixture(dtype)
    initial = tuple(t.clone() for t in params)
    moments = state(params)
    rounds, stale = [], []
    for step, (x, dy) in enumerate(zip(xs, dys), 1):
        x.requires_grad_()
        out = F.linear(x.flatten(1), *(t.requires_grad_() for t in params))
        grads = torch.autograd.grad(out, (x, *params), dy.flatten(1))
        rounds.append((out.detach(), *(t.detach() for t in grads)))
        if step > 1:
            old = F.linear(x.flatten(1), *initial)
            stale.append((old.detach(), torch.autograd.grad(old, x, dy.flatten(1))[0]))
        if step <= 2:
            with torch.no_grad():
                update(params, grads[1:], moments, step)
    return rounds, tuple(t.detach() for t in (*params, *moments[0], *moments[1])), stale


def verify_reference(refs):
    bf16, fp32 = refs
    for a, b in zip(bf16[0] + [bf16[1]], fp32[0] + [fp32[1]]):
        for t, f in zip(a, b):
            assert torch.isfinite(t).all() and torch.count_nonzero(t) > 0
            assert within(t, t, f)[0]
    for step in (1, 2):
        for actual, stale in zip(bf16[0][step][:2], bf16[2][step-1]):
            assert not torch.equal(actual, stale), (step, 'stale oracle must differ')


def main(*, verify_streaming=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-oracle-only', action='store_true')
    parser.add_argument('--output', type=Path, help='pre-observer graph, stream and residency diagnostics')
    parser.add_argument('--dump', type=Path, help='save checked outputs, gradients and state after observation')
    parser.add_argument('--check-caches', action='store_true', help='also exercise bias mismatch and stamped P invalidation')
    args = parser.parse_args()
    torch.set_num_threads(4)
    refs = tuple(reference(dtype) for dtype in (torch.bfloat16, torch.float32))
    verify_reference(refs)
    if args.cpu_oracle_only:
        print('Two-update image Linear CPU BF16/FP32 oracles PASS', flush=True)
        return

    import xdna_train
    from xdna_train.device import _C

    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    host_params, xs, dys = fixture(torch.bfloat16)
    params = tuple(t.to('xdna').requires_grad_() for t in host_params)
    moments = tuple(tuple(t.to('xdna') for t in group) for group in state(host_params))
    xs = [x.to('xdna').requires_grad_() for x in xs]
    dys = [dy.to('xdna') for dy in dys]
    def identity(c):
        return torch.eye(c, dtype=torch.bfloat16).reshape(c, c, 1, 1).to('xdna')
    i_x, i_dy = identity(SHAPE[1]), identity(OUTPUTS)

    def evaluate(step, needs_parameters=True, with_bias=True):
        image = F.conv2d(xs[step], i_x)
        dy = F.conv2d(dys[step], i_dy)
        out = F.linear(image.flatten(1), params[0], params[1] if with_bias else None)
        wrt = (image, *params) if needs_parameters else (image,)
        return (out, *torch.autograd.grad(out, wrt, dy.flatten(1)))

    _C.take_program_schedules()
    _C.record_program_streams(True)
    _C.record_submissions(True)
    xdna_train.reset_mapped_cpu_stats()
    before = xdna_train.allocator_stats()
    graphs, rounds, saved = [], [], []
    try:
        with xdna_train.lazy_graph_capture() as graph:
            graphs.append(graph)
            for step in range(2):
                result = evaluate(step)
                rounds.append(result)
                # True aliases of the old, unobserved device gradient roots.
                saved.append(tuple(g.detach().view(-1) for g in result[2:]))
                with torch.no_grad():
                    update(params, result[2:], moments, step+1)
        xdna_train.synchronize()
        # One read of the latest completed root crosses the flush boundary too.
        with xdna_train.lazy_graph_capture() as graph:
            graphs.append(graph)
            rounds.append(evaluate(2, needs_parameters=False))
        xdna_train.synchronize()
    finally:
        after = xdna_train.allocator_stats()
        cpu = xdna_train.mapped_cpu_stats()
        records = _C.record_program_streams(False)
        submissions = _C.record_submissions(False)
        schedules = _C.take_program_schedules()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(graphs=graphs, before=before, after=after, cpu=cpu,
                records=records, submissions=submissions, schedules=schedules), indent=2))

    if verify_streaming is None:
        assert after['npu_adam_flat_params'] - before['npu_adam_flat_params'] == 4, (before, after)
        assert after['npu_adam_flat_arena_allocations'] - before['npu_adam_flat_arena_allocations'] == 1, (before, after)
    for label in ('lazy_materialized', 'lazy_consumed', 'npu_adam_host_fills'):
        assert after[label] == before[label], (label, before[label], after[label])
    for label in ('image_linear.cpu_mapped', 'npu_adam.host_fill', 'npu_conv3x3w.dw.unpack',
                  'aten::mm', 'aten::addmm', 'aten::sum.dim_IntList'):
        assert not cpu.get(label, {}).get('calls', 0), (label, cpu.get(label))
    if verify_streaming is None:
        image_submissions = [r for r in records if any(s['family'] == 'conv3x3w_dw' for s in r['streams'])]
        packs = [s['key'] for r in records for s in r['streams'] if 'linear_n' in s['key']]
        assert image_submissions and any(k.endswith('_r1_b1') for k in packs) and any(k.endswith('_r1_b0') for k in packs)
        assert sum(s['family'] == 'conv3x3w_dw' for r in records for s in r['streams']) == 3*(2+196)+2*(2*196+2)
    else:
        verify_streaming(graphs, records, cpu, before, after)

    # Only now observe across the host boundary. Compare every element, not
    # only windows that happen to fit parameter_pack's old limits.
    observed_rounds=[tuple(x.detach().cpu() for x in result) for result in rounds]
    observed_state=tuple(x.detach().cpu() for x in (*params,*moments[0],*moments[1]))
    observed_old=[tuple(x.detach().cpu() for x in result) for result in saved]
    if args.dump:
        args.dump.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(npu=observed_rounds,state=observed_state,old=observed_old,cpu=refs,names=NAMES,
                        records=records,submissions=submissions,schedules=schedules),args.dump)
    for step, actual in enumerate(observed_rounds):
        for key, observed, b, f in zip(NAMES, actual, refs[0][0][step], refs[1][0][step]):
            ok, err, bound = within(observed, b, f)
            assert ok, (step+1, key, err, bound)
            if step and key in NAMES[:2]:
                stale = refs[0][2][step-1][NAMES.index(key)]
                assert (observed.float()-b.float()).norm() < (observed.float()-stale.float()).norm(), (step+1, key, 'stale P')
    for step, old in enumerate(observed_old):
        for i, alias in enumerate(old):
            torch.testing.assert_close(alias, observed_rounds[step][2+i].flatten(), rtol=0, atol=0)
            assert within(alias.view_as(refs[0][0][step][2+i]), refs[0][0][step][2+i], refs[1][0][step][2+i])[0]
    for label, got, b, f in zip(('W', 'bias', 'mW', 'mb', 'vW', 'vb'), observed_state, refs[0][1], refs[1][1]):
        ok, err, bound = within(got, b, f)
        assert ok, (label, err, bound)
    if args.check_caches:
        assert verify_streaming is not None
        def rebuilds():
            return xdna_train.allocator_stats()['dense_pack_rebuilds']
        previous = rebuilds()
        with xdna_train.lazy_graph_capture():
            unbiased = evaluate(2, needs_parameters=False, with_bias=False)
        xdna_train.synchronize()
        assert rebuilds() == previous+1, 'minority forward must repack, dX must reuse D'
        assert torch.count_nonzero(unbiased[0].cpu()) and torch.count_nonzero(unbiased[1].cpu())
        with torch.no_grad():
            params[0].copy_(torch.zeros_like(host_params[0]))
        previous = rebuilds()
        with xdna_train.lazy_graph_capture():
            zero = evaluate(2, needs_parameters=False, with_bias=False)
        xdna_train.synchronize()
        assert rebuilds() == previous+2, 'user write must invalidate both F and D'
        assert all(not torch.count_nonzero(x.cpu()) for x in zero), 'reader reused the stale P version'
        print('Dense bias mismatch and user-write cache invalidation PASS',flush=True)
    print('Image Linear FWD/dX/dW/dbias, full P/M/V, old gradients and next readers PASS', flush=True)


if __name__ == '__main__':
    main()
