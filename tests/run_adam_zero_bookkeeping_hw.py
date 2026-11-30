#!/usr/bin/env python3
"""Exercise DMA zero and compare implicit vs forced fused Adam bookkeeping."""
import argparse
import json
import os
from pathlib import Path

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='2')

import torch
from npu_tolerance import within
from zoo_observations import tensor_hash


def check(root, name, actual, bf16, fp32):
    ok, error, bound = within(actual, bf16, fp32)
    if not ok:
        torch.save(actual, root / f'{name}-failure.pt')
    return dict(ok=ok, error=error, bound=bound, sha256=tensor_hash(actual))


def run_zero(root, n):
    import xdna_train
    from xdna_train.device import _C

    oracle_path = root / f'zero-{n}-cpu.pt'
    if not oracle_path.exists():
        torch.save(tuple(torch.ones(n, dtype=dt).zero_() for dt in (torch.bfloat16, torch.float32)), oracle_path)
    refs = torch.load(oracle_path, weights_only=True)
    for iteration in range(3):
        print(f'ZERO_CASE n={n} iteration={iteration}', flush=True)
        dst = torch.ones(n, dtype=torch.bfloat16).to('xdna')
        alias = dst.detach()
        _C.reset_fallback_stats()
        _C.record_program_streams(True)
        with xdna_train.lazy_graph_capture() as graph:
            dst.zero_()
        xdna_train.synchronize()
        streams = _C.record_program_streams(False)
        falls = dict(_C.fallback_stats())
        name = f'zero-{n}-{iteration}'
        stats = check(root, name, alias.cpu(), *refs)
        (root / f'{name}.json').write_text(json.dumps(dict(streams=streams, fallbacks=falls, graph=graph,
            checks=stats, cpu_reference=oracle_path.name), indent=2) + '\n')
        expected = f'halfword_copy:z_{(2*n + 3) & ~3}'
        assert [s['key'] for r in streams for s in r['streams']].count(expected) == 1, streams
        assert not falls.get('aten::zero_', {}).get('non_scalar_calls'), falls
        assert stats['ok'], stats


def run_adam(root, n):
    import xdna_train
    from xdna_train.device import _C

    rng = torch.Generator().manual_seed(17 + n)
    initial = torch.randn(n, generator=rng)
    grads = torch.randn(3, n, generator=rng)
    names = ('parameter', 'exp_avg', 'exp_avg_sq')

    def values(p, opt):
        return tuple(x.detach().cpu().clone() for x in (p, *(opt.state[p][key] for key in names[1:])))

    def reference(dtype):
        p = torch.nn.Parameter(initial.to(dtype, copy=True))
        opt = torch.optim.Adam([p], fused=True)
        results = []
        for g in grads:
            p.grad = g.to(dtype)
            opt.step()
            results.append(values(p, opt))
        return results

    oracle_path = root / f'adam-{n}-cpu.pt'
    if not oracle_path.exists():
        torch.save(tuple(reference(t) for t in (torch.bfloat16, torch.float32)), oracle_path)
    bf16, fp32 = torch.load(oracle_path, weights_only=True)
    # The flat optimizer consumes whole compact gradient allocations.
    device_grads = [g.to('xdna', torch.bfloat16) for g in grads]
    for arm, opts in (('device-step-control', {'fused': True}), ('implicit-fused', {})):
        p = torch.nn.Parameter(initial.to('xdna', torch.bfloat16))
        opt = torch.optim.Adam([p], **opts)
        for step, grad in enumerate(device_grads):
            print(f'ADAM_CASE arm={arm} n={n} step={step+1}', flush=True)
            p.grad = grad
            _C.reset_fallback_stats()
            _C.mapped_cpu_timeline()
            _C.record_program_streams(True)
            with xdna_train.lazy_graph_capture() as graph:
                opt.step()
            xdna_train.synchronize()
            streams = _C.record_program_streams(False)
            spans = _C.mapped_cpu_timeline()
            falls = dict(_C.fallback_stats())
            placements = dict(_C.host_placement_stats())
            counters = [r for r in spans if r[1] == 'adam.step_counter_device']
            syncs = sum(op == 'bo.tensor_readback' and any(t == ct and lo <= start <= end <= hi
                for ct, _, lo, hi in counters) for t, op, start, end in spans)
            counter = opt.state[p]['step']
            name = f'adam-{n}-{arm}-{step+1}'
            checks = {metric: check(root, f'{name}-{metric}', a, b, f) for metric, a, b, f in
                      zip(names, values(p, opt), bf16[step], fp32[step], strict=True)}
            stats = dict(counter_device=str(counter.device), device_counter_reads=len(counters), counter_syncs=syncs,
                         streams=streams, graph=graph, fallbacks=falls, placements=placements, checks=checks,
                         spans=spans, cpu_reference=oracle_path.name)
            (root / f'{name}.json').write_text(json.dumps(stats, indent=2) + '\n')
            assert any(r['phase'].startswith('npu_adam') for r in streams), streams
            assert int(counter.item()) == step + 1
            if arm == 'implicit-fused':
                assert counter.device.type == 'cpu' and not counters and not syncs, stats
                assert not any(k.startswith('aten::add_.') for k in falls), falls
                assert not falls.get('aten::zero_', {}).get('non_scalar_calls'), falls
            else:
                assert placements.get('aten::add_ scalar bookkeeping: fused Adam step') == 1, placements
                assert not any(' host:' in key for key in placements), placements
            assert all(row['ok'] for row in checks.values()), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--adam-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    if not args.adam_only:
        for n in (257, 15_360_001):
            run_zero(args.output, n)
    for n in (257, 32768):
        run_adam(args.output, n)


if __name__ == '__main__':
    main()
