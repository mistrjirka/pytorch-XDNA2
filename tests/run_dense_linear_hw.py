#!/usr/bin/env python3
"""H1: ordinary F.linear through two Adam steps, followed by a fresh forward/dX.

Shares the image-head numerical, old-gradient and stale-P oracles. Do not
count a correct fallback as a pass: the trace must contain the dense stages,
paired dW/dbias and refreshed device weight packs themselves.
"""
import os
import re
os.environ['XDNA_STREAMING_LINEAR'] = '1'

from run_image_linear_updates_hw import main


def require_dense(graphs, records, cpu, before, after):
    streams = [s for r in records for s in r['streams']]
    keys = [s['key'] for s in streams]
    windows = [s for s in streams if s.get('selectors', {}).get('dense')]
    # Each of the three forward/gradient pairs runs one contraction per
    # direction, independent of the 25,088 reduction columns in this fixture.
    assert len(windows) == 6, ('dense forward/dX submissions', windows, keys)
    assert sum(s['key'].endswith('_j1') for s in windows) == 3, windows
    assert sum(s['key'].endswith('_j0') for s in windows) == 3, windows
    mapped = [k for k in keys if 'map1x1_r' in k]
    # dW carries the fused bias flag; an optional _p<panel> width follows it.
    assert len(mapped) == 2 and all(re.search(r'_B(_p\d+)?$', k) for k in mapped), ('paired dW/dbias', keys)
    assert not any('bf16adamwiden' in k for k in keys), ('legacy widen used', keys)
    pending, updates, cold = [], 0, []
    for s in streams:
        if s['family'] == 'dense_adam':
            assert not pending, ('unconsumed pack before update', pending)
            assert '_j1_' in s['key'], ('missing forward bias slot', s['key'])
            updates += 1
        if s['family'] == 'adam' and s['key'].startswith('adam:dense_pack_'):
            pending.append(s['key'])
        if s.get('selectors', {}).get('dense'):
            forward = s['key'].endswith('_j1')
            if not updates:
                variant = '_t0_j1' if forward else '_t1_j0'
                assert len(pending) == 1 and variant in pending[0] and not pending[0].endswith('_bonly')
                cold.append(variant)
            elif forward:
                assert len(pending) == 1 and pending[0].endswith('_bonly'), ('resident forward', pending)
            else:
                assert not pending, ('resident dX repacked', pending)
            pending.clear()
    assert sorted(cold) == ['_t0_j1', '_t1_j0'] and updates == 2 and not pending, (cold, updates, pending)
    assert after['dense_pack_rebuilds'] - before['dense_pack_rebuilds'] == len(cold)
    assert not any('linear_n' in k for k in keys), ('legacy emulated packing used', keys)
    bad = {k: v for k,v in cpu.items() if v['calls'] and (
        'cpu_mapped' in k or 'host_pack' in k or k in {'npu_adam.host_fill', 'npu_conv3x3w.dw.unpack'})}
    assert not bad, ('host math or packing', bad)
    assert after['npu_adam_host_fills'] == before['npu_adam_host_fills']


if __name__ == '__main__':
    main(verify_streaming=require_dense)
