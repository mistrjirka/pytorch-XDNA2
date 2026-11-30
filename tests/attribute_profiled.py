#!/usr/bin/env python3
"""Host-gap attribution for zoo-vector.B1 profile runs (host-only).

Reads <model>/host-timeline-{6,7,8}.json (XDNA_PROFILE_MAPPED_CPU=2 runs) and
partitions each step's wall time by native spans, following the pattern in
gates/host-attribution.HvSlTD/attribution.py. Writes attribution.json per
model + prints a summary with wall/cpu/dispatch vs CPU BF16 baselines.
"""
import collections
import json
import statistics
import sys
from pathlib import Path

PRIORITY = [
    'npu.dispatch_after_switch', 'npu.dispatch',
    'deferred.cpu_fallback', 'deferred.host_wait',
    'bo.tensor_readback', 'bo.tensor_sync_to_device',
    'bo.tensor_alloc', 'bo.instruction_alloc', 'program.acquire_context',
    'instruction.validate_bindings', 'instruction.template_lookup',
    'npu_chain.join_upload', 'plan.cache_miss_build', 'plan.cache_lookup',
    'plan.ready_boundaries', 'plan.graph_metadata', 'plan.collect_graph',
    'plan.select_images', 'lazy.capture',
    'npu_chain.value_metadata', 'npu_chain.plan', 'prepare_pack',
    'deferred.execute_node', 'deferred.planned_node', 'item_other', 'final_sync_other',
]
DISPATCH = set(PRIORITY[:2])
CPU_BASELINE_MS = {'conv_autoencoder': 62, 'resnet18': 95, 'unet': 121,
                   'style_net': 392, 'vgg11_128': 415}


def partition(row):
    lo, hi = row['start_ns'], row['end_ns']
    native = row['native_spans']
    events = collections.defaultdict(collections.Counter)
    for _, key, start, end in [*native, (0, 'item_other', row['item_start_ns'], row['sync_start_ns']),
                              (0, 'final_sync_other', row['sync_start_ns'], hi)]:
        if key not in PRIORITY:
            if not any(v in key for v in ('prepare', 'pack', 'weights', 'buffers')):
                continue
            key = 'prepare_pack'
        start, end = max(lo, start), min(hi, end)
        if start < end:
            events[start][key] += 1
            events[end][key] -= 1
    seen, partitioned = collections.Counter(), collections.Counter()
    last = lo
    for tick in sorted(events):
        key = next((v for v in PRIORITY if seen[v]), 'unattributed')
        partitioned[key] += (tick - last) / 1e6
        seen.update(events[tick])
        last = tick
    counts = collections.Counter(k for _, k, _, _ in native)
    pieces = sum(v.get('dispatch_pieces', 0) for v in row.get('executor_cost', {}).values())
    if pieces and sum(counts[k] for k in DISPATCH) != pieces:
        print(f"  warn: dispatch span count {sum(counts[k] for k in DISPATCH)} != pieces {pieces}")
    gap = row['wall_s'] * 1000 - sum(partitioned.values())
    assert abs(gap) < 0.01, gap
    return dict(partitioned), dict(counts)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path.home() / '.cache/torch-xdna2/gates/zoo-vector.B1/profile'
    for model in ['conv_autoencoder', 'resnet18', 'style_net', 'unet', 'vgg11_128']:
        rows = []
        for step in (6, 7, 8):
            p = root / model / f'host-timeline-{step}.json'
            rows.append(json.loads(p.read_text()))
        results = [partition(r) for r in rows]
        result = {name: statistics.median(row.get(name, 0) for row, _ in results)
                  for name in PRIORITY + ['unattributed']}
        # per-step dispatch totals from the profile run log (between markers)
        import re
        per_step, cur, cur_step = {}, [], None
        for line in (root / model / 'profile-run.log').read_text().splitlines():
            m = re.match(r'STYLE_BEGIN (\d+)', line)
            if m:
                cur, cur_step = [], int(m.group(1))
            m = re.search(r'lazy dispatch .*? ([\d.]+) ms', line)
            if m and cur is not None:
                cur.append(float(m.group(1)))
            if line.startswith('STYLE_END') and cur_step is not None:
                per_step[cur_step] = (sum(cur), len(cur))
                cur_step = None
        last3 = [per_step[s][0] for s in (6, 7, 8) if s in per_step]
        last3n = [per_step[s][1] for s in (6, 7, 8) if s in per_step]
        out = {'median_wall_ms': statistics.median(r['wall_s'] for r in rows) * 1000,
               'median_cpu_ms': statistics.median(r['cpu_s'] for r in rows) * 1000,
               'median_dispatch_ms': statistics.median(last3) if last3 else None,
               'median_dispatches': statistics.median(last3n) if last3n else None,
               'partition_ms_medians': result, 'per_step': results,
               'cpu_baseline_ms': CPU_BASELINE_MS[model]}
        (root / model / 'attribution.json').write_text(json.dumps(out, indent=2) + '\n')
        named = {k: round(v, 2) for k, v in sorted(result.items(), key=lambda x: -x[1]) if v >= 0.5}
        dm = out['median_dispatch_ms']
        print(f"{model}: wall={out['median_wall_ms']:.1f} cpu={out['median_cpu_ms']:.1f} "
              f"dispatch={dm and round(dm, 1)} n={out['median_dispatches']} "
              f"baseline={out['cpu_baseline_ms']} gap={named}")


if __name__ == '__main__':
    main()
