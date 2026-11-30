#!/usr/bin/env python3
"""Measure mapped host work in the last of N training steps for one zoo model.

Run from the repository root with PYTHONPATH=. and MODEL OUTPUT_JSON.
--cpu-only constructs the same workload and runs one CPU step without the backend.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

MODELS = ('resnet18', 'vgg11_128', 'unet', 'conv_autoencoder', 'style_net')


def step(model, optimizer, loss_fn, x, y):
    optimizer.zero_grad()
    loss = loss_fn(model(x).float(), y.float() if y.is_floating_point() else y)
    loss.backward()
    optimizer.step()
    return loss


def measure_step(backend, run, *, before_step=None):
    """Isolate one synchronized step; exclude resets, snapshots and plan inspection."""
    backend.synchronize()
    backend.reset_mapped_cpu_stats()  # Clears both mapped CPU and native executor counters.
    before = before_step() if before_step is not None else None
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    result = run()
    backend.synchronize()
    cpu_end, wall_end = time.process_time(), time.perf_counter()
    return result, before, wall_end - wall_start, cpu_end - cpu_start, backend.executor_cost_stats()


def profile_ops(torch, run, enabled):
    if not enabled:
        return run(), None
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = run()
    return result, {event.key: {'calls': event.count, 'self_cpu_us': event.self_cpu_time_total,
                                'inclusive_cpu_us': event.cpu_time_total}
                    for event in profile.key_averages()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('output_json', type=Path)
    parser.add_argument('--steps', type=int, default=3, help='total steps including the captured step (minimum 2)')
    parser.add_argument('--cpu-only', action='store_true', help='run on CPU without loading the backend')
    parser.add_argument('--steady-timing', action='store_true',
                        help='record identical unchecked steps, including native span timestamps on XDNA')
    parser.add_argument('--profile-ops', action='store_true', help='record CPU profiler per-op times on the last step')
    parser.add_argument('--require-vgg-steady', action='store_true', help='fail on steady dense materialization or pool index decode')
    parser.add_argument('--cpu-bf16', action='store_true', help='use BF16 for the CPU comparison')
    args = parser.parse_args()
    if args.require_vgg_steady and (args.cpu_only or args.model != 'vgg11_128' or args.steps < 3):
        parser.error('--require-vgg-steady needs XDNA VGG with at least three steps')
    if args.cpu_bf16 and not args.cpu_only:
        parser.error('--cpu-bf16 requires --cpu-only')
    if args.steady_timing and (args.require_vgg_steady or args.profile_ops):
        parser.error('--steady-timing excludes explicit graph capture and the CPU profiler')
    if args.steps < 2:
        parser.error('--steps must be at least 2 to include a warm-up')

    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1',
                      XDNA_PROFILE_MAPPED_CPU='2' if args.steady_timing else '1')
    if args.steady_timing:
        os.environ['XDNA_PROFILE_FALLBACK'] = '1'
    import torch
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    import model_zoo

    torch.set_num_threads(4)
    torch.manual_seed(0)
    model, batch, loss_fn = model_zoo.MODELS[args.model]()
    x, y = batch(torch.Generator().manual_seed(0))
    if args.cpu_only:
        if args.cpu_bf16:
            model = model.to(torch.bfloat16)
            x = x.bfloat16() if x.is_floating_point() else x
            y = y.bfloat16() if y.is_floating_point() else y
        optimizer = torch.optim.Adam(model.parameters(), 1e-3)
        times, cpu_times = [], []
        count = args.steps if args.profile_ops or args.steady_timing else 1
        for index in range(count):
            started, cpu_start = time.perf_counter(), time.process_time()
            loss, op_times = profile_ops(torch, lambda: step(model, optimizer, loss_fn, x, y).item(),
                                         args.profile_ops and index == count - 1)
            times.append(time.perf_counter() - started)
            cpu_times.append(time.process_time() - cpu_start)
        args.output_json.write_text(json.dumps({'model': args.model, 'backend': 'cpu', 'batch': x.shape[0],
            'dtype': 'bf16' if args.cpu_bf16 else 'fp32', 'loss': loss, 'step_wall_s': times,
            'step_cpu_s': cpu_times,
            'steady_op_cpu_us': op_times, 'steady_step_profiled': args.profile_ops}, indent=2) + '\n')
        print(f'{args.model} CPU step loss: {loss:.6g}')
        return

    import xdna_train
    from xdna_train.device import _C
    from xdna_tools.design_sources import program_source_identity

    expected = os.environ.get('EXPECTED_NATIVE')
    if expected and _C.__name__ != expected:
        raise RuntimeError(f'native identity mismatch: expected {expected}, got {_C.__name__}')
    compiler = program_source_identity(ROOT / 'xdna_train' / '_designs')
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    model = model.to('xdna', torch.bfloat16)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    x = x.to('xdna', torch.bfloat16) if x.is_floating_point() else x.to('xdna')
    y = y.to('xdna', torch.bfloat16) if y.is_floating_point() else y.to('xdna')
    step_wall_s, step_cpu_s, step_executor_cost = [], [], []
    dense_materializations = []

    def run_step():
        return step(model, optimizer, loss_fn, x, y).item()

    if args.steady_timing:
        records = []
        for index in range(args.steps):
            xdna_train.synchronize()
            xdna_train.reset_mapped_cpu_stats()
            _C.reset_fallback_stats()
            _C.mapped_cpu_timeline()
            print(f'timing step {index + 1} begin', flush=True)
            start, cpu_start = time.monotonic_ns(), time.process_time()
            loss = step(model, optimizer, loss_fn, x, y)
            item_start = time.monotonic_ns()
            loss_value = loss.item()
            sync_start = time.monotonic_ns()
            xdna_train.synchronize()
            end, cpu_end = time.monotonic_ns(), time.process_time()
            print(f'timing step {index + 1} end', flush=True)
            records.append({'start_ns': start, 'end_ns': end, 'item_start_ns': item_start,
                            'sync_start_ns': sync_start, 'wall_s': (end - start) / 1e9,
                            'cpu_s': cpu_end - cpu_start, 'loss': loss_value,
                            'native_spans': _C.mapped_cpu_timeline(),
                            'fallbacks': dict(_C.fallback_stats()),
                            'executor_cost': xdna_train.executor_cost_stats()})
            args.output_json.write_text(json.dumps({'model': args.model, 'batch': x.shape[0],
                'native': _C.__name__, 'compiler': compiler, 'step_wall_s': [r['wall_s'] for r in records],
                'step_cpu_s': [r['cpu_s'] for r in records], 'timed_steps': records}, indent=2) + '\n')
        return

    def capture_step():
        with xdna_train.lazy_graph_capture() as graph:
            loss = step(model, optimizer, loss_fn, x, y)
        return graph, float(loss.item())

    def record(run, *, before_step=None):
        result, before, wall, cpu, cost = measure_step(xdna_train, run, before_step=before_step)
        step_wall_s.append(wall)
        step_cpu_s.append(cpu)
        step_executor_cost.append(cost)
        dense_materializations.append(xdna_train.mapped_cpu_stats().get('dense_linear.materialize', {}).get('calls', 0))
        return result, before

    for index in range(args.steps - 1):
        print(f'warm-up step {index + 1}', flush=True)
        record(run_step)

    ((graph, loss_value), before), op_times = profile_ops(
        torch, lambda: record(capture_step, before_step=xdna_train.allocator_stats), args.profile_ops)
    after = xdna_train.allocator_stats()
    mapped = xdna_train.mapped_cpu_stats()
    plan = _C.plan_step_graph(graph)
    host = {}
    for seq, name, placement in plan['placement']:
        if placement.startswith('host'):
            host.setdefault(placement, []).append({'seq': seq, 'name': name})
    deltas = {key: after.get(key, 0) - before.get(key, 0) for key in
              ('lazy_consumed', 'lazy_materialized', 'npu_adam_host_fills')}
    crossings = sorted(name for name, stats in mapped.items() if stats['calls'])
    result = {'native': _C.__name__, 'compiler': compiler, 'model': args.model,
              'steps': args.steps, 'mapped_cpu': mapped, 'crossings': crossings,
              'host_placements_by_reason': host, 'deltas': deltas,
              'allocator_before': before, 'allocator_after': after,
              'step_wall_s': step_wall_s, 'step_cpu_s': step_cpu_s,
              'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'step_executor_cost': step_executor_cost,
              'step_dense_linear_materialize': dense_materializations,
              'executor_cost': step_executor_cost[-1], 'loss': loss_value,
              'steady_op_cpu_us': op_times, 'steady_step_profiled': args.profile_ops}
    pool_key = 'pool_index_host_decodes'
    if pool_key in before and pool_key in after:
        result[pool_key] = after[pool_key] - before[pool_key]
    args.output_json.write_text(json.dumps(result, indent=2) + '\n')
    print(f"{args.model}: native={_C.__name__}, loss={result['loss']:.6g}")
    print(f'deltas: {deltas}')
    print(f'mapped crossing names ({len(crossings)}): {crossings}')
    print(f'host placements: {sum(map(len, host.values()))} nodes in {len(host)} reasons')
    print(f'written: {args.output_json}')
    if args.require_vgg_steady:
        if result['step_dense_linear_materialize'][-1] != 0 or result.get(pool_key) != 0:
            raise RuntimeError(f'VGG steady crossing: dense materializations={dense_materializations[-1]}, '
                               f'pool index decodes={result.get(pool_key)}')


if __name__ == '__main__':
    main()
