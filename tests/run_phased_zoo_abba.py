#!/usr/bin/env python3
"""Warm each pinned build once, then supervise cache-only ABBA of the five zoo models.

Extends the run_static_dma_abba.py config: A and B each declare a git
commit as well as native/design identities. This controller archives both
sources and pins the same harness files for all processes. The optional
unmatched_baseline list may name unsupported coverage fixtures, not zoo
models. Do not wrap this controller in a supervisor holding the NPU lock.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from abba_timing import (competing_cpu, compare_replicas, cpu_list, observed_process,
                         performance_profile, power_state)
from zoo_fixture import vgg_fixture_identity

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
HARNESS_FILES = ('run_phased_zoo_abba.py', 'run_serial_npu_gate.py', 'run_style_direct_abba.py',
                 '_main7_cached_native.py', 'abba_timing.py', 'zoo_fixture.py')
ZOO = ('conv_autoencoder', 'resnet18', 'unet', 'style_net', 'vgg11_128')
ARMS = ('A1', 'B1', 'B2', 'A2')
STEADY = 12
COMPILE_CAP_S = 3100  # one cold model under the existing <1h gate budget
WORK_CAP_S = 140  # normal zoo runtime takes seconds once compiler activity is excluded
SCOPE_BYTES = 11_435_302_912  # matched VGG-scoped limit, retained prior RSS peak ~9 GiB
MIN_FREE_BYTES = 9_203_444 * 1024 + (3 << 30)
# Native compilation cannot run under the pinned loader. The native
# loader's mtime-based banner can still say "compiling" for an archive.
COMPILER_MARKERS = (' NPU kernel programs (first run', 'torch-xdna2: NPU kernel programs:')


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def frozen_inputs(output, config):
    frozen = output/'pinned-inputs'
    frozen.mkdir(exist_ok=True)
    harness = frozen/'harness'
    harness.mkdir(exist_ok=True)
    for name in HARNESS_FILES:
        data = (TESTS/name).read_bytes()
        dest = harness/name
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f'cannot reuse a receipt with a different harness: {dest}')
        dest.write_bytes(data)
    builds = {}
    for arm in ('A', 'B'):
        commit = subprocess.check_output(['git', 'rev-parse', '--verify', f'{config[arm]["commit"]}^{{commit}}'],
                                         cwd=REPO, text=True).strip()
        archive = frozen/(commit+'.tar.gz')
        tree = frozen/commit
        if not archive.exists():
            subprocess.run(['git', 'archive', '--format=tar.gz', f'--output={archive}', commit], cwd=REPO, check=True)
        if not tree.exists():
            temp = tree.with_suffix('.extracting')
            temp.mkdir()
            with tarfile.open(archive, 'r:gz') as tar:
                tar.extractall(temp, filter='data')
            temp.rename(tree)
        builds[arm] = dict(commit=commit, archive=str(archive), tree=str(tree))
    save(frozen/'builds.json', builds)
    return harness, builds


def workloads(config, phase, focus=None):
    names = (focus,) if focus else ZOO
    if phase in ARMS or focus is not None:
        return names
    unsupported = set(config.get('unmatched_baseline', ())) if phase == 'warm-A' else ()
    return (*names, *(name for name in config['models'] if name not in ZOO and name not in unsupported))


def fixture_steps(phase, model, check_step, warmup_steps):
    if phase in ARMS:
        return warmup_steps + STEADY
    # The untimed zoo pass also visits the regular post-checkpoint planner.
    return warmup_steps + 2 if model in ZOO else check_step


def preflight_references(config, phases, warmup_steps, focus):
    required_steps = {}
    for phase in phases:
        for model in workloads(config, phase, focus):
            steps = fixture_steps(phase, model, config['models'][model]['check_step'], warmup_steps)
            required_steps[model] = max(required_steps.get(model, 0), steps)
    for model, total in required_steps.items():
        reference = config['models'][model]
        for backend in ('cpu_bf16', 'cpu_fp32'):
            root = Path(reference['directory']).expanduser() / backend
            for s in (1, reference['check_step']):
                (root/f'step-{s}'/'index.json').resolve(strict=True)
            if model == 'vgg11_128':
                if json.loads((root/'fixture.json').read_text()) != vgg_fixture_identity():
                    raise ValueError(f'wrong VGG reference fixture: {root}')
                losses = json.loads((root/'losses.json').read_text())
                if not all(str(s) in losses for s in range(1, total+1)):
                    raise ValueError(f'VGG reference needs losses through step {total}: {root}')


def receipt(log, supervisor, *, cache_only, steady, total):
    if supervisor['exit_status'] or (cache_only and (supervisor['compiler_active_s'] != 0 or
                                                     any(marker in log for marker in COMPILER_MARKERS))):
        raise ValueError('fixture failed or cache-only timing involved a compiler')
    active = None
    timings = {}
    for line in log.splitlines():
        if line.startswith('STYLE_BEGIN '):
            if active is not None:
                raise ValueError('a fixture step did not complete')
            active = int(line.split()[1]); dispatches = []
        elif line.startswith('lazy dispatch ') and active is not None:
            dispatches.append(float(line.split()[3]))
        elif line.startswith('STYLE_END '):
            _, number, elapsed, loss, cpu = line.split()
            if active != int(number) or active in timings or not dispatches:
                raise ValueError('step did not match a unique completed device workload')
            wall_ms, cpu_ms, value = float(elapsed)*1000, float(cpu)*1000, float(loss)
            if not all(math.isfinite(x) for x in (wall_ms, cpu_ms, value)):
                raise ValueError('nonfinite fixture result')
            submit_ms = sum(dispatches)
            timings[active] = dict(wall_ms=wall_ms, cpu_ms=cpu_ms, dispatch_ms=submit_ms,
                                   host_ms=wall_ms-submit_ms, dispatches=len(dispatches), loss=value)
            active = None
    if active is not None or set(timings) != set(range(1, total+1)):
        raise ValueError('incomplete step window')
    compile_s, elapsed_s = (supervisor[k] for k in ('compiler_active_s', 'fixture_elapsed_s'))
    timed_s = sum(timings[s]['wall_ms'] for s in steady)/1000
    if timed_s + compile_s > elapsed_s:
        raise ValueError('timing phases exceed measured fixture wall')
    # Compiler children may overlap other work. Charge their sampled union
    # first; the rest outside the 12-step window includes warm-up, reference
    # checking, process startup, and trace output (no fake exclusive timer).
    return dict(fixture_elapsed_s=elapsed_s, compile_s=compile_s,
                warmup_and_checks_s=elapsed_s-compile_s-timed_s, timed_s=timed_s), timings


def run_fixture(out, phase, model, config, cpus, power, warmup_steps, harness, builds):
    cache_only = phase in ARMS
    arm = phase[0] if cache_only else phase[-1]
    build = config[arm]
    source = builds[arm]
    tree = Path(source['tree'])
    reference = config['models'][model]
    library = Path(build['native']).expanduser().resolve(strict=True)
    refs = Path(reference['directory']).expanduser().resolve(strict=True)
    check = reference['check_step']
    total = fixture_steps(phase, model, check, warmup_steps)
    steady = range(warmup_steps+1, total+1) if cache_only else ()
    issue = out/'unexpected-compiler-request'
    options = ['--expected-design', build['design']]
    if cache_only:
        options += ['--pinned-design', build['design']]
    if model in ZOO:
        options += ['--capture-step', str(warmup_steps+2)]
    if build.get('expect_affine_packs', False):
        options += ['--expect-affine-packs']
    env = dict(os.environ)
    for k in ('NPU_DISPATCH_TIMEOUT_MS', 'XDNA_DETERMINISM_FIXTURE_PAYLOAD', 'MAIN7_COMPARISON_SOURCE_NATIVE',
              'XDNA_STREAMING_LINEAR'):
        env.pop(k, None)
    env.update(PYTHONPATH=f'{tree}:{tree / "tests"}', MAIN7_NATIVE_LIBRARY=str(library), EXPECTED_NATIVE=library.stem,
               XDNA_LAZY_GRAPH='1', XDNA_LAZY_GRAPH_DEBUG='1', XDNA_COPY_RECEIPTS='1',
               XDNA_PROFILE_MAPPED_CPU='2' if model in ZOO else '0', TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    if model == 'vgg11_128':
        env['XDNA_STREAMING_LINEAR'] = '1'
    cmd = [sys.executable, str(harness/'run_serial_npu_gate.py'), '--output', str(out),
           '--compile-seconds', str(0 if cache_only else COMPILE_CAP_S), '--run-seconds', str(WORK_CAP_S),
           '--memory-max-bytes', str(SCOPE_BYTES), '--', 'taskset', '--cpu-list', ','.join(map(str, cpus)),
           sys.executable, str(harness/'_main7_cached_native.py'), str(harness/'run_style_direct_abba.py'),
           str(out), str(refs), '--model', model, '--check-step', str(check), '--steps', str(total),
           '--direct', '--strict-fallbacks', *options]
    out.mkdir(parents=True)
    available = next(int(i.split()[1])*1024 for i in Path('/proc/meminfo').read_text().splitlines()
                     if i.startswith('MemAvailable:'))
    save(out/'memory-preflight.json', dict(available_bytes=available, minimum_bytes=MIN_FREE_BYTES, scope_bytes=SCOPE_BYTES))
    if available < MIN_FREE_BYTES:
        raise RuntimeError(f'{phase}/{model}: host memory below preflight bound')
    save(out/'fixture-config.json', dict(command=cmd, source=source, harness=str(harness), design=build['design'],
                                        native=str(library), cpus=cpus, steady_steps=list(steady), power=power))
    competing_cpu(cpus, out/'cpu-before.json')
    if power_state(cpus) != power:
        raise RuntimeError('power policy changed before fixture')
    print('BEGIN', phase, model, flush=True)
    with (out/'supervisor.log').open('wb') as log:
        with observed_process(cmd, out/'cpu-during.json', cwd=tree, env=env, stdout=log, stderr=-2) as child:
            status = child.wait()
    save(out/'exit.json', dict(status=status, unexpected_compiler_request=issue.exists()))
    if power_state(cpus) != power or status or issue.exists():
        raise RuntimeError(f'{out}: cancelled, missing warmed asset, or invalid strict fixture; inspect logs')
    if json.loads((out/'identity.json').read_text()) != dict(native=library.stem, design=build['design']):
        raise RuntimeError(f'{out}: fixture identity mismatch')
    if model in ZOO:
        capture = warmup_steps+2
        for name in (f'step-{capture}-dispatch-plan.json', f'host-timeline-{capture}.json'):
            (out/name).resolve(strict=True)
    report, timings = receipt((out/'run.log').read_text(), json.loads((out/'supervisor-timing.json').read_text()),
                              cache_only=cache_only, steady=steady, total=total)
    save(out/'timings.json', timings)
    save(out/'duration.json', report)
    print('PASS', phase, model, report, flush=True)
    return report, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('--focus', help='run only the named model; coverage models require a warm phase')
    parser.add_argument('--phase', choices=('warm-A', 'warm-B', *ARMS),
                        help='run one phase; timed phases require an existing warm cache')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    requested = {args.focus} if args.focus else set(ZOO)
    if not requested <= config['models'].keys():
        parser.error('config must include all requested fixture references')
    if args.focus and args.focus not in ZOO and args.phase not in ('warm-A', 'warm-B'):
        parser.error('coverage-only fixtures cannot be timed')
    if args.phase == 'warm-A' and args.focus in config.get('unmatched_baseline', ()):
        parser.error('baseline does not admit this coverage fixture')
    if set(config.get('unmatched_baseline', ())) & set(ZOO):
        parser.error('missing zoo baselines are not valid ABBA inputs')
    for build in ('A', 'B'):
        if not config[build].get('commit'):
            parser.error('each build must provide a git commit for its source snapshot')
    warmup = config['timing'].get('warmup_steps', 5)
    if type(warmup) is not int or warmup < 5 or config['timing'].get('steady_steps', STEADY) != STEADY:
        parser.error('timing requires at least five warm-up steps and exactly twelve measured steps')
    if any(v['check_step'] > warmup for v in config['models'].values()):
        parser.error('numerical checkpoints must precede the measured window')
    cpus = cpu_list(config['timing']['cpus'])
    phases = (args.phase,) if args.phase else ('warm-A', 'warm-B', *ARMS)
    preflight_references(config, phases, warmup, args.focus)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    tag = args.phase or 'all'
    save(args.output/f'config-{tag}.json', config)
    harness, builds = frozen_inputs(args.output, config)
    statuses, metrics = {}, {}
    started = time.monotonic()
    try:
        with performance_profile(cpus, args.output/f'power-{tag}.json') as power:
            for phase in phases:
                statuses[phase] = {}
                for model in workloads(config, phase, args.focus):
                    report, timings = run_fixture(args.output/phase/model, phase, model, config, cpus, power, warmup,
                                                  harness, builds)
                    statuses[phase][model] = report
                    if phase in ARMS:
                        metrics.setdefault(model, {})[phase] = timings
    finally:
        phases_s = {metric: sum(d[metric] for models in statuses.values() for d in models.values())
                    for metric in ('fixture_elapsed_s', 'compile_s', 'warmup_and_checks_s', 'timed_s')}
        total_s = time.monotonic()-started
        save(args.output/f'duration-{tag}.json', dict(controller_total_s=total_s, **phases_s,
             controller_overhead_s=total_s-phases_s['fixture_elapsed_s'], completed_fixtures=statuses))
    if not args.phase:
        save(args.output/'replica-timing.json', {model: compare_replicas(values, range(warmup+1, warmup+STEADY+1))
                                                 for model, values in metrics.items()})


if __name__ == '__main__':
    main()
