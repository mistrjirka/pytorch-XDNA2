"""Controls and receipts for a Linux timing fixture; no NPU dependency."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import psutil


def cpu_list(values):
    if (not isinstance(values, list) or not values or
            any(type(cpu) is not int or cpu < 0 for cpu in values) or len(set(values)) != len(values)):
        raise ValueError('timing.cpus must list distinct logical CPU numbers')
    if not set(values) <= os.sched_getaffinity(0):
        raise ValueError('timing.cpus is outside the available process affinity')
    return sorted(values)


def power_state(cpus):
    profile = subprocess.check_output(['powerprofilesctl', 'get'], text=True).strip()
    base = Path('/sys/devices/system/cpu')
    return {'profile': profile, 'governors': {
        cpu: (base / f'cpu{cpu}/cpufreq/scaling_governor').read_text().strip() for cpu in cpus
    }}


@contextmanager
def performance_profile(cpus, receipt):
    before = power_state(cpus)
    record = {'before': before, 'cpus': cpus}
    changed = False
    try:
        if before['profile'] != 'performance':
            subprocess.run(['powerprofilesctl', 'set', 'performance'], check=True)
            changed = True
        record['run'] = power_state(cpus)
        receipt.write_text(json.dumps(record, indent=2) + '\n')
        if record['run']['profile'] != 'performance':
            raise RuntimeError('timing harness could not establish the performance power profile')
        yield record['run']
    finally:
        if changed:
            subprocess.run(['powerprofilesctl', 'set', before['profile']], check=True)
        record['after'] = power_state(cpus)
        receipt.write_text(json.dumps(record, indent=2) + '\n')


def _process_sample():
    current = {}
    for proc in psutil.process_iter(['pid', 'name', 'create_time', 'cpu_times']):
        try:
            info = proc.info
            t = info['cpu_times']
            if t is not None:
                current[info['pid'], info['create_time']] = (info['name'], t.user + t.system, proc.cpu_affinity())
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return current


def competing_cpu(cpus, receipt, *, seconds=2, limit_pct=20):
    """Reject sustained busy time on pinned CPUs or SMT siblings, and log possible contenders."""
    siblings = set(cpus)
    for cpu in cpus:
        text = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()
        for span in text.split(','):
            a, _, b = span.partition('-')
            siblings.update(range(int(a), int(b or a) + 1))
    start = time.monotonic()
    first = _process_sample()
    cpu_first = psutil.cpu_times(percpu=True)
    time.sleep(seconds)
    cpu_last = psutil.cpu_times(percpu=True)
    last = _process_sample()
    interval = time.monotonic() - start
    rows = []
    for (pid, created), (name, value, affinity) in last.items():
        old = first.get((pid, created))
        if old is not None and pid != os.getpid() and value > old[1]:
            rows.append({'pid': pid, 'name': name, 'cpu_pct': 100 * (value - old[1]) / interval,
                         'affinity': affinity, 'overlaps_fixture_or_sibling': bool(siblings.intersection(affinity))})
    rows.sort(key=lambda row: row['cpu_pct'], reverse=True)
    # Affinity is not where a process actually ran. Use scheduler counters
    # for the pass/fail decision and retain affinity as attribution evidence.
    per_cpu = {}
    for i in sorted(siblings):
        a,b = cpu_first[i],cpu_last[i]
        total = sum(b)-sum(a)-getattr(b,'guest',0)+getattr(a,'guest',0)-getattr(b,'guest_nice',0)+getattr(a,'guest_nice',0)
        idle = b.idle-a.idle+getattr(b,'iowait',0)-getattr(a,'iowait',0)
        per_cpu[i] = 100*max(0,total-idle)/total if total>0 else 0
    competing = sum(per_cpu.values())
    receipt.write_text(json.dumps({'sample_seconds': interval, 'fixture_and_siblings': sorted(siblings),
                                   'limit_pct_one_core': limit_pct, 'competing_pct': competing,
                                   'busy_pct_by_cpu':per_cpu, 'processes': rows}, indent=2) + '\n')
    if competing > limit_pct:
        raise RuntimeError(f'timing CPU precheck: {competing:.1f}% exceeds {limit_pct}% on fixture or sibling affinity; see {receipt}')


def summarize_window(timings, steady):
    return {k: statistics.median(timings[i][k] for i in steady)
            for k in ('wall_ms', 'dispatch_ms', 'host_ms', 'cpu_ms', 'dispatches')}


def compare_replicas(arms, steady):
    """Pooled step median plus per-build absolute replica median differences."""
    comparison = {}
    for key in ('wall_ms', 'dispatch_ms', 'host_ms'):
        samples = {arm: [steps[i][key] for i in steady] for arm, steps in arms.items()}
        medians = {arm: statistics.median(s) for arm, s in samples.items()}
        pooled = {build: statistics.median(samples[build+'1'] + samples[build+'2']) for build in ('A', 'B')}
        spread = {build: abs(medians[build+'1'] - medians[build+'2']) for build in ('A', 'B')}
        delta = pooled['B'] - pooled['A']
        comparison[key] = dict(pooled=pooled, replica_medians=medians, spread_ms=spread,
                               delta_ms=delta, within_both_spreads=abs(delta) <= min(spread.values()))
    return comparison


def report(root):
    arms = ('A1', 'B1', 'B2', 'A2')
    models = {a: {p.name: p for p in (root / a / a).iterdir() if (p / 'timings.json').is_file()} for a in arms}
    result = {}
    for model in sorted(set().union(*(set(m) for m in models.values()))):
        samples, controls, medians = {}, {}, {}
        for a in arms:
            if model not in models[a]:
                continue
            folder = models[a][model]
            controls[a] = json.loads((folder / 'timing-controls.json').read_text())
            samples[a] = {int(i): s for i, s in json.loads((folder / 'timings.json').read_text()).items()}
            medians[a] = summarize_window(samples[a], controls[a]['steady_steps'])
        first = next(iter(controls.values()))
        if any(c != first for c in controls.values()):
            raise RuntimeError(f'{model}: ABBA timing controls differ between arms')
        result[model] = dict(arms=medians, comparison=compare_replicas(samples, first['steady_steps'])
                             if set(samples)==set(arms) else None)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Report pinned ABBA timing and replica spread')
    parser.add_argument('root', type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2))
