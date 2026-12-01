"""Controls and receipts for a Linux timing fixture; no NPU dependency."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import subprocess
from threading import Event, Thread
import time

import psutil


def cpu_list(values):
    if (not isinstance(values, list) or not values or
            any(type(cpu) is not int or cpu < 0 for cpu in values) or len(set(values)) != len(values)):
        raise ValueError('timing.cpus must list distinct logical CPU numbers')
    if not set(values) <= os.sched_getaffinity(0):
        raise ValueError('timing.cpus is outside the available process affinity')
    return sorted(values)


def _system_env():
    # The distro CLI uses env python3 and imports the distro's Gio module;
    # running the otherwise pinned fixture with a venv must not shadow it.
    return dict(os.environ,PATH='/usr/bin:/bin:'+os.environ.get('PATH',''))


def power_state(cpus):
    profile = subprocess.check_output(['powerprofilesctl', 'get'], text=True,env=_system_env()).strip()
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
            subprocess.run(['powerprofilesctl', 'set', 'performance'], check=True,env=_system_env())
            changed = True
        record['run'] = power_state(cpus)
        receipt.write_text(json.dumps(record, indent=2) + '\n')
        if record['run']['profile'] != 'performance':
            raise RuntimeError('timing harness could not establish the performance power profile')
        yield record['run']
    finally:
        if changed:
            subprocess.run(['powerprofilesctl', 'set', before['profile']], check=True,env=_system_env())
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


def _siblings(cpu):
    text = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()
    result = set()
    for span in text.split(','):
        a, _, b = span.partition('-')
        result.update(range(int(a), int(b or a) + 1))
    return result


def _sample():
    return time.monotonic(), psutil.cpu_times(percpu=True), _process_sample()


def _load(before, after, *, omit=()):
    start, cpu_first, first = before
    end, cpu_last, last = after
    interval = end - start
    rows = []
    for (pid, created), (name, value, affinity) in last.items():
        old = first.get((pid, created))
        if old is not None and pid not in omit and pid != os.getpid() and value > old[1]:
            rows.append(dict(pid=pid,name=name,cores=(value-old[1])/interval,affinity=affinity))
    rows.sort(key=lambda row: row['cores'],reverse=True)
    per_cpu = []
    for a,b in zip(cpu_first,cpu_last,strict=True):
        busy = (b.user-a.user+b.nice-a.nice+b.system-a.system+
                getattr(b,'irq',0)-getattr(a,'irq',0)+getattr(b,'softirq',0)-getattr(a,'softirq',0))
        per_cpu.append(max(0,busy)/interval)
    return dict(sample_seconds=interval,competing_cores=sum(r['cores'] for r in rows),
                busy_by_cpu=per_cpu,processes=rows)


def pick_cpus(count,receipt):
    available=os.sched_getaffinity(0)
    first=_sample(); time.sleep(3); load=_load(first,_sample())
    physical={tuple(sorted(_siblings(c))) for c in available}
    # Prefer cores the busiest processes cannot use; when their affinity is
    # broad, rank ties by recent CPU activity on the entire sibling set.
    dominant=[p for p in load['processes'] if p['cores']>=.1]
    def cost(group):
        return (sum(p['cores'] for p in dominant if set(group)&set(p['affinity'])),
                sum(load['busy_by_cpu'][c] for c in group))
    if len(physical)<count:
        raise RuntimeError(f'not enough distinct physical cores for {count} fixture threads')
    groups=sorted(physical,key=lambda group:(cost(group),group))
    chosen=sorted(min(available.intersection(g)) for g in groups[:count])
    receipt.write_text(json.dumps(dict(cpus=chosen,physical_candidates=groups,load=load),indent=2)+'\n')
    return chosen


def competing_cpu(cpus, receipt, *, seconds=3, limit_cores=1.5, retry_seconds=600):
    """Wait up to ten minutes for sustained competing load to fall below 1.5 cores."""
    start=time.monotonic()
    siblings=sorted(set().union(*(_siblings(c) for c in cpus)))
    attempts=[]
    while True:
        before=_sample(); time.sleep(seconds); load=_load(before,_sample())
        attempts.append(load)
        receipt.write_text(json.dumps(dict(limit_cores=limit_cores,fixture_and_siblings=siblings,attempts=attempts),indent=2)+'\n')
        if load['competing_cores']<=limit_cores:
            return
        remaining=retry_seconds-(time.monotonic()-start)
        if remaining<=seconds:
            raise RuntimeError(f'timing CPU precheck: competing load stayed above {limit_cores} cores; see {receipt}')
        time.sleep(min(7,remaining-seconds))


def require_recent_precheck(path):
    info=json.loads(path.read_text())
    if (time.time()-path.stat().st_mtime>45 or info['limit_cores']!=1.5 or
            info['attempts'][-1]['competing_cores']>info['limit_cores']):
        raise RuntimeError(f'missing a recent successful competing-CPU precheck: {path}')


def _descendants(pid):
    try:
        return {pid,*(p.pid for p in psutil.Process(pid).children(recursive=True))}
    except psutil.NoSuchProcess:
        return {pid}


@contextmanager
def during_fixture(pid,receipt):
    """Sample other processes while the fixture runs; retain the raw windows."""
    stop=Event()
    rows=[]
    def sample():
        last=_sample(); excluded=_descendants(pid)
        while not stop.wait(1):
            now=_sample(); current=_descendants(pid)
            rows.append(_load(last,now,omit=excluded|current))
            last,excluded=now,current
    thread=Thread(target=sample,daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        receipt.write_text(json.dumps(rows,indent=2)+'\n')


@contextmanager
def observed_process(command,receipt,**kwargs):
    with subprocess.Popen(command,**kwargs) as child, during_fixture(child.pid,receipt):
        yield child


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
        load={}
        for a in medians:
            rows=json.loads((models[a][model]/'cpu-during.json').read_text())
            if rows:
                load[a]=statistics.median(r['competing_cores'] for r in rows)
        result[model] = dict(arms=medians, competing_cores=load,
                             load_pair_flags=load_flags(load),
                             comparison=compare_replicas(samples, first['steady_steps']) if set(samples)==set(arms) else None)
    arm_load={a:statistics.median(values) for a in arms
              if (values:=[m['competing_cores'][a] for m in result.values() if a in m['competing_cores']])}
    return dict(models=result,arm_competing_cores=arm_load,arm_load_flags=load_flags(arm_load))


def load_flags(load):
    # Compare opposing replicas next to each other in run order, as well as
    # same-build replicas. A quarter core is large relative to desktop drift.
    return [dict(arms=[a,b],difference_cores=abs(load[a]-load[b]))
            for a,b in (('A1','B1'),('B2','A2'),('A1','A2'),('B1','B2'))
            if a in load and b in load and abs(load[a]-load[b])>=.25]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Report pinned ABBA timing and replica spread')
    parser.add_argument('root', type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2))
