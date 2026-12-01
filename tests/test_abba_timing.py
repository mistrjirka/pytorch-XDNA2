import json
from unittest.mock import patch

import pytest

from abba_timing import (compare_replicas, competing_cpu, cpu_list, load_flags, performance_profile,
                         require_recent_precheck, summarize_window)


def test_power_profile_restored_after_failure(tmp_path):
    start = {'profile': 'power-saver', 'governors': {0: 'powersave'}}
    performance = {'profile': 'performance', 'governors': {0: 'performance'}}
    path = tmp_path / 'power.json'
    with patch('abba_timing.power_state', side_effect=[start, performance, start]), \
         patch('abba_timing.subprocess.run') as set_profile:
        with pytest.raises(RuntimeError, match='fixture failed'):
            with performance_profile([0], path):
                raise RuntimeError('fixture failed')
    assert [c.args[0][-1] for c in set_profile.call_args_list] == ['performance', 'power-saver']
    assert json.loads(path.read_text())['after']['profile'] == 'power-saver'


def test_affinity_is_explicit_and_available():
    with patch('abba_timing.os.sched_getaffinity', return_value={0, 2, 4}):
        assert cpu_list([4, 0]) == [0, 4]
        for invalid in ([], [0, 0], [1], [True]):
            with pytest.raises(ValueError):
                cpu_list(invalid)


def test_host_median_uses_stepwise_residual_and_replica_spread():
    steady = range(6, 18)
    arms = {}
    for arm, host_shift in zip(('A1', 'B1', 'B2', 'A2'), (0, 3, 5, 1)):
        arms[arm] = {
            i: dict(wall_ms=10+i+host_shift, dispatch_ms=2*i, host_ms=10-i+host_shift,
                    cpu_ms=2, dispatches=1) for i in steady
        }
    assert summarize_window(arms['B1'], steady)['host_ms'] == 1.5
    host = compare_replicas(arms, steady)['host_ms']
    assert host['spread_ms'] == {'A': 1, 'B': 2}
    assert not host['within_both_spreads']


def test_competing_load_retries_and_records_refused_sample(tmp_path):
    p=tmp_path/'preflight.json'
    with patch('abba_timing._sample'), patch('abba_timing.time.sleep'), patch('abba_timing._siblings',return_value={2,3}), \
         patch('abba_timing._load',side_effect=[{'competing_cores':1.51},{'competing_cores':.6}]):
        competing_cpu([2],p)
    require_recent_precheck(p)
    assert [r['competing_cores'] for r in json.loads(p.read_text())['attempts']]==[1.51,.6]
    assert load_flags({'A1':.4,'B1':.6,'B2':.8,'A2':.4})==[
        {'arms':['B2','A2'],'difference_cores':.4}]


def test_sustained_load_times_out_without_changing_threshold(tmp_path):
    with patch('abba_timing._sample'), patch('abba_timing.time.sleep'), patch('abba_timing._siblings',return_value={2}), \
         patch('abba_timing.time.monotonic',side_effect=[0,598]), \
         patch('abba_timing._load',return_value={'competing_cores':1.6}):
        with pytest.raises(RuntimeError,match='stayed above 1.5 cores'):
            competing_cpu([2],tmp_path/'preflight.json')
