import json
from unittest.mock import patch

import pytest

from abba_timing import compare_replicas, cpu_list, performance_profile, summarize_window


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
