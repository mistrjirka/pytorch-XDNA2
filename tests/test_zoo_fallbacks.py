import pytest

from zoo_fallbacks import fallback_violations


def test_scalar_cpu_bookkeeping_passes():
    steps = {'1': {'cpu': {'aten::add_.Tensor': {'calls': 4, 'non_scalar_calls': 0}},
                   'host': {'aten::add_ scalar bookkeeping: fused Adam step': 4}}}
    assert fallback_violations(steps, 1) == {}


def test_mixed_cpu_op_and_host_placement_are_named():
    steps = {1: {'cpu': {'aten::zero_': {'calls': 4, 'non_scalar_calls': 2}}, 'host': {}},
             2: {'cpu': {}, 'host': {'aten::linear host: unsupported layout': 1,
                                    'aten::linear scalar bookkeeping: fused Adam step': 1}}}
    assert fallback_violations(steps, 2) == {
        '1': {'non_scalar_cpu': {'aten::zero_': 2}, 'host': {}},
        '2': {'non_scalar_cpu': {}, 'host': {'aten::linear host: unsupported layout': 1,
                                          'aten::linear scalar bookkeeping: fused Adam step': 1}},
    }


def test_incomplete_or_legacy_receipt_cannot_pass_reuse():
    with pytest.raises(ValueError, match='missing strict zoo fallback accounting'):
        fallback_violations({}, 1)
    with pytest.raises(KeyError, match='non_scalar_calls'):
        fallback_violations({1: {'cpu': {'aten::zero_': {'calls': 1}}, 'host': {}}}, 1)
