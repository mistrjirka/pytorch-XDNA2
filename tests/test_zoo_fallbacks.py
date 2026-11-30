import pytest

from zoo_fallbacks import expected_affine_packs, fallback_violations


def test_scalar_cpu_bookkeeping_passes():
    steps = {'1': {'cpu': {'aten::add_.Tensor': {'calls': 4, 'non_scalar_calls': 0}},
                   'host': {'aten::add_ scalar bookkeeping: fused Adam step': 4}}}
    assert fallback_violations(steps, 1) == {}


def test_bn_counter_bookkeeping_does_not_cover_unrelated_int64_increments():
    events = {'aten::add_ scalar bookkeeping: BatchNorm increment (no D2H)': 1,
              'aten::_local_scalar_dense scalar bookkeeping: BatchNorm cumulative read': 1,
              'aten::_local_scalar_dense scalar bookkeeping: BatchNorm cumulative D2H': 1}
    assert fallback_violations({1: {'cpu': {}, 'host': events}}, 1) == {}
    events['aten::add_ host: unrecognized int64 scalar increment'] = 1
    assert fallback_violations({1: {'cpu': {}, 'host': events}}, 1)['1']['host'] == {
        'aten::add_ host: unrecognized int64 scalar increment': 1,
    }


def test_mixed_cpu_op_and_host_placement_are_named():
    steps = {1: {'cpu': {'aten::zero_': {'calls': 4, 'non_scalar_calls': 2}}, 'host': {}},
             2: {'cpu': {}, 'host': {'aten::linear host: unsupported layout': 1,
                                    'aten::linear scalar bookkeeping: fused Adam step': 1}}}
    assert fallback_violations(steps, 2) == {
        '1': {'non_scalar_cpu': {'aten::zero_': 2}, 'host': {}},
        '2': {'non_scalar_cpu': {}, 'host': {'aten::linear host: unsupported layout': 1,
                                          'aten::linear scalar bookkeeping: fused Adam step': 1}},
    }


@pytest.mark.parametrize(('model', 'counts'), [('style_net', [1, 1, 1]), ('unet', [1, 1, 1, 2, 3])])
def test_affine_pack_allowance_requires_exact_shapes_and_counts(model, counts):
    expected = expected_affine_packs(model)
    assert sorted(expected.values()) == counts
    host = expected.copy()
    warm = {}
    steps = {1: {'cpu': {}, 'host': host}, 2: {'cpu': {}, 'host': warm}}
    assert fallback_violations(steps, 2, expected_host=expected) == {}
    first, second, *_ = expected
    host[first] += 1
    del host[second]
    host['dW X host packing'] = 1
    warm[first] = 1
    assert fallback_violations(steps, 2, expected_host=expected) == {
        '1': {'non_scalar_cpu': {}, 'host': {first: expected[first] + 1, 'dW X host packing': 1},
              'missing_host': {second: expected[second]}},
        '2': {'non_scalar_cpu': {}, 'host': {first: 1}},
    }


def test_incomplete_or_legacy_receipt_cannot_pass_reuse():
    with pytest.raises(ValueError, match='missing strict zoo fallback accounting'):
        fallback_violations({}, 1)
    with pytest.raises(KeyError, match='non_scalar_calls'):
        fallback_violations({1: {'cpu': {'aten::zero_': {'calls': 1}}, 'host': {}}}, 1)
