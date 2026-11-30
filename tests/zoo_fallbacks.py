"""Strict zoo fallback policy, shared by fresh and resumed arms."""


# Cold-start-only affine X packs; keys are shapes, counts are distinct
# producer activations. U-Net's encoder and decoder reuse shapes, not X.
_AFFINE_X_SHAPES = {
    'style_net': {(40, 128, 9, 9): 1, (40, 128, 18, 18): 1, (40, 64, 36, 36): 1},
    'unet': {(8, 32, 96, 96): 3, (8, 64, 48, 48): 2, (8, 128, 24, 24): 1,
             (8, 96, 96, 96): 1, (8, 192, 48, 48): 1},
}


def expected_affine_packs(model):
    return {'dW X affine host packing [' + ', '.join(map(str, shape)) + ']': count
            for shape, count in _AFFINE_X_SHAPES.get(model, {}).items()}


def fallback_violations(steps, total, *, expected_host=None):
    """Return named violations. Missing accounting must not pass a reuse."""
    if {str(s) for s in steps} != {str(s) for s in range(1, total + 1)}:
        raise ValueError('missing strict zoo fallback accounting for one or more steps')
    violations = {}
    for step, receipt in steps.items():
        cpu = {name: data['non_scalar_calls'] for name, data in receipt['cpu'].items()
               if data['non_scalar_calls']}
        # Keep the named counter events in the raw receipt, including a
        # cumulative BatchNorm readback if one occurred.
        bookkeeping = {'aten::add_ scalar bookkeeping: fused Adam step',
                       'aten::zero_ scalar bookkeeping: fused Adam step',
                       'aten::add_ scalar bookkeeping: BatchNorm increment (no D2H)',
                       'aten::_local_scalar_dense scalar bookkeeping: BatchNorm cumulative read',
                       'aten::_local_scalar_dense scalar bookkeeping: BatchNorm cumulative D2H'}
        host = {reason: count for reason, count in receipt['host'].items()
                if count and reason not in bookkeeping}
        expected = (expected_host or {}) if str(step) == '1' else {}
        unexpected = {reason: count for reason, count in host.items()
                      if count != expected.get(reason)}
        missing = {reason: count for reason, count in expected.items() if reason not in host}
        if cpu or unexpected or missing:
            violations[str(step)] = {'non_scalar_cpu': cpu, 'host': unexpected}
            if missing:
                violations[str(step)]['missing_host'] = missing
    return violations
