"""Strict zoo fallback policy, shared by fresh and resumed arms."""


def fallback_violations(steps, total):
    """Return named violations. Missing accounting must not pass a reuse."""
    if {str(s) for s in steps} != {str(s) for s in range(1, total + 1)}:
        raise ValueError('missing strict zoo fallback accounting for one or more steps')
    violations = {}
    for step, receipt in steps.items():
        cpu = {name: data['non_scalar_calls'] for name, data in receipt['cpu'].items()
               if data['non_scalar_calls']}
        # Keep these placements in the raw receipt, but do not treat an
        # explicit fused Adam counter as a non-scalar host route.
        adam_bookkeeping = {'aten::add_ scalar bookkeeping: fused Adam step',
                            'aten::zero_ scalar bookkeeping: fused Adam step'}
        host = {reason: count for reason, count in receipt['host'].items()
                if count and reason not in adam_bookkeeping}
        if cpu or host:
            violations[str(step)] = {'non_scalar_cpu': cpu, 'host': host}
    return violations
