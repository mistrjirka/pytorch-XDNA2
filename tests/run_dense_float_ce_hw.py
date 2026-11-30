#!/usr/bin/env python3
"""Verify resident BF16 dense -> FP32 cross-entropy and its backward."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_STREAMING_LINEAR='1')

import torch
import torch.nn.functional as F
from npu_tolerance import within
from zoo_observations import tensor_hash


def run(output, rows):
    import xdna_train
    from xdna_train.device import _C

    k, classes = 256, 100
    rng = torch.Generator().manual_seed(404 + rows)
    inputs = (torch.randn(rows, k, generator=rng), torch.randn(classes, k, generator=rng) / k**.5)
    labels = (torch.arange(rows) * 17 + 3) % classes

    def args(dtype, device):
        return tuple(t.to(device, dtype).requires_grad_() for t in inputs)

    def forward_backward(x, w, target):
        logits = F.linear(x, w).float()
        loss = F.cross_entropy(logits, target)
        dx, dw = torch.autograd.grad(loss, (x, w))
        return logits, loss, dx, dw

    names = ('fp32_logits', 'fp32_loss', 'dx', 'dw')
    refs_path = output / f'{rows}-cpu.pt'
    if not refs_path.exists():
        refs = tuple(tuple(t.detach() for t in forward_backward(*args(dtype, 'cpu'), labels))
                     for dtype in (torch.bfloat16, torch.float32))
        torch.save(refs, refs_path)
    bf16, fp32 = torch.load(refs_path, weights_only=True)
    x, w = args(torch.bfloat16, 'xdna')
    target = labels.to('xdna')
    for iteration in range(3):
        print(f'CE_CASE rows={rows} iteration={iteration}', flush=True)
        xdna_train.reset_mapped_cpu_stats()
        _C.record_program_streams(True)
        with xdna_train.lazy_graph_capture() as graph:
            result = forward_backward(x, w, target)
        xdna_train.synchronize()
        streams = _C.record_program_streams(False)
        fallbacks = xdna_train.mapped_cpu_stats()
        actual = tuple(t.detach().cpu() for t in result)
        checks = {}
        for name, a, b, f in zip(names, actual, bf16, fp32, strict=True):
            ok, error, bound = within(a, b, f)
            checks[name] = dict(ok=ok, error=error, bound=bound, sha256=tensor_hash(a))
            if not ok:
                torch.save(a, output / f'{rows}-{iteration}-{name}-failure.pt')
        keys = [s['key'] for record in streams for s in record['streams']]
        phases = Counter(record['phase'] for record in streams)
        receipt = dict(native=_C.__name__, rows=rows, classes=classes, iteration=iteration, graph=graph,
                       streams=streams, fallbacks=fallbacks, checks=checks, cpu_reference=refs_path.name)
        (output / f'{rows}-{iteration}.json').write_text(json.dumps(receipt, indent=2) + '\n')
        assert phases['npu_dense_linear'], keys
        assert phases['npu_float_ce'] == 4, keys
        assert sum(k.startswith('float_ce_log:rows') for k in keys) == 2, keys
        assert sum(k.startswith('float_ce_nll:nll') for k in keys) == 2, keys
        assert sum(k.startswith('float_reduce:cast_') for k in keys) == 2, keys
        assert not {op: stats for op, stats in fallbacks.items()
                    if op.startswith('aten::') and stats.get('non_scalar_calls')}, fallbacks
        assert all(check['ok'] for check in checks.values()), checks
        print(f'CE_PASS rows={rows} iteration={iteration}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    for rows in (8, 64):
        run(args.output, rows)


if __name__ == '__main__':
    main()
