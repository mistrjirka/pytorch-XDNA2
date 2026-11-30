#!/usr/bin/env python3
"""Exercise the U-Net BCE loss stream without compiling the whole network."""
import argparse
import json
import os
from pathlib import Path

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1')

import torch
import torch.nn.functional as F
from npu_tolerance import within
from zoo_observations import tensor_hash


def run(output, batch):
    import xdna_train
    from xdna_train.device import _C

    rng = torch.Generator().manual_seed(17 + batch)
    logits = torch.randn(batch, 1, 96, 96, generator=rng)
    labels = torch.randint(2, logits.shape, generator=rng).float()

    def evaluate(x, y):
        loss = F.binary_cross_entropy_with_logits(x.float(), y)
        dx, = torch.autograd.grad(loss, (x,))
        return loss, dx

    refs_path = output / f'{batch}-cpu.pt'
    if not refs_path.exists():
        refs = tuple(tuple(t.detach() for t in evaluate(logits.to(dtype, copy=True).requires_grad_(), labels))
                     for dtype in (torch.bfloat16, torch.float32))
        torch.save(refs, refs_path)
    bf16, fp32 = torch.load(refs_path, weights_only=True)
    x = logits.to('xdna', torch.bfloat16).requires_grad_()
    y = labels.to('xdna')
    ops = ('aten::log_sigmoid_forward', 'aten::mean')
    for iteration in range(3):
        print(f'BCE_CASE batch={batch} iteration={iteration}', flush=True)
        _C.reset_fallback_stats()
        _C.record_program_streams(True)
        with xdna_train.lazy_graph_capture() as graph:
            result = evaluate(x, y)
        xdna_train.synchronize()
        streams = _C.record_program_streams(False)
        fallbacks = dict(_C.fallback_stats())
        placements = dict(_C.host_placement_stats())
        actual = tuple(t.detach().cpu() for t in result)
        checks = {}
        for name, a, b, f in zip(('loss', 'dx'), actual, bf16, fp32, strict=True):
            ok, error, bound = within(a, b, f)
            checks[name] = dict(ok=ok, error=error, bound=bound, sha256=tensor_hash(a))
            if not ok:
                torch.save(a, output / f'{batch}-{iteration}-{name}-failure.pt')
        receipt = dict(native=_C.__name__, batch=batch, elements=x.numel(), iteration=iteration, graph=graph,
                       streams=streams, fallbacks=fallbacks, placements=placements, checks=checks,
                       cpu_reference=refs_path.name)
        (output / f'{batch}-{iteration}.json').write_text(json.dumps(receipt, indent=2) + '\n')
        keys = [s['key'] for record in streams for s in record['streams']]
        assert any(k.startswith('float_sigmoid:') for k in keys), keys
        assert any(k.startswith('float_mean:') for k in keys), keys
        assert not {k: v for k, v in fallbacks.items() if k in ops and v['calls']}, fallbacks
        assert not {k: v for k, v in placements.items() if k.startswith(ops) and v}, placements
        assert all(check['ok'] for check in checks.values()), checks
        print(f'BCE_PASS batch={batch} iteration={iteration}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    import xdna_train
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    for batch in (8, 16):
        run(args.output, batch)


if __name__ == '__main__':
    main()
