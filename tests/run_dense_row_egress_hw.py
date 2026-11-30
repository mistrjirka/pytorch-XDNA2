#!/usr/bin/env python3
"""Dense Linear results reach 1x1-grid window readers as rows, not via a
separate compact-to-raster copy.

Linear -> ReLU * mask -> Linear, forward and backward, at odd widths. The mask
is an ordinary compact input and may still need its own ingress; the two
Linear results (forward activation and the dX gradient) must not. Numerics use
the shared NPU accuracy rule against CPU bf16/fp32 references.
"""
import os
import sys
os.environ.setdefault('XDNA_STREAMING_LINEAR', '1')

import torch
import torch.nn.functional as F
import xdna_train
from xdna_train.device import _C
from npu_tolerance import within


def compact_copies(records):
    return sum(record.get('phase') == 'npu_compact_copy_raster' for record in records)


def model(x, w1, b1, w2, b2, mask):
    h = F.linear(x, w1, b1)
    return F.linear(torch.relu(h) * mask, w2, b2)


def run(batch, k, hidden, out):
    torch.manual_seed(1000 * batch + hidden)
    x = torch.randn(batch, k)
    w1, b1 = torch.randn(hidden, k) / k ** 0.5, torch.randn(hidden) * 0.1
    w2, b2 = torch.randn(out, hidden) / hidden ** 0.5, torch.randn(out) * 0.1
    mask = (torch.rand(batch, hidden) > 0.5).float() * 2
    dy = torch.randn(batch, out)

    def reference(dtype):
        args = [t.detach().to(dtype).clone().requires_grad_(i in (0, 1, 3)) for i, t in enumerate((x, w1, b1, w2, b2, mask))]
        y = model(*args)
        y.backward(dy.to(dtype))
        return y.detach(), args[0].grad, args[1].grad, args[3].grad

    fp32, bf16 = reference(torch.float32), reference(torch.bfloat16)
    device = [t.detach().bfloat16().to('xdna').requires_grad_(i in (0, 1, 3))
              for i, t in enumerate((x, w1, b1, w2, b2, mask))]
    _C.record_program_streams(True)
    try:
        y = model(*device)
        y.backward(dy.bfloat16().to('xdna'))
        got = (y.detach().cpu(), device[0].grad.cpu(), device[1].grad.cpu(), device[3].grad.cpu())
        xdna_train.synchronize()
    finally:
        records = _C.record_program_streams(False)
    phases = [record.get('phase') for record in records]
    copies = compact_copies(records)
    print(f'B{batch} K{k} H{hidden} O{out}: compact copies {copies}; phases {phases}', flush=True)
    assert 'npu_dense_linear' in phases, ('dense Linear did not run on the NPU', phases)
    # Only the compact mask (forward and its backward use) may need ingress.
    assert copies <= 2, ('dense results still go through compact_copy_raster', phases)
    for name, g, b, f in zip(('y', 'dx', 'dw1', 'dw2'), got, bf16, fp32):
        ok, error, bound = within(g, b, f)
        assert ok, (name, batch, hidden, error, bound)
    return copies


def main():
    xdna_train.register_xdna_device()
    cases = [(3, 129, 1000, 65), (8, 256, 129, 130)]
    if '--case' in sys.argv:
        cases = [cases[int(sys.argv[sys.argv.index('--case') + 1])]]
    for case in cases:
        run(*case)
    print('DENSE ROW EGRESS OK', flush=True)


if __name__ == '__main__':
    main()
