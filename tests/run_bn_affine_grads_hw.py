#!/usr/bin/env python3
"""BatchNorm affine gradients with a direct block and replayed blocks.

The device narrow (sum-B tail -> FP32 frame -> BF16 result) must be bound for
a single block, not only for replayed blocks. Unbound, it ran on scratch and
left the gradient tensors uninitialized (StyleNet NaN after a few steps).
Wide cases also catch a transport error where each two-frame pair publishes
its second frame twice despite correct per-block FP32 coefficient tails.
Every gradient is checked with npu_tolerance.within against CPU bf16 / fp32.

Run with PYTHONPATH=<repo>.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ['XDNA_LAZY_GRAPH'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmarks'))
sys.path.insert(0, str(ROOT / 'tests'))
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train
from npu_tolerance import within
from style_net import ConvBlock

CASES = {
    'conv64-conv128s2': lambda: nn.Sequential(ConvBlock(3, 64), ConvBlock(64, 128, 2)),
    'conv64-head1x1': lambda: nn.Sequential(ConvBlock(3, 64), nn.Conv2d(64, 3, 1)),
}


def grads(net, x, y):
    net.zero_grad()
    F.l1_loss(net(x).float(), y.float()).backward()
    return {name: p.grad.detach().cpu().float() for name, p in net.named_parameters()}


def wide_norm_grads(model, x, dy):
    model(x).backward(dy)
    return {name: p.grad.detach().cpu().float() for name, p in model.named_parameters()}


def check_wide_norm(channels, width):
    # Identical physical block width; C128 is direct, C256/C512 replay.
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                          nn.BatchNorm2d(channels), nn.ReLU())
    x = torch.randn(32, channels, width, width)
    dy = torch.randn_like(x)
    fp32 = wide_norm_grads(copy.deepcopy(model), x, dy)
    xb, db = x.bfloat16(), dy.bfloat16()
    bf16 = wide_norm_grads(copy.deepcopy(model).bfloat16(), xb, db)
    xdna_train.reset_mapped_cpu_stats()
    got = wide_norm_grads(model.to('xdna', torch.bfloat16), xb.to('xdna'), db.to('xdna'))
    assert xdna_train.executor_cost_stats().get('npu_chain.bwd_prepare', {}).get('dispatch_pieces', 0) > 0
    results = []
    for key in ('1.weight', '1.bias'):
        passed, error, bound = within(got[key], bf16[key], fp32[key])
        print(f'BN C{channels} {key}: {"OK" if passed else "FAIL"}, {error:.5g}/{bound:.5g}', flush=True)
        results.append(passed)
    return all(results)


def main():
    torch.set_num_threads(4)
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    ok = True
    for case, build in CASES.items():
        torch.manual_seed(0)
        net = build()
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(40, 3, 36, 36, generator=generator)
        with torch.no_grad():
            y = torch.rand(net(x).shape, generator=generator)
        fp32 = grads(copy.deepcopy(net), x, y)
        bf16 = grads(copy.deepcopy(net).bfloat16(), x.bfloat16(), y.bfloat16())
        got = grads(net.to('xdna', torch.bfloat16), x.bfloat16().to('xdna'), y.bfloat16().to('xdna'))
        for name in fp32:
            passed, error, bound = within(got[name], bf16[name], fp32[name])
            ok &= passed
            print(f"{case} {name}: {'OK' if passed else 'FAIL'} error {error:.4g} bound {bound:.4g}", flush=True)
    for channels, width in ((128, 4), (256, 4), (512, 2)):
        ok = check_wide_norm(channels, width) and ok
    print('BN AFFINE GRADS OK' if ok else 'BN AFFINE GRADS FAILED', flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
