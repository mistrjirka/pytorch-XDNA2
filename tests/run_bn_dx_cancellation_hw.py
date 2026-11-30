#!/usr/bin/env python3
"""Check training BN dX on identical producer outputs and upstream gradients."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ['XDNA_LAZY_GRAPH'] = '1'

import torch
from torch import nn
from torch.nn import functional as F
import xdna_train
from xdna_train.device import _C
from npu_tolerance import within


def norms(x):
    return x.double().sum(dim=(0, 2, 3)).norm().item()


def case(channels, width, require_prenarrow_bias=False, dump=None):
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    conv = nn.Conv2d(3, channels, 3, padding=1).to('xdna', torch.bfloat16)
    norm = nn.BatchNorm2d(channels)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(channels, generator=generator) + .5)
    gamma = norm.weight.detach().bfloat16()
    beta = norm.bias.detach().bfloat16()
    eps = norm.eps
    norm = norm.to('xdna', torch.bfloat16)
    x = torch.randn(8, 3, width, width, generator=generator).bfloat16().to('xdna')
    dy = torch.randn(8, channels, width, width, generator=generator).bfloat16() / width**2
    dy = dy.bfloat16()
    dev_dy = dy.to('xdna')
    observed = {}
    _C.record_program_streams(True)
    try:
        z = conv(x)
        z.register_hook(lambda dx: observed.__setitem__('dx', dx))
        normalized = norm(z)
        normalized.register_hook(lambda dy: observed.__setitem__('dy', dy))
        normalized.relu().backward(dev_dy)
        xdna_train.synchronize()
    finally:
        streams = _C.record_program_streams(False)
    keys = [stream['key'] for submission in streams for stream in submission['streams']]
    assert any('_kb' in key for key in keys), keys
    z = z.detach().cpu(), observed['dx'].detach().cpu()
    dy = observed['dy'].detach().cpu()

    def cpu(dtype):
        input, weight, bias = (t.to(dtype).detach().requires_grad_() for t in (z[0], gamma, beta))
        y = F.batch_norm(input, None, None, weight, bias, training=True, eps=eps)
        return torch.autograd.grad(y, (input, weight, bias), dy.to(dtype))

    bf16, fp32 = cpu(torch.bfloat16), cpu(torch.float32)
    dx, weight, bias = z[1], norm.weight.grad.cpu(), norm.bias.grad.cpu()
    conv_bias = conv.bias.grad.detach().cpu()
    if dump is not None:
        torch.save(dict(x=z[0], dy=dy, dx=dx, gamma=gamma, beta=beta, weight_grad=weight,
                        bias_grad=bias, conv_bias=conv_bias, cpu_bf16=bf16, cpu_fp32=fp32, streams=streams), dump)
    results = []
    for name, got, b, f in zip(('dx', 'gamma', 'beta'), (dx, weight, bias), bf16, fp32):
        ok, err, bound = within(got, b, f)
        print(f'C{channels} W{width} {name} {ok}: {err:.8g}/{bound:.8g}', flush=True)
        results.append(ok)
    a_sum, b_sum, f_sum = [t.double().sum(dim=(0, 2, 3)).float() for t in (dx, bf16[0], fp32[0])]
    ok, err, bound = within(a_sum, b_sum, f_sum)
    print(f'C{channels} W{width} sum(dx) {ok}: {err:.8g}/{bound:.8g}; '
          f'norms NPU={norms(dx):.8g} BF16={norms(bf16[0]):.8g} FP32={norms(fp32[0]):.8g}', flush=True)
    print('Keys:', *keys, flush=True)
    if require_prenarrow_bias:
        assert any('_kv' in key for key in keys), keys
        limit = max(1e-7, 8 * f_sum.norm().item())
        bias_error = (conv_bias.float()-f_sum).norm().item()
        print(f'pre-narrow bias error {bias_error:.8g}/{limit:.8g}', flush=True)
        return all(results) and bias_error <= limit
    return all(results) and ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channels', type=int, choices=(32, 64, 128, 256), default=32)
    parser.add_argument('--width', type=int, choices=(16, 48, 96), default=96)
    parser.add_argument('--require-prenarrow-bias', action='store_true')
    parser.add_argument('--dump', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    raise SystemExit(0 if case(args.channels, args.width, args.require_prenarrow_bias, args.dump) else 1)


if __name__ == '__main__':
    main()
