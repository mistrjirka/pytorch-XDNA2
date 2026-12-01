#!/usr/bin/env python3
"""Strict native guarded spatial forward and dX through a real captured graph."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
import xdna_train
from npu_tolerance import within


class Model(torch.nn.Module):
    def __init__(self, bias=False):
        super().__init__()
        self.stem = torch.nn.Conv2d(64, 32, 3, padding=1, bias=False)
        self.spatial = torch.nn.Conv2d(32, 32, 4, bias=bias)
        self.suffix = torch.nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.requires_grad_(False)
        # Identity K3 coefficients isolate the spatial pass. Doubling the
        # operand publishes an ordinary NPU raster at a known event.
        for layer in (self.stem, self.suffix):
            layer.weight.zero_()
            for i in range(32):
                layer.weight[i, i, 1, 1] = 1

    def forward(self, x, suffix):
        y = self.stem(x)
        spatial = self.spatial(y + y)
        return self.suffix(spatial) if suffix else spatial


def forward_backward(model, x, dy):
    if dy is None:
        return (model(x, False),)
    x.requires_grad_()
    y = model(x, True)
    params = (p for p in (model.spatial.weight, model.spatial.bias) if p is not None and p.requires_grad)
    return (y, *torch.autograd.grad(y, (x, *params), dy))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('size', type=int, choices=(13, 29, 63))
    p.add_argument('--dx', action='store_true')
    p.add_argument('--dw', action='store_true')
    p.add_argument('--bias', action='store_true')
    a = p.parse_args()
    if (a.dw or a.bias) and not a.dx:
        p.error('--dw and --bias require --dx to test the joint gradient event')
    torch.manual_seed(7)
    torch.set_num_threads(4)
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    from xdna_train.device import _C

    model = Model(bias=a.bias)
    model.spatial.weight.requires_grad_(a.dw)
    if a.bias:
        model.spatial.bias.requires_grad_(True)
    rng = torch.Generator().manual_seed(7)
    x = (torch.randint(-8, 9, (2, 64, a.size, a.size), generator=rng).float() / 32).bfloat16()
    size = a.size - 3
    dy = (torch.randint(-8, 9, (2, 32, size, size), generator=rng).float() / 32).bfloat16() if a.dx else None
    bf = forward_backward(deepcopy(model).bfloat16(), x.detach(), dy)
    fp = forward_backward(model, x.float(), None if dy is None else dy.float())
    device = deepcopy(model).to('xdna', torch.bfloat16)
    xx, dd = x.to('xdna'), None if dy is None else dy.to('xdna')
    records = []
    for i in range(5):
        _C.reset_fallback_stats()
        xdna_train.reset_mapped_cpu_stats()
        _C.mapped_cpu_timeline()
        _C.record_program_streams(True)
        begin = time.monotonic_ns()
        outputs = forward_backward(device, xx, dd)
        xdna_train.synchronize()
        end = time.monotonic_ns()
        timeline = _C.mapped_cpu_timeline()
        cpu = dict(_C.fallback_stats())
        host = dict(_C.host_placement_stats())
        streams = _C.record_program_streams(False)
        actual = [t.cpu().detach() for t in outputs]
        parity = [within(t, b.detach(), f.detach()) for t, b, f in zip(actual, bf, fp)]
        routes = [s for event in streams for s in event['streams'] if s['family'] in ('spatial_window', 'spatial_window_bias')]
        records.append(dict(wall_ns=end-begin, timeline=timeline, cpu=cpu, host=host, streams=streams,
                            parity=parity, hashes=[sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                                                   for t in actual]))
        a.out.write_text(json.dumps(records, indent=2)+'\n')
        print(i, 'strict', parity, 'spatial routes', len(routes), 'CPU', cpu, 'wall-ms', (end-begin)/1e6, flush=True)
        if not all(ok for ok, _, _ in parity):
            torch.save(dict(actual=actual, bf16=bf, fp32=fp, x=x, dy=dy), a.out.with_suffix('.pt'))
            raise AssertionError(parity)
        assert len(routes) == (2 if a.dx else 1), routes
        assert sum(s['family'] == 'dw_spatial' for event in streams for s in event['streams']) == int(a.dw)
        assert sum(event['phase'] == 'npu_column_bias' for event in streams) == int(a.bias)
        assert not any(v['non_scalar_calls'] for v in cpu.values()), cpu


if __name__ == '__main__':
    main()
