#!/usr/bin/env python3
"""Verify BN row diagnostics leave the conv→BN→conv-bias route unchanged."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('XDNA_LAZY_GRAPH', '1')

import torch
from torch import nn
import xdna_train
from xdna_train.device import _C


def conv_dy_hook(result, name):
    def hook(_module, _args, output):
        output.register_hook(lambda dy: result.__setitem__(name, dy))
    return hook


def run(enabled):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
    model.to('xdna', torch.bfloat16)
    x = torch.randn(8, 3, 96, 96).bfloat16().to('xdna')
    dy = (torch.randn(8, 32, 96, 96) / 96**2).bfloat16().to('xdna')
    values = {}
    handles = []
    if enabled:
        handles = [model[i].register_forward_hook(conv_dy_hook(values, label))
                   for i, label in ((0, 'conv_dy'), (1, 'bn_dy'))]
        handles.append(model[1].register_forward_pre_hook(lambda _mod, args: values.__setitem__('bn_x', args[0])))
    _C.record_bn_rows(enabled)
    _C.record_program_streams(True)
    try:
        output = model(x)
        output.backward(dy)
        xdna_train.synchronize()
    finally:
        streams = _C.record_program_streams(False)
        rows = _C.record_bn_rows(False)
        for handle in handles:
            handle.remove()
    assert len(rows) == int(enabled), len(rows)
    gradients = {name: param.grad.cpu() for name, param in model.named_parameters()}
    if enabled:
        _, x_storage, dx_storage, captured_x, captured_dy, captured_dx = rows[0]
        assert x_storage == values['bn_x'].untyped_storage()._cdata
        assert dx_storage == values['conv_dy'].untyped_storage()._cdata
        for got, want in ((captured_x, values['bn_x']), (captured_dy, values['bn_dy']), (captured_dx, values['conv_dy'])):
            torch.testing.assert_close(got, want.cpu(), rtol=0, atol=0)
    keys = [(s['phase'], [v['key'] for v in s['streams']]) for s in streams]
    assert any('_bn_dx' in key for _, stage in keys for key in stage), keys
    return keys, dict(output=output.cpu(), **gradients), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    before_keys, before, _ = run(False)
    after_keys, after, rows = run(True)
    torch.save(dict(before_keys=before_keys, before=before, after_keys=after_keys, after=after, rows=rows), args.output)
    assert before_keys == after_keys, (before_keys, after_keys)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    print('identical outputs, gradients and dispatch keys/counts:', len(before_keys), before_keys, flush=True)


if __name__ == '__main__':
    main()
