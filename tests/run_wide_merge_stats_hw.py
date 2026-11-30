#!/usr/bin/env python3
"""Check a three-source wide narrow convolution with attached BN statistics."""
import argparse
import copy
import os

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ['XDNA_LAZY_GRAPH'] = '1'

import torch
from torch import nn
from torch.nn import functional as F
import xdna_train
from npu_tolerance import within


class MergeStats(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.right = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.conv = nn.Conv2d(96, 32, 3, padding=1)
        self.norm = nn.BatchNorm2d(32)

    def forward(self, a, b):
        joined = torch.cat((F.interpolate(self.left(a), scale_factor=2), self.right(b)), dim=1)
        raw = self.conv(joined)
        return raw, self.norm(raw).relu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, choices=(32, 96), action='append', default=[])
    args = parser.parse_args()
    from xdna_train.device import _C
    torch.set_num_threads(4)
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    for width in args.width or (96, 32):
        torch.manual_seed(0)
        model = MergeStats()
        inputs = (torch.randn(8, 3, width // 2, width // 2), torch.randn(8, 3, width, width))
        fp32 = copy.deepcopy(model)(*inputs)
        bf_inputs = tuple(t.bfloat16() for t in inputs)
        bf16 = copy.deepcopy(model).bfloat16()(*bf_inputs)
        dev = model.to('xdna', torch.bfloat16)
        dev_inputs = tuple(t.to('xdna') for t in bf_inputs)
        _C.record_program_streams(True)
        try:
            got = dev(*dev_inputs)
            xdna_train.synchronize()
        finally:
            streams = _C.record_program_streams(False)
        key_shape = f'_w{width + 2}_c3_s1x64-1x64-1x64_t2-1-0-0-0_p_n_b'
        assert any(key_shape in stream['key'] for entry in streams for stream in entry['streams']), streams
        for name, actual, b, f in zip(('conv', 'norm_relu'), got, bf16, fp32):
            ok, error, bound = within(actual.detach().cpu(), b.detach(), f.detach())
            print(f'W{width} {name}: {"OK" if ok else "FAIL"} {error:.6g}/{bound:.6g}', flush=True)
            assert ok, (width, name, error, bound)


if __name__ == '__main__':
    main()
