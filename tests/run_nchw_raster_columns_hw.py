#!/usr/bin/env python3
"""Compact NCHW -> raster copy on column workers, exact through a real conv.

A host-uploaded compact image enters a 3x3 convolution with padding 1 that
reads the copy's whole raster, halo included. The window engine quantizes
its operands, so the conv is not an exact oracle for the copy. Instead an
A/B check: `--save` on a reference design stores the outputs, and
`--compare` requires bit-identical outputs from the design under test
(the conv is deterministic and its input is exactly the copied raster).
Root owns preparation and hardware execution. No imports/device work before main.
"""
from pathlib import Path
import argparse
import json
import os

# name: (batch, channels, height, width)
CASES = {
    'vgg_b1': (1, 3, 128, 128),
    'vgg_b8': (8, 3, 128, 128),
    'b2_c64_odd_rows': (2, 64, 37, 16),
    'b3_c130': (3, 130, 7, 7),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--save', type=Path)
    mode.add_argument('--compare', type=Path)
    args = parser.parse_args()
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='1')
    import torch
    import torch.nn.functional as F
    import xdna_train
    from xdna_train.device import _C
    torch.set_num_threads(4); xdna_train.register_xdna_device(); xdna_train.set_npu_mode(2)
    report = {}
    for name, (b, c, h, w) in CASES.items():
        g = torch.Generator().manual_seed(b * 1000 + c)
        # One exponent: the window engine's block-shared-exponent operands
        # hold +-(1 + k/128) exactly, so the identity conv is lossless.
        x = ((1 + torch.randint(0, 128, (b, c, h, w), generator=g).to(torch.float32) / 128)
             * torch.where(torch.rand(b, c, h, w, generator=g) < .5, -1., 1.)).to(torch.bfloat16)
        weight = (torch.randn(c, c, 3, 3, generator=g) / 8).to(torch.bfloat16)
        cpu_before = xdna_train.mapped_cpu_stats()
        _C.record_program_streams(True)
        y = F.conv2d(x.to('xdna'), weight.to('xdna'), padding=1)
        xdna_train.synchronize()
        records = _C.record_program_streams(False)
        cpu_after = xdna_train.mapped_cpu_stats()
        crossings = {n: e.get('calls', 0) - cpu_before.get(n, {}).get('calls', 0) for n, e in cpu_after.items()
                     if (n.startswith('aten::') or 'cpu_mapped' in n)
                     and e.get('calls', 0) > cpu_before.get(n, {}).get('calls', 0)}
        keys = [s['key'] for r in records for s in r['streams']]
        copies = [k for k in keys if 'halfword_copy' in k and '_n_' in k.replace(':', '_')]
        report[name] = dict(keys=keys, crossings=crossings)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        assert not crossings, (name, 'conv input ran on the CPU', crossings)
        assert copies, (name, 'no device NCHW raster copy', keys)
        if name in ('vgg_b8','b3_c130'):
            assert len(copies) == 1, (name, 'copies did not share one bounded replay', copies)
        if name == 'b3_c130':
            assert copies[0].split('_')[-2] == '2', (name, 'planes did not share one replay', copies)
        actual = y.cpu()
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            torch.save(actual, args.save / f'{name}.pt')
            print(f'{name}: saved reference; {len(copies)} NCHW copies', flush=True)
            continue
        reference = torch.load(args.compare / f'{name}.pt')
        diff = actual.view(torch.int16) != reference.view(torch.int16)
        assert not diff.any(), (name, int(diff.sum()), 'differences from the reference design; first', diff.nonzero()[:4].tolist())
        print(f'{name}: B{b} C{c} {h}x{w} bit-identical to the reference design; {len(copies)} NCHW copies', flush=True)
    print('NCHW raster columns:', 'reference saved' if args.save else 'all cases bit-identical PASS', flush=True)


if __name__ == '__main__':
    main()
