#!/usr/bin/env python3
"""Check direct Float out= publication, including an odd-size alias and tail."""
import argparse
from pathlib import Path
import os

os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('XDNA_LAZY_GRAPH', '1')

import torch
import xdna_train
from xdna_train.device import _C


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--legacy', action='store_true')
    args = parser.parse_args()
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    args.output.mkdir(parents=True, exist_ok=True)
    for n in (259, 155520):
        for sample, value in enumerate((-1.75, 0.0, -0.0, 1.125)):
            seed = torch.tensor(value, dtype=torch.float32)
            src = seed.to('xdna').expand(n)
            out = torch.full((n,), 99.0, device='xdna')
            alias = out.view(n, 1)
            divisor = torch.tensor(n, dtype=torch.long)
            want = torch.div(seed.expand(n), divisor)
            xdna_train.synchronize()
            _C.record_program_streams(True)
            try:
                result = torch.div(src, divisor, out=out)
                xdna_train.synchronize()
            finally:
                streams = _C.record_program_streams(False)
            keys = [s['key'] for submission in streams for s in submission['streams']]
            assert result is out
            actual = alias.cpu().flatten()
            torch.save(dict(seed=seed, wanted=want, actual=actual, streams=streams), args.output / f'{n}-{sample}.pt')
            if not args.legacy:
                assert f'float_elementwise:div_out_{n}' in keys, keys
                assert not any('rowcopy_' in key for key in keys), keys
            torch.testing.assert_close(actual.view(torch.int32), want.view(torch.int32), rtol=0, atol=0)
        print(n, 'out= alias and signed-zero payload bit-exact', keys, flush=True)


if __name__ == '__main__':
    main()
