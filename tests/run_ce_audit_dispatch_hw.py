"""Native lazy-dispatch checks for sharded CE sweeps and indexed weighted NLL."""
import argparse
import os
from pathlib import Path

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1')
import torch
import torch.nn.functional as F
from npu_tolerance import within
import xdna_train
from xdna_train.device import _C


def check(out, name, x, op, forward_key, backward_key):
    seed = torch.Generator().manual_seed(44)
    dy = torch.randn(x.shape, generator=seed).bfloat16() if name != 'indexed' else None

    def evaluate(device, dtype):
        value = x.to(device, dtype).requires_grad_(True)
        gradient = None if dy is None else dy.to(device, dtype)
        y = op(value)
        dx = torch.autograd.grad(y, value, gradient)[0]
        # Materialize the consumer first so its producer is still captured.
        readback = dx.detach().cpu()
        return y.detach().cpu(), readback

    fp32 = evaluate('cpu', torch.float32)
    bf16 = evaluate('cpu', torch.bfloat16)
    _C.record_program_streams(True)
    npu = evaluate('xdna', x.dtype)
    streams = _C.record_program_streams(False)
    torch.save(dict(x=x, dy=dy, cpu_fp32=fp32, cpu_bf16=bf16, npu=npu, streams=streams), out / f'{name}.pt')
    keys = [s['key'] for r in streams for s in r['streams']]
    assert forward_key in keys and backward_key in keys, keys
    for actual, b, f in zip(npu, bf16, fp32, strict=True):
        ok, error, bound = within(actual, b, f)
        assert ok, (name, error, bound)
    print(f'{name}: strict forward/backward parity and both device streams', flush=True)


def main(out, case):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    if case != 'indexed':
        seed = torch.Generator().manual_seed(31)
        rows, classes = (33, 2050) if case == 'sweeps' else (67, 100)
        x = torch.randn((rows, classes), generator=seed).bfloat16()
        key = f'float_ce_log:{case}{rows}x{classes}x1'
        check(out, case, x, lambda z: F.log_softmax(z, dim=1), key, key+'x1')
        return
    rows, classes = 1901, 16385
    labels = (torch.arange(rows) * 8191) % classes
    labels[::97] = -100
    weights = 1 + torch.arange(classes).remainder(16).float() / 32
    x = -(torch.arange(classes).remainder(64).float() / 32 + 1).expand(rows, -1).contiguous()
    torch.save(dict(labels=labels, weights=weights), out / 'indexed-inputs.pt')
    check(out, 'indexed', x, lambda z: F.nll_loss(z, labels.to(z.device), weights.to(z.device, z.dtype), reduction='sum'),
          'float_ce_nll:nll_indexed1901x16385x6x-100', 'float_ce_nll:nll_indexed1901x16385x22x-100')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('case', choices=('rows', 'sweeps', 'indexed'))
    args = parser.parse_args()
    main(args.output, args.case)
