#!/usr/bin/env python3
"""Build production window streams separately from their exact hardware checks.

Dyadic, sparse dX weights make the Torch CPU oracle exact despite BFP16 and
per-tap BF16 rounding. Every K phase contributes nonzero bits. Pool uses
repeated maxima and checks both local index tie-breaking and device zeros.
"""
import argparse
from pathlib import Path

import numpy as np

from generic_streams import prepare, Session
import conv3x3w_host as host

CASES = {
    'vgg-k4-h32': (8, 32, 256, False),
    'vgg-k8-h16': (8, 16, 512, False),
    'vgg-k8-h8': (8, 8, 512, False),
    'vgg-pool-h64': (8, 64, 128, True),
    'pool-wave-tail': (65, 64, 64, True),
}


def options(case):
    b, h, c, pool = CASES[case]
    wp, _, g = host.geometry(b, h, h)
    if pool:
        compact = b*(h//2+2)**2
        suffix = (((compact+4095)//4096)*4096+host.WIN_ROWS-compact+2047)//2048
        return dict(groups=b, wp=wp, chunks=c//64, in_cin=c, pool=h, pool_compact=max(1,suffix))
    return dict(groups=g, wp=wp, chunks=c//64, srcs=','.join(['2:128']*(c//128)),
                epilogue=128, epi_phases=1)


def grid(t, rows):
    from torch.nn.functional import pad
    packed = pad(t, (1,1,1,1)).permute(0,2,3,1).contiguous().float().numpy().reshape(-1,t.shape[1])
    out = np.zeros((rows,t.shape[1]), np.uint16)
    out[:len(packed)] = host.bf16_bits(packed)
    return out


def reference(case):
    import torch
    from torch.nn import functional as F
    b, h, c, pool = CASES[case]
    opts = options(case)
    count = b*c*h*h
    x = (torch.arange(count).reshape(b,c,h,h).remainder(11 if pool else 5).float()+1).div_(32).bfloat16()
    if pool:
        y, i = F.max_pool2d(x, 2, 2, return_indices=True)
        local = (((i//h) % 2)*2 + (i % 2)).bfloat16()
        extent = b*(h//2+2)**2+opts['pool_compact']*2048
        want = grid(torch.cat((y,local),dim=1), extent)
        x = grid(x,b*(h+2)**2)
        params = np.concatenate([host.prologue_object(np.ones(64), np.zeros(64), 1, b,h,h)]*(c//64))
        return {'x0':x, 'b':params, 'want':want}
    w = torch.zeros((128,c,3,3),dtype=torch.float32)
    out_c = torch.arange(128)
    for k in range(c//64):
        w[out_c,k*64+out_c%64,1,1] = (k%3+1)/16
        w[out_c,k*64+out_c%64,0,2] = 1/32
    saved = (torch.arange(b*128*h*h).reshape(b,128,h,h).remainder(7).float()-3).div_(8).bfloat16()
    # The largest numerator is <256 at denominator 1024 for the
    # phase partials in these cases, so no tap/phase changes the rounding.
    dx = F.conv2d(x.float(), w, padding=1)
    want = torch.where(saved>0,dx,dx/4).bfloat16()
    rows = opts['groups']*2048
    offset = h+3
    extent = rows+host.WIN_ROWS
    values = {f'x{k}':grid(x[:,k*128:(k+1)*128],extent) for k in range(c//128)}
    epi = host.prologue_object(np.ones(64),np.zeros(64),0.25,b,h,h)
    epi[4096:8192] = epi[:4096]
    values.update(b=np.concatenate((host.pack_weights(w.numpy(), c//64), epi)),
        xe=grid(saved,extent), want=grid(want, rows+offset)[offset:])
    return values


def same_bits(actual, expected):
    np.testing.assert_array_equal(actual.reshape(expected.shape), expected, err_msg='BF16 bits (including pads/indices)')


def run(case, stream, arrays):
    session = Session({case:stream})
    program = session.program(case)
    def upload(a):
        bo = program.bo(a.nbytes)
        program.put(bo,a)
        return bo,0
    inputs = [upload(arrays[k]) for k in sorted(arrays) if k.startswith('x') and k!='xe']
    want = arrays['want']
    output = program.bo(want.nbytes)
    program.put(output,np.full(want.shape,0x7fc1,np.uint16))
    targets = {0:inputs, 1:[upload(arrays['b'])], 2:[(output,0)]}
    if 'xe' in arrays:
        # Leave the device-private C carry uninitialized and unread by host.
        targets[2].append((program.bo(want.nbytes),0))
        targets[3] = [upload(arrays['xe'])]
        targets[4] = [(program.bo(32*8192*2),0)]
    program.dispatch(program.words(stream,targets,inputs[0][0]),inputs[0][0],timeout_ms=10000)
    same_bits(program.get(output,want.size),want)
    print(f'PASS {case}: {want.size} exact BF16 words',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--out', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--reference-only', action='store_true')
    modes.add_argument('--build-only', action='store_true')
    modes.add_argument('--run-only', action='store_true')
    a = parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    file = a.out/f'{a.case}.npz'
    info = a.out/f'{a.case}.stream'
    if a.reference_only or a.build_only:
        np.savez(file,**reference(a.case))
    if a.build_only:
        stream = prepare({a.case:{a.case:options(a.case)}},jobs=1)[a.case]
        info.write_text(f'{stream.directory}\n{stream.key}\n')
    if a.run_only:
        from generic_streams import Stream
        directory,key = info.read_text().splitlines()
        with np.load(file) as arrays:
            run(a.case,Stream(Path(directory),key),arrays)
