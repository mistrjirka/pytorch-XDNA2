#!/usr/bin/env python3
"""Strict registered spatial forward, dX and canonical dW at dilation 2 and 4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'xdna_train/_designs')]

from conv3x3w_host import atb_shuffle, bf16_bits, bf16_value, bfp16_encode

B, C = 2, 32
SIZES, RATES = (16, 24), (2, 4)
CASES = [(h, d) for h in SIZES for d in RATES]
GUARD_ROWS = 4096


def raster(x):
    n, c, h, w = x.shape
    result = np.zeros((GUARD_ROWS, 64), np.uint16)
    logical = result[:n * (h + 2) * (w + 2)].reshape(n, h + 2, w + 2, 64)
    logical[:, 1:-1, 1:-1, :c] = bf16_bits(x).transpose(0, 2, 3, 1)
    # The window must not depend on zero spatial gutters inside this envelope.
    logical[:, [0, -1], :, :c] = 0x7fff
    logical[:, :, [0, -1], :c] = 0x7fff
    return result


def packet(w):
    pad = np.zeros((3, 3, 64, 128), np.float32)
    pad[:, :, :C, :C] = w.transpose(2, 3, 1, 0)
    return bfp16_encode(atb_shuffle(pad.reshape(-1, 128)))


def refs(out):
    import torch
    from torch.nn import functional as f
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(7)
    for h, dilation in CASES:
        x = (torch.randn((B, C, h, h), generator=rng) / 4).bfloat16()
        g = (torch.randn(x.shape, generator=rng) / 4).bfloat16()
        w = (torch.randn((C, C, 3, 3), generator=rng) / 16).bfloat16()
        directions = {}
        for dtype, precision in ((torch.bfloat16, 'bf16'), (torch.float32, 'fp32')):
            a, b = (t.to(dtype).detach().requires_grad_() for t in (x, w))
            y = f.conv2d(a, b, dilation=dilation, padding=dilation)
            dx, dw = torch.autograd.grad(y, (a, b), g.to(dtype))
            for k, t in (('forward', y), ('dx', dx), ('dw', dw)):
                directions[f'{k}_{precision}'] = t.detach().float().numpy()
        wf = w.float().numpy()
        np.savez(out / f'{h}-{dilation}.npz', x=raster(x.float().numpy()), g=raster(g.float().numpy()),
                 forward=packet(wf), dx=packet(wf.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1]), **directions)


def build(out, weight_gradient):
    from program_catalogue import DilatedDwRequest, ProgramRequest, SpatialWindowRequest
    from program_streams import build_catalogue_stream
    if weight_gradient:
        manifest = {}
        request = ProgramRequest((DilatedDwRequest(),))
        for h, dilation in CASES:
            opts = dict(batch=B,height=h,width=h,dilation=dilation,x_stride=64,dy_stride=64)
            folder,key,_=build_catalogue_stream(out,request,'dw_dilated',opts,keep_prj=True)
            manifest[f'{h}-{dilation}'] = dict(folder=str(folder), key=key)
            print(h,dilation,key,flush=True)
        (out/'streams.json').write_text(json.dumps(manifest,indent=2)+'\n')
        return
    src = out / 'plan.cc'
    src.write_text('''#include "spatial_window.h"
#include <iostream>
int main() {
  int64_t b, h, w, d, guard;
  if (!(std::cin >> b >> h >> w >> d >> guard)) return 1;
  const auto p=spatial_window::make({b,h,w,3,1,d,d},64,guard);
  if (!p) return 2;
  std::cout << p->group_advance << ' ' << p->bands() << ' ' << p->groups << '\\n';
}
''')
    exe = out / 'plan'
    subprocess.run(['c++', '-O2', '-std=c++20', '-I'+str(ROOT / 'xdna_train/_native'),
                    '-I'+str(ROOT / 'xdna_train/_designs'), str(src), '-o', str(exe)], check=True)
    request = ProgramRequest((SpatialWindowRequest(),))
    manifest = {}
    for h, dilation in CASES:
        advance, bands, groups = subprocess.check_output([exe], input=f'{B} {h} {h} {dilation} {GUARD_ROWS}\n', text=True).split()
        opts = dict(batch=B, height=h, width=h, kernel=3, stride=1, padding=dilation, dilation=dilation,
                    in_stride=64, cin=C, cout=C, advance=int(advance), bands=bands)
        folder, key, _ = build_catalogue_stream(out, request, 'spatial_window', opts, keep_prj=True)
        manifest[f'{h}-{dilation}'] = dict(folder=str(folder), key=key, groups=int(groups), opts=opts)
        print(h, dilation, key, flush=True)
    (out / 'streams.json').write_text(json.dumps(manifest, indent=2) + '\n')


def run(out, refs_dir, weight_gradient):
    import pyxrt
    from generic_streams import Program, Stream
    lookup = json.loads((out / 'streams.json').read_text())
    device = pyxrt.device(0)
    program = None
    timings = {}
    for h, dilation in CASES:
        case = f'{h}-{dilation}'
        entry = lookup[case]
        ref = np.load(refs_dir / f'{case}.npz')
        folder = Path(entry['folder'])
        if program is None or program.directory != folder:
            program = Program(pyxrt, device, folder)
        directions = (('dw', 'x', 'g'),) if weight_gradient else (('forward', 'x', 'forward'), ('dx', 'g', 'dx'))
        for direction, source, operand in directions:
            shape = (C,C,3,3) if weight_gradient else (512*entry['groups'],128)
            guard = np.full(shape,0x7fff,np.uint16)
            x, b, y = (program.bo(n) for n in (ref[source].nbytes, ref[operand].nbytes, guard.nbytes))
            program.put(x, ref[source]); program.put(b, ref[operand]); program.put(y, guard)
            words = program.words(Stream(folder, entry['key']), {0:[(x,0)], 1:[(b,0)], 2:[(y,0)]}, x)
            samples, hashes = [], []
            for _ in range(5):
                start=time.perf_counter_ns(); program.dispatch(words,x); samples.append(time.perf_counter_ns()-start)
                raw=program.get(y,guard.size,np.uint16).reshape(shape)
                hashes.append(sha256(raw.tobytes()).hexdigest())
            if weight_gradient:
                got = bf16_value(raw)
                halo = True
            else:
                shaped = raw[:B*(h+2)**2].reshape(B,h+2,h+2,128)
                got = bf16_value(shaped[:,1:-1,1:-1,:C].copy()).transpose(0,3,1,2)
                halo = not np.any(shaped[:, [0, -1]]) and not np.any(shaped[:, :, [0, -1]])
            fp, bf = (ref[f'{direction}_{p}'] for p in ('fp32','bf16'))
            error = float(np.linalg.norm(got-fp)/np.linalg.norm(fp))
            bound = float(3*np.linalg.norm(bf-fp)/np.linalg.norm(fp)+2**-5)
            strict = error <= bound and halo and len(set(hashes)) == 1
            row = dict(strict=strict, error=error, bound=bound, halo=halo, worker_count=32,
                       raw_ns=samples, ns_per_element=statistics.median(samples[1:])/got.size,
                       words=len(words), hashes=hashes)
            key = f'{case}-{direction}'
            timings[key] = row
            (out / 'results.json').write_text(json.dumps(timings, indent=2) + '\n')
            print(key, row, flush=True)
            if not strict:
                np.savez(out / f'{key}-failure.npz', got=got, rows=raw)
                raise RuntimeError(f'{key} failed strict hardware check')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('refs','build','run'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--refs', type=Path)
    parser.add_argument('--weight-gradient', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage=='refs': refs(args.output)
    elif args.stage=='build': build(args.output,args.weight_gradient)
    else: run(args.output,args.refs,args.weight_gradient)
