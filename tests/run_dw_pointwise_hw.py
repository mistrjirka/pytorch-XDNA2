#!/usr/bin/env python3
"""Test the exact arithmetic fragment on 32 AIE2P workers (no dW binding)."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pyxrt

from generic_streams import Program, Stream


def narrow(value):
    bits = value.view(np.uint32)
    normal = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16
    return np.where((bits & 0x7fffffff) > 0x7f800000, 0x7fc0, normal).astype(np.uint16)


def widen(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def oracle(x, scale, shift, mode):
    with np.errstate(all='ignore'):
        result = np.add(np.multiply(widen(x),scale.view(np.float32),dtype=np.float32),
                        shift.view(np.float32),dtype=np.float32)
        a = widen(narrow(result))
        if mode == 'relu':
            a = np.where(a < 0,np.float32(0),a)
        else:
            a = np.multiply(a,np.where(a > 0,np.float32(1),np.float32(0.2)),dtype=np.float32)
        return narrow(a)


def data(n):
    rnd = np.random.default_rng(17261+n)
    x = rnd.integers(0,65536,(n,16),dtype=np.uint16)
    scale = rnd.integers(0,2**32,(n,16),dtype=np.uint32)
    shift = rnd.integers(0,2**32,(n,16),dtype=np.uint32)
    scale[:n//4] = np.clip(scale[:n//4].view(np.float32),-32,32).view(np.uint32)
    shift[n//4:n//2] = (np.negative(widen(x[n//4:n//2]) * scale[n//4:n//2].view(np.float32))).view(np.uint32)
    x[0,:2] = (0x3f80,0x8000)
    scale[0,:2] = np.array([1+1/512,1],np.float32).view(np.uint32)
    shift[0,:2] = np.array([3/1024,0],np.float32).view(np.uint32)
    edges = np.array([0,0x80000000,1,0x80000001,0x007fffff,0x00800000,0x80800000,0x3f800000,
                      0xbf800000,0x7f7fffff,0x7f800000,0xff800000,0x7f800001,0xffd00000],np.uint32)
    i = len(edges)
    x[1:i+1,:i] = (edges[:,None] >> 16).astype(np.uint16)
    scale[1:i+1,:i] = edges[None,:]
    shift[1:i+1,:i] = np.flip(edges)[None,:]
    packet = np.zeros((n,192),np.uint8)
    packet[:,:32] = x.view(np.uint8)
    packet[:,64:128] = scale.view(np.uint8)
    packet[:,128:] = shift.view(np.uint8)
    return packet,x,scale,shift


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('images',type=Path)
    ap.add_argument('receipt',type=Path)
    args = ap.parse_args()
    device = pyxrt.device(0)
    summary = {}
    for mode in ('relu','leaky'):
        root = args.images/mode
        program = Program(pyxrt,device,root)
        for visits in (1,8):
            with np.errstate(all='ignore'):
                packet,x,a,b = data(visits*32*16)
            expected = oracle(x,a,b,mode)
            assert tuple(expected[0,:2]) == (0x3f81,0)
            src, dst = program.bo(packet.nbytes),program.bo(expected.nbytes)
            program.put(src,packet)
            words = program.words(Stream(root,f'pointwise_{visits}'),{0:[(src,0)],2:[(dst,0)]},src)
            instructions = program.bo(words.nbytes,instruction=True)
            program.put(instructions,words)
            elapsed = []
            for step in range(3):
                print(mode,visits,step,flush=True)
                start=time.perf_counter_ns()
                status=program.kernel(3,instructions,len(words),*([src]*5)).wait(20000)
                elapsed.append(time.perf_counter_ns()-start)
                if status != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                    raise RuntimeError(f'exact dW pointwise dispatch failed: {status}')
            actual=program.get(dst,expected.size).reshape(expected.shape)
            idx=np.flatnonzero(actual.ravel() != expected.ravel())
            if idx.size:
                bad=idx[:32]
                np.save(args.receipt.parent/f'{mode}-{visits}-first-difference.npy',
                        np.stack([v.ravel()[bad].astype(np.uint32) for v in (x,a,b,actual,expected)]))
                raise AssertionError((mode,visits,idx.size,idx[:8]))
            summary[f'{mode}-{visits}'] = dict(sha256=hashlib.sha256(actual).hexdigest(),workers=32,
                ns=elapsed,ns_per_value=np.mean(elapsed[1:])/expected.size,words=len(words))
            args.receipt.write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    main()
