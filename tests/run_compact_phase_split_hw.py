#!/usr/bin/env python3
"""Check both fused C3 split drains against the host phase permutation."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from compact_phase_split import CompactPhaseSplit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('images', type=Path)
    ap.add_argument('receipt', type=Path)
    ap.add_argument('--baseline', type=Path, help='verified existing u128 copy-only image directory')
    args = ap.parse_args()
    device = pyxrt.device(0)
    receipt = {}
    for b in (8, 16):
        rng = np.random.default_rng(20261130 + b)
        shape = CompactPhaseSplit(b,128,128)
        logical = rng.integers(0,65536,(b,128,128,3),dtype=np.uint16)
        source = np.zeros((b,130,130,64),np.uint16)
        source[:,1:-1,1:-1,:3] = logical
        # A visible halo that must not cross either drain.
        source[:,0] = source[:,-1] = 0x7fc0
        source[:,:,0] = source[:,:,-1] = 0x7fc0
        phases = logical.reshape(b,64,2,64,2,3).transpose(0,1,3,2,4,5)
        padded = np.zeros((b,66,66,4,64),np.uint16)
        padded[:,1:-1,1:-1,:,:3] = phases.reshape(b,64,64,4,3)
        compact = np.zeros((b,66,66,64),np.uint16)
        compact[:,1:-1,1:-1,:12] = phases.reshape(b,64,64,12)

        def run(directory, key, want_compact):
            program = Program(pyxrt,device,directory)
            src = program.bo(source.nbytes)
            pad = program.bo(padded.nbytes)
            program.put(src,source)
            program.put(pad,np.zeros_like(padded))
            targets = {0:[(src,131*64*2)],2:[(pad,67*256*2)]}
            if want_compact:
                dw = program.bo(compact.nbytes)
                program.put(dw,np.zeros_like(compact))
                targets[3] = [(dw,67*64*2)]
            words = program.words(Stream(directory,key),targets,src)
            instructions = program.bo(words.nbytes,instruction=True)
            program.put(instructions,words)
            timings = []
            for i in range(3):
                print(f'phase split B={b} compact={want_compact} sample={i}',flush=True)
                start = time.perf_counter_ns()
                status = program.kernel(3,instructions,len(words),*([src]*5)).wait(20000)
                timings.append(time.perf_counter_ns()-start)
                if status != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                    raise RuntimeError(f'phase split dispatch failed: {status}')
            results = {}
            for name, bo, expected in [('padded',pad,padded)] + ([('compact',dw,compact)] if want_compact else []):
                actual = program.get(bo,expected.size).reshape(expected.shape)
                if not np.array_equal(actual,expected):
                    bad = np.flatnonzero(actual.ravel()!=expected.ravel())
                    np.save(args.receipt.parent/f'b{b}-{name}-first-differing-words.npy',
                            np.stack((bad[:32],actual.ravel()[bad[:32]],expected.ravel()[bad[:32]])))
                    raise AssertionError((name,b,len(bad),bad[:5]))
                results[name] = hashlib.sha256(actual).hexdigest()
            return dict(hashes=results, ns=timings, ns_per_input=median(timings[1:])/logical.size,
                        words=len(words), workers=32 if want_compact else 0)

        candidate = run(args.images/f'b{b}',shape.key,True)
        baseline = run(args.baseline,f'g{b}_w130_c1_i64_u128',False) if args.baseline else None
        receipt[b] = dict(candidate=candidate,baseline=baseline)
        args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
        print(b,receipt[b],flush=True)


if __name__ == '__main__':
    main()
