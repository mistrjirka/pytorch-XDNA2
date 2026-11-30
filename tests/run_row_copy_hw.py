#!/usr/bin/env python3
"""Gate-only S2 physical row-copy conformance: payload bits, both guards, two replays.

--describe emits physical parameter_pack_ compiler keys and exact stream options.
--directory loads those physical filenames through the existing generic_streams harness.
No backend import; no compilation or device access during module import/describe.
"""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from row_copy import RowCopy


def cases():
    result={}
    for role in ('x','dy'):
        source_h,source_w=(4,130) if role=='x' else (2,65)
        wp=source_w+2;read_rows=4096+max(2*wp+66,wp+199)
        source_bytes=(read_rows+wp+1)*64*2
        stride=128 if role=='x' else 64;channels=256 if role=='x' else 64
        block_words=(2048+198+38)*stride
        target_bytes=block_words*((channels+127)//128)*2
        rectangles=[]
        for strip in range(2):
            for channel in range(0,channels,64):
                for y in range(2):
                    phase,sc=divmod(channel,64) if role=='x' else (0,channel)
                    sy=2*y+phase//2 if role=='x' else y
                    lo,hi=(0,35) if role=='x' else (1,34)
                    while lo<hi and strip*33+lo-1<0:lo+=1
                    while hi>lo and strip*33+hi-2>=65:hi-=1
                    if lo==hi:continue
                    sx=strip*33+lo-1
                    if role=='x':sx=2*sx+phase%2
                    start=2*((wp+1)*64+(sy*wp+sx)*64+sc)
                    destination=2*(38*stride+(channel//stride)*block_words+((strip*4+y)*37+lo)*stride+channel%stride)
                    rectangles.append((start,destination,128,hi-lo,64*(4 if role=='x' else 2),stride*2))
        description=f'{source_bytes},{target_bytes}'+''.join('x'+','.join(map(str,r)) for r in rectangles)
        result[role]=(RowCopy(description),dict(role=role,source_h=source_h,source_w=source_w,
                          source_base=(wp+1)*64,target_stride=stride,target_base=38*stride,
                          block_words=block_words,channels=channels))
    return result


def expected_words(spec,geometry,source,sentinel):
    # Independent logical phase/strip mapping, not replaying the DMA rectangles.
    target=[sentinel]*(spec.parts[1]//2)
    g=geometry;stride=g['target_stride']
    for strip in range(2):
        for channel in range(g['channels']):
            phase,sc=divmod(channel,64) if g['role']=='x' else (0,channel)
            for y in range(2):
                for x in range(35):
                    gx=strip*33+x-1
                    if not 0<=gx<65 or (g['role']=='dy' and x in (0,34)):continue
                    sy=2*y+phase//2 if g['role']=='x' else y
                    sx=2*gx+phase%2 if g['role']=='x' else gx
                    a=g['source_base']+(sy*(g['source_w']+2)+sx)*64+sc
                    d=g['target_base']+(channel//stride)*g['block_words']+((strip*4+y)*37+x)*stride+channel%stride
                    target[d]=int(source[a])
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--describe',action='store_true');parser.add_argument('--directory',type=Path)
    args=parser.parse_args()
    if args.describe:
        print(json.dumps([dict(family='parameter_pack',key=spec.key,options={'row_copy':spec.row_copy},geometry=g)
                          for spec,g in cases().values()],indent=2));return
    if args.directory is None:parser.error('--directory is required for prebuilt hardware execution')
    import numpy as np
    from generic_streams import Session,Stream
    streams={spec.key:Stream(args.directory,spec.key) for spec,_ in cases().values()}
    if any(not stream.path.is_file() for stream in streams.values()):raise RuntimeError('prepare exact row-copy keys first')
    session=Session(streams);guard=64;sentinel=0xa55a
    for role,(spec,g) in cases().items():
        program=session.program(spec.key);source_words=spec.parts[0]//2;target_words=spec.parts[1]//2
        source_bo=session.bo(program,nbytes=(source_words+2*guard)*2)
        target_bo=session.bo(program,nbytes=(target_words+2*guard)*2)
        unused=session.bo(program,np.zeros(128,np.uint8));marker=session.bo(program,np.zeros(128,np.uint8))
        targets={0:[(source_bo,guard*2)],1:[(unused,0)],2:[(target_bo,guard*2)],3:[(unused,0)],4:[(marker,0)]}
        words=session.words(spec.key,targets)
        for replay in range(2):
            source=np.full(source_words+2*guard,sentinel,np.uint16)
            source[guard:-guard]=((np.arange(source_words,dtype=np.uint64)*137+19) ^ (0xa951 if replay else 0)).astype(np.uint16)
            target=np.full(target_words+2*guard,sentinel,np.uint16)
            expected=target.copy();expected[guard:-guard]=expected_words(spec,g,source[guard:-guard],sentinel)
            program.put(source_bo,source);program.put(target_bo,target);program.dispatch(words,source_bo)
            np.testing.assert_array_equal(program.get(target_bo,len(target),np.uint16),expected)
            np.testing.assert_array_equal(program.get(source_bo,len(source),np.uint16),source)
        print(role,'physical source/target geometry, bit-exact phase/channel/strip mapping, unchanged source and guards PASS',flush=True)


if __name__=='__main__':main()
