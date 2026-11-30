"""Guarded raw parity for the sharded BF16 binary and raster-bias workers."""
from pathlib import Path
import sys

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from float_loss import Bf16ColumnSumStream


def bf16(values):
    bits=np.asarray(values,dtype=np.float32).view(np.uint32)
    return ((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)


def dispatch(root,key,left,right,expected):
    stream=Stream(next(root.rglob(key+'.bin')).parent,key)
    p=Program(pyxrt,pyxrt.device(0),stream.directory)
    x,y,out=(p.bo(v.nbytes) for v in (left,right,expected))
    for b,data in ((x,left),(y,right),(out,np.full_like(expected,0xa55a))):p.put(b,data)
    p.run(stream,{0:[(x,0)],1:[(y,0)],2:[(out,0)]},out)
    actual=p.get(out,expected.size,np.uint16)
    np.savez_compressed(root/(key+'.npz'),left=left,right=right,actual=actual,expected=expected)
    np.testing.assert_array_equal(actual,expected)
    print(key,'exact with output guards',flush=True)


def run(root):
    n=20001
    a=(np.arange(n)%71-41).astype(np.float32)/32
    b=(np.arange(n)%29-12).astype(np.float32)/16
    dispatch(root,f'float_loss_bf16add{n}',np.r_[bf16(a),np.uint16(0)],np.r_[bf16(b),np.uint16(0)],
             np.r_[bf16(a+b),np.uint16(0),np.full(16,0xa55a,np.uint16)])

    desc='18x32x1100288x1100288x1100288'
    frames,planes,pitch,*_=map(int,desc.split('x'))
    size=((planes-1)*pitch+frames*1024)//2+16
    a,b,w=(np.full(size,0xa55a,np.uint16) for _ in range(3))
    for plane in range(planes):
        start=plane*pitch//2
        end=start+frames*512
        i=np.arange(start,end)
        grad=bf16((i%71-40).astype(np.float32)/64)
        mask=bf16((i%29-11).astype(np.float32)/32)
        a[start:end],b[start:end]=grad,mask
        w[start:end]=np.where(i%29>11,grad,0)
    dispatch(root,'float_loss_bf16threshold'+desc,a,b,w)

    spec=Bf16ColumnSumStream('3x512x7x9x11x297x128x40960x0')
    n,c,h,w,pitch,_,lanes,plane,_=spec.geometry
    a=np.full(spec.source_bytes//2,0x3f80,np.uint16)
    vals=np.empty((n,h,w,c),np.float32)
    for b in range(n):
        for y in range(h):
            for x in range(w):
                vals[b,y,x,:]=((b+3*y+5*x+np.arange(c))%19-9)/16
                at=((b*(h+2)+y)*pitch+x)*lanes
                for block in range(c//lanes):
                    base=block*plane+at
                    a[base:base+lanes]=bf16(vals[b,y,x,block*lanes:(block+1)*lanes])
    dispatch(root,spec.key,a,np.zeros(2,np.uint16),
             np.r_[bf16(vals.sum(axis=(0,1,2),dtype=np.float32)),np.full(16,0xa55a,np.uint16)])


if __name__=='__main__':
    run(Path(sys.argv[1]))
