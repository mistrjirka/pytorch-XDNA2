"""Exact oversized CE-sweep payloads against the host-built ordered row kernel."""
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from float_ce import LogSoftmaxRows
from float_ce_sweeps import LogSoftmaxSweeps


def run(root):
    design=Path(__file__).resolve().parents[1]/'xdna_train/_designs'
    library=root/'float-ce-reference.so'
    subprocess.run(['c++','-O2','-std=c++17','-shared','-fPIC',str(design/'float_ce_kernel.cc'),
                    '-o',str(library)],check=True)
    row=ct.CDLL(str(library)).float_ce_log_rows
    row.argtypes=[ct.c_void_p]*3+[ct.c_uint]*4
    row.restype=None
    device=pyxrt.device(0)
    failed=[]
    for line in (root/'build.log').read_text().splitlines():
        record=json.loads(line)
        spec=(LogSoftmaxRows if record.get('kind')=='rows' else LogSoftmaxSweeps)(record['spec'])
        scratch_bytes=getattr(spec,'scratch_bytes',0)
        rows,classes,bf16=spec.geometry
        rng=np.random.default_rng(189)
        dtype=np.uint16 if bf16 else np.uint32
        def payload():
            bits=(rng.integers(-159,174,size=(rows,classes)).astype(np.float32)/64).view(np.uint32)
            return (bits>>16).astype(np.uint16) if bf16 else bits
        data,grad=payload(),payload()
        logits=np.zeros_like(data)
        row(data.ctypes.data,data.ctypes.data,logits.ctypes.data,rows,classes,bf16,0)
        src,aux=(grad,logits) if spec.backward else (data,data)
        expected=np.full(src.size+16,np.iinfo(dtype).max,dtype=dtype)
        row(src.ctypes.data,aux.ctypes.data,expected.ctypes.data,rows,classes,bf16,int(spec.backward))
        if isinstance(spec,LogSoftmaxRows) and spec.raster:
            channels,h,w,base,pitch,step=spec.raster
            raster=np.full(spec.source_bytes//2,0xA55A,dtype=np.uint16)
            n,y,x=np.indices((rows,h,w))
            at=(base+n*(h+2)*pitch+y*pitch+x*step)//2
            raster[at[...,None]+np.arange(channels)]=src.reshape(rows,channels,h,w).transpose(0,2,3,1)
            src=aux=raster
        directory=Path(record['directory'])
        p=Program(pyxrt,device,directory)
        x,y,out=(p.bo(v.nbytes) for v in (src,aux,expected))
        scratch=p.bo(scratch_bytes+32)
        sentinel=np.full(scratch_bytes+32,0xa5,np.uint8)
        for b,v in ((x,src),(y,aux),(out,np.full_like(expected,np.iinfo(dtype).max)),(scratch,sentinel)):
            p.put(b,v)
        stream=Stream(directory,record['key'])
        words=p.words(stream,{0:[(x,0)],1:[(y,0)],2:[(out,0)],3:[(scratch,0)]},x)
        start=time.perf_counter_ns()
        p.dispatch(words,x)
        elapsed=time.perf_counter_ns()-start
        actual=p.get(out,expected.size,dtype)
        side=p.get(scratch,sentinel.size,np.uint8)
        np.savez_compressed(root/(stream.key+'.npz'),source=src,aux=aux,expected=expected,actual=actual,
                            scratch=side,instruction_words=len(words),dispatch_ns=elapsed)
        bad=int(np.count_nonzero(actual!=expected))
        guards=bool((side[scratch_bytes:]==0xa5).all())
        print(stream.key,len(words),'words; mismatches',bad,'scratch guard',guards,flush=True)
        if bad or not guards: failed.append(stream.key)
    assert not failed,failed


if __name__=='__main__':
    run(Path(sys.argv[1]))
