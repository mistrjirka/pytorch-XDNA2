#!/usr/bin/env python3
"""Strict direct-raster and unchanged flat P gradient tests for grouped spatial fragments."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'xdna_train/_designs')]


def cases(family=None, selected_stride=None):
    for c,g in ((128,128),(64,8)):
        if family and family != ('depthwise' if c==g else 'grouped'):
            continue
        for h in (16,32):
            for stride in (1, 2):
                if selected_stride is None or stride == selected_stride:
                    yield c,g,h,stride,f'{g}-{h}-{stride}'


def refs(out,family,stride):
    import torch
    import torch.nn.functional as F
    from conv3x3w_host import bf16_bits
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    for c,g,h,s,key in cases(family,stride):
        n=(h-1)//s+1
        prng=torch.Generator().manual_seed(519+h+g)
        x,w,d=(torch.randn(shape,generator=prng)*.25 for shape in ((1,c,h,h),(c,c//g,3,3),(1,c,n,n)))
        rs={}
        for dtype,label in ((torch.bfloat16,'bf'),(torch.float32,'fp')):
            a,b=(z.to(dtype).requires_grad_() for z in (x,w)); y=F.conv2d(a,b,padding=1,stride=s,groups=g)
            dx,dw=torch.autograd.grad(y,(a,b),d.to(dtype))
            for op,z in (('fwd',y),('dx',dx),('dw',dw)):rs[f'{op}_{label}']=z.detach().float().numpy()
        raster=lambda z:np.pad(bf16_bits(z.detach().numpy().transpose(0,2,3,1)),((0,0),(1,1),(1,1),(0,0)))
        np.savez(out/f'{key}.npz',x=raster(x),y=raster(d),w=bf16_bits(w.detach().numpy()),**rs)


def build(out,family,stride):
    from program_catalogue import GroupedSpatialRequest,ProgramRequest
    from program_streams import build_catalogue_stream
    out.mkdir(parents=True,exist_ok=True)
    manifest={}
    for c,g,h,s,key in cases(family,stride):
        profile='depthwise' if c==g else 'grouped'
        for mode,flat in (('fwd',0),('fwd',1),('dx',1),('dw',0)):
            engine=profile+('_dw' if mode=='dw' else '_window')
            req=ProgramRequest((GroupedSpatialRequest(engine),))
            opts=dict(height=h,width=h,channels=c,stride=s,reverse=int(mode=='dx'),x_stride=c,y_stride=c,flat=flat)
            folder,k,_=build_catalogue_stream(out,req,engine,opts,keep_prj=True)
            manifest[f'{key}-{mode}-{flat}']=(str(folder),k)
            (out/'streams.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print(key,mode,flat,k,flush=True)


def run(out,ref,family,stride):
    import pyxrt
    from conv3x3w_host import bf16_value
    from flat_weight_pack import CHUNK,STATE_WORDS
    from generic_streams import Program,Stream
    dev=pyxrt.device(0)
    entries=json.loads((out/'streams.json').read_text());result={}
    instances={}
    for c,g,h,s,key in cases(family,stride):
        d=np.load(ref/f'{key}.npz')
        for op,flat in (('fwd',0),('fwd',1),('dx',1),('dw',0)):
            case=f'{key}-{op}-{flat}'
            path,stream=entries[case]
            if path not in instances:instances[path]=Program(pyxrt,dev,Path(path))
            p=instances[path]
            a=d['y'] if op=='dx' else d['x']; b=d['y'] if op=='dw' else d['w']
            outshape=(d['w'] if op=='dw' else d['x'] if op=='dx' else d['y']).shape
            if flat:
                w=b.reshape(-1); z=np.zeros(((w.size+CHUNK-1)//CHUNK)*STATE_WORDS,np.uint16)
                for pos in range(0,len(w),CHUNK):
                    offset=pos//CHUNK*STATE_WORDS+2*CHUNK
                    v=w[pos:pos+CHUNK];z[offset:offset+len(v)]=v
                b=z
            x,w,y=(p.bo(n) for n in (a.nbytes,b.nbytes,2*np.prod(outshape)))
            p.put(x,a);p.put(w,b);p.put(y,np.full(outshape,0x7fff,np.uint16))
            words=p.words(Stream(Path(path),stream),{0:[(x,0)],1:[(w,0)],2:[(y,0)]},x)
            hashes=[];times=[]
            for _ in range(5):
                start=time.perf_counter_ns();p.dispatch(words,x);times.append(time.perf_counter_ns()-start)
                raw=p.get(y,int(np.prod(outshape)),np.uint16).reshape(outshape)
                hashes.append(hashlib.sha256(raw.tobytes()).hexdigest())
            actual=bf16_value(raw if op=='dw' else raw[:,1:-1,1:-1].transpose(0,3,1,2).copy())
            halo=op=='dw' or not np.any(raw[:,[0,-1]]) and not np.any(raw[:,:,[0,-1]])
            def rel(a,b):return float(np.linalg.norm((a-b).astype(np.float64))/np.linalg.norm(b.astype(np.float64)))
            v,f=d[f'{op}_bf'],d[f'{op}_fp']; error=rel(actual,f); bound=3*rel(v,f)+2**-5
            strict=error<=bound and halo and len(set(hashes))==1
            result[case]=dict(error=error,bound=bound,strict=bool(strict),halo=bool(halo),raw_ns=times,hashes=hashes,
                             words=len(words),worker_count=32,ns_per_element=statistics.median(times[1:])/actual.size)
            (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
            print(case,result[case],flush=True)
            if not strict:
                np.save(out/f'{case}-fail.npy',actual)
                raise RuntimeError(f'{case} failed strict hardware check')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('refs','build','run'));p.add_argument('output',type=Path);p.add_argument('--refs',type=Path)
    p.add_argument('--family',choices=('depthwise','grouped'))
    p.add_argument('--stride',type=int,choices=(1,2))
    a=p.parse_args()
    if a.stage=='refs':refs(a.output,a.family,a.stride)
    elif a.stage=='build':build(a.output,a.family,a.stride)
    else:run(a.output,a.refs,a.family,a.stride)
