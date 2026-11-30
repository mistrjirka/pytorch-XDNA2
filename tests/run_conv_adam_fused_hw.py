"""Compare fused native tiled K3 Adam to the existing update-and-pack stream."""
from pathlib import Path
import argparse
import json
import time

import numpy as np

from generic_streams import Program, Stream


def bf16(x):
    bits=np.asarray(x,np.float32).view(np.uint32)
    return ((bits+0x7fff+((bits>>16)&1))>>16).astype(np.uint16)


def prepare(root,channels):
    from adam import state_chunks
    from program_catalogue import ConvOptimizerRequest, OptimizerRequest, ProgramRequest
    from program_streams import build_catalogue_stream, create_program_stream

    root.mkdir(parents=True,exist_ok=True)
    extents={}
    for cin in channels:
        opts=dict(cin=cin,cout=128,f_obs=cin//64*10,d_obs=20,d_slot=10,f_s2=0,d_s2=0)
        options=dict(opts,chunks=state_chunks(cin,128))
        req=ProgramRequest((OptimizerRequest(),))
        legacy=create_program_stream(req,'adam',options)
        extent,dtype=legacy.argument_types[1].__args__
        extents[legacy.key]=int(extent[0])*np.dtype(dtype.__args__[0]).itemsize
        build_catalogue_stream(root,req,'adam',options)
        build_catalogue_stream(root,ProgramRequest((ConvOptimizerRequest(),)),'conv_adam',opts)
    (root/'legacy-controls.json').write_text(json.dumps(extents)+'\n')


def run(root,cin):
    import pyxrt

    cout=128
    fo,do=cin//64*10,cout//64*10
    chunks=(cin*cout*9//1024//32+1)*32
    old_key=f'adam_n{chunks}_i{cin}_o{cout}_f{fo}_d{do}'
    new_key=f'conv_adam_i{cin}_o{cout}_f{fo}_d{do}_s10_a0_b0'
    old=next(root.rglob(old_key+'.bin'))
    new=next(root.rglob(new_key+'.bin'))
    # Prepare records the legacy program's argument-1 extent from its
    # catalogue type. It includes the padded pack workers' DMA sink.
    extents=json.loads((root/'legacy-controls.json').read_text())
    state=np.zeros((chunks,5120),np.uint16)
    rng=np.random.default_rng(301)
    state[:,:2048].view(np.float32)[:]=rng.uniform(-.3,.3,size=(chunks,1024)).astype(np.float32)
    state[:,2048:3072]=bf16(rng.uniform(-1,1,(chunks,1024)))
    state[:,3072:4096]=bf16(rng.uniform(-.1,.1,(chunks,1024)))
    state[:,4096:5120]=bf16(rng.uniform(0,.3,(chunks,1024)))
    state.ravel()[2048:2052]=[0,0x8000,1,0x8001]
    prm=np.array([-.001/.1,1/np.sqrt(.001),1e-8,.1,.999,.001,.01,1],np.float32)
    marker=0xa5
    forward_guard=np.full(cout//128*fo*9216+64,marker,np.uint8)
    dx_guard=np.full(cin//128*do*9216+64,marker,np.uint8)
    state_guard=np.full(state.size+32,0xa55a,np.uint16)
    device=pyxrt.device(0)

    def arm(path,legacy):
        program=Program(pyxrt,device,path.parent)
        if legacy:
            params=np.zeros(extents[old_key]//2,np.uint16)
            params[:4*5120].reshape(4,5120)[:,:16]=prm.view(np.uint16)
        else:
            params=np.zeros(32,np.uint16)
            params[:16]=prm.view(np.uint16)
        inputs=np.concatenate((state.ravel(),state_guard[-32:]))
        payloads=(inputs,params,state_guard,forward_guard,dx_guard)
        buffers=[program.bo(a.nbytes) for a in payloads]
        if legacy:
            # Legacy Adam's pack legs read S after the PMV update; the
            # owning executor always binds the numerical output O to S.
            buffers[2]=buffers[0]
        for i,(bo,data) in enumerate(zip(buffers,payloads,strict=True)):
            if not (legacy and i==2):program.put(bo,data)
        words=program.words(Stream(path.parent,path.stem),{i:[(bo,0)] for i,bo in enumerate(buffers)},buffers[0])
        start=time.perf_counter_ns()
        program.dispatch(words,buffers[0])
        elapsed=time.perf_counter_ns()-start
        return dict(state=program.get(buffers[2],state_guard.size,np.uint16),
                    forward=program.get(buffers[3],forward_guard.size,np.uint8),
                    dx=program.get(buffers[4],dx_guard.size,np.uint8), ns=elapsed, words=len(words))

    baseline=arm(old,True)
    fused=arm(new,False)
    np.savez_compressed(root/f'k3-parity-cin{cin}.npz',source=state,params=prm,
                        **{f'{arm}_{k}':v for arm,vals in (('old',baseline),('new',fused)) for k,v in vals.items()})
    return baseline,fused,state,marker


def check(baseline,fused,state,marker):
    for key in ('forward','dx'):
        np.testing.assert_array_equal(fused[key],baseline[key],err_msg=key)
    old=baseline['state'][:state.size].reshape(state.shape)
    new=fused['state'][:state.size].reshape(state.shape)
    np.testing.assert_array_equal(new[:,2048:],old[:,2048:])
    np.testing.assert_array_equal(old[:,:2048],state[:,:2048])
    assert np.all(new[:,:2048]==0xa55a)
    assert np.all(fused['state'][-32:]==0xa55a)
    assert all(np.all(fused[k][-64:]==marker) for k in ('forward','dx'))
    print('K3 native state bit exact and F/D byte exact, guards intact;',
          f"legacy/fused {baseline['words']}/{fused['words']} words",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cin',type=int,choices=(128,256),action='append',required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args=parser.parse_args()
    if args.prepare_only:prepare(args.output,args.cin)
    else:
        captures=[run(args.output,cin) for cin in args.cin]
        for capture in captures:check(*capture)
