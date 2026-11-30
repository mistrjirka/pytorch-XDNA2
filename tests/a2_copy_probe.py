"""Pinned build / guarded exact flat, pair and DMA row-copy witnesses."""
import argparse
import json
from pathlib import Path
import sys
import time
from statistics import median

DESIGNS=Path(__file__).resolve().parents[1]/'xdna_train/_designs'
sys.path[:0]=[str(DESIGNS),str(DESIGNS.parents[1])]


def fixture(kind, rows):
    from halfword_copy import FRAME
    if kind=='flat':
        # Two disjoint aligned word ranges per frame with odd source origin.
        n=FRAME//2-2
        src=rows*FRAME
        return 'halfword_copy',{'halfword_copy':f'1,0,{n},{src},{rows*FRAME},{rows},{FRAME//2},{FRAME//2}'},(src,rows*FRAME,rows*FRAME,4)
    if kind=='pair':
        span=rows*256
        return 'halfword_copy',{'halfword_copy':f'p,0,0,{rows},64,1,128,2,128,{span},{span}'},(span,4,span,4)
    if kind=='zero':
        return 'halfword_copy',{'halfword_copy':f'r,{rows},0,3,9,0,0,0,0,0,0,0,0,0,0,128,0'},(4,4,rows*256,4)
    if kind=='raster':
        logical=rows*32
        total=logical+17
        return 'halfword_copy',{'halfword_copy':f'r,{total},{logical},6,36,0,0,64,0,0,3,0,0,0,0,128,0'},(logical*128,4,total*256,4)
    if kind=='replay':
        logical=rows*32
        total=logical+17
        src=logical*128
        dst=total*256
        geometry=f'r,{total},{logical},6,36,64,64,64,0,0,2,64,0,2,2,64,0'
        return 'halfword_copy',{'halfword_copy':geometry,'raster_replay':f'2:0,0,0,0;{dst},{src},{src},{src}'},(2*src,2*src,2*dst,2*src)
    if kind=='nchw':
        total=61677 if rows==40 else rows*38*38+207
        return 'halfword_copy',{'halfword_copy':f'n,{rows},3,36,36,0,{total}'},(rows*3*36*36*2,4,total*256,4)
    return kind,{'row_copy':f'{rows*256},{rows*260}x0,0,128,{rows},256,260'},(rows*256,4,rows*260,4)


def build(path,kind,rows):
    from program_catalogue import IMAGE_ENGINES, ProgramRequest
    import shared_engines
    from program_streams import create_program_stream
    from shared_program import build_program_stream

    name,options,extents=fixture(kind,rows)
    request=ProgramRequest.from_dict(dict(schema=1,target='npu2',profile='broadcast_split_one_hot_v1',engines=[{'engine':name}]))
    stream=create_program_stream(request,name,options)
    engines=(getattr(shared_engines,IMAGE_ENGINES[name].adapter)(),)
    path.mkdir(parents=True,exist_ok=True)
    build_program_stream(path,engines,stream.argument_types,stream.emit,stream.key,keep_prj=True,contract=request.stream_contract)
    (path/'case.json').write_text(json.dumps(dict(kind=kind,rows=rows,key=stream.key,extents=extents)))


def run(path):
    import numpy as np
    import pyxrt
    from halfword_copy import FRAME
    from program_catalogue import STREAM_ABI

    config=json.loads((path/'case.json').read_text())
    kind,rows=config['kind'],config['rows']
    code=(path/(config['key']+'.bin')).read_bytes()
    dev=pyxrt.device(0)
    image=pyxrt.xclbin(str(path/'program.xclbin'))
    dev.register_xclbin(image)
    ctx=pyxrt.hw_context(dev,image.get_uuid())
    kernel=pyxrt.kernel(ctx,'MLIR_AIE')
    todev=pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    fromdev=pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def alloc(group,n):
        bo=pyxrt.bo(dev,max(n,4096),pyxrt.bo.host_only if group>=3 else pyxrt.bo.cacheable,kernel.group_id(group))
        assert bo.size()>=n
        return bo

    inst=alloc(1,len(code)); inst.write(code,0);inst.sync(todev)
    args=[alloc(3+index,n) for index,n in enumerate(config['extents'])]
    marker=STREAM_ABI['completion']
    assert marker['argument']==len(args)
    args.append(alloc(3+marker['argument'],marker['region_bytes']+marker['bytes']))
    sizes=config['extents']
    rng=np.random.default_rng(465)
    a=np.frombuffer(args[0].map(),np.uint16,count=sizes[0]//2)
    v=np.frombuffer(args[2].map(),np.uint16,count=sizes[2]//2)
    old=np.frombuffer(args[1].map(),np.uint16,count=sizes[1]//2)
    other=np.frombuffer(args[3].map(),np.uint16,count=sizes[3]//2)
    samples=[]
    for tick in range(6):
        a[:]=rng.integers(0,65536,len(a),dtype=np.uint16)
        old.fill(0xa55a)
        other.fill(0x7123)
        v.fill(0x7667)
        want=v.copy()
        if kind=='flat':
            for i in range(rows):
                at=i*(FRAME//2)
                want[at:at+FRAME//2-2]=a[at+1:at+FRAME//2-1]
        elif kind=='pair':
            want[:]=a
        elif kind=='zero':
            want.fill(0)
        elif kind=='raster':
            logical=rows*32
            want.fill(0)
            at=np.arange(logical)
            keep=(at%6>0)&(at%6<5)&((at%36)//6>0)&((at%36)//6<5)
            want.reshape(-1,128)[at[keep],:3]=a.reshape(logical,64)[keep,:3]
        elif kind=='replay':
            logical=rows*32
            total=logical+17
            want.fill(0)
            at=np.arange(logical)
            keep=(at%6>0)&(at%6<5)&((at%36)//6>0)&((at%36)//6<5)
            payload=want.reshape(2,total,128)
            payload[:,at[keep],:64]=old.reshape(2,logical,64)[:,keep,:]
            payload[:,at[keep],:2]=a.reshape(2,logical,64)[:,keep,:2]
            payload[:,at[keep],2:4]=other.reshape(2,logical,64)[:,keep,:2]
        elif kind=='nchw':
            want.fill(0)
            image=want.reshape(-1,128)[:rows*38*38].reshape(rows,38,38,128)
            image[:,1:-1,1:-1,:3]=a.reshape(rows,3,36,36).transpose(0,2,3,1)
        else:
            want.reshape(rows,130)[:,:64]=a.reshape(rows,128)[:,:64]
        for bo in args[:4]:bo.sync(todev)
        before=time.perf_counter_ns()
        state=kernel(3,inst,len(code)//4,*args).wait(5000)
        elapsed=time.perf_counter_ns()-before
        if state!=pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f'dispatch {state}; do not retry')
        args[2].sync(fromdev)
        np.testing.assert_array_equal(v,want)
        if tick:samples.append(elapsed)
    print(json.dumps(dict(config,ms=median(samples)/1e6,words=len(code)//4,exact=True)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('action',choices=('build','run','_worker'))
    parser.add_argument('kind',choices=('flat','pair','zero','raster','replay','nchw','copy','parameter_pack'))
    parser.add_argument('rows',type=int)
    a=parser.parse_args()
    if a.action=='build':build(a.path.resolve(),a.kind,a.rows)
    elif a.action=='_worker':run(a.path.resolve())
    else:
        import os
        from run_dma_bandwidth_hw import guarded
        if 'NPU_DISPATCH_TIMEOUT_MS' in os.environ:parser.error('default watchdog required')
        guarded(a.path.resolve(),budget='45s',command=[sys.executable,str(Path(__file__).resolve()),
                str(a.path.resolve()),'_worker',a.kind,str(a.rows)])
