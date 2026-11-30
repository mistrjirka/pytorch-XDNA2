"""Guarded standalone dense Adam bring-up (no native optimizer integration)."""
import argparse
import json
import os
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter_ns

DESIGNS = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
sys.path[:0] = [str(DESIGNS), str(DESIGNS.parents[1])]
SHAPES = dict(h1=(25088,256,1,384), fc2=(4096,4096,1,1024), fc1=(25088,4096,1,384), pad=(128,128,1,128))
BISECT = dict(trip64=(8192,1024,1,1024), transition=(8704,1152,1,1024),
              waves2=(512,2048,1,128), waves4=(512,4096,1,128),
              waves8=(512,8192,1,128), waves18=(512,18432,1,128))
SHAPES.update(BISECT)


def build(path, names, control='full', opt='-O2'):
    import numpy as np
    from dense_adam_fused import DenseAdamFused, dense_optimizer_engine, emit_fused
    from program_catalogue import ProgramRequest, STREAM_ABI
    from shared_program import build_program_stream

    request = ProgramRequest.from_dict(dict(schema=1,target='npu2',profile='broadcast_split_one_hot_v1',
                                            engines=[{'engine':'dense_adam'}]))
    path.mkdir(parents=True,exist_ok=True)
    kernel_source = None
    if control in ('transport','pack-stub'):
        from dense_adam_cost_probe import diagnostic_source
        kernel_source = diagnostic_source(path,control)
    completion = STREAM_ABI['completion']
    marker_words = completion['region_bytes']//4
    for name in names:
        s = DenseAdamFused(*SHAPES[name])
        state = s.forward.state_words
        extents = (state, marker_words+state//5, state, s.forward.output_words, marker_words+completion['bytes']//4)
        def emit(program,dma,*args):
            emit_fused(program,dma,*args,s,lambda tasks:program.complete_stage(
                'dense_adam',dma,args[4],marker_words,element_bytes=4,upstream=tasks),emit_packs=control!='adam-only')
        build_program_stream(path,(dense_optimizer_engine(kernel_source=kernel_source,opt=opt),),tuple(np.ndarray[(n,),np.dtype[np.int32]] for n in extents),
                             emit,s.key,keep_prj=True,contract=request.stream_contract)
        (path/(name+'.json')).write_text(json.dumps(dict(key=s.key,bytes=[n*4 for n in extents],
            d_bytes=s.transposed.output_words*4,values=s.k*s.o,waves=sum(1 for _ in s.waves()),control=control,opt=opt)))


def mark(name, stage, step=0):
    print(f'{name} step={step} {stage} monotonic_ns={perf_counter_ns()}',flush=True)


def verify(old, updated, f, d, bias_stride, *, progress=lambda stage: None):
    import numpy as np

    # Mapped FC1 state is not equivalent to anonymous RAM for verification:
    # avoid NumPy's unbounded diagnostic/mask temporaries over the whole BO.
    # Check every word and report the first failing band, not a full diff.
    band = 256
    for start in range(0,len(old),band):
        a, b = old[start:start+band], updated[start:start+band]
        assert np.array_equal(a[:,2048:],b[:,2048:]), f'PMV mismatch at chunk band {start}'
        assert np.all(b[:,:2048]==0x55aa), f'write into G prefix at chunk band {start}'
    progress('verify-state-done')
    if f is None:
        return
    for start in range(0,len(d),band):
        assert np.all(np.any(d[start:start+band],axis=1)), f'missing D half at band {start}'
    progress('verify-d-done')
    f = f.reshape(-1,bias_stride,f.shape[-1])
    for start in range(len(f)):
        seen = np.any(f[start],axis=1)
        assert np.all(seen[:-2]) and not np.any(seen[-2:]), f'bad F/bias halves in block {start}'


def dry(path, name):
    """Host-only upper-envelope memcpy proxy; no XRT allocation, sync or device."""
    import numpy as np

    case = json.loads((path/(name+'.json')).read_text())
    sizes = case['bytes']
    bias_stride = 2*(SHAPES[name][0]//64+1)
    mark(name,'host-allocation-start')
    maps = [np.zeros(n,np.uint8) for n in sizes]
    src, _, dst, f, d = maps
    old = src.view(np.uint16).reshape(-1,5120)
    updated = dst.view(np.uint16).reshape(-1,5120)
    old[:,2048:3072] = (0x3d00+np.arange(len(old),dtype=np.uint32)%256).astype(np.uint16)[:,None]
    updated.fill(0x55aa)
    np.copyto(updated[:,2048:],old[:,2048:])
    f = f.reshape(-1,4608)
    d = d[:case['d_bytes']].reshape(-1,4608)
    f.fill(1); f.reshape(-1,bias_stride,4608)[:,-2:,:] = 0
    d.fill(1)
    mark(name,'host-fixture-ready')
    scratch = np.empty(max(sizes),np.uint8)
    for part in ('host-full-copy-proxy','host-output-copy-proxy'):
        mark(name,part+'-start')
        for allocation in maps if part=='host-full-copy-proxy' else maps[2:]:
            np.copyto(scratch[:len(allocation)],allocation)
        mark(name,part+'-done')
    mark(name,'host-verify-start')
    verify(old,updated,f,d,bias_stride,progress=lambda stage: mark(name,'host-'+stage))
    mark(name,'host-verify-done')
    print(json.dumps(dict(dry=True,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)


def run(path, name):
    import numpy as np
    import pyxrt

    case = json.loads((path/(name+'.json')).read_text())
    code = (path/(case['key']+'.bin')).read_bytes()
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(path/'program.xclbin'))
    dev.register_xclbin(image)
    ctx = pyxrt.hw_context(dev,image.get_uuid())
    kernel = pyxrt.kernel(ctx,'MLIR_AIE')
    todev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    fromdev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def alloc(group,size):
        return pyxrt.bo(dev,max(4096,size),pyxrt.bo.host_only if group>=3 else pyxrt.bo.cacheable,kernel.group_id(group))

    inst = alloc(1,len(code)); inst.write(code,0); inst.sync(todev)
    args = [alloc(3+i,n) for i,n in enumerate(case['bytes'])]
    old = np.frombuffer(args[0].map(),np.uint16,count=case['bytes'][0]//2).reshape(-1,5120)
    updated = np.frombuffer(args[2].map(),np.uint16,count=case['bytes'][2]//2).reshape(-1,5120)
    f = np.frombuffer(args[3].map(),np.uint8,count=case['bytes'][3]).reshape(-1,4608)
    d = np.frombuffer(args[4].map(),np.uint8,count=case['d_bytes']).reshape(-1,4608)
    old.fill(0)
    # Unique state words by chunk (and zero moments and G). Priming P with
    # signed normals lets the smoke catch lost/scrambled BD iterations.
    old[:,2048:3072] = (0x3d00+np.arange(len(old),dtype=np.uint32)%256).astype(np.uint16)[:,None]
    controls = np.frombuffer(args[1].map(),np.float32,count=8)
    controls[:] = [-0.05,1.0,1e-8,0.1,0.999,0.001,0.0,1.0]
    np.frombuffer(args[1].map(),np.uint16,offset=1<<28).fill(0)
    args[0].sync(todev); args[1].sync(todev)
    bias_stride = 2*(SHAPES[name][0]//64+1)
    samples=[]
    for step in range(4):
        updated.fill(0x55aa); f.fill(0); d.fill(0)
        for bo in args[2:]: bo.sync(todev)
        mark(name,'launch-start',step)
        start=perf_counter_ns()
        handle=kernel(3,inst,len(code)//4,*args)
        mark(name,'launch-returned',step)
        status=handle.wait(10000)
        elapsed=perf_counter_ns()-start
        mark(name,'wait-returned',step)
        if status!=pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f'dense Adam returned {status}; do not retry')
        for bo in args[2:]: bo.sync(fromdev)
        mark(name,'sync-done',step)
        verify(old,updated,None if case.get('control')=='adam-only' else f,d,bias_stride,
               progress=lambda stage: mark(name,stage,step))
        mark(name,'verify-done',step)
        if step:samples.append(elapsed/1e6)
    print(json.dumps(dict(case,ms=samples,median_ms=median(samples),words=len(code)//4,
                          bo_bytes=sum(a.size() for a in args)+inst.size(),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('action',choices=('build','dry','run','_worker'))
    parser.add_argument('shape',choices=tuple(SHAPES)+('all','bisect'))
    parser.add_argument('--budget', help='outer watchdog with a measured budget, e.g. 180s')
    parser.add_argument('--control',choices=('full','transport','pack-stub','adam-only'),default='full')
    parser.add_argument('--opt',choices=('-Oz','-O2'),default='-O2')
    a=parser.parse_args()
    if a.action=='build':
        names = tuple(SHAPES) if a.shape=='all' else tuple(BISECT) if a.shape=='bisect' else (a.shape,)
        build(a.path.resolve(),names,a.control,a.opt)
    elif a.action=='dry':
        dry(a.path.resolve(),a.shape)
    elif a.action=='_worker':
        run(a.path.resolve(),a.shape)
    else:
        if 'NPU_DISPATCH_TIMEOUT_MS' in os.environ:parser.error('default watchdog required')
        if a.shape in ('all','bisect'):parser.error('run one fixture under each journal guard')
        from run_dma_bandwidth_hw import guarded
        # Includes full state/pack verification of four launches; FC1 has
        # two 1 GB state mappings and can spend seconds per verification.
        budget = a.budget or ('90s' if a.shape=='fc1' else '20s' if a.shape in BISECT else '45s')
        guarded(a.path.resolve(),budget=budget,
                command=[sys.executable,str(Path(__file__).resolve()),str(a.path.resolve()),'_worker',a.shape])
