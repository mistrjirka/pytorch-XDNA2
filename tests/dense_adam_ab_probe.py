"""Bitwise comparison of the legacy and fused dense Adam XRT streams."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from run_dense_adam_fused_hw import SHAPES

WINDOW = 32*255
STATE_BYTES = 10240
CHUNK = 1024


def build(path, names):
    from program_catalogue import ProgramRequest
    from program_streams import create_program_stream
    from shared_engines import optimizer_engine, float_loss_engine
    from shared_program import build_program_stream

    requests = {name: ProgramRequest.from_dict(dict(schema=1,target='npu2',profile='broadcast_split_one_hot_v1',
                engines=[dict(engine=engine, **({'fragments':['legacy_widen']} if name=='loss' else {}))]))
                for name,engine in (('adam','state'),('loss','float_loss'))}
    engines = dict(adam=optimizer_engine(),loss=float_loss_engine(('legacy_widen',)))
    artifacts = set()
    for name in names:
        k,o,j,panel = SHAPES[name]
        chunks = ((k*o//CHUNK+31)//32)*32
        streams = [('widen','loss','float_loss',dict(bf16_adam_widen=chunks*CHUNK))]
        for i in range(0,chunks,WINDOW):
            streams.append((f'adam{i//WINDOW}','adam','adam',dict(chunks=min(WINDOW,chunks-i),cin=0,cout=0,f_obs=0,d_obs=0)))
        pack = dict(dense_pack_k=k,dense_pack_o=o,dense_pack_panel=panel)
        bias = dict(dense_pack_transpose=0,dense_pack_bias=1,dense_pack_bias_format=2,dense_pack_bias_values=o)
        streams += [('f','adam','adam',pack|bias),('d','adam','adam',pack|dict(dense_pack_transpose=1,dense_pack_bias=0)),
                    ('bias','adam','adam',pack|bias|dict(dense_pack_bias_only=1))]
        keys = {}
        for label, variant, family, options in streams:
            request = requests[variant]
            stream = create_program_stream(request,family,options)
            directory = path/variant
            if (variant,stream.key) not in artifacts:
                build_program_stream(directory,(engines[variant],),stream.argument_types,stream.emit,stream.key,
                                     keep_prj=True,contract=request.stream_contract)
                artifacts.add((variant,stream.key))
            keys[label] = (variant,stream.key)
        (path/(name+'-legacy.json')).write_text(json.dumps(keys))


def run(path, name):
    import numpy as np
    import pyxrt
    from program_catalogue import STREAM_ABI
    marker = STREAM_ABI['completion']
    region = marker['region_bytes']
    old_keys = json.loads((path/(name+'-legacy.json')).read_text())
    case = json.loads((path/(name+'.json')).read_text())
    dev = pyxrt.device(0)
    owners = []
    def image(image_path):
        x = pyxrt.xclbin(str(image_path/'program.xclbin'))
        dev.register_xclbin(x)
        ctx = pyxrt.hw_context(dev,x.get_uuid())
        owners.extend((x,ctx))
        return pyxrt.kernel(ctx,'MLIR_AIE')
    kernels = {variant:image(path/variant) for variant in ('adam','loss')}
    kernels['fused'] = image(path)
    todev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    fromdev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def alloc(kernel, group, size):
        return pyxrt.bo(dev,max(size,4096),pyxrt.bo.host_only if group>=3 else pyxrt.bo.cacheable,kernel.group_id(group))

    def instruction(kernel, directory, key):
        code = (directory/(key+'.bin')).read_bytes()
        bo = alloc(kernel,1,len(code)); bo.write(code,0); bo.sync(todev)
        return kernel, bo, len(code)//4

    legacy = {label:instruction(kernels[variant],path/variant,key) for label,(variant,key) in old_keys.items()}
    fused = instruction(kernels['fused'],path,case['key'])
    def invoke(compiled,*args):
        kernel, instr, words = compiled
        start = perf_counter_ns()
        state = kernel(3,instr,words,*args).wait(15000)
        elapsed = perf_counter_ns()-start
        if state!=pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f'A/B dispatch {state}; do not retry')
        return elapsed/1e6

    sizes = case['bytes']
    def fresh(group,n): return alloc(kernels['fused'],group,n)
    def raw(bo, count, offset=0): return np.frombuffer(bo.map(),np.uint16,count=count,offset=offset)
    s0,s1 = fresh(3,sizes[0]),fresh(5,sizes[0])
    t0,t1 = fresh(3,sizes[0]),fresh(5,sizes[0])
    gradient = fresh(4,sizes[1])
    f,d = fresh(6,sizes[3]),fresh(7,sizes[4])
    old_f,old_d = fresh(5,sizes[3]),fresh(5,case['d_bytes'])
    bias = fresh(4,((SHAPES[name][1]+1023)//1024)*STATE_BYTES)
    controls = fresh(4,4*STATE_BYTES)
    unused = fresh(6,4096)
    count = sizes[0]//STATE_BYTES
    g = raw(gradient,count*CHUNK,region).reshape(count,CHUNK)
    legacy_g = pyxrt.bo(gradient,count*CHUNK*2,region)
    f_region = raw(f,sizes[3]//2)
    d_region = raw(d,case['d_bytes']//2)
    f_old = raw(old_f,len(f_region))
    d_old = raw(old_d,len(d_region))
    b = raw(bias,bias.size()//2).reshape(-1,5120)
    b[:,2048:3072] = 0x3dcb
    bias.sync(todev)
    rng = np.random.default_rng(414)
    witness = np.array([0,0x8000,1,0x8001,0x007f,0x807f,0x3180,0x7180,0xf180,0x3b12,0xba7f],np.uint16)
    # V has nonnegative inputs; include exact zeros and subnormals.
    init = raw(s0,count*5120).reshape(count,5120)
    init.fill(0)
    for at in range(0,count,256):
        span = init[at:at+256,2048:]
        span[:] = rng.choice(witness,span.shape)
        span[:,2048:] &= np.uint16(0x7fff)
    raw(t0,count*5120)[:] = init.reshape(-1)
    s0.sync(todev); t0.sync(todev)
    runs=[]
    for step in range(3):
        print(name,'step',step,flush=True)
        for at in range(0,count,256):
            span=g[at:at+256]
            span[:]=rng.choice(witness,span.shape)
        g[case['values']//1024:] = 0
        scalars = np.array([-0.05/(1-.9**(step+1)),1/(1-.999**(step+1))**.5,1e-8,.1,.999,.001,
                            .03 if step==0 else 0.,1. if step==0 else .9985],np.float32)
        np.frombuffer(gradient.map(),np.float32,count=8)[:] = scalars
        np.frombuffer(controls.map(),np.float32).reshape(4,-1)[:,:8] = scalars
        gradient.sync(todev); controls.sync(todev)
        for target in (s1,t1):
            raw(target,count*5120).fill(0x55aa); target.sync(todev)
        f_region.fill(0xa55a); f.sync(todev)
        d_region.fill(0xa55a); d.sync(todev)
        a = [invoke(legacy['widen'],legacy_g,unused,s0,unused,d)]
        for i in range(0,count,WINDOW):
            n = min(WINDOW,count-i)
            x = pyxrt.bo(s0,n*STATE_BYTES,i*STATE_BYTES)
            y = pyxrt.bo(s1,n*STATE_BYTES,i*STATE_BYTES)
            a.append(invoke(legacy[f'adam{i//WINDOW}'],x,controls,y,unused,d))
        a.extend((invoke(legacy['f'],s1,bias,old_f,unused,d),invoke(legacy['d'],s1,bias,old_d,unused,d)))
        b_ms = invoke(fused,t0,gradient,t1,f,d)
        bias_ms = invoke(legacy['bias'],unused,bias,f,unused,d)
        for target in (s1,t1,old_f,old_d,f,d): target.sync(fromdev)
        np.testing.assert_array_equal(raw(s1,count*5120),raw(t1,count*5120))
        np.testing.assert_array_equal(f_old,f_region)
        np.testing.assert_array_equal(d_old,d_region)
        runs.append(dict(legacy_ms=a,fused_ms=b_ms,bias_ms=bias_ms,ns_per_value=b_ms*1e6/case['values']))
        s0,s1=s1,s0; t0,t1=t1,t0
    print(json.dumps(dict(shape=name,runs=runs,exact=True,fused_words=fused[2],workers=32)),flush=True)


if __name__=='__main__':
    import os
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('action',choices=('build','run','_worker'))
    p.add_argument('shape',choices=('h1','fc2','pad','all'))
    a=p.parse_args()
    if a.action=='build': build(a.path.resolve(),('h1','fc2','pad') if a.shape=='all' else (a.shape,))
    elif a.action=='_worker': run(a.path.resolve(),a.shape)
    else:
        if 'NPU_DISPATCH_TIMEOUT_MS' in os.environ: p.error('default watchdog required')
        from run_dma_bandwidth_hw import guarded
        # Includes the setup and comparison of six full state/pack owners
        # at FC2, three chained steps and legacy image switches.
        guarded(a.path.resolve(),budget='90s',command=[sys.executable,str(Path(__file__).resolve()),
                                                     str(a.path.resolve()),'_worker',a.shape])
