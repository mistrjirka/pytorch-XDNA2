"""Host gate for the actual shared max-pool stripe runtime emitter."""
from collections import Counter
from math import gcd

ZOO_POOLS = {
    'vgg1': (8,64,128,128), 'vgg2': (8,128,64,64), 'vgg3': (8,256,32,32),
    'vgg4': (8,512,16,16), 'vgg5': (8,512,8,8),
    'unet1': (8,32,96,96), 'unet2': (8,64,48,48),
    'resnet64': (32,64,32,32), 'resnet224': (8,64,112,112),
    'lab02': (40,64,64,64), 'lab04': (64,64,64,64),
}


def zoo_pool_absolute(binary, name, mode, report):
    from _structural_dma_cost import emit
    if not mode.startswith(('pool-stripe-', 'split-max', 'threshold-wide')):
        return False
    for label, shape in ZOO_POOLS.items():
        if mode.startswith('pool-stripe-'):
            result=check_stripe(f'pool-stripe-{label}-{mode.split("-")[-1]}',shape,absolute=True)
        elif mode=='threshold-wide':
            result=threshold_absolute(shape)
        else:
            if (label.startswith('resnet')) != (mode=='split-max3'):
                continue
            # Legacy split-max's complete K64 blocks; C32 cannot select it.
            if shape[1]%64:
                continue
            result=split_max_absolute(binary,mode,shape,emit)
        report[f'{name}/{label}']=result
    return True


def split_wave_model(mode, shape, copy):
    b,c,h,w=shape
    div=lambda n,d:(n+d-1)//d
    if not copy:
        # Eight columns, four tap BDs and one sink in each; column zero
        # also holds invariant B. A third group exceeds its 16-BD bank.
        groups=div(b*(h//2+2)*(w//2+2),2048)
        limit=16//(4+1+1)
        waves=div(groups,limit)
        refill=(groups//limit)-1 if groups>=limit else 0
        return {'waves':waves,'templates':waves-refill,'patches':8*(4+1)*limit*refill,
                'task_pushes':(2*8+1)*limit*refill,'refill_syncs':8*refill,
                'ring_pushes':(8*(2+4+5+4)+34)*waves+34*int(mode=='split-max3' and groups%2)}
    # One parity rectangle per active shim column. Frames are 256 values;
    # each standing ring alternates two slots per pass, with 4 queue entries
    # of 256 passes before a terminal drain.
    # Fourth-axis sample boundaries require separate BDs. Any partial
    # sample splits at its two row edges, then at a complete row run.
    block=min(c,128)
    row=(w//2)*block
    plane=(h//2)*row
    assert row%256==0, 'zoo split model assumes complete frame runs in a row'
    start=0
    signatures=[]
    ring_pushes=0
    while start<b*plane:
        frames=min(2*4*256,(b*plane-start)//256)
        while True:
            end=start+frames*256
            cuts=[]
            for p in range(start//plane,div(end,plane)):
                lo,hi=max(start-p*plane,0),min(end-p*plane,plane)
                if lo%row:
                    stop=min(hi,div(lo,row)*row)
                    cuts.append(('partial',stop-lo))
                    lo=stop
                if lo<hi and hi//row>lo//row:
                    cuts.append(('rows',hi//row-lo//row))
                    lo=hi//row*row
                if lo<hi:
                    cuts.append(('partial',hi-lo))
            if 2*len(cuts)<=16:
                break
            frames//=2
            assert frames>0
        signatures.append(tuple(cuts))
        ring_pushes+=8*div(frames//2,256)
        start=end
    replay=[a for a,b in zip(signatures,signatures[1:]) if a==b]
    return {'waves':len(signatures),'templates':len(signatures)-len(replay),
            'patches':8*sum(map(len,replay)),'task_pushes':8*len(replay),
            'refill_syncs':4*len(replay),'ring_pushes':ring_pushes}


def split_max_absolute(binary, mode, shape, emit):
    import subprocess
    commands=subprocess.check_output([str(binary),'emit-'+mode,*map(str,shape)],text=True).splitlines()
    issues=[]
    stages=[]
    cached={}
    for line in commands:
        family,key,args=line.split('\t')
        if key not in cached:
            m=Counter()
            _,shim,_,errors,_,total,reason,_,fixed=emit(family,key,args,encode_unlinked=True,resident_cost=m)
            model=split_wave_model(mode,shape,' --split ' in f' {args} ')
            if any(m[k]!=n for k,n in model.items()):
                issues.append(f'{key}: expected {model}, emitted {dict(m)}')
            delta=48*model['patches']+24*(model['task_pushes']+model['ring_pushes'])+16*model['refill_syncs']
            issues.extend(errors)
            if fixed is None or total!=fixed+delta or not m['waves']:
                issues.append(f'{key}: resident byte model mismatch, {total} != {fixed} + {delta}; {reason}')
            cached[key]={'key':key,'instruction_bytes':total,'fixed_instruction_bytes':fixed,
                         'fixed_over_16KiB':fixed is not None and fixed>16384,
                         'refill_bytes':delta,'wave_model':model,'resident_cost':dict(m),'shim_commands':dict(shim),
                         'fixed_breakdown':{k.split('/',1)[1]:v for k,v in m.items() if k.startswith('fixed_bytes/')}}
        stages.append(cached[key])
    return {'shape':shape,'stages':stages,'issues':issues,
            'instruction_bytes':sum(s['instruction_bytes'] or 0 for s in stages)}


def resident_bytes(placement, stream, dims, wave_model):
    from aie.dialects.aie import AIEDevice, device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from dma_program import ProgramDma
    from shared_program import emit_program
    from _structural_dma_cost import encode_instructions
    from _resident_dma_probe import measure_resident

    counters=Counter()
    def encode(fixed, omit=()):
        with measure_resident(), mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def design():
                program=emit_program(placement)
                @runtime_sequence(*stream.argument_types)
                def body(*args):
                    dma=ProgramDma()
                    dma.probe_fixed=fixed
                    dma.model_resident_rings=True
                    if not fixed:
                        dma.resident_cost=counters
                    stream.emit(program,dma,*args)
                    assert not dma.resources._leases and not dma._rings
            assert ctx.module.operation.verify()
            if omit:
                seq, = [op.operation for block in design.operation.regions[0].blocks
                        for op in block.operations if op.operation.name=='aie.runtime_sequence']
                for op in list(seq.regions[0].blocks[0].operations):
                    if op.operation.name in omit:
                        op.operation.erase()
            return encode_instructions(str(ctx.module))
    total,fixed=encode(False),encode(True)
    no_rtp=encode(True,('aiex.npu.rtp_write',))
    dma_only=encode(True,('aiex.npu.rtp_write','aiex.npu.write32'))
    fixed_parts={'RTP':fixed-no_rtp,'lock_and_dispatch_writes':no_rtp-dma_only,'DMA_and_stream_envelope':dma_only}
    cost={'address_patches':48*counters['patches'], 'task_pushes':24*counters['task_pushes'],
          'ring_pushes':24*counters['ring_pushes'], 'token_syncs':16*counters['refill_syncs']}
    issues=[]
    if any(counters[key]!=n for key,n in wave_model.items()):
        issues.append(f'expected {wave_model}, emitted {dict(counters)}')
    if total!=fixed+sum(cost.values()):
        issues.append(f'encoded {total} != fixed {fixed} + refill {sum(cost.values())}')
    return {'shape':dims,'instruction_bytes':total,'fixed_instruction_bytes':fixed,
            'fixed_over_16KiB':fixed>16384,'fixed_breakdown':fixed_parts,
            'refill_breakdown':cost,'wave_model':wave_model,'resident_cost':dict(counters),'issues':issues}


def threshold_absolute(dims):
    from float_loss import float_loss_engine
    from program_catalogue import FloatLossRequest, ProgramRequest
    from program_streams import create_program_stream
    from shared_program import place_program

    b,c,h,w=dims
    p=64 if c<=64 else 128
    planes=(c+p-1)//p
    frames=2*((b*(h+2)*(w+2)*p*2+2047)//2048)
    pitch=frames*1024
    placement=place_program((float_loss_engine(('threshold',)),))
    stream=create_program_stream(ProgramRequest((FloatLossRequest(('threshold',)),)), 'float_loss',
                                 {'bf16_threshold_backward':f'{frames}x{planes}x{pitch}x{pitch}x{pitch}'})
    pairs=frames//2
    limit=(1024//pairs)*pairs if frames<=1024 else min(1024,pairs)
    counts=[min(limit,planes*pairs-start) for start in range(0,planes*pairs,limit)]
    # Template compatibility: ND planes at a fixed pitch, or a contiguous
    # wide plane split at the ring boundary and (if needed) the plane end.
    cuts=[]
    for start,n in zip(range(0,planes*pairs,limit),counts,strict=True):
        if frames<=1024:
            cuts.append((n,))
        else:
            head=min(n,pairs-start%pairs)
            cuts.append((head,n-head) if n>head else (head,))
    replay=[cut for previous,cut in zip(cuts,cuts[1:]) if previous==cut]
    model={'waves':len(counts),'templates':len(counts)-len(replay),
           'ring_pushes':7*sum((n+255)//256 for n in counts) if planes*pairs>256 else 0,
           'patches':3*sum(map(len,replay)), 'task_pushes':3*len(replay),'refill_syncs':len(replay)}
    return resident_bytes(placement,stream,dims,model)


def check_stripe(mode, dims, *, absolute=False):
    from aie.dialects.aie import AIEDevice, device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from dma_program import ProgramDma
    from max_pool_stripe import StripeStream, max_pool_stripe_engine
    from program_catalogue import MaxPoolStripeRequest, ProgramRequest
    from program_streams import create_program_stream
    from shared_program import emit_program, place_program

    b,c,h,w=dims
    back=mode.endswith('-bwd')
    oh,ow=h//2,w//2
    k,pad = (3,1) if mode.startswith('pool-stripe-resnet') else (2,0)
    p=64 if c<=64 else 128
    def raster(h,w,e):
        pitch=(w+2)*p*e
        return ((w+3)*p*e,pitch,p*e,(h+2)*b*pitch+(w+3)*p*e)
    high,low,index=raster(h,w,2),raster(oh,ow,2),raster(oh,ow,8)
    layouts=(low,index,high) if back else (high,index,low)
    key='x'.join(map(str,(b,c,h,w,oh,ow,k,k,2,2,pad,pad,1,1,int(back),*sum(layouts,()))))
    spec=StripeStream(key)
    placement=place_program((max_pool_stripe_engine(),))
    assert placement.core.required_bytes<=64*1024 and placement.memory.required_bytes<=512*1024
    core=placement.core.stage('max_pool_stripe')
    tile=placement.memory.stage('max_pool_stripe')
    ingress=2*(ow if back else w)
    egress=2*w if back else 10*ow
    carry=(1+(k-1)//2)*10*ow if back else k*2*w
    limits={'ingress':core.frame('in').frame.frame_bytes//ingress,
            'egress':core.frame('out').frame.frame_bytes//egress,
            'carry':(core.frame('carry').frame.frame_bytes-128)//carry,
            'index_or_staging':(core.frame('indices').frame.frame_bytes//(8*ow) if back
                                else tile.frame('out').frame.frame_bytes//egress)}
    alignment=4 if ow%2 else 2
    common=gcd(*(r[2]//e for r,e in zip(layouts,(2,8,2))))
    lanes=max(n for n in range(alignment,min(limits.values())+1,alignment) if common%n==0)
    assert lanes==spec.lanes
    div=lambda n,d:(n+d-1)//d
    slabs=div(c,lanes)
    pitches=[high[1]*(h+2),low[1]*(oh+2),index[1]*(oh+2)]
    stage_rows=min(1023,tile.frame('out').frame.frame_bytes//(lanes*egress))
    group=0
    if h<=1023 and (back or oh<=stage_rows):
        # A fourth-dimension iteration has 6 bits and a 20-bit word step.
        group=1 if max(pitches)>4*(1<<20) else min(64,(4*256)//h)
        waves=slabs*div(b,group)
        bds=111+2*back+3*waves
    elif back:
        # Output row wrap is the first bound. A 2x2/s2 inverse at an
        # odd band boundary already read the final dY row of that pair;
        # a one-row tail therefore configures only its sink.
        bands=div(h,1023)
        ingress_bands=sum(div(min((j+1)*1023,h),2)>div(j*1023,2) for j in range(bands))
        waves=slabs*b*bands
        bds=113+waves+2*slabs*b*ingress_bands
    else:
        # Each drain stages V then I. Two input rows for each output row.
        waves=slabs*b*div(oh,min(stage_rows,1023//2))
        bds=108+6*waves
    sizes=[min(group,b-start) for _ in range(slabs) for start in range(0,b,group)] if group else []
    replays=sum(a==b for a,b in zip(sizes,sizes[1:]))
    expected={'aie.dma_bd':bds-3*replays,'aiex.dma_await_task':8+(0 if group else waves),
              'aiex.npu.sync':waves if group else 0}
    stream=create_program_stream(ProgramRequest((MaxPoolStripeRequest(),)),'max_pool_stripe',{'stripe':key})
    if absolute:
        assert group>0, 'zoo fixture must use the whole-sheet path'
        ingress_rows=oh if back else h
        result_rows=h if back else oh
        ring_pushes=sum((4 if back else 3)*div(n*ingress_rows,256)
                        +(3 if back else 1)*div(n*result_rows,256)
                        +(0 if back else 2)*div(n,256) for n in sizes)
        model={'waves':waves,'templates':waves-replays,'ring_pushes':ring_pushes,
               'patches':3*replays,'task_pushes':(3 if back else 2)*replays,'refill_syncs':replays}
        return resident_bytes(placement,stream,dims,model)
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def design():
            program=emit_program(placement)
            @runtime_sequence(*stream.argument_types)
            def body(*args):
                stream.emit(program,ProgramDma(),*args)
        assert ctx.module.operation.verify()
        text=str(ctx.module)
    counts={k:text.count(k+('' if k=='aiex.npu.sync' else '(')) for k in expected}
    return {'shape':dims,'actions':1,'lanes':lanes,'waves':waves,'group':group,'batch_pitch_bytes':pitches,
            'lane_limits':limits,'stage_rows':stage_rows,'expected':expected,'operations':counts,
            'instruction_bytes':None,'issues':[] if counts==expected else ['stripe BD/drain formula mismatch']}
