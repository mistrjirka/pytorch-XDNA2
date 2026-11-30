"""Original Float log-softmax and NLL frame engine."""
from dataclasses import dataclass
from stage_storage import FrameStorage, StageStorage, StorageType, require_integer
from float_ce_sweeps import SWEEP_CORE, SWEEP_MEMORY, bind_sweeps, sweep_kernel_specs
from float_ce_nll import CORE as NLL_CORE, MEMORY as NLL_MEMORY, bind_nll, kernel_specs as nll_kernels
INPUT_BYTES=4096
CORE_OUTPUT_BYTES=1024
OUTPUT_BYTES=4*CORE_OUTPUT_BYTES
CORE=StageStorage('float_ce',(FrameStorage('in',(INPUT_BYTES,),StorageType.BYTE,2),
                             FrameStorage('out',(CORE_OUTPUT_BYTES,),StorageType.BYTE,2)),2048)
MEMORY=StageStorage('float_ce',(FrameStorage('in',(INPUT_BYTES,),StorageType.BYTE,2),
                               FrameStorage('out',(OUTPUT_BYTES,),StorageType.BYTE,2)),0)
# Separate layouts: legacy output consists of four core slices. Direct rows
# belong to one core; all three DMA slots are whole 4 KiB payload frames.
DIRECT=tuple(FrameStorage(name, (INPUT_BYTES,), StorageType.BYTE, 2)
             for name in ('first','second','result'))
@dataclass(frozen=True)
class FloatCE:
    tasks:int
    def __post_init__(self):
        require_integer(self.tasks,'Float CE task count')
        if self.tasks>16:raise ValueError('Float CE stream exceeds sixteen finite frames')
    @property
    def key(self):return f'float_ce_n{self.tasks}'

def float_ce_engine():
    return _engine('float_ce', 'LEGACY')

def float_ce_log_engine(fragments=('rows','sweeps')):
    return _engine('float_ce_log', 'LOG', fragments)

def float_ce_nll_engine(fragments=('fitted','indexed')):
    return _engine('float_ce_nll', 'NLL', fragments)

def _engine(name, variant, fragments=()):
    from pathlib import Path
    import numpy as np
    from aie.iron.controlflow import range_
    from shared_program import ImageEngine,PreparedEngine
    from arena_port import ArenaPort
    from float_ce_nll import bind_index_weights
    from kernel_declarations import KernelSpec,declare_kernels
    def prepare():
        specs = {
            'LEGACY': (KernelSpec('float_ce_frame_kernel',('input','output'),('-Oz',)),),
            'LOG': (KernelSpec('float_ce_log_rows',('direct',)*3+('i32',)*4,('-Oz',)),)+sweep_kernel_specs(KernelSpec),
            'NLL': nll_kernels(KernelSpec),
        }[variant]
        flags=('-DXDNA_CE_'+variant,)
        if variant=='LOG':
            if 'rows' not in fragments:
                specs=tuple(s for s in specs if s.symbol!='float_ce_log_rows')
                flags+=('-DXDNA_CE_LOG_NO_ROWS',)
            if 'sweeps' not in fragments:
                specs=tuple(s for s in specs if '_sweep_' not in s.symbol)
                flags+=('-DXDNA_CE_LOG_NO_SWEEPS',)
        if variant=='NLL':
            if 'fitted' not in fragments:
                specs=tuple(s for s in specs if s.symbol!='float_ce_nll_rows_step')
                flags+=('-DXDNA_CE_NLL_NO_FITTED',)
            if 'indexed' not in fragments:
                specs=tuple(s for s in specs if '_index_' not in s.symbol)
                flags+=('-DXDNA_CE_NLL_NO_INDEXED',)
        kernels=declare_kernels(Path(__file__).with_name('float_ce_kernel.cc'),
            {'input':np.ndarray[(INPUT_BYTES,),np.dtype[np.int8]],
             'output':np.ndarray[(CORE_OUTPUT_BYTES,),np.dtype[np.int8]],
             'direct':np.ndarray[(INPUT_BYTES,),np.dtype[np.int8]],
             'carry':np.ndarray[(32,),np.dtype[np.int8]],'stats':np.ndarray[(8,),np.dtype[np.int8]],
             **{ty:np.ndarray[(slot.frame_bytes,),np.dtype[np.int8]] for ty,slot in zip(('np','nc','nw'),NLL_CORE)},
             'i32':np.int32},{},
            # Peano -O2 duplicates the scalar division and log loops. Keep
            # size optimization local to this kernel; other engines keep their flags.
            specs, extra_flags={spec.symbol: flags for spec in specs})
        for kernel in kernels.values(): kernel.resolve()
        def bind(binding,placement,column,row,done):
            layout=placement.core.stage(name)
            ie,iff,de,df,oe,of,ready=binding.locks
            source=ArenaPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
            target=ArenaPort(binding.arena,layout.frame('out'),oe,of,binding.cursors,2)
            sweep=bind_sweeps(binding,layout,kernels) if variant=='LOG' and 'sweeps' in fragments else None
            nll=bind_nll(binding,layout,kernels) if variant=='NLL' and 'fitted' in fragments and column==row==0 else None
            indexed=bind_index_weights(binding,layout,kernels,column==row==0) if variant=='NLL' and 'indexed' in fragments else None
            def emit():
                if variant=='LEGACY':
                    source.reset();target.reset()
                    for _ in range_(binding.parameters[0]):
                        inp=source.acquire(1);out=target.acquire(1)
                        kernels['float_ce_frame_kernel'](inp,out)
                        source.release(1);target.release(1)
                    return
                if variant=='NLL':
                    if nll is not None:nll()
                    if indexed is not None:indexed()
                    return
                if 'rows' in fragments:
                    p=binding.parameters
                    x=ArenaPort(binding.arena,layout.frame('first'),iff,ie,binding.cursors,0,depth=1)
                    y=ArenaPort(binding.arena,layout.frame('second'),df,de,binding.cursors,1,depth=1)
                    z=ArenaPort(binding.arena,layout.frame('result'),oe,of,binding.cursors,2,depth=1)
                    x.reset();y.reset();z.reset()
                    def visit(rows):
                        a=x.acquire(1); b=y.acquire(1); out=z.acquire(1)
                        kernels['float_ce_log_rows'](a,b,out,rows,p[5],p[6],p[14])
                        x.release(1); y.release(1); z.release(1)
                    for _ in range_(p[1]): visit(p[2])
                    for _ in range_(p[3]): visit(p[4])
                if sweep is not None:
                    for _ in range_(binding.parameters[7]): sweep()
            return emit
        return PreparedEngine(tuple(kernels.values()),bind)
    extra_core,extra_memory={'LEGACY': ((),()), 'LOG': (DIRECT+SWEEP_CORE,DIRECT+SWEEP_MEMORY),
                             'NLL': (DIRECT+NLL_CORE,DIRECT+NLL_MEMORY)}[variant]
    return ImageEngine(name,'ce-split-v1-'+variant.lower()+('+'+'+'.join(fragments) if fragments else ''),
                       StageStorage(name,CORE.frames+extra_core,2048),
                       StageStorage(name,MEMORY.frames+extra_memory,0),128,23,2,prepare)

@dataclass(frozen=True)
class LogSoftmaxRows:
    log_softmax_rows: str

    def __post_init__(self):
        rows, classes, bf16 = self.geometry
        if not (0 < rows <= 0xffffffff and 0 < classes and bf16 in (0,1) and
                self.row_bytes <= INPUT_BYTES and self.row_bytes%4 == 0):
            raise ValueError('invalid direct log-softmax geometry')
        if self.raster:
            c,h,w,base,pitch,step=self.raster
            if not (bf16 and c>0 and c%2==0 and c*h*w==classes and 0<h<=1023 and 0<w<=1023 and
                    2*c<=step and (w+2)*step==pitch and not (base|pitch|step)%4 and pitch*(h+2)<4*(1<<20)):
                raise ValueError('invalid direct log-softmax raster')

    @property
    def geometry(self):
        parts=self.log_softmax_rows.split('x')
        if len(parts) not in (3,4,9) or any(not s.isascii() or not s.isdecimal() for s in parts):
            raise ValueError('invalid direct log-softmax descriptor')
        values=tuple(map(int,parts))
        if len(values)==4 and values[3]!=1:
            raise ValueError('invalid log-softmax backward flag')
        return values[:3]

    @property
    def raster(self):
        fields = self.log_softmax_rows.split('x')
        return tuple(map(int, fields[3:])) if len(fields)==9 else ()

    @property
    def source_bytes(self):
        if not self.raster:
            return self.bytes
        c,h,w,base,pitch,step=self.raster
        return base+(self.geometry[0]*(h+2)-3)*pitch+(w-1)*step+2*c

    @property
    def backward(self): return self.log_softmax_rows.count('x')==3

    @property
    def row_bytes(self): return self.geometry[1]*(2 if self.geometry[2] else 4)

    @property
    def bytes(self): return self.geometry[0]*self.row_bytes

    @property
    def key(self): return 'float_ce_log_rows'+self.log_softmax_rows


def emit_log_softmax_rows(program,dma,source,aux,target,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from column_workers import split_range
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame,output_depth,start_dispatch

    rows,classes,bf16=spec.geometry
    array=program.array
    columns,lanes=len(array.shims),len(PACKET_ROWS)
    per=min(INPUT_BYTES//spec.row_bytes,max(1,rows//(columns*lanes)))
    if spec.raster: per=min(per,64//lanes)
    full,tail=divmod(rows,per)
    groups,extra=divmod(full,lanes)
    ranges=split_range(groups,min(groups,columns)) if groups else ()
    fringe=tuple([per]*extra+([tail] if tail else []))
    last=min(len(ranges),columns-1)
    kind=bf16|(spec.raster[0]<<1 if spec.raster else 0)
    backward=int(spec.backward)
    def count(c,r):
        return (len(ranges[c]) if c<len(ranges) else 0)+int(c==last and r<extra)
    def params(c,r):
        short=tail if c==last and r==extra else 0
        return (0,count(c,r),per,int(bool(short)),short,classes,kind)+(0,)*7+(backward,)+(0,)*8

    used=tuple(c for c in range(columns) if c<len(ranges) or c==last and fringe)
    program.select_engine('float_ce_log',active=lambda c,r: bool(count(c,r) or (tail and c==last and r==extra)))
    output_depth(array,1,columns=used)
    for c in used:
        for lid in (0,10):npu_write32(address=lock_value_address(c,1,lid),value=INPUT_PARTS)
        for r in range(lanes):
            for lid in (0,2):npu_write32(address=lock_value_address(c,r+2,lid),value=1)
    start_dispatch(array,params)
    cs=program.placement.core.stage('float_ce_log')
    base=program.placement.memory.stage('float_ce_log').frame('ce_sweep_io').offset
    slot=INPUT_BYTES*lanes

    def pipes(c,sizes):
        mb=array.memory[c]
        sizes=tuple(n*spec.row_bytes for n in sizes)
        legs,packets,drains=[],[],[]
        def bd(owner,n,at,a,b,credits=1,packet=None):
            return frame(owner.arena,n,at,DmaLocks(owner.locks[a],owner.locks[b],credits,credits),packet=packet)
        for ch in (0,1):
            lock=10*ch
            legs.append(dma.configure_ring(mb.tile,D.S2MM,4+ch,[bd(mb,sum(sizes),base+ch*slot,lock,lock+1,INPUT_PARTS)]))
        at=base
        for r,n in enumerate(sizes):
            cb=array.cores[c][r]
            credits=INPUT_PARTS-len(sizes)+1 if r+1==len(sizes) else 1
            packet=(0,PACKET_ROWS[r])
            packets.extend((bd(mb,n,at,1,0,credits,packet),bd(mb,n,at+slot,11,10,credits,packet)))
            legs.append(dma.configure_ring(cb.tile,D.S2MM,0,[bd(cb,n,cs.frame('first').offset,0,1),
                                                              bd(cb,n,cs.frame('second').offset,2,3)]))
            legs.append(dma.configure_ring(cb.tile,D.MM2S,0,[bd(cb,n,cs.frame('result').offset,5,4)]))
            lock=2+2*r
            legs.append(dma.configure_ring(mb.tile,D.S2MM,r,[bd(mb,n,at+2*slot,lock,lock+1)]))
            drains.append(bd(mb,n,at+2*slot,lock+1,lock))
            at+=n
        legs.extend((dma.configure_ring(mb.tile,D.MM2S,0,packets),dma.configure_ring(mb.tile,D.MM2S,1,drains)))
        return legs

    def run(work,cap):
        rings={c:pipes(c,sizes) for c,_,_,sizes in work}
        resident=ResidentDmaWave(dma)
        for start in range(0,max(passes for _,_,passes,_ in work),cap):
            specs,sinks,progress=[],[],[]
            for c,first,passes,sizes in work:
                n=min(cap,passes-start)
                if n<=0:continue
                width=sum(sizes)
                first+=start*width
                shim=array.shims[c]
                wr=frame(target,n*width*spec.row_bytes,first*spec.row_bytes)
                sinks.append(len(specs))
                specs.append((shim,D.S2MM,0,(wr,),0,True))
                if spec.raster:
                    channels,h,w,origin,pitch,step=spec.raster
                    sample_pitch=(h+2)*pitch
                    rd=frame(source,spec.row_bytes,origin+first*sample_pitch,
                             dims=((n*width,sample_pitch),(h,pitch),(w,step),(2*channels,1)))
                    specs.extend((shim,D.MM2S,ch,(rd,),n*width-1,False) for ch in (0,1))
                else:
                    for ch,arg in enumerate((source,aux if backward else source)):
                        specs.append((shim,D.MM2S,ch,(frame(arg,wr.length,wr.offset),),0,False))
                for ring in rings[c]:dma.queue_ring(ring,n)
                progress.append((c,start+n))
            resident.launch(specs,sinks)
            for c,done in progress:
                for ring in rings[c]:dma.ring_progress(ring,done)
        resident.finish()
        dma.free_synced([ring for legs in rings.values() for ring in legs])

    if ranges:
        run(tuple((c,r.start*lanes*per,len(r),(per,)*lanes) for c,r in enumerate(ranges)),
            64//(lanes*per) if spec.raster else 1024)
    if fringe:
        run(((last,groups*lanes*per,1,fringe),),1)
    # These one-slot transfers left two-slot ingress users drained but
    # under-credited; restore the shared frame ABI before another engine.
    for c in used:
        for lid in (0,10):npu_write32(address=lock_value_address(c,1,lid),value=2*INPUT_PARTS)
        for r in range(lanes):
            for lid in (0,2):npu_write32(address=lock_value_address(c,r+2,lid),value=2)


def emit_float_ce(program,dma,source,target,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from split_transfers import core_transfers,memory_transfers,output_depth,start_dispatch,frame
    program.select_engine('float_ce');output_depth(program.array,2)
    start_dispatch(program.array,lambda column,row:(spec.tasks if column==0 else 0,)+(0,)*22)
    core=program.placement.core.stage('float_ce');memory=program.placement.memory.stage('float_ce')
    upstream=core_transfers(dma,program.array.cores[0],core,spec.tasks,spec.tasks)
    upstream+=memory_transfers(dma,program.array.memory[0],memory,spec.tasks,spec.tasks,split=False)
    src=dma.configure(program.array.shims[0],D.MM2S,0,[frame(source,spec.tasks*INPUT_BYTES)])
    dst=dma.configure(program.array.shims[0],D.S2MM,0,[frame(target,spec.tasks*OUTPUT_BYTES)],issue_token=True)
    dma.start(*upstream,dst,src)
    dma.retire_drained(upstream+[src,dst],[dst])
