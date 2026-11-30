"""Oversized direct log-softmax: ordered row sweeps on independent workers."""
from dataclasses import dataclass
from stage_storage import FrameStorage, StorageType

FRAME = 4096
ITER = 64
MAX_STEP = 1 << 22  # 20-bit shim word stride, in bytes


def storage(name, length, depth=1):
    return FrameStorage(name, (length,), StorageType.BYTE, depth)


SWEEP_CORE = (storage('ce_carry',32), storage('ce_stat_in',8), storage('ce_stat_out',8))
# One local packet cohort: up to four rows, two inputs and one output.
SWEEP_MEMORY = (storage('ce_sweep_io',4*3*FRAME),)


def sweep_kernel_specs(spec):
    return (spec('float_ce_sweep_begin',('carry','stats','i32'),('-Oz',)),
            spec('float_ce_sweep_step',('direct','carry','direct')+('i32',)*4,('-Oz',)),
            spec('float_ce_sweep_finish',('carry','stats','i32','i32'),('-Oz',)),
            spec('float_ce_sweep_subtract',('direct',)*3+('i32','i32'),('-Oz',)))


def bind_sweeps(binding, layout, kernels):
    from aie.dialects import arith, scf
    from aie.extras.dialects.arith import constant
    from aie.ir import InsertionPoint, IntegerType
    from aie.iron.controlflow import range_
    from arena_port import ArenaPort, frame_view

    p=binding.parameters
    ie,iff,de,df,oe,of,_=binding.locks
    def port(name,acquire,release,cursor):
        return ArenaPort(binding.arena,layout.frame(name),acquire,release,binding.cursors,cursor,depth=1)
    x=port('first',iff,ie,0)
    si=port('ce_stat_in',df,de,1)
    so=port('ce_stat_out',oe,of,2)
    scaled=port('second',df,de,1)
    z=port('result',oe,of,2)
    i32=IntegerType.get_signless(32)
    def eq(a,b): return arith.cmpi(arith.CmpIPredicate.eq,a,b)
    def ne(a,b): return arith.cmpi(arith.CmpIPredicate.ne,a,b)
    def when(cond, then, otherwise=None):
        branch=scf.IfOp(cond,has_else=otherwise is not None)
        with InsertionPoint(branch.then_block):
            then();scf.YieldOp([])
        if otherwise is not None:
            with InsertionPoint(branch.else_block):
                otherwise();scf.YieldOp([])

    def emit():
        c=lambda n:constant(n,i32)
        phase,rows,values,classes,bf16=(p[i] for i in range(8,13))
        x.reset();si.reset();so.reset()
        produce=arith.ori(eq(phase,c(2)),eq(phase,c(4)))
        subtract=eq(phase,c(5))
        state=frame_view(binding.arena,layout.frame('ce_carry'))
        read_stat=arith.andi(arith.andi(ne(phase,c(0)),ne(phase,c(3))),ne(phase,c(5)))
        write_stat=arith.ori(arith.ori(eq(phase,c(0)),eq(phase,c(1))),eq(phase,c(3)))
        def begin():
            arg=si.acquire(1)
            kernels['float_ce_sweep_begin'](state,arg,phase)
            si.release(1)
        def finish():
            arg=so.acquire(1)
            kernels['float_ce_sweep_finish'](state,arg,phase,bf16)
            so.release(1)
        for _ in range_(rows):
            when(read_stat,begin,lambda:kernels['float_ce_sweep_begin'](state,si.current(),phase))
            for i in range_(arith.divui(classes+values-1,values)):
                left=classes-arith.index_cast(i32,i)*values
                n=arith.minui(values,left)
                inp=x.acquire(1)
                def step():
                    when(produce,z.wait)
                    kernels['float_ce_sweep_step'](inp,state,z.current(),c(0),n,phase,bf16)
                    when(produce,lambda:z.release(1))
                def sub():
                    term=scaled.acquire(1); out=z.acquire(1)
                    kernels['float_ce_sweep_subtract'](inp,term,out,n,bf16)
                    scaled.release(1);z.release(1)
                when(subtract,sub,step)
                x.release(1)
            when(write_stat,finish)
    return emit


@dataclass(frozen=True)
class LogSoftmaxSweeps:
    log_softmax_sweeps: str

    @property
    def geometry(self):
        parts=self.log_softmax_sweeps.split('x')
        if len(parts) not in (3,4) or any(not s.isascii() or not s.isdecimal() for s in parts):
            raise ValueError('invalid oversized log-softmax descriptor')
        values=tuple(map(int,parts))
        if len(values)==4 and values[3]!=1:
            raise ValueError('invalid oversized log-softmax backward flag')
        return values[:3]

    @property
    def backward(self): return self.log_softmax_sweeps.count('x')==3

    def __post_init__(self):
        rows,classes,bf16=self.geometry
        if not (rows>0 and bf16 in (0,1) and FRAME<self.row_bytes and self.row_bytes%4==0 and self.bytes<=1<<28):
            raise ValueError('invalid oversized log-softmax geometry')

    @property
    def row_bytes(self): return self.geometry[1]*(2 if self.geometry[2] else 4)
    @property
    def bytes(self): return self.geometry[0]*self.row_bytes
    @property
    def scale_offset(self): return self.geometry[0]*8
    @property
    def scratch_bytes(self):
        rows,classes,_=self.geometry
        return self.scale_offset+(rows*classes*4 if self.backward else 0)
    @property
    def key(self): return 'float_ce_log_sweeps'+self.log_softmax_sweeps


def emit_log_softmax_sweeps(program,dma,source,aux,target,scratch,spec,complete,*,phases=None):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from dma_program import DmaFrame, DmaLocks, ResidentDmaWave
    from split_transfers import output_depth,start_dispatch

    rows,classes,bf16=spec.geometry
    element=2 if bf16 else 4
    ratio=4//element
    width=FRAME//ratio if spec.backward else FRAME
    full,tail=divmod(spec.row_bytes,width)
    array=program.array
    columns,parts=len(array.shims),len(PACKET_ROWS)
    workers=columns*parts
    cs,ms=program.placement.core.stage('float_ce_log'),program.placement.memory.stage('float_ce_log')

    def local(col,nrows,reads,out):
        """One counted packet ring pass sends one frame to each active row."""
        mem=array.memory[col]
        base=ms.frame('ce_sweep_io').offset
        rings,packets=[],[]
        slot=parts*FRAME
        def bd(owner,n,at,a,b,take=1,send=1,packet=None):
            return DmaFrame(owner.arena,n,at,packet,DmaLocks(owner.locks[a],owner.locks[b],take,send))
        def ring(tile,d,ch,views):
            rings.append(dma.configure_ring(tile,d,ch,views))
        for i,(name,bytes_) in enumerate(reads):
            if name=='ce_stat_in': i=1  # never share the payload ingress slot
            lock=0 if i==0 else 10
            assert nrows*bytes_<=slot
            at=base+i*slot
            ring(mem.tile,D.S2MM,4+i,[bd(mem,nrows*bytes_,at,lock,lock+1,INPUT_PARTS,INPUT_PARTS)])
            # The last packet consumes and returns the unused row credits.
            # Leaving ready credits live would let the next ring read stale bytes.
            packets.append(tuple(bd(mem,bytes_,at+r*bytes_,lock+1,lock,credits,credits,(0,PACKET_ROWS[r]))
                                 for r in range(nrows) for credits in
                                 (INPUT_PARTS-nrows+1 if r+1==nrows else 1,)))
        if reads:
            ring(mem.tile,D.MM2S,0,[f for row in zip(*packets,strict=True) for f in row])
        if out:
            name,bytes_=out
            assert nrows*bytes_<=slot
            output=base+2*slot
        drains=[]
        for r,core in enumerate(array.cores[col][:nrows]):
            if reads:
                ring(core.tile,D.S2MM,0,[bd(core,n,cs.frame(name).offset,0 if name=='first' else 2,
                                           1 if name=='first' else 3) for name,n in reads])
            if out:
                lock=2+2*r
                at=output+r*bytes_
                ring(core.tile,D.MM2S,0,[bd(core,bytes_,cs.frame(name).offset,5,4)])
                ring(mem.tile,D.S2MM,r,[bd(mem,bytes_,at,lock,lock+1)])
                drains.append(bd(mem,bytes_,at,lock+1,lock))
        if drains: ring(mem.tile,D.MM2S,1,drains)
        return tuple(rings)

    def taps(arg,at,n,size,pitch,count):
        if count==1 and (n==1 or pitch==size):
            return (DmaFrame(arg,n*size,at),)
        if pitch>=MAX_STEP:
            assert count==1
            return tuple(DmaFrame(arg,size,at+i*pitch) for i in range(n))
        # 4096 bytes need two counted inner axes, not a 1024-word wrap.
        unit=1024 if size==FRAME else size
        return (DmaFrame(arg,n*size,at,dimensions=(
            (count,size if count>1 else 0),(n,pitch if n>1 else 4),(size//unit,unit),(unit,1))),)

    if phases is None: phases=(3,4,5) if spec.backward else (0,1,2)
    full_rows=rows//workers*workers
    segments=tuple((a,b) for a,b in ((0,full_rows),(full_rows,rows)) if a<b)
    # All sweeps of the residual cohort use its own packet geometry.
    # Rows have no inter-cohort dependencies, including backward stats.
    for lo,hi,sweep in ((a,b,s) for a,b in segments for s in phases):
        stat_in=sweep in (1,2,4)
        stat_out=sweep in (0,1,3)
        src=aux if sweep==4 else source
        dst=scratch if sweep==4 else target
        rate=ratio if sweep==4 else 1
        cap=1 if spec.row_bytes*(ratio if sweep in (4,5) else 1)>=MAX_STEP else ITER
        program.select_engine('float_ce_log')
        output_depth(array,1)
        for c in range(columns):
            for lid in (0,10):npu_write32(address=lock_value_address(c,1,lid),value=INPUT_PARTS)
            for r in range(parts):
                for lid in (0,2):npu_write32(address=lock_value_address(c,r+2,lid),value=1)
        def dispatch(nrows):
            start_dispatch(array,lambda c,r:(0,)*7+(1,sweep,(nrows+workers-1-c*parts-r)//workers,
                                             width//element,classes,bf16,0,0)+(0,)*8)
        dispatch(hi-lo)
        local_banks,shim_banks={},{}

        def clear():
            for bank,_ in shim_banks.values():bank.finish()
            dma.free_synced(tuple(t for ring,_ in local_banks.values() for t in ring))
            local_banks.clear();shim_banks.clear()

        for first in range(lo,hi,workers):
            mask=tuple(min(parts,max(0,hi-first-c*parts)) for c in range(columns))
            # Total passes per ring. Input tokens may leave one staged input
            # and one core frame live; a payload/stat drain fences them all.
            def wave(reads,out,count,*,fenced):
                specs,term,used=[],[],[]
                for c,nrows in enumerate(mask):
                    if not nrows:continue
                    row=first+c*parts
                    key=(c,nrows,tuple((name,n) for name,_,_,_,n in reads),
                               None if out is None else (out[0],out[-1]))
                    if key not in local_banks:
                        local_banks[key]=(local(c,nrows,key[2],key[3]),0)
                    ring,progress=local_banks[key]
                    for t in ring:dma.queue_ring(t,count)
                    local_banks[key]=(ring,progress+count)
                    used.append(key)
                    shim=array.shims[c]
                    if out:
                        _,arg,base,pitch,n=out
                        term.append(len(specs))
                        specs.append((shim,D.S2MM,0,taps(arg,base+row*pitch,nrows,n,pitch,count),count-1,True))
                    for i,(name,arg,base,pitch,n) in enumerate(reads):
                        if name=='ce_stat_in': i=1
                        if not out:term.append(len(specs))
                        specs.append((shim,D.MM2S,i,taps(arg,base+row*pitch,nrows,n,pitch,count),count-1,not out))
                signature=ResidentDmaWave.fixed_signature(specs,term)
                cached=shim_banks.pop(signature,None)
                if cached is None:
                    # Each column has sixteen shim descriptors, regardless
                    # of the number of cohorts. Retain only fitting banks.
                    cost=max(sum(len(fs) for tile,_,_,fs,_,_ in specs if tile.col.value==c)
                             for c in range(columns))
                    while sum(n for _,n in shim_banks.values())+cost>16:
                        shim_banks.pop(next(iter(shim_banks)))[0].finish()
                    resident=ResidentDmaWave(dma)
                else:resident,cost=cached
                resident.launch(specs,term)
                if cached is None:dma.resources.park_synced(tuple(t.lease for t in resident.tasks))
                shim_banks[signature]=(resident,cost)
                for key in used:
                    ring,progress=local_banks[key]
                    for t in ring:dma.ring_progress(t,progress if fenced else max(0,progress-2))

            if stat_in:
                wave((('ce_stat_in',scratch,0,8,8),),None,1,fenced=False)
            for start in range(0,full+bool(tail),cap):
                # Split the short final frame from the counted full frames.
                n=min(cap,full-start)
                if n>0:
                    at=start*width
                    reads=(('first',src,at,spec.row_bytes,width),)
                    if sweep==5:reads+=(('second',scratch,spec.scale_offset+at*ratio,spec.row_bytes*ratio,width*ratio),)
                    out=None if stat_out else ('result',dst,(spec.scale_offset if sweep==4 else 0)+at*rate,spec.row_bytes*rate,width*rate)
                    wave(reads,out,n,fenced=not stat_out)
                if tail and start+cap>full:
                    at=full*width
                    reads=(('first',src,at,spec.row_bytes,tail),)
                    if sweep==5:reads+=(('second',scratch,spec.scale_offset+at*ratio,spec.row_bytes*ratio,tail*ratio),)
                    out=None if stat_out else ('result',dst,(spec.scale_offset if sweep==4 else 0)+at*rate,spec.row_bytes*rate,tail*rate)
                    wave(reads,out,1,fenced=not stat_out)
            if stat_out:
                wave((),('ce_stat_out',scratch,0,8,8),1,fenced=True)
            for ring,progress in local_banks.values():
                for t in ring:dma.ring_progress(t,progress)
        clear()
        complete(())
    for c in range(columns):
        for lid in (0,10):npu_write32(address=lock_value_address(c,1,lid),value=2*INPUT_PARTS)
        for r in range(parts):
            for lid in (0,2):npu_write32(address=lock_value_address(c,r+2,lid),value=2)
