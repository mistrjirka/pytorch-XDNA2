"""Direct NLL for one weight-table tile. All row carries live in L1."""
from dataclasses import dataclass
from stage_storage import FrameStorage, StorageType

FRAME=4096
REGION=1<<28
PARAMS=FRAME+8
INDEX_WEIGHT_SLABS=64
INDEX_RECORD_BYTES=24
INDEX_RECORDS=FRAME//INDEX_RECORD_BYTES
# Two two-slot × 256-repeat chains plus one nonempty remainder. A
# remainder has at most 1024 Float words, so also fits one payload slot.
INDEX_CAPTURE_ROWS=20
INDEX_CAPTURE_SLOTS=1024

def slot(name,n): return FrameStorage(name,(n,),StorageType.BYTE,1)
CORE=(slot('nll_params',PARAMS),slot('nll_carry',64),slot('nll_work',5120))
MEMORY=(CORE[0],)


def kernel_specs(spec):
    return (spec('float_ce_nll_reset',('nc',),('-Oz',)),
            spec('float_ce_nll_rows_step',('direct','direct','np','direct','nc','nw')+('i32',)*6,('-Oz',)),
            spec('float_ce_nll_end',('nc','direct'),('-Oz',)),
            spec('float_ce_nll_index_weight',('direct',)*3+('i32',)*2,('-Oz',)),
            spec('float_ce_nll_index_merge',('direct',)*3+('nc',)+('i32',)*5,('-Oz',)),
            spec('float_ce_nll_index_label',('direct',)*2+('i32',)*5,('-Oz',)),
            spec('float_ce_nll_index_logit',('direct',)*2+('i32',)*2,('-Oz',)),
            spec('float_ce_nll_index_sort',('direct','i32','i32'),('-Oz',)),
            spec('float_ce_nll_index_finish',('direct','direct','nc','nw')+('i32',)*3,('-Oz',)),
            spec('float_ce_nll_index_status',('direct','nc','i32'),('-Oz',)),
            spec('float_ce_nll_index_error',('direct','nc'),('-Oz',)),
            spec('float_ce_nll_index_scatter',('direct','direct')+('i32',)*5,('-Oz',)))


def bind_index_weights(binding,layout,kernels,primary):
    from aie.dialects import arith,scf,memref
    from aie.iron.controlflow import range_
    from aie.ir import IntegerType,IndexType,InsertionPoint,MemRefType
    from arena_port import ArenaPort,frame_view

    ie,iff,de,df,oe,of,_=binding.locks
    p=binding.parameters
    weights=ArenaPort(binding.arena,layout.frame('second'),df,de,binding.cursors,1)
    target=ArenaPort(binding.arena,layout.frame('result'),oe,of,binding.cursors,2)
    i8,i32=(IntegerType.get_signless(n) for n in (8,32))
    def label_runs():
        zero=arith.constant(i32,0)
        runs=arith.select(arith.cmpi(arith.CmpIPredicate.eq,p[15],zero),p[17],zero)
        for visit in range_(runs):
            weights.reset();target.reset()
            labels=weights.acquire(1);out=target.acquire(1)
            first=p[12]+arith.index_cast(i32,visit)*p[11]*p[19]
            for j in range_(p[11]):
                kernels['float_ce_nll_index_label'](labels,out,arith.index_cast(i32,j),first,p[5],p[21],p[22])
            kernels['float_ce_nll_index_sort'](out,p[11],zero)
            weights.release(1);target.release(1)
    if not primary:
        def discard():
            weights.reset()
            for _ in range_(p[13]):
                weights.wait()
                weights.release(1)
            label_runs()
        return discard
    source=ArenaPort(binding.arena,layout.frame('first'),iff,ie,binding.cursors,0)

    def emit():
        for _ in range_(p[0]):
            source.reset();weights.reset();target.reset()
            cursor=frame_view(binding.arena,layout.frame('nll_carry'))
            cursor[0]=arith.constant(i8,0)
            cursor[1]=arith.constant(i8,0)
            weights.wait()

            def visit(n):
                rows=source.acquire(1)
                out=target.acquire(1)
                for j in range_(n):
                    off=j*INDEX_RECORD_BYTES
                    word=lambda k:arith.extui(i32,rows[off+k])
                    label=word(0)+arith.shli(word(1),arith.constant(i32,8))
                    valid=arith.cmpi(arith.CmpIPredicate.eq,arith.andi(word(20),arith.constant(i32,11)),arith.constant(i32,0))
                    desired=arith.minui(arith.divui(label,p[14]),arith.constant(i32,INDEX_WEIGHT_SLABS))
                    current=arith.extui(i32,cursor[0])
                    next_slab=arith.select(valid,desired,current)
                    for _ in range_(arith.subi(next_slab,current)):
                        weights.release(1)
                        weights.wait()
                    cursor[0]=arith.trunci(i8,next_slab)
                    kernels['float_ce_nll_index_weight'](rows,weights.current(),out,arith.index_cast(i32,j),arith.muli(next_slab,p[14]))
                kernels['float_ce_nll_index_status'](out,cursor,n)
                kernels['float_ce_nll_index_sort'](out,n,arith.constant(i32,1))
                source.release(1)
                target.release(1)

            for _ in range_(p[1]):visit(p[2])
            for _ in range_(p[3]):visit(p[4])
            # Even an all-ignored loss consumes the complete, finite table
            # so the same stage fence retires both producer and peer BDs.
            for _ in range_(arith.subi(arith.constant(i32,INDEX_WEIGHT_SLABS),arith.extui(i32,cursor[0]))):
                weights.release(1)
                weights.wait()
            weights.release(1)
            for _ in range_(p[16]):
                out=target.acquire(1)
                kernels['float_ce_nll_index_error'](out,cursor)
                target.release(1)
        zero=arith.constant(i32,0)
        is_index=arith.cmpi(arith.CmpIPredicate.eq,p[15],zero)
        label_runs()
        for _ in range_(arith.select(is_index,p[18],zero)):
            source.reset();target.reset()
            rec=source.acquire(1)
            for j in range_(arith.constant(i32,INDEX_CAPTURE_SLOTS)):
                out=target.acquire(1)
                kernels['float_ce_nll_index_scatter'](rec,out,p[11],p[5],arith.muli(arith.index_cast(i32,j),p[14]),p[14],p[20])
                target.release(1)
            out=target.acquire(1)
            kernels['float_ce_nll_index_scatter'](rec,out,p[11],p[5],arith.muli(arith.constant(i32,INDEX_CAPTURE_SLOTS),p[14]),p[12],p[20])
            target.release(1);source.release(1)
        for visit in range_(p[10]):
            source.reset();weights.reset();target.reset()
            first=p[12]+arith.index_cast(i32,visit)*p[11]
            state=frame_view(binding.arena,layout.frame('nll_carry'))
            base=arith.constant(IndexType.get(),layout.frame('nll_carry').offset+4)
            position=memref.ViewOp(MemRefType.get((1,),i32),binding.arena.result,base,[]).result
            zero=arith.constant(i32,0)
            position[0]=zero
            labels=weights.acquire(1)
            out=target.acquire(1)
            source.wait()
            limit=arith.constant(i32,INDEX_CAPTURE_SLOTS)
            for j in range_(p[11]):
                i=arith.index_cast(i32,j)
                kernels['float_ce_nll_index_label'](labels,out,i,first,p[5],p[21],p[22])
                off=j*INDEX_RECORD_BYTES
                word=lambda k:arith.extui(i32,out[off+k])
                label=word(0)+arith.shli(word(1),arith.constant(i32,8))
                valid=arith.cmpi(arith.CmpIPredicate.eq,word(20),zero)
                index=arith.addi(arith.muli(i,p[5]),label)
                want=arith.minui(arith.divui(index,p[14]),limit)
                old=position[0]
                want=arith.select(valid,want,old)
                for _ in range_(arith.subi(want,old)):
                    source.release(1)
                    source.wait()
                position[0]=want
                at=arith.subi(index,arith.muli(want,p[14]))
                kernels['float_ce_nll_index_logit'](source.current(),out,i,at)
            kernels['float_ce_nll_index_sort'](out,p[11],zero)
            target.release(1)
            weights.release(1)
            for _ in range_(arith.subi(limit,position[0])):
                source.release(1)
                source.wait()
            source.release(1)
        for _ in range_(p[9]):
            source.reset();weights.reset();target.reset()
            state=frame_view(binding.arena,layout.frame('nll_carry'))
            base=arith.constant(IndexType.get(),layout.frame('nll_carry').offset+4)
            positions=memref.ViewOp(MemRefType.get((2,),i32),binding.arena.result,base,[]).result
            zero=arith.constant(i32,0)
            one=arith.constant(i32,1)
            span=arith.constant(i32,INDEX_RECORDS)
            positions[0]=zero;positions[1]=zero
            source.wait();target.wait()
            rhs=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[7],zero))
            with InsertionPoint(rhs.then_block):
                weights.wait()
                scf.YieldOp([])
            def advance(port,side,position,limit):
                pos=arith.addi(position,one)
                positions[side]=pos
                ended=arith.cmpi(arith.CmpIPredicate.eq,pos,limit)
                boundary=arith.cmpi(arith.CmpIPredicate.eq,arith.remui(pos,span),zero)
                release=scf.IfOp(arith.ori(ended,boundary))
                with InsertionPoint(release.then_block):
                    port.release(1)
                    acquire=scf.IfOp(arith.xori(ended,arith.constant(IntegerType.get_signless(1),1)))
                    with InsertionPoint(acquire.then_block):
                        port.wait()
                        scf.YieldOp([])
                    scf.YieldOp([])
            total=arith.addi(p[6],p[7])
            for i in range_(total):
                i=arith.index_cast(i32,i)
                li,ri=positions[0],positions[1]
                left=arith.extui(i32,arith.cmpi(arith.CmpIPredicate.ult,li,p[6]))
                right=arith.extui(i32,arith.cmpi(arith.CmpIPredicate.ult,ri,p[7]))
                mask=arith.addi(left,arith.addi(right,right))
                local=arith.remui(i,span)
                kernels['float_ce_nll_index_merge'](source.current(),weights.current(),target.current(),state,
                    arith.remui(li,span),arith.remui(ri,span),local,mask,p[8])
                branch=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,state[0],arith.constant(i8,0)),has_else=True)
                with InsertionPoint(branch.then_block):
                    advance(weights,1,ri,p[7])
                    scf.YieldOp([])
                with InsertionPoint(branch.else_block):
                    advance(source,0,li,p[6])
                    scf.YieldOp([])
                end=arith.cmpi(arith.CmpIPredicate.eq,arith.addi(i,one),total)
                boundary=arith.cmpi(arith.CmpIPredicate.eq,local,arith.subi(span,one))
                release=scf.IfOp(arith.ori(end,boundary))
                with InsertionPoint(release.then_block):
                    target.release(1)
                    acquire=scf.IfOp(arith.xori(end,arith.constant(IntegerType.get_signless(1),1)))
                    with InsertionPoint(acquire.then_block):
                        target.wait()
                        scf.YieldOp([])
                    scf.YieldOp([])
        red=arith.andi(p[20],arith.constant(i32,3))
        finalize=arith.cmpi(arith.CmpIPredicate.uge,p[20],arith.constant(i32,32))
        for _ in range_(arith.extui(i32,finalize)):
            source.reset();target.reset()
            state,work=(frame_view(binding.arena,layout.frame(s)) for s in ('nll_carry','nll_work'))
            kernels['float_ce_nll_reset'](state)
            def finish(n):
                inp=source.acquire(1)
                none=arith.cmpi(arith.CmpIPredicate.eq,red,arith.constant(i32,0))
                acquire=scf.IfOp(none)
                with InsertionPoint(acquire.then_block):
                    target.wait()
                    scf.YieldOp([])
                kernels['float_ce_nll_index_finish'](inp,target.current(),state,work,n,p[19],red)
                source.release(1)
                release=scf.IfOp(none)
                with InsertionPoint(release.then_block):
                    target.release(1)
                    scf.YieldOp([])
            for _ in range_(p[1]):finish(p[2])
            for _ in range_(p[3]):finish(p[4])
            out=target.acquire(1)
            kernels['float_ce_nll_end'](state,out)
            target.release(1)
    return emit


def bind_nll(binding,layout,kernels):
    from aie.dialects.aie import LockAction,use_lock
    from aie.iron.controlflow import range_
    from arena_port import ArenaPort,frame_view
    ie,iff,de,df,oe,of,_=binding.locks
    p=binding.parameters
    x=ArenaPort(binding.arena,layout.frame('first'),iff,ie,binding.cursors,0)
    y=ArenaPort(binding.arena,layout.frame('second'),df,de,binding.cursors,1)
    z=ArenaPort(binding.arena,layout.frame('result'),oe,of,binding.cursors,2)
    def emit():
        for _ in range_(p[15]):
            x.reset();y.reset();z.reset()
            state,work,params=(frame_view(binding.arena,layout.frame(s)) for s in ('nll_carry','nll_work','nll_params'))
            kernels['float_ce_nll_reset'](state)
            for _ in range_(p[16]):
                use_lock(iff,LockAction.AcquireGreaterEqual,value=1)
                use_lock(ie,LockAction.Release,value=1)
            def process(rows):
                for _ in range_(p[17]):x.wait()
                label=y.acquire(1)
                for _ in range_(p[18]):z.wait()
                kernels['float_ce_nll_rows_step'](x.current(),label,params,z.current(),state,work,
                    rows,p[5],p[19],p[20],p[21],p[22])
                for _ in range_(p[17]):x.release(1)
                y.release(1)
                for _ in range_(p[18]):z.release(1)
            for _ in range_(p[1]):process(p[2])
            for _ in range_(p[3]):process(p[4])
            out=z.acquire(1);kernels['float_ce_nll_end'](state,out);z.release(1)
    return emit


@dataclass(frozen=True)
class NllRows:
    nll_rows: str

    @property
    def fields(self):
        r,c,f,k=map(int,self.nll_rows.split('x'))
        return r,c,f,k

    def __post_init__(self):
        r,c,f,k=self.fields
        if not (0<r<=REGION//8 and 0<c and self.row_bytes<=FRAME and r*self.row_bytes<=REGION and
                0<=f<32 and f%4!=3 and -(1<<63)<=k<(1<<63) and
                not (f&8 and (f&4 or f%4==0 or c%2))):
            raise ValueError('unsupported direct NLL geometry')

    @property
    def backward(self):return bool(self.fields[2]&16)
    @property
    def reduced(self):return bool(self.fields[2]&3)
    @property
    def weighted(self):return bool(self.fields[2]&4)
    @property
    def row_bytes(self):return self.fields[1]*(2 if self.fields[2]&8 else 4)
    @property
    def in_width(self):return (0 if self.reduced else 4) if self.backward else self.row_bytes
    @property
    def out_width(self):return self.row_bytes if self.backward else 0 if self.reduced else 4
    @property
    def key(self):return 'float_ce_nll_nll'+self.nll_rows
    @property
    def param_size(self):return 8+(4*self.fields[1] if self.weighted else 0) if self.backward else 4*self.fields[1] if self.weighted else 0
    @property
    def args(self):
        r,_,_,_=self.fields
        # X: logits or grad; labels followed by optional weights/total;
        # Y: tensor, total_weight, validity. Regions patch to separate BOs.
        return (max(4,r*self.in_width),
                max(r*8,REGION+4*self.fields[1] if self.weighted else 0,2*REGION+4 if self.backward else 0),
                2*REGION+4)


@dataclass(frozen=True)
class IndexedNll:
    nll_indexed: str

    @property
    def fields(self):return tuple(map(int,self.nll_indexed.split('x')))

    def __post_init__(self):
        rows,classes,flags,ignore=self.fields
        NllIndexWeights(f'{rows}x{classes}')
        if flags not in (4,5,6,20,21,22) or rows*classes>REGION//4 or not -(1<<63)<=ignore<1<<63:
            raise ValueError('indexed NLL requires whole weighted Float rows')
        tiles=(classes+4095)//4096
        if rows*24*tiles<=2*(rows*24+classes*4):
            raise ValueError('indexed NLL is reserved for tables outside the bounded tile join')

    @property
    def key(self):return 'float_ce_nll_nll_indexed'+self.nll_indexed

    @property
    def args(self):
        rows,classes,flags,_=self.fields
        back=bool(flags&16)
        x=(4 if flags&3 else 4*rows) if back else rows*classes*4
        aux=2*REGION+4 if back else REGION+classes*4
        return x,aux,2*REGION+4,2*rows*INDEX_RECORD_BYTES


@dataclass(frozen=True)
class NllIndexWeights:
    nll_index_weights: str

    @property
    def fields(self):return tuple(map(int,self.nll_index_weights.split('x')))

    def __post_init__(self):
        rows,classes=self.fields
        if not 0<rows<=8191 or not 8193<=classes<=49128:
            raise ValueError('indexed NLL sideband exceeds finite slab geometry')

    @property
    def key(self):return 'float_ce_nll_index_weights'+self.nll_index_weights

    @property
    def args(self):
        rows,classes=self.fields
        return rows*INDEX_RECORD_BYTES,classes*4,rows*INDEX_RECORD_BYTES


def emit_index_weights(program,dma,records,weights,target,spec,complete):
    """Join an already sorted record stream. RTP and BD counts do not depend on C."""
    rows,classes=spec.fields
    _emit_index(program,dma,records,weights,target,rows,classes,complete)


def emit_index_merge(program,dma,left,right,target,nleft,nright,complete,*,by_row=False,offsets=(0,0,0),replays=()):
    if not (nleft>0 and nright>=0 and nleft+nright<=8191):
        raise ValueError('indexed NLL merge exceeds finite runs')
    _emit_index(program,dma,left,right,target,nleft,nright,complete,merge=True,by_row=by_row,offsets=offsets,replays=replays)


def emit_index_capture(program,dma,logits,labels,target,rows,classes,first,ignore,complete,*,backward=False,count=1):
    if not (0<rows<=INDEX_CAPTURE_ROWS and 8193<=classes<=49128):
        raise ValueError('invalid indexed NLL capture geometry')
    if backward:
        return emit_index_label_runs(program,dma,labels,target,rows,classes,first,ignore,count,complete)
    _emit_index(program,dma,logits,labels,target,rows,classes,complete,capture=(first,ignore,False),
                offsets=(first*classes*4,first*8,first*INDEX_RECORD_BYTES),
                replays=tuple((r*classes*4,r*8,r*INDEX_RECORD_BYTES) for r in range(first+rows,first+rows*count,rows)))


def emit_index_label_runs(program,dma,labels,target,rows,classes,first,ignore,count,complete):
    """Sort disjoint backward label runs in parallel before their ordered merge."""
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from column_workers import split_range
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame,output_depth,start_dispatch

    array=program.array
    lanes=len(PACKET_ROWS)
    groups,tail=divmod(count,lanes)
    ranges=split_range(groups,min(groups,len(array.shims))) if groups else ()
    last=min(len(ranges),len(array.shims)-1)
    used=tuple(c for c in range(len(array.shims)) if c<len(ranges) or c==last and tail)
    def visits(c,r):return (len(ranges[c]) if c<len(ranges) else 0)+int(c==last and r<tail)
    def signed(x):return (x+0x80000000)%0x100000000-0x80000000
    def args(c,r):
        n=visits(c,r)
        if not n:return (0,)*23
        base=(ranges[c].start if c<len(ranges) else groups)*lanes+r
        return (0,)*5+(classes,)+(0,)*5+(rows,first+base*rows,0,0,0,0,n,0,lanes,0,signed(ignore),signed(ignore>>32))
    program.select_engine('float_ce_nll',active=lambda c,r: bool(visits(c,r)))
    output_depth(array,1,columns=used)
    for c in used:
        npu_write32(address=lock_value_address(c,1,10),value=INPUT_PARTS)
        for r in range(lanes):npu_write32(address=lock_value_address(c,r+2,2),value=1)
    start_dispatch(array,args)
    cs,ms=(getattr(program.placement,x).stage('float_ce_nll') for x in ('core','memory'))
    ci,co=(cs.frame(x).offset for x in ('second','result'))
    mi,mo=(ms.frame(x).offset for x in ('second','result'))
    lb,rb=rows*8,rows*INDEX_RECORD_BYTES

    def pipes(c,members):
        mb=array.memory[c]
        legs,packets,drains=[],[],[]
        def bd(owner,n,offset,a,b,credits=1,packet=None):
            return frame(owner.arena,n,offset,DmaLocks(owner.locks[a],owner.locks[b],credits,credits),packet=packet)
        def ring(owner,d,ch,values):legs.append(dma.configure_ring(owner.tile,d,ch,values))
        ring(mb,D.S2MM,5,[bd(mb,members*lb,mi,10,11,INPUT_PARTS)])
        for r,cb in enumerate(array.cores[c][:members]):
            credits=INPUT_PARTS-members+1 if r+1==members else 1
            packets.append(bd(mb,lb,mi+r*lb,11,10,credits,(0,PACKET_ROWS[r])))
            ring(cb,D.S2MM,0,[bd(cb,lb,ci,2,3)])
            ring(cb,D.MM2S,0,[bd(cb,rb,co,5,4)])
            lock=2+2*r
            at=mo+r*rb
            ring(mb,D.S2MM,r,[bd(mb,rb,at,lock,lock+1)])
            drains.append(bd(mb,rb,at,lock+1,lock))
        ring(mb,D.MM2S,0,packets)
        ring(mb,D.MM2S,1,drains)
        return legs

    def run(work,members):
        banks={c:pipes(c,members) for c,_,_ in work}
        specs,sinks=[] ,[]
        for c,start,n in work:
            for ring in banks[c]:dma.queue_ring(ring,n)
            shim=array.shims[c]
            rd=frame(labels,n*members*lb,(first+rows*start)*8)
            wr=frame(target,n*members*rb,(first+rows*start)*INDEX_RECORD_BYTES)
            specs.append((shim,D.MM2S,1,(rd,),0,False))
            sinks.append(len(specs))
            specs.append((shim,D.S2MM,0,(wr,),0,True))
        resident=ResidentDmaWave(dma)
        resident.launch(specs,sinks)
        resident.finish()
        dma.free_synced([ring for bank in banks.values() for ring in bank])
    if ranges:run(tuple((c,r.start*lanes,len(r)) for c,r in enumerate(ranges)),lanes)
    if tail:run(((last,groups*lanes,1),),tail)
    complete(())
    for c in used:
        npu_write32(address=lock_value_address(c,1,10),value=2*INPUT_PARTS)
        for r in range(lanes):npu_write32(address=lock_value_address(c,r+2,2),value=2)


def index_pipe(dma,paths,n,width,rem,standing=None,*,lag=0):
    from split_transfers import finite_slots
    tasks=[]
    for tile,d,ch,make in paths:
        if standing is None:
            for first in range(0,n,512):
                tasks+=finite_slots(dma,tile,d,ch,min(512,n-first),2,lambda s:make(s,width))
            if rem: tasks.append(dma.configure(tile,d,ch,make(n%2,rem)))
        else:
            # Each operation resets its arena cursors to slot zero. Keep
            # the run's two-slot chain and its exact short suffix resident.
            pairs,odd=divmod(n,2)
            if pairs:
                standing.append((dma.configure_ring(tile,d,ch,[f for s in (0,1) for f in make(s,width)]),pairs,lag))
            suffix=(make(0,width) if odd else [])+(make(odd,rem) if rem else [])
            if suffix: standing.append((dma.configure_ring(tile,d,ch,suffix),1,lag))
    return tasks


def replay_index_runs(dma,standing,offsets,shim_specs,complete):
    from dma_program import ResidentDmaWave
    resident=ResidentDmaWave(dma)
    for visit,offset in enumerate(offsets,1):
        for ring,count,_ in standing:dma.queue_ring(ring,count)
        resident.launch(shim_specs(offset),(0,))
        for ring,count,lag in standing:
            dma.ring_progress(ring,max(0,visit-lag)*count)
    resident.finish()
    complete(tuple(ring for ring,_,_ in standing))


def _emit_index(program,dma,records,weights,target,left,right,complete,*,merge=False,by_row=False,offsets=(0,0,0),capture=None,status=None,replays=()):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS,PACKET_ROWS,lock_value_address
    from split_transfers import frame,DmaLocks,output_depth,start_dispatch,finite_slots

    visits=1+len(replays)
    if capture is not None:
        first,ignore,backward=capture
        signed=lambda n:(n+0x80000000)%0x100000000-0x80000000
        q=(left*right-1)//INDEX_CAPTURE_SLOTS
        weight_slots,weight_width,weight_tail=0,0,left*8
        right_bytes=weight_tail
        p=(0,)*5+(right,)+(0,)*4+(visits if not backward else 0,left,first,0,q,0,0,visits if backward else 0,0,0,0,signed(ignore),signed(ignore>>32))
    elif merge:
        weight_slots,tail_weights=divmod(right,INDEX_RECORDS)
        weight_width=INDEX_RECORDS*INDEX_RECORD_BYTES
        weight_tail=tail_weights*INDEX_RECORD_BYTES
        right_bytes=right*INDEX_RECORD_BYTES
        p=(0,)*6+(left,right,int(by_row),visits)+(0,)*13
    else:
        weight_slots=INDEX_WEIGHT_SLABS
        q=(right-1)//weight_slots
        weight_width=q*4
        weight_tail=(right-q*weight_slots)*4
        right_bytes=right*4
        full,tail=divmod(left,INDEX_RECORDS)
        p=(1,full,INDEX_RECORDS,int(bool(tail)),tail)+(0,)*9+(q,0,int(status is not None))+(0,)*6
    program.select_engine('float_ce_nll');output_depth(program.array,2,columns=(0,))
    dma.begin_object_route('float_ce_nll')
    npu_write32(address=lock_value_address(0,1,10),value=2*INPUT_PARTS)
    for c,cores in enumerate(program.array.cores):
        for r,_ in enumerate(cores):
            npu_write32(address=lock_value_address(c,r+2,2),value=2)
    # Other cores read only the dispatch selector and word 13 in this
    # engine. No need to rewrite their unused words 14–22 on each merge.
    peers_p=(0,)*13+((weight_slots+int(bool(weight_tail)))*visits,)
    start_dispatch(program.array,lambda c,r:p if c==r==0 else peers_p)
    cb,mb,shim=program.array.cores[0][0],program.array.memory[0],program.array.shims[0]
    cs,ms=(getattr(program.placement,x).stage('float_ce_nll') for x in ('core','memory'))
    cl,ml=cb.locks,mb.locks
    def endpoint(binding,layout,name,d,ch,a,b,mult=1,packet=None):
        place=layout.frame(name)
        return binding.tile,d,ch,lambda s,n:[frame(binding.arena,n,place.slot_offset(s),DmaLocks(a,b,mult,mult),packet=packet)]
    record_paths=(endpoint(mb,ms,'first',D.S2MM,4,ml[0],ml[1],INPUT_PARTS),
                  endpoint(mb,ms,'first',D.MM2S,0,ml[1],ml[0],INPUT_PARTS,(0,PACKET_ROWS[0])),
                  endpoint(cb,cs,'first',D.S2MM,0,cl[0],cl[1]),
                  endpoint(cb,cs,'result',D.MM2S,0,cl[5],cl[4]),
                  endpoint(mb,ms,'result',D.S2MM,0,ml[2],ml[3]),
                  endpoint(mb,ms,'result',D.MM2S,1,ml[3],ml[2]))
    weight_paths=[endpoint(mb,ms,'second',D.S2MM,5,ml[10],ml[11],INPUT_PARTS),
                  endpoint(mb,ms,'second',D.MM2S,2,ml[11],ml[10],INPUT_PARTS)]
    for cores in program.array.cores:
        for core in cores:
            a,b=core.locks[2:4]
            weight_paths.append(endpoint(core,cs,'second',D.S2MM,1,a,b))
    standing=[] if replays else None
    def pipe(paths,n,width,rem,*,lag=0):
        return index_pipe(dma,paths,n,width,rem,standing,lag=lag)
    row_width=INDEX_RECORDS*INDEX_RECORD_BYTES
    def record_pipe(paths,n):
        full,tail=divmod(n,INDEX_RECORDS)
        return pipe(paths,full,row_width,tail*INDEX_RECORD_BYTES)
    total=left+right if merge else left
    if capture is not None:
        left_bytes=left*right*4
        if backward:left_bytes=0
        local=pipe(record_paths[:3],INDEX_CAPTURE_SLOTS,q*4,left_bytes-INDEX_CAPTURE_SLOTS*q*4) if left_bytes else []
    else:
        left_bytes=left*INDEX_RECORD_BYTES
        local=record_pipe(record_paths[:3],left)
    local+=record_pipe(record_paths[3:],total)
    # The lead output fences its own input. Broadcast peers can still be
    # discarding the final slots; leave their last run's queue entries live.
    route=pipe(weight_paths,weight_slots,weight_width,weight_tail,lag=1)
    if standing is not None:
        assert status is None
        def shim_specs(at):
            read=((shim,D.MM2S,0,(frame(records,left_bytes,at[0]),),0,False),) if left_bytes else ()
            rhs=((shim,D.MM2S,1,(frame(weights,right_bytes,at[1]),),0,False),) if right_bytes else ()
            return ((shim,D.S2MM,0,(frame(target,total*INDEX_RECORD_BYTES,at[2]),),0,True),*read,*rhs)
        replay_index_runs(dma,standing,(offsets,*replays),shim_specs,complete)
        dma.end_object_route('float_ce_nll')
        return
    ins=[dma.configure(shim,D.MM2S,0,[frame(records,left_bytes,offsets[0])])] if left_bytes else []
    rhs=[dma.configure(shim,D.MM2S,1,[frame(weights,right_bytes,offsets[1])])] if right_bytes else []
    drains=[frame(target,total*INDEX_RECORD_BYTES,offsets[2])]
    if status is not None:
        slot=((total+INDEX_RECORDS-1)//INDEX_RECORDS)%2
        for tile,d,ch,make in record_paths[3:]:
            local.append(dma.configure(tile,d,ch,make(slot,4)))
        drains.append(frame(status,4,2*REGION))
    out=dma.configure(shim,D.S2MM,0,drains,issue_token=True)
    dma.start(*local,*route,out,*ins,*rhs)
    dma.retire_drained([out],[out])
    # The numeric output (including the optional status footer) fences
    # the lead's record pipes. Free them before its completion BD needs
    # the same core-output queue; object peers still retire at the receipt.
    dma.free_synced((*local,*ins))
    complete([*route,*rhs])
    dma.end_object_route('float_ce_nll')


def emit_index_finish(program,dma,records,target,rows,reduction,complete,*,offset=0):
    from aie.dialects.aie import DMAChannelDir as D
    from broadcast_split_dataflow import INPUT_PARTS,PACKET_ROWS
    from split_transfers import frame,DmaLocks,output_depth,start_dispatch,finite_slots
    program.select_engine('float_ce_nll');output_depth(program.array,2,columns=(0,))
    full,tail=divmod(rows,INDEX_RECORDS)
    p=(0,full,INDEX_RECORDS,int(bool(tail)),tail)+(0,)*14+(rows,32+reduction,0,0)
    start_dispatch(program.array,lambda c,r:p if c==r==0 else (0,)*23)
    cb,mb,shim=program.array.cores[0][0],program.array.memory[0],program.array.shims[0]
    cs,ms=(getattr(program.placement,x).stage('float_ce_nll') for x in ('core','memory'))
    cl,ml=cb.locks,mb.locks
    def endpoint(tile,layout,name,d,ch,a,b,m=1,packet=None):
        at=layout.frame(name)
        return tile.tile,d,ch,lambda s,n:[frame(tile.arena,n,at.slot_offset(s),DmaLocks(a,b,m,m),packet=packet)]
    inputs=(endpoint(mb,ms,'first',D.S2MM,4,ml[0],ml[1],INPUT_PARTS),
            endpoint(mb,ms,'first',D.MM2S,0,ml[1],ml[0],INPUT_PARTS,(0,PACKET_ROWS[0])),
            endpoint(cb,cs,'first',D.S2MM,0,cl[0],cl[1]))
    outputs=(endpoint(cb,cs,'result',D.MM2S,0,cl[5],cl[4]),
             endpoint(mb,ms,'result',D.S2MM,0,ml[2],ml[3]),
             endpoint(mb,ms,'result',D.MM2S,1,ml[3],ml[2]))
    def paths(endpoints,unit,footer=False):
        tasks=[]
        for tile,d,ch,make in endpoints:
            if unit:tasks+=finite_slots(dma,tile,d,ch,full,2,lambda s:make(s,INDEX_RECORDS*unit))
            if unit and tail:tasks.append(dma.configure(tile,d,ch,make(full%2,tail*unit)))
            if footer:tasks.append(dma.configure(tile,d,ch,make((full+bool(tail))%2 if unit else 0,12)))
        return tasks
    local=paths(inputs,INDEX_RECORD_BYTES)+paths(outputs,0 if reduction else 4,True)
    ins=dma.configure(shim,D.MM2S,0,[frame(records,rows*INDEX_RECORD_BYTES,offset)])
    scatter=[frame(target,4,0 if reduction else 2*REGION),frame(target,4,REGION),frame(target,4,2*REGION)]
    if not reduction:scatter.insert(0,frame(target,rows*4))
    out=dma.configure(shim,D.S2MM,0,scatter,issue_token=True)
    dma.start(*local,ins,out)
    dma.retire_drained([*local,ins,out],[out])
    complete([])


def emit_index_scatter(program,dma,records,grad,aux,target,offset,rows,classes,first,reduction,complete,*,count=1):
    from aie.dialects.aie import DMAChannelDir as D
    from broadcast_split_dataflow import INPUT_PARTS,PACKET_ROWS
    from split_transfers import frame,DmaLocks,output_depth,start_dispatch,finite_slots
    program.select_engine('float_ce_nll');output_depth(program.array,2,columns=(0,))
    q=(rows*classes-1)//INDEX_CAPTURE_SLOTS
    tail=rows*classes-q*INDEX_CAPTURE_SLOTS
    p=(0,)*5+(classes,)+(0,)*5+(rows,tail,0,q,0,0,0,count,0,reduction,0,0)
    start_dispatch(program.array,lambda c,r:p if c==r==0 else (0,)*23)
    cb,mb,shim=program.array.cores[0][0],program.array.memory[0],program.array.shims[0]
    cs,ms=(getattr(program.placement,x).stage('float_ce_nll') for x in ('core','memory'))
    cl,ml=cb.locks,mb.locks
    def endpoint(tile,layout,name,d,ch,a,b,m=1,packet=None):
        at=layout.frame(name)
        return tile.tile,d,ch,lambda s,n:[frame(tile.arena,n,at.slot_offset(s),DmaLocks(a,b,m,m),packet=packet)]
    inputs=(endpoint(mb,ms,'first',D.S2MM,4,ml[0],ml[1],INPUT_PARTS),
            endpoint(mb,ms,'first',D.MM2S,0,ml[1],ml[0],INPUT_PARTS,(0,PACKET_ROWS[0])),
            endpoint(cb,cs,'first',D.S2MM,0,cl[0],cl[1]))
    outputs=(endpoint(cb,cs,'result',D.MM2S,0,cl[5],cl[4]),
             endpoint(mb,ms,'result',D.S2MM,0,ml[2],ml[3]),
             endpoint(mb,ms,'result',D.MM2S,1,ml[3],ml[2]))
    standing=[] if count>1 else None
    local=index_pipe(dma,inputs,0,0,24*rows+(8 if reduction else rows*4),standing)
    local+=index_pipe(dma,outputs,INDEX_CAPTURE_SLOTS,q*4,tail*4,standing)
    def read(at):
        feed=[frame(records,24*rows,offset+24*at),frame(grad,4 if reduction else rows*4,0 if reduction else at*4)]
        if reduction:feed.append(frame(aux,4,2*REGION))
        return tuple(feed)
    if standing is not None:
        def shim_specs(at):
            return ((shim,D.S2MM,0,(frame(target,rows*classes*4,at*classes*4),),0,True),
                    (shim,D.MM2S,0,read(at),0,False))
        replay_index_runs(dma,standing,range(first,first+count*rows,rows),shim_specs,complete)
        return
    feed=read(first)
    ins=dma.configure(shim,D.MM2S,0,feed)
    dst=dma.configure(shim,D.S2MM,0,[frame(target,rows*classes*4,first*classes*4)],issue_token=True)
    dma.start(*local,dst,ins)
    dma.retire_drained([dst],[dst])
    complete([*local,ins])


def emit_index_nll(program,dma,logits,aux,target,scratch,spec,complete):
    rows,classes,flags,ignore=spec.fields
    stride=rows*INDEX_RECORD_BYTES
    backward=bool(flags&16)
    def chunks():
        count,tail=divmod(rows,INDEX_CAPTURE_ROWS)
        if count: yield 0,INDEX_CAPTURE_ROWS,count
        if tail: yield count*INDEX_CAPTURE_ROWS,tail,1
    for first,width,count in chunks():
        emit_index_capture(program,dma,logits,aux,scratch,width,classes,first,ignore,complete,backward=backward,count=count)

    def sort(a,b,size,by_row):
        while size<rows:
            # Sibling merges have disjoint outputs. Reuse one descriptor
            # shape for all full siblings; only the fringe changes shape.
            groups={}
            for row in range(0,rows,2*size):
                mid=min(row+size,rows)
                end=min(row+2*size,rows)
                at=(a+row*INDEX_RECORD_BYTES,a+mid*INDEX_RECORD_BYTES,b+row*INDEX_RECORD_BYTES)
                groups.setdefault((mid-row,end-mid),[]).append(at)
            for (left,right),(first,*replays) in groups.items():
                emit_index_merge(program,dma,scratch,scratch,scratch,left,right,complete,by_row=by_row,offsets=first,replays=replays)
            a,b=b,a
            size*=2
        return a,b

    a,b=sort(0,stride,INDEX_CAPTURE_ROWS,False)
    _emit_index(program,dma,scratch,aux,scratch,rows,classes,complete,offsets=(a,REGION,b),status=target if backward else None)
    a,b=sort(b,a,INDEX_RECORDS,True)
    if backward:
        for first,width,count in chunks():
            emit_index_scatter(program,dma,scratch,logits,aux,target,a,width,classes,first,flags&3,complete,count=count)
    else:
        emit_index_finish(program,dma,scratch,target,rows,flags&3,complete,offset=a)


def emit_nll(program,dma,x,aux,y,status_unused,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS,PACKET_ROWS,lock_value_address
    from split_transfers import frame,DmaLocks,output_depth,start_dispatch
    rows,classes,flags,ignore=spec.fields
    # Reduced backward uses scalar grad and total; unweighted none does
    # not need total but still reads it through the original operand ABI.
    ins,outs=spec.in_width,spec.out_width
    per=FRAME//max(8,ins,outs)
    full,tail=divmod(rows,per)
    def signed(n):return (n+0x80000000)%0x100000000-0x80000000
    program.select_engine('float_ce_nll');output_depth(program.array,2,columns=(0,))
    npu_write32(address=lock_value_address(0,1,10),value=2*INPUT_PARTS)
    npu_write32(address=lock_value_address(0,2,2),value=2)
    start_dispatch(program.array,lambda c,r:(0,full,per,int(bool(tail)),tail,classes)+(0,)*9+
        (1,int(bool(spec.param_size)),int(bool(ins)),int(bool(outs)),rows,flags,signed(ignore),signed(ignore>>32))
        if c==r==0 else (0,)*23)
    cb,mb,shim=program.array.cores[0][0],program.array.memory[0],program.array.shims[0]
    cs,ms=program.placement.core.stage('float_ce_nll'),program.placement.memory.stage('float_ce_nll')
    cl,ml=cb.locks,mb.locks; packet=(0,PACKET_ROWS[0])
    def bd(binding,layout,name,s,n,a,b,parts=1,pkt=None):
        return frame(binding.arena,n,layout.frame(name).slot_offset(s),DmaLocks(a,b,parts,parts),packet=pkt)
    def mi(name,s,n,a,b,pkt=None): return bd(mb,ms,name,s,n,ml[a],ml[b],INPUT_PARTS,pkt)
    def ci(name,s,n,a,b):return bd(cb,cs,name,s,n,cl[a],cl[b])
    feeds=[]
    if ins: feeds.append((mb.tile,D.S2MM,4,lambda s,n:(mi('first',s,n*ins,0,1),)))
    feeds.extend(((mb.tile,D.S2MM,5,lambda s,n:(mi('second',s,n*8,10,11),)),
                  (mb.tile,D.MM2S,0,lambda s,n:((mi('first',s,n*ins,1,0,packet),) if ins else ())+
                         (mi('second',s,n*8,11,10,packet),)),
                  (cb.tile,D.S2MM,0,lambda s,n:((ci('first',s,n*ins,0,1),) if ins else ())+
                         (ci('second',s,n*8,2,3),))))
    def output(width):return [(cb.tile,D.MM2S,0,lambda s,n:(ci('result',s,n*width,5,4),)),
                        (mb.tile,D.S2MM,0,lambda s,n:(bd(mb,ms,'result',s,n*width,ml[2],ml[3]),)),
                        (mb.tile,D.MM2S,1,lambda s,n:(bd(mb,ms,'result',s,n*width,ml[3],ml[2]),))]
    if outs: feeds+=output(outs)
    def pipes(layout,phase):
        return [dma.configure(t,d,ch,[f for s,n in layout for f in make(s,n)],repeat_count=phase)
                for t,d,ch,make in feeds]
    if spec.param_size:
        # The prelude is consumed before any payload. A single lock gives
        # the worker ownership of the immutable parameter slot for this step.
        grad_arg=x if spec.reduced else aux
        pre=([frame(grad_arg,4,0 if spec.reduced else 2*REGION),frame(aux,4,2*REGION)] if spec.backward else [])
        if spec.weighted:pre.append(frame(aux,4*classes,REGION))
        # Forward weight table begins at word 2 in the core parameter slot.
        off=0 if spec.backward else 8
        def parameter(binding,layout,a,b,parts=1,pkt=None):
            return frame(binding.arena,spec.param_size,layout.frame('nll_params').offset+off,
                         DmaLocks(a,b,parts,parts),packet=pkt)
        prelude=[dma.configure(mb.tile,D.S2MM,4,[parameter(mb,ms,ml[0],ml[1],INPUT_PARTS)]),
                 dma.configure(mb.tile,D.MM2S,0,[parameter(mb,ms,ml[1],ml[0],INPUT_PARTS,packet)]),
                 dma.configure(cb.tile,D.S2MM,0,[parameter(cb,cs,cl[0],cl[1])]),
                 dma.configure(shim,D.MM2S,0,pre,issue_token=True)]
        dma.start(*prelude)
        dma.retire_sources(prelude[-1:]);prelude=prelude[:-1]
    else:prelude=[]
    def source(first,n,token):
        result=[dma.configure(shim,D.MM2S,1,[frame(aux,n*8,first*8)],issue_token=token)]
        if ins:result.append(dma.configure(shim,D.MM2S,0,[frame(x,n*ins,first*ins)],issue_token=token))
        return result
    def drain(first,n):return dma.configure(shim,D.S2MM,0,[frame(y,n*outs,first*outs)],issue_token=True)
    pairs,odd=divmod(full,2)
    remain=[per]*odd+([tail] if tail else [])
    active=list(prelude)
    if 0<pairs<=256:
        bulk=pipes([(0,per),(1,per)],pairs-1)
        dma.start(*bulk);active+=bulk
    elif pairs>256:
        rings=[dma.configure_ring(t,d,ch,[f for s in (0,1) for f in make(s,per)]) for t,d,ch,make in feeds]
        pending=[]
        for p in range(0,pairs,256):
            if not outs and len(pending)==2:
                old,end=pending.pop(0);dma.retire_sources(old)
                for ring in rings:dma.ring_progress(ring,max(0,2*end-5)//2)
            take=min(256,pairs-p)
            for ring in rings:dma.queue_ring(ring,take)
            n=2*take*per;src=source(2*p*per,n,not outs)
            if outs:
                dst=drain(2*p*per,n);dma.start(dst,*src);dma.retire_drained([dst,*src],[dst])
                for ring in rings:dma.ring_progress(ring,p+take)
            else:dma.start(*src);pending.append((src,p+take))
        for old,_ in pending:dma.retire_sources(old)
        if pending:
            for ring in rings:dma.ring_progress(ring,max(0,2*pairs-5)//2)
        active+=rings
    tail_pipes=pipes(list(enumerate(remain)),0) if remain else []
    dma.start(*tail_pipes);active+=tail_pipes
    start=0 if pairs<=256 else 2*pairs*per
    n=rows-start
    if n:
        src=source(start,n,False);dma.start(*src);active+=src
    # Status/total always use whole words, including BF16 scalars. Route
    # the three result words (or their unused placeholder) with one BD chain.
    out_slot=(full+bool(tail))%2 if outs else 0
    final=[dma.configure(t,d,ch,[f for f in make(out_slot,12)]) for t,d,ch,make in output(1)]
    scatter=[frame(y,4,0 if not outs else 2*REGION),frame(y,4,REGION),frame(y,4,2*REGION)]
    if outs and n:scatter.insert(0,frame(y,n*outs,start*outs))
    dst=dma.configure(shim,D.S2MM,0,scatter,issue_token=True)
    dma.start(*final,dst)
    dma.retire_drained(active+final+[dst],[dst])
