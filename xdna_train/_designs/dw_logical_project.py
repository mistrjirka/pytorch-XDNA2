"""Demand-only transpose from dense physical G to logical word scratch."""
from dataclasses import dataclass
from dma_program import DmaFrame

PANEL_IN = 32*64*2
ITER, MAX_STEP = 64, (1 << 20) * 4
PROJECTION_RUN = -(1 << 31)
# The compactor reuses the projection input slot (one 32×64 BF16
# tile); a scratch slab fits one 8-bit task-queue command of word frames.
COMPACT = PANEL_IN // 4
COMPACT_REPEATS = 1 << 8
SLAB = COMPACT * COMPACT_REPEATS * 4  # four queue entries per scratch slab


@dataclass(frozen=True)
class DenseProjection:
    dw_project_dense: str

    @property
    def shape(self):
        k, o, c, p = (int(v) for v in self.dw_project_dense.split('x'))
        if min(k, o) <= 0 or min(c, p) < 0 or bool(c) != bool(p) or (c and c*p != k):
            raise ValueError('invalid dense logical gradient projection')
        return k, o, c, p

    def __post_init__(self):
        self.shape

    @property
    def key(self):
        return 'dw_project_dense_' + self.dw_project_dense

    @property
    def sizes(self):
        k, o, c, p = self.shape
        width = ((c+63)//64)*64*p if c else k
        return ((width+127)//128*128)*((o+127)//128*128)*2, 4*((k*o+1)//2)

    def partitions(self):
        k,o,_,_=self.shape
        # Keep adjacent logical rows in the same slab where possible. An
        # even row count owns both halves of each boundary word even for odd K.
        capacity = (SLAB // (32*k))*32*k or (SLAB//(2*k))*2*k or SLAB
        for base in range(0,k*o,capacity):
            rows, ci = divmod(base,k)
            remaining=min(capacity,k*o-base)
            count=remaining
            rects=[]
            while remaining:
                if ci or remaining<k:
                    width=min(remaining,k-ci)
                    rects.append((rows,1,ci,width))
                    remaining-=width
                    rows+=1
                    ci=0
                else:
                    n=min(32-rows%32,remaining//k)
                    rects.append((rows,n,0,k))
                    rows+=n
                    remaining-=n*k
            yield base,count,rects

    def panels(self, rects, base):
        k,o,c,p=self.shape
        tiles=(c+63)//64 if c else (k+63)//64
        chunks=(tiles*p+1)//2*2 if c else (k+127)//128*2
        for co,rows,x,width in rects:
            end=x+width
            from dense_state_order import chunk, panel, panel_channels
            padded_o=(o+127)//128*128
            panel_width=panel_channels(tiles*64 if c else 0)
            _,width_co=panel(co,padded_o,panel_width)
            source=chunk(co,0,chunks*64,padded_o,panel_width)*2048
            tile_step=width_co//16*2048
            if c:
                # For a partial logical row: first channel's suffix, full
                # channel bands, last channel's prefix. Each is affine in p.
                lo,px=divmod(x,p)
                hi,tail=divmod(end,p)
                if lo==hi:
                    bands=[(lo,1,px,end-x)]
                else:
                    bands=([(lo,1,px,p-px)] if px else [])
                    first=lo+bool(px)
                    bands += [(first,hi-first,0,p)] if hi>first else []
                    bands += [(hi,1,0,tail)] if tail else []
                for ch,n,pixel,count in bands:
                    while n:
                        tile,lane=divmod(ch,64)
                        cols=min(n,64-lane) if p*4<MAX_STEP else 1
                        yield (source+(tile+pixel*tiles)*tile_step,4*(co*k+ch*p+pixel-base),
                               co%32,rows,lane,cols,k*4,p*4,count,tiles*tile_step,4)
                        ch+=cols
                        n-=cols
            else:
                while x<end:
                    tile,lane=divmod(x,64)
                    cols=min(end-x,64-lane)
                    count=(end-x)//64 if cols==64 else 1
                    yield (source+tile*tile_step,4*(co*k+x-base),co%32,rows,lane,cols,k*4,4,count,tile_step,256)
                    x+=cols*count


def declare_dense_project():
    from pathlib import Path
    import numpy as np
    from ml_dtypes import bfloat16
    from kernel_declarations import KernelSpec, declare_kernels
    return declare_kernels(Path(__file__).with_name('dw_logical_project_kernel.cc'),
        {'src':np.ndarray[(66,64),np.dtype[bfloat16]], 'dst':np.ndarray[(6144,),np.dtype[np.float32]],
         'i32': np.int32}, {},
        (KernelSpec('dw_project_dense_slab',('src','dst'),('-Oz',)),
         KernelSpec('dw_project_compact_slab',('src','dst','i32'),('-Oz',))))


def projection_waves(spec,base,rects,physical,scratch,columns):
    """Shard rectangle iterations, not logical rows that share a source panel."""
    from collections import defaultdict
    groups=defaultdict(list)
    for src,dst,r,rows,c0,cols,pitch,step,count,ss,ds in spec.panels(rects,base):
        groups[r,rows,c0,cols,pitch,step,ss,ds].append((src,dst,count))
    for (r,rows,c0,cols,pitch,step,ss,ds),spans in groups.items():
        length=rows*cols*4
        core=(r*256+c0*4,((rows,256),(4*cols,1)))
        frames=sum(n for _,_,n in spans)
        limit=min(ITER,4*((frames+4*columns-1)//(4*columns))) if max(ss,ds)<MAX_STEP else 1
        singles=[]
        for src,dst,count in spans:
            for at in range(0,count,limit):
                live=min(limit,count-at)
                full=live//4*4
                for first,n,workers in ((at,full,4),(at+full,live-full,live-full)):
                    if not n: continue
                    rd=DmaFrame(physical,PANEL_IN,src+first*ss,dimensions=(
                        (n,ss if n>1 else 0),(1,4),(2,2048),(2048,1)))
                    wr=DmaFrame(scratch,length,dst+first*ds,dimensions=(
                        (n,ds if n>1 else 0),(rows,pitch if rows>1 else 4),(cols,step if cols>1 else 4),(4,1)))
                    if n==1:
                        singles.append((rd,wr))
                    else:
                        yield (workers,n//workers,PANEL_IN,length,core,n-1,0),(rd,),(wr,)
        # Uncountable shim strides become a small chain, not idle rows.
        for at in range(0,len(singles),4):
            rd,wr=zip(*singles[at:at+4])
            yield (len(rd),1,PANEL_IN,length,core,0,0),rd,wr


def compact_waves(base,values,scratch,logical,columns):
    full,tail=divmod(values,COMPACT)
    limit=min(COMPACT_REPEATS,4*((full+4*columns-1)//(4*columns)))
    for at in range(0,full,limit or 1):
        live=min(limit,full-at)
        bulk=live//4*4
        for start,n,workers in ((at,bulk,4),(at+bulk,live-bulk,live-bulk)):
            if not n: continue
            rd=DmaFrame(scratch,4*COMPACT*n,4*COMPACT*start)
            wr=DmaFrame(logical,2*COMPACT*n,2*(base+COMPACT*start))
            yield (workers,n//workers,4*COMPACT,2*COMPACT,(0,None),0,0),(rd,),(wr,)
    if tail:
        rd=DmaFrame(scratch,4*tail,4*full*COMPACT)
        wr=DmaFrame(logical,4*((tail+1)//2),2*(base+full*COMPACT))
        yield (1,1,4*tail,wr.length,(0,None),0,tail),(rd,),(wr,)


def emit_dense_projection(program,dma,physical,logical,scratch,spec,*,marker,marker_offset=0):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import lock_value_address
    from dma_program import ResidentDmaWave
    from halfword_copy_rows import row_rings
    from split_transfers import output_depth,start_dispatch

    program.select_engine('dw')
    array=program.array
    columns=len(array.cores)
    output_depth(array,1)
    for c in range(columns):
        for r in range(4): npu_write32(address=lock_value_address(c,r+2,0),value=1)

    from itertools import groupby

    def plan(waves):
        groups={}
        for geom,reads,writes in waves:
            shape=tuple((f.length,f.dimensions) for f in (*reads,*writes))
            groups.setdefault((geom,len(reads),shape),[]).append((reads,writes))
        counts=[0]*(columns*4)
        tails=[0]*len(counts)
        for ((workers,visits,_,_,_,_,tail),_,_),items in groups.items():
            for i in range(len(items)):
                for r in range(workers):
                    slot=4*(i%columns)+r
                    if tail: tails[slot]=tail
                    else: counts[slot]+=visits
        return groups,tuple(counts),tuple(tails)

    def slabs():
        for base,values,rects in spec.partitions():
            read,counts,_=plan(projection_waves(spec,base,rects,physical,scratch,columns))
            write,full,tails=plan(compact_waves(base,values,scratch,logical,columns))
            yield (counts,full,tails),(read,write)

    for (counts,full,tails),run in groupby(slabs(),key=lambda slab:slab[0]):
        batch=[frames for _,frames in run]
        start_dispatch(array,lambda c,r:(len(batch),counts[4*c+r],full[4*c+r],tails[4*c+r],COMPACT,PROJECTION_RUN))
        local=[{} for _ in range(columns)]
        shim_banks={}

        def emit(groups):
            for ((workers,visits,ni,no,slice_,repeat,_),read_count,shape),items in groups.items():
                geom=(workers,ni,no,slice_)
                for k in range(0,len(items),columns):
                    specs,sinks,live=[],[],[]
                    for c,(reads,writes) in enumerate(items[k:k+columns]):
                        cache=local[c]
                        ring=cache.pop(geom,None)
                        if ring is None:
                            # Two 4-row templates occupy at most 14 even
                            # and 12 odd memtile descriptors (24 per bank).
                            if len(cache)==2:
                                evicted,_=cache.pop(next(iter(cache)))
                                dma.free_synced(evicted)
                            ring=(row_rings(program,dma,c,workers,(ni,),no,stage='dw',core_slice=slice_),0)
                        rings,progress=ring
                        for task in rings: dma.queue_ring(task,visits)
                        cache[geom]=(rings,progress+visits)
                        live.append(cache[geom])
                        shim=array.shims[c]
                        specs.append((shim,D.MM2S,0,reads,repeat,False))
                        sinks.append(len(specs))
                        specs.append((shim,D.S2MM,0,writes,repeat,True))
                    key=(len(live),repeat,read_count,shape)
                    cost=len(shape)
                    bank=shim_banks.pop(key,None)
                    if bank is None:
                        while sum(size for _,size in shim_banks.values())+cost>16:
                            shim_banks.pop(next(iter(shim_banks)))[0].finish()
                        resident=ResidentDmaWave(dma)
                    else:
                        resident,_=bank
                    resident.launch(tuple(specs),tuple(sinks))
                    if bank is None: dma.resources.park_synced(tuple(task.lease for task in resident.tasks))
                    shim_banks[key]=(resident,cost)
                    for rings,progress in live:
                        for task in rings: dma.ring_progress(task,progress)

        for read,write in batch:
            # The final S2MM token fences each projection wave before any
            # worker is fed scratch, and each logical drain before reuse.
            emit(read)
            emit(write)
        for resident,_ in shim_banks.values(): resident.finish()
        dma.free_synced(tuple(task for cache in local for rings,_ in cache.values() for task in rings))
        program.complete_stage('dw',dma,marker,marker_offset,element_bytes=1)
    for c in range(columns):
        for r in range(4): npu_write32(address=lock_value_address(c,r+2,0),value=2)
