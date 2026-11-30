"""Runtime transport for the dense mode of the shared window engine."""
from math import prod

from dense_window_layout import COLS, GROUP, K, M, N, RECORDS, ROWS, MAX_DIM, DenseWindow, Pattern
from dma_program import DmaFrame, DmaLocks
from dense_sample_order import panel_groups

DENSE_FIELDS = ('dense_batch', 'dense_chunks', 'dense_blocks', 'dense_bias')
# The BD iteration register is six bits (conv3x3w_dw.MAX_ITER); a queue
# entry can execute 256 passes (dma_resources.queue_command).
SHIM_ITER = 64
RING_PASSES = 256
# Submit at most two 256-pass entries per source segment, leaving room for
# the last entry of the preceding segment, and a final partial slot ring.
FEED = 2 * RING_PASSES


def dense_spec(options):
    if set(options) != set(DENSE_FIELDS):
        raise ValueError('dense window requires exactly batch, chunks, blocks and bias')
    return DenseWindow(*(options[name] for name in DENSE_FIELDS))


def dense_key(spec):
    return f'dense_b{spec.batch}_k{spec.chunks}_n{spec.blocks}_j{spec.bias}'


def argument_types(spec):
    import numpy as np
    from ml_dtypes import bfloat16
    from aie.dialects.aiex import v8bfp16ebs8
    from program_catalogue import STREAM_ABI

    completion = STREAM_ABI['completion']
    return tuple(np.ndarray[(n,), np.dtype[dtype]] for n,dtype in (
        (spec.x_elements,bfloat16), (spec.b_records,v8bfp16ebs8),
        (spec.c_elements,bfloat16), (2,bfloat16),
        ((completion['region_bytes']+completion['bytes'])//2,bfloat16)))


class _Slots:
    """One standing depth ring plus, when needed, a final short ring."""
    def __init__(self,dma,tile,direction,ch,depth,total,frames):
        self.depth,self.total = depth,total
        self.full,self.tail = divmod(total,depth)
        self.whole = dma.configure_ring(tile,direction,ch,[f for slot in range(depth) for f in frames(slot)]) if self.full else None
        self.last = dma.configure_ring(tile,direction,ch,[f for slot in range(self.tail) for f in frames(slot)]) if self.tail else None
        self.starts = 0
        self.tail_started = False

    @property
    def tasks(self):
        return tuple(t for t in (self.whole,self.last) if t is not None)

    def queue(self,dma,frames):
        needed = min(self.full,(frames+self.depth-1)//self.depth)
        if needed > self.starts:
            dma.queue_ring(self.whole,needed-self.starts)
            self.starts = needed
        if frames > self.full*self.depth and not self.tail_started:
            dma.queue_ring(self.last,1)
            self.tail_started = True

    def progress(self,dma,frames):
        if self.whole is not None:
            dma.ring_progress(self.whole,min(self.full,frames//self.depth))
        if self.tail_started and frames == self.total:
            dma.ring_progress(self.last,1)


def emit_dense_window(array,dma,placement,x,b,c,spec,*,complete):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import OBJECT_COLUMN, PACKET_ROWS, lock_value_address

    cc,mc = placement.core.stage('window'),placement.memory.stage('window')
    ci,cb,co = (cc.frame(name) for name in ('in','second','out'))
    mi,mb,mo = (mc.frame(name) for name in ('in','second','out'))
    a_bytes,b_bytes,c_bytes = M*K*2,RECORDS*9,M*N*2
    half = c_bytes//2
    for frame,length in ((ci,a_bytes),(cb,b_bytes),(co,c_bytes),(mi,ROWS*a_bytes),
                         (mb,b_bytes),(mo,ROWS*c_bytes)):
        if frame.frame.frame_bytes < length:
            raise ValueError('dense compact DMA exceeds its window frame')
    objects = spec.chunks + spec.bias
    tiles = spec.groups * spec.blocks
    endpoints = {name:[] for name in ('X','B','C')}
    dma.begin_object_route('dense_window')

    def ring(name,tile,direction,ch,layout,frames):
        total = tiles * {'X':spec.chunks,'B':objects,'C':1}[name]
        physical = layout.frame.depth
        # A's one physical slot can be visited twice per queue pass. Both
        # descriptors acquire the same slot lock; this adds no buffering.
        depth = max(2,physical) if name=='X' else physical
        endpoints[name].append(_Slots(dma,tile,direction,ch,depth,total,lambda s:frames(s%physical)))

    def lock(col,row,ident,value):
        npu_write32(address=lock_value_address(col,row,ident),value=value)

    for column,cores in enumerate(array.cores):
        memory = array.memory[column]
        ml = memory.locks
        # select_engine initializes core A and mem A from the declared window
        # depth. Dense uses those same depths, but its C lock counts tiles.
        lock(column,1,0,ROWS*mi.frame.depth)
        for row,core in enumerate(cores):
            lock(column,row+2,0,ci.frame.depth)
            lock(column,row+2,2,cb.frame.depth)
            lock(column,row+2,4,co.frame.depth)
            lock(column,1,2+2*row,mo.frame.depth)
            for word,value in enumerate((-1,spec.groups,spec.blocks,spec.chunks,spec.bias,
                                         spec.valid_rows(spec.groups-1,column,row))):
                core.parameters[word] = value
            ie,iff,de,df,oe,of,_ = core.locks
            ring('X',core.tile,D.S2MM,0,ci,lambda slot:[DmaFrame(core.arena,a_bytes,ci.slot_offset(slot),
                locks=DmaLocks(ie,iff),dimensions=((M,16),(K//8,M*16),(16,1)))])
            ring('B',core.tile,D.S2MM,1,cb,lambda slot:[DmaFrame(core.arena,b_bytes,cb.slot_offset(slot),locks=DmaLocks(de,df))])
            # [half*row8][co8][lane_r][lane_co] -> stream
            # [co8][half*row8][lane_r][lane_co]. Mem S2MM scatters that
            # into [half][row][co]; no 4-D chain or halfword write needed.
            ring('C',core.tile,D.MM2S,0,co,lambda slot:[DmaFrame(core.arena,c_bytes,co.slot_offset(slot),
                locks=DmaLocks(of,oe),dimensions=((K//8,128),(2*M//8,1024),(128,1)))])
            free,full = ml[2+2*row:4+2*row]
            ring('C',memory.tile,D.S2MM,row,mo,lambda slot:[DmaFrame(memory.arena,c_bytes,
                mo.slot_offset(slot)+row*c_bytes,locks=DmaLocks(free,full),
                dimensions=((K//8,16),(2*M,K*2),(16,1)))])
        ring('X',memory.tile,D.S2MM,4,mi,lambda slot:[DmaFrame(memory.arena,ROWS*a_bytes,mi.slot_offset(slot),
            locks=DmaLocks(ml[0],ml[1],ROWS,ROWS))])
        ring('X',memory.tile,D.MM2S,0,mi,lambda slot:[DmaFrame(memory.arena,a_bytes,mi.slot_offset(slot)+row*a_bytes,
            locks=DmaLocks(ml[1],ml[0]),packet=(0,PACKET_ROWS[row])) for row in range(ROWS)])
        # Send half-major across the four cores. The first half returns its
        # full token to the SAME lock; only the second half returns the free
        # token, so a subsequent core tile cannot overwrite a live neighbor.
        ring('C',memory.tile,D.MM2S,1,mo,lambda slot:[DmaFrame(memory.arena,half,mo.slot_offset(slot)+row*c_bytes+h*half,
            locks=DmaLocks(ml[3+2*row],ml[(3 if h==0 else 2)+2*row]))
            for h in range(2) for row in range(ROWS)])
        if column == OBJECT_COLUMN:
            lock(column,1,10,ROWS*mb.frame.depth)
            ring('B',memory.tile,D.S2MM,5,mb,lambda slot:[DmaFrame(memory.arena,b_bytes,mb.slot_offset(slot),
                locks=DmaLocks(ml[10],ml[11],ROWS,ROWS))])
            ring('B',memory.tile,D.MM2S,2,mb,lambda slot:[DmaFrame(memory.arena,b_bytes,mb.slot_offset(slot),
                locks=DmaLocks(ml[11],ml[10],ROWS,ROWS))])

    for column,cores in enumerate(array.cores):
        for row in range(len(cores)):
            lock(column,row+2,6,1)

    # A/B source-only progress follows the bounded input-ring precedent in
    # weight_update.py. At most both stages' slot depths, plus one in-flight
    # route frame, can lag an awaited shim task. A completed C wave proves
    # consumption of every input, including the last synthetic bias object.
    lag = {'X':ci.frame.depth+mi.frame.depth+1,'B':cb.frame.depth+mb.frame.depth+1}
    counts = dict.fromkeys(endpoints,0)

    def queue(name,increment):
        counts[name] += increment
        for endpoint in endpoints[name]:
            endpoint.queue(dma,counts[name])

    def progress(name,count):
        for endpoint in endpoints[name]:
            endpoint.progress(dma,count)

    def shim(column,dir,channel,data,tap,token):
        dims = tuple(zip(tap.sizes,tap.strides))
        # Singleton iteration is not an address dimension. A zero step on
        # a *counted* dimension would wrap; zero iteration replays X in place.
        if tap.repeats == 1:
            dims = dims[1:]
        if any(n>1 and step<=0 for n,step in dims[-3:]):
            raise ValueError('dense DMA counted stride must be positive')
        return dma.configure(array.shims[column],dir,channel,
            [DmaFrame(data,prod(tap.sizes[-3:]),tap.offset,dimensions=dims)],
            repeat_count=tap.repeats-1,issue_token=token)

    resident_sources, resident_signature, resident_offsets = (), None, ()

    def feed(group,block,first,nx,nb,replay,token,*,groups=1):
        nonlocal resident_sources,resident_signature,resident_offsets
        queue('X',nx*replay*groups)
        queue('B',nb*groups)
        tasks = []
        if nx:
            for col in range(COLS):
                tap = spec.x(group,col,first,nx,replay)
                if groups>1:
                    tap = Pattern(tap.offset,(groups,*tap.sizes[1:]),(GROUP*K,*tap.strides[1:]),groups)
                tasks.append((col,0,x,tap,False))
        if groups>1:
            tap = spec.b(block*objects+first,nb)
            tap = Pattern(tap.offset,(groups,*tap.sizes[1:]),tap.strides,groups)
            tasks.append((OBJECT_COLUMN,1,b,tap,False))
        else:
            # F/D objects are contiguous, including bias. No counted
            # dimension (or 1023-object wrap) is needed for this source.
            tap=Pattern((block*objects+first)*RECORDS,(nb*RECORDS,),(),1)
            tasks.append((OBJECT_COLUMN,1,b,tap,True))
        signature=tuple((col,ch,p.sizes,p.strides,p.repeats,flat) for col,ch,_,p,flat in tasks)
        offsets=tuple((int(ch==1), p.offset*(9 if ch==1 else 2)) for _,ch,_,p,_ in tasks)
        model=getattr(dma,'resident_cost',None)
        if model is not None:model['waves']+=1
        if token and signature==resident_signature and all(off%4==0 for _,off in offsets):
            if model is not None:
                model['refills']+=1
                model['patches']+=sum(a!=b for a,b in zip(resident_offsets,offsets))
                model['task_pushes']+=len(tasks)
                model['refill_syncs']+=len(tasks)
            if not getattr(dma,'probe_fixed',False):
                for task,old,new in zip(resident_sources,resident_offsets,offsets):
                    dma.replay_shim_chain(task,(None if old==new else new,))
            resident_offsets=offsets
            return resident_sources,True
        dma.free_synced(resident_sources)
        resident_sources,resident_signature,resident_offsets=(),None,()
        result=tuple(dma.configure(array.shims[col],D.MM2S,ch,[DmaFrame(data,p.sizes[0],p.offset)],issue_token=token)
                     if flat else shim(col,D.MM2S,ch,data,p,token) for col,ch,data,p,flat in tasks)
        dma.start(*result)
        if model is not None:model['templates']+=1
        if token:resident_sources,resident_signature,resident_offsets=result,signature,offsets
        return result,False

    # Block outer, group inner. Replay B while A/C advance to the next
    # group. A single group can still batch blocks and replay A instead.
    # One of four queue entries may still own the lagging tail. Two
    # frames per pass in each input ring give three fresh 256-pass entries.
    feed_tiles = max(1,(3*RING_PASSES*2)//objects)
    # A complete reduction must fit the 10-bit counted chunk axis
    # before we can replay it over groups. Otherwise finish each group's
    # K segments before advancing the worker to its next group.
    whole_reduction = objects <= MAX_DIM
    wave = min(SHIM_ITER,feed_tiles) if whole_reduction else 1
    panel = panel_groups(spec.groups)
    # C consumes one grant per tile, not per reduction MAC. Retain one
    # shim sink over the full six-bit block iteration, independent of the
    # input ring's shorter feed segments.
    block_wave = SHIM_ITER if spec.groups==1 else 1

    def retire_feed(tasks,replayed):
        if not (replayed and getattr(dma,'probe_fixed',False)):
            for task in tasks:dma.sync_shim_token(task)
        for name in ('X','B'):
            progress(name,max(0,counts[name]-lag[name]))
    for block in range(0,spec.blocks,block_wave):
        nb=min(block_wave,spec.blocks-block)
        group=0
        while group<spec.groups:
            ng=min(wave,panel-group%panel,spec.groups-group)
            queue('C',ng*nb)
            sinks = []
            for col in range(COLS):
                tap = spec.c(group,col,block,nb)
                if ng>1:
                    tap = Pattern(tap.offset,(ng,*tap.sizes[1:]),(GROUP*K,*tap.strides[1:]),ng)
                sinks.append(shim(col,D.S2MM,0,c,tap,True))
            dma.start(*sinks)
            if whole_reduction:
                per_feed=feed_tiles
                for first in range(0,nb,per_feed):
                    n=min(per_feed,nb-first)
                    more=first+n<nb
                    sources,replayed=feed(group,block+first,0,spec.chunks,objects*n,n,more,groups=ng)
                    if more:retire_feed(sources,replayed)
            else:
                for bidx in range(block,block+nb):
                    for first in range(0,objects,FEED):
                        n=min(FEED,objects-first)
                        more=first+n<objects or bidx+1<block+nb
                        sources,replayed=feed(group,bidx,first,min(n,max(0,spec.chunks-first)),n,1,more)
                        if more:retire_feed(sources,replayed)
            dma.retire_drained((*sources,*sinks),sinks)
            for name in endpoints:
                progress(name,counts[name])
            group+=ng
    complete(tuple(task for rings in endpoints.values() for endpoint in rings for task in endpoint.tasks))
    dma.end_object_route('dense_window')
