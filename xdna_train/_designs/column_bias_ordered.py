"""Array transport for compact bias's ordered FP32 frame sums."""
from dma_program import DmaFrame, ResidentDmaWave


PARTIAL = 8  # two independent FP32 channel sums per original input frame


def bias_dispatch(array):
    """Reset active RTPs on first use, then patch only changed words.

    Inactive cores still take the dispatch lock and report completion, but
    the engine selector is zero. Never carry a shadow across stream calls.
    """
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import lock_value_address

    previous={}
    def dispatch(values):
        for c,cores in enumerate(array.cores):
            for r,binding in enumerate(cores):
                words=values(c,r)
                if words:
                    old=previous.get((c,r),())
                    for i,v in enumerate(words):
                        if i>=len(old) or old[i]!=v:
                            binding.parameters[i]=v
                    previous[c,r]=words
                npu_write32(address=lock_value_address(c,r+2,6),value=1)
    return dispatch


def emit_nchw_ordered(program,dma,dy,target,scratch,geometry,complete):
    from itertools import islice
    from math import gcd
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from float_loss import INPUT_BYTES, loss_dispatch_words
    from loss_reduce_stream import QUEUE_ENTRIES, QUEUE_REPEAT, _flat_map_partition
    from split_transfers import DmaLocks, output_depth

    array=program.array
    dispatch=bias_dispatch(array)
    cs,ms=(getattr(program.placement,p).stage('float_loss') for p in ('core','memory'))
    ci,co=(cs.frame(k) for k in ('in','out'))
    mi,mo=(ms.frame(k) for k in ('in','out'))
    rows=len(PACKET_ROWS)
    columns=len(array.shims)
    # Four hardware queue entries of 256 passes each. Drain the S2MM
    # token before reusing a local entry or patching either shim leg.
    max_passes=QUEUE_ENTRIES*QUEUE_REPEAT

    def bd(b,n,at,acquire,release,credits=1,packet=None):
        return DmaFrame(b.arena,n,at,packet,DmaLocks(b.locks[acquire],b.locks[release],credits,credits))

    def select(counts):
        live=lambda c,r:r<counts[c]
        program.select_engine('float_loss',active=live)
        used=[c for c in range(columns) if counts[c]]
        output_depth(array,1,columns=used)
        for c in used:
            npu_write32(address=lock_value_address(c,1,0),value=INPUT_PARTS)
            for r in range(counts[c]):
                npu_write32(address=lock_value_address(c,r+2,0),value=1)

    def ports(c,live,size,configure,partial):
        mb=array.memory[c]
        tasks=[]
        reads=[]; sends=[]; outs=[]
        for r in range(live):
            cb=array.cores[c][r]
            # One memtile input slot holds one full (4 KiB) input frame.
            # Packet sends recycle that slot after each individual receive.
            reads.append(bd(mb,size,mi.offset,0,1,INPUT_PARTS))
            sends.append(bd(mb,size,mi.offset,1,0,INPUT_PARTS,(0,PACKET_ROWS[r])))
            at=mo.offset+r*PARTIAL
            tasks.extend((configure(cb.tile,D.S2MM,0,(bd(cb,size,ci.offset,0,1),)),
                          configure(cb.tile,D.MM2S,0,(bd(cb,partial,co.offset,5,4),)),
                          configure(mb.tile,D.S2MM,r,(bd(mb,partial,at,2+2*r,3+2*r),))))
            outs.append(bd(mb,partial,at,3+2*r,2+2*r))
        return (*tasks,configure(mb.tile,D.S2MM,4,reads),configure(mb.tile,D.MM2S,0,sends),
                configure(mb.tile,D.MM2S,1,outs))

    for channel,planes,active,envelope,fragment,base,count in geometry.ordered_groups():
        bulk,partition=_flat_map_partition(planes*count,0,fragment,columns,rows,1)
        live=[rows if bulk else len(tail) for _,tail in partition]
        select(live)
        per_batch=envelope//fragment
        parity=(geometry.channels*geometry.spatial)&1
        def words(c,r):
            first,tail=partition[c]
            if r>=live[c]:return ()
            return loss_dispatch_words((0,)*21+(bulk+(r<len(tail)),first+r,rows,per_batch)+
                                       (0,)*5+(count,0,0,0,fragment,active,parity,geometry.spatial))
        dispatch(words)
        rings=[ports(c,rows,2*fragment,dma.configure_ring,PARTIAL) if bulk else () for c in range(columns)]
        residents=[ResidentDmaWave(dma) for _ in partition]
        # Share the 16 hardware shim BDs: fifteen ingress records, one
        # contiguous partial drain. Only extend a wave while both the BD
        # bank and local repeat queues can describe it.
        bank_limit=15
        def inputs(begin,n):
            while n:
                plane,pos=divmod(begin,count)
                take=min(n,count-pos)
                yield from geometry.batch_frames(dy,channel+2*plane,active,envelope,fragment,pos,take)
                begin+=take;n-=take
        # Geometry that fits in one local queue grant doesn't need a full
        # 15-BD reservation (and its initial BD writes). Retain a fixed
        # per-column template sized for both the body and the short tail.
        bank_sizes=[bank_limit]*columns
        if bulk<=max_passes:
            for c,(start,tail) in enumerate(partition):
                lengths=(len(tuple(islice(inputs(start,bulk*rows),bank_limit+1))),
                         len(tuple(inputs(start+bulk*rows,len(tail)))))
                bank_sizes[c]=max(1,min(bank_limit,max(lengths)))
        def launch(c,begin,n,source):
            sh=array.shims[c]
            out=DmaFrame(scratch,PARTIAL*n,PARTIAL*(base+begin))
            residents[c].launch(((sh,D.S2MM,0,(out,),0,True), (sh,D.MM2S,0,source,0,True)),(0,1),
                                synchronize=False,window_banks=(1,bank_sizes[c]))
        first=0
        while first<bulk:
            lo,hi=1,min(max_passes,bulk-first)
            while lo<hi:
                n=(lo+hi+1)//2
                if any(len(tuple(islice(inputs(start+first*rows,n*rows),limit+1)))>limit
                       for (start,_),limit in zip(partition,bank_sizes,strict=True)):
                    hi=n-1
                else:
                    lo=n
            for c,(start,_) in enumerate(partition):
                for ring in rings[c]:dma.queue_ring(ring,lo)
                begin=start+first*rows
                launch(c,begin,lo*rows,tuple(inputs(begin,lo*rows)))
            first+=lo
            for c,resident in enumerate(residents):
                resident.fence()
                for ring in rings[c]:dma.ring_progress(ring,first)
        for c,(start,tail) in enumerate(partition):
            if not tail:continue
            dma.free_synced(rings[c])
            rings[c]=()
            tasks=ports(c,len(tail),2*fragment,dma.configure,PARTIAL)
            dma.start(*tasks)
            begin=start+bulk*rows
            launch(c,begin,len(tail),tuple(inputs(begin,len(tail))))
            residents[c].fence()
            dma.free_synced(tasks)
        for c,resident in enumerate(residents):
            resident.finish()
            dma.free_synced(rings[c])
        complete()

    # The combine keeps the old fold over ascending frame ordinals. Its
    # one worker is intentional: these additions cannot be regrouped.
    cb,mb,sh=array.cores[0][0],array.memory[0],array.shims[0]
    groups=list(geometry.ordered_groups())
    chunk=gcd(INPUT_BYTES//PARTIAL,*(group[-1] for group in groups))
    pairs=geometry.channels//2
    singles=geometry.channels%2
    pair_chunks=groups[0][-1]//chunk if pairs else 1
    single_chunks=groups[-1][-1]//chunk if singles else 1
    bulk=pairs*pair_chunks
    total=bulk+singles*single_chunks
    def completed_planes(chunks):
        return min(chunks,bulk)//pair_chunks+max(0,chunks-bulk)//single_chunks

    select([1]+[0]*(columns-1))
    words=(0,)*25+(pairs+singles,pair_chunks,single_chunks,pairs)+(0,)*9+(chunk,)
    dispatch(lambda c,r:loss_dispatch_words(words) if c==r==0 else ())
    sink=dma.configure(sh,D.S2MM,0,(DmaFrame(target,4*(pairs+singles)),),issue_token=True)
    conf=dma.configure_ring
    drain=(conf(cb.tile,D.MM2S,0,(bd(cb,4,co.offset,5,4),)),
           conf(mb.tile,D.S2MM,0,(bd(mb,4,mo.offset,2,3),)),
           conf(mb.tile,D.MM2S,1,(bd(mb,4,mo.offset,3,2),)))
    n=chunk*PARTIAL
    rings=(conf(mb.tile,D.S2MM,4,(bd(mb,n,mi.offset,0,1,INPUT_PARTS),)),
           conf(mb.tile,D.MM2S,0,(bd(mb,n,mi.offset,1,0,INPUT_PARTS,(0,PACKET_ROWS[0])),)),
           conf(cb.tile,D.S2MM,0,(bd(cb,n,ci.offset,0,1),)))
    dma.start(sink)
    # Leave one queue entry for the handful of frames beyond the source
    # token (memtile, core and output stages each have one slot).
    cap=(QUEUE_ENTRIES-1)*QUEUE_REPEAT
    resident=ResidentDmaWave(dma)
    for first in range(0,total,cap):
        n=min(cap,total-first)
        produced=completed_planes(first+n)-completed_planes(first)
        if produced:
            for ring in drain:dma.queue_ring(ring,produced)
        for ring in rings:dma.queue_ring(ring,n)
        rd=DmaFrame(scratch,n*chunk*PARTIAL,first*chunk*PARTIAL)
        resident.launch(((sh,D.MM2S,0,(rd,),0,True),),(0,),update_linear_lengths=True)
        safe=max(0,first+n-3)
        for ring in rings:dma.ring_progress(ring,safe)
        for ring in drain:dma.ring_progress(ring,max(0,completed_planes(safe)-3))
    dma.retire_drained((*drain,sink,*rings),(sink,))
    resident.finish()
    complete()
