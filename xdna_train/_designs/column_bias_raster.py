"""Order-preserving channel sharding of raster bias."""
from dma_program import DmaFrame, ResidentDmaWave


def emit_raster_bias(program,dma,dy,target,scratch,spec,complete):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from float_loss import loss_dispatch_words
    from loss_reduce_stream import QUEUE_ENTRIES, QUEUE_REPEAT
    from split_transfers import DmaLocks, output_depth
    from column_bias_ordered import bias_dispatch

    n,channels,h,w,pitch,pixels,lanes,plane,group=spec.geometry
    array=program.array
    dispatch=bias_dispatch(array)
    cs,ms=(getattr(program.placement,p).stage('float_loss') for p in ('core','memory'))
    ci,co=(cs.frame(k) for k in ('in','out'))
    mi,mo=(ms.frame(k) for k in ('in','out'))
    rows=len(PACKET_ROWS)
    columns=len(array.shims)
    workers=columns*rows
    # A worker always visits its channel(s) in the original row order.
    # For a short image-raster cohort, keep one owner per channel so the
    # partials path can use all 32 workers even for a one-word owner pair.
    frame_pixels=128
    full,tail=divmod(n if group else pixels,frame_pixels)
    # The source token may be ahead of one core and one memtile slot.
    cap=(QUEUE_ENTRIES-1)*QUEUE_REPEAT
    def bd(b,n,at,a,z,credits=1,packet=None,dimensions=None):
        return DmaFrame(b.arena,n,at,packet,DmaLocks(b.locks[a],b.locks[z],credits,credits),dimensions)
    def setup(active):
        live=lambda c,r:c*rows+r<active
        program.select_engine('float_loss',active=live)
        used=[c for c in range(columns) if live(c,0)]
        output_depth(array,1,columns=used)
        for c in used:
            npu_write32(address=lock_value_address(c,1,0),value=INPUT_PARTS)
            for r in range(min(rows,active-c*rows)):
                npu_write32(address=lock_value_address(c,r+2,0),value=1)
        return used
    paired=2*workers
    direct=channels//paired*paired
    rest=((range(direct,channels,paired),(channels-direct+1)//2,False),) if group else tuple(
        (range(c,c+1),min(workers,channels-c),True) for c in range(direct,channels,workers))
    for groups,live,split in ((range(0,direct,paired),workers,False),*rest):
        if not groups: continue
        used=setup(live)  # Fewer workers only for a short channel cohort.
        prefix=(0,)*13+(frame_pixels,0,0,0 if group else pitch,h,w)+(0,)*12+(1,full,tail,0)
        words=tuple(loss_dispatch_words(prefix+(width,)) for width in (0,1,2))
        rings={}; drain=[]; edge=[]
        reads={c:ResidentDmaWave(dma) for c in used}
        sinks={c:ResidentDmaWave(dma) for c in used}
        def sizes(c):
            count=min(rows,live-c*rows)
            return count,4*((count+1)//2 if split else count)
        def source_ports(c,length,configure):
            count,width=sizes(c)
            mb=array.memory[c]
            specs=[configure(mb.tile,D.S2MM,4,(bd(mb,length*width,mi.offset,0,1,INPUT_PARTS),))]
            packets=[]
            for r in range(count):
                cb=array.cores[c][r]
                dims=((length,width),(4,1)) if width!=4 and length>1 else None
                credits=INPUT_PARTS-count+1 if r+1==count else 1
                packets.append(bd(mb,length*4,mi.offset+4*(r//2 if split else r),1,0,credits,(0,PACKET_ROWS[r]),dims))
                specs.append(configure(cb.tile,D.S2MM,0,(bd(cb,length*4,ci.offset,0,1),)))
            specs.append(configure(mb.tile,D.MM2S,0,packets))
            return tuple(specs)
        for c in used:
            count,_=sizes(c)
            mb=array.memory[c]
            sends=[]
            for r in range(count):
                cb=array.cores[c][r]; at=mo.offset+4*r; lock=2+2*r
                offset=co.offset+4*(r%2) if split else co.offset
                drain.extend((dma.configure_ring(cb.tile,D.MM2S,0,(bd(cb,4,offset,5,4),)),
                              dma.configure_ring(mb.tile,D.S2MM,r,(bd(mb,4,at,lock,lock+1),))))
                sends.append(bd(mb,4,at,lock+1,lock))
            drain.append(dma.configure_ring(mb.tile,D.MM2S,1,sends))
            rings[c]=source_ports(c,frame_pixels,dma.configure_ring) if full else ()
            if tail: edge.extend(source_ports(c,tail,dma.configure_ring))
        bulk=tuple(t for tasks in rings.values() for t in tasks)
        def feed(channel,first,repeats,length):
            # The physical 64- and 128-lane planes are multiples of 64.
            plane_index,start=divmod(channel,lanes)
            slab,pos=divmod(first,pixels) if group else (0,first)
            for c in used:
                _,width=sizes(c)
                at=2*(slab*group+plane_index*plane+pos*lanes+start+c*rows*(1 if split else 2))
                dims=((length,2*lanes),(width,1))
                if repeats>1: dims=((repeats,2*lanes*length),*dims)
                rd=DmaFrame(dy,repeats*length*width,at,dimensions=dims)
                reads[c].launch(((array.shims[c],D.MM2S,0,(rd,),0,True),),(0,),
                                synchronize=False,window_banks=(1,))
            for resident in reads.values():resident.fence()
        for group_index,channel in enumerate(groups):
            def args(c,r):
                index=c*rows+r
                if index>=live:return ()
                return words[0 if split else 1+int(channel+2*index+1<channels)]
            dispatch(args)
            for ring in drain:dma.queue_ring(ring,1)
            for c in used:
                count,_=sizes(c)
                wr=(DmaFrame(scratch,4*count,4*(channel+c*rows)) if split else
                    DmaFrame(target,4*count,2*channel+4*c*rows))
                sinks[c].launch(((array.shims[c],D.S2MM,0,(wr,),0,True),),(0,),synchronize=False)
            first=0
            while first<full:
                count=min(cap,full-first)
                if group:
                    slots=pixels//frame_pixels
                    count=min(count,slots-first%slots)
                for ring in bulk:dma.queue_ring(ring,count)
                feed(channel,first*frame_pixels,count,frame_pixels)
                first+=count
                for ring in bulk:dma.ring_progress(ring,group_index*full+max(0,first-3))
            if edge:
                for ring in edge:dma.queue_ring(ring,1)
                feed(channel,full*frame_pixels,1,tail)
            for resident in sinks.values():resident.fence()
            for ring in bulk:dma.ring_progress(ring,(group_index+1)*full)
            for ring in (*edge,*drain):dma.ring_progress(ring,group_index+1)
            complete()
        for resident in (*reads.values(),*sinks.values()):resident.finish()
        dma.free_synced((*bulk,*edge,*drain))

    if not group and direct!=channels:
        # Exactly one short combine: the at-most-63 single-channel FP32
        # partials share final BF16 words, so one worker narrows them.
        cb,mb,shim=array.cores[0][0],array.memory[0],array.shims[0]
        live=channels-direct
        rd_size=4*live; wr_size=4*((live+1)//2)
        setup(1)
        dispatch(lambda c,r:loss_dispatch_words((0,)*38+(live,1)) if c==r==0 else ())
        sink=dma.configure(shim,D.S2MM,0,(DmaFrame(target,wr_size,2*direct),),issue_token=True)
        tasks=(dma.configure(shim,D.MM2S,0,(DmaFrame(scratch,rd_size,4*direct),)),
               dma.configure(mb.tile,D.S2MM,4,(bd(mb,rd_size,mi.offset,0,1,INPUT_PARTS),)),
               dma.configure(mb.tile,D.MM2S,0,(bd(mb,rd_size,mi.offset,1,0,INPUT_PARTS,(0,PACKET_ROWS[0])),)),
               dma.configure(cb.tile,D.S2MM,0,(bd(cb,rd_size,ci.offset,0,1),)),
               dma.configure(cb.tile,D.MM2S,0,(bd(cb,wr_size,co.offset,5,4),)),
               dma.configure(mb.tile,D.S2MM,0,(bd(mb,wr_size,mo.offset,2,3),)),
               dma.configure(mb.tile,D.MM2S,1,(bd(mb,wr_size,mo.offset,3,2),)),sink)
        dma.start(*tasks)
        dma.retire_drained(tasks,(sink,))
        complete()


