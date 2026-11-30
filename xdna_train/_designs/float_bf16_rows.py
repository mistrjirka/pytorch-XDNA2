"""Disjoint BF16 word frames striped over the Float transport workers."""


def emit_bf16_rows(program,dma,lhs,rhs,target,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from column_workers import split_range
    from dma_program import ResidentDmaWave
    from float_loss import ADD_VALUES, CORE_OUTPUT_BYTES, Bf16ThresholdBackwardStream, loss_dispatch_words
    from halfword_copy_rows import row_rings
    from split_transfers import frame, output_depth, start_dispatch

    array=program.array
    columns,lanes=len(array.shims),len(PACKET_ROWS)
    threshold=isinstance(spec,Bf16ThresholdBackwardStream)
    if threshold:
        plane_frames,planes,*strides=spec.geometry
        full,tail=plane_frames*planes,0
        # At most five BDs per port even when the plane pitch exceeds
        # the shim field: a partial head and at most four other planes.
        plane_nd=plane_frames<=1023 and max(strides)<=1<<22
        cap=min(1024,(1023 if plane_nd else 4)*plane_frames//lanes)
    else:
        full,tail=divmod(spec.bf16_add,ADD_VALUES)
        cap=1024
    groups,extra=divmod(full,lanes)
    ranges=split_range(groups,min(groups,columns)) if groups else ()
    last=min(len(ranges),columns-1)
    used=tuple(c for c in range(columns) if c<len(ranges) or c==last and (extra or tail))
    def count(c,r):
        return (len(ranges[c]) if c<len(ranges) else 0)+int(c==last and r<extra)
    def short(c,r):return tail if c==last and r==0 else 0
    program.select_engine('float_loss',active=lambda c,r: bool(count(c,r) or short(c,r)))
    output_depth(array,1,columns=used)
    for c in used:
        for r in range(lanes):
            for lid in (0,2): npu_write32(address=lock_value_address(c,r+2,lid),value=1)
    start_dispatch(array,lambda c,r:loss_dispatch_words((0,)*5+(count(c,r),int(bool(short(c,r))),short(c,r))+
                                                      (0,)*12+(int(threshold),)))

    def raster(arg,stride,first,n):
        if stride==plane_frames*CORE_OUTPUT_BYTES:
            return (frame(arg,n*CORE_OUTPUT_BYTES,first*CORE_OUTPUT_BYTES),)
        out=[]
        while n:
            plane,row=divmod(first,plane_frames)
            whole=n//plane_frames if plane_nd and not row else 0
            if whole>1:
                take=whole*plane_frames
                out.append(frame(arg,take*CORE_OUTPUT_BYTES,plane*stride,
                                 dims=((whole,stride),(plane_frames,CORE_OUTPUT_BYTES),(CORE_OUTPUT_BYTES,1))))
            else:
                take=min(n,plane_frames-row)
                out.append(frame(arg,take*CORE_OUTPUT_BYTES,plane*stride+row*CORE_OUTPUT_BYTES))
            first+=take; n-=take
        return tuple(out)

    def run(work,limit):
        banks={c:row_rings(program,dma,c,members,(size,size),size,stage='float_loss',separate_rhs=True)
               for c,_,_,members,size in work}
        resident=ResidentDmaWave(dma)
        for start in range(0,max(passes for _,_,passes,_,_ in work),limit):
            tasks,sinks,progress=[],[],[]
            for c,first,passes,members,size in work:
                n=min(limit,passes-start)
                if n<=0:continue
                first+=start*members
                shim=array.shims[c]
                args=(lhs,rhs,target)
                if threshold:
                    payloads=[raster(arg,stride,first,n*members) for arg,stride in zip(args,strides,strict=True)]
                else:
                    payloads=[(frame(arg,n*members*size,first*CORE_OUTPUT_BYTES),) for arg in args]
                tasks.extend((shim,D.MM2S,ch,payloads[ch],0,False) for ch in (0,1))
                sinks.append(len(tasks))
                tasks.append((shim,D.S2MM,0,payloads[2],0,True))
                for ring in banks[c]:dma.queue_ring(ring,n)
                progress.append((c,start+n))
            resident.launch(tasks,sinks)
            for c,done in progress:
                for ring in banks[c]:dma.ring_progress(ring,done)
        resident.finish()
        dma.free_synced([ring for bank in banks.values() for ring in bank])

    if ranges:
        run(tuple((c,r.start*lanes,len(r),lanes,CORE_OUTPUT_BYTES) for c,r in enumerate(ranges)),cap)
    if extra:
        run(((last,groups*lanes,1,extra,CORE_OUTPUT_BYTES),),1)
    if tail:
        # One worker owns the short suffix and the final BF16 word.
        run(((last,full,1,1,((tail+1)//2)*4),),1)
    for c in used:
        for lid in (0,10):npu_write32(address=lock_value_address(c,1,lid),value=2*INPUT_PARTS)
        for r in range(lanes):
            for lid in (0,2):npu_write32(address=lock_value_address(c,r+2,lid),value=2)
