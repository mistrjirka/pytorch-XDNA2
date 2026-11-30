"""Grouped channel slabs over the resident four-row packet topology."""
from max_pool_stripe_transport import CompactStripeInput, StripeRect, forward_egress


def grouped_rect(rect, rows):
    if isinstance(rect, CompactStripeInput):
        return CompactStripeInput(rect.base, rect.height, rect.width, rows*rect.lanes, rect.batch_pitch)
    return StripeRect(rect.base, rect.height, rect.width, rect.row_stride, rect.pixel_stride, rows*rect.pixel_bytes)


def group_rings(program, dma, column, rows, source, output, index, backward, *, in_depth):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from dma_program import DmaFrame as Frame, DmaLocks as Locks

    if not 1<=rows<=4 or in_depth not in (1,2):
        raise ValueError('pool row rings need 1–4 rows and one/two ingress slots')
    mt = program.array.memory[column]
    cs = program.placement.core.stage('max_pool_stripe')
    ms = program.placement.memory.stage('max_pool_stripe').frame('out')
    offset = ms.slot_offset(0)
    ml = mt.locks
    inputs = [(source,4,0)] + ([(index,5,10)] if backward else [])
    ingress = []
    receives = [[] for _ in range(in_depth)]
    for rect, channel, lock in inputs:
        pixel = rect.pixel_bytes
        row_bytes = rect.width*pixel
        group_bytes = row_bytes*rows
        npu_write32(address=lock_value_address(column,1,lock),value=in_depth)
        writes = []
        for s in range(in_depth):
            base = offset+s*group_bytes
            writes.append(Frame(mt.arena,group_bytes,base,locks=Locks(ml[lock],ml[lock+1],1,rows)))
        ingress.append(dma.configure_ring(mt.tile,D.S2MM,channel,writes))
        for s in range(in_depth):
            base = offset+s*group_bytes
            receives[s].append((rect,base,pixel,row_bytes,group_bytes,lock))
        offset += in_depth*group_bytes
    memtx = []
    for slots in receives:
        for r in range(rows):
            for rect, base, pixel, row_bytes, group_bytes, lock in slots:
                compact = isinstance(rect,CompactStripeInput)
                start = r*(row_bytes if compact else pixel)
                dims = None if compact else ((rect.width,pixel*rows),(pixel,1))
                memtx.append(Frame(mt.arena,row_bytes,base+start,(0,PACKET_ROWS[r]),
                                   Locks(ml[lock+1],ml[lock],1,int(r==rows-1)),dims))
    ingress.append(dma.configure_ring(mt.tile,D.MM2S,0,memtx))

    value_bytes = output.width*output.pixel_bytes
    index_bytes = index.width*index.pixel_bytes
    stored = value_bytes*rows + (0 if backward else index_bytes*rows)
    if offset+2*stored>ms.offset+ms.frame.frame_bytes:
        raise ValueError('max_pool group exceeds memtile stripe storage')
    # Per-row free locks start with one frame. Two alternating slots allow a
    # writer released by the first chunk to fill the *next* slot, not the
    # slot still being drained. All rows publish to the same ready lock.
    ready = ml[3]
    npu_write32(address=lock_value_address(column,1,3),value=0)
    core_inputs, core_outputs, fills = [], [], []
    for r, cb in enumerate(program.array.cores[column][:rows]):
        ie, iff, je, jf, oe, of, _ = cb.locks
        for lock in (0,4,*((2,) if backward else ())):
            npu_write32(address=lock_value_address(column,r+2,lock),value=1)
        core_frames = [Frame(cb.arena,source.width*source.pixel_bytes,cs.frame('in').slot_offset(0),locks=Locks(ie,iff))]
        if backward:
            core_frames.append(Frame(cb.arena,index_bytes,cs.frame('indices').slot_offset(0),locks=Locks(je,jf)))
        core_inputs.append(dma.configure_ring(cb.tile,D.S2MM,0,core_frames))
        core_outputs.append(dma.configure_ring(cb.tile,D.MM2S,0,[Frame(cb.arena,value_bytes+(0 if backward else index_bytes),
                                                     cs.frame('out').slot_offset(0),locks=Locks(of,oe))]))
        free = ml[2+2*r]
        npu_write32(address=lock_value_address(column,1,2+2*r),value=1 if backward else 2)
        parts = []
        for slot in range(2):
            base = offset+slot*stored
            parts.append(Frame(mt.arena,value_bytes,base+r*output.pixel_bytes,
                locks=Locks(free,ready,1,rows if backward else 0),
                dimensions=((output.width,rows*output.pixel_bytes),(output.pixel_bytes,1))))
            if not backward:
                parts.append(Frame(mt.arena,index_bytes,base+rows*value_bytes+r*index.pixel_bytes,
                    locks=Locks(free,ready,1,max(2,rows)),
                    dimensions=((index.width,rows*index.pixel_bytes),(index.pixel_bytes,1))))
        fills.append(dma.configure_ring(mt.tile,D.S2MM,r,parts))
    # The first chunk waits for every row (rows^2 credits, fewer than rows
    # credits left for subsequent chunks). Each chunk frees one row writer.
    drains = []
    for slot in range(2):
        base = offset+slot*stored
        group_v, group_i = rows*value_bytes, rows*index_bytes
        if backward:
            chunks=[(value_bytes,r,1) for r in range(rows)]
        elif rows==1:
            chunks=[(group_v,0,0),(group_i,0,2)]
        else:
            # Evenly divide V then I into exactly `rows` slices.
            nv=rows//2
            chunks=[(group_v//nv,r,2) for r in range(nv)]
            chunks.extend((group_i//(rows-nv),r,2) for r in range(nv,rows))
        for k,(length,r,give) in enumerate(chunks):
            drains.append(Frame(mt.arena,length,base,locks=Locks(ready,ml[2+2*r],
                         rows*rows-rows+1 if k==0 else 1,give)))
            base += length
    drain = dma.configure_ring(mt.tile,D.MM2S,1,drains)
    return tuple(ingress), tuple(core_inputs), (*fills,drain), tuple(core_outputs)


def counted_sheet_runs(sheets):
    """Coalesce adjacent batches, never cross a channel-plane slab."""
    first = 0
    while first < len(sheets):  # caller bounds this slice by the shim queue
        origin = sheets[first]
        pitch = tuple(r.batch_pitch for r in origin)
        count = 1
        if max(pitch)<=1<<22:
            while first+count<len(sheets) and all(
                    b.base==a.base+count*p for a,b,p in zip(origin,sheets[first+count],pitch,strict=True)):
                count += 1
        yield origin,count,pitch
        first += count


def emit_grouped_rows(program, dma, source_bo, index_bo, output_bo, columns, rows, *, backward, read_rows, complete,
                      coefficient=None):
    """One sheet schedule of equal-size per-row streams, no per-core shim tasks.

    `columns` contains grouped source/index/result rectangles in each
    column's execution order. A bounded bank can queue multiple 64-row
    terminal chains without reprogramming an active descriptor.
    """
    from aie.dialects.aie import DMAChannelDir as D
    from dma_program import ResidentDmaWave

    bank = GroupedCoefficientBank(program, dma, *coefficient) if coefficient else None
    _, index, output = columns[0][0]
    # Ring capacity: 4 queue entries * 256 passes; output ping-pongs in pairs.
    # FWD: one 64-row iteration chain per sheet, <=4 queued chains per shim.
    # BWD: a counted sheet is <=1023 rows; bound total core visits too.
    wave_size = min(4, 1024//max(read_rows,output.height))
    in_depth = 2 if read_rows%2==0 else 1
    if not wave_size or output.height%2:
        raise ValueError('group wave needs at least one complete pair of output rows')
    # Rectangles are already grouped; local DMA works on one sub-slab per core.
    def subrect(rect):
        if isinstance(rect,CompactStripeInput):
            return CompactStripeInput(rect.base,rect.height,rect.width,rect.lanes//rows,rect.batch_pitch)
        return StripeRect(rect.base,rect.height,rect.width,rect.row_stride,rect.pixel_stride,rect.pixel_bytes//rows)
    rings = [group_rings(program,dma,col,rows,*(subrect(r) for r in (s,o,i)),backward,in_depth=in_depth)
             for col, ((s,i,o),*_) in enumerate(columns)]
    resident = ResidentDmaWave(dma)
    completed = [0]*len(columns)
    for first in range(0,max(map(len,columns)),wave_size):  # queue and BD capacity bound above
        specs, sinks, active = [], [], []
        for col, sheets in enumerate(columns):
            visit = sheets[first:first+wave_size]
            if not visit:
                continue
            shim = program.array.shims[col]
            n = len(visit)
            ingress, core_in, egress, core_out = rings[col]
            for legs, count in ((ingress,n*read_rows//in_depth),(core_in,n*read_rows),
                                (egress,n*output.height//2),(core_out,n*output.height)):
                for leg in legs:
                    dma.queue_ring(leg,count)
            if backward:
                for (src,idx,out),sheets_in_run,(sp,ip,op) in counted_sheet_runs(visit):
                    repeat = sheets_in_run-1
                    specs.extend(((shim,D.MM2S,0,(src.repeated_sheet(source_bo,sheets_in_run,sp,read_rows),),repeat,False),
                                  (shim,D.MM2S,1,(idx.repeated_sheet(index_bo,sheets_in_run,ip,read_rows),),repeat,False)))
                    sinks.append(len(specs))
                    specs.append((shim,D.S2MM,0,(out.repeated_sheet(output_bo,sheets_in_run,op,out.height),),repeat,True))
            else:
                for src, idx, out in visit:
                    specs.append((shim,D.MM2S,0,(src.frame(source_bo,0,read_rows),),0,False))
                    frames, repeat = forward_egress(out,idx,output_bo,index_bo,0,out.height)
                    sinks.append(len(specs))
                    specs.append((shim,D.S2MM,0,frames,repeat,True))
            active.append((col,n))
        resident.launch(tuple(specs),tuple(sinks))
        for col,n in active:
            completed[col]+=n
            slabs=completed[col]
            ingress, core_in, egress, core_out = rings[col]
            for legs,count in ((ingress,slabs*read_rows//in_depth),(core_in,slabs*read_rows),
                               (egress,slabs*output.height//2),(core_out,slabs*output.height)):
                for leg in legs:
                    dma.ring_progress(leg,count)
    resident.finish()
    legs = tuple(leg for by_column in rings for pair in by_column for leg in pair)
    complete((*legs, *bank.legs) if bank else legs)
    if bank:
        dma.end_object_route(bank.owner)


class GroupedCoefficientBank:
    """Broadcast one bank for a dispatch confined to that bank's slabs."""
    owner = 'grouped max pool coefficients'

    def __init__(self, program, dma, source, size, bank):
        from aie.dialects.aie import DMAChannelDir as D
        from aie.dialects.aiex import npu_write32
        from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
        from dma_program import DmaFrame as Frame, DmaLocks as Locks, ResidentDmaWave
        from max_pool_stripe_dma import COEFFICIENT_BANKS_PER_PORT, COEFFICIENT_REGION
        from program_catalogue import STREAM_ABI

        dma.begin_object_route(self.owner)
        array = program.array
        memory = array.memory[0]
        ml = memory.locks
        stage = program.placement.memory.stage('max_pool_stripe')
        offset = stage.frame('indices').slot_offset(0)
        npu_write32(address=lock_value_address(0,1,10),value=INPUT_PARTS)
        self.legs = [
            dma.configure_ring(memory.tile,D.S2MM,5,[Frame(memory.arena,size,offset,locks=Locks(ml[10],ml[11],INPUT_PARTS,INPUT_PARTS))]),
            dma.configure_ring(memory.tile,D.MM2S,2,[Frame(memory.arena,size,offset,locks=Locks(ml[11],ml[10],INPUT_PARTS,INPUT_PARTS))]),
        ]
        offset = program.placement.core.stage('max_pool_stripe').frame('indices').slot_offset(0)
        for column, cores in enumerate(array.cores):
            for row, binding in enumerate(cores):
                free, ready = binding.locks[2:4]
                npu_write32(address=lock_value_address(column,row+2,2),value=1)
                self.legs.append(dma.configure_ring(binding.tile,D.S2MM,1,[Frame(binding.arena,size,offset,locks=Locks(free,ready))]))
        for leg in self.legs:
            dma.queue_ring(leg,1)

        def remap(port, offset):
            if port != 3 or offset:
                raise ValueError('unexpected grouped max-pool coefficient relocation')
            group, region = divmod(bank, COEFFICIENT_BANKS_PER_PORT)
            return (STREAM_ABI['arguments']+group-1 if group else port, region*COEFFICIENT_REGION)

        wave = ResidentDmaWave(dma)
        wave.launch(((array.shims[0],D.MM2S,1,(Frame(source,size,0),),0,True),),(0,),remap=remap if bank else None)
        wave.finish()
