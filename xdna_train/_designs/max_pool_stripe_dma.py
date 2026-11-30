"""Column-parallel stripe runner over the shared broadcast/split topology.

Each worker is core row 0 of one column with that column's memory tile and
shim: its own complete ingress/egress pipeline. Sheets (channel slab x batch
item) are independent, so workers own disjoint sheet rectangles and every
wave fences all columns together. A worker emits [BF16 row, optional i64
row] via its normal output port. The two-BD forward sink consumes one such
row per queue repeat. This module only binds that transport; it does not
select a graph lowering.
"""
from max_pool_stripe_transport import backward_shim_waves, forward_sheet_egress, stripe_waves


RING_VISITS = 4*256
from program_catalogue import STREAM_ABI
COEFFICIENT_REGION = STREAM_ABI['completion']['region_bytes']
COEFFICIENT_BANKS_PER_PORT = (1<<32)//COEFFICIENT_REGION


def worker_schedule(workers, limit):
    """Aligned waves over the workers' (slab range, batch range) rectangles.

    Yields (t, j, items): local slab ordinal t, batch sub-group j and, for
    each worker with work, (worker, slab, first batch, count<=limit). Every
    worker sees its slabs in order, and all workers are at the same local
    slab within a wave, so broadcast coefficient banks stay in order.
    """
    if limit < 1:
        raise ValueError('max_pool stripe group limit must be positive')
    for t in range(max(len(s) for s, _ in workers)):
        subs = max(-(-len(b)//limit) for s, b in workers if t < len(s))
        for j in range(subs):
            items = []
            for w, (s, b) in enumerate(workers):
                first = b.start+j*limit
                if t < len(s) and first < b.stop:
                    items.append((w, s[t], first, min(limit, b.stop-first)))
            yield t, j, items


def emit_stripe_dma(array, placement, dma, source, output, indices, args, end, *, backward, complete, workers,
                    sheets=None, start=lambda:None, batch=1, coefficients=None):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from dma_program import DmaFrame, DmaLocks, ResidentDmaWave

    sheets = list(sheets) if sheets is not None else [(source, output, indices)]
    if len(sheets) % batch:
        raise ValueError('max_pool stripe sheet count disagrees with batch')
    slabs = len(sheets)//batch
    if not 0 < len(workers) <= len(array.cores):
        raise ValueError('max_pool stripe needs one column per worker')
    covered = sorted((s, b) for ss, bb in workers for s in ss for b in bb)
    if covered != [(s, b) for s in range(slabs) for b in range(batch)]:
        raise ValueError('max_pool stripe workers must own every sheet exactly once')
    if coefficients is not None and any(len(s) != slabs for s, _ in workers):
        raise ValueError('max_pool affine workers must step through every coefficient bank')
    sheet = lambda slab, item: sheets[slab*batch+item]

    core, memory = placement.core.stage('max_pool_stripe'), placement.memory.stage('max_pool_stripe')
    source_bytes = source.width*source.pixel_bytes
    index_bytes = indices.width*indices.pixel_bytes
    result_bytes = output.width*output.pixel_bytes+(0 if backward else index_bytes)
    a, b, c = args
    resident = ResidentDmaWave(dma)
    columns = tuple((array.cores[w][0], array.memory[w], array.shims[w]) for w in range(len(workers)))

    def launch(per_worker):
        specs, terminal = [], []
        for w, reads, writes, repeat in per_worker:
            shim = columns[w][2]
            specs += [(shim,D.MM2S,i,(f,),repeat,False) for i,f in enumerate(reads)]
            terminal.append(len(specs))
            specs.append((shim,D.S2MM,0,writes,repeat,True))
        resident.launch(specs,tuple(terminal))

    def frame(binding, layout, name, count, lock_in, lock_out, units=1, packet=None):
        return DmaFrame(binding.arena,count,layout.frame(name).slot_offset(0),packet,
                        DmaLocks(lock_in,lock_out,units,units))

    # The shared image starts with two ingress credits, but this engine has
    # one slot. Restore one credit only after the previous stage drained.
    read_legs = []
    for w, (cb, mb, _) in enumerate(columns):
        ie, iff, jfree, jready, _, _, _ = cb.locks
        ml = mb.locks
        npu_write32(address=lock_value_address(w,1,0),value=INPUT_PARTS)
        npu_write32(address=lock_value_address(w,2,0),value=1)
        npu_write32(address=lock_value_address(w,1,2),value=1)
        npu_write32(address=lock_value_address(w,2,4),value=1)
        if backward:
            npu_write32(address=lock_value_address(w,1,10),value=INPUT_PARTS)
            npu_write32(address=lock_value_address(w,2,2),value=1)
        legs = [dma.configure_ring(mb.tile,D.S2MM,4,[
            frame(mb,memory,'in',source_bytes,ml[0],ml[1],INPUT_PARTS)])]
        mem_tx = [frame(mb,memory,'in',source_bytes,ml[1],ml[0],INPUT_PARTS,(0,PACKET_ROWS[0]))]
        core_rx = [frame(cb,core,'in',source_bytes,ie,iff)]
        if backward:
            legs.append(dma.configure_ring(mb.tile,D.S2MM,5,[
                frame(mb,memory,'indices',index_bytes,ml[10],ml[11],INPUT_PARTS)]))
            mem_tx.append(frame(mb,memory,'indices',index_bytes,ml[11],ml[10],INPUT_PARTS,(0,PACKET_ROWS[0])))
            core_rx.append(frame(cb,core,'indices',index_bytes,jfree,jready))
        legs += [dma.configure_ring(mb.tile,D.MM2S,0,mem_tx), dma.configure_ring(cb.tile,D.S2MM,0,core_rx)]
        read_legs.append(legs)
    all_read_legs = [leg for legs in read_legs for leg in legs]

    coefficient_legs = []
    coefficient_wave = ResidentDmaWave(dma) if coefficients is not None else None
    if coefficients is not None:
        # One object route from memory tile (0,1) broadcasts every bank to all
        # 32 cores. Columns 1.. use only S2MM 4 and MM2S 0 for ingress.
        mb0, shim0 = array.memory[0], array.shims[0]
        ml0 = mb0.locks
        coeff, coefficient_bytes, banks, slabs_per_bank = coefficients
        dma.begin_object_route('max pool stripe coefficients')
        npu_write32(address=lock_value_address(0,1,10),value=INPUT_PARTS)
        coefficient_legs = [
            dma.configure_ring(mb0.tile,D.S2MM,5,[frame(mb0,memory,'indices',coefficient_bytes,ml0[10],ml0[11],INPUT_PARTS)]),
            dma.configure_ring(mb0.tile,D.MM2S,2,[frame(mb0,memory,'indices',coefficient_bytes,ml0[11],ml0[10],INPUT_PARTS)]),
        ]
        for column, cores in enumerate(array.cores):
            for row, binding in enumerate(cores):
                free, ready = binding.locks[2:4]
                npu_write32(address=lock_value_address(column,row+2,2),value=1)
                coefficient_legs.append(dma.configure_ring(binding.tile,D.S2MM,1,[
                    frame(binding,core,'indices',coefficient_bytes,free,ready)]))
        for leg in coefficient_legs:
            dma.queue_ring(leg,banks)  # Entire dispatch fits the standing queue; no intermediate retirement.

    def feed_coefficients(t, j):
        # Affine workers own whole slab ranges, so the local slab is global.
        if coefficients is None or j or t % slabs_per_bank:
            return
        bank = t // slabs_per_bank
        incoming = DmaFrame(coeff,coefficient_bytes,0)
        # Argument 3 is the first bank of I32 relocation regions; subsequent
        # banks use otherwise-unused logical ports of this stream.
        group,region = divmod(bank,COEFFICIENT_BANKS_PER_PORT)
        def patch(port, offset):
            if port!=3 or offset:
                raise ValueError('unexpected max_pool coefficient relocation')
            return (STREAM_ABI['arguments']+group-1 if group else port, region*COEFFICIENT_REGION)
        # This token only permits patching the shim descriptor. RX1 rings
        # stay live until the all-worker tail markers.
        coefficient_wave.launch(((array.shims[0],D.MM2S,1,(incoming,),0,True),),(0,),remap=patch if bank else None)

    def finish_forward(*legs):
        if coefficient_wave is not None:
            coefficient_wave.finish()
        complete((*legs,*coefficient_legs))
        if coefficient_wave is not None:
            dma.end_object_route('max pool stripe coefficients')

    sheet_bytes = result_bytes*output.height
    out_frame = memory.frame('out')
    # StageStorage bounds this arena against every co-selected engine. The
    # pool uses the existing completion/egress pair 2/3, never extra locks.
    slab_rows = min(1023,out_frame.frame.frame_bytes//result_bytes)
    if slab_rows<1:
        raise ValueError('max_pool output row exceeds its memtile staging slot')

    def output_legs(staged):
        """Per worker: core egress ring plus, when staged, the memtile sheet pair."""
        legs = []
        for cb, mb, _ in columns:
            _, _, _, _, oe, of, _ = cb.locks
            ml = mb.locks
            core_out = dma.configure_ring(cb.tile,D.MM2S,0,[frame(cb,core,'out',result_bytes,of,oe)])
            if not staged:
                legs.append((core_out,))
                continue
            base = out_frame.slot_offset(0)
            parts = (output.width*output.pixel_bytes, index_bytes)
            mem_in = dma.configure_ring(mb.tile,D.S2MM,0,[
                DmaFrame(mb.arena,sheet_bytes,base,locks=DmaLocks(ml[2],ml[3],1,2))])
            mem_out = dma.configure_ring(mb.tile,D.MM2S,1,[
                DmaFrame(mb.arena,n*output.height,base+offset,locks=DmaLocks(ml[3],ml[2],1,last),
                         dimensions=((output.height,result_bytes),(output.width,n//output.width),(n//output.width,1)))
                for n,offset,last in ((parts[0],0,0),(parts[1],parts[0],1))])
            legs.append((core_out,mem_in,mem_out))
        return legs

    staged = not backward and output.height<=slab_rows and 0<end(output.height-1)<=1023
    if staged:
        out_legs = output_legs(True)
        read_end=max(0,end(output.height-1))
        if not read_end:
            raise ValueError('all-empty max_pool stripe needs the sweep')
        # Bound batch replay by shim iterations, ring visits, and word stride.
        max_group=min(64, RING_VISITS//max(read_end,output.height))
        strides=(source.batch_pitch,output.batch_pitch,indices.batch_pitch)
        if max(strides)>1<<22:
            max_group=1
        if not max_group:
            raise ValueError('max_pool stripe sheet exceeds the DMA ring visit limit')
        start()
        counts=[[0,0,0] for _ in workers]  # reads, rows, sheets
        for t, j, items in worker_schedule(workers, max_group):
            feed_coefficients(t, j)
            waves=[]
            for w, slab, first, count in items:
                source_rect, output_rect, index_rect = sheet(slab, first)
                incoming=source_rect.repeated_sheet(a,count,strides[0],read_end)
                writes, repeat=forward_sheet_egress(output_rect,index_rect,c,b,output.height,0,count,strides[1:])
                core_out, mem_in, mem_out = out_legs[w]
                for leg in read_legs[w]: dma.queue_ring(leg,count*read_end)
                dma.queue_ring(core_out,count*output.height)
                for leg in (mem_in,mem_out): dma.queue_ring(leg,count)
                waves.append((w,(incoming,),writes,repeat))
            launch(waves)
            for w, _, _, count in items:
                n=counts[w]
                n[0]+=count*read_end; n[1]+=count*output.height; n[2]+=count
                core_out, mem_in, mem_out = out_legs[w]
                for leg in read_legs[w]: dma.ring_progress(leg,n[0])
                dma.ring_progress(core_out,n[1])
                for leg in (mem_in,mem_out): dma.ring_progress(leg,n[2])
        resident.finish()
        finish_forward(*all_read_legs,*(leg for legs in out_legs for leg in legs))
        return

    def sheet_rounds(make_waves):
        """Lock-step rounds: each worker's next wave of the same aligned sheet.

        `make_waves(source, output, indices)` yields per-sheet wave records.
        Workers at one schedule position run the same geometry, so their
        wave sequences have equal length; a shorter worker simply idles.
        """
        for t, j, items in worker_schedule(workers, 1):
            yield t, j, items, [list(make_waves(*sheet(slab, first))) for _, slab, first, _ in items]

    if not backward:
        # Oversized sheets use the same V-sheet/I-sheet encoding. Retain
        # the worker stripe across sub-sheets; only the affine drains change.
        base=out_frame.slot_offset(0)
        out_legs=output_legs(False)
        parts=(output.width*output.pixel_bytes,index_bytes)
        counts=[[0,0] for _ in workers]
        start()
        def forward_waves(sr, wr, ix):
            for wave in stripe_waves(sr.height,wr.height,end,target_limit=slab_rows,drain_unused=False):
                if not wave.target_count:
                    raise ValueError('max_pool stripe ingress exceeds the ring before its first output; needs tap sweep')
                yield wave, sr, wr, ix
        for t, j, items, per_item in sheet_rounds(forward_waves):
            feed_coefficients(t, j)
            for k in range(max(map(len, per_item))):
                tasks, sinks = [], []
                for (w, _, _, _), waves in zip(items, per_item):
                    if k >= len(waves):
                        continue
                    wave, sr, wr, ix = waves[k]
                    _, mb, shim = columns[w]
                    ml = mb.locks
                    rows=wave.target_count
                    fill=dma.configure(mb.tile,D.S2MM,0,[
                        DmaFrame(mb.arena,rows*result_bytes,base,locks=DmaLocks(ml[2],ml[3],1,2))])
                    drain=dma.configure(mb.tile,D.MM2S,1,[
                        DmaFrame(mb.arena,rows*n,base+offset,locks=DmaLocks(ml[3],ml[2],1,last),
                            dimensions=((rows,result_bytes),(wr.width,n//wr.width),(n//wr.width,1)))
                        for n,offset,last in ((parts[0],0,0),(parts[1],parts[0],1))])
                    frames,_=forward_sheet_egress(wr,ix,c,b,rows,wave.target_first,1,(0,0))
                    sink=dma.configure(shim,D.S2MM,0,frames,issue_token=True)
                    reads=[]
                    if wave.source_count:
                        reads.append(dma.configure(shim,D.MM2S,0,[sr.frame(a,wave.source_first,wave.source_count)]))
                        for leg in read_legs[w]: dma.queue_ring(leg,wave.source_count)
                    dma.queue_ring(out_legs[w][0],rows)
                    tasks += [fill,drain,sink,*reads]
                    sinks.append(sink)
                    counts[w][0]+=wave.source_count
                    counts[w][1]+=rows
                dma.start(*tasks)
                dma.retire_drained(tasks,sinks)
                for (w, _, _, _), waves in zip(items, per_item):
                    if k < len(waves):
                        for leg in read_legs[w]: dma.ring_progress(leg,counts[w][0])
                        dma.ring_progress(out_legs[w][0],counts[w][1])
        finish_forward(*all_read_legs,*(leg for legs in out_legs for leg in legs))
        return

    write_legs = []
    for cb, mb, _ in columns:
        _, _, _, _, oe, of, _ = cb.locks
        ml = mb.locks
        write_legs.append([dma.configure_ring(tile.tile,direction,channel,[frame(tile,layout,'out',result_bytes,acq,rel)])
                           for tile,layout,direction,channel,acq,rel in (
                               (cb,core,D.MM2S,0,of,oe), (mb,memory,D.S2MM,0,ml[2],ml[3]),
                               (mb,memory,D.MM2S,1,ml[3],ml[2]))])
    all_write_legs = [leg for legs in write_legs for leg in legs]

    counts = [[0,0] for _ in workers]
    read_end=max(0,end(output.height-1))
    if read_end and max(read_end,output.height)<=1023:
        strides=(source.row_stride*(source.height+2),output.row_stride*(output.height+2),
                 indices.row_stride*(indices.height+2))
        max_group=min(64,RING_VISITS//max(read_end,output.height)) if max(strides)<=1<<22 else 1
        start()
        for _, _, items in worker_schedule(workers, max_group):
            waves=[]
            for w, slab, first, count in items:
                sr, wr, ix = sheet(slab, first)
                input_frames=(sr.repeated_sheet(a,count,strides[0],read_end),ix.repeated_sheet(b,count,strides[2],read_end))
                for leg in read_legs[w]: dma.queue_ring(leg,count*read_end)
                for leg in write_legs[w]: dma.queue_ring(leg,count*output.height)
                waves.append((w,input_frames,(wr.repeated_sheet(c,count,strides[1],output.height),),count-1))
            launch(waves)
            for w, _, _, count in items:
                counts[w][0]+=count*read_end
                counts[w][1]+=count*output.height
                for leg in read_legs[w]: dma.ring_progress(leg,counts[w][0])
                for leg in write_legs[w]: dma.ring_progress(leg,counts[w][1])
        resident.finish()
        complete((*all_read_legs,*all_write_legs))
        return

    def backward_waves(sr, wr, ix):
        yield from backward_shim_waves(sr,ix,wr,a,b,c,end,drain_unused=False)
    start()
    for _, _, items, per_item in sheet_rounds(backward_waves):
        for k in range(max(map(len, per_item))):
            tasks, sinks = [], []
            for (w, _, _, _), waves in zip(items, per_item):
                if k >= len(waves):
                    continue
                wave, reads, target = waves[k]
                # A standalone ingress wave has no proof that all upstream
                # credits are retired (shim MM2S completion alone is
                # insufficient). Selection must send such a geometry to the
                # tap-sweep worker instead.
                if not target:
                    raise ValueError('max_pool stripe requires a terminal output for every ingress wave')
                assert max(wave.source_count,wave.target_count)<=RING_VISITS
                shim = columns[w][2]
                shim_reads = [dma.configure(shim,D.MM2S,i,[f]) for i,f in enumerate(reads)]
                sink = dma.configure(shim,D.S2MM,0,(target,),repeat_count=0,issue_token=True)
                if reads:
                    for leg in read_legs[w]: dma.queue_ring(leg,wave.source_count)
                for leg in write_legs[w]: dma.queue_ring(leg,wave.target_count)
                tasks += [sink,*shim_reads]
                sinks.append(sink)
                counts[w][0]+=wave.source_count
                counts[w][1]+=wave.target_count
            dma.start(*tasks)
            dma.retire_drained(tasks,sinks)
            for (w, _, _, _), waves in zip(items, per_item):
                if k < len(waves):
                    for leg in read_legs[w]: dma.ring_progress(leg,counts[w][0])
                    for leg in write_legs[w]: dma.ring_progress(leg,counts[w][1])
    complete((*all_read_legs,*all_write_legs))
