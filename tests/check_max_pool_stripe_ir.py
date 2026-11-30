"""Pinned-IRON host check of the max-pool stripe emitter; no image build."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import AIEDevice, device
from aie.dialects.aiex import runtime_sequence

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from dma_program import ProgramDma
from max_pool_stripe import StripeStream, max_pool_stripe_engine, stripe_workers
from max_pool_stripe_dma import worker_schedule
from program_catalogue import ProgramRequest, MaxPoolStripeRequest
from program_streams import create_program_stream
from shared_program import ImageEngine, MemoryKind, PreparedEngine, ProgramMemoryConflict, emit_program, place_program
from window_stage import window_storage


def check_composed_placement(stripe):
    # Use production window epilogue storage but no external kernels: this
    # check exercises allocation, common routing and lock declarations only.
    core, memory, persistent = window_storage(epi_ingress=True)
    window = ImageEngine('window','placement-check',core,memory,persistent,40,1,
                         lambda: PreparedEngine((),lambda *_:lambda:None))
    placement = place_program((stripe,window))
    if isinstance(placement,ProgramMemoryConflict):
        standalone=place_program((window,))
        assert placement==standalone and placement.memory is MemoryKind.TILE
        print(f'live window/stripe rejected: {placement.overflow.required_bytes} > {placement.overflow.capacity_bytes} B')
        # Keep the live capacity rejection. Also exercise both lock leases in
        # a composition that fits, using the single-A-slot epilogue layout.
        reduced=replace(memory,frames=tuple(f for f in memory.frames if f.name!='epi_a_extra'))
        placement=place_program((stripe,replace(window,memory=reduced)))
    assert placement.memory.required_bytes<=524288
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def compose():
            program=emit_program(placement)
            locks=program.array.memory[0].locks
            ids=[int(lock.owner.attributes['lockID'].value) for lock in locks]
            assert len(ids)==len(set(ids))==16 and ids[2:4]==[2,3] and ids[12:]==[12,13,14,15]
        assert ctx.module.operation.verify()
    print('combined memory tile bytes:',placement.memory.arena_bytes)


def check():
    engine=max_pool_stripe_engine()
    check_composed_placement(engine)
    fields=(8,32,96,96,48,48,2,2,2,2,0,0,1,1,8,
            128,12544,128,0,512,25600,512,0,128,6400,128,0,64)
    placement=place_program((engine,))
    request=ProgramRequest((MaxPoolStripeRequest(),))
    from max_pool_stripe_dma import RING_VISITS
    capacity=(1,64*RING_VISITS,8,8,4,4,2,2,2,2,0,0,1,1,8,
              128,1280,128,12800,512,3072,512,18432,128,768,128,4608,64)
    assert StripeStream('x'.join(map(str,capacity))).coefficient_banks==RING_VISITS
    try:
        StripeStream('x'.join(map(str,(capacity[0],capacity[1]+1,*capacity[2:]))))
    except ValueError as error:
        assert 'standing DMA queue capacity' in str(error)
    else:
        raise AssertionError('coefficient stage crossed the standing queue capacity')

    class AffineDma(ProgramDma):
        def __init__(self, banks):
            super().__init__()
            self.banks=banks
            self.coefficient_receivers={}
            self.syncs=[]

        def queue_ring(self, ring, passes):
            channel=ring.lease.channel
            if channel.row>=2 and channel.index==1:
                key=(channel.column,channel.row)
                self.coefficient_receivers[key]=(ring,passes)
            super().queue_ring(ring,passes)

        def ring_progress(self, ring, passes):
            assert all(ring is not receiver for receiver,_ in self.coefficient_receivers.values())
            super().ring_progress(ring,passes)

        def sync_shim_token(self, task):
            self.syncs.append(task.lease.channel.direction.name)
            super().sync_shim_token(task)

        def retire_drained(self, tasks, drains):
            assert self.syncs[-1]=='S2MM' and len(drains)==8
            assert len(self.coefficient_receivers)==32
            assert all(ring in tasks and passes==self.banks for ring,passes in self.coefficient_receivers.values())
            super().retire_drained(tasks,drains)

    # One C32 bank and a partial second 128-channel bank. The latter
    # must retain the first record across two slabs, not refetch per sheet.
    # Affine workers split the batch: B8 runs on 8 columns, B2 on 2, and
    # each bank is fed once before the wave that first needs it.
    for geometry,banks,expected_syncs in (
        (fields,1,['MM2S']+['S2MM']*8*4),
        ((2,192,16,16,8,8,2,2,2,2,0,0,1,1,8,
          256,4608,256,100000,1024,10240,1024,65536,256,2560,256,65536,128),
         2,['MM2S','S2MM','S2MM','S2MM','S2MM','MM2S','S2MM','S2MM'])):
        affine=StripeStream('x'.join(map(str,geometry)))
        assert affine.coefficient_banks==banks
        affine_stream=create_program_stream(request,'max_pool_stripe',{'stripe':affine.stripe})
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def affine_design():
                program=emit_program(placement)
                @runtime_sequence(*affine_stream.argument_types)
                def sequence(*args):
                    audit=AffineDma(banks)
                    affine_stream.emit(program,audit,*args)
                    assert audit.syncs==expected_syncs, audit.syncs
            assert ctx.module.operation.verify()
            # All core bodies support the worker loop. For this legacy
            # affine route, only row 0 gets a nonzero sheet count.
            assert str(ctx.module).count('func.call @max_pool_stripe_push_affine')==32
    cases = [(name,b,c,h,k,f,r) for name,b,c,h,k,f,r in (
        ('VGG1',8,64,128,2,8,16), ('VGG2',8,128,64,2,16,32),
        ('VGG3',8,256,32,2,32,64), ('VGG4',8,512,16,2,64,128),
        ('VGG5',8,512,8,2,128,128), ('C64/H64 B8',8,64,64,2,16,32),
        ('U-Net1',8,32,96,2,8,16), ('U-Net2',8,64,48,2,16,32),
        ('U-Net C64',8,64,96,2,8,16), ('ResNet64',32,64,32,3,32,64),
        ('ResNet224',8,64,112,3,8,16), ('Lab02',40,64,64,2,16,32),
        ('Lab04',64,64,64,2,16,32),
    )]
    cases += [('128 stress',b,c,128,2,8,16) for b in (1,8,32) for c in (64,512)
              if (b,c)!=(8,64)]
    for name,batch,channels,h,k,fwd_lanes,bwd_lanes in cases:
        physical=64 if channels<=64 else 128
        def row(w,e):
            return (physical*e,physical*e*(w+2),physical*e,physical*e*(w+2)**2*batch+physical*e)
        hi,lo,ix=row(h,2),row(h//2,2),row(h//2,8)
        for mode in (0,1,4):
            backward=mode==1
            layouts=(lo,ix,hi) if backward else ((0,0,0,0) if mode==4 else hi,ix,lo)
            p=k//2 if k==3 else 0
            geom='x'.join(map(str,(batch,channels,h,h,h//2,h//2,k,k,2,2,p,p,1,1,mode,*sum(layouts,()))))
            lanes=StripeStream(geom).lanes
            assert lanes==(bwd_lanes if backward else fwd_lanes), (name,backward,lanes)
            stream=create_program_stream(request,'max_pool_stripe',{'stripe':geom})
            from aie.dialects.aie import DMAChannelDir
            routed=set()

            class WorkerDma(ProgramDma):
                def configure_ring(self,tile,direction,channel,frames):
                    if tile.row.value>=2:
                        routed.add((tile.col.value,tile.row.value,direction))
                    return super().configure_ring(tile,direction,channel,frames)

            with mlir_mod_ctx() as ctx:
                @device(AIEDevice.npu2)
                def design():
                    program=emit_program(placement)
                    @runtime_sequence(*stream.argument_types)
                    def sequence(*args):
                        stream.emit(program,WorkerDma(),*args)
                assert ctx.module.operation.verify()
                text=str(ctx.module)
            checked=StripeStream(geom)
            grouped=checked.group_lanes()
            if grouped:
                from max_pool_stripe_rows import counted_sheet_runs, grouped_rect
                bds=text.count('aie.dma_bd(')
                visited=set()
                rectangles=tuple(checked.rectangles(grouped))
                slabs=(channels+grouped-1)//grouped
                first=0
                routes=set()
                sync_total=0
                for rows in (4,2,1):
                    groups=(slabs-first)//rows
                    if not groups:
                        continue
                    workers=stripe_workers(groups,batch,False)
                    routes.update((c,r,d) for c in range(len(workers)) for r in range(2,2+rows)
                                  for d in (DMAChannelDir.S2MM,DMAChannelDir.MM2S))
                    for ss,items in workers:
                        column_rects=tuple(tuple(grouped_rect(r,rows) for r in rectangles[(first+rows*s)*batch+i])
                                           for s in ss for i in items)
                        step=min(4,1024//h)
                        sync_total+=(sum(len(tuple(counted_sheet_runs(column_rects[j:j+step])))
                                         for j in range(0,len(column_rects),step)) if backward else len(column_rects))
                        for s in ss:
                            start=first+rows*s
                            for item in items:
                                for port in (1,2):
                                    r=grouped_rect(rectangles[start*batch+item][port],rows)
                                    core_rects=tuple(rectangles[(start+k)*batch+item][port] for k in range(rows))
                                    assert tuple(x.base for x in core_rects)==tuple(r.base+k*core_rects[0].pixel_bytes for k in range(rows))
                                    assert r.pixel_bytes==sum(x.pixel_bytes for x in core_rects)
                                    end=r.base+(r.height-1)*r.row_stride+(r.width-1)*r.pixel_stride+r.pixel_bytes
                                    assert end<=checked.extents[port]
                                for ch in range(start*grouped,min(channels,(start+rows)*grouped)):
                                    assert (item,ch) not in visited
                                    visited.add((item,ch))
                    first+=groups*rows
                assert len(visited)==batch*channels
                assert routed==routes, (name,mode,routed,routes)
                assert text.count('aiex.npu.sync')==sync_total
                print(name, {0:'fwd',1:'bwd',4:'compact-fwd'}[mode], 'workers',len(routes)//2,'lanes',grouped,'BDs',bds)
                continue
            group=min(64,1024//h)
            if max(2*channels*h*h if mode==4 else hi[1]*(h+2),ix[1]*(h//2+2))>1<<22: group=1
            workers=stripe_workers((channels+lanes-1)//lanes,batch,False)
            schedule=[tuple((w,n) for w,_,_,n in items) for _,_,items in worker_schedule(workers,group)]
            waves=len(schedule)
            bds=text.count('aie.dma_bd(')
            awaits=text.count('aiex.dma_await_task(')
            syncs=text.count('aiex.npu.sync')
            templates=1+sum(a!=b for a,b in zip(schedule,schedule[1:]))
            # Every wave fences each participating column's sink once.
            assert (awaits,syncs)==(8,sum(map(len,schedule))), (name,backward,awaits,syncs)
            # Shared rings, each worker's standing rings, and per template
            # one 3-BD shim set per worker (was 111+2*backward+3*templates).
            assert bds==104+len(workers)*(7+2*backward+3*templates), (name,backward,bds,len(workers),templates)
            drains=awaits+syncs
            print(name, {0:'fwd',1:'bwd',4:'compact-fwd'}[mode], f'B={batch} C={channels} H={h}',
                  'lanes',lanes,'waves',waves,'BDs',bds,'drains',drains)


if __name__=='__main__':
    check()
