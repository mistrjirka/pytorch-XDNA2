"""Streaming loss payloads and exact arithmetic, without the backend build."""
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_dense_window_stream import DenseCommands, addresses
from dma_program import ProgramDma, ResidentDmaWave
from float_loss import LOSS_RTP_WORDS
from loss_reduce_stream import (Bf16BlockedRows, Bf16OddPlanar, Bf16RowMean, CompactCast, FEED, LossReduce,
                                 SHIM_STRIDE_HALFWORDS,
                                 QUEUE_ENTRIES, RasterCast, RasterSigmoid, emit_loss_reduce)
from stage_storage import FrameStorage, StageStorage, StorageType as T, plan_stage_storage

_setup,_task,_records=DenseCommands.setUp,DenseCommands.task,DenseCommands.records
del DenseCommands


class TestLossReduce(unittest.TestCase):
    setUp=_setup
    task=_task
    records=_records

    class Port(str):
        # Production binds x, y, target and the seed word as np.uint8
        # runtime_sequence arguments, so replay byte offsets scale by one.
        type=NS(element_type='ui8')

    def probe(self):
        test=self
        class Probe(ProgramDma):
            def configure(self,*args,**kw):
                first=len(test.frame_records)
                task=super().configure(*args,**kw)
                if task.lease.channel.row==0:
                    self.frames[id(task)]=test.frame_records[first:]
                return task

            def replay_shim_chain(self,task,patches,*,repeat_count=None,active_lengths=None,entry=0):
                super().replay_shim_chain(task,patches,repeat_count=repeat_count,active_lengths=active_lengths,entry=entry)
                records=[]
                for (t,arg,bd),patch in zip(self.frames[id(task)],patches,strict=True):
                    if patch is not None:
                        port,off=patch
                        arg,bd=self.resident_sequence_arguments[port],dict(bd,offset=off)
                    if repeat_count is not None and bd['dimensions']:
                        (_, stride), *rest = bd['dimensions']
                        bd=dict(bd,dimensions=[(repeat_count+1,stride),*rest])
                    records.append((t,arg,bd))
                self.frames[id(task)]=records
                test.frame_records.extend(records)
        probe=Probe()
        probe.frames={}
        # The resident wave derives runtime ports from the enclosing
        # runtime_sequence in production; the probe declares them directly.
        probe.resident_sequence_arguments=tuple(map(self.Port,('X','Y','output','seed')))
        return probe

    def emit(self,spec):
        first_event=len(self.events)
        first_free=len(self.aiex.dma_free_task.call_args_list)
        first_await=self.aiex.dma_await_task.call_count
        dims=StageStorage('float_reduce',tuple(FrameStorage(k,(n,),T.BYTE,2)
             for k,n in (('in',4096),('second',1024),('out',1024))),0)
        layout=plan_stage_storage((dims,),persistent_bytes=0)
        self.workers = []
        def select_engine(name,*,active=lambda c,r:True):
            self.workers = [(c,r) for c,cores in enumerate(self.array.cores)
                            for r in range(len(cores)) if active(c,r)]
        program=NS(array=self.array,placement=NS(core=layout,memory=layout),select_engine=select_engine)
        for cores in self.array.cores:
            for core in cores:
                core.parameters[:] = [-99]*LOSS_RTP_WORDS
        dma=self.probe()
        called=[]
        x,y,target,seed=dma.resident_sequence_arguments
        start=len(self.frame_records)
        bf16 = isinstance(spec,(Bf16RowMean,Bf16OddPlanar,Bf16BlockedRows)) and spec.map
        wide=(isinstance(spec,Bf16RowMean) and spec.map and not spec.planar and
              spec.height*spec.width*(1+((spec.height*spec.width)&1))>=SHIM_STRIDE_HALFWORDS)
        receipts=[]
        class ProbeWave(ResidentDmaWave):
            def launch(self,specs,terminal,**kwargs):
                super().launch(specs,terminal,**kwargs)
                for task,(_,_,_,frames,_,_) in zip(self.tasks,specs,strict=True):
                    for f in frames:
                        receipts.append((task.operation,f.data,dict(offset=f.offset,len=f.length,dimensions=f.dimensions)))
        reduction=(isinstance(spec,LossReduce) and spec.reduce_kind in (1,2,5)
                   or isinstance(spec,Bf16RowMean) and not spec.map)
        wave = ProbeWave if bf16 or reduction else ResidentDmaWave
        with patch('dma_program.ResidentDmaWave',wave):
            emit_loss_reduce(program,dma,x,y,target,spec,lambda:called.append((self.workers,[list(c.parameters) for col in self.array.cores for c in col])),
                             seed=seed,partials=seed if reduction else None)
        assert called and not dma.resources._leases
        if wide:
            used=set()
            count=0
            for workers,words in called:
                used.update(workers)
                for params in words:
                    if params[21]:
                        count += params[23]*params[24]*(2 if params[39]&64 else 1)*(params[22]>>8)
            self.assertEqual(count,spec.reduce_values)
            self.assertEqual(len(used),32)
            rows={}
            for task,arg,f in receipts:
                dims=f['dimensions']
                extent=f['len'] if dims is None else 1+sum((count-1)*stride for count,stride in dims)
                self.assertLessEqual(f['offset']+extent,{x:spec.bytes,y:spec.rhs_bytes,target:spec.output_bytes}[arg])
                if arg==target:
                    (repeats,delta),(height,pitch),(width,stride),(size,_)=dims
                    self.assertEqual((size,stride),(4,spec.output_stride*2))
                    for i in range(repeats):
                        for j in range(height):
                            start=f['offset']+i*delta+j*pitch
                            pixel,word=divmod(start,stride)
                            row,panel=divmod(pixel,spec.wp)
                            rows.setdefault((row,word),[]).append((panel,panel+width))
            self.assertEqual(len(rows),spec.batch*spec.height*((spec.channels+1)//2))
            for spans in rows.values():
                end=0
                for first,last in sorted(spans):
                    self.assertEqual(first,end)
                    end=last
                self.assertEqual(end,spec.width)
            return
        self.assertEqual(len(called),2 if reduction else 1)
        if reduction:
            self.frame_records[start:] = [r for r in self.frame_records[start:] if r[0].row!=0 or r[1] not in (x,y)]+receipts
            workers, words=called[0]
            self.assertEqual(len(workers),min(32,sum((spec.parts[0],bool(spec.parts[1])))))
            full,tail=spec.parts
            self.assertEqual(sum(w[23]*w[24]+w[25] for w in words),full*spec.step+tail)
            self.assertEqual(called[1][0],[(0,0)])
            self.assertEqual(called[1][1][0][25],len(workers))
            return
        if bf16:
            self.frame_records[start:] = [r for r in self.frame_records[start:] if r[0].row!=0 or r[1]==seed]+receipts
            ps=[self.array.cores[c][r].parameters for c,r in self.workers]
            full,tail=spec.parts
            self.assertEqual(len(ps),min(32,full+1))
            self.assertEqual(sum(p[23]*p[24]+p[25] for p in ps),full*spec.step+tail)
            self.assertEqual({p[27]+i*p[28] for p in ps for i in range(p[23]+bool(p[25]))},set(range(full+1)))
            for port,limit in ((x,spec.bytes),(y,spec.rhs_bytes),(target,spec.output_bytes)):
                for _,arg,f in receipts:
                    if arg==port:
                        extent=f['len'] if f['dimensions'] is None else 1+sum((n-1)*s for n,s in f['dimensions'])
                        self.assertLessEqual(f['offset']+extent,limit)
            return
        if isinstance(spec,CompactCast) or isinstance(spec,LossReduce) and spec.map:
            counts = []
            for c,cores in enumerate(self.array.cores):
                for r,core in enumerate(cores):
                    p = core.parameters
                    if (c,r) in self.workers:
                        self.assertEqual(p[21:23],[2,spec.mode])
                        counts.append(p[23]*p[24]+p[25])
                    else:
                        self.assertEqual(p,[0]*LOSS_RTP_WORDS)
            self.assertEqual(len(counts),min(32,sum((spec.parts[0],bool(spec.parts[1])))))
            self.assertEqual(sum(counts),spec.reduce_values//spec.channels if isinstance(spec,RasterCast) else spec.reduce_values)
            self.assertEqual(self.aiex.dma_await_task.call_count,first_await)
            return
        if isinstance(spec,RasterSigmoid):
            # A fenced resident sink is this route's terminal drain: the
            # fence consumes the sink token and the wave frees behind it,
            # so no worker-side await belongs to the completion proof.
            self.assertEqual(self.aiex.dma_await_task.call_count,first_await)
            events=self.events[first_event:]
            sink=self.records('output')[-1][0]
            frees=self.aiex.dma_free_task.call_args_list[first_free:]
            freed_at=[i for i,call in enumerate(frees) if sink in call.args]
            self.assertEqual(len(freed_at),1)
            last_fence=len(events)-1-events[::-1].index('npu_sync')
            free_events=[i for i,e in enumerate(events) if e=='dma_free_task']
            self.assertLess(last_fence,free_events[freed_at[0]])
            workers = [core.parameters for cores in self.array.cores for core in cores]
            self.assertEqual(len(self.workers),32)
            self.assertEqual(sum(p[23]*p[24]+p[25] for p in workers),spec.reduce_values)
            return
        else:
            self.assertEqual([t for t,_ in self.records('output')][-1],self.aiex.dma_await_task.call_args.args[0])
        self.assertEqual(self.array.cores[0][0].parameters[21:23],[2 if spec.map else 1,spec.mode])
        self.assertEqual(self.array.cores[0][0].parameters[27:38], [0]*11)
        parity=[0,0]
        if isinstance(spec,Bf16RowMean):
            parity=[spec.height*spec.panels if spec.width%2 and not spec.flat_planar else 0,
                    ((spec.height*spec.width)&1)|(spec.reverse<<1)|(spec.planar<<2)]
        if isinstance(spec,Bf16OddPlanar):parity=[spec.plane,8|(spec.reverse<<1)]
        if isinstance(spec,Bf16BlockedRows):parity=[spec.plane,16|(spec.reverse<<1)]
        self.assertEqual(self.array.cores[0][0].parameters[38:], parity)
        self.assertEqual(self.array.cores[0][1].parameters, [0]*LOSS_RTP_WORDS)

    def test_backward_seed_once_and_strided_output_does_not_touch_halos(self):
        spec=Bf16RowMean(2,3,4,130,64,132,128)
        self.emit(spec)
        self.assertEqual([f['len'] for _,f in self.records('seed')],[4]*8)
        offsets=[f['offset']+i for _,f in self.records('output') for i in addresses(f['dimensions'])]
        self.assertEqual(len(offsets),len(set(offsets)))
        expect=[((b*(spec.height+2)+h)*spec.wp+p)*spec.output_stride*2+i
                for b in range(spec.batch) for h in range(spec.height) for p in range(spec.width) for i in range(8)]
        self.assertEqual(sorted(offsets),expect)

    def test_bf16_backward_planar_drains_without_halves_or_neighbors(self):
        spec=Bf16RowMean(2,3,3,126,64,128,0,1,1)
        self.emit(spec)
        def footprint(records):
            return [d['offset']+i for _,d in records for i in
                    (addresses(d['dimensions']) if d['dimensions'] else range(d['len']))]
        written=footprint(self.records('output'))
        self.assertEqual(written,footprint(self.records('Y')))
        self.assertEqual(sorted(written),list(range(spec.output_bytes)))

    def test_bf16_odd_width_planar_pairs_across_raster_rows(self):
        spec=Bf16RowMean(2,5,4,7,64,9,0,0,1)
        self.emit(spec)
        def footprint(records):
            return [d['offset']+i for _,d in records for i in
                    (addresses(d['dimensions']) if d['dimensions'] else range(d['len']))]
        written=footprint(self.records('output'))
        self.assertEqual(written,footprint(self.records('Y')))
        self.assertEqual(sorted(written),list(range(spec.output_bytes)))
        raster=footprint(self.records('X'))
        expected=[2*(((b*6+y)*9+x)*64)+i for b in range(2) for y in range(4)
                  for x in range(7) for i in range(12)]
        self.assertEqual(raster,expected)

    def test_bf16_odd_area_writes_each_word_once_including_plane_and_batch_edges(self):
        for b,c,h,w in ((2,3,3,3),(1,3,1,1),(2,5,3,171),(1,129,1,3)):
            with self.subTest(b=b,c=c,h=h,w=w):
                a0,y0,z0=(len(self.records(s)) for s in ('X','Y','output'))
                pitch=128 if c>64 else 64
                block=b*(h+2)*(w+2)*pitch
                spec=Bf16OddPlanar(b,c,h,w,pitch,w+2,block,1)
                self.emit(spec)
                def footprint(port,first):
                    return [v['offset']+i for _,v in self.records(port)[first:] for i in
                            (addresses(v['dimensions']) if v['dimensions'] else range(v['len']))]
                self.assertEqual(sorted(footprint('Y',y0)),list(range(spec.output_bytes)))
                self.assertEqual(sorted(footprint('output',z0)),list(range(spec.output_bytes)))
                expected=[2*((j//pitch)*block+((i*(h+2)+y)*(w+2)+x)*pitch+(j%pitch&~1))+k
                          for i in range(b) for j in range(c) for y in range(h) for x in range(w) for k in range(4)]
                self.assertEqual(sorted(footprint('X',a0)),sorted(expected))

    def test_blocked_tile_preserves_odd_area_raster_and_source_extent(self):
        spec=Bf16BlockedRows(2,129,3,3,6400,6400,0)
        self.emit(spec)
        raster=[d['offset']+i for _,d in self.records('output') for i in
                (addresses(d['dimensions']) if d['dimensions'] else range(d['len']))]
        self.assertEqual(len(raster),2*2*5*512)
        self.assertEqual(len(raster),len(set(raster)))
        rhs = self.records('Y')
        for _,d in rhs:
            footprint=addresses(d['dimensions']) if d['dimensions'] else range(d['len'])
            self.assertLess(d['offset']+max(footprint),spec.rhs_bytes)
        # Full and short channel blocks have fixed, different RHS layouts.
        # The same geometry on the same shim must reuse the same task.
        by_column = {}
        for i in range(0,len(rhs),4):
            chain=rhs[i:i+4]
            task=chain[0][0]
            self.assertTrue(all(t is task for t,_ in chain))
            key=(task.col,tuple((f['len'],f['dimensions']) for _,f in chain))
            self.assertIs(by_column.setdefault(key,task),task)
        self.assertTrue(all(sum(col==c for col,_ in by_column)==2 for c in {col for col,_ in by_column}))

    def test_bf16_physical_planar_stride_at_twenty_bit_word_limit(self):
        spec=Bf16RowMean(1,3,2048,1024,64,1026,0,0,1)
        self.assertEqual(spec.height*spec.width,1<<21)
        self.assertEqual(spec.feed_count(0,spec.parts[0]),2)
        # Each of the two slots needs one BD per channel. Raster X uses
        # two rectangles; planar RHS and output each use six, below 15.
        n,m=spec.lengths(spec.step)
        self.assertEqual(len(spec.taps('X',0,2,n)),2)
        rhs=spec.taps('Y',0,2,m,True)
        self.assertEqual([bd.offset for bd in rhs],
                         [c*(1<<22)+p*2*spec.step for p in range(2) for c in range(3)])
        self.assertEqual(len(spec.dst_taps('output',0,2,m)),6)

    def test_float_map_never_per_frame_drain(self):
        spec=LossReduce(2_097_152,6)
        self.emit(spec)
        self.assertFalse(self.records('seed'))
        self.assertEqual(len(self.records('output')),8)  # One drain template per column
        self.assertEqual(sum(f['len'] for _,f in self.records('output')),spec.output_bytes)

    def test_long_fp32_and_adam_p_rings_cross_multiple_queue_entries(self):
        self.emit(LossReduce(700003,3,1))
        assert not self.records('Y')
        x=self.records('X')
        self.assertEqual(len(x),4)
        for _,f in x:
            assert 4096<=f['offset']%10240<6144
        self.assertEqual(x[-1][1]['len'],(700003%1024+1)//2*4)
        # Non-map feeds are resident waves: every wave fences each of its
        # shim tasks exactly once before the next template reconfigures.
        self.assertEqual(self.aiex.npu_sync.call_count,len({id(task) for task,_ in x}))

    def test_bf16_raster_addresses_skip_halo_and_pair_with_planar_rows(self):
        spec=Bf16RowMean(3,3,5,126,64,128)
        self.emit(spec)
        def touched(name):
            for _,f in self.records(name):
                yield from (f['offset']+p for p in addresses(f['dimensions']))
        expect_x=[];expect_y=[]
        for b in range(spec.batch):
            for h in range(spec.height):
                expect_x.extend(((b*(spec.height+2)+h)*spec.wp+p)*spec.stride*2+i
                                for p in range(spec.width) for i in range(8))
                expect_y.extend(((b*spec.channels+c)*spec.height*spec.width+h*spec.width)*2+i
                                for c in range(spec.channels) for i in range(spec.width*2))
        assert sorted(touched('X'))==sorted(expect_x)
        assert sorted(touched('Y'))==sorted(expect_y)

    def test_bf16_odd_planar_envelopes_cover_only_requested_lanes(self):
        for height in (3,4):
            recorded=len(self.records('Y'))
            spec=Bf16RowMean(2,5,height,7,64,9)
            self.emit(spec)
            touched=[]
            for _,d in self.records('Y')[recorded:]:
                touched.extend(d['offset']+i for i in (addresses(d['dimensions']) if d['dimensions'] else range(d['len'])))
            expect=[]
            plane=height*7
            for b in range(2):
                for y in range(height):
                    for c in (range(5) if plane%2==0 else (0,2,4,1,3)):
                        off=((b*5+c)*plane+y*7)*2
                        expect.extend(range(off&~3,(off&~3)+16))
            self.assertEqual(sorted(touched),sorted(expect))
            self.assertLess(max(touched),spec.rhs_bytes)

    def test_bf16_oversized_planar_stride_splits_shim_chains(self):
        # A logical frame needs 15 RHS spans, but hardware must reuse one
        # fixed shim task per column across all spans and rows.
        large=Bf16RowMean(1,15,1025,1025,64,1027,64)
        n,m=large.lengths(large.step)
        self.assertEqual([len(f) for f in (large.taps(None,0,1,n),large.taps(None,0,1,m,True),large.dst_taps(None,0,1,n))], [1,15,1])
        self.emit(large)
        before=len(self.records('Y'))
        # The real oversized map above splits channels. Exercise the
        # reduction's different, order-preserving banked transport on a
        # small tensor by lowering only the stride encoding limit.
        with patch('loss_reduce_stream.SHIM_STRIDE_HALFWORDS',64):
            reduction=Bf16RowMean(1,15,9,9,64,11)
            self.emit(reduction)
        rhs=self.records('Y')[before:]
        self.assertEqual(len({id(task) for task,_ in rhs}),len({task.col for task,_ in rhs}))
        self.assertEqual(len(rhs),reduction.height*reduction.panels*reduction.channels)

    def test_planar_gradient_splits_sink_when_paired_destinations_exhaust_bank(self):
        spec=Bf16RowMean(1,8,4,14,64,16,0,0,1)
        with patch('loss_reduce_stream.SHIM_STRIDE_HALFWORDS',16):
            self.emit(spec)
        result=self.records('output')
        self.assertEqual(len({id(task) for task,_ in result}),1)
        self.assertEqual(sum(d['len'] for _,d in result),spec.output_bytes)
        self.assertEqual(sorted((d['offset'],d['len']) for _,d in result),
                         [(28*i,28) for i in range(32)])

    def test_bf16_reduction_reserves_scalar_shim_descriptor(self):
        spec=Bf16RowMean(8,3,6,98,64,100)
        self.emit(spec)
        self.assertEqual(sum(f['len'] for _,f in self.records('X')),spec.batch*spec.height*spec.width*8)
        self.assertEqual(sum(f['len'] for _,f in self.records('Y')),spec.rhs_bytes)
        self.assertEqual(len({t.col for t,_ in self.records('Y')}),8)

    def test_vgg_compact_relu_bandwidth_formula(self):
        for n in (8*4096,32*4096):
            before=(len(self.records('X')),len(self.records('output')))
            self.emit(LossReduce(n,16))
            self.assertFalse(self.records('Y'))
            for arg,start in zip(('X','output'),before):
                frames=[d for _,d in self.records(arg)[start:]]
                self.assertEqual(sorted((d['offset'],d['len']) for d in frames),
                                 [(c*n//4,n//4) for c in range(8)])

    def test_float_unary_payload_does_not_feed_rhs(self):
        spec=LossReduce(393216,12)
        self.emit(spec)
        self.assertFalse(self.records('Y'))
        self.assertEqual(sum(f['len'] for _,f in self.records('X')),spec.bytes)
        self.assertEqual(sum(f['len'] for _,f in self.records('output')),spec.output_bytes)

    def test_float_mse_descriptor_growth_is_queue_limited(self):
        spec=LossReduce(900001,2)
        self.emit(spec)
        x,y=self.records('X'),self.records('Y')
        assert len(x)==len(y) and {t.col for t,_ in x}==set(range(8))
        assert sum(f['len'] for _,f in x)==spec.bytes
        assert sum(f['len'] for _,f in y)==spec.bytes

    def test_compact_cast_uses_all_workers_and_covers_partial_last_frame(self):
        for count in (786432, 64*CompactCast.step-1, 32*CompactCast.step):
            with self.subTest(count=count):
                self.emit(CompactCast(count,True))
                self.assertEqual(len(self.workers),32)

    def test_raster_cast_all_workers_and_resident_chain(self):
        spec = RasterCast(67*3*3*8,True,67,3,3,8,64,128)
        self.emit(spec)
        self.assertEqual(len(self.workers),32)
        for port in ('X','output'):
            tasks = {id(task) for task,_ in self.records(port)}
            self.assertEqual(len(tasks),8)  # exactly one shim chain per column
        self.assertGreater(self.aiex.npu_address_patch.call_count,0)

    def test_seeded_float_backward_delivers_seed_to_every_active_row(self):
        for count in (786432,1048576,378,379):
            before={name:len(self.records(name)) for name in ('X','Y','output','seed')}
            first=len(self.frame_records)
            self.emit(LossReduce(count,7))
            for port in ('X','Y','output'):
                frames=[bd for _,bd in self.records(port)[before[port]:]]
                self.assertEqual(sum(bd['len'] for bd in frames),count*4)
                offset=0
                for bd in sorted(frames,key=lambda f:f['offset']):
                    self.assertEqual(bd['offset'],offset)
                    offset+=bd['len']
            seeds=self.records('seed')[before['seed']:]
            self.assertTrue(all(bd['len']==4 for _,bd in seeds))
            self.assertEqual({t.col for t,_ in seeds},{c for c,_ in self.workers})
            self.assertEqual({(t.col,t.row-2) for t,_,bd in self.frame_records[first:]
                              if t.row>=2 and t.dir=='S2MM' and bd['len']==4},set(self.workers))

    def test_raster_sigmoid_resident_waves_fence_patch_and_write_each_word_once(self):
        # The height-4 stripe uses one local ping-pong pass per sample;
        # the shim's six-bit iteration field is the limit in this fixture.
        height,base,pitch=4,4096,130*128
        cap=64
        sample=(height+2)*pitch
        fixed=None
        for batch in (128,130):  # two full waves, then the same route with an odd tail of two
            spec=RasterSigmoid(batch,height,base,pitch)
            waves=-(-batch//cap)
            full,tail=divmod(batch,cap)
            before={n:len(self.records(n)) for n in ('X','output')}
            first_sync=self.aiex.npu_sync.call_count
            first_patch=self.aiex.npu_address_patch.call_count
            first_event=len(self.events)
            self.emit(spec)
            x,out=(self.records(n)[before[n]:] for n in ('X','output'))
            events=self.events[first_event:]
            self.assertEqual(len(x),8*waves)
            self.assertEqual(len(out),8*waves)
            self.assertEqual([f['len'] for _,f in out],[height*128]*(8*waves))
            syncs=self.aiex.npu_sync.call_args_list[first_sync:]
            self.assertEqual([(k.kwargs['column'],k.kwargs['direction']) for k in syncs],
                             [(c,d) for _ in range(waves) for c in range(8) for d in (0,1)])
            # The shortened final iteration reuses the same descriptors.
            self.assertEqual(self.aiex.npu_address_patch.call_count-first_patch,16*(waves-1))
            self.assertLess(events.index('npu_sync'),events.index('npu_address_patch'))
            # Every word once at the patched addresses; halo rows (two per
            # sample) and halo columns (two per row) stay untouched.
            expect=[base+((a*(height+2)+b)*pitch+c*128+d)
                    for a in range(batch) for b in range(height) for c in range(128) for d in range(8)]
            self.assertEqual(len(expect),batch*height*1024)
            for port in (x,out):
                touched=[f['offset']+i for _,f in port for i in addresses(f['dimensions'])]
                self.assertEqual(sorted(touched),expect)
            # The destination BO is tight: the last written byte ends it.
            self.assertEqual(max(expect)+1,spec.bytes)
            # Extent = fixed preamble + waves of cap sample windows (plus
            # the tail wave's own windows); the preamble is route-fixed.
            route_fixed=spec.bytes-batch*sample
            if fixed is None:
                fixed=route_fixed
                self.assertEqual(tail,0)
                self.assertEqual(spec.bytes,fixed+waves*(cap*sample))
            else:
                self.assertEqual(route_fixed,fixed)
        self.assertEqual(fixed,base+(height-1)*pitch+127*128+8-sample)


def test_exact_arithmetic_witnesses(tmp_path):
    root=Path(__file__).resolve().parents[1]
    source=tmp_path/'bits.cpp'
    source.write_text(r'''
#include "loss_reduce_bits.h"
#include <cassert>
#include <vector>
int main() {
  using namespace loss_reduce_bits;
  using float_loss_bits::bits;
  uint32_t state[lanes]; begin(state);
  uint16_t tiny[259]; for(auto& x:tiny) x=uint16_t(bits(0x1p-66f)>>16);
  update(tiny,nullptr,state,256,norm); update(tiny+256,nullptr,state,3,norm);
  finish(state,norm,259); assert(state[0]==bits(259.f*0x1p-132f));
  begin(state); uint16_t singleton=uint16_t(bits(-0x1p66f)>>16);
  update(&singleton,nullptr,state,1,norm_singleton); finish(state,norm_singleton,1);
  assert(state[0]==bits(0x1p66f));
  singleton=uint16_t(bits(-0x1p-100f)>>16);
  update(&singleton,nullptr,state,1,norm_singleton); assert(state[0]==bits(0x1p-100f));
  begin(state); uint16_t x[]={0x3f80,0x7fc0,0x4000,0x7fc0}, y[]={0x4000,0x4080};
  update_rows(x,y,state,2,1); finish(state,bf16_mean,2); assert(state[0]==0x4020);
  // Cross two carry levels and compare the original left-to-right fold.
  for(auto count:{1u,255u,256u,257u,65535u,65536u,65537u,70409u}) {
    begin(state); std::vector<uint32_t> level;
    for(unsigned i=0;i<count;++i) {
      const auto x=(i%17==0)?bits(65536.f):bits(float(i%13)/1024);
      level.push_back(x); norm_push(state,0,x);
    }
    while(level.size()>1) {
      std::vector<uint32_t> next;
      for(size_t i=0;i<level.size();i+=256) {
        uint32_t partial=0;
        for(size_t j=i;j<i+256 && j<level.size();++j)
          partial=gradient_norm_bits::add_positive(partial,level[j]);
        next.push_back(partial);
      }
      level=std::move(next);
    }
    assert(norm_finish(state)==level[0]);
  }
  uint32_t a[]={bits(1.f),bits(2.f)},b[]={bits(2.f),bits(4.f)};
  begin(state);update(a,b,state,2,fp32_mean);finish(state,fp32_mean,2);assert(state[0]==bits(2.5f));
  const uint32_t partials[] = {bits(16777216.f),bits(1.f),bits(1.f)};
  assert(combine_partials(partials,3,fp32_sum,3)==bits(16777216.f));
  const uint32_t small_first[] = {bits(1.f),bits(1.f),bits(16777216.f)};
  assert(combine_partials(small_first,3,fp32_sum,3)==bits(16777218.f));
  const uint32_t mean_partials[] = {bits(1.f),bits(4.f)};
  assert(combine_partials(mean_partials,2,fp32_mean,2)==bits(2.5f));
  assert(combine_partials(mean_partials,2,bf16_mean,2)==(bits(2.5f)>>16));
}
''')
    binary=source.with_suffix('')
    subprocess.run(['c++','-std=c++17','-O1','-I'+str(root/'xdna_train/_designs'),str(source),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)


def test_blocked_bf16_mse_matches_torch_cpu(tmp_path):
    import ctypes
    import torch

    design=Path(__file__).resolve().parents[1]/'xdna_train/_designs'
    library=tmp_path/'blocked.so'
    subprocess.run(['c++','-std=c++17','-O1','-shared','-fPIC',
                    str(design/'float_loss_kernel.cc'),'-o',str(library)],check=True)
    kernel=ctypes.CDLL(str(library))
    ptr,u32=ctypes.c_void_p,ctypes.c_uint32
    for name,signature in (
        ('loss_reduce_begin',[ptr]), ('loss_reduce_finish',[ptr,u32,u32]),
        ('loss_reduce_blocked',[ptr]*4+[u32]*4), ('loss_map_frame',[ptr]*4+[u32]*5),
    ):
        entry=getattr(kernel,name)
        entry.argtypes=signature
        entry.restype=None

    def offsets(tap):
        return [tap.offset+i for i in (addresses(tap.dimensions) if tap.dimensions else range(tap.length))]

    for c,h,w in ((512,3,4),(259,3,3)):
        b,area=2,h*w
        pitch=b*(h+2)*(w+2)*128
        count=b*c*area
        for reverse in (0,1):
            spec=Bf16BlockedRows(b,c,h,w,pitch,pitch,reverse)
            grid=torch.arange(count).reshape(b,c,h,w)
            x=((grid*41%127-63)/32).bfloat16()
            y=((grid*29%61-30)/16).bfloat16()
            # CPU does not expose an end-to-end BF16 mse_loss on every
            # build. Express its BF16 rounding points in torch operations.
            diff=y-x if reverse else x-y
            square=(diff*diff).float()
            # Preserve the device's left-to-right FP32 N,H,W,C fold rather
            # than relying on the CPU reduction tree.
            total=torch.zeros((),dtype=torch.float32)
            for term in square.permute(0,2,3,1).flatten():
                total.add_(term)
            expected_loss=(total/count).bfloat16()
            seed=torch.tensor(-0.75,dtype=torch.bfloat16)
            expected_grad=(diff*torch.tensor(2/count,dtype=torch.bfloat16))*seed

            raster=torch.full((spec.bytes//2,),0x7f80,dtype=torch.int16)
            result=torch.full_like(raster,0x7f80)
            ix=[(ch//128)*pitch+128*((n*(h+2)+p//w)*(w+2)+p%w)+ch%128
                for n in range(b) for ch in range(c) for p in range(area)]
            raster[ix]=x.view(torch.int16).flatten()
            planar=torch.full((spec.rhs_bytes//2,),0x7f80,dtype=torch.int16)
            planar[:count]=y.view(torch.int16).flatten()
            rb,pb=raster.view(torch.uint8),planar.view(torch.uint8)
            result_bytes=result.view(torch.uint8)
            state=torch.zeros(4096,dtype=torch.uint8)
            deferred=torch.zeros(c,dtype=torch.int16)
            saved=torch.zeros(1538,dtype=torch.int16)
            saved[1536]=seed.view(torch.int16)
            kernel.loss_reduce_begin(state.data_ptr())
            flags=16|reverse*2
            for ordinal in range(spec.parts[0]+1):
                lhs=rb[[i for tap in spec.taps(None,ordinal,1,0) for i in offsets(tap)]]
                rhs=pb[[i for tap in spec.taps(None,ordinal,1,0,True) for i in offsets(tap)]]
                out=torch.full((512,),255,dtype=torch.uint8)
                kernel.loss_reduce_blocked(lhs.data_ptr(),rhs.data_ptr(),state.data_ptr(),deferred.data_ptr(),
                                           c,ordinal,area,flags)
                kernel.loss_map_frame(lhs.data_ptr(),rhs.data_ptr(),out.data_ptr(),saved.data_ptr(),
                                      2,spec.mode,count,ordinal,area,flags)
                result_bytes[[i for tap in spec.dst_taps(None,ordinal,1,0) for i in offsets(tap)]]=out
            assert state.view(torch.int32)[0].item()==total.view(torch.int32).item()
            kernel.loss_reduce_finish(state.data_ptr(),5,count)
            assert state.view(torch.int16)[0].item()==expected_loss.view(torch.int16).item()
            assert torch.equal(result[ix],expected_grad.view(torch.int16).flatten())


def test_streamed_float_elementwise_matches_legacy_words(tmp_path):
    root=Path(__file__).resolve().parents[1]
    source=tmp_path/'maps.cpp'
    source.write_text(r'''
#include "float_loss_frame.h"
#include "loss_reduce_bits.h"
#include <cassert>
#include <initializer_list>
extern "C" void loss_reduce_step(const uint8_t*,const uint8_t*,uint8_t*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
extern "C" void loss_reduce_blocked(const uint8_t*,const uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t,uint32_t,uint32_t);
extern "C" void loss_map_frame(const uint8_t*,const uint8_t*,uint8_t*,const uint8_t*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
int main() {
  using namespace float_loss_frame;
  constexpr uint32_t n=9;
  uint32_t old[input_words]={}, ref[output_words]={}, got[n]={};
  const uint32_t bits[n]={0,0x80000000,1,0xff800000,0x7f800000,0x7f81aaaa,0x3f800000,0xbf800000,0x80000001};
  for(uint32_t i=0;i<n;++i){old[64+i]=bits[i];old[192+i]=bits[n-i-1];}
  for(const auto mode:{abs_element,sign_element,sub_element,mul_element}) {
    old[0]=mode;old[1]=n;
    evaluate(old,ref);
    const unsigned code=mode==abs_element?12:mode==sign_element?13:mode==sub_element?15:11;
    const bool unary=code==12 || code==13;
    loss_map_frame(reinterpret_cast<uint8_t*>(old+64),unary?nullptr:reinterpret_cast<uint8_t*>(old+192),
                   reinterpret_cast<uint8_t*>(got),nullptr,n,code,n,0,0,0);
    for(uint32_t i=0;i<n;++i)assert(got[i]==ref[i]);
  }
  alignas(4) uint16_t relu[512],relu_out[512];
  for(unsigned base=0;base<65536;base+=512) {
    for(unsigned i=0;i<512;++i)relu[i]=uint16_t(base+i);
    loss_map_frame(reinterpret_cast<uint8_t*>(relu),nullptr,reinterpret_cast<uint8_t*>(relu_out),nullptr,512,16,512,0,0,0);
    for(unsigned i=0;i<512;++i) {
      const auto v=relu[i];
      const bool nan=(v&0x7fffu)>0x7f80u;
      assert(relu_out[i]==(!nan && v>0x8000u?0:v));
    }
  }
  // A direct planar word can straddle physical channel planes.
  alignas(4) uint16_t word_x[]={0x3f00,0x7f80,0x7f80,0xbf00,0x3f40,0x7f80};
  alignas(4) uint16_t word_y[]={0x3f80,0x3f80,0x3f80,0x7f80}, word_z[4]={};
  alignas(4) uint16_t seed_words[1538]={};seed_words[1536]=0x3f80;
  loss_map_frame(reinterpret_cast<uint8_t*>(word_x),reinterpret_cast<uint8_t*>(word_y),
      reinterpret_cast<uint8_t*>(word_z),reinterpret_cast<uint8_t*>(seed_words),3,9|(3<<8),3,0,1,8);
  for(unsigned i=0;i<3;++i) {
    using namespace float_loss_bits;
    const auto diff=loss_reduce_bits::round_bf(sub(uint32_t(word_x[2*i+(i&1)])<<16,uint32_t(word_y[i])<<16));
    const auto scale=loss_reduce_bits::round_bf(divide_integer(float_loss_bits::bits(2.f),3));
    assert(word_z[i]==fp32_bf16_bits::narrow(multiply(scale,diff)));
  }
  assert(word_z[3]==0);
  // 129 channels, odd area and two batches. Check the deferred pixel
  // against the original unchunked order, including the masked halo.
  {
    constexpr unsigned c=129,area=9;
    uint32_t want=0,got=0;
    alignas(4) uint16_t deferred[c]={},rx[256],py[512],out[256];
    auto lhs=[](unsigned b,unsigned p,unsigned ch){return uint16_t(0x3c00+(b*31+p*23+ch*79)%1024);};
    auto rhs=[](unsigned b,unsigned p,unsigned ch){return uint16_t(0xbf00+(b*17+p*5+ch*3)%128);};
    for(unsigned b=0;b<2;++b)for(unsigned p=0;p<area;p+=2) {
      for(unsigned i=0;i<2 && p+i<area;++i)for(unsigned ch=0;ch<c;++ch)
        want=float_loss_bits::add(want,loss_reduce_bits::square_difference(uint32_t(lhs(b,p+i,ch))<<16,uint32_t(rhs(b,p+i,ch))<<16,true));
      for(unsigned block=0;block<2;++block) {
        const unsigned live=block?1:128, first=block*128, k=(b*5+p/2)*2+block;
        for(auto& v:rx)v=0x7f80;
        for(auto& v:py)v=0x7f80;
        for(unsigned i=0;i<2 && p+i<area;++i)for(unsigned j=0;j<live;++j) {
          rx[i*128+j]=lhs(b,p+i,first+j);
          const unsigned order=j/2+(j&1)*((live+1)/2), off=((b*c+first+j)*area+p+i)&1;
          py[i*256+2*order+off]=rhs(b,p+i,first+j);
        }
        auto* a=reinterpret_cast<uint8_t*>(rx);auto* d=reinterpret_cast<uint8_t*>(py);
        loss_reduce_blocked(a,d,reinterpret_cast<uint8_t*>(&got),reinterpret_cast<uint8_t*>(deferred),c,k,area,16);
        loss_map_frame(a,d,reinterpret_cast<uint8_t*>(out),reinterpret_cast<uint8_t*>(seed_words),2,9|(c<<8),2*area*c,k,area,16);
        for(unsigned i=0;i<2;++i)for(unsigned j=0;j<128;++j) {
          uint16_t expected=0;
          if(p+i<area && j<live) {
            using namespace float_loss_bits;
            const auto diff=loss_reduce_bits::round_bf(sub(uint32_t(lhs(b,p+i,first+j))<<16,uint32_t(rhs(b,p+i,first+j))<<16));
            const auto scale=loss_reduce_bits::round_bf(divide_integer(float_loss_bits::bits(2.f),2*area*c));
            expected=fp32_bf16_bits::narrow(multiply(scale,diff));
          }
          assert(out[i*128+j]==expected);
        }
      }
      assert(got==want);
    }
  }
  // Two batches; exercise both base parities with even and odd plane pitch.
  constexpr unsigned width=3, channels=5, pitch=6;
  alignas(4) uint16_t x[width*pitch]={}, y[width*channels], envelope[(width+1)*channels];
  alignas(4) uint16_t expected[width*pitch], actual[width*pitch], saved[1538]={};
  saved[1536]=0x3f40;
  for(unsigned odd:{0u,1u}) {
    uint32_t ref_sum=0, got_sum=0;
    const auto per_batch=4-odd;
    for(unsigned frame=0;frame<2*per_batch;++frame) {
      for(auto& v:envelope)v=0x7f80; // Any unmasked padding is observable.
      for(unsigned c=0;c<channels;++c) {
        const unsigned plane=per_batch*width;
        const unsigned base=((frame/per_batch*channels+c)*plane+(frame%per_batch)*width)&1;
        const unsigned order=odd?(c%2?3+c/2:c/2):c;
        for(unsigned p=0;p<width;++p) {
          x[p*pitch+c]=uint16_t(0x3f00+11*p+7*c+frame);
          y[c*width+p]=uint16_t(0xbf00+5*p+3*c+frame);
          envelope[order*(width+1)+base+p]=y[c*width+p];
        }
      }
      const auto input=reinterpret_cast<const uint8_t*>(x);
      const auto target=reinterpret_cast<const uint8_t*>(y);
      const auto aligned=reinterpret_cast<const uint8_t*>(envelope);
      const auto seed=reinterpret_cast<const uint8_t*>(saved);
      loss_reduce_bits::update_rows(x,y,&ref_sum,width,channels);
      loss_reduce_step(input,aligned,reinterpret_cast<uint8_t*>(&got_sum),width,5|(channels<<8),frame,per_batch,odd);
      assert(got_sum==ref_sum);
      loss_map_frame(input,target,reinterpret_cast<uint8_t*>(expected),seed,width,9|(channels<<8),91,0,0,0);
      loss_map_frame(input,aligned,reinterpret_cast<uint8_t*>(actual),seed,width,9|(channels<<8),91,frame,per_batch,odd);
      for(unsigned i=0;i<width*pitch;++i)assert(actual[i]==expected[i]);
      loss_map_frame(input,target,reinterpret_cast<uint8_t*>(actual),seed,width,9|(channels<<8),91,0,0,4);
      for(unsigned p=0;p<width;++p)for(unsigned c=0;c<channels;++c)
        assert(actual[c*width+p]==expected[p*pitch+c]);
      loss_map_frame(input,aligned,reinterpret_cast<uint8_t*>(actual),seed,width,9|(channels<<8),91,frame,per_batch,odd|2);
      const auto norm=loss_reduce_bits::round_bf(float_loss_bits::divide_integer(float_loss_bits::bits(2.f),91));
      for(unsigned p=0;p<width;++p)for(unsigned c=0;c<channels;++c) {
        using namespace float_loss_bits;
        const auto diff=loss_reduce_bits::round_bf(sub(uint32_t(y[c*width+p])<<16,uint32_t(x[p*pitch+c])<<16));
        const auto result=fp32_bf16_bits::narrow(multiply(loss_reduce_bits::round_bf(multiply(norm,diff)),uint32_t(saved[1536])<<16));
        assert(actual[p*pitch+c]==result);
      }
    }
  }
}
''')
    design=root/'xdna_train/_designs'
    binary=source.with_suffix('')
    subprocess.run(['c++','-std=c++17','-O1','-I'+str(design),str(source),
                    str(design/'float_loss_kernel.cc'),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
