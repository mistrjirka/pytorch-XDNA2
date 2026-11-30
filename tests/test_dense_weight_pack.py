"""Exercise emitted shim/core/memtile commands without loading IRON."""
import unittest
from types import SimpleNamespace as NS

from test_dense_window_stream import DenseCommands, addresses
from dense_weight_pack import CHUNK, HALF_WORDS, OBJECT_WORDS, STATE_WORDS, DensePack, emit_dense_pack
from dma_program import ProgramDma
from adam_engine import PACK_ONLY
from broadcast_split_dataflow import lock_value_address
from dense_state_ingress import Ingress, Wave, emit_ingress
from shared_program import ProgramImage
from stage_storage import FrameStorage, StageStorage, StorageType as T, plan_stage_storage

_setup = DenseCommands.setUp
_task = DenseCommands.task
_records = DenseCommands.records
del DenseCommands


class TestDensePack(unittest.TestCase):
    setUp = _setup
    task = _task
    records = _records

    class Words(str):
        type = NS(element_type='i32')

    def replay_probe(self, arguments):
        test=self
        class Probe(ProgramDma):
            def configure(self,*args,**kw):
                first=len(test.frame_records)
                task=super().configure(*args,**kw)
                if task.lease.channel.row==0:
                    self.frames[id(task)]=test.frame_records[first:]
                return task

            def replay_shim_chain(self, task, patches, *, repeat_count=None):
                super().replay_shim_chain(task,patches,repeat_count=repeat_count)
                records=[]
                for (t,arg,bd),patch in zip(self.frames[id(task)],patches,strict=True):
                    if patch is not None:
                        port,off=patch
                        arg,bd=arguments[port],dict(bd,offset=off//4)
                    records.append((t,arg,bd))
                self.frames[id(task)]=records
                test.frame_records.extend(records)
        probe=Probe()
        probe.frames={}
        # The resident wave derives runtime ports from the enclosing
        # runtime_sequence in production; the probe declares them directly.
        probe.resident_sequence_arguments=arguments
        return probe

    def state_program(self):
        def layout(rows):
            return plan_stage_storage((StageStorage('state', (FrameStorage('in',(rows*5*CHUNK,),T.BF16,2),
                        FrameStorage('out',(rows*3*CHUNK,),T.BF16,2)),0),),persistent_bytes=0,capacity_bytes=524288 if rows==4 else 65536)
        for col in self.array.cores:
            for core in col:
                core.parameters.append(-99)
        done = {(c,r):f'done_{c}_{r}' for c in range(8) for r in range(4)}
        placement = NS(core=layout(1),memory=layout(4),selector=6,engines=[NS(name='state',input_depth=2)])
        return ProgramImage(placement,self.array,(),done)

    def check_workers(self,p,dma,from_frame,from_write,ingress,upstream=()):
        frames=self.frame_records[from_frame:]
        writes=[c.kwargs for c in self.aiex.npu_write32.call_args_list[from_write:]]
        active=0
        for c in range(8):
            drained=sum(f['len']//HALF_WORDS*(t.repeat_count+1) for t,d,f in frames if t.col==c and d=='weight')
            fed=sum((f['len']//(2*CHUNK) if d=='P' else 1)*(t.repeat_count+1)
                    for t,d,f in frames if t.col==c and d in ('P','bias'))
            if not ingress:
                assert fed==drained
            live_rows=sum(bool(p.array.cores[c][r].parameters[-1]) for r in range(4))
            for r in range(4):
                mode,count,kind,rounds,fwd,dx,selected=p.array.cores[c][r].parameters
                inp=[t for t,d,_ in frames if d==f'c{c}_{r}' and t.dir=='S2MM']
                out=[t for t,d,_ in frames if d==f'c{c}_{r}' and t.dir=='MM2S']
                assert {'address':lock_value_address(c,r+2,6),'value':1} in writes
                if not selected:
                    assert not inp and not out
                    continue
                active+=1
                if ingress:
                    assert (upstream or r==0) and mode==-3 and count>0
                    def grants(tasks, direction):
                        if not upstream:
                            return sum(t.repeat_count+1 for t in tasks)
                        queue=lock_value_address(c,r+2,0)-0x1F000+0x1DE04+(0x10 if direction=='MM2S' else 0)
                        return sum(1+(w['value']>>16&255) for w in writes if w['address']==queue)
                    assert grants(inp,'S2MM')==(count if kind else 0)
                    assert grants(out,'MM2S')==count
                else:
                    assert kind==PACK_ONLY and rounds==0 and (fwd+dx)*live_rows==fed and fed>0 and inp and out
        assert 0<active<=32
        first=len(self.aie.use_lock.call_args_list)
        p.complete_stage('state',dma,'marker',0,element_bytes=1,upstream=upstream)
        locks=[call for call in self.aie.use_lock.call_args_list[first:] if call.args[1]=='acquire']
        assert all(sum(call.args[0]==done and call.kwargs['value']==1 for call in locks)==1
                   for done in p.completed.values())
        assert not dma.resources._leases
        return active

    def test_ingress_masks_each_unfed_core_and_completes_partial_batch(self):
        from unittest.mock import patch
        p=self.state_program(); dma=ProgramDma(); seen=[]; frame=write=0
        def complete():
            nonlocal frame,write
            seen.append(self.check_workers(p,dma,frame,write,True))
            frame=len(self.frame_records);write=len(self.aiex.npu_write32.call_args_list)
        spec=Ingress(25088,192,512,49,0)
        first=next(spec.waves())
        # Exercise a full batch and a short final batch with both live and
        # zero-only waves through the actual dispatch and completion paths.
        from dataclasses import replace
        waves=[replace(first,chunk=first.chunk+i) for i in range(9)]
        waves.append(Wave(6200,1,1,0,0,0,(),0))
        with patch.object(Ingress,'waves',lambda _: iter(waves)):
            emit_ingress(p,dma,'P','M','S','V',spec,lambda _:complete(),legacy=True)
        assert seen==[8,2]

    def test_ingress_hoists_worker_dispatch_and_moment_pass_drains(self):
        from unittest.mock import patch
        arguments=tuple(map(self.Words,('P','M','S','V')))
        p=self.state_program(); dma=self.replay_probe(arguments); seen=[]; begin=write=0
        def complete(upstream):
            nonlocal begin,write
            seen.append(self.check_workers(p,dma,begin,write,True,upstream))
            begin=len(self.frame_records);write=len(self.aiex.npu_write32.call_args_list)
        spec=Ingress(25088,192,512,49,1)
        from dataclasses import replace
        first=next(spec.waves())
        waves=[replace(first,chunk=first.chunk+i) for i in range(9)]
        waves.append(Wave(6200,1,1,0,0,0,(),0))
        with patch.object(Ingress,'waves',lambda _:iter(waves)):
            emit_ingress(p,dma,*arguments,spec,complete)
        self.assertEqual(seen,[32,8,1,32,8,32,8])  # bulk then the residual repeat of each field
        assert {f['len'] for _,f in self.records('S')}=={2560,512}
        for bo in ('M','V'):
            assert len(self.records(bo))==18  # one bulk and one residual run per source wave

    def run_pack(self, spec):
        arguments=tuple(map(self.Words,('P','bias','weight')))
        p=self.state_program(); dma=self.replay_probe(arguments)
        from_frame=from_write=0
        active=[]
        def complete(upstream):
            nonlocal from_frame,from_write
            active.append(self.check_workers(p,dma,from_frame,from_write,False,upstream))
            from_frame=len(self.frame_records); from_write=len(self.aiex.npu_write32.call_args_list)
        emit_dense_pack(p,dma,*arguments,spec,complete)
        assert active and not dma.resources._leases

    def groups(self, spec, source):
        pairs = zip(self.records(source),self.records('weight'),strict=True) if source=='P' and not spec.bias else None
        if pairs is None:
            pairs = zip(self.records('P')+self.records('bias'),self.records('weight'),strict=True)
        for (at,a),(bt,b) in pairs:
            assert at.col == bt.col and at.repeat_count==bt.repeat_count
            assert not at.issue_token and bt.issue_token
            assert all(s>0 or n==1 for f in (a,b) for n,s in f['dimensions'])
            ai = a['dimensions'][0][1] if at.repeat_count else 0
            bi = b['dimensions'][0][1] if at.repeat_count else 0
            ad,bd = a['dimensions'][-3:],b['dimensions'][-3:]
            halves = b['len']//HALF_WORDS
            assert halves and a['len']%halves==0
            def starts(dims, inner_words):
                for linear in range(0,inner_words*halves,inner_words):
                    offset=0
                    for n,stride in reversed(dims):
                        linear,lane=divmod(linear,n)
                        offset+=lane*stride
                    assert linear==0
                    yield offset
            for repeat in range(at.repeat_count+1):
                for x,y in zip(starts(ad,a['len']//halves),starts(bd,HALF_WORDS),strict=True):
                    yield a['offset']+repeat*ai+x,b['offset']+repeat*bi+y,a['len']//halves

    def check_weights(self,spec):
        self.run_pack(spec)
        seen = bytearray(spec.output_words//HALF_WORDS)
        for a,b,n in self.groups(spec,'P'):
            if n!=2*CHUNK:
                # Bias fills the one remaining object per block exactly.
                assert spec.bias and b%HALF_WORDS==0
                assert (b//OBJECT_WORDS)%(spec.reductions+1)==spec.reductions
                assert not seen[b//HALF_WORDS]
                seen[b//HALF_WORDS]=1
                continue
            assert b%HALF_WORDS==0 and a%STATE_WORDS==CHUNK
            obj,half = divmod(b//HALF_WORDS,2)
            block,reduction = divmod(obj,spec.reductions+spec.bias)
            for slot in range(4):
                co = reduction*64+(slot//2)*32 if spec.transpose else block*128+(2*half+slot//2)*32
                ci = block*128+half*64+(slot%2)*32 if spec.transpose else reduction*64+slot%2*32
                if spec.panel:
                    start=co//spec.panel*spec.panel
                    width=min(spec.panel,spec.o-start)
                    chunk=start*spec.k//CHUNK + ci//64*(width//16) + (co-start)//32*2 + ci//32%2
                else:
                    chunk = (((co//128)*(spec.k//64)+ci//64)*4+(co%128)//32)*2+(ci%64)//32
                assert chunk*STATE_WORDS+CHUNK==a+slot*STATE_WORDS
                assert a+slot*STATE_WORDS+CHUNK//2<=spec.state_words
            assert not seen[b//HALF_WORDS]
            seen[b//HALF_WORDS]=1
        assert all(seen)
        for _,f in self.records('weight'):
            assert f['offset'] >= 0 and f['offset']+sum((n-1)*s for n,s in f['dimensions']) < spec.output_words

    def test_vgg_forward_at_most_two_tasks_per_line_and_half(self):
        spec=DensePack(25088,4096,0,0)
        self.check_weights(spec)
        assert len(self.records('P'))==128
        assert len(self.records('weight'))==128

    def test_vgg_transpose_and_terminal_worker_drain(self):
        spec=DensePack(25088,4096,1,0)
        self.check_weights(spec)
        assert len(self.records('P'))==128

    def test_v2_rectangles_with_partial_panel(self):
        for transpose in (0,1):
            with self.subTest(transpose=transpose):
                self.setUp()
                spec=DensePack(4096,4096,transpose,0,panel=896)
                self.check_weights(spec)
                assert len(self.records('P'))==9*(2 if transpose else 1)
                assert [rows for rows,_ in spec.phases()]==[4,2]

    def test_v2_growth_is_at_repeat_panel_or_stride_boundaries(self):
        def runs(k,o,t):
            spec=DensePack(k,o,t,0,panel=896)
            return [run for _,columns in spec.phases() for col in columns for run in col]

        # F: no per-K growth within the 64-repeat field. A panel uses
        # one counted rectangle plus at most one two-row fringe.
        assert [len(runs(k,768,0)) for k in (128, 512, 4096, 4224)] == [1,1,1,2]
        assert [len(runs(4096,o,0)) for o in (256,768,896,1024)] == [1,1,2,3]
        # D: same invariants, with the two halves traversing ci128 stripes.
        assert [len(runs(k,768,1)) for k in (128,512,8192,8320)] == [2,2,2,4]
        assert [len(runs(4096,o,1)) for o in (256,768,896,1024)] == [2,2,4,6]
        # F output co-block stride for K=29184 is 456*2304 words,
        # exceeding 20 bits. Keep the repeat axis, split the co count.
        large=runs(29184,256,0)
        assert len(large)==2*((456+63)//64)
        assert all(n<=64 and bd[1]==(1,1) for n,_,_,_,bd in large)

    def test_overflow_replay_preserves_word_addresses(self):
        # Compare every word of the first overflow run with independently
        # computed old per-block addresses, for both F and transpose D.
        for spec in (DensePack(29184,256,0,0,panel=896),
                     DensePack(256,29184,1,0,panel=896)):
            _,columns=next(spec.phases())
            n,src,ad,dst,bd=columns[0][0]
            if spec.transpose:
                lines=min(spec.panel,spec.o)//64//4*4
                old_src=(spec.offsets(line,0,0)[0]+chunk*STATE_WORDS+lane
                         for line in range(lines)
                         for chunk in range(4) for lane in range(CHUNK//2))
                old_dst=(spec.offsets(line,0,0)[1]+piece*(HALF_WORDS//2)+lane
                         for line in range(lines)
                         for piece in range(2) for lane in range(HALF_WORDS//2))
            else:
                old_src=(spec.offsets(0,pos,half)[0]+chunk*STATE_WORDS+lane
                         for pos in range(n) for half in range(2)
                         for chunk in range(4) for lane in range(CHUNK//2))
                old_dst=(spec.offsets(0,pos,half)[1]+piece*(HALF_WORDS//2)+lane
                         for pos in range(n) for half in range(2)
                         for piece in range(2) for lane in range(HALF_WORDS//2))
            assert all(a==b for a,b in zip((src+x for x in addresses(ad)),old_src,strict=True))
            assert all(a==b for a,b in zip((dst+x for x in addresses(bd)),old_dst,strict=True))
            self.setUp()
            self.check_weights(spec)
        # The legacy non-panel phase also replays a single-block D template.
        self.setUp()
        self.check_weights(DensePack(128,29184,1,0))

    def test_overflow_prequeues_bounded_ring_passes(self):
        from _dense_resident_cost import model
        for o,expected in ((1024,72),(2048,135)):
            cost=model(f'adam_dense_pack_k29184_o{o}_t0_j0_p896')
            assert cost['templates']==2
            assert cost['ring_pushes']==expected
        self.run_pack(DensePack(29184,1024,0,0,panel=896))

    def test_odd_compact_bias_reads_only_a_word_envelope(self):
        spec=DensePack(128,256,0,1,1,131)
        self.check_weights(spec)
        assert [f['len'] for _,f in self.records('bias')][-2:]==[2,1]
        assert [f['offset'] for _,f in self.records('bias')][-2:]==[64,0]
        for _,f in self.records('bias'):
            assert f['offset']+max(addresses(f['dimensions']))<spec.bias_words

    def test_bias_only_writes_exactly_the_bias_slots(self):
        spec = DensePack(4096, 1152, 0, 1, 2, 1101, 384, bias_only=1)
        self.run_pack(spec)
        self.assertFalse(self.records('P'))
        actual = sorted(dst for _, dst, _ in self.groups(spec, 'bias'))
        expected = [(block*(spec.reductions+1)+spec.reductions)*OBJECT_WORDS+half*HALF_WORDS
                    for block in range(spec.blocks) for half in range(2)]
        self.assertEqual(actual, expected)
        self.assertTrue(spec.key.endswith('_bonly'))
        with self.assertRaisesRegex(ValueError, 'bias-only'):
            DensePack(4096, 128, 1, 0, bias_only=1)

    def test_strided_adam_bias_skips_all_non_P_fields(self):
        spec=DensePack(512,1152,0,1,2,1101)
        self.check_weights(spec)
        for _,f in self.records('bias'):
            for offset in addresses(f['dimensions']):
                x=f['offset']+offset
                assert CHUNK <= x%STATE_WORDS < CHUNK+CHUNK//2
                assert x<spec.bias_words
        assert any(f['offset']>=STATE_WORDS for _,f in self.records('bias'))
        assert spec.key=='adam_dense_pack_k512_o1152_t0_j1_f2_v1101'
