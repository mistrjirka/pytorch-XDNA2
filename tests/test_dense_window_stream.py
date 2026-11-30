"""Host-only command and address checks of the actual dense window emitter."""
import ast
from itertools import product
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from broadcast_split_dataflow import lock_value_address
from dense_window_layout import COLS, GROUP, K, M, N, RECORDS, ROWS, DenseWindow
from dense_window_stream import DENSE_FIELDS, dense_key, emit_dense_window
from dma_program import ProgramDma
from stage_storage import FrameStorage, StageStorage, StorageType as T, plan_stage_storage
import test_dma_program as mocks


def tile(col,row):
    return NS(col=NS(value=col),row=NS(value=row))


def addresses(dims):
    for coords in product(*(range(n) for n,_ in dims)):
        yield sum(c*s for c,(_,s) in zip(coords,dims))


class DenseCommands(unittest.TestCase):
    def setUp(self):
        mocks.DmaProgramTest.setUp(self)
        self.frame_records = []
        self.tasks = []
        self.current = None
        self.aiex.dma_configure_task.side_effect = self.task
        self.aie.dma_bd.side_effect = lambda data,**kw: self.frame_records.append((self.current,data,kw))
        self.parameters = [[[-99]*6 for _ in range(ROWS)] for _ in range(COLS)]
        self.array = NS(shims=[tile(col,0) for col in range(COLS)],memory=[
            NS(tile=tile(col,1),arena=f'm{col}',locks=tuple(f'm{col}_{i}' for i in range(12))) for col in range(COLS)],
            cores=[[NS(tile=tile(col,row+2),arena=f'c{col}_{row}',parameters=self.parameters[col][row],
                       locks=tuple(f'c{col}_{row}_{i}' for i in range(7))) for row in range(ROWS)] for col in range(COLS)])
        # Ordinary window footprints/depths, with distinct slot offsets.
        stage = lambda rows,out: StageStorage('window', (FrameStorage('in',(rows,K),T.BF16,1),
            FrameStorage('second',(K,N//8),T.BFP8,2),FrameStorage('out',(out,N),T.BF16,1)),0)
        self.placement = NS(core=plan_stage_storage((stage(198,64),),persistent_bytes=64),
                            memory=plan_stage_storage((stage(4*198,256),),persistent_bytes=0,capacity_bytes=524288))

    def task(self,tile,direction,ch,**kw):
        self.current = NS(col=tile.col.value,row=tile.row.value,dir=direction.name,ch=ch,**kw)
        self.tasks.append(self.current)
        return self.current

    def emit(self,spec):
        dma = ProgramDma()
        def complete(tasks):
            assert tasks and len(set(id(t) for t in tasks)) == len(tasks)
            dma.resources.require_active(tuple(t.lease for t in tasks))
            # At the worker barrier, every standing run has produced its
            # exact sink volume and all arithmetic queue starts have settled.
            assert not any(dma.resources._entries.values())
            self.completed = tasks
            # Model the terminal worker-marker fence supplied by the actual
            # ProgramImage callback, without adding its unrelated shim BDs.
            dma.resources.release_after_drain(tuple(t.lease for t in tasks))
        emit_dense_window(self.array,dma,self.placement,'X','B','C',spec,complete=complete)

    def records(self,data,*,col=None,row=None,direction=None):
        return [(t,f) for t,d,f in self.frame_records if d==data and (col is None or t.col==col)
                and (row is None or t.row==row) and (direction is None or t.dir==direction)]

    def test_compact_slot_addresses_and_neighbor_safe_output(self):
        spec = DenseWindow(GROUP+5,3,2,1)
        self.emit(spec)
        assert self.parameters[0][0]==[-1,2,2,3,1,5]
        assert self.parameters[0][1]==self.parameters[7][3]==[-1,2,2,3,1,0]
        writes = [call.kwargs for call in self.aiex.npu_write32.call_args_list]
        for col in range(COLS):
            for row in range(ROWS):
                free = {'address':lock_value_address(col,row+2,4),'value':1}
                ready = {'address':lock_value_address(col,row+2,6),'value':1}
                assert writes.index(free) < writes.index(ready)
        a, again = [f for _,f in self.records('c0_0',row=2,direction='S2MM') if f['len']==M*K*2]
        assert a['offset']==again['offset'] and a['dimensions']==again['dimensions']
        for i,offset in enumerate(addresses(a['dimensions'])):
            row,column = divmod(i//2,K)
            assert offset == ((column//8)*M*8 + row*8 + column%8)*2 + i%2
        for col in range(COLS):
            x = self.records('X',col=col)
            assert len(x)==2
            assert all(t.repeat_count==1 and f['len']==3*4*M*K for t,f in x)
            # Group axis walks X while B replays one complete K and bias.
            assert all(f['dimensions'][0]==(2,GROUP*K) for _,f in x)
        b = self.records('B',col=0)
        assert [f['offset'] for _,f in b]==[0,4*RECORDS]
        assert all(f['len']==4*RECORDS and f['dimensions'][0]==(2,0) for _,f in b)
        cb = self.placement.core.stage('window').frame('second')
        assert [f['offset'] for _,f in self.records('c0_0',row=2,direction='S2MM') if f['len']==RECORDS*9] == [cb.slot_offset(0),cb.slot_offset(1)]

        core_layout, = [f['dimensions'] for _,f in self.records('c0_0',row=2,direction='MM2S')]
        fill_layout, = [f['dimensions'] for t,f in self.records('m0',row=1,direction='S2MM') if t.ch==0]
        assert len(set(addresses(fill_layout))) == M*N*2
        for src,dst in zip(addresses(core_layout),addresses(fill_layout),strict=True):
            half, rem = divmod(src//2,M*K)
            row8, rem = divmod(rem,8*K)
            co8, rem = divmod(rem,64)
            lane_r,lane_co = divmod(rem,8)
            assert dst == 2*((half*M+row8*8+lane_r)*K+co8*8+lane_co)+src%2
        out = self.placement.memory.stage('window').frame('out')
        reads = [f for t,f in self.records('m0',row=1,direction='MM2S') if t.ch==1]
        assert [f['offset'] for f in reads] == [out.offset+r*M*N*2+h*M*K*2 for h in range(2) for r in range(ROWS)]
        lock_calls = [(c.args,c.kwargs) for c in self.aie.use_lock.call_args_list]
        # Each first-half read returns its full token; last half alone frees the slot.
        for r in range(ROWS):
            full,free = f'm0_{3+2*r}',f'm0_{2+2*r}'
            reads = [args for args,kw in lock_calls if args[0] in (full,free)]
            assert reads == [(free,'acquire'),(full,'release'),(full,'acquire'),(full,'release'),
                             (full,'acquire'),(free,'release')]
        touched = set()
        for t,frame in self.records('C'):
            offsets = {frame['offset']+off for off in addresses(frame['dimensions'])}
            assert len(offsets) == frame['len']*(t.repeat_count+1)
            assert not offsets.intersection(touched)
            touched.update(offsets)
        assert touched == set(range(spec.c_elements))

    def test_wide_keeps_one_sink_iteration_across_input_queue_segments(self):
        self.emit(DenseWindow(3,392,32,1))
        output=self.records('C',col=0)
        assert len(output)==1 and output[0][0].repeat_count==31
        assert [t.repeat_count+1 for t,_ in self.records('X',col=0)]==[3,2]
        assert len(self.records('B'))==2
        assert self.aiex.npu_sync.call_count==10*9
        # X replays in place; only the B object start advances.
        assert [c.kwargs['arg_plus'] for c in self.aiex.npu_address_patch.call_args_list]==[
            i*3*393*RECORDS*9 for i in range(1,10)]

    def test_long_k_waits_for_both_inputs_before_advancing_standing_queues(self):
        spec = DenseWindow(9,1600,1,1)
        self.emit(spec)
        assert [f['len']//RECORDS for _,f in self.records('B')] == [512,65]
        assert [f['len']//(ROWS*M*K) for _,f in self.records('X',col=0)] == [512,64]
        assert [t.issue_token for t,_ in self.records('B')] == [True,False]
        assert len(self.records('C'))==8
        assert self.aiex.dma_await_task.call_count==8
        assert self.aiex.npu_sync.call_count==3*9
        patches=self.aiex.npu_address_patch.call_args_list
        assert len(patches)==18
        assert [c.kwargs['arg_plus'] for c in patches if c.kwargs['arg_idx']==1]==[512*RECORDS*9,1024*RECORDS*9]
        assert not any(task.repeat_count for task in self.tasks if task.row!=0)

    def test_two_groups_medium_k_replay_b_and_cover_both_a_groups(self):
        spec = DenseWindow(GROUP + 1, 600, 1, 1)
        self.emit(spec)
        x, = self.records('X', col=0)
        b, = self.records('B', col=0)
        assert x[1]['dimensions'][0] == (2, GROUP*K)
        assert b[1]['dimensions'][0] == (2, 0)
        assert x[0].repeat_count == b[0].repeat_count == 1

    def test_many_groups_use_shim_iteration_until_field_limit(self):
        spec = DenseWindow(GROUP*130,1,1,0)
        self.emit(spec)
        # 15 groups fit the C shim's 20-bit word stride; 16 would overflow.
        counts=[15]*8+[10]
        for operand in ('X','B','C'):
            assert [t.repeat_count+1 for t,_ in self.records(operand,col=0)] == counts
        assert [f['dimensions'][0] for _,f in self.records('X',col=0)] == [(n,GROUP*K) for n in counts]
        for groups in (8,9,15,16):
            from dense_sample_order import at, panel_groups
            layout = DenseWindow(GROUP*groups,2,2,0)
            c = layout.c(groups-1,0,0,2)
            assert panel_groups(groups) == min(groups,15)
            assert c.strides[0]//2 == min(groups,15)*65536 < 1<<20
            assert c.offset+c.strides[0] == at(groups,4,groups-1,0,2)

    def test_window_request_uses_native_dense_key_and_ordinary_path_stays_separate(self):
        from program_catalogue import STREAM_ABI, WindowRequest
        from engine_catalogue import ProgramSelection

        tree = ast.parse((ROOT/'xdna_train/_designs/program_streams.py').read_text())
        create = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='create_program_stream')
        class ArrayType:
            def __class_getitem__(cls,args): return args
        scope = dict(WindowRequest=WindowRequest, STREAM_ABI=STREAM_ABI, np=NS(ndarray=ArrayType,dtype=ArrayType,uint8='u8'),
                     ProgramStream=lambda key,types,emit:NS(key=key,types=types,emit=emit))
        exec(compile(ast.Module(body=[create],type_ignores=[]),'stream_adapter','exec'),scope)
        self.aiex.v8bfp16ebs8 = 'V9'  # record type not used by the command mock
        options = dict(zip(DENSE_FIELDS,(19,3,2,1)))
        engine = WindowRequest(ProgramSelection(('dense',),()))
        create = scope['create_program_stream']
        ml_dtypes = ModuleType('ml_dtypes')
        ml_dtypes.bfloat16 = 'u2'  # only dtype item size is relevant on host
        with patch.dict(sys.modules,{'ml_dtypes':ml_dtypes}):
            stream = create(NS(engine_for=lambda family:engine),'conv3x3w',options)
        assert stream.key == dense_key(DenseWindow(19,3,2,1)) == 'dense_b19_k3_n2_j1'
        assert stream.types[0].__args__[0]==(3*GROUP*K,)
        with self.assertRaisesRegex(ValueError,'exactly'):
            create(NS(engine_for=lambda family:engine),'conv3x3w',dict(options,groups=2))
        ordinary=WindowRequest(ProgramSelection(('conv',),()))
        with self.assertRaisesRegex(ValueError,'dense-capable'):
            create(NS(engine_for=lambda family:ordinary),'conv3x3w',options)
