"""BF16 rows selected streams, tested without importing the XDNA backend."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import test_dma_program as dma_test
from dma_program import ProgramDma
from program_catalogue import FloatLossRequest, ProgramRequest
from program_streams import create_program_stream
from stage_storage import plan_stage_storage
from float_loss import float_loss_engine, float_mean_engine
from float_bn import float_bn_engine
from float_ce import CORE as CE_CORE, MEMORY as CE_MEMORY, DIRECT as CE_DIRECT
from float_ce_sweeps import SWEEP_CORE, SWEEP_MEMORY
from float_ce_nll import CORE as NLL_CORE, MEMORY as NLL_MEMORY, REGION as NLL_REGION
from dataclasses import replace
from program_catalogue import FloatBNRequest, FloatCELogRequest, FloatCENllRequest, FloatMeanRequest

ROOT = Path(__file__).resolve().parents[1]


class DmaCommands(unittest.TestCase):
    def emit(self, option, n, *, patches=None, programmed=False, writes_out=None):
        fixture = dma_test.DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        # Generate the production stream; replace only dialect op creation
        # and the final shared worker-completion transport.
        ce = option in ('log_softmax_rows','log_softmax_sweeps','nll_rows')
        bn = option == 'tracked_bn'
        mean = option == 'reduce_mean'
        loss_fragments = ({'bf16_add': 'add', 'bf16_adam_widen': 'legacy_widen',
                           'bf16_column_sum': 'bias', 'bf16_threshold_backward': 'threshold'}.get(option, 'frame'),)
        ce_request = FloatCENllRequest() if option == 'nll_rows' else FloatCELogRequest()
        family = ce_request.name if ce else 'float_bn' if bn else 'float_mean' if mean else 'float_loss'
        if ce:
            core = replace(CE_CORE, name=family, frames=CE_CORE.frames+CE_DIRECT+(NLL_CORE if option=='nll_rows' else SWEEP_CORE))
            memory = replace(CE_MEMORY, name=family, frames=CE_MEMORY.frames+CE_DIRECT+(NLL_MEMORY if option=='nll_rows' else SWEEP_MEMORY))
            rtp = 23
        else:
            engine = float_bn_engine() if bn else float_mean_engine() if mean else float_loss_engine(loss_fragments)
            rtp = engine.parameter_words
            core, memory = engine.core, engine.memory
        cs = plan_stage_storage((core,), persistent_bytes=116).stage(family)
        ms = plan_stage_storage((memory,), persistent_bytes=0, capacity_bytes=524288).stage(family)
        def tile(c,r):
            t=dma_test.tile(r); t.col.value=c
            return t
        cores = [[SimpleNamespace(tile=tile(c,r+2), arena=f'core{c}/{r}',
                                  locks=tuple(range(7)), parameters=[None]*rtp)
                  for r in range(4)] for c in range(8)]
        mb = SimpleNamespace(tile=dma_test.tile(1), arena='mem', locks=tuple(range(12)))
        dma=ProgramDma()
        def complete(*args, upstream=(), **kw):
            if upstream:  # Mock peer/worker marker fence, not numerical DMA.
                from dma_program import DmaFrame
                marker=dma.configure(dma_test.tile(0),dma_test.NativeDirection.S2MM,0,[DmaFrame('marker',4)],issue_token=True)
                dma.start(marker)
                dma.retire_drained([*upstream,marker],[marker])
        memory=[SimpleNamespace(tile=tile(c,1),arena=f'mem{c}',locks=tuple(range(12)))
                for c in range(8)] if mean else [mb]
        shims=[tile(c,0) for c in range(8)] if mean else [dma_test.tile(0)]
        program = SimpleNamespace(array=SimpleNamespace(cores=cores, memory=memory, shims=shims),
                                  placement=SimpleNamespace(core=SimpleNamespace(stage=lambda _: cs),
                                                            memory=SimpleNamespace(stage=lambda _: ms)),
                                  select_engine=lambda name, **_: self.assertEqual(name, family),
                                  complete_stage=complete)
        stream = create_program_stream(ProgramRequest((ce_request if ce else FloatBNRequest() if bn else FloatMeanRequest() if mean else FloatLossRequest(loss_fragments),)), family, ({'tasks': n} if option == 'frame_tasks' else {option: n}))
        class Argument(str):
            pass
        arguments = tuple(Argument(name) for name in ('lhs', 'rhs', 'dst', 'scratch', 'marker'))
        for arg, annotation in zip(arguments, stream.argument_types, strict=True):
            element = annotation.__args__[1].__args__[0].__name__
            arg.type = SimpleNamespace(element_type={
                'bfloat16': 'bf16', 'int32': 'i32', 'float32': 'f32', 'uint8': 'ui8', 'int8': 'i8',
            }.get(element, element))
        ir = ModuleType('aie.ir')
        block = SimpleNamespace(arguments=arguments, owner=SimpleNamespace(
            operation=SimpleNamespace(name='aie.runtime_sequence')))
        ir.InsertionPoint = SimpleNamespace(current=SimpleNamespace(block=block))
        with patch.dict(sys.modules, {'aie.ir': ir}):
            stream.emit(program, dma, *arguments)
        if writes_out is not None:
            writes_out.extend((c.kwargs['address'], c.kwargs['value'])
                              for c in fixture.aiex.npu_write32.call_args_list)
        if patches is not None:
            patches.extend((c.kwargs['arg_idx'], c.kwargs['arg_plus'])
                           for c in fixture.aiex.npu_address_patch.call_args_list)
        def lengths():
            return [(c.kwargs['address'], c.kwargs['value'])
                    for c in fixture.aiex.npu_write32.call_args_list
                    if (c.kwargs['address'] & 0x1fffff) < 0x1d200 and not c.kwargs['address'] & 0x1f]
        def links():
            return [(c.kwargs['address'], c.kwargs['mask'], c.kwargs['value'])
                    for c in fixture.aiex.npu_maskwrite32.call_args_list]
        def frames(name):
            return [(c.kwargs['offset'], c.kwargs['len'], c.kwargs['dimensions'])
                    for c in fixture.aie.dma_bd.call_args_list if c.args[0] == name]
        basic = (stream.key, cores[0][0].parameters, frames('lhs'), frames('rhs'), frames('dst'),
                fixture.aie.dma_bd.call_count, fixture.aiex.npu_write32.call_count,
                fixture.aiex.dma_await_task.call_count)
        return basic + (lengths(), links()) if programmed else basic

    def test_threshold_reinitializes_rhs_credit_after_halfword_raster(self):
        from broadcast_split_dataflow import INPUT_PARTS, lock_value_address

        writes = []
        key, params, lhs, rhs, dst, *_ = self.emit(
            'bf16_threshold_backward', '18x32x1100288x1100288x1100288', writes_out=writes)
        self.assertEqual(key, 'float_loss_bf16threshold18x32x1100288x1100288x1100288')
        self.assertEqual((params[5], params[20]), (576, 1))
        self.assertEqual(lhs, rhs)
        self.assertEqual(lhs, dst)
        self.assertEqual(sum(length for _, length, _ in dst), 576 * 1024)
        # The preceding raster sets the memtile's secondary free count to 1.
        # The new stream must replace that value before dispatch or queueing.
        self.assertEqual(writes[:2], [(lock_value_address(0, 1, 10), 2 * INPUT_PARTS),
                                      (lock_value_address(0, 2, 2), 2)])
        self.assertNotIn(lock_value_address(0, 1, 11), dict(writes))
        self.assertNotIn(lock_value_address(0, 2, 3), dict(writes))

    def test_add_cost_and_tail(self):
        results = []
        for n in (1, 513, 2049, 8193, 65536, 262144, 262145, 262146, 1048577, 1049601, 2097153):
            patches = []
            key, params, a, b, z, bds, writes, awaits = self.emit('bf16_add', n, patches=patches)
            self.assertEqual(key, f'float_loss_bf16add{n}')
            self.assertEqual(params[5:8], [n//512, int(bool(n%512)), n%512])
            self.assertEqual(a, b)
            # One template per geometry; same-geometry waves replay with an
            # address patch plus a queue push only (no per-wave configure).
            # Terminal shim drains use syncs, never awaits.
            self.assertEqual(awaits, 0)
            if n <= 262146:
                self.assertEqual(a, z)
                offset = 0
                for start, length, dims in z:
                    self.assertEqual(start, offset)
                    self.assertIsNone(dims)
                    offset += length
                self.assertEqual(offset, ((n+1)//2)*4)
                self.assertEqual(patches, [])
            elif n == 1048577:
                self.assertEqual(a, [(0,2097152,None),(2097152,4,None)])
                self.assertEqual(a, z)
                self.assertEqual(patches, [])
            elif n == 1049601:
                self.assertEqual(a, [(0,2097152,None),(2097152,2048,None),(2099200,4,None)])
                self.assertEqual(a, z)
                self.assertEqual(patches, [])
            else:
                self.assertEqual(a, [(0,2097152,None),(4194304,4,None)])
                self.assertEqual(a, z)
                # The middle 1024-pair wave replays the first template.
                self.assertEqual(patches, [(0,2097152),(1,2097152),(2,2097152)])
            results.append((bds, writes, awaits))
        self.assertEqual(results[2], results[3])  # 4x, same odd-tail geometry
        self.assertEqual(results[4], results[5])  # 4x, same finite-ring geometry
        self.assertEqual(results[6], results[7])  # one/two lanes occupy the same word
        self.assertEqual(results, [(12,45,0),(21,45,0),(30,50,0),(30,50,0),
                                   (21,45,0),(21,45,0),(30,50,0),(30,50,0),
                                   (33,73,0),(36,80,0),(33,104,0)])

    def test_mean_large_replay(self):
        # The current array stream has eight core-row packet banks and a
        # scalar combine. The largest case needs one extra queue grant but
        # not any extra descriptors or synchronization tasks.
        counts=[]
        for n in (1048577,2097153,4194305):
            patches=[]
            key,params,src,rhs,dst,bds,writes,awaits=self.emit('reduce_mean',n,patches=patches)
            self.assertEqual(key,f'float_mean_mean{n}')
            self.assertEqual(params[:5],[0,1,0,32,n])
            self.assertEqual(rhs,[])
            self.assertEqual(dst,[(0,4,None)])
            end=0
            for offset,length,dims in sorted(src):
                self.assertEqual((offset,dims),(end,None))
                end+=length
            self.assertEqual(end,4*(n-1))
            self.assertIn((0,end),patches)  # final one-word refill
            counts.append((bds,writes,awaits))
        self.assertEqual(counts,[(195,272,9),(195,272,9),(195,320,9)])

    def test_frame_stream_waves(self):
        # One template per wave geometry, replayed with an address patch
        # plus a queue push only; the terminal shim drain uses syncs.
        for tasks in (1, 16, 17, 256, 257, 512, 513):
            patches = []
            key, params, a, b, z, bds, writes, awaits = self.emit('frame_tasks', tasks, patches=patches)
            self.assertEqual(key, f'float_loss_n{tasks}')
            self.assertEqual(params[0], tasks)
            self.assertEqual(b, [])
            self.assertEqual(awaits, 0)
            full, tail = (tasks//256)*256, tasks % 256
            if full:
                self.assertEqual(a[0], (0, 256*4096, None))
                self.assertEqual(z[0], (0, 256*4096, None))
            if tail and full:
                self.assertEqual(a[-1], (full*4096, tail*4096, None))
                self.assertEqual(z[-1], (full*4096, tail*4096, None))
            else:
                self.assertEqual(len(a), 1)
                self.assertEqual(len(z), 1)
            # Every full wave past the first replays the template once per
            # direction; a tail behind full waves owns a second template.
            replays = list(range(1, full//256))
            self.assertEqual(patches, [(0, 256*4096*k) for k in replays]
                                      + [(2, 256*4096*k) for k in replays])
            tail_template = 1 if (full and tail) else 0
            self.assertEqual((bds, writes, awaits),
                             (20 + 2*tail_template, 111 + 17*len(replays) + 15*tail_template, 0))

    def test_column_sum_grouped_dense_ring_tail(self):
        patches = []
        # Seventeen sample groups cross the fifteen-group panel boundary.
        _, params, src, _, dst, bds, writes, awaits, lens, links = self.emit(
            'bf16_column_sum', '16393x67x1x15360x15360x15360x64x983040x1966080',
            patches=patches, programmed=True)
        self.assertEqual(params[9:20], [1,1,64,512,32,1,9,0,1,15360,3 | (1<<8)])
        self.assertEqual(dst, [(0,128,None)])
        self.assertEqual(src, [(i*131072,131072,None) for i in range(8)]
                          + [(917504,131072,None)]*6)
        self.assertEqual(patches, [(0,1048576),(0,1179648),(0,1310720),(0,1441792),
                                   (0,1572864),(0,1703936),(0,1835008),(0,3932160),
                                   (0,4063232),(0,1966080),(0,2097152),(0,2228224),
                                   (0,2359296),(0,2490368),(0,2621440),(0,2752512),
                                   (0,2883584),(0,3014656),(0,3145728),(0,3276800),
                                   (0,3407872),(0,3538944),(0,3670016),(0,3801088),
                                   (2,128),(0,5898240),(0,6029312)])
        # Length updates prove the short tail drain (8B = two words) and
        # the padded bank truncation without a second shim template.
        self.assertEqual(lens, [(118784,288),(118784,32768),(119232,2),(118816,288)])
        self.assertEqual(links, [(119036,2080374784,0),(119036,2080374784,1140850688),
                                 (118844,2080374784,0)])
        self.assertEqual((bds, writes, awaits), (27, 78, 0))

    def test_ce_two_reads_and_multirow_tail(self):
        for rows, classes, bf16 in [(4097,5,0),(17,1001,0),(4097,1278,1)]:
            key, params, src, aux, dst, bds, writes, awaits = self.emit('log_softmax_rows',f'{rows}x{classes}x{bf16}')
            row_bytes=classes*(2 if bf16 else 4)
            per=4096//row_bytes
            full,tail=divmod(rows,per)
            self.assertEqual(params[:7], [0,full,per,int(bool(tail)),tail,classes,bf16])
            self.assertEqual(aux, [])
            self.assertEqual(src,[x for part in dst for x in (part,part)])
            self.assertEqual(sum(n for _,n,_ in dst),rows*row_bytes)
        _, p, grad, saved, output, *_=self.emit('log_softmax_rows','4097x5x0x1')
        self.assertEqual(p[14],1)
        self.assertEqual(grad,saved)
        self.assertEqual(grad,output)
        self.assertEqual(self.emit('log_softmax_rows','4097x5x0')[-3:],
                         self.emit('log_softmax_rows','16388x5x0')[-3:])

    def test_ce_oversized_has_three_payload_sweeps_and_bounded_scratch(self):
        for rows, classes in [(33,16385),(1,1572865)]:
            key,params,src,aux,dst,_,_,_=self.emit('log_softmax_sweeps',f'{rows}x{classes}x0')
            self.assertEqual(key,f'float_ce_log_sweeps{rows}x{classes}x0')
            self.assertEqual(sum(n for _,n,_ in src),3*rows*classes*4)
            self.assertEqual(sum(n for _,n,_ in dst),rows*classes*4)
            self.assertEqual(aux,[])
            self.assertEqual(params[8],2)

    def test_ce_oversized_backward_reads_and_writes_fp32_temporary(self):
        for rows, classes, bf16 in [(33,16385,0),(2,16386,1),(1,1572866,1)]:
            key,params,grad,saved,out,_,_,_=self.emit('log_softmax_sweeps',f'{rows}x{classes}x{bf16}x1')
            expected=rows*classes*(2 if bf16 else 4)
            self.assertEqual(sum(n for _,n,_ in grad),2*expected)
            self.assertEqual(sum(n for _,n,_ in saved),expected)
            self.assertEqual(sum(n for _,n,_ in out),expected)
            self.assertEqual(params[8],5)

    def test_nll_reads_weights_once_across_odd_tail(self):
        for rows in (1031,4097):
            _,params,logits,aux,out,bds,writes,awaits=self.emit('nll_rows',f'{rows}x1001x5x-9223372036854775808')
            self.assertEqual(sum(n for _,n,_ in logits),rows*1001*4)
            self.assertEqual(sum(n for a,n,_ in aux if a<NLL_REGION),rows*8)
            self.assertEqual([(a,n) for a,n,_ in aux if a>=NLL_REGION],[(NLL_REGION,1001*4)])
            self.assertEqual(out,[(0,4,None),(NLL_REGION,4,None),(2*NLL_REGION,4,None)])
            self.assertEqual(params[21:], [0,-(1<<31)])
            self.assertLess(bds,60)
            self.assertLess(awaits,22)

    def test_bn_direct_stats_and_inplace_running(self):
        for channels in (32, 128):
            key,params,stats,mean,var,bds,writes,awaits = self.emit('tracked_bn',f'{channels}x257x15820')
            self.assertEqual(params,[0,1,channels,257,15820])
            self.assertEqual(stats,[(0,32768,[(32,16384),(8,256),(128,1)])])
            self.assertEqual(mean,[(0,2*channels,None)]*2)
            self.assertEqual(var,mean)
            self.assertEqual(awaits,1)
    # Real multi-column widening is exercised in test_dense_widen_columns.py.


class Arithmetic(unittest.TestCase):
    def test_bits_and_native_abi(self):
        import torch
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp) / 'bits.so'
            source = Path(tmp) / 'abi.cc'
            source.write_text(r'''
#include "float_loss_plan.h"
#include <cassert>
int main() {
 using namespace float_loss_plan;
 Bf16AddStream add(513);
 assert(add.key()=="bf16add513" && add.args()=="--bf16-add 513" && add.bytes()==1028);
 Bf16AdamWidenStream widen(3*1024);
 assert(widen.key()=="bf16adamwiden3072" && widen.args()=="--bf16-adam-widen 3072");
 assert(widen.bytes()==6144 && widen.destination_bytes()==24576);
 Bf16ColumnSumStream raster(3,129,7,9,{1,11,297,128,40960,0,16,200000});
 assert(raster.source_offset==32 && raster.source_bytes()==157952 && raster.destination_bytes()==260);
 Bf16ColumnSumStream dense(dense_linear::SampleRows{16393,67});
 assert(dense.args()=="--bf16-column-sum 16393x67x1x15360x15360x15360x64x983040x1966080");
 try { Bf16AdamWidenStream bad(1023); return 1; } catch(const std::invalid_argument&) {}
}
''')
            native = Path(tmp) / 'abi'
            subprocess.run(['g++','-std=c++17','-Wno-deprecated-declarations', '-I', str(ROOT/'xdna_train/_native'),
                            str(source), '-o', str(native)], check=True)
            subprocess.run([str(native)], check=True)
            subprocess.run(['g++','-std=c++17','-Os','-shared','-fPIC',
                            str(ROOT/'xdna_train/_designs/float_loss_kernel.cc'),'-o',str(library)], check=True)
            lib = ctypes.CDLL(str(library))
            add, widen = lib.bf16_add_stream_frame, lib.bf16_adam_widen_stream_frame
            add.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_uint32]
            widen.argtypes = [ctypes.c_void_p]*2
            # Includes both signed zeros, subnormals, Inf and opposite Inf,
            # overflow, cancellation, ties, quiet/signaling NaNs and payloads.
            anchors = np.array([0, 0x8000, 1, 0x8001, 0x0080, 0x3f80, 0xbf80, 0x3b80,
                                0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7f81, 0xffc1], np.uint16)
            all_bits = np.arange(65536, dtype=np.uint16)
            x, y = np.tile(all_bits, len(anchors)), np.repeat(anchors, len(all_bits))
            z = np.empty_like(x)
            for i in range(0, len(x), 512):
                add(x.ctypes.data+2*i, y.ctypes.data+2*i, z.ctypes.data+2*i, 512)
            def bf16(array): return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
            want = bf16(x) + bf16(y)
            invalid = want.isnan().numpy()
            # Torch CPU vector/scalar kernels need not agree on NaN payloads.
            np.testing.assert_array_equal(z[invalid], 0x7fc0)
            np.testing.assert_array_equal(z[~invalid], want.view(torch.int16).numpy().view(np.uint16)[~invalid])
            tail = np.array([0xffff, 0xffff, 0xffff], np.uint16)
            add(x.ctypes.data, y.ctypes.data, tail.ctypes.data, 1)
            np.testing.assert_array_equal(tail, [0, 0, 0xffff])
            exact = np.empty(len(all_bits), np.uint32)
            for i in range(0, len(all_bits), 256):
                widen(all_bits.ctypes.data + 2*i, exact.ctypes.data + 4*i)
            np.testing.assert_array_equal(exact, all_bits.astype(np.uint32) << 16)
            begin, step, finish = lib.bf16_column_sum_begin, lib.bf16_column_sum_step, lib.bf16_column_sum_finish
            begin.argtypes = finish.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            step.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_uint32]*6
            dy = np.full((2, 5, 7, 64), 0x7f81, np.uint16)  # poison halos and pads
            data = torch.arange(2*3*5*3).reshape(2,3,5,3).remainder(17).sub(8).to(torch.bfloat16)
            dy[:, :3, :5, :3] = data.view(torch.int16).numpy().view(np.uint16)
            accum = np.zeros(64, np.uint32)
            begin(accum.ctypes.data, 64)
            for start in range(0, 70, 32):
                step(dy.ctypes.data+128*start, accum.ctypes.data, 64, min(32,70-start), start, 7,3,5)
            finish(accum.ctypes.data, 3)
            np.testing.assert_array_equal(accum.view(np.uint16)[:3], data.sum((0,1,2)).view(torch.int16).numpy().view(np.uint16))
            self.assertEqual(accum.view(np.uint16)[3], 0)

            # Sharding channels must not turn this into an unordered row
            # subtotal: both old and pair-shard folds see +large,-large,+1.
            dy=np.zeros((256,64),np.uint16)
            dy[[0,8,9],0]=[0x4d00,0xcd00,0x3f80]
            old=np.zeros(64,np.uint32)
            pair=np.ascontiguousarray(dy[:,:2])
            ordered=np.zeros(2,np.uint32)
            for start in range(0,256,32):
                step(dy[start:].ctypes.data,old.ctypes.data,64,32,start,0,0,0)
                step(pair[start:].ctypes.data,ordered.ctypes.data,2,32,start,0,0,0)
            np.testing.assert_array_equal(ordered,old[:2])
            self.assertEqual(ordered[0],0x3f800000)
