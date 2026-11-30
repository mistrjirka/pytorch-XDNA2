"""Cross-language copy-plan and byte-tap properties (no IRON or backend import)."""
from itertools import product, zip_longest
from math import prod
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
import unittest

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'xdna_train/_designs'))
from copy_engine import MAX_DIM, MAX_ITER, MAX_STEP, copy_engine, paired_taps
from dma_program import ProgramDma
from program_catalogue import CopyRequest, ProgramRequest
from row_copy import MultiRowCopy, RowCopy
from shared_program import place_program
from test_dma_program import DmaProgramTest as _DmaProgramTest, NativeDirection, tile

setup_dma_mock = _DmaProgramTest.setUp
del _DmaProgramTest


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    cpp = tmp_path_factory.mktemp('rowcopy')/'plan.cc'
    cpp.write_text(r'''
#include "row_copy.h"
#include <iostream>
int main() {
  int cases; std::cin>>cases;
  while(cases--) {
    int n; int64_t src,dst,w,nr,ss,ts; size_t bytes;
    std::cin>>bytes>>n;
    row_copy::Plan plan{bytes,bytes,{}};
    try {
      for(int j=0;j<n;++j) {
        bool envelope; std::cin>>envelope>>src>>dst>>w>>nr>>ss>>ts;
        row_copy::Plan part{bytes,bytes,{}};
        if(envelope)part.add_owned_envelope(src,dst,w,nr,ss,ts);
        else part.add(src,dst,w,nr,ss,ts);
        plan.append(part);
      }
      std::cout<<plan.copy_description()<<'\n';
    } catch(const std::invalid_argument&) { std::cout<<"unsupported\n"; }
  }
}
''')
    binary = cpp.with_suffix('')
    subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                    '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)], check=True, timeout=120)
    return binary


def expand(tap):
    offset, length, dims = tap
    if dims is None:
        yield from range(offset,offset+length,4)
    else:
        assert 1 <= len(dims) <= 4
        assert prod(n for n,_ in dims[-3:]) == length
        assert all(s > 0 for _,s in dims)
        assert all(s % 4 == 0 and s < MAX_STEP for _,s in dims[:-1])
        assert dims[-1][0] % 4 == 0
        assert dims[-1][0] // 4 <= MAX_DIM
        assert all(n <= MAX_DIM for n,_ in dims[-3:-1])
        assert len(dims) < 4 or dims[0][0] <= MAX_ITER
        axes = (*dims[:-1],(dims[-1][0]//4,4))
        for indices in product(*(range(n) for n,_ in axes)):
            yield offset + sum(i*s for i,(_,s) in zip(indices,axes))


def reference(rects):
    for envelope,a,b,width,count,s,t in rects:
        if envelope:
            width = ((width + a%4 + 3)//4)*4
            a,b = a//4*4,b//4*4
        for i in range(count):
            for d in range(0,width,4):
                yield a+i*s+d,b+i*t+d


def test_merged_patterns_expand_to_exact_original_copy_order(native):
    rng = random.Random(485)
    cases = []
    for _ in range(50):
        rects = []
        for __ in range(rng.randrange(18,100)):
            w = 4*rng.randrange(1,33)
            rects.append((0,4*rng.randrange(0,1000),4*rng.randrange(0,1000),w,rng.randrange(1,12),
                          w+4*rng.randrange(0,16),w+4*rng.randrange(0,16)))
        cases.append((16384,rects))
    regular = [(0,i*4096+j*128,k*8192+j*256,20,3,24,32)
               for i,k in zip(range(11),range(11)) for j in range(7)]
    cases += [(1<<18,regular), (1<<20,[(0,0,0,700004,1,700004,700004)]),
              (1<<20,[(0,0,0,4,26001,32,24)]),
              (1<<24,[(0,0,0,8,3,1<<21,1<<22)]),
              (128,[(1,2,6,8,4,16,20)]), (128,[(1,4,6,8,1,8,8)])]
    text = str(len(cases))+'\n'+'\n'.join(f'{size} {len(rs)}\n'+'\n'.join(' '.join(map(str,r)) for r in rs)
                                         for size,rs in cases)
    result = subprocess.run([str(native)], input=text, text=True, capture_output=True, check=True,timeout=30)
    descriptors = result.stdout.splitlines()
    assert len(descriptors) == len(cases)
    assert descriptors[-1] == 'unsupported'
    assert len(list(RowCopy(descriptors[-6]).patterns())) == 1
    assert len(next(RowCopy(descriptors[-6]).patterns())[2]) == 4
    sentinel = object()
    for (_,rects), desc in zip(cases[:-1],descriptors[:-1]):
        spec = RowCopy(desc)
        def actual(capacity):
            for a,b,axes in spec.patterns():
                for src,dst,iterations in paired_taps(a,b,axes,capacity):
                    assert src[1] == dst[1] <= capacity
                    assert iterations == (src[2][0][0] if src[2] and len(src[2]) == 4 else 1)
                    yield from zip_longest(expand(src),expand(dst),fillvalue=sentinel)
        for capacity in (1024,128*1024):
            assert all(a == b for a,b in zip_longest(actual(capacity),reference(rects),fillvalue=sentinel))


class TestCopyEpochs(unittest.TestCase):
    setUp = setup_dma_mock

    def test_wide_flat_cat_repeats_frame_chunks_across_batch(self):
        pitch = 1310720
        widths = (524288, 524288, 262144)
        capacity = 128 * 1024
        for rows in (16, 40, 64, 65):
            with self.subTest(rows=rows):
                self.aiex.dma_await_task.reset_mock()
                self.aie.dma_bd.reset_mock()
                spec = MultiRowCopy(f'cat,{rows},{pitch},0,' + ','.join(map(str, widths)))
                taps = list(spec.taps(capacity))
                assert len(taps) == 10 * ((rows + MAX_ITER - 1) // MAX_ITER)
                actual = []
                for src, dst, count in taps:
                    region = src[0] // (1 << 28)
                    for i in range(count):
                        actual.append((region, src[0] % (1 << 28) + i*widths[region],
                                       dst[0] + i*pitch, src[1]))
                    if count > 1:
                        assert src[2][0] == (count, widths[region])
                        assert dst[2][0] == (count, pitch)
                        assert prod(n for n, _ in src[2][1:]) == capacity
                expected = [(band, row*width + chunk, row*pitch + sum(widths[:band]) + chunk, capacity)
                            for band, width in enumerate(widths) for row in range(rows)
                            for chunk in range(0, width, capacity)]
                assert sorted(actual) == sorted(expected)
                # Parallel destination slices preserve the same copy, but
                # each independent shim now only visits its row shard.
                from row_copy import parallel_patterns
                shards=[shard for p in spec.patterns() for shard in parallel_patterns(*p)]
                split=[]
                for shard in shards:
                    for src,dst,count in spec.taps(capacity,patterns=(shard,)):
                        region=src[0]//(1<<28)
                        for i in range(count):
                            split.append((region,src[0]%(1<<28)+i*widths[region],dst[0]+i*pitch,src[1]))
                assert sorted(split)==sorted(expected)

    @staticmethod
    def single_column_copy(program,dma,spec):
        # Exercise the legacy epoch utility still used by other stages;
        # sharded row-copy IR is checked in check_a2_row_copy_ir.py.
        from copy_engine import CopyBlock, emit_copy_blocks
        from dma_program import DmaFrame

        def blocks():
            for a,b,axes in spec.patterns():
                for (sa,n,sd),(da,_,dd),count in paired_taps(a,b,axes,128*1024):
                    yield CopyBlock((DmaFrame('source',n,sa,dimensions=sd),),
                                    (DmaFrame('target',n,da,dimensions=dd),),n,count)
        emit_copy_blocks(program,dma,blocks(),stage='copy')

    def test_copy_queue_reserves_both_directions_and_fences_before_rewrite(self):
        placement = place_program((copy_engine(),))
        engine, = placement.engines
        request = ProgramRequest((CopyRequest(),))
        assert ProgramRequest.from_dict(request.to_dict()).engine_for('copy').name == 'copy'
        assert engine.prepare().kernels == ()
        assert placement.memory.stage('copy').frame('in').frame.frame_bytes == 128*1024
        program = SimpleNamespace(placement=placement, array=SimpleNamespace(
            shims=[None,tile(0)],memory=[None,SimpleNamespace(tile=tile(1),arena='arena',locks=list(range(12)))]))
        dma = ProgramDma()
        # 21 irregular pairs: sinks 12+9. Source parts are 4+4+4 and 7+2.
        spec = RowCopy('4096,4096'+''.join(f'xp{i*8},{i*12},1,4,4' for i in range(21)))
        self.single_column_copy(program,dma,spec)
        assert self.aiex.dma_await_task.call_count == 5
        assert self.aiex.dma_free_task.call_count == 5
        assert [len(c.args) for c in self.aiex.dma_free_task.call_args_list] == [1,1,4,1,4]
        assert not dma.resources._leases
        writes = [c.kwargs for c in self.aiex.npu_write32.call_args_list]
        lock = (1<<25) | (1<<20) | 0xC00A0
        assert writes[0] == {'address':lock,'value':1}
        assert writes[-1] == {'address':lock,'value':8}
        assert [w['value'] & 63 for w in writes[1:-1]] == [24,36,24,33]
        assert self.events[0] == self.events[-1] == 'npu_write32'
        open_epoch = ['npu_write32','npu_write32','dma_start_task','dma_start_task']
        fence = ['dma_await_task','dma_free_task']
        advance = fence + ['dma_start_task']
        assert self.events[1:-1] == open_epoch + advance*2 + fence + open_epoch + advance + fence
        assert [c.args[1] for c in self.aiex.dma_configure_task.call_args_list if c.kwargs['issue_token']] == [
            NativeDirection.S2MM, NativeDirection.MM2S, NativeDirection.MM2S,
            NativeDirection.S2MM, NativeDirection.MM2S]

    def test_large_flat_copy_reuses_one_iteration_bd_per_endpoint(self):
        placement = place_program((copy_engine(),))
        program = SimpleNamespace(placement=placement, array=SimpleNamespace(
            shims=[None,tile(0)],memory=[None,SimpleNamespace(tile=tile(1),arena='arena',locks=list(range(12)))]))
        span = 5*128*1024
        self.single_column_copy(program,ProgramDma(),RowCopy(f'{span},{span}xp0,0,{span//4},4,4'))
        assert self.aiex.dma_await_task.call_count == 1
        assert self.aie.next_bd.call_count == 0
        assert self.aiex.dma_configure_task.call_count == 4
        assert all(c.kwargs['repeat_count'] == 4 for c in self.aiex.dma_configure_task.call_args_list)
        tokens = [c for c in self.aiex.dma_configure_task.call_args_list if c.kwargs['issue_token']]
        assert len(tokens) == 1 and tokens[0].args[1] == NativeDirection.S2MM
