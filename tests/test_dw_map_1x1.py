"""Host checks for the six-column dW map and permanent BF16 G ABI."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))
from dma_program import DmaFrame
from dw_flat_output import MAP_ITER, MapOutput, MapSchedule


def test_map_geometry_and_adam_g_abi(tmp_path):
    cpp = tmp_path / 'map.cpp'
    cpp.write_text(r'''
#include "dw_execution.h"
#include <cassert>
#include <set>
int main() {
  auto c = dw_operand_geometry::map_rows({{257,70001,1,1},{257,4101,1,1},{4101,70001,1,1},1,0,false});
  assert(c == 257);
  const dw_stream::Map1x1 wide(*c,70001,4101);
  assert(wide.input_passes()==183 && wide.output_passes()==33);
  assert(wide.padded_cin()==70016 && wide.gradient_chunks()==33*1094*8);
  const dw_stream::Map1x1 map(4097,385,129);
  assert(map.groups()==5 && map.input_passes()==2 && map.output_passes()==2);
  assert(map.group_task_count(128,128)==1 && map.group_task_count(1024,128)==5);
  assert(dw_stream::describe(map,true,true).first=="map1x1_r4097_c385_d129_G_B");
  bool rejected=false;
  try { map.group_task_count(dw_stream::kMaxDirectRowStride,128); }
  catch(const std::invalid_argument&) { rejected=true; }
  assert(rejected);
  assert(map.word(0,0)==0 && map.word(1,0)==8 && map.word(0,1)==1);
  assert(map.word(32,0)==1024 && map.word(64,0)==8192 && map.word(0,32)==2048);
  assert(map.word(384,0)==dw_stream::Map1x1::pass_values);
  assert(map.word(0,128)==2*dw_stream::Map1x1::pass_values);
  std::set<int64_t> unique;
  for(int64_t co=0; co<256; ++co) for(int64_t ci=0; ci<512; ++ci) {
    const auto compact=map.gradient_byte(ci,co), state=map.gradient_byte(ci,co,true);
    assert(state==compact/2048*10240+2048+compact%2048);
    unique.insert(compact);
  }
  assert(unique.size()==512*256 && *unique.rbegin()==512*256*2-2);
  const dw_stream::BiasSum sum(129);
  assert(sum.output_bytes()==512 && sum.offset_bytes(1)==256);
  assert(sum.attach({"pass","--ci-pass 0"}).second=="--ci-pass 0 --bias-channels 129");
}
''')
    target = tmp_path / 'map'
    subprocess.run(['c++', '-std=c++17', '-I' + str(ROOT / 'xdna_train/_native'), str(cpp), '-o', str(target)], check=True)
    subprocess.run([str(target)], check=True)


def test_group_iteration_preserves_fp32_accumulation_and_bf16_drain():
    from itertools import product
    from struct import pack, unpack

    def fp32(x):
        return unpack('<f', pack('<f', x))[0]

    def narrow(x):
        word, = unpack('<I', pack('<f', x))
        return ((word + 0x7fff + ((word >> 16) & 1)) >> 16) & 0xffff

    def steps(frames):
        for (xa, _, xs), (da, _, ds) in frames:
            for it in range(xs[0][0]):
                for step in range(xs[-2][0]):
                    x = xa + it*xs[0][1] + step*xs[-2][1]
                    d = da + it*ds[0][1] + step*ds[1][1]
                    yield x, d, d+ds[-2][1]

    def evaluate(order):
        accum = [0.0, 0.0]
        for x, d0, d1 in order:
            for row in range(16):
                a = (2.0**22, 1.0, -2.0**22, 0.25)[(x//64+row)&3]
                for half, d in enumerate((d0,d1)):
                    b = (1.0, -0.5, 0.25)[(d//64+row)%3]
                    accum[half] = fp32(accum[half] + a*b)
        return tuple((pack('<f',x), narrow(x)) for x in accum)

    for panel, co, col in product((0,1024), range(2), range(2)):
        schedule=MapSchedule(2051,MapOutput(128,129,False,panel))
        old=list(steps(schedule.inputs(co,0,col,1,g) for g in range(schedule.groups)))
        new=list(steps(schedule.group_inputs(co,0,col,g,n,s) for g,n,s in schedule.group_waves()))
        assert new==old  # stronger than the arithmetic oracle: identical kernel operands in order
        assert evaluate(new)==evaluate(old)

    # Single-group CI iteration also preserves each output tile's input
    # stream and worker reset/narrow boundary across a full stripe and tail.
    for panel in (0,384):
        schedule=MapSchedule(8,MapOutput(25088,4096,False,panel))
        assert schedule.iterated
        for pitch in (4,6):
            ci=6
            for count in (MAP_ITER,5):
                old=[list(steps([schedule.input_run(2,ci+i*pitch,1,pitch)])) for i in range(count)]
                run=schedule.input_run(2,ci,count,pitch)
                flattened=list(steps([run]))
                width=len(old[0])
                new=[flattened[i:i+width] for i in range(0,len(flattened),width)]
                assert new==old
                assert [evaluate(tile) for tile in new]==[evaluate(tile) for tile in old]
                ci+=pitch*count


def test_dma_map_schedule_tiles_entire_cartesian_product():
    for rows in (1, 1025, 2051):
        for state in (False, True):
            out = MapOutput(25089, 129, state)
            schedule = MapSchedule(rows, out)
            all_tiles = set()
            for co, ci, count in schedule.waves(bias=True):
                for column in range(6):
                    n = schedule.column_passes(ci, count, column)
                    if not n:
                        continue
                    for group in range(schedule.groups):
                        (x, xl, xd), (d, dl, dd) = schedule.inputs(co, ci, column, n, group)
                        DmaFrame(None, xl, x, dimensions=xd)
                        DmaFrame(None, dl, d, dimensions=dd)
                        assert x // (1024 * 64) == group * out.ci_chunks + 6 * ci + column
                        assert d // (1024 * 64) == 2 * (group * out.co_blocks + co)
                        assert dd[0] == (n, 0)
                        assert dd[3] == (16 * 64, 1)
                    at, dims = out.drain(co, ci, column, n)
                    DmaFrame(None, 8192, at, dimensions=dims)
                    for repeat in range(n):
                        tile = (co, 6 * (ci + repeat) + column)
                        assert tile not in all_tiles
                        all_tiles.add(tile)
            assert len(all_tiles) == out.co_blocks * out.ci_chunks
            limit = MAP_ITER if rows <= 1024 else 1
            assert len(list(schedule.waves())) == out.co_blocks * ((schedule.ci_passes + limit - 1) // limit)
