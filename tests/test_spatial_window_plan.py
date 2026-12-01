"""The native spatial schedule covers every valid tap without crossing its raster guard."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class SpatialWindowPlanTest(unittest.TestCase):
    def test_wave_replay_matches_tap_oracle(self):
        code=r'''
#include "spatial_window.h"
#include <cassert>
using namespace spatial_window;

void verify(Geometry g) {
  const auto plan=make(g,64,10240);
  assert(plan);
  const auto receptive_field=1+(g.kernel-1)*g.dilation;
  const auto out_h=(g.in_height+2*g.padding-receptive_field)/g.stride+1;
  const auto out_w=(g.in_width+2*g.padding-receptive_field)/g.stride+1;
  assert(plan->out_height==out_h && plan->out_width==out_w);
  const int64_t op=out_w+2, ip=g.in_width+2;
  const int64_t oa=(out_h+2)*op, ia=(g.in_height+2)*ip;
  int64_t group=0;
  for(int64_t wave=0; wave<plan->wave_count; ++wave) {
    const auto& w=plan->waves[wave];
    assert(w.groups>0 && w.groups<=kMaxWaveGroups);
    for(int64_t i=0; i<w.groups; ++i,++group)
      for(int64_t core=0; core<kRows*kColumns; ++core) {
        const auto anchor=w.base[core/kRows]+core%kRows*kLaneAdvance+i*plan->group_advance;
        assert(anchor>=0 && anchor+kWindow<=plan->read_rows);
        const auto first=group*kGroupRows+core*kTile;
        auto first_used=plan->input_rows, last_used=int64_t(0);
        for(int64_t t=0; t<kTile; ++t) {
          const auto pos=first+t, b=pos/oa, y=pos%oa/op-1, x=pos%op-1;
          if(b>=g.batch || y<0 || y>=out_h || x<0 || x>=out_w) continue;
          for(int64_t dy=0; dy<g.kernel; ++dy)
            for(int64_t dx=0; dx<g.kernel; ++dx) {
              const auto iy=y*g.stride+dy*g.dilation-g.padding, ix=x*g.stride+dx*g.dilation-g.padding;
              if(iy<0 || iy>=g.in_height || ix<0 || ix>=g.in_width) continue;
              const auto src=b*ia+(iy+1)*ip+ix+1;
              assert(anchor<=src && src<anchor+kWindow);
              first_used=std::min(first_used,src);
              last_used=std::max(last_used,src+1);
            }
        }
        const auto interval=tile_extent(*plan,first);
        if(g.dilation==1) assert(interval.begin==first_used && interval.end==last_used);
        else if(last_used) assert(interval.begin<=first_used && interval.end>=last_used);
      }
  }
  assert(group==plan->groups && group*kGroupRows>=g.batch*oa);
  const int64_t rows=plan->read_rows, lead=ip+1, stride=64;
  window_inputs::RowStorage source{1,ip,g.batch*ia,stride,(rows+1)*stride,lead,(lead+1)*stride,
                                  size_t((rows+1)*stride*2)};
  assert(plan->bind(source,32)==std::optional<size_t>(stride*2));
  source.bytes-=2;
  assert(!plan->bind(source,32));
  source.bytes+=2;
  assert(!plan->bind(source,65));
  source.strips=2;
  assert(!plan->bind(source,32));
}

int main() {
  for (const int64_t size:{13,29,63}) {
    verify({2,size,size,4,1,0});
    verify({2,size-3,size-3,4,1,3});
  }
  verify({2,20,16,5,2,4});
  verify({3,9,13,2,2,1});
  for(const int64_t rate:{2,4}) {
    verify({2,16,16,3,1,rate,rate});
    verify({2,24,24,3,1,rate,rate});
  }
  assert(!make({2,24,24,3,1,3,3},64,16384));
  assert(!make({2,13,13,4,1,4},64,16384));
  assert(!make({2,63,63,4,1,0},64,288));
  assert(!make({2,63,63,4,1,0},63,10240));
  assert(!make({1048575,1048575,1048575,1048575,1,1048574},64,10240));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'plan.cc'
            binary=path.with_suffix('')
            path.write_text(code)
            subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-O1','-fsanitize=undefined',
                            '-I'+str(ROOT/'xdna_train/_native'),str(path),'-o',str(binary)],check=True)
            subprocess.run([str(binary)],check=True,timeout=10)
