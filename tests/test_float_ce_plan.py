"""CPU checks of Float CE packet DMA geometry, no device runtime."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
SOURCE=r'''
#include "float_ce_plan.h"
#include <cassert>
using namespace float_ce_plan;
int main() {
  // Exhaust the legacy admission axes. Row count only affects monotonic
  // byte and counter limits, so check both ends of the legacy interval.
  for(auto mode:{Mode::LogSoftmax,Mode::LogSoftmaxBackward,Mode::NllForward,Mode::NllBackward})
    for(bool bf16:{false,true})for(bool weighted:{false,true})
      for(auto reduction:{Reduction::None,Reduction::Mean,Reduction::Sum})
        for(size_t classes=1;classes<=classes_per_frame;++classes) {
          Operation op{mode,1,classes,reduction,-100,weighted,std::nullopt,bf16};
          try { (void)chunks(op); } catch(const std::invalid_argument&) { continue; }
          for(size_t rows:{1,4096}) {
            op.rows=rows;
            assert(direct_log_softmax(op) || direct_nll(op));
          }
        }
  NllWeightLookup bounded(6000,4097), indexed(6000,16385);
  assert(bounded.tiles()==2 && bounded.sideband_bytes()==144000 && bounded.weight_bytes()==16388);
  assert(bounded.rescan_bytes()==288000 && bounded.bounded_join());
  assert(indexed.tiles()==5 && indexed.rescan_bytes()==720000 && !indexed.bounded_join());
  for(auto mode:{Mode::NllForward,Mode::NllBackward}) {
    Operation large{mode,2500,24577,Reduction::Mean,INT64_MIN,true};
    auto chosen=direct_nll(large);
    assert(chosen && chosen->indexed && chosen->scratch_bytes()==120000);
    assert(chosen->args().find("--nll-indexed 2500x24577x")==0);
    large.weighted=false;
    assert(!direct_nll(large));
  }
  auto short_rows=log_softmax_geometry(4097,5,false);
  assert(short_rows.reads()==2 && short_rows.rows_per_frame()==204);
  assert(short_rows.frames()==21 && short_rows.tail_rows()==17);
  assert(log_softmax_geometry(1,4096,false).reads()==2);
  assert(log_softmax_geometry(1,4097,false).reads()==3);
  assert(log_softmax_geometry(1,16385,false).reads()==3);
  assert(log_softmax_geometry(1,8192,true).reads()==2);
  assert(log_softmax_geometry(1,8193,true).reads()==3);
  auto log=chunks({Mode::LogSoftmax,3,5});
  assert(log.size()==3 && log[2].reads[0].argument==0 && log[2].reads[0].plan.copies[0].source==40);
  assert(log[2].writes[0].plan.copies[0].target==40);
  auto first=row_copy::bind_window(log[0].reads[0].plan),last=row_copy::bind_window(log[2].reads[0].plan);
  assert(first.plan.key()==last.plan.key() && first.source_offset==0 && last.source_offset==40);
  auto first_out=row_copy::bind_window(log[0].writes[0].plan),last_out=row_copy::bind_window(log[2].writes[0].plan);
  assert(first_out.plan.key()==last_out.plan.key() && last_out.target_offset==40);
  Operation f{Mode::NllForward,3,5,Reduction::Mean,-100,true};
  auto a=chunks(f); assert(a.size()==3 && a[1].carry && a[1].reads.size()==3);
  assert(a[1].reads[1].argument==1 && a[1].reads[1].plan.copies[0].source==8);
  assert(a[1].reads[2].argument==2 && a[2].writes.size()==2);
  Operation b{Mode::NllBackward,3,5,Reduction::Mean,-100,true};
  auto c=chunks(b);assert(c[0].reads.size()==5 && c[0].reads[4].argument==6);
  assert(c[2].writes[0].plan.copies[0].target==40);
  Operation bf{Mode::NllBackward,2,100,Reduction::Mean};bf.bf16=true;
  auto d=chunks(bf);assert(d[0].controls[7]&8);
  assert(d[0].reads[0].plan.copies[0].width==200 && d[0].writes[0].plan.copies[0].width==200);
  assert(d[0].reads[d[0].reads.size()-1].plan.source_bytes==4);
  bf.classes=99;bool odd=false;try{chunks(bf);}catch(const std::invalid_argument&){odd=true;}assert(odd);
  bool bad=false;try{chunks({Mode::LogSoftmax,1,129});}catch(const std::invalid_argument&){bad=true;}assert(bad);
}
'''
class FloatCEPlan(unittest.TestCase):
    def test_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'plan.cc';binary=Path(d)/'plan';source.write_text(SOURCE)
            subprocess.run(['g++','-std=c++17','-Wno-deprecated-declarations','-I',str(ROOT/'xdna_train/_native'),str(source),'-o',str(binary)],check=True)
            subprocess.run([str(binary)],check=True)
if __name__=='__main__':unittest.main()
