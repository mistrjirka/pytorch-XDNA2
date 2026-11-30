"""BF16 MSE tiled-row geometry, including the autoencoder scale."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
SOURCE=r'''
#include "bf16_mse_plan.h"
#include "loss_reduce_stream.h"
#include <cassert>
using namespace bf16_mse_plan;
int main(){
  Operation op{{16,3,128,128},false,{}};
  const int64_t wp=130, rows=16*130*130, stride=64, block=(rows+wp+1)*stride;
  window_inputs::RowStorage source{1,wp,rows,stride,block,wp+1,(wp+1)*stride,size_t(block*2)};
  auto f=make(op,source,std::nullopt);
  assert(f.partial0==2048*4 && f.stages.size()==130);
  assert(f.stages[0].tasks==16 && f.stages[0].reads[0].plan.copies[0].width==8);
  assert(f.stages[0].reads[1].plan.copies.size()==48);
  op.backward=true;auto b=make(op,source,source);
  assert(b.stages.size()==128 && b.stages[0].reads.size()==3);
  assert(b.stages[0].write.copies[0].width==8);
  window_inputs::RowStorage multi{1,5,25,128,4096,6,768,16384};
  const std::array<int64_t,4> odd_shape{1,129,3,3};
  const loss_reduce_stream::Rows blocked(odd_shape,multi,&multi,true), planar(odd_shape,multi,nullptr,true,true);
  assert(blocked.blocked() && blocked.args()=="--loss-reduce blocked,1,129,3,3,4096,4096,1");
  assert(planar.word_planar() && planar.args()=="--loss-reduce odd,1,129,3,3,128,5,4096,1");
  op.shape[3]=127;bool bad=false;try{make(op,source,source);}catch(const std::invalid_argument&){bad=true;}assert(bad);
}
'''
class BF16MSEPlan(unittest.TestCase):
    def test_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'plan.cc';out=Path(d)/'plan';src.write_text(SOURCE)
            subprocess.run(['g++','-std=c++17','-Wno-deprecated-declarations','-I',str(ROOT/'xdna_train/_native'),str(src),'-o',str(out)],check=True)
            subprocess.run([str(out)],check=True)
if __name__=='__main__':unittest.main()
