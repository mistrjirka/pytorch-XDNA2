"""Widened BatchNorm narrow plans (bn_gradient_plan.h): every 64-channel
chunk of a BatchNorm backward's mean/invstd gather folds into ONE widened
read / one multi-task loss / ONE write, with chunks that span several
128-channel source blocks read through per-block bases of a single bound
source allocation. Executed through the real float_loss frame evaluator
(float_loss_frame.h) with the planned DMA rectangles -- the shapes
ResNet18 trains (64..512 channels; 256/512 span several blocks and used to
throw "widened BatchNorm narrow needs one source block")."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
SOURCE=r'''
#include "bn_gradient_plan.h"
#include "float_loss_frame.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>
using Bytes=std::vector<uint8_t>;
void copy(const row_copy::Plan& plan,const Bytes& source,Bytes& target) {
  assert(source.size()>=plan.source_bytes && target.size()>=plan.target_bytes);
  for(const auto& r:plan.copies)for(int64_t i=0;i<r.count;++i)
    std::memcpy(target.data()+r.target+i*r.target_step,source.data()+r.source+i*r.source_step,size_t(r.width));
}
uint16_t bf16(float f){uint32_t u;std::memcpy(&u,&f,4);return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);}
// One executor's narrowed mean/invstd output for `channels` real channels:
// the per-64-channel chunks widen into one read/loss/write triple over the
// blocks' shared source allocation (chain_executor.inc's host_bn binds one
// sum-B buffer; per-block data sits at block*per_block).
void widened_narrow(size_t channels,size_t output,Bytes& result) {
  const size_t width=channels<=64?64:128, object=9216;
  const size_t blocks=(channels+width-1)/width, per_block=2*(width/64)*object;
  std::vector<bn_gradient_plan::Chunk> chunks;
  for(size_t first=0;first<channels;first+=64)
    chunks.push_back(bn_gradient_plan::chunk(channels,width,object,first,output));
  auto widened=bn_gradient_plan::widen_narrow_plans(std::move(chunks));
  // One widened plan: every chunk keeps exactly one read span and one write
  // span, all blocks gathered inside one source window.
  assert(widened.count==channels);
  assert(widened.read.copies.size()==(channels+63)/64);
  assert(widened.write.copies.size()==(channels+63)/64);
  assert(widened.read.source_bytes==blocks*per_block);
  const size_t frames=(channels+fp32_fold::values-1)/fp32_fold::values;
  assert(widened.read.target_bytes==frames*fp32_fold::frame);
  assert(widened.write.source_bytes==frames*fp32_fold::frame);
  // The spans carry the per-block base and the per-frame slots: chunk j's
  // values sit at block*per_block + (2*local+1)*object + (output==1?4096:4352)
  // and land at frame j/2, FP32 word 64 + 64*(j%2).
  for(size_t j=0;j<(channels+63)/64;++j) {
    const size_t first=64*j, block=first/width, local=(first%width)/64;
    const size_t count=std::min<size_t>(64,channels-first);
    assert(widened.read.copies[j].source==
           int64_t(block*per_block+(2*local+1)*object+(output==1?4096:4352)));
    assert(widened.read.copies[j].target==
           int64_t((j/2)*fp32_fold::frame+fp32_fold::value_offset+(j%2)*256));
    assert(widened.read.copies[j].width==int64_t(count*4));
    assert(widened.write.copies[j].source==
           int64_t((j/2)*fp32_fold::frame+(j%2)*128));
    assert(widened.write.copies[j].target==int64_t(first*2));
    assert(widened.write.copies[j].width==int64_t(count*2));
  }
  // One bound source: every block's saved values in a shared allocation.
  Bytes source(blocks*per_block,0x5a);
  for(size_t c=0;c<channels;++c) {
    float v=float(int(c%37)-18)+float(output)/64.f;
    const size_t first=64*(c/64), block=first/width, local=(first%width)/64;
    std::memcpy(source.data()+block*per_block+(2*local+1)*object+(output==1?4096:4352)+(c%64)*4,&v,4);
  }
  // One loss stream of `frames` tasks (host_bn's per-task narrow headers).
  Bytes in(frames*fp32_fold::frame,0), out(frames*fp32_fold::frame,0xff);
  for(size_t t=0;t<frames;++t) {
    auto* h=reinterpret_cast<uint32_t*>(in.data()+t*fp32_fold::frame);
    h[0]=1; h[1]=uint32_t(std::min<size_t>(fp32_fold::values,channels-t*fp32_fold::values));
  }
  copy(widened.read,source,in);
  for(size_t t=0;t<frames;++t)
    float_loss_frame::evaluate(reinterpret_cast<const uint32_t*>(in.data()+t*fp32_fold::frame),
                               reinterpret_cast<uint32_t*>(out.data()+t*fp32_fold::frame));
  result.assign(channels*2,0xff);
  copy(widened.write,out,result);
}
int main(){
  // ResNet18's BatchNorm backward channels: 64 and 128 stay one block and
  // one frame; 256 and 512 span two and four 128-channel blocks (this is
  // the widening the old one-source-block assertion rejected).
  for(size_t channels : {size_t(64),size_t(128),size_t(256),size_t(512)}) {
    for(size_t output=1;output<=2;++output) {
      Bytes result;
      widened_narrow(channels,output,result);
      for(size_t c=0;c<channels;++c) {
        uint16_t got;std::memcpy(&got,result.data()+2*c,2);
        assert(got==bf16(float(int(c%37)-18)+float(output)/64.f));
      }
    }
  }
  // A partial trailing chunk (200 = 3*64 + 8) still lands contiguously in
  // its 128-value frame; the last frame converts 72 values.
  for(size_t output=1;output<=2;++output) {
    Bytes result;
    widened_narrow(200,output,result);
    for(size_t c=0;c<200;++c) {
      uint16_t got;std::memcpy(&got,result.data()+2*c,2);
      assert(got==bf16(float(int(c%37)-18)+float(output)/64.f));
    }
  }
  // Empty and non-uniform chunk sets fail with named reasons.
  bool bad=false;
  try { (void)bn_gradient_plan::widen_narrow_plans({}); }
  catch(const std::invalid_argument& e) {
    bad=!std::strcmp(e.what(),"BatchNorm narrow has no 64-channel chunks");
  }
  assert(bad);
  {
    auto a=bn_gradient_plan::chunk(128,128,9216,0,1);
    auto b=bn_gradient_plan::chunk(128,128,4608,64,1);
    bad=false;
    try { (void)bn_gradient_plan::widen_narrow_plans({a,b}); }
    catch(const std::invalid_argument& e) {
      bad=!std::strcmp(e.what(),"widened BatchNorm narrow needs uniform plan allocations");
    }
    assert(bad);
  }
}
'''
class BnWidenNarrowPlan(unittest.TestCase):
    def test_widened_blocks_and_frames(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'widen.cc';out=Path(d)/'widen';src.write_text(SOURCE)
            subprocess.run(['g++','-std=c++20','-O1','-Wno-deprecated-declarations',
                            '-I',str(ROOT/'xdna_train/_native'),'-I',str(ROOT/'xdna_train/_designs'),
                            str(src),'-o',str(out)],check=True)
            subprocess.run([str(out)],check=True)
if __name__=='__main__':unittest.main()
