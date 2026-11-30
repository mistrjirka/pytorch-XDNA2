"""Device FP32 fold and rank-zero scalar plans, executed through the float_loss
frame evaluator with their planned DMA rectangles (fp32_fold.h, scalar_fold_plan.h)."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
SOURCE=r'''
#include "scalar_fold_plan.h"
#include "bn_gradient_plan.h"
#include "float_loss_frame.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
using Bytes=std::vector<uint8_t>;
void copy(const row_copy::Plan& plan,const Bytes& source,Bytes& target) {
  assert(source.size()>=plan.source_bytes && target.size()>=plan.target_bytes);
  for(const auto& r:plan.copies)for(int64_t i=0;i<r.count;++i)
    std::memcpy(target.data()+r.target+i*r.target_step,source.data()+r.source+i*r.source_step,size_t(r.width));
}
template<class Buffer>
void run(const std::vector<fp32_fold::Stage<Buffer>>& stages,std::map<Buffer,Bytes>& buffers) {
  for(const auto& stage:stages) {
    Bytes in(stage.tasks*fp32_fold::frame),out(stage.tasks*fp32_fold::frame,0);
    std::memcpy(in.data(),stage.controls.data(),in.size());
    for(const auto& read:stage.reads)copy(read.plan,buffers.at(read.source),in);
    for(size_t j=0;j<stage.tasks;++j)
      float_loss_frame::evaluate(reinterpret_cast<const uint32_t*>(in.data()+j*fp32_fold::frame),
                                 reinterpret_cast<uint32_t*>(out.data()+j*fp32_fold::frame));
    copy(stage.write,out,buffers.at(stage.destination));
  }
}
float as_float(const Bytes& b){float f;std::memcpy(&f,b.data(),4);return f;}
uint16_t bf16(float f){uint32_t u;std::memcpy(&u,&f,4);return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);}
Bytes scalar(float f){Bytes b(4096,0);std::memcpy(b.data(),&f,4);return b;}
int main(){
  using namespace scalar_fold_plan;
  // a + b: one FP32 rounding.
  {
    std::map<Buffer,Bytes> m{{Buffer::Input0,scalar(1.f)},{Buffer::Input1,scalar(std::ldexp(1.f,-24))},
                             {Buffer::Partial,Bytes(4096)},{Buffer::Result,Bytes(4096,0xff)}};
    run(make({Kind::Add},1),m);
    assert(as_float(m[Buffer::Result])==1.f+std::ldexp(1.f,-24));
    m[Buffer::Input1]=scalar(std::ldexp(3.f,-24));run(make({Kind::Add},1),m);
    assert(as_float(m[Buffer::Result])==1.f+std::ldexp(3.f,-24));
  }
  // FP32 x / n, rounded once to BF16 (the high half of the written word is 0).
  {
    const float x=1234.567f;
    std::map<Buffer,Bytes> m{{Buffer::Input0,scalar(x)},{Buffer::Partial,Bytes(4096)},{Buffer::Result,Bytes(4096,0xff)}};
    run(make({Kind::Divide},49152),m);
    uint16_t got[2];std::memcpy(got,m[Buffer::Result].data(),4);
    assert(got[0]==bf16(x/49152.f) && got[1]==0);
  }
  // BF16 x / n widens exactly first; its upper two bytes are ignored.
  {
    Bytes in(4096,0x5a);const uint16_t one=0x3f80;std::memcpy(in.data(),&one,2);
    std::map<Buffer,Bytes> m{{Buffer::Input0,in},{Buffer::Partial,Bytes(4096)},{Buffer::Result,Bytes(4096,0xff)}};
    Operation op{Kind::Divide,true};auto stages=make(op,3);assert(stages.size()==2);
    run(stages,m);uint16_t got;std::memcpy(&got,m[Buffer::Result].data(),2);
    assert(got==bf16(1.f/3.f));
  }
  // A multi-level fold of 4096 partials (two 16-frame stages, then one).
  {
    enum class B{Values,Partial,Result};
    const size_t n=4096;Bytes values(n*4);float sum=0;
    for(size_t i=0;i<n;++i){const float v=float((i*37)%101)/8.f;std::memcpy(values.data()+i*4,&v,4);}
    std::vector<fp32_fold::Stage<B>> stages;
    fp32_fold::reduce(stages,n,{uint32_t(n),true},B::Values,B::Partial,B::Result);
    assert(stages.size()==3 && stages[0].tasks==16 && stages[2].tasks==1);
    for(size_t first=0;first<n;first+=128){float part=0;for(size_t i=first;i<first+128;++i){float v;std::memcpy(&v,values.data()+i*4,4);part+=v;}sum+=part;}
    std::map<B,Bytes> m{{B::Values,values},{B::Partial,Bytes(fp32_fold::partial_bytes(n))},{B::Result,Bytes(4)}};
    run(stages,m);uint16_t got;std::memcpy(&got,m[B::Result].data(),2);
    assert(got==bf16(sum/float(n)));
    std::vector<fp32_fold::Stage<B>> total;
    fp32_fold::reduce(total,n,{1,false},B::Values,B::Partial,B::Result);
    m[B::Values]=values;run(total,m);assert(as_float(m[B::Result])==sum);
  }
  // BatchNorm's two FP32 coefficient arrays, across blocks and a short tail.
  for(size_t channels : {size_t(64),size_t(130),size_t(256)}) {
    const size_t width=channels<=64?64:128, object=9216;
    for(size_t output=1;output<=2;++output) {
      std::vector<Bytes> blocks((channels+width-1)/width,Bytes(2*(width/64)*object));
      for(size_t c=0;c<channels;++c) {
        float v=float(int(c%31)-15)+float(output)/128.f;
        size_t off=(2*((c%width)/64)+1)*object+(output==1?4096:4352)+(c%64)*4;
        std::memcpy(blocks[c/width].data()+off,&v,4);
      }
      Bytes result(channels*2,0xff);
      for(size_t c=0;c<channels;c+=64) {
        auto p=bn_gradient_plan::chunk(channels,width,object,c,output);
        Bytes in(4096),out(4096);auto* h=reinterpret_cast<uint32_t*>(in.data());h[0]=1;h[1]=p.count;
        copy(p.read,blocks[p.block],in);
        float_loss_frame::evaluate(h,reinterpret_cast<uint32_t*>(out.data()));
        copy(p.write,out,result);
      }
      for(size_t c=0;c<channels;++c) {
        uint16_t got;std::memcpy(&got,result.data()+2*c,2);
        assert(got==bf16(float(int(c%31)-15)+float(output)/128.f));
      }
    }
  }
  // Owned work exists only for an unmet, conv-produced BN save demand.
  for(int channels : {2,30,32,62,64,66,126,128}) {
    assert(bn_gradient_plan::needs_owned_coefficient(false,true,true,channels,channels,true));
    assert(!bn_gradient_plan::needs_owned_coefficient(true,true,true,channels,channels,true));
    assert(!bn_gradient_plan::needs_owned_coefficient(false,true,false,channels,channels,true));
    assert(!bn_gradient_plan::needs_owned_coefficient(false,true,true,channels,channels,false));
    assert(!bn_gradient_plan::needs_owned_coefficient(false,true,true,channels,channels+2,true));
  }
  for(int channels : {0,1,31,33,129,130}) {
    assert(!bn_gradient_plan::needs_owned_coefficient(false,true,true,channels,channels,true));
    bool rejected=false;
    try { (void)bn_gradient_plan::saved_to_backward(size_t(channels),9216); }
    catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  // Forward saves are rounded for observable outputs, but the backward
  // coefficient object must receive the exact FP32 pairs and no other bytes.
  for(size_t channels : {size_t(2),size_t(30),size_t(32),size_t(62),size_t(64),size_t(66),size_t(126),size_t(128)}) {
    constexpr size_t object=9216;
    Bytes saved(object,0x5a), backward(object,0x7f);
    for(size_t output=1;output<=2;++output) {
      Bytes observed(channels*2,0xff);
      for(size_t first=0;first<channels;first+=64) {
        auto p=bn_gradient_plan::saved_chunk(channels,object,first,output);
        for(size_t i=0;i<64;++i) {
          float v=float(int(first+i)-29)/17.f+float(output)/512.f;
          const size_t at=1024+(first/64)*512+(output-1)*256+i*4;
          std::memcpy(saved.data()+at,&v,4);
        }
        Bytes in(4096), out(4096);
        auto* h=reinterpret_cast<uint32_t*>(in.data());h[0]=1;h[1]=p.count;
        copy(p.read,saved,in);
        float_loss_frame::evaluate(h,reinterpret_cast<uint32_t*>(out.data()));
        copy(p.write,out,observed);
      }
      for(size_t c=0;c<channels;++c) {
        uint16_t got;std::memcpy(&got,observed.data()+2*c,2);
        assert(got==bf16(float(int(c)-29)/17.f+float(output)/512.f));
      }
    }
    if(channels%64) {
      Bytes padded(object,0);
      copy(bn_gradient_plan::saved_to_backward(channels,object),saved,padded);
      const size_t physical=channels<=64?64:128;
      for(size_t first=0;first<physical;first+=64)for(size_t field=0;field<2;++field)
        for(size_t lane=0;lane<64;++lane)for(size_t byte=0;byte<4;++byte) {
          const size_t at=1024+(first/64)*512+field*256+lane*4+byte;
          assert(padded[at]==(first+lane<channels?saved[at]:0));
        }
      copy(bn_gradient_plan::saved_to_backward(physical,object),padded,backward);
    } else copy(bn_gradient_plan::saved_to_backward(channels,object),saved,backward);
    for(size_t byte=0;byte<object;++byte) {
      const size_t physical=channels<=64?64:128;
      if(byte<1024 || byte>=1024+physical*8)assert(backward[byte]==0x7f);
      else {
        const size_t at=byte-1024,group=at/512,within=at%512,lane=(within%256)/4;
        assert(backward[byte]==(group*64+lane<channels?saved[byte]:0));
      }
    }
  }
  bool bad=false;try{make({Kind::Divide},0);}catch(const std::invalid_argument&){bad=true;}assert(bad);
  bad=false;try{fp32_fold::check({3,false});}catch(const std::invalid_argument&){bad=true;}assert(bad);
  assert(!exact_divisor(2.5) && !exact_divisor(0) && *exact_divisor(49152.0)==49152u && !exact_divisor(double(1<<25)));
}
'''
class FP32FoldPlan(unittest.TestCase):
    def test_frames(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'fold.cc';out=Path(d)/'fold';src.write_text(SOURCE)
            subprocess.run(['g++','-std=c++20','-O1','-Wno-deprecated-declarations','-I',str(ROOT/'xdna_train/_native'),
                            '-I',str(ROOT/'xdna_train/_designs'),str(src),'-o',str(out)],check=True)
            subprocess.run([str(out)],check=True)
if __name__=='__main__':unittest.main()
