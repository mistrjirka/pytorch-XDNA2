"""Host execution of old and tiled convolution-bias frame/DMA schedules."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include "conv_bias_plan.h"
#include "fixtures/conv_bias_plan_legacy.h"
#include "float_loss_frame.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
using Bytes=std::vector<uint8_t>;
using B=conv_bias_plan::Buffer;
void copy(const row_copy::Plan& plan,const Bytes& src,Bytes& dst,size_t so=0,size_t to=0) {
  for(const auto& r:plan.copies)for(int64_t i=0;i<r.count;++i) {
    assert(so+r.source+i*r.source_step+r.width<=src.size());
    assert(to+r.target+i*r.target_step+r.width<=dst.size());
    std::memcpy(dst.data()+to+r.target+i*r.target_step,src.data()+so+r.source+i*r.source_step,r.width);
  }
}
uint16_t value(size_t ch,size_t pix) {
  static constexpr uint16_t bits[]={0x3f80,0xbf80,0x3c00,0xbc00,0x4b00,0xcb00,0x0080,0x8000,0x3f81};
  return bits[(ch*11+pix*7+(pix/127))%9];
}
uint16_t oracle(size_t ch,size_t pixels) {
  std::vector<uint32_t> x;
  for(size_t first=0;first<pixels;first+=128) {
    uint32_t sum=0;
    for(size_t i=first;i<std::min(pixels,first+128);++i)
      sum=float_loss_bits::add(sum,uint32_t(value(ch,i))<<16);
    x.push_back(sum);
  }
  while(x.size()>1) {
    std::vector<uint32_t> next;
    for(size_t first=0;first<x.size();first+=128) {
      uint32_t sum=0;
      for(size_t i=first;i<std::min(x.size(),first+128);++i)sum=float_loss_bits::add(sum,x[i]);
      next.push_back(sum);
    }
    x=std::move(next);
  }
  return fp32_bf16_bits::narrow(x[0]);
}
void check(int64_t c,int64_t b,int64_t h,int64_t w,bool legacy) {
  std::array<int64_t,4> shape{b,c,h,w};
  int64_t stride=c<=64?64:128, blocks=(c+stride-1)/stride, wp=w+2, rows=b*(h+2)*wp;
  int64_t block_stride=(rows+wp+1)*stride;
  window_inputs::RowStorage r{1,wp,rows,stride,block_stride,wp+1,(wp+1)*stride,size_t(blocks*block_stride*2)};
  auto p=conv_bias_plan::make(shape,r); const size_t pixels=b*h*w;
  std::map<B,Bytes> buffers{{B::Rows,Bytes(r.bytes,0xff)},{B::Values,Bytes(p.values_bytes)},
      {B::Partial0,Bytes(p.partial_bytes)},{B::Partial1,Bytes(p.partial_bytes)},
      {B::Sums,Bytes(p.sums_bytes)},{B::Result,Bytes(p.result_bytes,0xcc)}};
  for(int64_t ib=0;ib<b;++ib)for(int64_t y=0;y<h;++y)for(int64_t x=0;x<w;++x)for(int64_t ch=0;ch<c;++ch) {
    const uint16_t v=value(ch,(ib*h+y)*w+x);
    std::memcpy(buffers[B::Rows].data()+row_copy::pixel(r,shape,ib,ch,y,x),&v,2);
  }
  Bytes controls(p.controls.size()*4);std::memcpy(controls.data(),p.controls.data(),controls.size());
  Bytes in(16*fp32_fold::frame,0xa5),out(16*fp32_fold::frame,0x5a);
  std::set<std::string> keys;
  for(const auto& s:p.stages) {
    keys.insert(s.headers.plan.key());keys.insert(s.input.plan.key());keys.insert(s.output.plan.key());
    // Match the four actual bindings: header DMA, payload DMA, compute, output DMA.
    copy(s.headers.plan,controls,in,s.headers.source_offset,s.headers.target_offset);
    copy(s.input.plan,buffers.at(s.source),in,s.input.source_offset,s.input.target_offset);
    for(size_t j=0;j<s.tasks;++j)float_loss_frame::evaluate((const uint32_t*)(in.data()+j*fp32_fold::frame),(uint32_t*)(out.data()+j*fp32_fold::frame));
    copy(s.output.plan,out,buffers.at(s.destination),s.output.source_offset,s.output.target_offset);
  }
  for(int64_t ch=0;ch<c;++ch) {
    uint16_t got;std::memcpy(&got,buffers[B::Result].data()+ch*2,2);assert(got==oracle(ch,pixels));
  }
  if(legacy) {
    namespace old=legacy_conv_bias_plan;
    auto q=old::make(shape,r);
    std::map<old::Buffer,Bytes> data{{old::Buffer::Rows,buffers[B::Rows]},{old::Buffer::Values,Bytes(q.values_bytes)},
      {old::Buffer::Partial0,Bytes(q.partial_bytes)},{old::Buffer::Partial1,Bytes(q.partial_bytes)},
      {old::Buffer::Sums,Bytes(q.sums_bytes)},{old::Buffer::Result,Bytes(q.result_bytes)}};
    for(const auto& s:q.stages) {
      Bytes oldin(s.tasks*fp32_fold::frame),oldout(s.tasks*fp32_fold::frame);
      std::memcpy(oldin.data(),s.controls.data(),oldin.size());copy(s.read,data.at(s.source),oldin);
      for(size_t j=0;j<s.tasks;++j)float_loss_frame::evaluate((const uint32_t*)(oldin.data()+j*fp32_fold::frame),(uint32_t*)(oldout.data()+j*fp32_fold::frame));
      copy(s.write,oldout,data.at(s.destination));
    }
    assert(data[old::Buffer::Result]==buffers[B::Result]);
  }
  assert(p.values_bytes==64*128*4);
  std::cout<<c<<" channels "<<pixels<<" pixels stages="<<p.stages.size()<<" copy_keys="<<keys.size()<<"\n";
  assert(keys.size()<256);
}
int main(){
  check(64,2,16,16,true);check(130,1,2,3,true);check(2,1,1,1,true);check(64,1,1,257,true);
  check(32,8,96,96,false);check(64,8,24,24,false);check(64,8,128,128,false);
  window_inputs::RowStorage rows{1,3,9,64,1024,4,256,2048};
  bool rejected=false;try{conv_bias_plan::make({1,3,1,1},rows);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  rows.strips=2;rejected=false;try{conv_bias_plan::make({1,64,1,1},rows);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  rejected=false;try{conv_bias_plan::make({1,2,1,INT64_MAX},rows);}catch(const std::overflow_error&){rejected=true;}assert(rejected);
  // A valid huge raster exceeds the existing 256 MiB header capacity. It
  // must decline before constructing millions of stages or allocating BOs.
  const int64_t w=9000000,wp=w+2,raster=3*wp,block=(raster+wp+1)*64;
  window_inputs::RowStorage huge{1,wp,raster,64,block,wp+1,(wp+1)*64,size_t(block*2)};
  rejected=false;try{conv_bias_plan::make({1,2,1,w},huge);}catch(const std::invalid_argument& e){rejected=std::string(e.what()).find("controls exceed")!=std::string::npos;}assert(rejected);
  rows.strips=1;rows.bytes=512;rejected=false;
  try{conv_bias_plan::make({1,64,1,1},rows);}catch(const std::invalid_argument& e){rejected=std::string(e.what()).find("physical allocation")!=std::string::npos;}assert(rejected);
}
'''

class ConvBiasPlan(unittest.TestCase):
    def test_runtime_declares_and_binds_each_reused_frame_in_order(self):
        source=(ROOT/'xdna_train/_native/conv_bias_execution.inc').read_text()
        lower=source[source.index('  void lower()'):source.index('  bool load_programs()')]
        self.assertLess(lower.index('stage.headers.plan.key()'),lower.index('stage.input.plan.key()'))
        self.assertLess(lower.index('stage.input.plan.key()'),lower.index('stage.key()'))
        self.assertLess(lower.index('stage.key()'),lower.index('stage.output.plan.key()'))
        bind=source[source.index('  bool bind()'):source.index('  void results()')]
        for endpoint in ('s.headers.source_offset','s.headers.target_offset','s.input.source_offset',
                         's.input.target_offset','s.output.source_offset','s.output.target_offset'):
            self.assertIn(endpoint,bind)
        self.assertNotIn('sync(frame_input)',source)

    def test_frames(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'bias.cc'; out=Path(d)/'bias'; src.write_text(SOURCE)
            subprocess.run(['g++','-std=c++20','-O2','-I',str(ROOT/'tests'),'-I',str(ROOT/'xdna_train/_native'),
                            '-I',str(ROOT/'xdna_train/_designs'),str(src),'-o',str(out)],check=True)
            subprocess.run([str(out)],check=True,timeout=180)

if __name__=='__main__': unittest.main()
