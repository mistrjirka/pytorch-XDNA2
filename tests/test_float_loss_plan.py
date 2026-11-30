"""Focused CPU checks of Float frame DMA geometry."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include "float_loss_plan.h"
#include "float_loss_frame.h"
#include <cassert>
#include <cstring>
#include <set>
using namespace float_loss_plan;
void copy(const row_copy::Plan& plan,const uint8_t* source,uint8_t* target) {
  for(const auto& r:plan.copies)for(int64_t i=0;i<r.count;++i)
    std::memcpy(target+r.target+i*r.target_step,source+r.source+i*r.source_step,size_t(r.width));
}
extern "C" void float_mean_stream_begin(uint8_t*);
extern "C" void float_mean_stream_accumulate(const uint8_t*,uint8_t*,uint32_t,uint32_t);
int main() {
  dense_linear::Logical dense({8,512,7,7},25088,4096,0,true,true);
  step_graph::Tensor compact;
  compact.xdna=true; compact.dtype="BFloat16"; compact.sizes={8,4096}; compact.strides={4096,1};
  const auto relu=dense_relu(compact,dense);
  assert(relu && relu->mode==Mode::Bf16Relu && relu->count==8*4096);
  compact.offset=1; assert(!dense_relu(compact,dense));
  compact.offset=0; compact.strides[0]++; assert(!dense_relu(compact,dense));
  for(size_t n:{1,1024,1025,2049,524289,1048581}) {
    MeanStream m(n);
    assert(m.full_frames()*(input_bytes/4)+m.tail()==n);
    assert(m.key()=="mean"+std::to_string(n));
    assert(m.args()=="--reduce-mean "+std::to_string(n));
    std::vector<uint32_t> x(n);
    uint32_t ref=0,out=0x7fc00000;
    for(size_t i=0;i<n;++i) {
      x[i]=float_loss_bits::bits(float(int(i%7)-3)/8);
      ref=float_loss_bits::add(ref,x[i]);
    }
    auto* dst=reinterpret_cast<uint8_t*>(&out);
    auto* src=reinterpret_cast<const uint8_t*>(x.data());
    float_mean_stream_begin(dst);
    for(size_t i=0;i<m.full_frames();++i)
      float_mean_stream_accumulate(src+i*input_bytes,dst,input_bytes/4,0);
    float_mean_stream_accumulate(src+m.full_frames()*input_bytes,dst,m.tail(),n);
    assert(out==float_loss_bits::divide_integer(ref,n));
  }
  auto f=mse(257,Reduction::Mean,false);
  assert(f.size()==3 && f[0].controls[1]==128 && f[2].controls[1]==1);
  assert(!f[0].carry && f[1].carry && f[2].carry);
  assert(f[0].write.copies.empty() && f[1].write.copies.empty() && f[2].write.copies.size()==1);
  assert(f[2].controls[7] && f[2].reads[0].copies[0].source==1024);
  auto flat=narrow_flat(258);
  assert(flat.size()==3 && flat[2].reads[0].copies[0].source==1024 && flat[2].write.copies[0].target==512);
  const auto scalar=narrow_flat(1);
  assert(scalar.size()==1 && scalar[0].controls[1]==1);
  assert(scalar[0].reads[0].copies[0].width==4 && scalar[0].write.copies[0].width==4);
  for (const auto [bits,expected] : {std::pair{0x3f808000u,0x3f80u},std::pair{0x3f818000u,0x3f82u},
                                     std::pair{0x7f800001u,0x7fc0u},std::pair{0x80000000u,0x8000u}}) {
    auto frame=scalar[0].controls;
    frame[x_offset/4]=bits;
    uint32_t result[float_loss_frame::output_words]={0xffffffffu};
    float_loss_frame::evaluate(frame.data(),result);
    assert(result[0]==expected); // the high BF16 lane is zero
  }
  bool odd=false; try { narrow_flat(3); } catch(const std::invalid_argument&) { odd=true; }
  assert(odd);
  auto backward=mse(257,Reduction::None,true);
  assert(backward.size()==3 && backward[2].reads[2].copies[0].source==1024 && backward[2].write.copies[0].target==1024);
  bool rejected=false; try { mse(0,Reduction::Mean,false); } catch(const std::invalid_argument&) { rejected=true; }
  assert(rejected);
  window_inputs::RowStorage rows{1,4,12,64,0,0,0,1536};
  auto up=cast({1,64,1,2},rows,true);
  auto down=cast({1,64,1,2},rows,false);
  assert(up.size()==2 && down.size()==2);
  assert(up[0].reads[0].copies[0].width==128 && up[0].write.copies[0].target_step==8);
  assert(down[0].reads[0].copies[0].source_step==8 && down[0].write.copies[0].width==128);
  for(int64_t channels:{1,2,3,5,63,65,99,100,101,127,129,191}) {
    const std::array<int64_t,4> shape{2,channels,10,36};
    const int64_t block=912*128,blocks=(channels+127)/128;
    window_inputs::RowStorage raster{1,38,912,128,block,0,0,size_t(block*blocks*2)};
    std::vector<uint16_t> input(raster.bytes/2,0),roundtrip(raster.bytes/2,0);
    std::vector<uint32_t> flat(size_t(2*channels*10*36));
    for(int64_t b=0;b<2;++b)for(int64_t c=0;c<channels;++c)for(int64_t y=0;y<10;++y)for(int64_t x=0;x<36;++x)
      input[size_t(row_copy::pixel(raster,shape,b,c,y,x)/2)]=uint16_t(0x3f00+(b*100+c*30+y*10+x)%128);
    // A poisoned padded halfword must never enter the logical Float output.
    if(channels%2)for(int64_t b=0;b<2;++b)for(int64_t y=0;y<10;++y)for(int64_t x=0;x<36;++x)
      input[size_t(row_copy::pixel(raster,shape,b,channels-1,y,x)/2+1)]=0x7fc1;
    auto up_small=cast(shape,raster,true);
    for(const auto& chunk:up_small) {
      auto frame=chunk.controls;uint32_t result[float_loss_frame::output_words]={};
      copy(chunk.reads[0],reinterpret_cast<const uint8_t*>(input.data()),reinterpret_cast<uint8_t*>(frame.data()));
      float_loss_frame::evaluate(frame.data(),result);
      copy(chunk.write,reinterpret_cast<const uint8_t*>(result),reinterpret_cast<uint8_t*>(flat.data()));
    }
    for(int64_t b=0;b<2;++b)for(int64_t c=0;c<channels;++c)for(int64_t y=0;y<10;++y)for(int64_t x=0;x<36;++x) {
      const auto logical=size_t(((b*channels+c)*10+y)*36+x);
      assert(flat[logical]==uint32_t(input[size_t(row_copy::pixel(raster,shape,b,c,y,x)/2)])<<16);
    }
    if(channels%2)for(int64_t b=0;b<2;++b)for(int64_t y=0;y<10;++y)for(int64_t x=0;x<36;++x)
      input[size_t(row_copy::pixel(raster,shape,b,channels-1,y,x)/2+1)]=0;
    auto down_small=cast(shape,raster,false);
    for(const auto& chunk:down_small) {
      auto frame=chunk.controls;uint32_t result[float_loss_frame::output_words]={};
      copy(chunk.reads[0],reinterpret_cast<const uint8_t*>(flat.data()),reinterpret_cast<uint8_t*>(frame.data()));
      float_loss_frame::evaluate(frame.data(),result);
      copy(chunk.write,reinterpret_cast<const uint8_t*>(result),reinterpret_cast<uint8_t*>(roundtrip.data()));
    }
    assert(roundtrip==input);
    std::fill(flat.begin(),flat.end(),0);std::fill(roundtrip.begin(),roundtrip.end(),0);
    const auto run_batch=[&](const std::vector<Chunk>& chunks,const uint8_t* source,uint8_t* target) {
      const auto folded=batch_all(chunks);
      assert(folded.size()==1);  // one stream per op: the kernel loops all frames
      for(const auto& group:folded) {
        std::vector<uint32_t> in(group.count*input_bytes/4,0),out(group.count*output_bytes/4,0);
        for(size_t i=0;i<group.count;++i)
          std::memcpy(in.data()+i*input_bytes/4,chunks[group.first+i].controls.data(),input_bytes);
        for(const auto& read:group.reads)
          copy(read.plan,source+read.source_offset,reinterpret_cast<uint8_t*>(in.data())+read.target_offset);
        for(size_t i=0;i<group.count;++i)
          float_loss_frame::evaluate(in.data()+i*input_bytes/4,out.data()+i*output_bytes/4);
        if(group.write)copy(group.write->plan,reinterpret_cast<const uint8_t*>(out.data())+group.write->source_offset,target+group.write->target_offset);
      }
    };
    run_batch(up_small,reinterpret_cast<const uint8_t*>(input.data()),reinterpret_cast<uint8_t*>(flat.data()));
    run_batch(down_small,reinterpret_cast<const uint8_t*>(flat.data()),reinterpret_cast<uint8_t*>(roundtrip.data()));
    assert(roundtrip==input);
  }
  // Exercise every tail size on both sides of the 64- and 128-channel cuts.
  for(int64_t channels=1;channels<=191;++channels) {
    const std::array<int64_t,4> shape{1,channels,1,5};
    const int64_t block=21*128,blocks=(channels+127)/128;
    window_inputs::RowStorage raster{1,7,21,128,block,0,0,size_t(block*blocks*2)};
    std::vector<uint16_t> input(raster.bytes/2,0),actual(raster.bytes/2,0);
    std::vector<uint32_t> logical(size_t(channels*5));
    for(int64_t c=0;c<channels;++c)for(int64_t x=0;x<5;++x)
      input[size_t(row_copy::pixel(raster,shape,0,c,0,x)/2)]=uint16_t(0x3e00+(c*7+x)%512);
    for(const auto& chunk:cast(shape,raster,true)) {
      auto frame=chunk.controls;uint32_t result[float_loss_frame::output_words]={};
      copy(chunk.reads[0],reinterpret_cast<const uint8_t*>(input.data()),reinterpret_cast<uint8_t*>(frame.data()));
      float_loss_frame::evaluate(frame.data(),result);
      copy(chunk.write,reinterpret_cast<const uint8_t*>(result),reinterpret_cast<uint8_t*>(logical.data()));
    }
    for(int64_t c=0;c<channels;++c)for(int64_t x=0;x<5;++x)
      assert(logical[size_t(c*5+x)]==uint32_t(input[size_t(row_copy::pixel(raster,shape,0,c,0,x)/2)])<<16);
    for(const auto& chunk:cast(shape,raster,false)) {
      auto frame=chunk.controls;uint32_t result[float_loss_frame::output_words]={};
      copy(chunk.reads[0],reinterpret_cast<const uint8_t*>(logical.data()),reinterpret_cast<uint8_t*>(frame.data()));
      float_loss_frame::evaluate(frame.data(),result);
      copy(chunk.write,reinterpret_cast<const uint8_t*>(result),reinterpret_cast<uint8_t*>(actual.data()));
    }
    assert(actual==input);
  }
  // A full 64-pixel frame and its 32-pixel tail alternate, but each
  // direction needs only those two template shapes at either batch.
  for(int64_t batch:{8,16}) {
    const std::array<int64_t,4> shape{batch,1,96,96};
    const int64_t rows=batch*98*98;
    const window_inputs::RowStorage raster{1,98,rows,128,rows*128,0,0,size_t(rows*128*2)};
    for(bool widen:{false,true}) {
      const auto copies=batch_all(cast(shape,raster,widen));
      assert(copies.size()==1 && copies.front().count==size_t(batch*96*2));
      assert(copies.front().reads[0].plan.patterns().size()==2);
      assert(copies.front().write->plan.patterns().size()==2);
    }
  }
  // VGG's logical [32,100] view is backed by a [32,100,1,1] row root.
  const std::array<int64_t,4> vgg{32,100,1,1};
  window_inputs::RowStorage vgg_rows{1,3,288,128,288*128,0,0,288*128*2};
  std::set<std::string> vgg_keys;
  for(bool widen:{false,true})for(const auto& group:batch_all(cast(vgg,vgg_rows,widen))) {
    for(const auto& read:group.reads)vgg_keys.insert(read.plan.key());
    if(group.write)vgg_keys.insert(group.write->plan.key());
  }
  assert(vgg_keys.size()<=8);
  Operation op{};op.mode=Mode::Sub;op.count=257;op.arguments={0,1};op.scalar_inputs={false,true};
  auto element=elementwise(op);
  assert(element.size()==3 && element[2].controls[1]==1 && element[2].controls[9]==1);
  assert(element[2].reads[0].copies[0].source==1024 && element[2].reads[1].source_bytes==4);
  op.mode=Mode::Mean;op.arguments={0};op.scalar_inputs={false};auto reduce=elementwise(op);
  assert(!reduce[0].carry && reduce[1].carry && reduce[2].carry && reduce[2].write.copies.size()==1);
  std::vector<uint32_t> a(257),b(257),diff(257),absolute(257),sign(257),scaled(257),gradient(257);
  for(size_t i=0;i<a.size();++i) {a[i]=float_loss_bits::bits(float(int(i%19)-9)/8);b[i]=float_loss_bits::bits(float(int(i%7)-3)/4);}
  const auto run=[&](Operation operation,const std::vector<const std::vector<uint32_t>*>& inputs,std::vector<uint32_t>& output) {
    uint32_t carry=0;
    for(const auto& chunk:elementwise(operation)) {
      auto frame=chunk.controls;uint32_t result[float_loss_frame::output_words]={};
      for(size_t j=0;j<inputs.size();++j)copy(chunk.reads[j],reinterpret_cast<const uint8_t*>(inputs[j]->data()),reinterpret_cast<uint8_t*>(frame.data()));
      if(chunk.carry)frame[5]=carry;
      float_loss_frame::evaluate(frame.data(),result);carry=result[0];
      copy(chunk.write,reinterpret_cast<const uint8_t*>(result),reinterpret_cast<uint8_t*>(output.data()));
    }
  };
  op.mode=Mode::Sub;op.arguments={0,1};op.scalar_inputs={false,false};run(op,{&a,&b},diff);
  op.mode=Mode::Abs;op.arguments={0};op.scalar_inputs={false};run(op,{&diff},absolute);
  op.mode=Mode::Sign;run(op,{&diff},sign);
  std::vector<uint32_t> seed{float_loss_bits::bits(1.f)};
  op.mode=Mode::DivCount;op.scalar_inputs={true};run(op,{&seed},scaled);
  op.mode=Mode::Mul;op.arguments={0,1};op.scalar_inputs={false,false};run(op,{&scaled,&sign},gradient);
  op.mode=Mode::Mean;op.arguments={0};op.scalar_inputs={false};std::vector<uint32_t> mean(1);run(op,{&absolute},mean);
  uint32_t sum=0;
  for(size_t i=0;i<a.size();++i) {
    assert(diff[i]==float_loss_bits::sub(a[i],b[i]));
    assert(absolute[i]==(diff[i]&0x7fffffffu));
    assert(gradient[i]==float_loss_bits::multiply(float_loss_bits::divide_integer(seed[0],257),sign[i]));
    sum=float_loss_bits::add(sum,absolute[i]);
  }
  assert(mean[0]==float_loss_bits::divide_integer(sum,257));
  op.count=4097;std::vector<uint32_t> big(op.count),out_mean(1);
  for(size_t i=0;i<big.size();++i)big[i]=float_loss_bits::bits(float(i%17)/16);
  auto chunks=elementwise(op);uint32_t carry=0;
  const auto folded=batch_all(chunks);
  assert(folded.size()==1);  // one stream per op: the kernel loops all frames
  for(const auto& group:folded) {
    std::vector<uint32_t> in(group.count*input_bytes/4,0),out(group.count*output_bytes/4,0);
    for(size_t i=0;i<group.count;++i)std::memcpy(in.data()+i*input_bytes/4,chunks[group.first+i].controls.data(),input_bytes);
    const auto& read=group.reads[0];copy(read.plan,reinterpret_cast<const uint8_t*>(big.data())+read.source_offset,reinterpret_cast<uint8_t*>(in.data())+read.target_offset);
    for(size_t i=0;i<group.count;++i) {
      auto* frame=in.data()+i*input_bytes/4;if(chunks[group.first+i].carry)frame[5]=carry;
      auto* result=out.data()+i*output_bytes/4;float_loss_frame::evaluate(frame,result);carry=result[0];
    }
    if(group.write)copy(group.write->plan,reinterpret_cast<const uint8_t*>(out.data())+group.write->source_offset,reinterpret_cast<uint8_t*>(out_mean.data())+group.write->target_offset);
  }
  uint32_t expected=0;for(auto value:big)expected=float_loss_bits::add(expected,value);
  assert(out_mean[0]==float_loss_bits::divide_integer(expected,uint32_t(big.size())));
}
'''

class FloatLossPlan(unittest.TestCase):
    def test_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'plan.cc'
            binary = Path(tmp) / 'plan'
            source.write_text(SOURCE)
            subprocess.run(['g++', '-std=c++17', '-Wno-deprecated-declarations', '-I',
                            str(ROOT / 'xdna_train/_native'), '-I', str(ROOT / 'xdna_train/_designs'),
                            str(source), str(ROOT / 'xdna_train/_designs/float_loss_kernel.cc'),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

if __name__ == '__main__':
    unittest.main()
