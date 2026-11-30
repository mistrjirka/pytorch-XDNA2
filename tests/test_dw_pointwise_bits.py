"""Check the exact dW ingress arithmetic against the live host pack contract."""
import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest


class DwPointwiseBits(unittest.TestCase):
    def test_host_bit_identity(self):
        compiler = shutil.which('c++')
        if not compiler:
            self.skipTest('C++ compiler unavailable')
        repo = Path(__file__).resolve().parents[1]
        source = r'''
#include <array>
#include <cstdio>
#include <random>
#include "conv_pack.cpp"
#include "dw_pointwise_bits.h"
#include "dw_stream.h"

struct Scalar {
  using Value=uint32_t;
  using Mask=bool;
  static Value constant(Value a){return a;}
  static Value add(Value a,Value b){return a+b;}
  static Value sub(Value a,Value b){return a-b;}
  static Value bits(Value a,Value m){return a&m;}
  static bool equal(Value a,Value b){return a==b;}
  static bool less(Value a,Value b){return a<b;}
  static bool invert(bool a){return !a;}
  static Value select(bool m,Value y,Value n){return m?y:n;}
  static Value right(Value a,unsigned k){return a>>k;}
  static Value left(Value a,unsigned k){return a<<k;}
  static Value multiply(Value a,Value b){return a*b;}
};
using dw_pointwise_bits::Activation;
using Leaf=dw_pointwise_bits::Transform<Scalar>;
float f32(uint32_t u){return __builtin_bit_cast(float,u);}
uint32_t u32(float f){return __builtin_bit_cast(uint32_t,f);}

bool verify(uint16_t x,uint32_t s,uint32_t b,uint32_t a){
  const auto r=Leaf::apply<Activation::Relu>(x,s,b,0);
  const auto l=Leaf::apply<Activation::Leaky>(x,s,b,a);
  const auto hr=pointwise_one<true,kActRelu>(x,f32(s),f32(b),0.f);
  const auto hl=pointwise_one<true,kActLeaky>(x,f32(s),f32(b),f32(a));
  if(r==hr && l==hl)return true;
  std::fprintf(stderr,"x=%04x scale=%08x shift=%08x slope=%08x relu=%04x/%04x leaky=%04x/%04x\n",x,s,b,a,r,hr,l,hl);
  return false;
}

// Host simulation of source addressing at the consumer's window boundary.
// Compare completed operand bytes to the production host pack independently
// of DMA scheduling (the stream fixture must still check real addresses).
struct ShapeCase {int b, c, h, w, prefix; bool phases, leaky;};
bool check_shape(ShapeCase s){
  const int h=s.h/(1+s.phases), w=s.w/(1+s.phases), wp=w+2;
  const int channels=s.c*(s.phases?4:1), chunks=(channels+63)/64;
  const int total=s.b*(h+2)*wp, groups=(total+kGroupOutRows-1)/kGroupOutRows;
  const bool wide=wp>dw_stream::kMaxPackedWp;
  const int steps=wide?groups*kGroupOutRows+dw_stream::direct_tail(wp):kGroupRows;
  const size_t words=size_t(wide?1:groups)*steps*chunks*64;
  std::vector<uint16_t> host(words), simulated(words);
  const bool cat=s.prefix!=s.c;
  struct Segment {int c, up, pitch, stride;std::vector<uint16_t> x;std::vector<float> a,b;};
  std::vector<Segment> pieces;
  for(int i=0;i<1+cat;++i){
    const int c=i?s.c-s.prefix:s.prefix, up=cat && !i?2:1;
    auto& p=pieces.emplace_back(Segment{c,up,s.w/up+2,c<=64?64:128,{},{},{}});
    p.x.resize(size_t(s.b)*(s.h/up+2)*p.pitch*p.stride);
    for(size_t j=0;j<p.x.size();++j)p.x[j]=(0x3e00|((j*17+j/64)&127))|((j&8)?0x8000:0);
    p.a.resize(c);p.b.resize(c);
    for(int k=0;k<c;++k){p.a[k]=1.f+(k%3-1)/512.f;p.b[k]=(k%11-5)/64.f;}
  }
  std::vector<XdnaPackSegment> seg;
  for(int phase=0;phase<(s.phases?4:1);++phase)for(size_t j=0;j<pieces.size();++j){
    const auto& p=pieces[j];
    XdnaPackSegment host_input{};
    host_input.c0=phase*s.c+(j?s.prefix:0);host_input.channels=p.c;
    host_input.up=p.up;host_input.down=1+s.phases;host_input.pa=phase/2;host_input.pb=phase%2;
    host_input.scale=p.a.data();host_input.shift=p.b.data();host_input.act=s.leaky?kActLeaky:kActRelu;
    host_input.slope=.2f;
    host_input.rows=p.x.data()+(p.pitch+1)*p.stride;host_input.row_stride=p.stride;
    host_input.block_stride=p.x.size();host_input.rows_s=1;host_input.rows_wp=p.pitch;
    host_input.rows_so=s.w/p.up;
    seg.push_back(host_input);
  }
  if(wide)xdna_rows_pack_segments_bf16(seg.data(),seg.size(),host.data(),s.b,channels,h,w,wp,chunks*64);
  else xdna_conv3x3w_pack_segments_bf16(seg.data(),seg.size(),host.data(),s.b,channels,h,w,1,w,0,chunks,0,groups);
#pragma omp parallel for num_threads(4) schedule(static)
  for(int q=0;q<total;++q){
    const int batch=q/((h+2)*wp), row=(q/wp)%(h+2)-1, x=q%wp-1;
    if(row<0||row>=h||x<0||x>=w)continue;  // discard the complete transformed halo
    for(int k=0;k<channels;++k){
      const int phase=k/s.c, channel=k%s.c;
      const auto& src=pieces[channel>=s.prefix?1:0];
      const int local=channel>=s.prefix?channel-s.prefix:channel;
      const int sy=((1+s.phases)*row+phase/2)/src.up, sx=((1+s.phases)*x+phase%2)/src.up;
      const uint16_t in=src.x[((size_t(batch)*(s.h/src.up+2)+sy+1)*src.pitch+sx+1)*src.stride+local];
      const auto value=s.leaky?Leaf::apply<Activation::Leaky>(in,u32(src.a[local]),u32(src.b[local]),u32(.2f)):
                               Leaf::apply<Activation::Relu>(in,u32(src.a[local]),u32(src.b[local]),0);
      if(wide)simulated[size_t(q)*chunks*64+k]=value;
      else{
        const int group=q/kGroupOutRows, p=q%kGroupOutRows;
        const size_t chunk_base=size_t(k/64)*kGroupRows*64+k%64;
        const size_t group_stride=size_t(chunks)*kGroupRows*64;
        simulated[group_stride*group+chunk_base+p*64]=value;
        if(group && p+kGroupOutRows<kGroupRows)
          simulated[group_stride*(group-1)+chunk_base+(p+kGroupOutRows)*64]=value;
      }
    }
  }
  if(host==simulated)return true;
  for(size_t i=0;i<words;++i)if(host[i]!=simulated[i]){
    std::fprintf(stderr,"shape=%d,%d,%d,%d phase=%d word=%zu host=%04x simulated=%04x\n",
                 s.b,s.c,s.h,s.w,s.phases,i,host[i],simulated[i]);break;
  }
  return false;
}

int main(){
  if(Leaf::apply<Activation::Relu>(0x3f80,u32(1.f+1.f/512.f),u32(3.f/1024.f),0)!=0x3f81)return 1;
  if(Leaf::apply<Activation::Leaky>(0x8000,0x3f800000,0,u32(0.2f))!=0)return 2;
  constexpr std::array<uint32_t,14> edges={0,0x80000000,1,0x80000001,0x007fffff,0x00800000,
    0x80800000,0x3f800000,0xbf800000,0x7f7fffff,0x7f800000,0xff800000,0x7f800001,0xffd00000};
  for(uint32_t x=0;x<65536;++x)
    for(uint32_t s:edges)
      for(uint32_t b:edges)
        if(!verify(x,s,b,(x&1)?u32(0.2f):u32(-0.2f)))return 3;
  std::mt19937 rng(20261130);
  for(int i=0;i<750000;++i){
    // Cover unconstrained exponents and near-cancellation independently.
    const uint16_t x=rng();const uint32_t s=rng(),b=rng(),a=rng();
    if(!verify(x,s,b,a))return 4;
    const float p=bf16_to_f32(x)*f32(s);
    if(!verify(x,s,u32(-p)^uint32_t(rng()%3),a))return 5;
  }
  xdna_conv_set_threads(4);
  for(const auto s:{ShapeCase{40,128,9,9,128,false,true}, ShapeCase{40,128,18,18,128,true,true},
                    ShapeCase{40,64,36,36,64,true,true}, ShapeCase{8,32,96,96,32,false,false},
                    ShapeCase{8,64,48,48,64,false,false}, ShapeCase{8,128,24,24,128,false,false},
                    ShapeCase{8,96,96,96,64,false,false}, ShapeCase{8,192,48,48,128,false,false},
                    // Also cross a real 64-lane chunk boundary in the cat.
                    ShapeCase{2,96,14,14,32,false,false}})
    if(!check_shape(s))return 6;
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'pointwise.cpp', Path(folder) / 'pointwise'
            cpp.write_text(source)
            built = subprocess.run([compiler, '-std=c++20', '-O2', '-ffp-contract=off', '-fopenmp',
                                    '-I', str(repo / 'xdna_train/_native'),
                                    '-I', str(repo / 'xdna_train/_designs'), str(cpp), '-o', str(binary)],
                                   capture_output=True, text=True, timeout=60)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
            self.assertEqual(ran.returncode, 0, ran.stderr)


if __name__ == '__main__':
    unittest.main()
