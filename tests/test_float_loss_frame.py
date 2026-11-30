"""CPU checks for the device Float frame ABI; no backend or device required."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include "float_loss_frame.h"
#include <cassert>
#include <cstdint>
#include <cmath>
using namespace float_loss_bits;
using namespace float_loss_frame;
int main() {
  uint32_t in[input_words] = {}, out[output_words] = {};
  in[0]=widen; in[1]=3;
  auto* b=reinterpret_cast<uint16_t*>(in+64);
  b[0]=0x3f80; b[1]=0x8000; b[2]=1;
  evaluate(in,out);
  assert(out[0]==0x3f800000 && out[1]==0x80000000 && out[2]==0x00010000);
  in[0]=float_loss_frame::narrow; in[64]=0x3f808000; in[65]=0x3f818000; in[66]=0x7f800001;
  evaluate(in,out); auto* n=reinterpret_cast<uint16_t*>(out);
  assert(n[0]==0x3f80 && n[1]==0x3f82 && n[2]==0x7fc0 && n[3]==0);
  in[0]=mse_forward; in[1]=2; in[2]=mean; in[3]=3; in[6]=1; in[7]=0;
  in[64]=bits(2.f); in[65]=bits(4.f); in[192]=bits(1.f); in[193]=bits(2.f);
  evaluate(in,out); assert(out[0]==bits(5.f));
  in[1]=1; in[5]=out[0]; in[6]=0; in[7]=1; in[64]=bits(5.f); in[192]=bits(2.f);
  evaluate(in,out); assert(out[0]==divide_integer(bits(14.f),3));
  in[0]=mse_backward; in[1]=1; in[4]=bits(3.f);
  evaluate(in,out); assert(out[0]==multiply(multiply(divide_integer(bits(2.f),3),bits(3.f)),bits(3.f)));
  for (auto &v : in) v=0;
  in[0]=tracked_bn; in[1]=2; in[3]=2; in[4]=0x3f80;
  in[64]=bits(2.f); in[96]=bits(4.f);
  in[128]=bits(2.f); in[160]=bits(8.f);
  evaluate(in,out);
  assert(out[0]==0x40003f80 && out[1]==0);
  in[64]=0x7f800000; in[128]=0x7f800000;
  evaluate(in,out);
  assert((out[0]&0xffff)==0x7f80 && (out[1]&0xffff)==0);
  in[64]=0x7fc00000; evaluate(in,out);
  assert((out[0]&0x7fff)==0x7fc0 && (out[1]&0xffff)==0);
  in[1]=1; in[64]=bits(2.f); in[128]=0x7f800000;
  evaluate(in,out); assert(out[0]==0x3f80 && out[1]==0x7f80);
  out[0]=123; out[1]=456; in[3]=0; evaluate(in,out);
  assert(out[0]==123 && out[1]==456);
  in[3]=(1u<<20)+1; evaluate(in,out); assert(out[0]==123 && out[1]==456);
  for (auto &v : in) v=0;
  in[0]=sub_element; in[1]=2; in[64]=bits(2.f); in[65]=bits(-3.f);
  in[192]=bits(1.f); in[193]=bits(4.f); evaluate(in,out);
  assert(out[0]==bits(1.f) && out[1]==bits(-7.f));
  in[0]=sign_element; in[64]=0x7fc00000; in[65]=0x80000000; evaluate(in,out);
  assert(out[0]==0 && out[1]==0);
  in[0]=mean_element; in[1]=2; in[3]=2; in[6]=1; in[7]=1;
  in[64]=bits(2.f); in[65]=bits(4.f); evaluate(in,out); assert(out[0]==bits(3.f));
  in[0]=sigmoid_element; in[1]=1;
  for(int i=-80;i<=80;++i) {
    float x=i/4.f; in[64]=bits(x); evaluate(in,out);
    assert(std::abs(from_bits(out[0])-1.f/(1.f+std::exp(-x)))<2e-6f);
    in[0]=log_sigmoid_element; evaluate(in,out);
    assert(std::abs(from_bits(out[0])+std::log1p(std::exp(-x)))<3e-6f);
    assert(std::abs(from_bits(out[values])-std::exp(-std::abs(x)))<2e-6f);
    in[0]=sigmoid_element;
  }
}
'''

class FloatLossFrame(unittest.TestCase):
    def test_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'frame.cc'
            binary = Path(tmp) / 'frame'
            source.write_text(SOURCE)
            subprocess.run(['g++', '-std=c++17', '-I', str(ROOT / 'xdna_train/_designs'),
                            str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_specialized_kernels_match_shared_frame(self):
        code = r'''
#include "float_loss_frame.h"
#include <cassert>
#include <cstdint>
#include <cstring>
extern "C" void float_loss_frame_kernel(const uint8_t*,uint8_t*);
extern "C" void float_elementwise_frame_kernel(const uint8_t*,uint8_t*);
extern "C" void float_bn_frame_kernel(const uint8_t*,uint8_t*);
int main() {
 for(unsigned mode=0;mode<=16;++mode) {
  uint32_t in[1024]={}, expected[256]={}, actual[256]={};
  in[0]=mode;in[1]=mode==7?2:4;in[2]=1;in[3]=4;in[4]=0x3f800000;in[6]=1;in[7]=1;
  in[8]=mode==4||mode==5?2:0;in[9]=mode==4||mode==5?2:0;
  for(unsigned i=64;i<448;++i)in[i]=0x3f000000+(i%9)*0x10000;
  if(mode==7) {in[2]=0;in[4]=0x3f80;in[64]=0x3f800000;in[96]=0x3f800000;in[128]=0x3f800000;in[160]=0x3f800000;}
  float_loss_frame::evaluate(in,expected);
  auto fn=mode==7?float_bn_frame_kernel:mode>=8?float_elementwise_frame_kernel:float_loss_frame_kernel;
  fn(reinterpret_cast<const uint8_t*>(in),reinterpret_cast<uint8_t*>(actual));
  assert(std::memcmp(actual,expected,sizeof actual)==0);
 }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'families.cc'
            binary = Path(tmp) / 'families'
            source.write_text(code)
            design = ROOT / 'xdna_train/_designs'
            subprocess.run(['g++', '-std=c++17', '-I', str(design), str(source),
                            *(str(design / name) for name in ('float_loss_kernel.cc', 'float_elementwise_kernel.cc', 'float_bn_kernel.cc')),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
