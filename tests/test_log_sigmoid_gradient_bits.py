"""Saved log-sigmoid buffers retain the CPU FP32 quotient before cancellation."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class LogSigmoidGradientBitsTest(unittest.TestCase):
    def test_actual_saved_buffer_quotient_and_scaled_operands(self):
        compiler=shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        source=r'''
#include "log_sigmoid_gradient_bits.h"
#include <cassert>
#include <algorithm>
#include <type_traits>
#include <array>
#include <vector>
#include <cmath>
#include <cstring>
#include <iostream>
uint32_t bits(float value){uint32_t result;std::memcpy(&result,&value,4);return result;}
float value(uint32_t raw){float result;std::memcpy(&result,&raw,4);return result;}
int main(){
  for(uint32_t raw=0;raw<65536;++raw){
    const float b=value(raw<<16);
    const float denominator=1.0f+b;
    const float expected=b/denominator;
    const uint32_t actual=unary_log_sigmoid::saved_ratio(uint16_t(raw));
    assert(std::isnan(expected) ? ((actual&0x7fffffffU)>0x7f800000U) : actual==bits(expected));
    const float slope=1.0f-expected;
    const uint32_t actual_slope=unary_log_sigmoid::one_minus_ratio(actual);
    assert(std::isnan(slope) ? ((actual_slope&0x7fffffffU)>0x7f800000U) : actual_slope==bits(slope));
    assert(unary_log_sigmoid::negative_input(uint16_t(raw))==(b<0.0f));
    const auto operand=unary_log_sigmoid::product_operand(raw<<16);
    if(std::isfinite(b) && b!=0){
      assert((operand.bits&0x7f800000U)==0x3f800000U);
      assert(bits(std::ldexp(value(operand.bits),operand.exponent))==(raw<<16));
    }else assert(operand.bits==0);
  }
  assert(unary_log_sigmoid::saved_ratio(0xbf80U)==0xff800000U);
  assert(unary_log_sigmoid::saved_ratio(0xcb80U)==0x3f800001U);
  // FP32 slopes have more than eight mantissa bits. Their exact fraction
  // must survive normalization before the scaled gradient multiply.
  uint32_t random=73;
  for(unsigned i=0;i<10000;++i){
    random=random*1664525U+1013904223U;
    if((random&0x7fffffffU)>=0x7f800000U || !(random&0x7fffffffU))continue;
    const uint32_t actual_slope=unary_log_sigmoid::one_minus_ratio(random);
    assert(actual_slope==bits(1.0f-value(random)));
    const auto operand=unary_log_sigmoid::product_operand(random);
    assert(bits(std::ldexp(value(operand.bits),operand.exponent))==random);
  }
  auto check_mask=[](auto rows){
    constexpr unsigned height=decltype(rows)::value;
    std::vector<uint16_t> saved(height*64,0x7fc0U);
    std::array<uint32_t,unary_log_sigmoid::negative_mask_words+2> mask;
    mask.fill(0x519ac327U);
    for(unsigned half=0;half<2;++half)for(unsigned row=0;row<64;++row)for(unsigned channel=0;channel<64;++channel){
      const unsigned at=channel/8*height*8+(half*(height/2)+row)*8+channel%8;
      saved[at]=uint16_t((half*4096+row*64+channel)*13);
    }
    unary_log_sigmoid::preserve_input_predicates<height>(saved.data(),mask.data()+1);
    std::fill(saved.begin(),saved.end(),0);
    assert(mask.front()==0x519ac327U && mask.back()==0x519ac327U);
    for(unsigned half=0;half<2;++half)for(unsigned row=0;row<64;++row)for(unsigned channel=0;channel<64;++channel){
      const uint16_t raw=uint16_t((half*4096+row*64+channel)*13);
      assert(unary_log_sigmoid::input_predicate(mask.data()+1,half,row,channel)==(value(uint32_t(raw)<<16)<0));
    }
  };
  check_mask(std::integral_constant<unsigned,128>{});
  check_mask(std::integral_constant<unsigned,198>{});
  std::cout<<"saved quotient, input predicate and scaled operands OK\n";
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp,binary=Path(folder)/'gradient.cpp',Path(folder)/'gradient'
            cpp.write_text(source)
            subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined',
                            '-fno-omit-frame-pointer','-ffp-contract=off','-I',str(ROOT/'xdna_train/_designs'),
                            str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True,timeout=60)
            result=subprocess.run([str(binary)],check=True,capture_output=True,text=True,timeout=10)
            self.assertIn('scaled operands OK',result.stdout)


if __name__=='__main__':
    unittest.main()
