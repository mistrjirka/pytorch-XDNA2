"""Focused CPU checks of the real isolated Float-loss header; no backend import."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include "float_loss_bits.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <limits>
using namespace float_loss_bits;
static unsigned checks=0,exp_worst=0,log_worst=0;
static uint32_t exp_at=0,log_at=0;
static double near_worst=0,scalar_worst=0,gradient_worst=0;
void require(bool ok,const char* what,uint32_t a=0,uint32_t b=0,uint32_t got=0,uint32_t want=0){
  ++checks;if(!ok){std::fprintf(stderr,"%s a=%08x b=%08x got=%08x want=%08x\n",what,a,b,got,want);std::abort();}
}
bool isnanbits(uint32_t x){return (x&0x7fffffffU)>inf;}
void exact(const char* op,uint32_t a,uint32_t b,uint32_t got,float want){
  require(std::isnan(want)?isnanbits(got):got==bits(want),op,a,b,got,bits(want));
}
unsigned distance(uint32_t a,uint32_t b){return a>b?a-b:b-a;}
void exponential(uint32_t raw){
  const double x=from_bits(raw);const uint32_t want=bits(float(std::exp(x)));
  const uint32_t got=exp_nonpositive(raw);const unsigned err=distance(got,want);
  if(err>exp_worst){exp_worst=err;exp_at=raw;}
  require(err<=4,"exp ULP",raw,0,got,want);
}
void logarithm(uint32_t raw){
  const double x=from_bits(raw);const uint32_t want=bits(float(std::log(x)));
  const uint32_t got=log_positive(raw);
  require((got>>31)==(want>>31),"log sign",raw,0,got,want);
  const unsigned err=distance(got,want);
  if(err>log_worst){log_worst=err;log_at=raw;}
  require(err<=4,"log ULP",raw,0,got,want);
  if(std::abs(x-1)<=1e-6){const double absolute=std::abs(double(from_bits(got))-std::log(x));
    near_worst=std::max(near_worst,absolute);require(absolute<=2e-13,"log near one",raw,0,got,want);}
}
int main(){
  require(std::numeric_limits<float>::is_iec559 && sizeof(float)==4,"IEEE host");
  // Independent host operations use float64 exact products and FP32 rounding;
  // no fast math/FTZ. Class-aware NaNs, but bit-exact signed zero everywhere.
  const std::vector<uint32_t> edge={0,0x80000000,1,2,3,0x7ffffe,0x7fffff,
    0x800000,0x800001,0x80800000,0x807fffff,0x80000001,0x33800000,
    0x3f000000,0x3f000001,0x3f7fffff,one,one+1,0xbf800000,0xbf800001,
    0x40000000,0x40400000,0x4b800000,0x4b800001,0x7f7fffff,0xff7fffff,
    inf,0xff800000,0x7fc00000,0x7f800001,0xff800001};
  auto algebra=[](uint32_t a,uint32_t b){
    const double x=from_bits(a),y=from_bits(b);
    exact("multiply",a,b,multiply(a,b),float(x*y));
    exact("divide",a,b,divide(a,b),float(x/y));
    exact("add",a,b,add(a,b),float(x+y));
    exact("sub",a,b,sub(a,b),float(x-y));
  };
  const unsigned counts[]={0,1,2,3,7,196,4097,16777215,16777216,16777217,0xffffffffU};
  for(uint32_t a:edge){for(uint32_t b:edge)algebra(a,b);
    for(unsigned n:counts)exact("divide count",a,n,divide_integer(a,n),float(double(from_bits(a))/double(n)));}
  // Explicit RNE ties (even/odd), underflow carry, signed underflow and tiny
  // Float MSE-style squared difference / non-power-of-two reduction count.
  require(multiply(1,bits(0.5f))==0,"half min tie even");
  require(multiply(3,bits(0.5f))==2,"half min tie odd");
  require(divide(0x80000001,bits(2.f))==0x80000000,"negative underflow");
  require(divide_integer(3,2)==2,"count tie odd");
  require(multiply(0x3f800001,bits(1.5f))==0x3fc00002,"normal product tie odd");
  require(multiply(0x3f800003,bits(1.5f))==0x3fc00004,"normal product tie even");
  require(multiply(0x00ffffff,bits(0.5f))==0x00800000,"subnormal carry to normal");
  const uint32_t d=sub(bits(1e-20f),bits(-1e-20f));
  exact("MSE tiny",d,3,divide_integer(multiply(d,d),3),float(double(from_bits(multiply(d,d)))/3));
  require(divide_integer(bits(1e-40f),3)!=0,"tiny gradient retained");
  uint32_t state=314159;
  auto next=[&](){state=state*1664525U+1013904223U;return state;};
  for(unsigned i=0;i<30000;++i){const uint32_t a=next(),b=next();algebra(a,b);
    const unsigned n=next();exact("random count",a,n,divide_integer(a,n),float(double(from_bits(a))/double(n)));}
  require(exp_nonpositive(0)==one && exp_nonpositive(0x80000000)==one,"exp zeros");
  require(exp_nonpositive(0xff800000)==0,"exp -inf");
  require(isnanbits(exp_nonpositive(one)) && isnanbits(exp_nonpositive(inf)),"exp domain");
  require(isnanbits(exp_nonpositive(0xff800001)),"exp nan");
  require(log_positive(one)==0,"log one exact +zero");
  require(log_positive(0)==0xff800000 && log_positive(0x80000000)==0xff800000,"log zeros");
  require(log_positive(inf)==inf && isnanbits(log_positive(0xff800000)),"log infinities");
  require(isnanbits(log_positive(0x80000001)) && isnanbits(log_positive(0x7f800001)),"log negative/nan");
  for(unsigned i=0;i<=30000;++i)exponential(bits(float(-104.0*double(i)/30000)));
  // Range-reduction seams, exp gradual-underflow/tie region and log powers.
  for(int k=0;k<=150;++k){const uint32_t seam=bits(float(-k*std::log(2.0)));
    for(int j=-2;j<=2;++j){const uint32_t raw=uint32_t(int64_t(seam)+j);if((raw>>31) && (raw&0x7fffffff)<inf)exponential(raw);}}
  for(float x:{-90.f,-87.33655f,-103.97208f,-103.27893f,-1e-7f,-1e-20f,-1e-40f}){
    const uint32_t raw=bits(x);for(int j=-8;j<=8;++j)exponential(uint32_t(int64_t(raw)+j));}
  require(exp_nonpositive(bits(-90.f))!=0,"exp -90 not FTZ");
  for(uint32_t a:edge)if(a && a<inf)logarithm(a);
  for(unsigned e=1;e<255;++e)for(int j=-2;j<=2;++j)logarithm(uint32_t(int64_t(e<<23)+j));
  for(int j=-1024;j<=1024;++j)logarithm(uint32_t(int64_t(one)+j));
  // Normalization branch seams across the entire normal exponent range.
  for(unsigned e=1;e<255;++e)for(int j=-2;j<=2;++j){
    const uint32_t seam=(e<<23)|(bits(float(std::sqrt(2.0)))&0x7fffff);
    logarithm(uint32_t(int64_t(seam)+j));
  }
  for(unsigned i=0;i<30000;++i){const uint32_t a=next()&0x7fffffff;if(a && a<inf)logarithm(a);}
  // Scalar log-softmax and NLL-backward-style exp(log_probability)-onehot,
  // against independent float64 logsumexp of original binary32 logits.
  // These are scalar compositions, NOT backend or reduction-order acceptance.
  for(const std::vector<float>& row:std::vector<std::vector<float>>{
      {0.f},{0.f,0.f},{1000.f,999.99994f,999.f,-1000.f},
      {0.f,-16.f,-17.f,-20.f},{0.f,-90.f,-100.f},{-100.f,-100.f,-100.f},
      {0.f,-0.000001f,-0.000002f},{80.f,79.f,78.f,77.f,76.f,75.f,74.f}}){
    const float maximum=*std::max_element(row.begin(),row.end());
    uint32_t sum=0;double reference_sum=0;
    for(float x:row){sum=add(sum,exp_nonpositive(sub(bits(x),bits(maximum))));reference_sum+=std::exp(double(x)-maximum);}
    const uint32_t l=log_positive(sum);
    for(unsigned i=0;i<row.size();++i){
      const uint32_t actual=sub(sub(bits(row[i]),bits(maximum)),l);
      const double reference=double(row[i])-maximum-std::log(reference_sum);
      scalar_worst=std::max(scalar_worst,std::abs(double(from_bits(actual))-reference));
      const float rounded=float(reference);
      const double output_ulp=std::abs(double(std::nextafter(rounded,std::numeric_limits<float>::infinity()))-rounded);
      // Absolute allowance covers FP32 reduction cancellation near log(1);
      // otherwise only four output ULP, not a loose relative-loss tolerance.
      require(std::abs(double(from_bits(actual))-reference)<=1.5e-7+4*output_ulp,"logsoftmax scalar");
      const uint32_t g=sub(exp_nonpositive(actual),i==0?one:0);
      const double expected=std::exp(reference)-(i==0?1:0);
      gradient_worst=std::max(gradient_worst,std::abs(double(from_bits(g))-expected));
      require(std::abs(double(from_bits(g))-expected)<=2e-7,"logsoftmax gradient");
      if(reference< -89 && expected>0)require(g!=0,"tiny softmax gradient");
    }
  }
  std::printf("checks=%u exp_max_ulp=%u at=%08x log_max_ulp=%u at=%08x log_near1_abs=%.9g scalar_abs=%.9g gradient_abs=%.9g\n",
    checks,exp_worst,exp_at,log_worst,log_at,near_worst,scalar_worst,gradient_worst);
}
'''


class FloatLossBitsTest(unittest.TestCase):
    def test_real_header(self):
        compiler = shutil.which('c++')
        self.assertIsNotNone(compiler, 'C++ compiler required for real-header checks')
        with tempfile.TemporaryDirectory() as folder:
            source, binary = Path(folder) / 'loss.cpp', Path(folder) / 'loss'
            source.write_text(SOURCE)
            subprocess.run([
                compiler, '-std=c++17', '-O2', '-fsanitize=undefined',
                '-fno-sanitize-recover=all', '-ffp-contract=off', '-fno-fast-math',
                '-I', str(ROOT / 'xdna_train/_designs'), str(source), '-o', str(binary),
            ], check=True, capture_output=True, text=True, timeout=60)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            print(result.stdout.strip())


if __name__ == '__main__':
    unittest.main()
