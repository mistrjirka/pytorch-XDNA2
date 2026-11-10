"""Channel reductions must not lose tiny values after large cancellation."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ChannelReductionTest(unittest.TestCase):
    def test_power_of_two_scaling_and_cancellation(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        source = r'''
#include "channel_reduction_bits.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <initializer_list>
uint32_t bits(float f) { uint32_t b; std::memcpy(&b,&f,4); return b; }
float value(uint32_t b) { float f; std::memcpy(&f,&b,4); return f; }
int main() {
  uint32_t random=0x682abc32;
  for (unsigned i=0;i<200000;++i) {
    random=random*1664525u+1013904223u;
    for (int scale : {-32,0,32}) {
      const auto want=bits(std::scalbn(value(random),scale));
      const auto got=channel_reduction::scale_float(random,scale);
      assert(got==want || (unary_bits::nan(got) && unary_bits::nan(want)));
    }
  }
  for (uint32_t last : {0x00010000u,0x00800000u,0x3f800000u,0x71800000u}) {
    uint32_t sum=0;
    for (uint32_t term : {0x7cf00000u,0xfcf00000u,last}) {
      const auto maximum=std::max(sum&0x7fffffffu,term&0x7fffffffu)>>23;
      const int scale=maximum<64?32:maximum>240?-32:0;
      const float a=value(channel_reduction::scale_float(sum,scale));
      const float b=value(channel_reduction::scale_float(term,scale));
      sum=channel_reduction::scale_float(bits(a+b),-scale);
    }
    assert(sum==last);
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cpp, binary = directory / "test.cc", directory / "test"
            cpp.write_text(source)
            subprocess.run([compiler, "-std=c++17", "-O2", "-I" + str(root / "xdna_train/_designs"),
                            str(cpp), "-o", str(binary)], check=True, capture_output=True, text=True)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
