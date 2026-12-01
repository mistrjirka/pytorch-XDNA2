"""The group profile and the FP32 partial add tree have checked boundaries."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest


def test_grouped_spatial_geometry_and_partial_order():
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('no C++ compiler')
    root = Path(__file__).resolve().parents[1] / 'xdna_train'
    source = r'''
#include "grouped_spatial.h"
#include "depthwise_partial_order.h"
#include <cassert>
#include <bit>
#include <cstdint>

float narrow(float x) {
  auto w=std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>((w+0x7fffu+((w>>16)&1u))&0xffff0000u);
}
int main() {
  using namespace grouped_spatial;
  const auto add=[](float a,float b){return a+b;};
  const auto sum=[&](float a,float b,float c,float d){return depthwise_dw::combine(a,b,c,d,add);};
  assert(narrow(sum(1.00390625f,-1.f,0.f,0.f)) == 0.00390625f);
  assert(narrow(sum(narrow(1.00390625f),-1.f,0.f,0.f)) == 0.f);
  // The host IEEE result makes reassociation observable in this unit. The
  // device uses accfloat and does not promise IEEE ties at each addition.
  assert(sum(16777216.f,1.f,-16777216.f,1.f) == 1.f);
  assert((Geometry{16,31,128,128,2}.admits()));
  assert((Geometry{16,31,128,128,2}.out_width()==16));
  assert((Geometry{31,16,64,8,1}.weights_per_cohort()==576));
  assert((!Geometry{33,16,128,128,1}.admits()));
  assert((!Geometry{16,31,120,120,2}.admits()));
  assert((!Geometry{16,31,64,16,1}.admits()));
  constexpr size_t bytes=2*18*18*128;
  auto rows=window_inputs::output_rows(18,18*18,128,18*18*128,bytes);
  assert(rows && raster_offset(*rows,16,16,128)==0);
  --rows->bytes;
  assert(!raster_offset(*rows,16,16,128));
}
'''
    with tempfile.TemporaryDirectory() as folder:
        cpp, exe = (Path(folder) / file for file in ('check.cc', 'check'))
        cpp.write_text(source)
        subprocess.run([compiler, '-std=c++20', '-O2', '-I'+str(root / '_native'), '-I'+str(root / '_designs'),
                        str(cpp), '-o', str(exe)], check=True, capture_output=True, text=True)
        subprocess.run([str(exe)], check=True, capture_output=True, text=True)
