"""Exact StyleNet narrow writer and negative publication shapes."""
from pathlib import Path
import subprocess


def test_stylenet_final_conv_word_writer(tmp_path):
    native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
    code = r'''
#include "window_stream.h"
#include <cassert>
int main() {
  window_stream::Descriptor s;
  s.groups=30; s.wp=38; s.chunks=2; s.srcs={{1,64},{1,64}};
  s.classes={0,2,0,0,0}; s.prologue=2; s.narrow=true;
  assert(s.key()=="g30_w38_c2_s1x64-1x64_t0-2-0-0-0_p2_n");
  constexpr int64_t rows=40*38*38, stride=64, group=2048;
  auto raster=window_inputs::output_rows(38,rows,stride,7894656/2,7894656);
  assert(raster && raster->base*2==4992);
  auto plan=window_inputs::output_buffer(*raster,1,7894656,4992,4992+30*group*128);
  assert(plan && window_stream::owns_plain_c3_word(s,*plan,group,3,true));
  assert(!window_stream::owns_plain_c3_word(s,*plan,group,3,false)); // out/partial alias
  auto incomplete=*plan; incomplete.written-=128;
  assert(!window_stream::owns_plain_c3_word(s,incomplete,group,3,true));
  for(auto changed:{&window_stream::Descriptor::kernel,&window_stream::Descriptor::exports,&window_stream::Descriptor::out_rs}) {
    auto other=s; other.*changed=1;
    assert(!window_stream::owns_plain_c3_word(other,*plan,group,3,true));
  }
  s.narrow=false;
  assert(!window_stream::owns_plain_c3_word(s,*plan,group,3,true));
}
'''
    binary = tmp_path / 'c3_writer'
    subprocess.run(['c++', '-std=c++20', '-I', str(native), '-x', 'c++', '-', '-o', str(binary)],
                   input=code, text=True, check=True)
    subprocess.run([binary], check=True)
