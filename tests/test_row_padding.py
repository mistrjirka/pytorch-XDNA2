"""Broadcast allocation holes must be zero without touching payload or guards."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class RowPaddingTest(unittest.TestCase):
    def test_unwritten_ranges(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        source = r'''
#include "row_padding.h"
#include <cassert>
#include <cstring>
#include <vector>
using namespace window_inputs;
OutputBuffer output(int64_t b,int64_t h,int64_t w,int64_t c) {
  const int64_t stride=c<=64?64:128, wp=w+2, rows=b*(h+2)*wp;
  const size_t block_bytes=size_t(rows+wp+1+8)*stride*2, blocks=size_t((c-1)/stride+1);
  auto r=output_rows(wp,rows,stride,int64_t(block_bytes/2),blocks*block_bytes);
  assert(r);
  auto p=output_buffer(*r,blocks,block_bytes,size_t(wp+1)*stride*2,size_t(rows)*stride*2);
  assert(p);
  return *p;
}
template<class F> void rejects(F f) {
  bool failed=false;try { f(); } catch(const std::invalid_argument&) { failed=true; }
  assert(failed);
}
int main() {
  for(int64_t b:{1,4}) for(int64_t h:{1,2,7}) for(int64_t w:{1,3,7})
    for(int64_t c:{64,128,192,512}) {
      auto p=output(b,h,w,c);
      std::vector<unsigned char> bytes(p.rows.bytes+256,0xa5), expected=bytes;
      row_padding::Plan plan(p,b,h,w,c);
      auto clear=[&](ByteRange r) {
        assert(r.offset%128==0 && r.bytes%128==0 && r.bytes>0);
        assert(r.offset<=p.rows.bytes && r.bytes<=p.rows.bytes-r.offset);
        std::memset(bytes.data()+128+r.offset,0,r.bytes);
      };
      auto allocate=[&] {
        for(size_t block=0;block<p.blocks;++block) {
          auto [head,tail]=p.clear_ranges(block);clear(head);clear(tail);
        }
        plan.for_each_range(clear);
      };
      allocate();
      // Independent logical-coordinate oracle, including each channel plane.
      for(size_t block=0;block<p.blocks;++block) for(int64_t n=0;n<b;++n)
        for(int64_t y=0;y<h+2;++y) for(int64_t x=0;x<w+2;++x)
          for(int64_t k=0;k<p.rows.row_stride;++k) {
            const bool payload=y>0 && y<h+1 && x>0 && x<w+1 &&
                int64_t(block)*p.rows.row_stride+k<c;
            const size_t index=128+block*p.block_bytes+
                size_t(((n*(h+2)+y)*(w+2)+x)*p.rows.row_stride+k)*2;
            if(!payload) expected[index]=expected[index+1]=0;
          }
      for(size_t block=0;block<p.blocks;++block)
        std::fill(expected.begin()+128+block*p.block_bytes+size_t(p.rows.rows)*p.rows.row_stride*2,
                  expected.begin()+128+(block+1)*p.block_bytes,0);
      assert(bytes==expected);
      // Replay on a reused allocation must clear newly poisoned holes again.
      std::fill(bytes.begin(),bytes.end(),0xa5);
      allocate();
      assert(bytes==expected);
    }
  auto p=output(4,2,3,192);
  rejects([&]{row_padding::Plan x(p,0,2,3,192);});
  rejects([&]{row_padding::Plan x(p,4,INT64_MAX,3,192);});
  rejects([&]{row_padding::Plan x(p,INT64_MAX,2,3,192);});
  rejects([&]{row_padding::Plan x(p,4,2,INT64_MAX,192);});
  rejects([&]{row_padding::Plan x(p,4,2,3,191);});
  rejects([&]{row_padding::Plan x(p,4,3,2,192);});
  auto bad=p;bad.rows.base+=128;
  rejects([&]{row_padding::Plan x(bad,4,2,3,192);});
  bad=p;bad.rows.block_stride-=128;
  rejects([&]{row_padding::Plan x(bad,4,2,3,192);});
  bad=p;bad.written+=128;
  rejects([&]{row_padding::Plan x(bad,4,2,3,192);});
  bad=p;bad.blocks=1;
  rejects([&]{row_padding::Plan x(bad,4,2,3,192);});
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / "padding.cpp"
            binary = Path(directory) / "padding"
            cpp.write_text(source)
            subprocess.run([compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                            "-fno-omit-frame-pointer", "-no-pie", "-I", str(root / "xdna_train/_native"),
                            str(cpp), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
