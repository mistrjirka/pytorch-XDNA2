"""Composed field sampling preserves original bounded storage coordinates."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StateFieldSamplingTest(unittest.TestCase):
    def test_strided_offset_broadcast_and_odd_sampling(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        source=r'''
#include "state_field_view.h"
#include <cassert>
#include <climits>
int main(){
  for(int64_t h:{3,4})for(int64_t w:{3,4})for(bool broadcast:{false,true}) {
    const state_field_view::View source(2*4*h*w,h*w,{2,2,h,w},{broadcast?0:4*h*w,h*w,w,1});
    const auto sampled=source.subsample({1,1,2,2});
    assert(sampled.root_values==source.root_values && sampled.offset==source.offset);
    assert(sampled.sizes[2]==(h+1)/2 && sampled.sizes[3]==(w+1)/2);
    int64_t index=0;
    for(int64_t b=0;b<2;++b)for(int64_t c=0;c<2;++c)
      for(int64_t y=0;y<h;y+=2)for(int64_t x=0;x<w;x+=2)
        assert(sampled.storage_index(index++)==h*w+(broadcast?0:b*4*h*w)+c*h*w+y*w+x);
    assert(index==sampled.values);
    assert(source.subsample({1,1,1,1}).same(source));
    assert(source.subsample({1,1,2,1}).subsample({1,1,1,2}).same(sampled));
    for(int64_t bad:{0,-1}) {
      bool rejected=false;try{source.subsample({1,1,bad,2});}catch(const std::invalid_argument&){rejected=true;}
      assert(rejected);
    }
  }
  const state_field_view::View singleton(1,0,{1,1,1,1},{0,0,INT64_MAX,0});
  bool rejected=false;try{singleton.subsample({1,1,2,2});}catch(const std::overflow_error&){rejected=true;}
  assert(rejected);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'sampling.cpp',Path(directory)/'sampling'
            cpp.write_text(source)
            result=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                '-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
