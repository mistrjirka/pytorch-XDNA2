"""A scalar view selects its exact logical element from canonical blocked rows."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ScalarRowReadTest(unittest.TestCase):
    def test_offsets_owned_views_and_rejection(self):
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        source = r'''
#include "row_scalar_read.h"
#include <cassert>
int main() {
  for(int64_t batch:{1,2})for(int64_t channels:{1,3,65,128,129,512})for(int64_t width:{64,128}) {
    if(width==64 && channels>64)continue;
    step_graph::Tensor parent{7,{batch,channels,3,5},{channels*15,15,5,1},0,"BFloat16",true,false};
    const int64_t padded=batch*5*7,blocks=(channels-1)/width+1,plane=(padded+17)*width;
    auto storage=window_inputs::output_rows(7,padded,width,plane,size_t(blocks*plane*2));assert(storage);
    for(int64_t element=0;element<batch*channels*15;++element)for(bool expanded:{false,true}) {
      step_graph::Tensor view{7,expanded?std::vector<int64_t>{2,3,8,8}:std::vector<int64_t>{},
          expanded?std::vector<int64_t>{0,0,0,0}:std::vector<int64_t>{},element,"BFloat16",true,true};
      const auto point=row_scalar_read::project(view,parent);assert(point && point->view.sid==7);
      const auto offset=row_scalar_read::byte_offset(*point,*storage);assert(offset);
      const int64_t n=element/(channels*15),c=(element/15)%channels,y=(element/5)%3,x=element%5;
      const size_t expected=size_t((c/width)*plane+((n*5+y+1)*7+x+1)*width+c%width)*2;
      assert(*offset==expected);
      auto prefix=*storage;prefix.base+=32*width;prefix.bytes+=size_t(32*width)*2;
      assert(row_scalar_read::byte_offset(*point,prefix)==expected+size_t(32*width)*2);
    }
  }
  step_graph::Tensor parent{7,{2,129,3,5},{1935,15,5,1},0,"BFloat16",true,false};
  step_graph::Tensor read{7,{},{},1930,"BFloat16",true,false};
  auto point=row_scalar_read::project(read,parent);assert(point);
  auto shape_only=parent;shape_only.sid=-1;
  const auto scoped=row_scalar_read::project(read,shape_only);
  assert(scoped && scoped->view.sid==7 && scoped->parent.sid==-1);
  parent.sizes[1]=17;assert(point->parent.sizes[1]==129);parent=point->parent;
  for(int failure=0;failure<8;++failure) {
    auto input=read;auto whole=parent;
    if(failure==0)input.offset=-1;
    if(failure==1)input.offset=3870;
    if(failure==2)input.xdna=false;
    if(failure==3){input.sizes={2};input.strides={1};}
    if(failure==4){input.sizes={1};input.strides={-1};}
    if(failure==5)whole.dtype="Float";
    if(failure==6)whole.offset=1;
    if(failure==7){whole.sizes[0]=std::numeric_limits<int64_t>::max();whole.strides[0]=1935;}
    assert(!row_scalar_read::project(input,whole));
  }
  auto rows=window_inputs::output_rows(7,70,128,128*100,128*200*2);assert(rows);
  for(int failure=0;failure<8;++failure) {
    auto invalid=*rows;auto element=*point;
    if(failure==0)invalid.strips=2;
    if(failure==1)invalid.wp=8;
    if(failure==2)invalid.row_stride=0;
    if(failure==3)invalid.block_stride=0;
    if(failure==4)invalid.bytes=2;
    if(failure==5)element.row=-1;
    if(failure==6)element.channel=129;
    if(failure==7)invalid.row_stride=64;
    assert(!row_scalar_read::byte_offset(element,invalid));
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'scalar.cpp', Path(folder) / 'scalar'
            cpp.write_text(source)
            built = subprocess.run([compiler, '-std=c++17', '-O1', '-g0', '-fsanitize=address,undefined',
                                    '-fno-omit-frame-pointer', '-no-pie', '-I'+str(root/'xdna_train/_native'),
                                    str(cpp), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
