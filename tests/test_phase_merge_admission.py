"""The actual phase-dX predicate sizes its merge in physical channel blocks."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PhaseMergeAdmissionTest(unittest.TestCase):
    def test_actual_predicate_uses_padded_merge_extent(self):
        compiler=shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/step_planner.inc').read_text()
        def function(name):
            first=native.index('bool '+name+'(')
            # A declaration is not the actual production definition.
            if native.index(';',first)<native.index('{',first):
                first=native.index('bool '+name+'(',first+1)
            return native[first:native.index('\n}',first)+2]
        source=r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <vector>
struct Tensor{std::vector<int64_t> sizes;std::string dtype="BFloat16";};
struct Value{
  enum Kind{None,Ints,Bools}kind=None;
  std::vector<int64_t> ints;std::vector<bool> bools;double scalar=0;
};
struct Node{std::string op="aten::convolution_backward_overrideable.";std::vector<Value> args{10};Tensor gradient,input,weight;};
const Tensor* T(const Node& n,int i){return i==0?&n.gradient:i==1?&n.input:&n.weight;}
bool grid_ok(const Tensor* t){return t && t->sizes.size()==4 && t->dtype=="BFloat16";}
bool ints_are(const Value& v,int64_t n){return v.ints==std::vector<int64_t>{n,n};}
double num(const Value& v){return v.scalar;}
'''+function('split_fits')+'\n'+function('conv_bwd_s2_ok')+r'''
int main(){
  for(int64_t b:{1,2,8})for(int64_t h:{1,2,4})for(int64_t w:{1,2,4})
    for(int64_t c:{3,17,32,64,65,128,129,195,256})for(int64_t kernel:{3,4}){
      Node n;n.gradient.sizes={b,17,h,w};n.input.sizes={b,c,2*h,2*w};n.weight.sizes={17,c,kernel,kernel};
      n.args[3].ints={2,2};n.args[4].ints={1,1};n.args[5].ints={1,1};n.args[8].scalar=1;
      n.args[9].kind=Value::Bools;n.args[9].bools={true,false,false};
      const int64_t width=c<=64?64:128;
      assert(conv_bwd_s2_ok(n)==(b*h*w*width%256==0));
      n.args[9].bools[0]=false;assert(!conv_bwd_s2_ok(n));
    }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'admission.cpp',Path(directory)/'admission'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined',str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)


if __name__=='__main__':
    unittest.main()
