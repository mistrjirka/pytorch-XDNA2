"""Strided optimizer G needs an actual physical reader, not shape alone."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class GradientAdmissionTest(unittest.TestCase):
    def test_actual_runtime_and_metadata_eligibility(self):
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        first=native.index('bool gradient_matches(')
        eligibility=native[first:native.index('// F\'s and D\'s layouts',first)]
        first=native.index('bool flat_eligible(')
        eligibility+=native[first:native.index('// An unfinished gradient',first)]
        planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
        first=planner.index('bool optimizer_writable(')
        metadata=planner[first:planner.index('bool optimizer_plain(',first)]
        code=r'''
#include "adam_layout.h"
#include "state_field_view.h"
#include "step_graph.h"
#include <cassert>
#include <functional>
#include <numeric>
#include <string>
#include <vector>
constexpr int kXdnaType=1;
namespace at {
enum class ScalarType { BFloat16,Float };
constexpr auto kBFloat16=ScalarType::BFloat16;
struct Tensor {
 std::vector<int64_t> shape{128,128,3,3};bool present=true,plain=true,negative=false,conjugate=false;
 int64_t offset=0;int place=kXdnaType;ScalarType dtype=kBFloat16;
 bool defined()const{return present;}ScalarType scalar_type()const{return dtype;}
 struct Device{int value;int type()const{return value;}};Device device()const{return {place};}
 const auto& sizes()const{return shape;}int64_t size(size_t i)const{return shape.at(i);}
 size_t dim()const{return shape.size();}bool is_contiguous()const{return plain;}
 int64_t storage_offset()const{return offset;}bool is_neg()const{return negative;}bool is_conj()const{return conjugate;}
 int64_t numel()const{return std::accumulate(shape.begin(),shape.end(),int64_t(1),std::multiplies<int64_t>{});}
};
}
bool writable_state_tensor(const at::Tensor& t){return t.is_contiguous() && !t.storage_offset() && !t.is_neg() && !t.is_conj();}
bool writable_state_inputs(const at::Tensor&,const at::Tensor&,const at::Tensor&){return true;}
'''+eligibility+r'''
namespace metadata {
struct Tensor {bool xdna=true;std::string dtype="BFloat16";std::vector<int64_t> sizes{128,128,3,3};bool plain=true;int64_t offset=0;
 std::vector<int64_t>strides{1152,9,3,1};std::optional<step_graph::FieldRoot>field_root;};
bool contiguous(const Tensor& t){return t.plain;}
'''+metadata+r'''
}
int main(){
 at::Tensor p,g,m,v;assert(eligible(p,g,m,v)&&flat_eligible(p,g,m,v));
 g.plain=false;g.offset=7;
 assert(!eligible(p,g,m,v)&&!flat_eligible(p,g,m,v));
 assert(eligible(p,g,m,v,true)&&flat_eligible(p,g,m,v,true));
 g.negative=true;assert(!eligible(p,g,m,v,true));g.negative=false;
 g.conjugate=true;assert(!flat_eligible(p,g,m,v,true));g.conjugate=false;
 m.plain=false;assert(!eligible(p,g,m,v,true)&&!flat_eligible(p,g,m,v,true));m.plain=true;
 g.shape[0]=64;assert(!eligible(p,g,m,v,true)&&!flat_eligible(p,g,m,v,true));
 metadata::Tensor a,b,c,d;b.plain=false;b.offset=7;
 assert(metadata::optimizer_param_ok(a,b,c,d)&&metadata::optimizer_flat_ok(a,b,c,d));
 c.offset=1;assert(!metadata::optimizer_param_ok(a,b,c,d)&&!metadata::optimizer_flat_ok(a,b,c,d));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'admit.cpp',Path(directory)/'admit'
            cpp.write_text(code)
            compiled=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            subprocess.run([str(binary)],check=True,capture_output=True,text=True)
    def test_actual_fused_gradient_read_contract(self):
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        first=native.index('        const bool linear_gradient=')
        predicate=native[first:native.index('        size_t element=0;',first)]
        first=native.index('          if(linear_gradient')
        normalize=native[first:native.index('          cpu_list.push_back(cpu);',first)]
        code=r'''
#include <cassert>
#include <string>
#include <vector>
struct Tensor{bool plain=false;int copies=0;bool defined()const{return true;}bool is_contiguous()const{return plain;}
 Tensor contiguous()const{return {true,copies+1};}};
struct Value{bool none=true;Tensor parameter;bool isNone()const{return none;}
 struct List{Tensor value;Tensor get(size_t)const{return value;}};List toTensorList()const{return {parameter};}};
struct Schema{std::string op;const auto& name()const{return op;}};
int copies(const std::string& op,bool canonical,bool scale,bool found,bool is_write,size_t i=1,size_t n=15){
 Schema schema{op};std::vector<Value> originals(15);originals[0].parameter.plain=canonical;
 originals[13].none=!scale;originals[14].none=!found;size_t element=0;Tensor cpu;
'''+predicate+normalize+r'''
 return cpu.copies;
}
int main(){
 for(const auto& op:{"aten::_fused_adam_","aten::_fused_adamw_"}){
  assert(copies(op,true,false,false,true)==1);assert(copies(op,true,false,false,false)==1);
  assert(copies(op,false,false,false,true)==0);
  assert(copies(op,true,true,false,true)==0);assert(copies(op,true,false,true,true)==0);
  assert(copies(op,true,false,false,true,0)==0);assert(copies(op,true,false,false,true,1,10)==0);
 }
 assert(copies("aten::add",true,false,false,false)==0);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'fused.cpp',Path(directory)/'fused'
            cpp.write_text(code)
            compiled=subprocess.run(['c++','-std=c++17','-O1',str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            subprocess.run([str(binary)],check=True,capture_output=True,text=True)


if __name__=='__main__':unittest.main()
