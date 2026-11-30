"""Execute the actual dense-view normalization without loading native/NPU code."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class DenseGradientMutationTest(unittest.TestCase):
    def test_actual_normalization_preserves_storage_aliases_and_guards(self):
        source=r'''
#include "adam_layout.h"
#include <optional>
#include <unordered_set>
#include <cassert>
namespace c10 {using IntArrayRef=std::vector<int64_t>;}
int views=0;
namespace at {
struct Sizes:std::vector<int64_t>{Sizes(const std::vector<int64_t>& s):std::vector<int64_t>(s){}std::vector<int64_t> vec()const{return *this;}};
struct Tensor {
 std::vector<int64_t> shape;int storage=0;bool device=true,contiguous=true,valid=true;
 bool defined()const{return valid;}int64_t dim()const{return int64_t(shape.size());}
 int64_t numel()const{int64_t n=1;for(auto s:shape)n=adam_layout::layout_product(n,s);return n;}
 bool is_contiguous()const{return contiguous;}Sizes sizes()const{return Sizes(shape);}
 Tensor view(std::vector<int64_t> sizes)const{++views;auto result=*this;result.shape=std::move(sizes);return result;}
};
}
bool is_xdna(const at::Tensor& t){return t.device;}
struct Value {
 bool tensor;at::Tensor value;
 Value(at::Tensor t):tensor(true),value(std::move(t)){}
 Value(int):tensor(false){}
 bool isTensor()const{return tensor;}const at::Tensor& toTensor()const{return value;}
};
namespace torch {namespace jit {using Stack=std::vector<Value>;}}
#include "dense_views.inc"
int main(){
 for(const std::string operation:{"aten::add.Tensor","aten::add_.Tensor","aten::mul.out"}) {
  for(int64_t n:{1,64,65,195,257,36864}) {
   at::Tensor original{{n},17};torch::jit::Stack stack{original,original,1};
   const auto shape=dense_views::substitute(operation,stack,0);
   assert(shape && *shape==original.shape);
   const auto& a=stack[0].toTensor();const auto& b=stack[1].toTensor();
   assert(a.shape.size()==4 && a.shape[1]<=128 && a.shape[2]==1 && a.shape[3]==1 && a.numel()==n);
   assert(a.storage==17 && b.storage==17 && a.shape==b.shape);
   assert(!dense_views::substitute(operation,stack,0));
   dense_views::restore(stack,0,*shape);assert(stack[0].toTensor().shape==original.shape);
  }
 }
 // No arbitrary rank cap; established dense leading-row/last-axis layout.
 for(const std::vector<int64_t> shape:std::vector<std::vector<int64_t>>{{3,65},{2,3,65},{1,2,1,3,65},std::vector<int64_t>(64,1)}) {
  torch::jit::Stack stack{at::Tensor{shape,29},at::Tensor{{},30},1};
  const auto original=dense_views::substitute("aten::mul.out",stack,0);
  assert(original && *original==shape && stack[0].toTensor().shape[1]==shape.back());
  assert(stack[1].toTensor().shape.empty());
  dense_views::restore(stack,0,*original);assert(stack[0].toTensor().shape==shape);
 }
 for(int invalid=0;invalid<5;++invalid){
  at::Tensor a{{195},1},b=a;
  if(invalid==0)b.shape={65};
  if(invalid==1)b.device=false;
  if(invalid==2)b.contiguous=false;
  if(invalid==3)a.shape=b.shape={0};
  if(invalid==4)a.shape=b.shape={1,195,1,1};
  torch::jit::Stack stack{a,b,1};const auto before=views;
  assert(!dense_views::substitute("aten::add_.Tensor",stack,0));
  assert(views==before && stack[0].toTensor().shape==a.shape && stack[1].toTensor().shape==b.shape);
 }
 torch::jit::Stack untouched{at::Tensor{{195},1}};
 assert(!dense_views::substitute("aten::unrecognized.",untouched,0));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'dense.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
            compiled=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                     '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            completed=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr)


if __name__=='__main__':unittest.main()
