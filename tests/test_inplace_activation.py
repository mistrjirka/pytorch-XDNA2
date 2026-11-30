"""Actual lazy in-place activation helper preserves ownership and mutation epochs."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class InplaceActivationTest(unittest.TestCase):
    def test_actual_shared_helper(self):
        text=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        begin=text.index('std::optional<std::vector<XdnaLazySegment>> with_activation(')
        compose=text[begin:text.index('// act(self)',begin)]
        begin=text.index('bool lazy_activation_inplace(')
        helper=text[begin:text.index('// relu\'s backward',begin)]
        code=r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
enum class XdnaAct {None,Relu,Leaky};
struct Allocation;
namespace at {
struct Tensor {std::shared_ptr<Allocation> allocation;bool defined()const{return bool(allocation);}};
struct Scalar {float value;template<class T>T to()const{return T(value);}};
namespace _ops {struct relu_ {};struct leaky_relu_ {};}
}
void xdna_cpu_fallback() {}
int fallbacks=0;
namespace at::native {
template<auto F,class Op>struct call_fallback_fn {
 static Tensor& call(Tensor& self){++fallbacks;return self;}
 static Tensor& call(Tensor& self,const Scalar&){++fallbacks;return self;}
};
}
struct XdnaLazySegment {at::Tensor source;XdnaAct act=XdnaAct::None;float slope=0;};
struct XdnaVirtualValue {
 enum class Composite {None,Other};Composite composite=Composite::None;
 std::shared_ptr<int> rows;std::vector<XdnaLazySegment> segments;
};
struct Allocation {std::mutex virtual_mutex;std::shared_ptr<XdnaVirtualValue> virtual_value;
 int write_epoch=7,retired=0;};
bool enabled=true,valid_layout=true,snapshot_ok=true;
int snapshots=0;
bool lazy_pointwise_enabled(){return enabled;}
bool lazy_layout_ok(const at::Tensor&){return valid_layout;}
auto consumable_value_of(const at::Tensor& self){return self.allocation->virtual_value;}
auto* allocation_from_tensor(const at::Tensor& self){return self.allocation.get();}
void retire_observed_device_value(Allocation* allocation){++allocation->retired;}
at::Tensor snapshot_ready_rows(const at::Tensor&,std::shared_ptr<int> rows){
 ++snapshots;if(!snapshot_ok)return {};
 auto allocation=std::make_shared<Allocation>();allocation->virtual_value=std::make_shared<XdnaVirtualValue>();
 allocation->virtual_value->rows=rows;return {allocation};
}
XdnaLazySegment plain_segment(const at::Tensor& source){return {source};}
'''+compose+helper+r'''
int main(){
 for(const auto act:{XdnaAct::Relu,XdnaAct::Leaky}) {
  const float slope=act==XdnaAct::Relu?0.f:.2f;
  auto allocation=std::make_shared<Allocation>();at::Tensor self{allocation};
  auto before=std::make_shared<XdnaVirtualValue>();before->rows=std::make_shared<int>(17);
  allocation->virtual_value=before;
  assert(lazy_activation_inplace(self,act,slope));
  auto next=allocation->virtual_value;
  assert(next!=before && !next->rows && before->rows && before->segments.empty());
  assert(next->segments.size()==1 && next->segments[0].act==act && next->segments[0].slope==slope);
  const auto saved=next->segments[0].source;
  assert(saved.allocation!=allocation && saved.allocation->virtual_value->rows==before->rows);
  assert(allocation->write_epoch==8 && allocation->retired==1);
  // A second pending transform is NOT flattened or silently recomputed.
  assert(!lazy_activation_inplace(self,act,slope));
  assert(allocation->virtual_value==next && allocation->write_epoch==8 && allocation->retired==1);
  before=std::make_shared<XdnaVirtualValue>();before->segments={{saved}};allocation->virtual_value=before;
  assert(lazy_activation_inplace(self,act,slope));
  assert(before->segments[0].act==XdnaAct::None);
  assert(allocation->virtual_value->segments[0].act==act && allocation->write_epoch==9);
  allocation->virtual_value=std::make_shared<XdnaVirtualValue>();allocation->virtual_value->rows=before->rows;
 }
 auto allocation=std::make_shared<Allocation>();at::Tensor self{allocation};
 auto before=std::make_shared<XdnaVirtualValue>();before->rows=std::make_shared<int>(3);allocation->virtual_value=before;
 snapshot_ok=false;assert(!lazy_activation_inplace(self,XdnaAct::Leaky,.25f));
 assert(allocation->virtual_value==before && allocation->write_epoch==7 && allocation->retired==0);
 enabled=false;assert(!lazy_activation_inplace(self,XdnaAct::Relu,0));
 assert(allocation->virtual_value==before);
 enabled=true;snapshot_ok=true;
 const auto previous_snapshots=snapshots;
 const auto nan=std::numeric_limits<float>::quiet_NaN(),inf=std::numeric_limits<float>::infinity();
 for(float slope:{2.f,1.0001f,inf,-inf,nan,std::numeric_limits<float>::denorm_min()}) {
  assert(!lazy_activation_inplace(self,XdnaAct::Leaky,slope));
  assert(allocation->virtual_value==before && allocation->write_epoch==7 && allocation->retired==0);
  const auto calls=fallbacks;
  assert(&leaky_relu__xdna(self,at::Scalar{slope})==&self && fallbacks==calls+1);
  assert(allocation->virtual_value==before && allocation->write_epoch==7 && allocation->retired==0);
  assert(snapshots==previous_snapshots);
 }
 // Admitted finite slopes use the shared helper, not fallback.
 for(float slope:{0.f,.2f,.25f,1.f,-.25f}) {
  allocation->virtual_value=before;
  const auto calls=fallbacks;
  assert(&leaky_relu__xdna(self,at::Scalar{slope})==&self && fallbacks==calls);
  assert(allocation->virtual_value!=before && allocation->virtual_value->segments[0].slope==slope);
 }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'inplace.cpp',Path(directory)/'inplace'
            cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
            self.assertEqual(run.returncode,0,run.stderr)


if __name__=='__main__':unittest.main()
