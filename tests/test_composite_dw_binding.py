"""Actual composite registration loop: direct authority, optional copies and rechecks."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CompositeDwBindingTest(unittest.TestCase):
    def test_actual_registration_uses_exact_private_rows_without_wide_copy(self):
        native = (ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        begin = native.index('  static std::optional<dw_stream::DirectRows> describe_row_input(')
        admission = native[begin:native.index('  // Actual published rows', begin)]
        begin = native.index('  std::vector<chain_exec::RowProjection> composite_values;', native.index('Conv3x3wDwInputs prepare_dw_field_inputs(const Conv3x3wDwPlan& geometry,Conv3x3wDwInputs published)'))
        registration = native[begin:native.index('  std::vector<chain_exec::Targets> targets', begin)]
        begin = native.index('struct DwInputPreparation {')
        preparation = native[begin:native.index('std::shared_ptr<DwInputPreparation> describe_dw_field_inputs', begin)]
        begin = native.index('      std::optional<chain_exec::RowProjection> projection;', native.index('      const auto& shape=layout->shapes[*piece];'))
        copy_declaration = native[begin:native.index('      result->composites.push_back', begin)]
        source = r'''
#include "flat_composite.h"
#include "row_copy.h"
#include "dw_stream.h"
#include "row_input_projection.h"
#include "step_schedule.h"
#include <cassert>
#include <functional>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
struct Packed {std::vector<uint16_t>data;void*ptr;void*bo=this;size_t bytes;
 explicit Packed(size_t n):data(n/2),ptr(data.data()),bytes(n){}};
struct XdnaConvRows {const uint16_t*base=nullptr;Packed*npu=nullptr;std::shared_ptr<Packed>buffer;
 int64_t row_stride=64,margin=0,block_stride=0,strips=1,wp=0;bool zero_channels=false;};
using Conv3x3wDwPlan=dw_stream::Plan;
struct XdnaConv3x3wDwRuntime {static constexpr int64_t kKStep=64,kGroupOutRows=2048;
''' + admission + r'''
};
struct CompletedCompositeRoot {flat_composite::Layout layout;std::vector<std::shared_ptr<XdnaConvRows>>pieces;};
namespace at {struct Tensor {step_graph::Tensor view;std::shared_ptr<const CompletedCompositeRoot>root;bool current=true;};}
int lookups=0,fail_lookup=0;
auto completed_composite_root(const at::Tensor&t){++lookups;return t.current && lookups!=fail_lookup?t.root:nullptr;}
bool tensor_view_matches(const at::Tensor&t,const step_graph::Tensor&v){return row_declarations::same_view(t.view,v);}
const at::Tensor*allocation_from_tensor(const at::Tensor&t){return &t;}
bool allocation_matches(int,const at::Tensor&t){return t.current;}
namespace program_selection {struct Program {};}
namespace state_field_mapping {using Read=int;}
namespace chain_exec {
struct StateRowsRead {program_partition::Requirement needs;};
struct RowProjection {
 row_input_projection::Read read;int output=0;std::shared_ptr<Packed>rows;
 struct Work {program_partition::Requirement needs;};struct Tile {Work work;};std::vector<Tile>tiles{{{{"test",{"copy"}}}}};
 int64_t width()const{return std::max<int64_t>(128,window_inputs::padded_channels(read.channels));}
};
int allocations=0,copies=0,declarations=0;
struct Grid {
 int64_t wp;Grid(int64_t,int64_t,int64_t w):wp(w+2){}
 static int64_t blocks(int64_t channels){return (window_inputs::padded_channels(channels)+127)/128;}
 auto out(int)const{++allocations;return std::make_shared<Packed>(1<<20);}
 auto row_value(std::shared_ptr<Packed>buffer,int64_t,int64_t stride,bool)const{
  auto rows=std::make_shared<XdnaConvRows>();rows->npu=buffer.get();rows->buffer=buffer;rows->row_stride=stride;return rows;
 }
 struct Target {void*bo;};
 std::optional<Target>npu_rows(const XdnaConvRows&rows,int64_t,int64_t,int64_t)const{return Target{rows.npu->bo};}
};
struct OutsideSource {int64_t rs=0;std::vector<Grid::Target>at;};
using StreamList=program_stream::StreamList;
bool bind_projection_input(RowProjection&,const OutsideSource&){return true;}
void prepare_projection_packet(RowProjection&,const Grid&){}
void lower_projection(RowProjection&,StreamList&){++copies;throw std::runtime_error("copy reached");}
RowProjection describe_projection(row_input_projection::Read read,const Grid&){++declarations;return {std::move(read)};}
}
''' + preparation + r'''
namespace adam_engine {const at::Tensor&tensor_argument_at(const step_graph::Argument&argument,const std::vector<at::Tensor>&values,int){return values.at(argument.index);}}
struct Conv3x3wDwInputs {std::shared_ptr<XdnaConvRows>input,gradient;};
Conv3x3wDwInputs run(const std::shared_ptr<DwInputPreparation>&preparation,const Conv3x3wDwPlan&geometry,const std::vector<at::Tensor>&original){
 Conv3x3wDwInputs result;const chain_exec::Grid grid(geometry.batch,geometry.h,geometry.w);
 chain_exec::StreamList streams,row_streams;std::vector<std::shared_ptr<const program_selection::Program>>owners,row_owners;
 std::vector<std::pair<at::Tensor,int>>row_versions;
''' + registration + r'''
 throw std::runtime_error("unexpected streams");
}
std::optional<chain_exec::RowProjection> describe(int64_t width){
 step_graph::Read value;const auto*read=&value;step_graph::Tensor physical;
 const std::array<int64_t,4>shape{2,64,4,width};chain_exec::Grid grid(2,4,width);
''' + copy_declaration + r'''
 return projection;
}
int main(){
 assert(describe(33) && !describe(65) && chain_exec::declarations==1);
 for(int64_t width:{33,65}){
  flat_composite::Layout layout{{{2,64,4,width},{2,64,2,(width+1)/2}}};
  auto root=std::make_shared<CompletedCompositeRoot>(CompletedCompositeRoot{layout,{}});
  for(auto shape:layout.shapes){
   auto buffer=std::make_shared<Packed>(1<<20);auto rows=std::make_shared<XdnaConvRows>();
   rows->buffer=buffer;rows->npu=buffer.get();rows->wp=shape[3]+2;rows->margin=rows->wp+1;
   rows->base=buffer->data.data()+rows->margin*64;root->pieces.push_back(rows);
  }
  step_graph::Read read;read.view.sizes={2,64,4,width};read.view.strides={layout.row,4*width,width,1};read.view.dtype="BFloat16";
  at::Tensor tensor{read.view,root};std::vector<at::Tensor>original{tensor};
  auto prep=std::make_shared<DwInputPreparation>();prep->composites.push_back({DwInputPreparation::Role::Gradient,read,layout,0,describe(width),{}});
  dw_stream::Plan geometry;geometry.batch=2;geometry.h=4;geometry.w=width;geometry.wp=width+2;geometry.groups=1;geometry.cout=64;geometry.strips=1;
  const int before_allocations=chain_exec::allocations,before_copies=chain_exec::copies;
  lookups=0;fail_lookup=0;const auto result=run(prep,geometry,original);
  assert(result.gradient==root->pieces[0] && !result.input && lookups==2);
  assert(chain_exec::allocations==before_allocations && chain_exec::copies==before_copies);
  std::weak_ptr<Packed>owner=result.gradient->buffer;root->pieces[0].reset();assert(!owner.expired());root->pieces[0]=result.gradient;
  // Source authority is rechecked even when registration has no streams.
  lookups=0;fail_lookup=2;bool rejected=false;try{run(prep,geometry,original);}catch(const std::runtime_error&){rejected=true;}assert(rejected);fail_lookup=0;
  for(int failure:{0,1,2}){
   auto bad=original;
   if(failure==0)bad[0].current=false;
   if(failure==1)++bad[0].view.offset;
   if(failure==2)bad[0].view.strides[0]--;
   rejected=false;try{run(prep,geometry,bad);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  }
  // No supported copy means fail closed. Narrow retains its declared fallback.
  root->pieces[0]->npu->bytes=2;lookups=0;rejected=false;
  if(width==33)prep->composites[0].program=std::make_shared<program_selection::Program>();
  try{run(prep,geometry,original);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  assert(chain_exec::copies==before_copies+(width==33));
 }
 assert(chain_exec::allocations==1 && chain_exec::copies==1);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory)/'binding.cpp'
            binary = cpp.with_suffix('')
            cpp.write_text(source)
            built = subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                    '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            result = subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__ == '__main__':
    unittest.main()
