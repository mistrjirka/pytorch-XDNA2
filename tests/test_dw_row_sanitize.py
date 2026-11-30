"""Actual dW private-row preparation preserves direct sources and zeroes only new BOs."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]


class DwRowSanitizeTest(unittest.TestCase):
 def test_actual_optional_row_loop_uses_direct_authority_or_private_valid_pixel_copy(self):
  native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  chain=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
  a=native.index('std::shared_ptr<XdnaConvRows> conv_direct_input(const at::Tensor& x, bool partial_chunks) {')
  direct=native[a:native.index('\n\nstd::optional<ConvPrologueInput>',a)]
  a=native.index('  static std::optional<dw_stream::DirectRows> describe_row_input(')
  admission=native[a:native.index('  // Actual published rows',a)]
  a=chain.index('std::optional<window_inputs::RowStorage> describe_row_storage(')
  layout=chain[a:chain.index('\nstruct Grid {',a)]
  a=chain.index('bool same_row_publication(');same=chain[a:chain.index('std::optional<OutsideSource>',a)]
  a=native.index('  struct RowOperand {');operand=native[a:native.index('  std::vector<RowOperand>',a)]
  a=native.index('  std::vector<std::pair<at::Tensor,allocation_version::Stamp>> row_versions;')
  prepare=native[a:native.index('  std::vector<chain_exec::RowProjection> composite_values;',a)]
  a=native.index('  const auto recheck_rows=[&]');recheck=native[a:native.index('  recheck_composites();recheck_rows();',a)]
  a=native.index('  for(const auto& operand:preparation->rows)declared.emplace_back(');declaration=native[a:native.index('\n',a)]
  code=r'''
#include "row_copy.h"
#include "row_declarations.h"
#include "step_schedule.h"
#include <cassert>
#include <atomic>
#include <cstring>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
namespace allocation_version {using Stamp=int;}
struct Conv3x3wPacked {std::vector<uint16_t>data;void*ptr;void*bo=this;size_t bytes;
 explicit Conv3x3wPacked(size_t n):data(n/2,0xdead),ptr(data.data()),bytes(n){}};
struct XdnaConvRows {std::shared_ptr<void>buffer;const uint16_t*base=nullptr;Conv3x3wPacked*npu=nullptr;
 int64_t row_stride=64,margin=0,block_stride=0,strips=1,strip_out=0,wp=0,rows=0;bool zero_padding=false,zero_channels=false;};
struct Allocation {int epoch=7;step_graph::Tensor view;std::shared_ptr<XdnaConvRows>rows;};
namespace at {struct Tensor {std::shared_ptr<Allocation>a;bool is_neg()const{return false;}bool is_conj()const{return false;}
 int64_t size(size_t axis)const{return a->view.sizes.at(axis);}
 struct Storage {Allocation*p;auto unsafeGetStorageImpl()const{return p;}};Storage storage()const{return {a.get()};}};}
Allocation*allocation_from_tensor(const at::Tensor&t){return t.a.get();}bool allocation_matches(int stamp,const Allocation&a){return stamp==a.epoch;}
bool tensor_view_matches(const at::Tensor&t,const step_graph::Tensor&v){return row_declarations::same_view(t.a->view,v);}
namespace program_selection {struct Program {};}
using WeightUpdateOwners=std::vector<std::shared_ptr<const program_selection::Program>>;
using Conv3x3wDwPlan=dw_stream::Plan;
struct XdnaConv3x3wDwRuntime {static constexpr int64_t kKStep=64,kGroupOutRows=2048;
''' +admission+r'''
};
bool conv_direct_input_enabled(){return true;}bool conv_rows_enabled(){return true;}
struct RowsOperand {std::shared_ptr<XdnaConvRows>rows;const int*seg=nullptr;};
std::optional<RowsOperand>rows_operand(const at::Tensor&t){return RowsOperand{t.a->rows};}
''' +direct+r'''
int allocations=0,syncs=0;
auto acquire_npu_out(size_t bytes){++allocations;return std::make_shared<Conv3x3wPacked>(bytes);}
int shim_bo_sync_to_device(void*){++syncs;return 0;}
namespace chain_exec {
''' +layout+same+r'''
struct PublishedRowSource {step_graph::Tensor view;int version;XdnaConvRows rows;};
std::optional<PublishedRowSource>capture_row_storage(Allocation*a){return PublishedRowSource{a->view,a->epoch,*a->rows};}
bool published_rows_current(const at::Tensor&t,const PublishedRowSource&s){return t.a->epoch==s.version;}
struct Target {void*bo;uint64_t off;};using Targets=std::map<int,std::vector<Target>>;using StreamList=program_stream::StreamList;
}
struct DwInputPreparation {enum class Role {Input,Gradient};
''' +operand+r'''
 std::vector<RowOperand>rows;
};
namespace adam_engine {const at::Tensor&tensor_argument_at(const step_graph::Argument&a,const std::vector<at::Tensor>&values,int){return values.at(a.index);}}
struct Conv3x3wDwInputs {std::shared_ptr<XdnaConvRows>input,gradient;};
Conv3x3wDwInputs run(const std::shared_ptr<DwInputPreparation>&preparation,const dw_stream::Plan&geometry,const std::vector<at::Tensor>&original,bool mutate,Conv3x3wDwInputs result={}){
''' +prepare+recheck+r'''
 if(mutate)++original[0].a->epoch;
 recheck_rows();
 step_schedule::Kernels declared;
''' +declaration+r'''
 program_stream::validate_schedule(declared,row_streams,program_stream::catalogue());
 assert(row_streams.size()==row_targets.size() && row_owners.size()==row_targets.size());
 for(size_t i=0;i<row_streams.size();++i){const auto&copy=preparation->rows.at(i).copy;
  const auto*source=static_cast<Conv3x3wPacked*>(row_targets[i].at(0)[0].bo);
  auto*target=static_cast<Conv3x3wPacked*>(row_targets[i].at(2)[0].bo);
  assert(row_streams[i].key=="copy:"+copy.copy_key());
  for(const auto&r:copy.copies)for(int64_t n=0;n<r.count;++n)
   std::memcpy(static_cast<uint8_t*>(target->ptr)+r.target+n*r.target_step,static_cast<const uint8_t*>(source->ptr)+r.source+n*r.source_step,size_t(r.width));
 }
 recheck_rows();return result;
}
int main(){auto&catalogue=program_stream::catalogue();catalogue.keys["copy"]={"copy_","copy:"};
 catalogue.target="npu2";catalogue.profile="test";catalogue.engine_of["copy"]="copy";
 const auto needs=catalogue.select("copy",std::nullopt).needs;
 bool missing=false;try{program_stream::validate_schedule({{needs,false}}, {},catalogue);}catch(const std::invalid_argument&){missing=true;}assert(missing);
 // Lab02's tagged tanh backward already owns the complete row64 BO;
 // zero_invalid makes its three real channels safe for dW admission.
 {
  dw_stream::Plan p;p.batch=40;p.h=p.w=p.grid_w=64;p.wp=66;p.groups=86;p.strips=1;p.cout=3;
  constexpr int64_t block=11289152;
  auto buffer=std::make_shared<Conv3x3wPacked>(block*2);
  auto rows=std::make_shared<XdnaConvRows>();rows->npu=buffer.get();rows->buffer=buffer;
  rows->wp=66;rows->rows=40*66*66;rows->margin=67;rows->row_stride=64;rows->block_stride=block;
  rows->base=buffer->data.data()+67*64;rows->zero_padding=true;
  at::Tensor tensor{std::make_shared<Allocation>()};tensor.a->rows=rows;tensor.a->view.sizes={40,3,64,64};
  assert(!conv_direct_input(tensor,true));
  rows->zero_channels=true;
  auto admitted=conv_direct_input(tensor,true);assert(admitted==rows);
  assert(XdnaConv3x3wDwRuntime::describe_row_input(p,*admitted,3));
 }
 for(bool input:{false,true})for(int form:{0,1,2}){
  dw_stream::Plan p;p.batch=1;p.h=2;p.w=p.grid_w=65;p.wp=67;p.groups=1;p.strips=1;p.cin=p.real_cin=p.cout=64;
  const window_inputs::RowStorage source{1,67,268,64,form==2?128:283520,68,4352,567040};
  auto buffer=std::make_shared<Conv3x3wPacked>(source.bytes);std::fill(buffer->data.begin(),buffer->data.end(),form==0?0x5a5a:0);
  for(int64_t y=0;y<2;++y)for(int64_t x=0;x<65;++x)for(int64_t c=0;c<64;++c)
   buffer->data[size_t(source.base+(y*67+x)*64+c)]=uint16_t((y*65*64+x*64+c)*137+19);
  auto remapped=p;remapped.cin=128;bool rejected_map=false;
  try{row_copy::dw_sanitize(remapped,true,source);}catch(const std::invalid_argument&){rejected_map=true;}assert(rejected_map);
  const auto before=buffer->data;auto rows=std::make_shared<XdnaConvRows>();rows->buffer=buffer;rows->npu=buffer.get();rows->base=buffer->data.data()+source.base;
  rows->wp=67;rows->rows=268;rows->margin=68;rows->block_stride=source.block_stride;rows->zero_padding=form==1;
  at::Tensor tensor{std::make_shared<Allocation>()};tensor.a->rows=rows;tensor.a->view.sizes={1,64,2,65};tensor.a->view.strides={8320,130,65,1};tensor.a->view.dtype="BFloat16";
  auto prep=std::make_shared<DwInputPreparation>();step_graph::Read read;read.view=tensor.a->view;
  prep->rows.push_back({input?DwInputPreparation::Role::Input:DwInputPreparation::Role::Gradient,read,source,row_copy::dw_output(p,64),row_copy::dw_sanitize(p,input,source),std::make_shared<program_selection::Program>(),true});
  allocations=syncs=0;const auto prepared=run(prep,p,{tensor},false);const auto value=input?prepared.input:prepared.gradient;
  assert(value && buffer->data==before && rows->zero_padding==(form==1));
  if(form==0){assert(value!=rows && value->buffer!=rows->buffer && value->zero_padding && allocations==1 && syncs==1);
   std::vector<uint16_t>expected(value->npu->bytes/2,0);
   for(int64_t y=0;y<2;++y)for(int64_t x=0;x<65;++x)for(int64_t c=0;c<64;++c)
    expected[size_t(value->margin*64+(y*67+x)*64+c)]=before[size_t(source.base+(y*67+x)*64+c)];
   assert(value->npu->data==expected);
  }else assert(value->buffer==rows->buffer && chain_exec::same_row_publication(*value,*rows) && allocations==0 && syncs==0);
  assert(XdnaConv3x3wDwRuntime::describe_row_input(p,*value,64));
  allocations=syncs=0;const auto retained=run(prep,p,{tensor},false,prepared);
  assert((input?retained.input:retained.gradient)==value && allocations==0 && syncs==0);
  bool rejected=false;try{run(prep,p,{tensor},true);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
 }
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'sanitize.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
       '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

if __name__=='__main__':unittest.main()
