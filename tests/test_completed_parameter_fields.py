"""Declared completed-root coefficient prefixes, caches and physical formats."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from cpp_program_catalogue import catalogue_setup
from program_catalogue import catalogue

class CompletedParameterFieldsTest(unittest.TestCase):
 def compile_run(self,source):
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'check.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
   result=subprocess.run(['c++','-std=c++20','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr)
   result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=30)
   self.assertEqual(result.returncode,0,result.stderr)
 def test_actual_completed_root_prefix_cache_roles_orders_and_legacy_precedence(self):
  text=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  start=text.index('PackedParameter* matching_parameter_pack(')
  getter=text[start:text.index('bool mapped_parameter_current(',start)]
  start=text.index('void append_parameter_pack(')
  append=text[start:text.index('// A selected consumer declares',start)]
  start=text.index('void prepare_completed_parameter_field(')
  prepare=text[start:text.index("// A coefficient field's streams",start)]
  self.compile_run(r'''
#include "parameter_layout.h"
#include "field_gradient_layout.h"
#include <atomic>
#include <cassert>
#include <functional>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
constexpr int64_t kChunk=1024,kInObj=5120,kObj=32768;
using StateField=state_fields::Field;using FlatStateOrder=state_fields::Flat;
struct Conv3x3wPacked {std::vector<uint16_t>data;size_t bytes;void*bo=this;
 explicit Conv3x3wPacked(size_t n):data(n/2),bytes(n){}};
struct PackedParameter {parameter_pack::Layout layout;bool ready=false;
 std::shared_ptr<Conv3x3wPacked>headers,result,scratch;};
struct StateFieldValue {
 std::shared_ptr<Conv3x3wPacked>state;int64_t first,values;int stamp;StateField field;state_fields::Order order;
 mutable std::vector<std::shared_ptr<PackedParameter>>parameter_packs;
 mutable std::shared_ptr<Conv3x3wPacked>flat_parameter_state;
};
std::shared_ptr<StateFieldValue>current;
namespace at {constexpr int kBFloat16=1;
struct Tensor {std::vector<int64_t>shape;int offset=0;bool contiguous=true;
 size_t dim()const{return shape.size();}int64_t size(size_t i)const{return shape.at(i);}
 int scalar_type()const{return kBFloat16;}bool is_contiguous()const{return contiguous;}int storage_offset()const{return offset;}
 struct Storage{void*unsafeGetStorageImpl()const{return nullptr;}};Storage storage()const{return {};}};}
int epoch=7;
auto*allocation_from_tensor(const at::Tensor&){return &epoch;}
auto*xdna_allocation_of(void*){return &epoch;}
bool allocation_matches(int stamp,int actual){return stamp==actual;}
bool is_xdna(const at::Tensor&){return true;}
auto state_field_owner(const at::Tensor&){return current;}
std::shared_ptr<const StateFieldValue>whole_state_field_input(const at::Tensor&weight){
 int64_t count=1;for(auto size:weight.shape)count*=size;
 return current && current->stamp==epoch && !weight.offset && weight.contiguous && current->values==count?current:nullptr;
}
struct Param {std::array<std::shared_ptr<PackedParameter>,2>packed;};Param legacy;bool legacy_current=false;
Param*find_param(const at::Tensor&){return &legacy;}
bool packed_current(const Param&,const at::Tensor&){return legacy_current;}
struct Member {std::array<void*,3>storages{};std::array<int,3>pmv{};std::array<std::shared_ptr<PackedParameter>,2>packed;};
struct Arena {bool alive()const{return true;}std::vector<Member>members;};
std::vector<std::unique_ptr<Arena>>arenas;
auto&flat_arenas(){return arenas;}
std::atomic<int>g_npu_mode{2};
'''+getter+r'''
namespace program_selection {struct Program {};}
namespace chain_exec {
struct Entry {std::string family,key,args;std::map<std::string,int>selectors;};using StreamList=std::vector<Entry>;
struct Target {void*bo;uint64_t offset;};using Targets=std::map<int,std::vector<Target>>;
}
namespace program_stream {struct Catalogue {std::string submission_key(const std::string&family,const std::string&key)const{return family+":"+key;}};
auto catalogue(){return Catalogue{};}}
using WeightUpdateOwners=std::vector<std::shared_ptr<const program_selection::Program>>;
int allocations=0,submissions=0,gathers=0,builds=0;
std::vector<std::function<void()>>operations;std::function<void()>during;
auto own_buffer(size_t bytes){++allocations;return std::make_shared<Conv3x3wPacked>(bytes);}
void prepare_parameter_pack(std::shared_ptr<PackedParameter>&packed,parameter_pack::Shape shape,bool dx,int64_t slot,int64_t stride,
 parameter_matrix::Projection projection){
 ++builds;packed=std::make_shared<PackedParameter>();
 packed->layout=parameter_pack::layout(shape,parameter_matrix::transposed(projection,dx),slot,stride,{1,2,2,4},projection);
 packed->headers=own_buffer(packed->layout.headers_bytes);packed->result=own_buffer(packed->layout.result_bytes);
 packed->scratch=own_buffer(parameter_pack::Layout::scratch_bytes);
}
template<class Source>void append_gradient_gather_input(const Source&layout,Conv3x3wPacked&input,size_t base,int stamp,const at::Tensor&,
 state_fields::Order order,int64_t first,int64_t count,const std::shared_ptr<Conv3x3wPacked>&destination,
 const std::shared_ptr<const program_selection::Program>&,chain_exec::StreamList&streams,std::vector<chain_exec::Targets>&targets,
 WeightUpdateOwners&,std::vector<std::shared_ptr<Conv3x3wPacked>>&,StateField field){
 assert(stamp==epoch && !first && count==layout.values && field==StateField::Parameter && std::holds_alternative<FlatStateOrder>(order));
 ++gathers;streams.push_back({"parameter_pack","gather","",{}});targets.push_back({});
 operations.push_back([layout,&input,base,destination]{for(int64_t i=0;i<layout.values;++i)
  destination->data[parameter_pack::parameter_word(i)]=input.data[base/2+layout.word(i)];});
}
void submit_weight_update(const chain_exec::StreamList&streams,const std::vector<chain_exec::Targets>&targets,
 const WeightUpdateOwners&,void*,const char*){
 assert(streams.size()==targets.size());
 for(const auto&packed:current->parameter_packs)assert(packed->ready);
 ++submissions;for(const auto&operation:operations)operation();operations.clear();if(during)during();
}
'''+append+prepare+r'''
void install(const at::Tensor&weight,StateField field,bool native=false){
 int64_t values=1;for(auto n:weight.shape)values*=n;
 auto state=own_buffer(size_t((values+1023)/1024+1)*kInObj*2);
 state_fields::Order order=FlatStateOrder{};if(native)order=state_fields::Native{256,128};
 current=std::make_shared<StateFieldValue>();current->state=state;current->first=1;current->values=values;
 current->stamp=epoch;current->field=field;current->order=order;
 field_gradient_layout::Source source{values,field,order};
 for(int64_t i=0;i<values;++i)state->data[kInObj+source.word(i)]=uint16_t(i*4051+37);
}
void check_normalized(){
 if(current->field==StateField::Parameter && std::holds_alternative<FlatStateOrder>(current->order)){
  assert(!current->flat_parameter_state);return;
 }
 assert(current->flat_parameter_state);
 for(int64_t i=0;i<current->values;++i)
  assert(current->flat_parameter_state->data[parameter_pack::parameter_word(i)]==uint16_t(i*4051+37));
}
int main(){
 auto program=std::make_shared<const program_selection::Program>();
 for(bool native:{false,true})for(int role=0;role<3;++role){
  // The native root order256x128 is deliberately DIFFERENT from this
  // full logical weight view128x256. All old physical roles are legal.
  at::Tensor weight{{native?256:64,native?128:64,native?3:1,native?3:1}};
  install(weight,StateField(role),native);const auto saved=current->state->data;
  int before=gathers;
  prepare_completed_parameter_field(weight,parameter_layout::Forward{0},program);
  assert(current->parameter_packs.size()==1 && current->parameter_packs[0]->ready);
  assert(gathers-before==int(native || role!=0));check_normalized();
  auto*forward=matching_parameter_pack(weight,false,10,0,0,parameter_matrix::Original{});assert(forward);
  assert(!matching_parameter_pack(weight,true,10,0,0,parameter_matrix::Original{}));
  const int warm=submissions;
  prepare_completed_parameter_field(weight,parameter_layout::Forward{0},program);assert(submissions==warm);
  prepare_completed_parameter_field(weight,parameter_layout::Dx{9,0},program);
  assert(current->parameter_packs.size()==2 && gathers-before==int(native || role!=0));
  assert(matching_parameter_pack(weight,true,9,0,0,parameter_matrix::Original{}));
  assert(!matching_parameter_pack(weight,true,10,0,0,parameter_matrix::Original{}));
  prepare_completed_parameter_field(weight,parameter_layout::Dx{10,0},program);
  assert(current->parameter_packs.size()==3 && matching_parameter_pack(weight,true,10,0,0,parameter_matrix::Original{}));
  assert(current->state->data==saved);
  // Old legitimate context formats retain precedence over root variants.
  legacy.packed[0]=current->parameter_packs[1];legacy_current=true;
  assert(matching_parameter_pack(weight,false,10,0,0,parameter_matrix::Original{})==legacy.packed[0].get());
  legacy_current=false;legacy.packed={};
  ++epoch;assert(!matching_parameter_pack(weight,false,10,0,0,parameter_matrix::Original{}));--epoch;
  weight.offset=1;assert(!matching_parameter_pack(weight,false,10,0,0,parameter_matrix::Original{}));
 }
 struct Case {parameter_pack::Shape shape;parameter_matrix::Projection projection;int64_t stride;};
 const std::vector<Case>cases{{{17,17,5},parameter_matrix::Columns{},0},
  {{3,128,7},parameter_matrix::Stem{2,3},0},
  {{64,64,4},parameter_matrix::FourForward{true,false},3},
  {{64,64,4},parameter_matrix::FourReverse{true},1},
  {{192,128,3},parameter_matrix::ChannelGroups{{128,64}},0},
  {{20,17,1},parameter_matrix::PixelColumns{pixel_columns::Layout{5,4}},0}};
 for(const auto&test:cases)for(bool dx:{false,true}){
  at::Tensor weight{{test.shape.cout,test.shape.cin,test.shape.kernel,test.shape.kernel}};
  install(weight,StateField::SecondMoment);
  parameter_layout::Packing demand=dx?parameter_layout::Packing{parameter_layout::Dx{10,test.stride,test.projection}}:
      parameter_layout::Packing{parameter_layout::Forward{test.stride,test.projection}};
  prepare_completed_parameter_field(weight,demand,program);check_normalized();
  const auto&layout=current->parameter_packs[0]->layout;
  assert(parameter_matrix::same(layout.projection,test.projection) && layout.transpose==parameter_matrix::transposed(test.projection,dx));
  assert(matching_parameter_pack(weight,dx,10,test.stride,0,test.projection));
 }
 at::Tensor weight{{64,64,1,1}};install(weight,StateField::FirstMoment);
 during=[]{++epoch;};bool rejected=false;
 try{prepare_completed_parameter_field(weight,parameter_layout::Forward{0},program);}catch(const std::runtime_error&){rejected=true;}
 assert(rejected && current->parameter_packs.empty() && !current->flat_parameter_state);
}
''')

 def test_actual_common_declaration_selection_and_completion_authority(self):
  text=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
  start=text.index('  void declare_parameter_field_prefixes()')
  methods=text[start:text.index('  void bind_parameter_versions()',start)]
  start=text.index('  bool load_selected_stream(size_t prerequisites)')
  load=text[start:text.index('  void dispatch()',start)]
  start=text.index('stage_prerequisite[k] = selected_chain_program(')
  prerequisite=text[start:text.index(';',start)+1]
  code=r'''
#include "parameter_layout.h"
#include "parameter_pack_layout.h"
#include "program_stream.h"
#include "step_schedule.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <memory>
#include <span>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
namespace at {struct Tensor {bool ready=true;};}
struct Node {size_t seq;bool done;at::Tensor weight;};
namespace chain_match {const at::Tensor*tensor_arg(const Node&node,size_t){return &node.weight;}}
struct SelectedProgram {int id;};struct ChainProgram{int id;};
using StreamList=program_stream::StreamList;
std::map<int,ChainProgram>programs;
ChainProgram*selected_chain_program(const SelectedProgram&program,std::span<program_stream::Stream>){return &programs.emplace(program.id,ChainProgram{program.id}).first->second;}
std::atomic<int>g_selected_submissions{0};bool lazy_debug(){return false;}
int declarations=0,submissions=0;std::vector<int>owners;bool legacy_current=false;
namespace adam_engine {
bool whole_state_field_input(const at::Tensor&weight){return weight.ready;}
void prepare_completed_parameter_field(const at::Tensor&,const parameter_layout::Packing&,const std::shared_ptr<const SelectedProgram>&program){++submissions;owners.push_back(program->id);}
}
bool npu_adam_current(const at::Tensor&,bool,int64_t,int64_t,int,const parameter_matrix::Projection&){return legacy_current;}
struct Exec {
 std::vector<std::vector<parameter_layout::Request>>parameter_layouts{1};
 std::vector<std::pair<size_t,size_t>>parameter_field_requests;
 std::vector<std::shared_ptr<Node>>order;
 std::vector<std::shared_ptr<const SelectedProgram>>selected_kernels;
 std::vector<program_stream::ScheduledKernel>program_stages;
 StreamList stream;
 struct Segment {ChainProgram*program;size_t first,count;};std::vector<Segment>segments;
 ChainProgram*prog=nullptr;struct {const char*what="test";}contract;
 bool skip(const char*){return false;}
 void request_parameter_layout(const parameter_layout::Request&,const at::Tensor&){++declarations;}
'''+methods+load+r'''
};
int main(){
 auto&c=program_stream::catalogue();
SETUP
 Exec execution;execution.order={std::make_shared<Node>(Node{20,true,{true}}),std::make_shared<Node>(Node{21,true,{true}})};
 step_graph::Tensor view{1,{64,64,1,1},{64,1,1,1},0,"BFloat16"};view.field_root=step_graph::FieldRoot{4096,0};
 parameter_layout::Request request{{0,1},parameter_layout::Forward{0},{view,{1,{}},{}}};
 execution.parameter_layouts[0]={request,request};
 // Unstamped external host/cold inputs remain on their original path.
 auto external=request;external.value.view.field_root.reset();execution.parameter_layouts[0].push_back(external);
 execution.declare_parameter_field_prefixes();assert(execution.parameter_field_requests.size()==2);
 auto needs=execution.parameter_field_kernels();assert(needs.size()==2);
 for(const auto&kernel:needs)assert(kernel.optional_runs);
 // One optional declaration admits zero, one, or MANY real PP streams.
 for(int count:{0,1,17}){
  StreamList streams;for(int i=0;i<count;++i)streams.push_back({"parameter_pack","key","args",{}});
  program_stream::validate_schedule({needs[0]},streams,program_stream::catalogue());
 }
 for(int i=0;i<4;++i)execution.selected_kernels.push_back(std::make_shared<const SelectedProgram>(SelectedProgram{10+i}));
 assert(execution.prepare_parameter_fields());assert(submissions==2 && owners==std::vector<int>({10,11}));
 legacy_current=true;assert(execution.prepare_parameter_fields());assert(submissions==2);legacy_current=false;
 execution.order[0]->weight.ready=false;assert(execution.prepare_parameter_fields());assert(submissions==2);
 execution.order[0]->weight.ready=true;
 execution.parameter_layouts[0][0].value.producer=20;execution.order[0]->done=false;
 assert(!execution.prepare_parameter_fields() && submissions==2);execution.order[0]->done=true;
 assert(execution.prepare_parameter_fields() && submissions==4);
 // Prefix indexes precede legacy forward prerequisites AND ordinary main
 // kernels. The actual loader must not bind the prefix or prerequisite image
 // to the main stream; the actual forward prerequisite lookup shifts too.
 execution.program_stages={program_stream::ScheduledKernel{needs[0].needs}};
 execution.stream={{"parameter_pack","main","args",{}}};
 assert(execution.load_selected_stream(1) && execution.prog->id==13);
 const auto&selected_kernels=execution.selected_kernels;
 const auto&parameter_field_requests=execution.parameter_field_requests;
 size_t k=0,declared=0;
 std::vector<ChainProgram*>stage_prerequisite(1);
 std::vector<StreamList>prerequisite_runs{execution.stream};
'''+prerequisite+r'''
 assert(stage_prerequisite[0]->id==12);
}
'''
  self.compile_run(code.replace('SETUP',catalogue_setup(catalogue())))

if __name__=='__main__':unittest.main()
