"""Actual COMMON piecewise executor ordering/publication; no backend import."""
from pathlib import Path
import subprocess,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1]
class CompositeExecutionTest(unittest.TestCase):
 def test_actual_executor_retains_real_piece_owners_and_publishes_after_fence(self):
  actual=(ROOT/'xdna_train/_native/composite_execution.inc').read_text()
  native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  start=native.index('struct CompletedCompositeRoot final')
  root=native[start:native.index('std::shared_ptr<const CompletedCompositeRoot> completed_composite_root(',start)]
  code=r'''
#include "flat_composite.h"
#include "window_stream.h"
#include "row_declarations.h"
#include "execution_pipeline.h"
#include <cassert>
#include <atomic>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
namespace allocation_version {using Stamp=int;}
namespace deferred_jobs {struct Known {};struct DeviceValue {virtual ~DeviceValue()=default;virtual bool retain_after_host_read()const noexcept{return false;}};}
struct Conv3x3wPacked {std::vector<uint8_t>memory;void*ptr;void*bo=this;size_t bytes;
 explicit Conv3x3wPacked(size_t n):memory(n),ptr(memory.data()),bytes(n){}};
struct XdnaConvRows {std::shared_ptr<void>buffer;Conv3x3wPacked*npu=nullptr;int64_t row_stride=64,wp=0;bool zero_channels=false;};
'''+root+r'''
struct DeferredHostJob {std::function<void()>fn;std::mutex m;std::shared_ptr<const deferred_jobs::DeviceValue>value;
 template<class F>DeferredHostJob(F f,deferred_jobs::Known):fn(f){};};
struct Allocation {int epoch=7;std::atomic<int>write_epoch{7};std::vector<uint16_t>data;std::shared_ptr<DeferredHostJob>reader;};
namespace c10 {using SymInt=int64_t;
struct IntArrayRef {std::vector<int64_t>items;template<class T>IntArrayRef(const T&v):items(v.begin(),v.end()){};};}
namespace at {constexpr int kBFloat16=1;
struct Tensor {std::shared_ptr<Allocation>allocation=std::make_shared<Allocation>();std::vector<int64_t>shape;
 bool is_neg()const{return false;}bool is_conj()const{return false;}
 struct Storage {std::shared_ptr<Allocation>a;Allocation*unsafeGetStorageImpl()const{return a.get();}};
 Storage storage()const{return {allocation};}
 void*data_ptr()const{return allocation->data.data();}
};}
struct Meta {std::vector<int64_t>sizes;};
struct DeferredNode {std::vector<at::Tensor>inputs;std::vector<Meta>out_meta;
 std::vector<std::weak_ptr<Allocation>>outputs;bool done=true;};
std::shared_ptr<const CompletedCompositeRoot>source_root;
auto completed_composite_root(const at::Tensor&){return source_root;}
Allocation*allocation_from_tensor(const at::Tensor&t){return t.allocation.get();}
Allocation*xdna_allocation_of(Allocation*a){return a;}
int allocation_stamp(const Allocation&a){return a.write_epoch.load();}
bool allocation_matches(int stamp,const Allocation&a){return stamp==a.write_epoch.load();}
bool tensor_view_matches(const at::Tensor&t,const step_graph::Tensor&view){return t.shape==view.sizes;}
struct Segment {at::Tensor source;int source_epoch=7;};
struct XdnaVirtualValue {enum class Composite {FlatCat};Composite composite=Composite::FlatCat;std::vector<Segment>operands;};
std::shared_ptr<XdnaVirtualValue>flat_alias;
std::shared_ptr<XdnaVirtualValue>virtual_value_peek(const at::Tensor&){return flat_alias;}
bool fenced=false;int observers=0;at::Tensor published;std::function<void()>dispatch_action;
at::Tensor xdna_empty_like_shape(const std::vector<c10::SymInt>&shape,int){at::Tensor t;t.shape=shape;size_t n=1;for(auto d:shape)n*=d;t.allocation->data.resize(n);return t;}
at::Tensor cpu_alias_unchecked(const at::Tensor&t){return t;}
void set_pending_host_write(const at::Tensor&t,const std::shared_ptr<DeferredHostJob>&job){assert(fenced);++t.allocation->write_epoch;t.allocation->reader=job;}
int shim_bo_sync_from_device(void*){return 0;}const char*shim_last_error(){return "";}
void unpack_rows_into(const XdnaConvRows&rows,uint16_t*dst,c10::IntArrayRef shape){assert(fenced);++observers;size_t n=1;for(auto d:shape.items)n*=d;std::fill_n(dst,n,uint16_t(rows.wp));}
void write_prologue_object(uint8_t*dst,const void*,int64_t,int64_t,int64_t,int64_t,int64_t,int){std::fill_n(dst,4096,uint8_t(0));}
namespace chain_match {const at::Tensor*tensor_arg(const DeferredNode&node,size_t n){return n<node.inputs.size()?&node.inputs[n]:nullptr;}}
namespace chain_exec {
constexpr size_t kObj=9216,kScratchBytes=4096;constexpr int64_t kSumGroupRows=4096;
struct R {static constexpr int64_t kMaxGroups=1024,kKStep=64;};
struct Target {void*bo;uint64_t off;};using Targets=std::map<int,std::vector<Target>>;using StreamList=program_stream::StreamList;
struct OutsideSource {std::vector<Target>at;int64_t rs=0;std::optional<int>seg;};
struct Grid {int64_t B,H,W,wp,groups=1,gs=1,m_total;
 Grid(int64_t b,int64_t h,int64_t w):B(b),H(h),W(w),wp(w+2),m_total(b*(h+2)*(w+2)){}
 static int64_t bw(int64_t c){return c<=64?64:128;}static int64_t blocks(int64_t c){return (c+127)/128;}
 window_inputs::OutputBuffer output_plan(int64_t,int64_t)const{return {};}
 auto out(const window_inputs::OutputBuffer&)const{return std::make_shared<Conv3x3wPacked>(32768);}
 std::optional<Target>npu_rows(const XdnaConvRows&rows,int64_t,int64_t,int64_t)const{
  if(!rows.npu || rows.wp!=wp)return {};return Target{rows.npu->bo,0};}
 Target block(const std::shared_ptr<Conv3x3wPacked>&buffer,int64_t,int64_t,bool)const{return {buffer->bo,0};}
 auto row_value(const std::shared_ptr<Conv3x3wPacked>&buffer,int64_t,int64_t,bool)const{
  auto rows=std::make_shared<XdnaConvRows>();rows->buffer=buffer;rows->npu=buffer.get();rows->wp=wp;return rows;}
};
struct PublishedRowSource {step_graph::Tensor view;int version=7;std::shared_ptr<XdnaConvRows>rows;};using SavedSource=std::variant<PublishedRowSource>;
struct SavedSources {std::map<row_declarations::Output,SavedSource>values;std::vector<row_declarations::Output>required;
 void require(row_declarations::Output key,size_t){required.push_back(key);}
 const SavedSource*find(row_declarations::Output key)const{auto it=values.find(key);return it==values.end()?nullptr:&it->second;}};
std::map<Allocation*,PublishedRowSource>external_rows;
std::optional<PublishedRowSource>capture_row_storage(Allocation*a){auto it=external_rows.find(a);return it==external_rows.end()?std::nullopt:std::optional<PublishedRowSource>{it->second};}
std::optional<OutsideSource>published_row_input(const at::Tensor&t,const Grid&g,int64_t channels,const PublishedRowSource&saved,std::vector<std::shared_ptr<void>>&keep){
 if(!tensor_view_matches(t,saved.view) || !allocation_matches(saved.version,*allocation_from_tensor(t)))return {};
 auto target=g.npu_rows(*saved.rows,channels,0,0);if(!target)return {};
 keep.push_back(saved.rows->buffer);return OutsideSource{{*target},saved.rows->row_stride,{}};
}
struct ExecutorContract {const char*a;const char*b;const char*c;const char*d;std::function<bool()>enabled;};
struct ExecBase {
 const std::vector<std::shared_ptr<DeferredNode>>&order;const std::shared_ptr<const step_graph::Dataflow>provenance;
 SavedSources*saved_sources=nullptr;std::vector<program_stream::ScheduledKernel>program_stages;StreamList stream;
 std::vector<Targets>targets;std::shared_ptr<Conv3x3wPacked>scratch;
 ExecBase(const std::vector<std::shared_ptr<DeferredNode>>&o,size_t,const ExecutorContract&,std::shared_ptr<const step_graph::Dataflow>f):order(o),provenance(f){}
 virtual ~ExecBase()=default;virtual bool prepare_metadata()=0;virtual bool run()=0;
 virtual void declare_values(row_declarations::Table&)const=0;
 virtual void require_saved_sources(SavedSources&,size_t,size_t)const{}
 bool skip(const char*)const{return false;}static void sync(const std::shared_ptr<Conv3x3wPacked>&){}
 bool load_selected_stream(size_t){assert(program_stages.size()==stream.size());return true;}
 void dispatch(){assert(!stream.empty() && targets.size()==stream.size());fenced=true;if(dispatch_action)dispatch_action();}
};
auto acquire_npu_out(size_t bytes){return std::make_shared<Conv3x3wPacked>(bytes);}
auto acquire_packed(size_t bytes){return acquire_npu_out(bytes);}
void add_stream(StreamList&streams,const window_stream::Descriptor&d){streams.push_back({"conv3x3w",d.key(),d.args(),d.selectors()});}
void finish_node(DeferredNode&,std::vector<at::Tensor>values){assert(fenced && values.size()==1);published=std::move(values[0]);}
template<class T,class...Args>std::unique_ptr<ExecBase>prepare(const ExecutorContract&,Args&&...args){return std::make_unique<T>(std::forward<Args>(args)...);}
}
'''+actual+r'''
int main(){
 auto&catalogue=program_stream::catalogue();catalogue.profile="test";
 program_stream::Catalogue::Engine engine; // catalogue needs are set below by Python
SETUP
 for(int64_t width:{33,65}){
  flat_composite::Layout layout{{{2,64,4,width},{2,64,2,(width+1)/2}}};
  std::vector<std::shared_ptr<XdnaConvRows>>source_rows;
  for(const auto&shape:layout.shapes){chain_exec::Grid grid(shape[0],shape[2],shape[3]);source_rows.push_back(grid.row_value(grid.out({}),shape[1],0,true));}
  source_root=std::make_shared<const CompletedCompositeRoot>(layout,source_rows,7);
  step_graph::Read root;root.view.sizes={2,layout.row,1,1};root.view.strides={layout.row,1,1,1};root.view.dtype="BFloat16";
  std::vector<flat_composite::Source>sources;for(size_t i=0;i<2;++i)sources.push_back({root,{},i});
  flat_composite::Operation operation{0,layout,{sources,sources},{root,root},0,false};
  auto node=std::make_shared<DeferredNode>();node->inputs.resize(2);node->out_meta={{{2,layout.row,1,1}}};
  for(auto&input:node->inputs)input.shape=root.view.sizes;
  std::vector<std::shared_ptr<DeferredNode>>order{node};auto flow=std::make_shared<step_graph::Dataflow>();
  fenced=false;observers=0;
  {composite_exec::Exec execution(operation,order,flow);
   assert(execution.prepare_metadata());assert(execution.program_stages.size()==2);
   assert(execution.run() && fenced && observers==0);
   const auto value=std::dynamic_pointer_cast<const CompletedCompositeRoot>(published.allocation->reader->value);
   assert(value && value->layout.same(layout) && value->pieces.size()==2 && value->pieces[0]!=source_rows[0]);
  }
  // Exercise the original functional cat's external ready-row pieces too,
  // not just the already-completed logical-root branch above.
  flat_alias=std::make_shared<XdnaVirtualValue>();std::vector<flat_composite::Source>flat_sources;
  for(size_t i=0;i<2;++i){
   const auto&shape=layout.shapes[i];step_graph::Tensor parent;parent.sizes.assign(shape.begin(),shape.end());
   parent.strides={shape[1]*shape[2]*shape[3],shape[2]*shape[3],shape[3],1};parent.dtype="BFloat16";
   at::Tensor piece;piece.shape=parent.sizes;flat_alias->operands.push_back({piece,7});
   chain_exec::external_rows.emplace(piece.allocation.get(),chain_exec::PublishedRowSource{parent,7,source_rows[i]});
   flat_sources.push_back({{},parent,{}});
  }
  auto flat_operation=operation;flat_operation.sources={flat_sources,flat_sources};
  {composite_exec::Exec execution(flat_operation,order,flow);
   assert(execution.prepare_metadata());fenced=false;assert(execution.run() && fenced && observers==0);
   assert(execution.keep.size()>=4 && execution.input_versions.size()==6);
  }
  // No allocation, dispatch or publication when source epochs/view differ.
  for(int invalid:{0,1}){
   auto&piece=flat_alias->operands[0];
   if(invalid==0)++piece.source.allocation->write_epoch;else piece.source.shape[1]++;
   composite_exec::Exec execution(flat_operation,order,flow);assert(execution.prepare_metadata());
   fenced=false;const auto prior=published.allocation;assert(!execution.run() && !fenced && published.allocation==prior);
   if(invalid==0)--piece.source.allocation->write_epoch;else piece.source.shape[1]--;
  }
  {composite_exec::Exec execution(flat_operation,order,flow);assert(execution.prepare_metadata());
   const auto prior=published.allocation;auto allocation=flat_alias->operands[0].source.allocation;
   dispatch_action=[allocation]{++allocation->write_epoch;};fenced=false;bool rejected=false;
   try{execution.run();}catch(const std::runtime_error&){rejected=true;}
   assert(rejected && fenced && published.allocation==prior);dispatch_action={};--allocation->write_epoch;
  }
  flat_alias.reset();chain_exec::external_rows.clear();fenced=true;
  source_root.reset();source_rows.clear();
  const auto value=std::dynamic_pointer_cast<const CompletedCompositeRoot>(published.allocation->reader->value);
  assert(value->pieces[0]->npu && value->pieces[1]->npu);
  published.allocation->reader->fn();assert(observers==2);
  for(int64_t batch=0;batch<2;++batch)for(size_t i=0;i<2;++i){
   const int64_t count=layout.shapes[i][1]*layout.shapes[i][2]*layout.shapes[i][3];
   for(int64_t j=0;j<count;++j)assert(published.allocation->data[batch*layout.row+layout.starts[i]+j]==layout.shapes[i][3]+2);
  }
 }
}
'''
  # Use the real catalogue, not a fake needs/selector authority.
  import sys
  sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
  from cpp_program_catalogue import catalogue_setup
  from program_catalogue import catalogue
  code=code.replace(' program_stream::Catalogue::Engine engine; // catalogue needs are set below by Python','')
  code=code.replace('SETUP','auto&c=catalogue;\n'+catalogue_setup(catalogue()))
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'execute.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
   built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(built.returncode,0,built.stderr)
   result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
   self.assertEqual(result.returncode,0,result.stderr)
if __name__=='__main__':unittest.main()
