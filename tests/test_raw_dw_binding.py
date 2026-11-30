"""Actual raw dW consumer binding waits only the stamped owned computation."""
from pathlib import Path
import subprocess,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1]

class RawDwBindingTest(unittest.TestCase):
 def test_actual_binding_and_completion(self):
  text=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  begin=text.index('struct RawDwOperand {')
  actual=text[begin:text.index('template <class Bind>',begin)]
  code=r'''
#include "allocation_version.h"
#include "dw_stream.h"
#include <cassert>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
namespace c10 {template<class T>using weak_intrusive_ptr=std::weak_ptr<T>;struct StorageImpl;}
namespace deferred_jobs {struct DeviceValue{virtual ~DeviceValue()=default;};struct Job{uint64_t id;std::optional<uint64_t>producer;};struct Known{std::vector<Job>jobs;};}
struct DeferredHostJob {
 enum class State{Pending,Running,Done,Dropped};State state=State::Pending;
 std::mutex m;std::exception_ptr err;uint64_t id=17;int calls=0;
 std::shared_ptr<const deferred_jobs::DeviceValue>value;
 std::variant<std::monostate,deferred_jobs::Known>inputs;
 std::function<void()>during;
 void run_or_wait(){++calls;if(during)during();state=State::Done;}
};
struct Allocation {std::shared_ptr<const allocation_version::Identity>identity=std::make_shared<const allocation_version::Identity>();
 uint64_t epoch=7;bool pending_value=false;std::mutex pending_mutex;std::shared_ptr<DeferredHostJob>pending_host_write;};
// Match the actual allocation's atomic API without changing ownership behavior.
struct Flag{bool value=false;bool load()const{return value;}};
struct OwnedAllocation:Allocation {Flag pending_value;};
namespace c10 {struct StorageImpl{std::shared_ptr<OwnedAllocation>allocation=std::make_shared<OwnedAllocation>();};}
namespace at {constexpr int kBFloat16=1;struct Tensor {
 std::shared_ptr<c10::StorageImpl>owner=std::make_shared<c10::StorageImpl>();bool negative=false,conjugate=false,xdna=true;
 struct Storage {std::shared_ptr<c10::StorageImpl>owner;auto* unsafeGetStorageImpl()const{return owner.get();}auto getWeakStorageImpl()const{return std::weak_ptr<c10::StorageImpl>(owner);}};
 Storage storage()const{return {owner};}int scalar_type()const{return kBFloat16;}bool is_neg()const{return negative;}bool is_conj()const{return conjugate;}
};}
bool is_xdna(const at::Tensor& t){return t.xdna;}
auto* xdna_allocation_of(c10::StorageImpl* storage){return storage?storage->allocation.get():nullptr;}
auto allocation_stamp(const OwnedAllocation& a){return allocation_version::Stamp{a.identity,a.epoch};}
bool allocation_matches(const allocation_version::Stamp& s,const OwnedAllocation& a){return s.matches(a.identity,a.epoch);}
struct DeferredDwRows {struct Value{size_t passes=1;};Value data;const Value& rows()const{return data;}};
struct RawDwDeviceValue:deferred_jobs::DeviceValue {
 std::shared_ptr<DeferredHostJob>computation;std::shared_ptr<DeferredDwRows>rows;
 std::shared_ptr<const dw_stream::Plan>plan;dw_stream::FlatGradient gradient{64,64};
};
struct Pending {std::weak_ptr<DeferredHostJob>job;std::shared_ptr<DeferredDwRows>output;std::optional<uint64_t>producer;dw_stream::Plan plan;};
struct Registry{std::mutex m;std::vector<Pending>v;};Registry registry;
auto& pending_dws(){return registry;}
auto saved_dw_rows(const std::shared_ptr<DeferredDwRows>& rows){return rows;}
'''+actual+r'''
int main(){
 at::Tensor tensor;auto* a=xdna_allocation_of(tensor.owner.get());
 auto compute=std::make_shared<DeferredHostJob>(),reader=std::make_shared<DeferredHostJob>();
 compute->inputs=deferred_jobs::Known{{{17,42}}};
 auto value=std::make_shared<RawDwDeviceValue>();value->computation=compute;value->rows=std::make_shared<DeferredDwRows>();auto plan=std::make_shared<dw_stream::Plan>();
 plan->cin=plan->real_cin=plan->cout=64;plan->chunks=plan->cochunks=1;plan->passes={{"native","args"}};value->plan=plan;
 const dw_stream::FlatGradient native{64,64};
 reader->value=value;a->pending_host_write=reader;
 auto bound=bind_raw_dw_read(tensor,native,42);assert(bound && compute->calls==0 && reader->calls==0);
 assert(complete_raw_dw_read(*bound).passes==1 && compute->calls==1 && reader->calls==0);
 assert(a->pending_host_write==reader && reader->value==value && a->epoch==7);
 assert(bind_raw_dw_read(tensor,native,42)); // Completed immutable source; registry no longer needed.
 assert(!bind_raw_dw_read(tensor,native,43));assert(!bind_raw_dw_read(tensor,{64,64,dw_stream::CenterFlat{}},42));
 registry.v.push_back({compute,std::make_shared<DeferredDwRows>(),42,{}});
 assert(!bind_raw_dw_read(tensor,native,42));registry.v.clear();
 ++a->epoch;assert(!raw_dw_operand_current(*bound));
 bool rejected=false;try{complete_raw_dw_read(*bound);}catch(const std::runtime_error&){rejected=true;}assert(rejected && compute->calls==1 && reader->calls==0);
 --a->epoch;compute->state=DeferredHostJob::State::Pending;compute->during=[&]{++a->epoch;};
 rejected=false;try{complete_raw_dw_read(*bound);}catch(const std::runtime_error&){rejected=true;}assert(rejected && reader->calls==0);
 --a->epoch;compute->during={};a->pending_host_write=std::make_shared<DeferredHostJob>();assert(!raw_dw_operand_current(*bound));
 a->pending_host_write=reader;reader->value.reset();assert(!raw_dw_operand_current(*bound));
 reader->value=value;compute->inputs=std::monostate{};assert(!bind_raw_dw_read(tensor,native,42));
 compute->inputs=deferred_jobs::Known{{{99,42}}};assert(!bind_raw_dw_read(tensor,native,42));
 compute->inputs=deferred_jobs::Known{{{17,42},{19,43}}};assert(!bind_raw_dw_read(tensor,native,42));
 compute->inputs=deferred_jobs::Known{{{17,42}}};
 for(const dw_stream::FlatGradient projection:{
     dw_stream::FlatGradient{3,64,dw_stream::FourTapFlat{64}},
     dw_stream::FlatGradient{3,64,dw_stream::StemFlat{7,2,3}},
     dw_stream::FlatGradient{3,64,dw_stream::ColumnFlat{7}}}) {
  auto registered=std::make_shared<dw_stream::Plan>();
  registered->cin=std::holds_alternative<dw_stream::FourTapFlat>(projection.projection)?256:
                  std::holds_alternative<dw_stream::ColumnFlat>(projection.projection)?147:64;
  registered->cout=64;registered->real_cin=registered->cin;
  registered->chunks=(registered->cin+63)/64;registered->cochunks=1;
  registered->passes.resize((registered->chunks+1)/2);
  value->gradient=projection;value->plan=registered;
  assert(bind_raw_dw_read(tensor,projection,42));
  assert(!bind_raw_dw_read(tensor,native,42));
 }

}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp,binary=Path(directory)/'bind.cpp',Path(directory)/'bind';cpp.write_text(code)
   build=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(build.returncode,0,build.stderr)
   run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10);self.assertEqual(run.returncode,0,run.stderr)

 def test_unselected_prepared_execution_never_binds_prefix(self):
  text=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
  begin=text.index('bool run_prepared(')
  actual=text[begin:text.index('}  // namespace chain_exec',begin)]
  code=r'''
#include <atomic>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <vector>
std::atomic<bool>g_conv_engines{true};int scopes=0,runs=0,released=0,prefixes=0;
struct Contract{const char*prepare_label="prepare";};
bool execution_enabled(const Contract&){return true;}
struct ScopedMappedCpu{explicit ScopedMappedCpu(const char*){++scopes;}};
struct ExecBase {
 Contract contract;std::vector<int>selected_kernels;bool valid_source=false;
 void finish_saved_sources(){++released;}
 bool prepare_parameter_fields(){++prefixes;return true;}
 bool run(){++runs;if(!valid_source)throw std::runtime_error("strict raw source mismatch");return true;}
};
'''+actual+r'''
int main(){
 auto unselected=std::make_unique<ExecBase>();
 assert(!run_prepared(unselected));
 assert(runs==0 && scopes==0 && released==1 && unselected && prefixes==0);
 auto selected=std::make_unique<ExecBase>();selected->selected_kernels={1};
 bool rejected=false;try{run_prepared(selected);}catch(const std::runtime_error&){rejected=true;}
 assert(rejected && runs==1 && scopes==1 && released==2 && !selected);
 auto valid=std::make_unique<ExecBase>();valid->selected_kernels={1};valid->valid_source=true;
 assert(run_prepared(valid));assert(runs==2 && released==3 && !valid && prefixes==2);
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp,binary=Path(directory)/'fallback.cpp',Path(directory)/'fallback';cpp.write_text(code)
   build=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(build.returncode,0,build.stderr)
   run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10);self.assertEqual(run.returncode,0,run.stderr)

 def test_original_registration_deadline_not_sibling_stage_time(self):
  planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
  begin=planner.index('    auto ready_at =')
  ready=planner[begin:planner.index('    auto can_join =',begin)]
  code=r'''
#include "step_graph.h"
#include <cassert>
using namespace step_graph;
struct Lowering{std::optional<size_t>deferred_output=1;};
struct Catalogue{Lowering lowering;const Lowering*find(const std::string&)const{return &lowering;}};
const auto& catalogue(){static Catalogue c;return c;}
struct Stage{int sub;};struct Sub{int start;};
struct Plan{std::vector<Stage>stages;std::vector<Sub>subs;};
struct ReadArg{int reader,operand;};
int main(){
 Graph g(3);Tensor x;x.sid=70;x.sizes={1};x.strides={1};
 g[1].out={Tensor{x},Tensor{x}};g[1].out[0]->sid=71;
 g[2].args.resize(1);g[2].args[0].kind=Value::Tensor_;g[2].args[0].t=x;
 auto dataflow=trace(g);std::vector<int>stage_of{-1,0,-1};
 Plan p{{{0}},{{0},{1}}};
 auto outside_reads=[](const Stage&){return std::vector<ReadArg>{{2,0}};};
'''+ready+r'''
 // Sibling dX stage began at0, but output1 registers at original event1.
 assert(!ready_at(Stage{1},1,1));assert(ready_at(Stage{1},2,1));
 // Ordinary output0 remains eligible from the actual earlier stage.
 dataflow.reads[2][0].view.sid=71;
 assert(ready_at(Stage{1},1,1));
}
'''
  with tempfile.TemporaryDirectory() as directory:
   cpp,binary=Path(directory)/'deadline.cpp',Path(directory)/'deadline';cpp.write_text(code)
   build=subprocess.run(['c++','-std=c++17','-O1','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(build.returncode,0,build.stderr)
   run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10);self.assertEqual(run.returncode,0,run.stderr)

 def test_actual_geometry_only_declaration(self):
  native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
  chain=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
  begin=native.index('  static dw_output_layout::Pass describe_output_pass(')
  output=native[begin:native.index('  static void unpack_pass(',begin)]
  begin=chain.index('std::vector<raw_gradient_layout::Source> describe_raw_sources(')
  declaration=chain[begin:chain.index('std::optional<RawRowsRead> describe_raw_rows_read(',begin)]
  begin=chain.index('      for (const auto& input : raw_rows_sources[k])')
  forward=chain[begin:chain.index('      bias_layouts[k].reset();',begin)]
  begin=chain.index('      for (const auto& source:raw_rows_sources[k]) program_stages.emplace_back(')
  backward=chain[begin:chain.index('\n',begin)]
  begin=chain.index('  // The schedule supports a late run count')
  guards=chain[begin:chain.index('};\n\nstruct RowProjection',begin)]
  code=r'''
#include "raw_gradient_layout.h"
#include "dw_execution.h"
#include "window_stream.h"
#include <cassert>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("rejected");}while(false)
using Conv3x3wDwPlan=dw_stream::Plan;
constexpr int kDwStride2Cols[6][2]={{0,1},{1,1},{2,0},{2,1},{3,0},{3,1}};
struct XdnaConv3x3wDwRuntime {
 static constexpr int64_t kCols=dw_output_layout::columns,kMaxChunks=dw_stream::kMaxChunks;
 static constexpr size_t kPassBytes=dw_output_layout::pass_values*4;
 static int64_t ceil_div(int64_t a,int64_t b){return(a+b-1)/b;}
'''+output+'};\n'+declaration+r'''
struct Strips{int64_t s,so,wg;};
using StreamList=program_stream::StreamList;
using Targets=int;
int lowered=0,bound=0;
struct PreparedPrefix{void lower(StreamList&){++lowered;}void bind(std::vector<Targets>&)const{++bound;}};
struct Guard{std::optional<PreparedPrefix>prepared;RAW_GUARDS};
int main(){
 for(bool phase:{false,true}) {
  const dw_stream::Shape input{1,64,phase?6:3,phase?6:3},gradient{1,64,3,3},weight{64,64,3,3};
  auto plan=dw_stream::geometry(input,gradient,weight,phase,[](int64_t w){return Strips{1,w,w};});
  assert(plan && plan->passes.empty());
  dw_execution::Native geometry{{input,gradient,weight,phase?2:1,1,false},{*plan,{}}};
  const auto source=describe_raw_sources(dw_execution::Recipe{geometry});
  assert(source.size()==1 && source[0].values==64*64*9 && source[0].passes.size()==1);
  // Metadata keeps geometry, not fabricated physical stream/pass entries.
  assert(geometry.work.recipe.passes.empty());
  const auto center=source[0].word(4);
  assert(center%2==0 && center+1<source[0].bytes()/2);
 }
 auto native=[](const dw_operand_geometry::Plan& effective) {
  auto geometry=dw_stream::geometry(effective.input,effective.gradient,effective.weight,false,[](int64_t w){return Strips{1,w,w};});
  assert(geometry);
  return dw_execution::Native{{effective.input,effective.gradient,effective.weight,1,1,false},{*geometry,{}}};
 };
 const auto phases=dw_operand_geometry::plan({1,3,8,8},{1,64,4,4},{64,3,4,4},2,1,false);
 assert(phases && phases->padded);
 const dw_execution::Transformed padded{*phases,native(phases->primary),{},native(*phases->padded)};
 const auto padded_sources=describe_raw_sources(padded);
 assert(padded_sources.size()==2);
 bool primary=false,alternate=false;
 for(const auto& source:padded_sources) {
  primary|=source.gradient.phase_stride()==3;
  alternate|=source.gradient.phase_stride()==64;
 }
 assert(primary && alternate);
 const auto columns=dw_operand_geometry::plan({1,3,8,8},{1,64,4,4},{64,3,7,7},2,3,false);
 assert(columns && columns->stem);
 const dw_execution::Transformed stem{*columns,native(columns->primary),native(*columns->stem),{}};
 const auto stem_sources=describe_raw_sources(stem);
 assert(stem_sources.size()==2);
 bool column=false,shifted=false;
 for(const auto& source:stem_sources) {
  column|=std::holds_alternative<dw_stream::ColumnFlat>(source.gradient.projection);
  shifted|=std::holds_alternative<dw_stream::StemFlat>(source.gradient.projection);
 }
 assert(column && shifted);
 // Generate the Native fixture's actual typed RawWindow runs, including all
 // 13 bounded windows. Never substitute a replicated dummy stream constant.
 const auto roots=describe_raw_sources(native({dw_operand_geometry::Center{},
   {1,64,3,3},{1,64,3,3},{64,64,3,3}}));
 assert(roots.size()==1);
 program_stream::Catalogue catalogue;
 catalogue.target="npu2";catalogue.profile="broadcast_split_one_hot_v1";
 catalogue.engine_of={{"parameter_pack","parameter_pack"},{"conv3x3w","window"}};
 catalogue.keys={{"parameter_pack",{"parameter_pack_","parameter_pack:"}},{"conv3x3w",{"",""}}};
 catalogue.fields=std::set<std::string>(program_stream::kWindowFields.begin(),program_stream::kWindowFields.end());
 catalogue.modes={{"combine",{"combine"}},{"conv",{}}};
 catalogue.compatible["combine"]={"prologue"};catalogue.attachments={{"prologue","prologue"}};
 const state_rows::Geometry destination(64,64,3,3,4294);
 const int64_t m_total=64*5*5;
 StreamList streams;
 for(size_t block=0;block<destination.blocks;++block) {
  const size_t start=block*destination.block_words/state_rows::kValues;
  const size_t end=(block*destination.block_words+(destination.wp+1+size_t(m_total))*destination.stride+
                    state_rows::kValues-1)/state_rows::kValues;
  for(size_t first=start;first<end;first+=32) {
   raw_gradient_layout::Window window{roots[0],std::nullopt,destination,first,std::min<size_t>(32,end-first)};
   for(const auto& phase:window.phases())streams.push_back({"parameter_pack",catalogue.submission_key("parameter_pack",window.key(phase)),window.args(phase),{}});
  }
 }
 assert(streams.size()==39);
 const auto sum=window_stream::describe(window_stream::Sum{1,5,64,int64_t(1)<<8},{{{64,1},{64,1}}});
 streams.push_back({"conv3x3w",sum.key(),sum.args(),sum.selectors()});
 const auto prefix=catalogue.select("parameter_pack",std::nullopt).needs;
 struct Declaration{program_partition::Requirement needs;};struct Source{Declaration declaration;};
 for(bool backward:{false,true}) {
  const size_t k=0;
  std::vector<program_stream::ScheduledKernel>program_stages;
  if(!backward) {
   std::vector<std::array<std::optional<Source>,2>>raw_rows_sources(1);
   raw_rows_sources[0][0]=Source{{prefix}};
   FORWARD_DECLARATION
  } else {
   std::vector<std::vector<std::pair<int,Source>>>raw_rows_sources(1);
   raw_rows_sources[0].push_back({0,Source{{prefix}}});
   BACKWARD_DECLARATION
  }
  program_stages.emplace_back(catalogue.select(streams.back()).needs);
  const auto assigned=program_stream::align_schedule(program_stages,streams,catalogue);
  assert(assigned.size()==40 && assigned.back()==1);
  for(size_t i=0;i<39;++i)assert(assigned[i]==0);
 }
 // Repeatable scheduling must not admit a selected-but-unprepared prefix.
 Guard guard;StreamList unused;std::vector<Targets>targets;
 bool rejected=false;try{guard.lower(unused);}catch(const std::runtime_error&){rejected=true;}
 assert(rejected && lowered==0);
 rejected=false;try{guard.bind(targets);}catch(const std::runtime_error&){rejected=true;}
 assert(rejected && bound==0);
 guard.prepared.emplace();guard.lower(unused);guard.bind(targets);assert(lowered==1 && bound==1);
}
'''
  code=code.replace('RAW_GUARDS',guards).replace('FORWARD_DECLARATION',forward).replace('BACKWARD_DECLARATION',backward)
  with tempfile.TemporaryDirectory() as directory:
   cpp,binary=Path(directory)/'metadata.cpp',Path(directory)/'metadata';cpp.write_text(code)
   build=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(build.returncode,0,build.stderr)
   run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10);self.assertEqual(run.returncode,0,run.stderr)

if __name__=='__main__':unittest.main()
