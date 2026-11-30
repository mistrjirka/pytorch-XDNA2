"""One whole-step kernel list must keep every declaration in timeline order."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StepScheduleTest(unittest.TestCase):
    def test_selection_runs_equivalence_and_scale(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        source = r'''
#include "step_schedule.h"
#include <cassert>
#include <chrono>
#include <random>
#include <sys/resource.h>
using namespace program_partition;
using namespace step_schedule;
int main() {
  // Forbidden cuts make the interior cut essential: boundary-only run
  // compression would incorrectly report this cyclic schedule infeasible.
  std::vector<Candidate> proof={{"0",{"p",{"a","b"}},Verified{}},
    {"1",{"p",{"b","c"}},Verified{}}, {"2",{"p",{"a","b","c"}},Rejected{Resource::Code,2,1}}};
  std::vector<Stage> forbidden={{{"p",{"a"}},true},{{"p",{"b"}},false},
    {{"p",{"b"}},true},{{"p",{"c"}},false}};
  auto original=choose_programs(forbidden,proof);
  assert((std::get<Ready>(original).programs==std::vector<size_t>{0,0,1,1}));
  forbidden.erase(forbidden.begin()+2);
  assert(std::holds_alternative<Infeasible>(choose_programs(forbidden,proof)));
  // The first copy is separate; compute and its drain form one atomic run.
  Kernels frame={{{"p",{"copy"}}}, {{"p",{"frame"}}}, {{"p",{"copy"}},false,"",true}};
  KernelReferences frame_refs={&frame[0],&frame[1],&frame[2]};
  auto co_resident=selection_runs(frame_refs);
  assert((co_resident.lengths==std::vector<size_t>{1,2}));
  assert((co_resident.requirements[1].capabilities==std::set<std::string>{"copy","frame"}));
  frame[2].keep_with_previous=false;
  assert(selection_runs(frame_refs).fingerprint!=co_resident.fingerprint);
  std::mt19937 random(781);
  for(int trial=0;trial<12000;++trial) {
    std::vector<Candidate> candidates;
    for(int j=0;j<5;++j) {
      std::set<std::string> caps;
      for(int k=0;k<5;++k) if(random()%2) caps.insert(std::to_string(k));
      if(caps.empty()) caps.insert("0");
      candidates.push_back({std::to_string(j),{"p",caps}, random()%3 ? Outcome{Verified{}} : Outcome{Unbuilt{}}});
    }
    Kernels kernels;
    int count=1+random()%20;
    for(int i=0;i<count;++i) {
      int length=1+random()%8;
      auto cap=std::to_string(random()%5);
      for(int j=0;j<length;++j) kernels.push_back({{"p",{cap}}});
    }
    KernelReferences refs; std::vector<Stage> stages;
    for(const auto& k:kernels) {refs.push_back(&k); stages.push_back({k.needs,true});}
    auto runs=selection_runs(refs); std::vector<Stage> compact;
    for(const auto& req:runs.requirements) compact.push_back({req,true});
    auto x=choose_programs(stages,candidates), y=choose_programs(compact,candidates);
    assert(x.index()==y.index());
    if(auto* a=std::get_if<Ready>(&x)) {
      auto& b=std::get<Ready>(y); std::vector<size_t> expanded;
      for(size_t i=0;i<b.programs.size();++i) expanded.insert(expanded.end(),runs.lengths[i],b.programs[i]);
      assert(a->programs==expanded);
      std::vector<size_t> switches; for(size_t i=0;i<expanded.size();++i)
        if(expanded[i]!=expanded[(i+expanded.size()-1)%expanded.size()]) switches.push_back(i);
      assert(a->switches==switches);
    } else if(auto* a=std::get_if<NeedsBuild>(&x)) assert(a->programs==std::get<NeedsBuild>(y).programs);
    else if(auto* a=std::get_if<NeedsComposition>(&x)) assert(a->programs==std::get<NeedsComposition>(y).programs);
  }
  // Include independently allocated declarations, not only shared fixtures.
  Kernels large; large.reserve(350000);
  for(int i=0;i<350000;++i) large.push_back({{"p",{std::to_string(i/35000)}}});
  KernelReferences refs; for(const auto& k:large) refs.push_back(&k);
  auto start=std::chrono::steady_clock::now();
  auto runs=selection_runs(refs); assert(runs.requirements.size()==20);
  std::vector<Stage> stages; for(const auto& req:runs.requirements) stages.push_back({req,true});
  std::set<std::string> all; for(int i=0;i<10;++i) all.insert(std::to_string(i));
  auto result=choose_programs(stages,{{"all",{"p",all},Verified{}}});
  assert(std::get<Ready>(result).programs.size()==20);
  assert(std::chrono::steady_clock::now()-start<std::chrono::seconds(5));
  struct rusage usage{}; assert(getrusage(RUSAGE_SELF,&usage)==0); assert(usage.ru_maxrss<200*1024);
  std::fprintf(stderr,"selection scale: peak RSS %ld KiB; selection %.3f s\n",usage.ru_maxrss,
      std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
}
'''.replace('Outcome{', 'decltype(Candidate{}.outcome){')
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp) / 'runs.cpp'
            exe = Path(tmp) / 'runs'
            cpp.write_text(source)
            subprocess.run([compiler, '-O2', '-std=c++20', '-I'+str(root/'xdna_train/_native'), str(cpp), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True, timeout=30)

    def test_deferred_work_joins_its_consumer(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start=native.index('void assign_dw_images(')
        binding=native[start:native.index('// Chooses this structure',start)]
        source = r'''
#include "step_schedule.h"
#include "optimizer_execution.h"
#include <cassert>
namespace program_selection {struct Program {int id;};}
namespace chain_exec {struct StepSelection {std::vector<std::shared_ptr<const program_selection::Program>> programs;};}
struct DwInputPreparation {struct Operand {std::shared_ptr<const program_selection::Program> program;std::optional<int> projection;};std::vector<Operand> operands,composites,rows;};
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("invalid optimizer binding");}while(false)
''' +binding+r'''
using namespace step_schedule;
program_stream::ScheduledKernel kernel(const std::string& name){return {{"p",{name}}};}
std::string names(const Kernels& kernels){std::string s;for(const auto& k:kernels)s+=*k.needs.capabilities.begin()+" ";return s;}
int main(){
  // Node 0 runs a submission and registers dW. Node 2 is the optimizer.
  const auto consumed=execution_pipeline::timeline(3,{0},{});
  Declarations d;
  d.submissions.insert({0,{kernel("fwd")}});d.submissions.insert({0,{kernel("bwd")}});
  d.producers[0].deferred={kernel("dw0")};d.producers[1].deferred={kernel("dw1")};d.optimizers[2].update={kernel("adam")};
  assert(names(compose(consumed,d))=="fwd bwd dw0 dw1 adam ");
  // An empty optimizer selection still owns the batch before it.
  d.optimizers[2]={};assert(names(compose(consumed,d))=="fwd bwd dw0 dw1 ");
  // A batch start runs deferred work before later submissions.
  d.optimizers.clear();d.submissions.insert({2,{kernel("next")}});
  const auto batched=execution_pipeline::timeline(3,{0,2},{{1,"dw"}});
  assert(names(compose(batched,d))=="fwd bwd dw0 dw1 next ");
  // Offsets locate each submission inside the composed list, past drained dW.
  Positions at;compose(batched,d,&at);assert((at.submissions==std::vector<size_t>{0,1,4}));
  assert(at.producers.at(0).deferred==2&&at.producers.at(1).deferred==3);
  Declarations tailed;tailed.producers[0].deferred={kernel("dw")};tailed.optimizers[1].update={kernel("adam0"),kernel("adam1")};
  Positions tail_at;compose(execution_pipeline::timeline(2,{},{}),tailed,&tail_at);
  assert(tail_at.producers.at(0).deferred==0&&tail_at.optimizers.at(1).update==1);
  // Preservation is declared before dW claims, not inserted into its later update.
  tailed.optimizers[1].before_claims={{{"p",{"snapshot"}},true}};
  Positions preserved;
  assert(names(compose(execution_pipeline::timeline(2,{},{}),tailed,&preserved))=="snapshot dw adam0 adam1 ");
  assert(preserved.optimizers.at(1).before_claims==0 && preserved.producers.at(0).deferred==1 && preserved.optimizers.at(1).update==2);
  assert(tailed.optimizers[1].before_claims.front().optional_runs);
  // A producer after the optimizer is not consumed by it, and is never dropped.
  Declarations tail;tail.optimizers[0].update={kernel("adam")};tail.producers[0].deferred={kernel("late")};
  assert(names(compose(execution_pipeline::timeline(1,{},{}),tail))=="adam late ");
  assert(compose(execution_pipeline::timeline(2,{},{}),{}).empty());
  Declarations inputs;
  inputs.producers[0]={{kernel("field_x"),kernel("field_dy")},{kernel("dw")}};
  inputs.submissions.emplace(1,Kernels{kernel("later_reader")});
  inputs.optimizers[2].before_claims={kernel("preserve")};inputs.optimizers[2].update={kernel("update")};
  Positions registered;
  assert(names(compose(execution_pipeline::timeline(3,{1},{}),inputs,&registered))==
      "field_x field_dy later_reader preserve dw update ");
  assert(registered.producers.at(0).registration==0 && registered.producers.at(0).deferred==4);
  assert(registered.submissions.front()==2 && registered.optimizers.at(2).before_claims==3 && registered.optimizers.at(2).update==5);
  Positions after_tail;inputs.optimizers.clear();
  assert(names(compose(execution_pipeline::timeline(3,{1},{}),inputs,&after_tail))=="field_x field_dy later_reader dw ");
  assert(after_tail.producers.at(0).registration==0 && after_tail.producers.at(0).deferred==3);
  optimizer_execution::Invocation invocation;
  const auto layout=adam_layout::initial_state_layout(128,128,{1,2,2,4});
  invocation.parameters.emplace_back(0,program_stream::Required<adam_layout::StateLayout>{layout,{"p",{"state"}}},
                                     optimizer_execution::StateInputs{});
  invocation.flat.push_back({1,{},{},{}});
  chain_exec::StepSelection chosen;
  for(int id=0;id<6;++id)chosen.programs.push_back(std::make_shared<const program_selection::Program>(program_selection::Program{id}));
  DwInputPreparation input_images;input_images.operands.resize(1);input_images.composites.resize(3);
  input_images.composites[1].projection=1;
  input_images.composites[0].program=chosen.programs[5]; // stale binding must be cleared
  input_images.rows.resize(2);
  inputs.producers.at(0).registration.push_back(kernel("row_x"));
  inputs.producers.at(0).registration.push_back(kernel("row_dy"));
  std::shared_ptr<const program_selection::Program> deferred;
  assign_dw_images(&input_images,{0,4},inputs.producers.at(0),chosen,deferred);
  assert(input_images.operands[0].program==chosen.programs[0] && input_images.composites[1].program==chosen.programs[1]);
  assert(!input_images.composites[0].program && !input_images.composites[2].program);
  assert(input_images.rows[0].program==chosen.programs[2] && input_images.rows[1].program==chosen.programs[3]);
  DwInputPreparation direct_only;direct_only.composites.resize(2);Producer no_copies;
  no_copies.deferred={kernel("dw")};
  assign_dw_images(&direct_only,{0,4},no_copies,chosen,deferred);
  assert(!direct_only.composites[0].program && !direct_only.composites[1].program);
  assert(deferred==chosen.programs[4]);
  bool rejected=false;try{assign_dw_images(nullptr,{0,4},inputs.producers.at(0),chosen,deferred);}catch(const std::runtime_error&){rejected=true;}
  assert(rejected);
  Optimizer declaration;declaration.before_claims={kernel("state"),kernel("state_inputs")};
  declaration.update={kernel("gradient"),kernel("native"),kernel("flat"),kernel("pack")};
  assign_optimizer_images(invocation,{0,2},declaration,chosen);
  assert(invocation.preservation_program==chosen.programs[0]);
  assert(invocation.state_input_program==chosen.programs[1]);
  assert(invocation.gradient_program==chosen.programs[2]);
  assert(invocation.programs[0]==chosen.programs[3] && invocation.flat_program==chosen.programs[4]);
  assert(invocation.parameter_pack_program==chosen.programs[5]);
  declaration.before_claims.clear();rejected=false;
  try{assign_optimizer_images(invocation,{5,2},declaration,chosen);}catch(const std::runtime_error&){rejected=true;}
  assert(rejected); // Selected state updates cannot omit their capture prefix.
  optimizer_execution::Invocation empty;Optimizer none;
  assign_optimizer_images(empty,{5,2},none,chosen);
  assert(!empty.preservation_program && !empty.state_input_program);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "schedule.cpp", Path(folder) / "schedule"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
