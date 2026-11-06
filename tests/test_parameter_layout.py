"""Packing declarations keep source identity and binding/mutation order separate."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ParameterLayoutTest(unittest.TestCase):
    def test_actual_metadata_declarations_and_checked_binding(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()

        def section(start, stop):
            begin = native.index(start)
            return native[begin:native.index(stop, begin)]

        forward = section("  void declare_conv_packing(", "  coefficient_layout::Plan matrix_coefficients(")
        backward = section("  void declare_parameter_packing(", "  void declare_phase_recipe(")
        bind = section("  void request_parameter_layout(", "  virtual bool prepare_metadata()")
        source = r'''
#include "parameter_layout.h"
#include "backward_stage.h"
#include <cassert>
#include <memory>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("packing binding failed");}while(false)
namespace at {
struct Tensor {
  int identity=0;
  std::array<int64_t,4> shape{256,128,3,3};
  int64_t size(size_t i) const{return shape.at(i);}
  bool is_same(const Tensor& other) const{return identity==other.identity;}
};
}
struct Node {std::vector<at::Tensor> inputs;uint64_t seq=17;};
namespace chain_match {
const at::Tensor* tensor_arg(const Node& n,size_t arg){return arg<n.inputs.size()?&n.inputs[arg]:nullptr;}
}
int applied=0;
namespace adam_engine {
void request_layout(const at::Tensor&,const parameter_layout::Request&){++applied;}
}
struct Base {
  std::shared_ptr<const step_graph::Dataflow> provenance;
  std::shared_ptr<parameter_layout::Demands> packing=std::make_shared<parameter_layout::Demands>();
  std::vector<std::vector<parameter_layout::Request>> parameter_layouts{1};
  std::vector<std::shared_ptr<Node>> order;
''' + bind + r'''
};
struct ForwardExec:Base {
  struct Stage {size_t node=0;};
  struct SplitRows {};struct PhaseRows {};
  std::vector<Stage> S{1};
  std::vector<bool> transforms{false},tc{false},k1{false},k4{false},s2{false};
  std::vector<const at::Tensor*> bias{nullptr};
  std::vector<std::variant<std::monostate,SplitRows,PhaseRows>> auxiliary{1};
''' + forward + r'''
};
struct Backward:Base {
  struct Stage {backward_inputs::Plan input_plan;};
  std::vector<Stage> S{1};
  std::vector<int64_t> cdy{256},cw{128};
  struct Grid {static int64_t pad(int64_t c){return c<=64?64:((c+127)/128)*128;}};
  const at::Tensor& planned_tensor(gradient_source::Read r){return order.at(r.reader)->inputs.at(r.operand);}
''' + backward + r'''
};
int main(){
  using namespace parameter_layout;
  const gradient_source::Read weight{0,1};
  const std::array<int64_t,4> taps{1,2,2,4};
  const auto initial=adam_layout::state_layout(128,256,3,10,2,taps);
  for(bool forward:{false,true})for(bool dx:{false,true}){
    Demand demand;if(forward)demand.require(parameter_layout::Forward{7});if(dx)demand.require(Dx{9,0});
    const auto selected=requested_state_layout(initial,demand,taps);
    const auto expected=adam_layout::state_layout(128,256,forward?7:3,dx?9:10,dx?0:2,taps);
    assert(selected.key==expected.key && selected.args==expected.args && selected.forward_bytes==expected.forward_bytes);
    assert(selected.dx_bytes==expected.dx_bytes && selected.parameter_bytes==expected.parameter_bytes);
    assert(selected.state_bytes==initial.state_bytes && initial.f_s2==3 && initial.d_slot==10 && initial.d_s2==2);
  }
  bool invalid_demand=false;
  try{Demand demand;demand.require(Dx{8,0});requested_state_layout(initial,demand,taps);}
  catch(const std::invalid_argument&){invalid_demand=true;}
  assert(invalid_demand);
  auto tensor=[](int64_t sid,int64_t offset=0){step_graph::Value v;v.kind=step_graph::Value::Tensor_;
    v.t.sid=sid;v.t.offset=offset;v.t.sizes={256,128,3,3};v.t.strides={1152,9,3,1};v.t.dtype="BFloat16";return v;};
  step_graph::Graph graph(3);
  graph[0].args={{},tensor(100),tensor(101)};
  graph[1].args={tensor(100),{},tensor(201)};graph[1].writes={0};
  graph[2].args={tensor(299),tensor(100,4),tensor(301)};
  auto provenance=std::make_shared<const step_graph::Dataflow>(step_graph::trace(graph));
  const auto before=parameter_layout::forward(*provenance,{0,1},false,false,false);
  const auto after=parameter_layout::forward(*provenance,{2,1},false,false,false);
  assert(before.value.view.sid==after.value.view.sid && !before.value.producer && after.value.producer==1);
  assert(before.value.view.offset==0 && after.value.view.offset==4);
  Demands demands;demands.record(before);
  demands.record(parameter_layout::dense_dx(*provenance,{0,1},false));
  auto optimizer_read=before.value;optimizer_read.argument={0,{3}};optimizer_read.view.pending=true;
  const auto* combined=demands.find(optimizer_read);
  assert(combined && combined->forward && combined->forward->stride2==0 && combined->dx && combined->dx->slot==9);
  assert(!demands.find(after.value));
  for(int field=0;field<6;++field){
    auto different=before.value;
    if(field==0)different.producer=99;
    if(field==1)different.view.offset++;
    if(field==2)different.view.sizes[0]++;
    if(field==3)different.view.strides[0]++;
    if(field==4)different.view.dtype="Float";
    if(field==5)different.view.xdna=false;
    assert(!demands.find(different));
  }
  demands.record(parameter_layout::forward(*provenance,{0,1},true,true,true));
  assert(demands.find(before.value)->forward->stride2==7 && demands.find(before.value)->dx->slot==9);
  demands.record(after);assert(demands.find(after.value) && demands.find(before.value)->forward->stride2==7);
  std::optional<Boundary> boundary;record_boundary(boundary,0,before.value.view,before.packing);
  auto other_flush=before.value.view;other_flush.sid=999;other_flush.pending=true;
  assert(boundary_demand(boundary,0,other_flush) && boundary->view.sid==-1 && !boundary->view.pending);
  assert(!boundary_demand(boundary,1,other_flush));other_flush.offset++;
  assert(!boundary_demand(boundary,0,other_flush));
  record_boundary(boundary,0,before.value.view,Dx{9,0});
  assert(boundary->demand.forward && boundary->demand.dx->slot==9);
  record_boundary(boundary,1,before.value.view,Dx{10,3});
  assert(!boundary->demand.forward && boundary->demand.dx->stride2==3);


  ForwardExec forward;forward.provenance=provenance;
  auto n=std::make_shared<Node>();n->inputs.resize(3);n->inputs[1].identity=11;n->inputs[2].identity=12;
  forward.order={n};
  for(bool s2:{false,true})for(bool split:{false,true})for(bool bias:{false,true}){
    forward.s2[0]=s2;forward.bias[0]=bias?&n->inputs[1]:nullptr;
    forward.auxiliary[0]=split?decltype(forward.auxiliary)::value_type(ForwardExec::SplitRows{}):ForwardExec::PhaseRows{};
    forward.parameter_layouts[0].clear();forward.declare_conv_packing(0);
    assert(applied==0 && forward.parameter_layouts[0].size()==1);
    const auto* r=packing_request(forward.parameter_layouts[0],weight);
    assert(r && std::get<parameter_layout::Forward>(r->packing).stride2==(s2?(1+2*split+4*bias):0));
    assert(!packing_request(forward.parameter_layouts[0],{0,2}));
  }
  for(auto* unsupported:{&forward.transforms,&forward.tc,&forward.k1,&forward.k4}){
    (*unsupported)[0]=true;forward.parameter_layouts[0].clear();forward.declare_conv_packing(0);
    assert(forward.parameter_layouts[0].empty() && applied==0);(*unsupported)[0]=false;
  }
  forward.declare_conv_packing(0);auto r=forward.parameter_layouts[0].front();
  bool failed=false;at::Tensor wrong;wrong.identity=99;
  try{forward.request_parameter_layout(r,wrong);}catch(const std::runtime_error&){failed=true;}
  assert(failed && applied==0 && !forward.packing->find(r.value));
  forward.request_parameter_layout(r,n->inputs[1]);assert(applied==1 && forward.packing->find(r.value));
  forward.parameter_layouts[0].push_back(r);failed=false;
  try{packing_request(forward.parameter_layouts[0],weight);}catch(const std::invalid_argument&){failed=true;}
  assert(failed);
  for(auto invalid:{gradient_source::Read{-1,0},{0,-1}}){
    failed=false;try{parameter_layout::forward(*provenance,invalid,true,true,true);}catch(const std::invalid_argument&){failed=true;}
    assert(failed);
  }
  for(int64_t chunks:{int64_t(-1),std::numeric_limits<int64_t>::max()}){
    failed=false;try{phase_dx(*provenance,weight,chunks);}catch(const std::overflow_error&){failed=true;}assert(failed);
  }
  Backward backward;backward.provenance=provenance;backward.order={n,std::make_shared<Node>(),std::make_shared<Node>()};
  backward.order[1]->inputs.resize(3);backward.order[1]->inputs[2].identity=22;
  backward.order[2]->inputs.resize(3);backward.order[2]->inputs[0].shape[1]=129;
  const auto dense=gradient_source::dx_operands(0),phase_source=gradient_source::dx_operands(1);
  const auto shortcut=gradient_source::dx_operands(2);
  gradient_source::PhaseDx phase{phase_source,shortcut,3};
  auto phase_input=[&]{return backward_inputs::Identity{backward_inputs::Merged{gradient_source::Merged{phase}},true,0};};
  for(bool prologue:{false,true}){
    // One stage may read two DIFFERENT weight operands. Neither request replaces the other.
    backward.S[0].input_plan.recipe=backward_inputs::Window{backward_inputs::Dense{0,prologue,dense},phase_input()};
    backward.parameter_layouts[0].clear();backward.declare_parameter_packing(0);
    assert(applied==1 && backward.parameter_layouts[0].size()==2);
    const auto* d=packing_request(backward.parameter_layouts[0],dense.weight);
    const auto* p=packing_request(backward.parameter_layouts[0],phase_source.weight);
    assert(d && p && std::get<Dx>(d->packing).slot==(prologue?10:9) && std::get<Dx>(d->packing).stride2==0);
    assert(std::get<Dx>(p->packing).slot==10 && std::get<Dx>(p->packing).stride2==9);
  }
  // A 1x1 conv's dense dX packs its centre-tap 3x3 from the host: no D
  // layout request (the optimizer's D of a 1x1 would be a 3x3 layout's).
  n->inputs[2].shape={256,128,1,1};
  backward.S[0].input_plan.recipe=backward_inputs::Window{backward_inputs::Dense{0,false,dense}};
  backward.parameter_layouts[0].clear();backward.declare_parameter_packing(0);
  assert(backward.parameter_layouts[0].empty() && applied==1);
  n->inputs[2].shape={256,128,3,3};
  phase.shortcut.reset();backward.S[0].input_plan.recipe=backward_inputs::Window{phase_input()};
  backward.parameter_layouts[0].clear();backward.declare_parameter_packing(0);
  assert(backward.parameter_layouts[0].size()==1 && std::get<Dx>(backward.parameter_layouts[0][0].packing).stride2==1);
  phase.kernel=4;backward.S[0].input_plan.recipe=backward_inputs::Window{phase_input()};
  backward.parameter_layouts[0].clear();backward.declare_parameter_packing(0);assert(backward.parameter_layouts[0].empty());
  phase.kernel=3;backward.cw[0]=64;backward.S[0].input_plan.recipe=backward_inputs::Window{phase_input()};
  backward.declare_parameter_packing(0);assert(backward.parameter_layouts[0].empty() && applied==1);
  backward.order[1]->seq=31;
  auto zero_graph=graph;zero_graph[0].writes={1};const auto zero_flow=step_graph::trace(zero_graph);
  const auto zero_writer=parameter_layout::dense_dx(zero_flow,{1,0},false);assert(zero_writer.value.producer==0);
  backward.parameter_layouts[0]={before,after,zero_writer};backward.bind_parameter_versions();
  assert(!backward.parameter_layouts[0][0].value.producer && backward.parameter_layouts[0][1].value.producer==31);
  assert(backward.parameter_layouts[0][2].value.producer==17);
  for(const auto missing:{gradient_source::Read{0,9},{0,0},{9,1}}){
    failed=false;
    try{parameter_layout::forward(*provenance,missing,true,true,true);}catch(const std::invalid_argument&){failed=true;}
    assert(failed);
  }
  // Prepared metadata survives eviction of its plan owner. Each request owns its read.
  auto owner=std::make_shared<const step_graph::Dataflow>(step_graph::trace(graph));
  std::weak_ptr<const step_graph::Dataflow> weak=owner;
  ForwardExec pending;pending.provenance=owner;owner.reset();assert(!weak.expired());
  pending.declare_conv_packing(0);auto retained=pending.parameter_layouts[0][0];
  pending.provenance.reset();assert(weak.expired() && retained.value.view.sid==100 && retained.value.view.sizes.size()==4);

}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "parameter_layout.cpp", Path(folder) / "parameter_layout"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++20", "-O1", "-g", "-fsanitize=address,undefined",
                                    "-fno-omit-frame-pointer", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
