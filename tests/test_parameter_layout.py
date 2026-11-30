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
        bind = (section("  void request_parameter_layout(", "  void declare_parameter_field_prefixes()") +
                section("  void bind_parameter_versions()", "  virtual bool prepare_metadata()"))
        source = r'''
#include "parameter_layout.h"
#include "parameter_pack_layout.h"
#include "pixel_linear.h"
#include "backward_stage.h"
#include "value_views.h"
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
  struct Stage {size_t node=0;std::optional<pixel_linear::Matrix> pixel_matrix;};
  struct SplitRows {};struct PhaseRows {};
  std::vector<Stage> S{1};
  std::vector<std::optional<conv_input_geometry::Plan>> transforms{1};
  std::vector<bool> tc{false},k1{false},k4{false},s2{false};
  std::vector<const at::Tensor*> bias{nullptr};
  std::vector<std::variant<std::monostate,SplitRows,PhaseRows>> auxiliary{1};
  std::vector<std::optional<value_views::GeometryParts>> declared_parts{1};
  std::array<int64_t,4> weight_shape(size_t k){return order.at(S.at(k).node)->inputs.at(1).shape;}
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
  auto linear_read=before.value;
  linear_read.producer=0;
  linear_read.view.xdna=true;linear_read.view.sizes={17,65};linear_read.view.strides={65,1};
  auto pointwise_read=linear_read;pointwise_read.view=pointwise_weight_view(linear_read.view);
  Demands linear_demands;
  linear_demands.record({weight,parameter_layout::Forward{0},pointwise_read});
  linear_demands.record({weight,Dx{10,0},linear_read});
  assert(linear_demands.find(linear_read)->forward && linear_demands.find(pointwise_read)->dx);
  assert(linear_read.view.sizes.size()==2 && pointwise_read.view.sizes.size()==4);
  for(int field=0;field<6;++field){
    auto changed=linear_read;
    if(field==0)changed.producer=1;
    if(field==1)changed.view.offset=1;
    if(field==2){changed.view.sizes={65,17};changed.view.strides={17,1};}
    if(field==3)changed.view.strides[0]++;
    if(field==4){changed.view.sizes={17,65,1};changed.view.strides={65,1,1};}
    if(field==5)changed.view.sid++;
    assert(!linear_demands.find(changed));
  }
  std::optional<Boundary> linear_boundary;
  record_boundary(linear_boundary,7,pointwise_read.view,parameter_layout::Forward{0});
  assert(boundary_demand(linear_boundary,7,linear_read.view));
  assert(!boundary_demand(linear_boundary,8,linear_read.view));
  for(const auto sizes:{std::vector<int64_t>{17,65},std::vector<int64_t>{17,65,1,1}}){
    const auto shape=parameter_pack::original_shape(sizes.size(),[&](size_t d){return sizes.at(d);});
    assert(shape && shape->cin==65 && shape->cout==17 && shape->kernel==1);
  }
  for(const auto sizes:{std::vector<int64_t>{17,65,1},std::vector<int64_t>{17,65,1,2},std::vector<int64_t>{17,0}})
    assert(!parameter_pack::original_shape(sizes.size(),[&](size_t d){return sizes.at(d);}));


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
  for(bool transposed:{false,true}) {
    forward.tc[0]=transposed;forward.k4[0]=!transposed;
    forward.parameter_layouts[0].clear();forward.declare_conv_packing(0);
    assert(forward.parameter_layouts[0].size()==1 && applied==0);
    const auto& projection=std::get<parameter_layout::Forward>(forward.parameter_layouts[0][0].packing).projection;
    assert(transposed?std::holds_alternative<parameter_matrix::FourReverse>(projection):std::holds_alternative<parameter_matrix::FourForward>(projection));
  }
  forward.tc[0]=forward.k4[0]=false;
  forward.k1[0]=true;forward.parameter_layouts[0].clear();forward.declare_conv_packing(0);
  assert(forward.parameter_layouts[0].size()==1 && applied==0);
  forward.k1[0]=false;forward.parameter_layouts[0].clear();
  forward.s2[0]=false;
  for(bool stem:{false,true}) {
    forward.transforms[0]=conv_input_geometry::plan({8,stem?3:17,8,8},{64,stem?3:17,stem?7:5,stem?7:5},
                                                  {stem?2:1,stem?2:1},{stem?3:2,stem?3:2},true);
    forward.declare_conv_packing(0);
    const auto& projection=std::get<parameter_layout::Forward>(forward.parameter_layouts[0].front().packing).projection;
    assert(stem?std::holds_alternative<parameter_matrix::Stem>(projection):std::holds_alternative<parameter_matrix::Columns>(projection));
    forward.parameter_layouts[0].clear();
  }
  forward.transforms[0].reset();
  for(const auto groups:{std::vector<int64_t>{64,64},std::vector<int64_t>{1,127},std::vector<int64_t>{32,96}}) {
    value_views::GeometryParts parts;for(const auto c:groups)parts.push_back({c,1});
    forward.declared_parts[0]=parts;
    forward.parameter_layouts[0].clear();forward.declare_conv_packing(0);
    const auto& projection=std::get<parameter_layout::Forward>(forward.parameter_layouts[0][0].packing).projection;
    if(groups[0]==64)assert(std::holds_alternative<parameter_matrix::Original>(projection));
    else assert(std::get<parameter_matrix::ChannelGroups>(projection).channels==groups);
  }
  forward.declared_parts[0].reset();forward.parameter_layouts[0].clear();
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
  // A1x1 dX declares its actual nine-tap window layout with a center object.
  n->inputs[2].shape={256,128,1,1};
  backward.S[0].input_plan.recipe=backward_inputs::Window{backward_inputs::Dense{0,false,dense}};
  backward.parameter_layouts[0].clear();backward.declare_parameter_packing(0);
  assert(backward.parameter_layouts[0].size()==1 && std::get<Dx>(backward.parameter_layouts[0][0].packing).slot==9 && applied==1);
  n->inputs[2].shape={256,128,3,3};
  phase.shortcut.reset();backward.S[0].input_plan.recipe=backward_inputs::Window{phase_input()};
  backward.parameter_layouts[0].clear();backward.declare_parameter_packing(0);
  assert(backward.parameter_layouts[0].size()==1 && std::get<Dx>(backward.parameter_layouts[0][0].packing).stride2==1);
  phase.kernel=4;backward.S[0].input_plan.recipe=backward_inputs::Window{phase_input()};
  backward.parameter_layouts[0].clear();backward.declare_parameter_packing(0);
  assert(backward.parameter_layouts[0].size()==1 && std::holds_alternative<parameter_matrix::FourReverse>(std::get<Dx>(backward.parameter_layouts[0][0].packing).projection));
  backward.parameter_layouts[0].clear();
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
