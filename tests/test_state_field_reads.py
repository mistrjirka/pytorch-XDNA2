"""Future state fields need exact selected roles and actual whole-view writes."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class StateFieldReadsTest(unittest.TestCase):
    def test_actual_writer_roles_views_and_ambiguity(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        source=r'''
#include "state_field_reads.h"
#include <cassert>
step_graph::Tensor view(int64_t sid,bool native=false){
  return {sid,native?std::vector<int64_t>{128,128,3,3}:std::vector<int64_t>{2,64,2,2},
          native?std::vector<int64_t>{1152,9,3,1}:std::vector<int64_t>{256,4,2,1},0,"BFloat16",true,false};
}
step_graph::Read input(int64_t sid,size_t argument,bool native=false){return {view(sid,native),{argument,{4}},std::nullopt};}
int main(){
  for(bool native:{false,true}){
    optimizer_execution::Invocation invocation;
    optimizer_execution::StateInputs inputs{input(10,0,native),input(11,2,native),input(12,3,native)};
    if(native){
      auto layout=adam_layout::state_layout(128,128,0,10,0,{1,2,2,4});
      invocation.parameters.emplace_back(7,program_stream::Required<adam_layout::StateLayout>{layout,{"test",{"state"}}},inputs);
    }else invocation.flat.push_back({7,inputs,{}, {}});
    step_graph::Dataflow flow;flow.writes.resize(3);
    const std::array<step_graph::Read,3> fields{inputs.parameter,inputs.first_moment,inputs.second_moment};
    for(const auto& field:fields)flow.writes[1].push_back({field.view,field.argument});
    for(size_t role=0;role<3;++role){
      auto read=fields[role];read.argument={0,{}};read.producer=1;
      const auto result=state_field_reads::declared_write(flow,invocation,read);
      assert(result && result->producer==1 && result->parameter==7 && size_t(result->field)==role);
      assert(result->order.index()==size_t(native));
      assert(state_field_reads::same_order(result->order,native?state_fields::Order{state_fields::Native{128,128}}:state_fields::Order{state_fields::Flat{}}));
      auto missing=read;missing.producer.reset();assert(!state_field_reads::declared_write(flow,invocation,missing));
      missing.producer=0;assert(!state_field_reads::declared_write(flow,invocation,missing));
      missing.producer=3;assert(!state_field_reads::declared_write(flow,invocation,missing));
      for(int change=0;change<6;++change){
        auto changed=read;
        if(change==0)changed.view.sid=99;
        if(change==1)changed.view.offset=1;
        if(change==2)changed.view.strides[1]++;
        if(change==3)changed.view.sizes[0]=1;
        if(change==4)changed.view.dtype="Float";
        if(change==5)changed.view.xdna=false;
        assert(!state_field_reads::declared_write(flow,invocation,changed));
      }
      auto slice=read;slice.view.sizes[1]=2;slice.view.offset=native?63*9:4;
      assert(!state_field_reads::declared_write(flow,invocation,slice));
      const auto projected=state_field_reads::declared_view(flow,invocation,slice);
      assert(projected && size_t(projected->writer.field)==role);
      assert(projected->source.root_values==(native?147456:512));
      assert(projected->source.storage_index(0)==slice.view.offset);
      assert(projected->source.storage_index(2*slice.view.sizes[2]*slice.view.sizes[3])==slice.view.offset+slice.view.strides[0]);
      auto expression_flow=flow;expression_flow.reads.resize(3);
      auto source=slice;source.argument={0,{}};
      auto output=source.view;output.sid=20;output.offset=0;
      output.strides[0]=output.sizes[1]*output.sizes[2]*output.sizes[3];
      expression_flow.reads[2]={source};expression_flow.writes[2]={{output,step_graph::Output{0}}};
      const step_graph::Read expression{output,{0,{}},2};
      const auto* leaf=state_field_reads::fresh_unary_input(expression_flow,expression);
      assert(leaf && leaf->producer==1 && leaf->view.offset==source.view.offset);
      const auto value=state_field_reads::declared_read(expression_flow,invocation,*leaf);
      assert(value && size_t(value->writer.field)==role && value->view && value->view->offset==source.view.offset);
      for(int invalid=0;invalid<7;++invalid){
        auto bad_expression=expression_flow;auto changed=expression;
        if(invalid==0)bad_expression.writes[2][0].origin=step_graph::AliasedOutput{0,{0,{}}};
        if(invalid==1)bad_expression.writes[2][0].origin=step_graph::Output{1};
        if(invalid==2)bad_expression.writes[2].push_back({output,step_graph::Output{1}});
        if(invalid==3)bad_expression.reads[2].push_back(source);
        if(invalid==4)changed.view.offset=1;
        if(invalid==5)bad_expression.reads[2][0].producer=2;
        if(invalid==6)++bad_expression.reads[2][0].view.sizes[1];
        assert(!state_field_reads::fresh_unary_input(bad_expression,changed));
      }
      auto invalid_slice=slice;invalid_slice.view.offset=projected->source.root_values-1;
      assert(!state_field_reads::declared_view(flow,invocation,invalid_slice));
      auto bad=flow;
      bad.writes[1][role].origin=step_graph::Output{0};
      assert(!state_field_reads::declared_write(bad,invocation,read));
      bad=flow;std::get<step_graph::Argument>(bad.writes[1][role].origin).elements={5};
      assert(!state_field_reads::declared_write(bad,invocation,read));
      bad=flow;bad.writes[1][role].view.sizes[0]=1;
      assert(!state_field_reads::declared_write(bad,invocation,read));
      assert(!state_field_reads::declared_view(bad,invocation,slice));
      // Two schema records for the same actual argument are one field write.
      bad=flow;bad.writes[1].push_back({fields[role].view,step_graph::AliasedOutput{0,fields[role].argument}});
      assert(state_field_reads::declared_write(bad,invocation,read));
    }
    auto read=inputs.parameter;read.producer=1;
    auto duplicated=invocation;
    if(native)duplicated.parameters.push_back(invocation.parameters.front());
    else duplicated.flat.push_back(invocation.flat.front());
    assert(!state_field_reads::declared_write(flow,duplicated,read));
    optimizer_execution::Invocation empty;
    assert(!state_field_reads::declared_write(flow,empty,read));
  }
  for(const auto& shape:std::vector<std::vector<int64_t>>{{},{3},{2,3},{2,1,3},{1,2,1,2,3},{1,2,1,2,1,3}}){
    auto parent=view(42);parent.sizes={512};parent.strides={1};
    auto read=parent;read.sizes=shape;read.strides.resize(shape.size());read.offset=17;
    int64_t pitch=1;for(size_t i=shape.size();i--;){read.strides[i]=pitch;pitch*=shape[i];}
    const auto projected=state_field_reads::projected_view(parent,read,state_fields::Flat{});
    assert(projected && projected->values==pitch && projected->storage_index(pitch-1)==17+pitch-1);
    read.strides.assign(shape.size(),0);
    const auto alias=state_field_reads::projected_view(parent,read,state_fields::Flat{});
    assert(alias && alias->storage_index(pitch-1)==17);
    read.offset=512;assert(!state_field_reads::projected_view(parent,read,state_fields::Flat{}));
    read.offset=0;read.strides.push_back(1);assert(!state_field_reads::projected_view(parent,read,state_fields::Flat{}));
  }
  // A writable selected M publishes the complete REAL native root in its
  // old order, not the selected optimizer order or selected value count.
  {
    auto selected=view(55,true);selected.strides={2304,9,3,1};selected.offset=576;
    selected.field_root=step_graph::FieldRoot{294912,2,256,128};
    optimizer_execution::Invocation invocation;
    auto p=input(54,0,true),m=step_graph::Read{selected,{2,{4}},{}},v=input(56,3,true);
    auto layout=adam_layout::state_layout(128,128,0,10,0,{1,2,2,4});
    invocation.parameters.emplace_back(7,program_stream::Required<adam_layout::StateLayout>{layout,{"test",{"state"}}},optimizer_execution::StateInputs{p,m,v});
    step_graph::Dataflow flow;flow.writes.resize(2);flow.writes[1]={{selected,m.argument}};
    auto full=view(55,true);full.sizes={128,256,3,3};full.strides={2304,9,3,1};
    auto read=step_graph::Read{full,{0,{}},1};
    auto declared=state_field_reads::declared_read(flow,invocation,read);
    assert(declared && !declared->view && declared->writer.field==state_fields::Field::FirstMoment);
    assert(state_field_reads::same_order(declared->writer.order,state_fields::Native{256,128}));
    read.view=selected;declared=state_field_reads::declared_read(flow,invocation,read);
    assert(declared && declared->view && declared->view->root_values==294912 && declared->view->offset==576);
    // Missing explicit owner metadata must never manufacture that root.
    invocation.parameters[0].inputs.first_moment.view.field_root.reset();
    read.view=full;assert(!state_field_reads::declared_read(flow,invocation,read));
  }
  const state_field_view::View scalar{1,0,{},{}};
  assert(scalar.values==1 && scalar.storage_index(0)==0 && scalar.identity());
  for(int which=0;which<8;++which){
    bool rejected=false;
    try{
      if(which==0)(void)state_field_view::View{1,1,{},{}};
      if(which==1)(void)state_field_view::View{1,0,{2},{}};
      if(which==2)(void)state_field_view::View{1,0,{0},{1}};
      if(which==3)(void)state_field_view::View{1,0,{1},{-1}};
      if(which==4)(void)state_field_view::View{1,0,{INT64_MAX,2},{0,0}};
      if(which==5)(void)state_field_view::View{1,0,{3},{INT64_MAX}};
      if(which==6)(void)state_field_view::View{INT64_MAX,0,{1},{0}};
      if(which==7)(void)scalar.image_sizes();
    }catch(const std::invalid_argument&){rejected=true;}catch(const std::overflow_error&){rejected=true;}
    assert(rejected);
  }
  assert((state_field_view::View{64,0,{1,64,1,1},{999,1,99,17}}.identity()));
  const state_field_view::View repeated{1,0,{2,2,1,1},{0,0,0,0}};
  assert(!repeated.identity() && repeated.storage_index(3)==0);
  bool invalid=false;try{repeated.storage_index(4);}catch(const std::out_of_range&){invalid=true;}assert(invalid);
  assert(!state_field_reads::same_order(state_fields::Flat{},state_fields::Native{128,128}));
  assert(!state_field_reads::same_order(state_fields::Native{128,128},state_fields::Native{256,128}));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'fields.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
            self.assertEqual(ran.returncode,0,ran.stderr)


if __name__=='__main__':unittest.main()
