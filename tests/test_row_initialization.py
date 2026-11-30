"""Whole constant writes retain original-stack scalars, views and writer versions."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class RowInitializationTest(unittest.TestCase):
    def test_constant_write_scope_and_owned_metadata(self):
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        source = r'''
#include "row_initialization.h"
#include <cassert>
#include <type_traits>
using namespace step_graph;
Tensor image(int64_t storage=7) { return {storage,{2,4,3,5},{60,15,5,1},0,"BFloat16",true,false}; }
Value tensor(Tensor view) { Value value;value.kind=Value::Tensor_;value.t=std::move(view);return value; }
Graph graph() {
  Value scalar;scalar.kind=Value::Scalar;scalar.num=1;
  Node previous;previous.op="test::old_writer";previous.args={tensor(image())};previous.writes={0};
  Node fill;fill.op="test::literal_write";fill.args={tensor(image()),scalar};fill.writes={0};
  fill.out={std::nullopt};fill.out_alias={0};
  return {previous,fill};
}
int main() {
  for(int64_t channels:{1,4,65,128,129,192,256,512,640})
    for(int64_t first=0;first<channels;++first)
      for(int64_t requested:{1,3,65,128,129,195,256,512})
        for(bool written:{false,true}) {
          const int64_t count=std::min(requested,channels-first);
          channel_writes::Assignment copy{};copy.first=first;copy.channels=count;
          row_initialization::CopyBasis basis=written
              ?row_initialization::CopyBasis{row_initialization::FromWritten{}}
              :row_initialization::CopyBasis{row_initialization::FromZero{}};
          const auto passes=row_initialization::copy_passes(copy,channels,basis);
          const size_t blocks=size_t((channels-1)/128+1);
          assert(passes.size()>=blocks && passes.size()<=blocks*2);
          std::vector<int64_t> result(size_t(channels),-1),temporary(128,-2);
          for(int64_t lane=0;lane<channels;++lane)if(written)result[size_t(lane)]=10000+lane;
          int64_t temporary_block=-1;size_t finals=0;
          std::vector<bool> finished(blocks,false);
          for(const auto& pass:passes) {
            std::vector<int64_t> plane(128,-1);
            const int64_t valid=std::min<int64_t>(128,channels-pass.block*128);
            if(std::holds_alternative<row_initialization::FromWritten>(pass.previous)) {
              assert(written);
              for(int64_t lane=0;lane<valid;++lane)plane[size_t(lane)]=10000+pass.block*128+lane;
            } else if(std::holds_alternative<row_initialization::FromTemporary>(pass.previous)) {
              assert(temporary_block==pass.block && std::holds_alternative<row_initialization::Destination>(pass.output));
              plane=temporary;
            }
            if(const auto* tile=std::get_if<row_initialization::CopyTile>(&pass.source)) {
              assert(tile->channels>0 && tile->source_first>=0 && tile->destination_first>=0);
              assert(tile->source_channels==std::min<int64_t>(128,count-tile->source_block*128));
              assert(tile->source_first+tile->channels<=tile->source_channels && tile->destination_first+tile->channels<=valid);
              for(int64_t lane=0;lane<tile->channels;++lane)
                plane.at(size_t(tile->destination_first+lane))=tile->source_block*128+tile->source_first+lane;
            }
            if(std::holds_alternative<row_initialization::Temporary>(pass.output)) {
              temporary=std::move(plane);temporary_block=pass.block;
            } else {
              assert(!finished.at(size_t(pass.block)));finished[size_t(pass.block)]=true;
              for(int64_t lane=0;lane<valid;++lane)result.at(size_t(pass.block*128+lane))=plane[size_t(lane)];
              ++finals;
            }
          }
          assert(finals==blocks);
          for(int64_t lane=0;lane<channels;++lane)
            assert(result[size_t(lane)]==(lane>=first && lane<first+count ? lane-first : written?10000+lane:-1));
        }
  for(int failure=0;failure<6;++failure) {
    channel_writes::Assignment copy{};copy.first=126;copy.channels=3;
    int64_t channels=129;
    if(failure==0)channels=0;
    if(failure==1)copy.first=-1;
    if(failure==2)copy.first=130;
    if(failure==3)copy.channels=0;
    if(failure==4)copy.channels=4;
    if(failure==5){channels=std::numeric_limits<int64_t>::max();copy.first=channels-1;copy.channels=2;}
    bool rejected=false;
    try { row_initialization::copy_passes(copy,channels,row_initialization::FromZero{}); }
    catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  auto nodes=graph();auto flow=trace(nodes);
  auto declaration=row_initialization::declare_constant(nodes,flow,1,{0,{}},{1,{}});
  assert(std::holds_alternative<row_initialization::Constant>(declaration));
  auto constant=std::get<row_initialization::Constant>(declaration);
  assert(constant.target.producer==0 && std::get<step_graph::Argument>(constant.scalar).index==1 && constant.target.view.sizes==image().sizes);
  row_initialization::Initialization retained=constant;
  nodes[1].args[0].t.sizes[1]=19;nodes[1].args[1].num=2;
  assert(row_initialization::view(retained).sizes==image().sizes && constant.target.producer==0);
  nodes.clear();flow={};assert(row_initialization::view(retained).sid==7);
  for (auto kind : {Value::Scalar,Value::Bool}) {
    auto valid=graph();valid[1].args[1].kind=kind;
    assert(std::holds_alternative<row_initialization::Constant>(row_initialization::declare_constant(valid,trace(valid),1,{0,{}},{1,{}})));
  }
  auto no_previous=graph();no_previous.erase(no_previous.begin());
  auto first=row_initialization::declare_constant(no_previous,trace(no_previous),0,{0,{}},{1,{}});
  assert(std::holds_alternative<row_initialization::Constant>(first));
  assert(!std::get<row_initialization::Constant>(first).target.producer);
  // A literal fill is never a zero basis for copy initialization by inference.
  channel_writes::Catalogue catalogue{{"test::literal_write",channel_writes::Unknown{}}};
  assert(std::holds_alternative<channel_writes::Unsupported>(channel_writes::initialize_copy(no_previous,trace(no_previous),catalogue,0)));
  {
    auto replacement=no_previous;
    auto source=image(10);source.sizes[1]=3;source.strides[0]=45;
    auto target=image();target.sizes[1]=3;target.offset=15;
    Node copy;copy.op="test::copy";copy.args={tensor(source),tensor(target)};copy.out={std::nullopt};copy.out_alias={1};
    replacement.push_back(copy);
    const channel_writes::Catalogue semantics{{"test::literal_write",channel_writes::Fill{{0,{}},{1,{}}}},
        {"test::copy",channel_writes::Copy{{0,{}},{1,{}}}}};
    for(bool ordered:{false,true}) {
      auto work=replacement;
      if(ordered) {
        auto later=copy;later.args[0].t=image(11);later.args[0].t.sizes[1]=1;later.args[0].t.strides[0]=15;
        later.args[1].t=image();later.args[1].t.sizes[1]=1;later.args[1].t.offset=30;
        work.push_back(later);
      }
      const size_t writer=work.size()-1;
      const auto declared=row_initialization::declare_copy(work,trace(work),semantics,writer);
      const auto& rows=std::get<row_initialization::CopyWrite>(declared);
      assert(rows.reads_previous_rows() && std::get<row_initialization::WrittenRoot>(rows.preserved().root).node==0);
      assert(rows.value.assignments.size()==(ordered?2:1) && rows.preserved().basis.node==writer-1);
      assert(channel_writes::same_view(rows.value.view,image()) && rows.value.assignments.back().node==writer);
    }
    for(int failure=0;failure<6;++failure) {
      auto invalid=replacement;
      if(failure==0)invalid[0].op="test::unknown";
      if(failure==1)invalid[0].args[0].t.offset=1;
      if(failure==2)invalid[0].args[0].t.strides[0]++;
      if(failure==3)invalid[1].args[0].t.sid=7;
      if(failure==4)invalid[1].args[1].t.offset=30;
      if(failure==5){invalid[0].args.push_back(tensor(image(11)));invalid[0].writes.push_back(2);}
      assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_copy(invalid,trace(invalid),semantics,1)));
    }
    for(int64_t channels:{4,129,512}) {
      auto destination=image();destination.sizes[1]=channels;destination.strides[0]=channels*15;
      auto input=destination;input.sid=10;
      Node overwrite;overwrite.op="test::copy";overwrite.args={tensor(input),tensor(destination)};
      overwrite.out={std::nullopt};overwrite.out_alias={1};
      Graph whole{overwrite};
      const auto candidate=row_initialization::declare_copy(whole,trace(whole),semantics,0);
      const auto& write=std::get<row_initialization::CopyWrite>(candidate);
      assert(write.whole_target() && !write.whole_target()->producer && !write.reads_previous_rows());
      assert(write.value.assignments.size()==1 && write.value.assignments[0].first==0 && write.value.assignments[0].channels==channels);
      assert(std::holds_alternative<row_initialization::WholeTarget>(write.target));
      for(int failure=0;failure<5;++failure) {
        auto invalid=whole;
        if(failure==0)invalid[0].args[1].t.offset=15;
        if(failure==1)invalid[0].args[1].t.strides[0]++;
        if(failure==2)invalid[0].args[0].t.sid=7;
        if(failure==3)invalid[0].args[0].t.sizes[1]--;
        if(failure==4){invalid[0].args.push_back(tensor(image(12)));invalid[0].writes.push_back(2);}
        assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_copy(invalid,trace(invalid),semantics,0)));
      }
    }
    auto zero_graph=replacement;zero_graph[0].op="test::zero";zero_graph[0].args.resize(1);
    auto zero_semantics=semantics;zero_semantics["test::zero"]=channel_writes::Zero{{0,{}}};
    const auto zero_copy=row_initialization::declare_copy(zero_graph,trace(zero_graph),zero_semantics,1);
    assert(!std::get<row_initialization::CopyWrite>(zero_copy).reads_previous_rows());
    for(size_t role:{size_t(0),size_t(1)}) {
      auto fresh=replacement;
      fresh[0]=Node{};fresh[0].op="test::producer";
      if(role)fresh[0].out.push_back(image(12));
      fresh[0].out.push_back(image());fresh[0].out_alias=std::vector<int>(role+1,-1);
      const auto candidate=row_initialization::declare_copy(fresh,trace(fresh),semantics,1);
      const auto& copy=std::get<row_initialization::CopyWrite>(candidate);
      assert(copy.reads_previous_rows() && std::get<row_initialization::OutputRoot>(copy.preserved().root).output==role);
      assert(copy.preserved().basis.node==0 && std::get<step_graph::Output>(copy.preserved().basis.origin).index==role);
      fresh[0].out.push_back(image());fresh[0].out_alias.push_back(-1);
      assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_copy(fresh,trace(fresh),semantics,1)));
    }
  }
  {
    auto source=image(12);source.sizes[1]=3;source.strides[0]=45;
    auto part=image();part.sizes[1]=3;part.offset=15;
    Node copy;copy.op="test::copy";copy.args={tensor(source),tensor(part)};copy.out={std::nullopt};copy.out_alias={1};
    Graph work{copy};
    const channel_writes::Catalogue rules{{"test::copy",channel_writes::Copy{{0,{}},{1,{}}}}};
    row_initialization::ReadyParents parents{{{0,1},image()}};
    const auto candidate=row_initialization::declare_copy(work,trace(work),rules,0,parents);
    const auto& write=std::get<row_initialization::CopyWrite>(candidate);
    assert(write.ready_target() && !write.ready_target()->producer && write.reads_previous_rows());
    assert(!write.whole_target() && std::holds_alternative<row_initialization::ReadyTarget>(write.target));
    assert(channel_writes::same_view(write.value.view,image()) && write.value.assignments[0].first==1);
    auto later=copy;later.args[0].t=image(13);later.args[0].t.sizes[1]=1;later.args[0].t.strides[0]=15;
    later.args[1].t=image();later.args[1].t.sizes[1]=1;
    work.push_back(later);
    const auto ordered=row_initialization::declare_copy(work,trace(work),rules,1,parents);
    const auto& next=std::get<row_initialization::CopyWrite>(ordered);
    assert(!next.ready_target() && next.value.assignments.size()==2 && next.preserved().basis.node==0);
    assert(std::get<row_initialization::WrittenRoot>(next.preserved().root).node==0);
    for(int failure=0;failure<5;++failure) {
      Graph invalid{copy};auto facts=parents;
      if(failure==0)facts.clear();
      if(failure==1)facts.begin()->second.sid=12;
      if(failure==2)facts.begin()->second.strides[0]++;
      if(failure==3)invalid[0].args[1].t.pending=true;
      if(failure==4){Node unknown;unknown.op="test::opaque";unknown.args={tensor(image())};unknown.writes={0};
        unknown.out={std::nullopt};unknown.out_alias={0};invalid.insert(invalid.begin(),unknown);facts={{{1,1},image()}};}
      assert(std::holds_alternative<channel_writes::Unsupported>(
          row_initialization::declare_copy(invalid,trace(invalid),rules,invalid.size()-1,facts)));
    }
    Graph prefix{copy};prefix[0].args[1].t.offset=0;
    for(auto& argument:prefix[0].args)argument.t.sizes[0]=1;
    parents.begin()->second.sizes[0]=1;
    const auto single=row_initialization::declare_copy(prefix,trace(prefix),rules,0,parents);
    assert(std::get<row_initialization::CopyWrite>(single).ready_target());
    assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_copy(prefix,trace(prefix),rules,0)));
  }
  auto zero_nodes=graph();zero_nodes[1].args.resize(1);
  const auto zero=row_initialization::declare_zero(zero_nodes,trace(zero_nodes),1,{0,{}});
  assert(std::holds_alternative<row_initialization::Constant>(zero));
  assert(std::holds_alternative<row_initialization::ZeroScalar>(std::get<row_initialization::Constant>(zero).scalar));
  for (int failure=0;failure<12;++failure) {
    auto invalid=graph();auto& fill=invalid[1];
    if(failure==0)fill.args[0].t.offset=1;
    if(failure==1)fill.args[0].t.strides[0]++;
    if(failure==2)fill.args[0].t.dtype="Float";
    if(failure==3)fill.args[0].t.xdna=false;
    if(failure==4)fill.args[0].t.sizes[2]=0;
    if(failure==5)fill.args[1].kind=Value::Tensor_;
    if(failure==6)fill.out_alias={1};
    if(failure==7)fill.out_alias={0,0};
    if(failure==8)fill.out_alias={-1};
    if(failure==9){fill.args.push_back(tensor(image(8)));fill.writes.push_back(2);}
    if(failure==10){fill.args[0].t.sizes={1,4,3,5};fill.args[0].t.strides[0]=100;}
    if(failure==11)fill.args[0].t.strides[1]=16;
    assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_constant(invalid,trace(invalid),1,{0,{}},{1,{}})));
    if(failure!=5) assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_zero(invalid,trace(invalid),1,{0,{}})));
  }
  auto valid=graph();auto ledger=trace(valid);
  assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_constant(valid,ledger,1,{0,{0}},{1,{}})));
  assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_constant(valid,ledger,1,{0,{}},{0,{}})));
  assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_constant(valid,ledger,1,{0,{}},{9,{}})));
  ledger.writes.clear();assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_constant(valid,ledger,1,{0,{}},{1,{}})));
  Tensor scalar=image(9);scalar.sizes={};scalar.strides={};
  Node source;source.out={scalar};
  auto expanded=image(9);expanded.strides={0,0,0,0};
  Tensor divisor{10,{},{},0,"Long",false,false};
  Node calculation;calculation.op="test::elementwise";
  calculation.args={tensor(expanded),tensor(divisor),tensor(image())};
  calculation.writes={2};calculation.out_alias={2};calculation.out={std::nullopt};
  Graph uniform{source,calculation};
  auto description=row_initialization::declare_uniform(uniform,trace(uniform),1);assert(description);
  const auto& inputs=std::get<row_initialization::UniformOperands>(description->scalar).inputs;
  assert(inputs.size()==2 && inputs[0].producer==0 && inputs[0].view.strides==expanded.strides);
  assert(description->target.argument.index==2 && row_initialization::view(*description).sizes==image().sizes);
  {
    auto work=uniform;
    auto input=image(12);input.sizes[1]=1;input.strides[0]=15;
    auto part=image();part.sizes[1]=1;part.offset=45;
    Node copy;copy.op="test::copy";copy.args={tensor(input),tensor(part)};copy.out={std::nullopt};copy.out_alias={1};
    work.push_back(copy);
    const channel_writes::Catalogue rules{{"test::copy",channel_writes::Copy{{0,{}},{1,{}}}}};
    const auto candidate=row_initialization::declare_copy(work,trace(work),rules,2);
    const auto& write=std::get<row_initialization::CopyWrite>(candidate);
    assert(write.reads_previous_rows() && std::get<row_initialization::WrittenRoot>(write.preserved().root).node==1);
    assert(write.preserved().basis.node==1 && std::get<step_graph::Argument>(write.preserved().basis.origin).index==2);
    assert(channel_writes::same_view(write.value.view,image()));
    work[1].args[0].t.strides[3]=1;
    assert(std::holds_alternative<channel_writes::Unsupported>(row_initialization::declare_copy(work,trace(work),rules,2)));
  }
  for(int64_t channels:{129,512}) {
    auto whole=image();whole.sizes[1]=channels;whole.strides[0]=channels*15;
    auto wide=uniform;
    wide[1].args[0].t.sizes=whole.sizes;
    wide[1].args[2]=tensor(whole);
    auto declared=row_initialization::declare_uniform(wide,trace(wide),1);
    assert(declared && declared->target.view.sizes[1]==channels);
    auto literal=graph();literal[0].args[0]=literal[1].args[0]=tensor(whole);
    assert(std::holds_alternative<row_initialization::Constant>(
        row_initialization::declare_constant(literal,trace(literal),1,{0,{}},{1,{}})));
  }
  for(int failure=0;failure<6;++failure){
    auto invalid=uniform;
    if(failure==0)invalid[1].args[0].t.strides[3]=1;
    if(failure==1)invalid[1].args[0].t.sizes[1]=3;
    if(failure==2){invalid[1].args[1].t.sizes={2};invalid[1].args[1].t.strides={1};}
    if(failure==3)invalid[1].out_alias={-1};
    if(failure==4)invalid[1].args[2].t.dtype="Float";
    if(failure==5)invalid[1].args[0].t.sid=7;
    assert(!row_initialization::declare_uniform(invalid,trace(invalid),1));
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / 'constant.cpp'
            binary = Path(directory) / 'constant'
            cpp.write_text(source)
            build = subprocess.run([compiler, '-std=c++17', '-O1', '-g', '-fsanitize=address,undefined',
                                    '-fno-omit-frame-pointer', '-fno-pie', '-no-pie',
                                    '-I' + str(root / 'xdna_train/_native'), str(cpp), '-o', str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
