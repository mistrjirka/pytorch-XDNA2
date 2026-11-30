"""Checked mixed-plane logical partitions and original-event Combine contracts."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]

class FlatCompositeTest(unittest.TestCase):
 def compile_run(self,source):
  with tempfile.TemporaryDirectory() as directory:
   cpp=Path(directory)/'check.cpp';binary=cpp.with_suffix('');cpp.write_text(source)
   result=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr)
   result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
   self.assertEqual(result.returncode,0,result.stderr)
 def test_real_parent_partitions_rank_normalization_and_exact_piece(self):
  self.compile_run(r'''
#include "flat_composite.h"
#include <cassert>
using namespace step_graph;
Tensor tensor(int64_t sid,std::vector<int64_t>sizes){
 Tensor t;t.sid=sid;t.sizes=sizes;t.strides.resize(sizes.size());t.dtype="BFloat16";
 int64_t stride=1;for(size_t axis=sizes.size();axis--;){t.strides[axis]=stride;stride*=sizes[axis];}return t;
}
Value value(Tensor t){Value v;v.kind=Value::Tensor_;v.t=std::move(t);return v;}
int main(){
 value_views::Catalogue catalogue{{"cat",value_views::Concat{0,1}}};
 for(int64_t width:{33,65}){
  Graph graph(5);auto a=tensor(1,{2,64,4,width}),b=tensor(2,{2,64,2,(width+1)/2});
  graph[0].out={a};graph[1].out={b};
  auto av=tensor(1,{2,64*4*width}),bv=tensor(2,{2,64*2*((width+1)/2)});
  Value list;list.kind=Value::List;list.list={value(av),value(bv)};Value dimension;dimension.kind=Value::Scalar;dimension.num=1;
  const int64_t row=av.sizes[1]+bv.sizes[1];
  graph[2].op="cat";graph[2].args={list,dimension};graph[2].out={tensor(3,{2,row})};
  const auto normalized=tensor(3,{2,row,1,1});
  graph[3].args={value(normalized),value(normalized)};graph[3].out={tensor(4,{2,row,1,1})};
  auto selected=a;selected.sid=4;selected.strides[0]=row;graph[4].args={value(selected)};
  const auto flow=trace(graph);
  const auto operand=flat_composite::operand(graph,flow,*flow.read(3,0),catalogue,{});
  assert(operand && operand->layout.batch==2 && operand->layout.row==row && operand->sources.size()==2);
  assert(operand->layout.piece(flow.read(4,0)->view)==std::optional<size_t>{0});
  assert(row%(4*width)!=0 && row%(2*((width+1)/2))!=0); // original rejected mixed-plane case
  assert(operand->sources[0].parent.sizes==a.sizes && operand->sources[1].parent.sizes==b.sizes);
  assert(operand->sources[0].read.producer==0 && operand->sources[1].read.producer==1);
  auto second=b;second.offset=av.sizes[1];second.strides[0]=row;
  assert(operand->layout.piece(second)==std::optional<size_t>{1});
  for(int invalid=0;invalid<5;++invalid){auto bad=selected;
   if(invalid==0)bad.strides[0]=av.sizes[1];if(invalid==1)bad.offset=1;
   if(invalid==2)--bad.sizes[1];if(invalid==3)bad.strides[1]++;
   if(invalid==4)bad.dtype="Float";
   assert(!operand->layout.piece(bad));
  }
  flat_composite::Operation op{3,operand->layout,{operand->sources,operand->sources},{*flow.read(3,0),*flow.read(3,1)},0,false};
  flat_composite::Operations ops;ops.emplace(3,op);
  auto complete=*flow.read(4,0);complete.view=tensor(4,{2,row});
  const auto nested=flat_composite::operand(graph,flow,complete,catalogue,ops);
  assert(nested && nested->sources[1].piece==1 && nested->layout.same(operand->layout));
  complete.view.offset=1;assert(!flat_composite::operand(graph,flow,complete,catalogue,ops));
  auto boundary=graph;boundary[0].out.clear();boundary[1].out.clear();
  auto boundary_flow=trace(boundary);
  assert(!flat_composite::operand(boundary,boundary_flow,*boundary_flow.read(3,0),catalogue,{}));
  boundary[2].args[0].list[0].t.row_root_shape=a.sizes;boundary[2].args[0].list[1].t.row_root_shape=b.sizes;
  boundary_flow=trace(boundary);
  assert(flat_composite::operand(boundary,boundary_flow,*boundary_flow.read(3,0),catalogue,{}));
 }
 for(int failure:{0,1,2}){bool rejected=false;try{
  if(failure==0)(void)flat_composite::Layout{{{2,64,4,33},{3,64,2,17}}};
  if(failure==1)(void)flat_composite::Layout{{{2,0,4,33}}};
  if(failure==2)(void)flat_composite::Layout{{{INT64_MAX,64,4,33}}};
 }catch(const std::invalid_argument&){rejected=true;}catch(const std::overflow_error&){rejected=true;}assert(rejected);}
}
''')

if __name__=='__main__':unittest.main()
