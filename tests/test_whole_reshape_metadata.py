"""Whole-reshape declarations retain the captured argument and its writer."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class WholeReshapeMetadataTest(unittest.TestCase):
    def test_recorded_geometry_is_not_writer_authority(self):
        compiler = shutil.which('c++')
        if not compiler:
            self.skipTest('C++ compiler unavailable')
        native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        source = r'''
#include "captured_row_parents.h"
#include "prepared_results.h"
#include <cassert>
using namespace step_graph;
Tensor image(int sid) { return {sid,{2,128,1,1},{128,1,1,1},0,"BFloat16",true,false}; }
Tensor matrix(int sid) { return {sid,{2,128},{128,1},0,"BFloat16",true,false}; }
Tensor flat(int sid) { return {sid,{256},{1},0,"BFloat16",true,false}; }
Value t(Tensor x) { Value v; v.kind=Value::Tensor_; v.t=std::move(x); return v; }
Node copy(Tensor source, Tensor target) {
  Node n; n.op="copy"; n.args={t(source),t(target)}; n.out={std::nullopt}; n.out_alias={1}; return n;
}
int main() {
  Node source; source.op="source"; source.out={image(1)}; source.out_alias={-1};
  Node zero; zero.op="zero"; zero.args={t(flat(2))}; zero.out={std::nullopt}; zero.out_alias={0};
  Node observe; observe.op="observe"; observe.args={t(image(2))};
  Node source2; source2.op="source"; source2.out={image(3)}; source2.out_alias={-1};
  Graph g={source,zero,copy(matrix(1),matrix(2)),observe,source2,copy(matrix(3),matrix(2))};
  auto flow=trace(g);
  channel_writes::Catalogue cat{{"zero",channel_writes::Zero{{0,{}}}},
      {"copy",channel_writes::Copy{{0,{}},{1,{}}}}};
  auto z=row_initialization::declare_zero(g,flow,1,{0,{}});
  assert(std::holds_alternative<row_initialization::Constant>(z));
  auto c=std::get<row_initialization::Constant>(z);
  assert(c.target.view.sizes==flat(2).sizes && c.geometry && c.geometry->sizes==image(2).sizes);
  auto first=row_initialization::declare_copy(g,flow,cat,2);
  assert(std::holds_alternative<row_initialization::CopyWrite>(first));
  auto initial=std::get<row_initialization::CopyWrite>(first);
  assert(initial.whole_target() && initial.whole_target()->producer==1);
  assert(initial.value.assignments[0].source.producer==0 && initial.value.assignments[0].source.view.sizes==matrix(1).sizes);
  auto rows=window_inputs::output_rows(3,18,128,4096,16384); assert(rows);
  row_declarations::Table table;
  auto declared=image(1); declared.sid=-1; // normal fresh-output declarations have no SID
  table.declare({0,0},{declared,{0,*rows,1,forward_row_values::Identity{}}});
  auto projected=row_declarations::projected_channels(table,flow,initial.value.assignments[0].source);
  assert(projected && projected->first==0 && projected->channels==128);
  // A completed external image may only appear as a matrix in this graph.
  // Its stamped ready parent supplies geometry, never a synthetic writer.
  Graph cold={zero,copy(matrix(1),matrix(2)),observe};
  auto cold_flow=trace(cold);
  assert(!channel_writes::reshape_witness(cold_flow,matrix(1)));
  assert(std::holds_alternative<channel_writes::Unsupported>(
      row_initialization::declare_copy(cold,cold_flow,cat,1)));
  row_initialization::ReadyParents ready{{{1,0},image(1)}};
  auto cold_copy=row_initialization::declare_copy(cold,cold_flow,cat,1,ready);
  assert(std::holds_alternative<row_initialization::CopyWrite>(cold_copy));
  const auto& cold_assignment=std::get<row_initialization::CopyWrite>(cold_copy).value.assignments[0];
  assert(!cold_assignment.source.producer && cold_assignment.source_geometry &&
         cold_assignment.source_geometry->sizes==image(1).sizes);
  ready.begin()->second.sizes[0]=4;
  assert(std::holds_alternative<channel_writes::Unsupported>(
      row_initialization::declare_copy(cold,cold_flow,cat,1,ready)));
  // Replanning a decoded capture uses the root at this argument, with graph
  // indices rather than the sequence numbers carried by the capture.
  cold[1].seq=6;
  const auto replan_copy=[&](const Graph& capture) {
    const auto captured_flow=trace(capture);
    const auto captured_parents=captured_row_parents::whole_copy_sources(capture,captured_flow,cat);
    return row_initialization::declare_copy(capture,captured_flow,cat,1,captured_parents);
  };
  assert(std::holds_alternative<channel_writes::Unsupported>(replan_copy(cold)));
  auto& root=cold[1].args[0].t.row_root_shape;
  root={2,64,1,2}; // same element count, wrong raster
  assert(std::holds_alternative<channel_writes::Unsupported>(replan_copy(cold)));
  root=image(1).sizes;
  auto captured_copy=replan_copy(cold);
  assert(std::holds_alternative<row_initialization::CopyWrite>(captured_copy));
  const auto& captured=std::get<row_initialization::CopyWrite>(captured_copy);
  assert(captured.whole_target() && captured.whole_target()->producer==0);
  const auto& from=captured.value.assignments[0];
  assert(!from.source.producer && from.source.argument.index==0 &&
         channel_writes::same_view(from.source.view,matrix(1)) && from.source_geometry &&
         channel_writes::same_view(*from.source_geometry,image(1)));
  auto no_witness=cold;
  no_witness.pop_back();
  assert(std::holds_alternative<channel_writes::Unsupported>(replan_copy(no_witness)));
  cold[1].args[1].t.row_root_shape=root;
  root.clear(); // the destination's recorded root cannot stand in for the source's
  assert(std::holds_alternative<channel_writes::Unsupported>(replan_copy(cold)));
  auto stale=initial.value.assignments[0].source; stale.producer=4;
  assert(!row_declarations::projected_channels(table,flow,stale));
  auto next=row_initialization::declare_copy(g,flow,cat,5);
  assert(std::holds_alternative<row_initialization::CopyWrite>(next));
  auto replacement=std::get<row_initialization::CopyWrite>(next);
  assert(replacement.whole_target()->producer==2 && replacement.value.assignments[0].source.producer==4);
  assert(prepared_results::whole_reshape_alias(image(2),matrix(2),512,512));
  assert(prepared_results::whole_reshape_alias(image(2),flat(2),512,512));
  assert(!prepared_results::whole_alias(image(2),matrix(2),512,512));
  assert(!prepared_results::whole_reshape_alias(image(2),matrix(2),514,514));
  assert(!prepared_results::whole_reshape_alias(image(2),matrix(2),512,511));
  auto bad=matrix(2); bad.sizes={4,64}; bad.strides={64,1};
  assert(!channel_writes::whole_reshape(bad,image(2)));
  assert(!prepared_results::whole_reshape_alias(image(2),bad,512,512));
  bad=matrix(2); bad.offset=1; assert(!channel_writes::whole_reshape(bad,image(2)));
  bad=matrix(2); bad.strides[0]=129; assert(!channel_writes::whole_reshape(bad,image(2)));
  bad=matrix(2); bad.dtype="Float"; assert(!channel_writes::whole_reshape(bad,image(2)));
  auto wrong=image(2); wrong.sizes={2,64,1,2}; wrong.strides={128,2,2,1};
  Node ambiguous; ambiguous.op="observe"; ambiguous.args={t(wrong)}; g.push_back(ambiguous);
  assert(!channel_writes::reshape_witness(trace(g),flat(2)));
  flow=trace(g);
  flow.reads[5][0].producer=5; // future producer never becomes value authority
  auto rejected=row_initialization::declare_copy(g,flow,cat,5);
  assert(std::holds_alternative<channel_writes::Unsupported>(rejected));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'whole_reshape.cc'
            binary = Path(directory) / 'whole_reshape'
            path.write_text(source)
            subprocess.run([compiler, '-std=c++17', '-I', str(native), str(path), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)
