"""Projected input plans retain exact parent/read identity and bit-copy geometry."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from cpp_program_catalogue import catalogue_setup
from program_catalogue import catalogue


class RowInputProjectionTest(unittest.TestCase):
    def test_exact_projection_recipe_and_missing_parent_rejection(self):
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        source = r'''
#include "row_input_projection.h"
#include <array>
#include <cassert>
step_graph::Tensor image(int64_t channels) {
  return {7,{2,channels,8,8},{channels*64,64,8,1},0,"BFloat16",true,false};
}
step_graph::Value tensor(step_graph::Tensor view) {step_graph::Value value;value.kind=step_graph::Value::Tensor_;value.t=view;return value;}
row_declarations::Declaration rows(step_graph::Tensor view) {
  const int64_t stride=view.sizes[1]<=64?64:128;
  const int64_t blocks=(view.sizes[1]+stride-1)/stride;
  auto storage=window_inputs::output_rows(10,200,stride,4096*stride,size_t(8192*stride*blocks));
  assert(storage);
  return {view,{0,*storage,size_t(blocks),forward_row_values::Identity{}}};
}
int main() {
  auto& c=program_stream::catalogue();
  SETUP
  c.validate();
  for (const auto input : {std::array<int64_t,3>{4,3,1},{96,61,35},{128,63,65},{3,2,1},{512,300,35},{129,128,1},{512,384,128},{192,127,2},{129,127,2},{256,63,128},{512,127,129},{512,63,256}}) {
    auto parent=image(input[0]),part=parent;part.offset=input[1]*64;part.sizes[1]=input[2];
    step_graph::Graph graph(2);graph[0].out={parent};graph[1].args={tensor(part)};
    auto flow=step_graph::trace(graph);row_declarations::Table table;
    table.declare({0,0},rows(parent));
    auto logical=row_input_projection::project_read(flow,1,0,parent);
    assert(logical && logical->first==input[1] && logical->channels==input[2]);
    auto projected=row_input_projection::project_input_rows(table,flow,*flow.read(1,0),1,c);
    assert(projected && projected->source.first==input[1] && projected->source.channels==input[2]);
    assert(projected->source.read.producer==0 && projected->source.parent.view.sizes==parent.sizes);
    assert(projected->tiles.size()==size_t((input[2]+127)/128));
    int64_t offset=0;
    for (const auto& part:projected->tiles) {
      const int64_t first=input[1]+offset,count=std::min<int64_t>(128,input[2]-offset);
      assert(part.read.first==first && part.read.channels==count);
      assert(part.read.value.view.sizes[1]==input[2]);
      assert(part.work.recipe.groups==1 && part.work.recipe.wp==10);
      assert(part.work.needs.capabilities.count("window/engine/materialize"));
      assert(part.work.needs.capabilities.count("window/fragment/channel_layout"));
      const auto tile=row_input_projection::source_tile(part.read);assert(tile);
      assert(tile->block==first/128 && tile->first==first%128);
      const auto descriptor=window_stream::describe(part.work.recipe,{rows(parent).value.rows.row_stride,1},tile->next_channels?128:0);
      assert(descriptor.mat==1 && descriptor.exports==1 && descriptor.channel_layout==1);
      const auto packet=unary_parameters::encode(row_input_projection::placement(part.read),128,1024);
      assert(descriptor.saved==(tile->next_channels?128:0));
      assert(packet.mode==(tile->next_channels?unary_export_packet::Mode::ChannelSpan:unary_export_packet::Mode::ChannelPlace));
      assert(packet.first==first%128 && packet.channels==count && packet.lower==tile->next_channels);
      assert(part.work.recipe.chunks==(tile->channels+63)/64);
      offset+=count;
    }
    assert(offset==input[2]);
    auto saved=*projected;graph[0].out.clear();table={};flow={};
    assert(saved.source.parent.view.sizes==parent.sizes && saved.source.read.view.offset==part.offset);
  }
  for (int failure=0;failure<8;++failure) {
    auto parent=image(failure==5?256:4),part=parent;part.offset=3*64;part.sizes[1]=1;
    step_graph::Graph graph(2);graph[0].out={parent};graph[1].args={tensor(part)};
    if(failure==0)graph[1].args[0].t.offset=1;
    if(failure==1)graph[1].args[0].t.dtype="Float";
    if(failure==2)graph[1].args[0].t.strides[0]--;
    if(failure==3)graph[1].args[0].t.sizes[1]=2;
    if(failure==4)graph[0].out={parent,parent};
    if(failure==5) {graph[1].args[0].t.offset=63*64;graph[1].args[0].t.sizes[1]=194;}
    if(failure==7)graph[1].args[0].t=parent;
    auto flow=step_graph::trace(graph);row_declarations::Table table;
    auto value=rows(parent);
    if(failure==6)value.value.transform=forward_row_values::Coefficients{0};
    table.declare({0,0},value);
    assert(!row_input_projection::project_input_rows(table,flow,*flow.read(1,0),1,c));
    if(failure!=4 && failure!=6)assert(!row_input_projection::project_read(flow,1,0,parent));
  }
  // An external read needs a caller-supplied real parent, not a graph output.
  auto external=image(4),slice=external;slice.offset=64;slice.sizes[1]=1;
  step_graph::Graph boundary_graph(1);boundary_graph[0].args={tensor(slice)};
  const auto boundary_flow=step_graph::trace(boundary_graph);
  const auto logical=row_input_projection::project_read(boundary_flow,0,0,external);
  assert(logical&&!logical->value.producer&&logical->parent.sizes[1]==4);
  row_input_projection::Declaration external_declaration=row_input_projection::ExternalRead{logical->value};
  assert(row_input_projection::read_value(external_declaration).view.offset==64);
  auto internal_read=logical->value;internal_read.producer=0;
  bool rejected_internal=false;try{row_input_projection::ExternalRead invalid{internal_read};}
  catch(const std::invalid_argument&){rejected_internal=true;}assert(rejected_internal);
  internal_read.producer.reset();internal_read.view.pending=true;
  bool rejected_pending=false;try{row_input_projection::ExternalRead invalid{internal_read};}
  catch(const std::invalid_argument&){rejected_pending=true;}assert(rejected_pending);
  auto identity=std::make_shared<allocation_version::Identity>();
  allocation_version::Stamp stamp(identity,0);
  row_input_projection::Parent boundary=row_input_projection::Boundary{{0,0},stamp,64};
  assert(identity.use_count()==1&&row_input_projection::physical_channels(boundary)==64);
  const auto key=row_input_projection::reference(boundary);
  assert(std::get<row_declarations::Boundary>(key).node==0);
  bool no_writer=false;try{row_declarations::writer_node(key);}catch(const std::invalid_argument&){no_writer=true;}assert(no_writer);
  const auto& declaration=std::get<row_input_projection::Boundary>(boundary);
  assert(row_input_projection::same_version(declaration,stamp));
  assert(!row_input_projection::same_version(declaration,allocation_version::Stamp(identity,1)));
  auto other=std::make_shared<allocation_version::Identity>();
  assert(!row_input_projection::same_version(declaration,allocation_version::Stamp(other,0)));
  identity.reset();assert(!row_input_projection::same_version(declaration,stamp));
  auto parent=image(4);step_graph::Graph graph(2);graph[0].out={parent};
  auto part=parent;part.sizes[1]=1;graph[1].args={tensor(part)};
  auto flow=step_graph::trace(graph);row_declarations::Table missing;
  assert(!row_input_projection::project_input_rows(missing,flow,*flow.read(1,0),1,c));
  missing.declare({0,0},rows(parent));
  assert(!row_input_projection::project_input_rows(missing,flow,*flow.read(1,0),0,c));

  // A finished out= writer has a Written key, not a fresh output role.
  step_graph::Graph alias_graph(3);
  alias_graph[0].args={tensor(parent)};alias_graph[0].out={std::nullopt};alias_graph[0].out_alias={0};
  alias_graph[1].args={tensor(parent)};alias_graph[2].args={tensor(part)};
  const auto alias_flow=step_graph::trace(alias_graph);
  row_declarations::Table writes;
  assert(!row_declarations::whole_raster(writes,alias_flow,*alias_flow.read(1,0)));
  writes.declare_written(alias_flow,0,rows(parent));
  const auto raster=row_declarations::whole_raster(writes,alias_flow,*alias_flow.read(1,0));
  assert(raster && std::get<row_declarations::Written>(raster->source).sid==parent.sid);
  assert(!row_declarations::whole_raster(writes,alias_flow,*alias_flow.read(2,0)));
}
'''.replace('SETUP', catalogue_setup(catalogue()))
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'projection.cc', Path(folder) / 'projection'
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
