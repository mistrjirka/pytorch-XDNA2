"""Global row declarations keep source expressions and reject ambiguous views."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class RowDeclarationsTest(unittest.TestCase):
    def test_global_sources_views_and_merge_extents(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "row_declarations.h"
#include <cassert>
using namespace row_declarations;
int main() {
  const auto rows = window_inputs::output_rows(18, 324, 128, 51200, 204800);
  assert(rows);
  forward_row_values::Value local{0, *rows, 2, forward_row_values::Identity{}};
  const auto coefficients = forward_row_values::coefficients(local, 1);
  const auto activated = forward_row_values::activation(*coefficients, 0.2f);
  const auto global = globalize(*activated, {17, 29, 50});
  assert(global && global->producer == 17);
  const auto& affine = std::get<forward_row_values::ActivatedCoefficients>(global->transform);
  assert(affine.stage == 29 && affine.slope == 0.2f);
  assert(activated->producer == 0 && std::get<forward_row_values::ActivatedCoefficients>(activated->transform).stage == 1);
  assert(!globalize(*activated, {17}));
  auto secondary=local;secondary.output=1;
  auto secondary_affine=forward_row_values::activation(*forward_row_values::coefficients(secondary,1),0.2f);
  assert(globalize(*secondary_affine,{17,29})->output==1 && local.output==0);
  step_graph::Tensor view;
  view.sid = 4; view.dtype = "BFloat16";
  view.sizes = {1,256,16,16}; view.strides = {65536,256,16,1};
  Table table;
  table.declare({50,0}, {view, *global});
  const auto* found = table.read({50,0}, view);
  assert(found && found->value.producer == 17);
  auto merge = merge_source(*found, {18,324,256,324,0});
  assert(merge && merge->blocks == 2 && merge->row_stride == 128 && merge->output_width == 256);
  assert(!merge_source(*found, {20,324,256,324,0}));
  assert(!merge_source(*found, {18,324,256,324,1}));
  assert(!merge_source(*found, {18,324,192,324,0}));
  auto short_source = *found;
  short_source.value.rows.bytes = 1;
  assert(!merge_source(short_source, {18,324,256,324,0}));
  short_source = *found; short_source.value.blocks = 1;
  assert(!merge_source(short_source, {18,324,256,324,0}));
  auto partial = view; partial.offset = 1;
  assert(!table.read({50,0}, partial));
  partial = view; partial.sizes[1] = 128;
  assert(!table.read({50,0}, partial));
  partial = view; partial.strides[0] += 1;
  assert(!table.read({50,0}, partial));
  partial = view; partial.dtype = "Float";
  assert(!table.read({50,0}, partial));
  assert(!table.read({51,0}, view));
  auto other = *global; other.producer = 99;
  table.declare({50,1}, {view, other});
  assert(table.read({50,0}, view)->value.producer == 17);
  assert(table.read({50,1}, view)->value.producer == 99);
  table.declare({50,0}, {view, *global});
  assert(!table.read({50,0}, view));  // Duplicate roles are not a guessed unique output.
  assert(table.read({50,1}, view));
  Declaration pool{view, {3, *window_inputs::output_rows(18,324,128,51200,102400),
                           1, forward_row_values::Identity{}}};
  pool.view.sizes[1] = 64;
  auto wide_plane = merge_source(pool, {18,324,64,324,0});
  assert(wide_plane && wide_plane->output_width == 128 && wide_plane->blocks == 1);
  pool.value.rows.row_stride = 256;
  assert(!merge_source(pool, {18,324,64,324,0}));
  // Read identity includes the unique writer output role, never same shape alone.
  Table masks;Declaration mask{view,{17,*rows,2,forward_row_values::Identity{}}};
  masks.declare({0,0},mask);
  step_graph::Dataflow flow;flow.writes.resize(2);
  flow.writes[0].push_back({view,step_graph::Output{0}});
  step_graph::Read read{view,{1,{}},0};
  assert(flow.output(read)==0 && primary_rows(masks,flow,read));
  assert(cast_writer_rows(masks,flow,read)); // fresh sigmoid output role
  step_graph::Tensor ae{6,{16,3,128,128},{49152,16384,128,1},0,"BFloat16",true};
  const auto ae_rows=window_inputs::output_rows(130,16*130*130,64,35186176/2,35186176);
  assert(ae_rows);
  step_graph::Dataflow ae_flow; ae_flow.writes.resize(2);
  ae_flow.writes[0].push_back({ae,step_graph::AliasedOutput{0,{1,{}}}});
  ae_flow.writes[1].push_back({ae,step_graph::Argument{1,{}}});
  step_graph::Read cast_read{ae,{0,{}},0};
  Table ae_table, plain_write;
  const forward_row_values::Value raster{0,*ae_rows,1,forward_row_values::Identity{}};
  ae_table.declare_written(ae_flow,0,{ae,raster,true});
  plain_write.declare_written(ae_flow,0,{ae,raster});
  auto row=cast_writer_rows(ae_table,ae_flow,cast_read);
  assert(row && std::get<Written>(row->source).node==0 && std::get<Written>(row->source).sid==6);
  assert(!cast_writer_rows(plain_write,ae_flow,cast_read));
  auto wrong=cast_read; wrong.view.offset=1;
  assert(!cast_writer_rows(ae_table,ae_flow,wrong));
  wrong=cast_read; wrong.view.sizes[1]=2;
  assert(!cast_writer_rows(ae_table,ae_flow,wrong));
  wrong=cast_read; wrong.producer=1;
  assert(!cast_writer_rows(ae_table,ae_flow,wrong));
  flow.reads.resize(3);
  flow.writes.resize(3);
  auto nested=read;nested.argument.elements={2};
  flow.reads[1]={nested};
  auto check=[&](Formats first,std::optional<Formats> second) {
    Table t;
    assert(t.accepted_output({0,0})==Formats::Either);
    t.accept_input(1,nested.argument,first);
    if(second)t.accept_input(2,read.argument,*second);
    t.resolve_consumers(flow);
    assert(t.accepted_output({0,1})==Formats::Either);
    assert(!t.reader_formats({0,1}));
    assert(t.reader_formats({0,0}));
    return t.accepted_output({0,0});
  };
  assert(check(Formats::Planar,std::nullopt)==Formats::Planar);
  assert(check(Formats::Raster,std::nullopt)==Formats::Raster);
  assert(check(Formats::PaddedStrip,std::nullopt)==Formats::PaddedStrip);
  flow.reads[2]={read};
  assert(check(Formats::PaddedStrip,Formats::PaddedStrip)==Formats::PaddedStrip);
  assert(check(Formats::PaddedStrip,Formats::Either)==Formats::None);
  assert(check(Formats::PaddedStrip,std::nullopt)==Formats::None);
  Table duplicate;
  duplicate.accept_input(1,nested.argument,Formats::PaddedStrip);
  duplicate.accept_input(1,nested.argument,Formats::Raster);
  duplicate.accept_input(2,read.argument,Formats::PaddedStrip);
  duplicate.resolve_consumers(flow);
  assert(duplicate.reader_formats({0,0})==Formats::None);
  assert(check(Formats::Either,Formats::Raster)==Formats::Raster);
  assert(check(Formats::Either,Formats::Planar)==Formats::Planar);
  assert(check(Formats::Planar,Formats::Raster)==Formats::None);
  Table co128;
  co128.accept_input(1,nested.argument,Formats::Co128Affine);
  co128.resolve_consumers(flow);
  assert(co128.requires_co128({0,0}));
  assert(co128.accepted_output({0,0})==Formats::Raster);
  assert(!co128.requires_co128({0,1}));
  co128.accept_input(2,read.argument,Formats::Planar);
  co128.resolve_consumers(flow);
  assert(co128.requires_co128({0,0}));
  assert(co128.accepted_output({0,0})==Formats::None);
  window_inputs::RowStorage packed{1,18,324,128,41472,19,2432,165888};
  assert(co128_affine(packed,65) && co128_affine(packed,256));
  packed.row_stride=64;
  assert(!co128_affine(packed,128));
  assert(check(Formats::Either,std::nullopt)==Formats::Raster);
  assert(check(Formats::Planar,std::nullopt)==Formats::None);
  auto layout=epilogue_layout(mask,nullptr,{18,324,256,324,0});
  assert(layout && layout->matches(128,0) && !layout->matches(64,0) && !layout->matches(128,128));
  auto dot=mask;
  assert(epilogue_layout(mask,&dot,{18,324,256,324,0})->matches(128,0));
  dot.value.output=1;
  assert(epilogue_layout(mask,&dot,{18,324,256,324,0})->matches(128,128));
  dot=mask;dot.value.transform=forward_row_values::Coefficients{29};
  assert(epilogue_layout(mask,&dot,{18,324,256,324,0})->matches(128,0));
  dot=mask;
  dot.value.producer=99;
  assert(epilogue_layout(mask,&dot,{18,324,256,324,0})->matches(128,128));
  dot=mask;dot.value.rows.base+=128;
  assert(epilogue_layout(mask,&dot,{18,324,256,324,0})->matches(128,128));
  dot=mask;dot.value.rows.bytes=1;
  assert(!epilogue_layout(mask,&dot,{18,324,256,324,0}));
  dot=mask;dot.value.rows.row_stride=256;
  assert(!epilogue_layout(dot,nullptr,{18,324,256,324,0}));
  auto changed=read;changed.view.offset=1;assert(!primary_rows(masks,flow,changed));
  changed=read;changed.producer.reset();assert(!flow.output(changed) && !primary_rows(masks,flow,changed));
  flow.writes[0][0].origin=step_graph::Output{1};
  assert(flow.output(read)==1 && !primary_rows(masks,flow,read));
  flow.writes[0].push_back({view,step_graph::Output{0}});
  assert(!flow.output(read) && !primary_rows(masks,flow,read));
  flow.writes[0]={{view,step_graph::Argument{0,{}}}};
  assert(!flow.output(read) && !primary_rows(masks,flow,read));
  flow.writes[0].push_back({view,step_graph::AliasedOutput{0,{0,{}}}});
  assert(flow.output(read)==0 && primary_rows(masks,flow,read));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "declarations.cpp", Path(folder) / "declarations"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
