"""Unary packets and sliced row reads must preserve operation and view identity."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xdna_train/_designs"))
from unary_fragments import export_kernel_specs


class UnaryExportsTest(unittest.TestCase):
    def test_kernel_contract_validation(self):
        for mask in range(4096):
            specs = export_kernel_specs(mask, core_word=28, window_rows=198)
            spec = specs[0]
            self.assertEqual(len(specs),2 if mask & 2048 else 1)
            if mask & 2048:
                self.assertEqual(specs[1].symbol,'unary_export_saved_input')
                self.assertIn('-DUNARY_SAVED_INPUT_ONLY',specs[1].flags)
                self.assertNotIn('-DUNARY_SAVED_INPUT_ONLY',spec.flags)
            self.assertIn(f"-DUNARY_EXPORT_MASK={mask}", spec.flags)
            self.assertEqual(spec.arguments[1], "a")  # the saved window
            self.assertEqual(spec.arguments[4], "rtp")
        for field, value in (("mask", -1), ("mask", 4096), ("mask", True), ("core_word", 63), ("core_word", -1),
                             ("window_rows", 1)):
            args = dict(mask=7, core_word=28, window_rows=198)
            args[field] = value
            with self.assertRaises((TypeError, ValueError)):
                export_kernel_specs(**args)

    def test_packets_and_projected_reads(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler is unavailable")
        source = r'''
#include "unary_parameters.h"
#include "row_declarations.h"
#include "instruction_binding.h"
#include <cassert>
#include <iostream>

using Tensor = step_graph::Tensor;
Tensor tensor(int64_t sid, int64_t channels) {
  return {sid, {64,channels,64,64}, {channels*4096,4096,64,1}, 0, "BFloat16", true, false};
}
step_graph::Value argument(const Tensor& view) {
  step_graph::Value value; value.kind=step_graph::Value::Tensor_; value.t=view; return value;
}
row_declarations::Declaration rows(const Tensor& parent, int64_t stride) {
  const int64_t wp=parent.sizes[3]+2, total=parent.sizes[0]*(parent.sizes[2]+2)*wp;
  const int64_t block_rows=total+wp+1+198;
  const int64_t blocks=(parent.sizes[1]-1)/stride+1;
  auto storage=window_inputs::output_rows(wp,total,stride,block_rows*stride,size_t(blocks*block_rows*stride*2));
  assert(storage);
  return {parent,{0,*storage,size_t(blocks),forward_row_values::Identity{}}};
}

void projections() {
  auto parent=tensor(223,4), rgb=parent, mask=parent;
  rgb.sizes[1]=3; mask.sizes[1]=1; mask.offset=12288;
  step_graph::Graph graph(3); graph[0].out={parent}; graph[0].out_alias={-1};
  graph[1].args={argument(rgb)}; graph[2].args={argument(mask)};
  auto flow=step_graph::trace(graph);
  row_declarations::Table table; table.declare({0,0},rows(parent,64));
  assert(!table.read({0,0},rgb));
  assert(!row_declarations::primary_rows(table,flow,*flow.read(1,0)));
  auto a=row_declarations::projected_channels(table,flow,*flow.read(1,0));
  auto b=row_declarations::projected_channels(table,flow,*flow.read(2,0));
  assert(a && b && a->first==0 && a->channels==3 && b->first==3 && b->channels==1);
  assert(std::get<row_declarations::Output>(a->source).node==0 && std::get<row_declarations::Output>(a->source).index==0 && a->parent.view.sizes[1]==4);
  assert(a->read.view.strides[0]==16384 && a->parent.value.rows.row_stride==64);
  assert(b->read.view.offset==12288 && b->read.producer==std::optional<size_t>(0));
  auto bad=*flow.read(2,0); bad.view.offset=1;
  assert(!row_declarations::projected_channels(table,flow,bad));
  bad=*flow.read(2,0); bad.view.sizes[1]=2;
  assert(!row_declarations::projected_channels(table,flow,bad));
  bad=*flow.read(1,0); bad.view.strides[0]=12288;
  assert(!row_declarations::projected_channels(table,flow,bad));
  bad=*flow.read(1,0); bad.view.sizes[2]=32;
  assert(!row_declarations::projected_channels(table,flow,bad));
  bad=*flow.read(1,0); bad.view.dtype="Float";
  assert(!row_declarations::projected_channels(table,flow,bad));
  bad=*flow.read(1,0); bad.view.xdna=false;
  assert(!row_declarations::projected_channels(table,flow,bad));
  bad=*flow.read(1,0); bad.producer.reset();
  assert(!row_declarations::projected_channels(table,flow,bad));
  graph[0].out={parent,parent}; flow=step_graph::trace(graph);
  assert(!flow.output_write(*flow.read(1,0)) && !flow.output(*flow.read(1,0)));
  assert(!row_declarations::projected_channels(table,flow,*flow.read(1,0)));
  graph[0].out={std::nullopt,parent}; flow=step_graph::trace(graph);
  row_declarations::Table secondary; secondary.declare({0,1},rows(parent,64));
  a=row_declarations::projected_channels(secondary,flow,*flow.read(1,0));
  assert(a && std::get<row_declarations::Output>(a->source).index==1);
  assert(!row_declarations::projected_channels(table,flow,*flow.read(1,0)));
  graph[0].out={std::nullopt}; graph[0].args={argument(parent)};
  graph[0].out_alias={0}; graph[0].writes={0}; flow=step_graph::trace(graph);
  a=row_declarations::projected_channels(table,flow,*flow.read(1,0));
  assert(a && std::get<row_declarations::Output>(a->source).index==0);  // duplicate argument write is not a second output
  for (int64_t channels : {96,128,257,512}) {
    parent=tensor(223,channels); auto view=parent;
    view.offset=61*4096; view.sizes[1]=35;
    graph=step_graph::Graph(2); graph[0].out={parent}; graph[1].args={argument(view)};
    flow=step_graph::trace(graph); row_declarations::Table current;
    current.declare({0,0},rows(parent,128));
    auto projection=row_declarations::projected_channels(current,flow,*flow.read(1,0));
    assert(projection && projection->first==61 && projection->channels==35);
    assert(projection->parent.value.blocks==size_t((channels+127)/128));
    auto original=rows(parent,128); original.value.transform=forward_row_values::Coefficients{0};
    row_declarations::Table affine; affine.declare({0,0},original);
    assert(!row_declarations::projected_channels(affine,flow,*flow.read(1,0)));
    original=rows(parent,128); original.value.rows.wp++;
    row_declarations::Table wrong_grid; wrong_grid.declare({0,0},original);
    assert(!row_declarations::projected_channels(wrong_grid,flow,*flow.read(1,0)));
    original=rows(parent,128); original.value.rows.bytes=1;
    row_declarations::Table short_storage; short_storage.declare({0,0},original);
    assert(!row_declarations::projected_channels(short_storage,flow,*flow.read(1,0)));
    current.declare({0,0},rows(parent,128));
    assert(!row_declarations::projected_channels(current,flow,*flow.read(1,0)));
    view.sizes[1]=2; view.offset=127*4096; graph[1].args={argument(view)};
    if (channels>128) {
      flow=step_graph::trace(graph); row_declarations::Table cross;
      cross.declare({0,0},rows(parent,128));
      projection=row_declarations::projected_channels(cross,flow,*flow.read(1,0));
      assert(projection && projection->first==127 && projection->channels==2);
      // A valid logical read is not proof that one producer tile can export it.
    }
  }
  assert(b->first==3 && b->parent.view.sizes[1]==4 && b->read.view.offset==12288);
}

void written_values() {
  auto parent=tensor(223,4), part=parent, mask=parent;
  part.sizes[1]=3; mask.sizes[1]=1; mask.offset=3*4096;
  const auto source=tensor(10,3);
  step_graph::Graph graph(6); graph[0].out={source};
  graph[1].args={argument(parent)}; graph[1].writes={0}; graph[1].out_alias={0};
  graph[2].args={argument(source),argument(part)}; graph[2].writes={1}; graph[2].out_alias={1};
  graph[3].args={argument(parent),argument(mask)};
  graph[4].args={argument(parent)}; graph[4].writes={0};
  graph[5].args={argument(parent)};
  const auto flow=step_graph::trace(graph);
  row_declarations::Table table;
  auto returned=rows(part,64); returned.value.producer=2;
  table.declare({2,0},returned);
  const auto& full=*flow.read(3,0);
  assert(!row_declarations::primary_rows(table,flow,full));
  assert(!row_declarations::written_rows(table,flow,full));
  assert(!row_declarations::projected_channels(table,flow,full));
  auto snapshot=rows(parent,64); snapshot.value.producer=2;
  table.declare_written(flow,2,snapshot);
  const auto* written=row_declarations::written_rows(table,flow,full);
  assert(written && written->view.sizes[1]==4 && written->value.producer==2);
  // The returned slice and the whole written value remain distinct roles.
  assert(!row_declarations::primary_rows(table,flow,full));
  assert(table.read({2,0},part) && !table.read({2,0},parent));
  const auto projected=row_declarations::projected_channels(table,flow,*flow.read(3,1));
  assert(projected && projected->first==3 && projected->channels==1);
  const auto& reference=std::get<row_declarations::Written>(projected->source);
  assert(reference.node==2 && reference.sid==223);
  assert(!row_declarations::written_rows(table,flow,*flow.read(3,1))); // not a whole-view read
  assert(!row_declarations::written_rows(table,flow,*flow.read(5,0))); // a later mutation owns this version
  auto bad=full; bad.view.sid=999;
  assert(!row_declarations::writer_rows(table,flow,bad));
  bad=full; bad.view.strides[0]--;
  assert(!row_declarations::written_rows(table,flow,bad));
  assert(!row_declarations::projected_channels(table,flow,bad));
  bad=full; bad.producer=99;
  assert(!row_declarations::writer_rows(table,flow,bad));
  auto rejects=[](auto fn) { bool caught=false; try { fn(); } catch(const std::invalid_argument&) { caught=true; } assert(caught); };
  auto invalid=snapshot; invalid.value.producer=0;
  rejects([&] { table.declare_written(flow,2,invalid); });
  invalid=snapshot; invalid.view.sid=999;
  rejects([&] { table.declare_written(flow,2,invalid); });
  invalid=rows(source,64);
  rejects([&] { table.declare_written(flow,0,invalid); }); // fresh output is not a mutation snapshot
  rejects([&] { table.declare_written(flow,99,snapshot); });
  // Rejected declarations do not spoil the valid one.
  assert(row_declarations::written_rows(table,flow,full));
  table.declare_written(flow,2,snapshot);
  assert(!row_declarations::written_rows(table,flow,full));
  assert(!row_declarations::projected_channels(table,flow,*flow.read(3,1)));
  assert(!row_declarations::projected_channels(table,flow,*flow.read(2,1))); // no pre-write value from the future
  auto whole_graph=graph; whole_graph[2].args[1]=argument(parent);
  const auto whole_flow=step_graph::trace(whole_graph);
  row_declarations::Table conflict; conflict.declare({2,0},snapshot);
  conflict.declare_written(whole_flow,2,snapshot); conflict.declare_written(whole_flow,2,snapshot);
  assert(row_declarations::primary_rows(conflict,whole_flow,*whole_flow.read(3,0)));
  assert(!row_declarations::writer_rows(conflict,whole_flow,*whole_flow.read(3,0)));
  assert(!row_declarations::projected_channels(conflict,whole_flow,*whole_flow.read(3,0)));
}

void packets() {
  using namespace unary_parameters;
  namespace wire=unary_export_packet;
  const wire::TileShape wide{128,2048,0,1,1}, narrow{64,4096,2048,1,1};
  std::array<uint32_t,wire::object_words> object; object.fill(0x5a5a5a5a);
  for (size_t half=0;half<2;++half) {
    auto* h=object.data()+half*wire::half_words+wire::header_word;
    const uint32_t geometry[]={7,35,70,0x3f800000,half==0?64U:32U,0,0,0};
    std::copy(std::begin(geometry),std::end(geometry),h);
  }
  const auto before=object;
  const std::vector<Export> exports{{Copy{},0,96},{Tanh{},61,35},{Sigmoid{},95,1},
      {Clamp{Upper{0x7f800000}},0,96}};
  write(object.data(),object.size(),wide,7,exports);
  for (size_t i=0;i<object.size();++i) {
    const bool record=i>=wire::records_word && i<wire::records_word+exports.size()*wire::record_words;
    const size_t local=i%wire::half_words;
    const bool owned=i<2*wire::half_words && local>=wire::header_word+7 && local<=wire::header_word+14;
    if (!record && !owned) assert(object[i]==before[i]);
  }
  const auto raw=wire::read(object.data(),0), tanh=wire::read(object.data(),1), sigmoid=wire::read(object.data(),2);
  assert(raw.mode==wire::Mode::Copy && raw.channels==96);
  assert(tanh.mode==wire::Mode::Tanh && tanh.first==61 && tanh.channels==35);
  assert(sigmoid.mode==wire::Mode::Sigmoid && sigmoid.first==95 && sigmoid.channels==1);
  assert(wire::read(object.data(),3).present==2 && wire::read(object.data(),3).upper==0x7f800000);
  for (size_t half=0;half<2;++half) {
    assert(object[half*wire::half_words+wire::header_word+7]==wire::tag);
    assert(object[half*wire::half_words+wire::header_word+8]==exports.size());
    assert(object[half*wire::half_words+wire::saved_word]==0);  // forward exports read no saved window
  }
  const auto layout=wire::shape(object.data());
  assert(layout.columns==128 && layout.group_rows==2048 && layout.half_rows==0 &&
         layout.core_scale==1 && layout.tiles_per_group==1);
  auto rejects=[&](auto fn) { const auto saved=object; bool caught=false;
    try { fn(); } catch(const std::invalid_argument&) { caught=true; }
    assert(caught && object==saved);
  };
  rejects([&] { write(object.data(),object.size(),wide,3,exports); });
  rejects([&] { write(object.data(),object.size(),wide,7,{{Tanh{},95,2}}); });
  rejects([&] { write(object.data(),object.size(),wide,7,{{Tanh{},UINT32_MAX,1}}); });
  rejects([&] { write(object.data(),object.size()-1,wide,7,exports); });
  rejects([&] { write(object.data(),object.size(),wide,7,{}); });
  rejects([&] { write(object.data(),object.size(),wide,7,std::vector<Export>(wire::max_records+1,{Copy{},0,1})); });
  rejects([&] { write(object.data(),object.size(),narrow,7,exports); });
  rejects([&] { write(object.data(),object.size(),wide,8,exports); });
  for (const auto shape : {wire::TileShape{128,2048,64,1,1}, wire::TileShape{64,4096,0,2,1},
                           wire::TileShape{64,4096,64,0,1}, wire::TileShape{64,4096,64,2,0},
                           wire::TileShape{64,4095,64,2,1}})
    rejects([&] { write(object.data(),object.size(),shape,7,{{Copy{},0,64}}); });
  const wire::TileShape sum{64,4096,64,2,2};
  write(object.data(),object.size(),sum,7,{{Copy{},0,64},{Tanh{},3,61}});
  const auto sum_layout=wire::shape(object.data());
  assert(sum_layout.columns==64 && sum_layout.group_rows==4096 && sum_layout.half_rows==64 &&
         sum_layout.core_scale==2 && sum_layout.tiles_per_group==2);
  auto record=encode({Clamp{Lower{0x7fc12345}},0,1},64,4);
  assert(record.present==1 && record.lower==0x7fc12345);
  record=encode({Clamp{Between{0xff800000,0x7f800000}},0,1},64,4);
  assert(record.present==3);
  // Backwards: the mask's high bits, and every half asks for the saved window.
  write(object.data(),object.size(),wide,63,{{TanhBackward{},0,96},{ClampBackward{Between{0xbf800000,0x3f800000},1},0,96}});
  assert(wire::read(object.data(),0).mode==wire::Mode::TanhBackward);
  record=encode({ClampBackward{Lower{0x3f800000},2},0,1},64,32);
  assert(record.mode==wire::Mode::ClampBackward && record.present==(1|(2<<2)) && record.lower==0x3f800000);
  for (size_t half=0;half<2;++half) assert(object[half*wire::half_words+wire::saved_word]==1);
  rejects([&] { write(object.data(),object.size(),wide,7,{{SigmoidBackward{},0,96}}); });
  rejects([&] { write(object.data(),object.size(),wide,63,{{ClampBackward{Lower{0},4},0,96}}); });
  // Two saved inputs cannot share the single-window backward interpretation.
  rejects([&] { write(object.data(),object.size(),wide,2047,{{LogSigmoidBackward{},0,96}}); });
  rejects([&] { write(object.data(),object.size(),wide,2064,{{LogSigmoidBackward{},0,96},{SigmoidBackward{},0,96}}); });
  const auto prefix_before=object;
  write(object.data(),object.size(),wide,2048,{{Copy{},0,96},{LogSigmoidBackward{},0,96}});
  assert(wire::read(object.data(),1).mode==wire::Mode::LogSigmoidBackward);
  for(size_t half=0;half<2;++half)assert(object[half*wire::half_words+wire::saved_word]==2);
  for(size_t word=0;word<wire::records_word;++word)assert(object[word]==prefix_before[word]);
  // abs and sgn: bits 6 and 7, needed in the compiled set.
  assert(encode({Abs{},0,1},64,64).mode==wire::Mode::Abs && encode({Sgn{},0,1},64,128).mode==wire::Mode::Sgn);
  rejects([&] { encode({Sgn{},0,1},64,127); });
  rejects([&] { encode({Abs{},0,1},64,256); });
  assert(encode({ChannelSum{},3,61},64,256).mode==wire::Mode::ChannelSum);
  rejects([&] { encode({ChannelSum{},0,3},64,255); });
  write(object.data(),object.size(),wide,256,{{ChannelSum{},0,96}});
  assert(wire::read(object.data(),0).channels==96);
  for (size_t half=0;half<2;++half) assert(object[half*wire::half_words+wire::saved_word]==0);
  // They come after the backward modes but read no saved window: a saved
  // flag without its window stalls the core (an NPU timeout).
  write(object.data(),object.size(),wide,255,{{Abs{},0,96},{Sgn{},0,96}});
  for (size_t half=0;half<2;++half) assert(object[half*wire::half_words+wire::saved_word]==0);
  // Both log-sigmoid forward outputs use the same fragment, but neither
  // reads a saved window. Confusing the buffer with backward stalls DMA.
  rejects([&] { encode({LogSigmoid{},0,1},64,511); });
  rejects([&] { encode({LogSigmoidBuffer{},0,1},64,511); });
  write(object.data(),object.size(),wide,512,{{LogSigmoid{},61,35},{LogSigmoidBuffer{},61,35}});
  assert(wire::read(object.data(),0).mode==wire::Mode::LogSigmoid);
  assert(wire::read(object.data(),1).mode==wire::Mode::LogSigmoidBuffer);
  assert(wire::read(object.data(),1).first==61 && wire::read(object.data(),1).channels==35);
  for (size_t half=0;half<2;++half) assert(object[half*wire::half_words+wire::saved_word]==0);
  write(object.data(),object.size(),wide,1024,{{ChannelPlace{67},61,35},{ChannelZero{},0,96},{Copy{},61,35}});
  assert(wire::read(object.data(),0).mode==wire::Mode::ChannelPlace && wire::read(object.data(),0).lower==67);
  assert(wire::read(object.data(),0).first==61 && wire::read(object.data(),0).channels==35);
  assert(wire::read(object.data(),1).mode==wire::Mode::ChannelZero);
  assert(wire::read(object.data(),2).mode==wire::Mode::Copy && wire::read(object.data(),2).lower==0);
  for (size_t half=0;half<2;++half) assert(object[half*wire::half_words+wire::saved_word]==0);
  rejects([&] { write(object.data(),object.size(),wide,1023,{{ChannelPlace{3},0,1}}); });
  rejects([&] { write(object.data(),object.size(),wide,1023,{{ChannelZero{},0,96}}); });
  rejects([&] { write(object.data(),object.size(),wide,1024,{{ChannelPlace{UINT32_MAX},0,1}}); });
  rejects([&] { write(object.data(),object.size(),wide,1024,{{ChannelPlace{127},0,2}}); });
  rejects([&] { write(object.data(),object.size(),narrow,1024,{{ChannelPlace{63},0,2}}); });
  rejects([&] { write(object.data(),object.size(),wide,2048,{{ChannelZero{},0,96}}); });
  // Exact scalar bits, not fp32 bounds or an arithmetic multiply by one.
  for (unsigned bits=0;bits<65536;++bits) {
    write(object.data(),object.size(),wide,1024,{{ConstantFill{uint16_t(bits)},0,3}});
    const auto filled=wire::read(object.data(),0);
    assert(filled.mode==wire::Mode::ConstantFill && filled.lower==bits && filled.first==0 &&
           filled.channels==3 && !filled.upper && !filled.present);
  }
  for (size_t half=0;half<2;++half) assert(object[half*wire::half_words+wire::saved_word]==0);
  rejects([&] { write(object.data(),object.size(),wide,1023,{{ConstantFill{0x8000},0,3}}); });
  rejects([&] { write(object.data(),object.size(),wide,1024,{{ConstantFill{1},1,3}}); });
  object[wire::header_word]=0;
  rejects([&] { write(object.data(),object.size(),wide,7,exports); });
}
extern "C" int unary_export_relocate(uint32_t*,size_t,uint64_t,uint64_t,uint64_t,uint64_t,const uint64_t*,size_t);
void relocation() {
  std::vector<uint32_t> words(4+4*12);
  for (size_t p=4;p<words.size();p+=12) { words[p]=0x81; words[p+1]=48; }
  words[4+12+8]=1; words[4+24+8]=2; words[4+36+8]=2;
  const uint64_t destinations[]={0x400000,0x500000};
  const auto before=words;
  // Enough patches is not enough: a wrapped descriptor can alias region zero.
  assert(unary_export_relocate(words.data(),words.size(),0x100000,0x200000,0x300000,0,destinations,2)==-1);
  assert(words==before);
  words[4+36+10]=uint32_t(instruction_binding::kRegion);
  assert(unary_export_relocate(words.data(),words.size(),0x100000,0x200000,0x300000,0,destinations,2)==4);
  assert(words[4+24+10]==0x300000 && words[4+36+10]==0x400000);
}
int main() { projections(); written_values(); packets(); relocation(); std::cout<<"UNARY EXPORT PACKETS AND PROJECTIONS OK\n"; }
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, exe = Path(folder) / "exports.cpp", Path(folder) / "exports"
            cpp.write_text(source)
            subprocess.run([compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                            "-fno-omit-frame-pointer", "-fno-pie", "-no-pie",
                            "-I", str(ROOT / "xdna_train/_native"), str(cpp),
                            str(ROOT / "tests/unary_exports_host.cc"), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
