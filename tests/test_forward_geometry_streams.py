"""Geometry-complete forward descriptors need no prepared sources or buffers."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ForwardGeometryStreamsTest(unittest.TestCase):
    def test_actual_coefficient_and_prerequisite_declarations(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()
        def section(start, stop):
            at = native.index(start)
            return native[at:native.index(stop, at)]
        descriptor = section("struct WindowStream {", "\nvoid add_stream(")
        widths = section("  static bool narrow(", "  // Groups of a conv stream")
        coefficient = section("  void declare_coefficient_layouts()", "  bool prepare_metadata()")
        prerequisites = section("  void prerequisite_streams()", "  bool load_programs()")
        source = r'''
#include "coefficient_layout.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#define TORCH_CHECK(ok, ...) do{if(!(ok))throw std::runtime_error("missing coefficient destination");}while(false)
''' + descriptor + r'''
struct Grid {
''' + widths + r'''
};
struct Entry {std::string key;WindowStream descriptor;};
void add_stream(std::vector<Entry>& list,const WindowStream& s){list.push_back({s.key(),s});}
struct Tensor {std::array<int64_t,4> shape;int64_t size(size_t i)const{return shape.at(i);}};
struct Node {Tensor input;};
const Tensor* tensor_arg(const Node& n,size_t index){assert(index==0);return &n.input;}
struct Exec;
struct Handler {coefficient_layout::Plan(Exec::*coefficient_destination)(size_t,int64_t,int64_t,int64_t)=nullptr;};
struct Exec {
  struct SplitRows {};
  struct CoefficientWindow {coefficient_layout::Plan layout;WindowStream descriptor;};
  struct CoefTarget {int stage=-1;int slot=0;};
  struct Stage {const Handler* handler=nullptr;};
  size_t n_st=5;
  std::vector<Stage> S{5};
  std::vector<Node> nodes=std::vector<Node>(5,Node{{{2,128,16,16}}});
  std::vector<int64_t> cin{128,128,128,256,128};
  std::vector<bool> s2{true,true,true,false,false},pool{false,false,false,true,true},mx{false,false,false,false,true};
  std::vector<std::variant<std::monostate,SplitRows>> auxiliary=std::vector<std::variant<std::monostate,SplitRows>>(5);
  std::vector<int> pidx=std::vector<int>(5,-1);
  std::vector<Entry> pstream;
  std::vector<CoefTarget> coef{5};
  std::vector<std::optional<CoefficientWindow>> coefficient_plans{5};
  const Node& node(size_t k)const{return nodes.at(k);}
  coefficient_layout::Plan matrix(size_t,int64_t blocks,int64_t chunks,int64_t){return coefficient_layout::matrix(blocks,chunks,2,10);}
  coefficient_layout::Plan identity(size_t,int64_t blocks,int64_t,int64_t slot){return coefficient_layout::identity(blocks,slot);}
''' + coefficient + prerequisites + r'''
};
int main(){
  Exec e;e.auxiliary[2]=Exec::SplitRows{};e.nodes[3].input.shape={1,256,32,32};
  e.prerequisite_streams();
  assert(e.pstream.size()==2 && e.pidx==std::vector<int>({0,0,-1,1,-1}));
  const auto& phase=e.pstream[0].descriptor;const auto& pool=e.pstream[1].descriptor;
  assert(phase.phase==16 && phase.groups==2 && phase.wp==18 && phase.chunks==2 && phase.in_cin==128 && phase.out_rs==0);
  assert(pool.pool==32 && pool.groups==1 && pool.wp==34 && pool.chunks==2 && pool.in_cin==128);
  // Multi-block phase output keeps the existing explicit full row stride.
  Exec wide;wide.auxiliary[2]=Exec::SplitRows{};wide.cin[0]=256;wide.nodes[0].input.shape[1]=256;
  wide.prerequisite_streams();
  assert(wide.pstream[0].descriptor.out_rs==1024 && wide.pidx[0]!=wide.pidx[1]);
  Handler matrix{&Exec::matrix},identity{&Exec::identity},missing;
  e.S[1].handler=&matrix;e.S[2].handler=&identity;
  e.coef[0]={1,0};e.coef[1]={2,1};e.cin[1]=256;
  e.declare_coefficient_layouts();
  assert(e.coefficient_plans[0] && e.coefficient_plans[1] && !e.coefficient_plans[2]);
  const auto& a=*e.coefficient_plans[0];const auto& b=*e.coefficient_plans[1];
  assert(a.descriptor.groups==1 && a.descriptor.wp==18 && a.descriptor.coef==2 && a.descriptor.chunks==2);
  assert(a.descriptor.coef_slot==10 && a.layout.object_stride==10 && a.layout.writes.size()==2);
  assert(b.descriptor.coef_slot==b.layout.object_stride && b.layout.writes.size()==2);
  assert(b.layout.writes[0].object_offset==1 && b.layout.writes[1].object_offset==1);
  e.S[1].handler=&missing;bool rejected=false;
  try{e.declare_coefficient_layouts();}catch(const std::runtime_error&){rejected=true;}assert(rejected);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "geometry_streams.cpp", Path(folder) / "geometry_streams"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
