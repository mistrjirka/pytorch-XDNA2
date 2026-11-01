"""Pure graph provenance keeps tensor views and writes separate from storage identity."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StepGraphTest(unittest.TestCase):
    def test_views_list_paths_and_writer_versions_without_runtime(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "step_graph.h"
#include <cassert>
using namespace step_graph;
Value tensor(int64_t storage, int64_t channels, int64_t offset = 0) {
  Value value;
  value.kind = Value::Tensor_;
  value.t.sid = storage;
  value.t.sizes = {2, channels, 8, 8};
  value.t.strides = {channels * 64, 64, 8, 1};
  value.t.offset = offset;
  value.t.dtype = "BFloat16";
  return value;
}
Value list(std::vector<Value> values) {
  Value value;
  value.kind = Value::List;
  value.list = std::move(values);
  return value;
}
int main() {
  Graph graph(4);
  auto large = tensor(10, 256), prefix = tensor(10, 128), slice = tensor(10, 64, 128);
  assert(contiguous(large.t));
  auto malformed = large.t;
  malformed.strides.pop_back();
  assert(!contiguous(malformed));
  malformed.sizes = {std::numeric_limits<int64_t>::max(), 2};
  malformed.strides = {2, 1};
  assert(!contiguous(malformed));
  large.t.pending = true;
  graph[0].args = {large, prefix};
  graph[0].out.resize(3);
  graph[0].out[2] = tensor(20, 128).t;
  graph[1].args = {tensor(20, 128), list({large, prefix, list({slice})})};
  graph[1].writes = {1, -1, 99};
  graph[1].out_alias = {-1, 1};
  graph[2].args = {slice, tensor(20, 128)};
  graph[2].out = {tensor(20, 128).t};
  graph[3].args = {tensor(20, 128)};
  auto flow = trace(graph);
  assert(flow.reads.size() == 4 && flow.writes.size() == 4);
  const auto* a = flow.read(0, 0);
  const auto* b = flow.read(0, 1);
  assert(a && b && a->view.sid == b->view.sid);
  assert(a->view.offset == b->view.offset && a->view.sizes[1] == 256 && b->view.sizes[1] == 128);
  assert(a->view.pending && !b->view.pending && !a->producer && a->writer() == -1);
  assert(!flow.read(1, 1) && !flow.read(9, 0) && !flow.read(1, 1, {9}));
  assert(flow.read(1, 1, {0})->view.sizes[1] == 256);
  assert(flow.read(1, 1, {1})->view.sizes[1] == 128);
  assert(flow.read(1, 1, {2, 0})->view.offset == 128);
  assert(flow.read(1, 0)->writer() == 0);
  assert(flow.read(2, 0)->writer() == 1 && flow.read(2, 0)->view.offset == 128);
  assert(flow.read(2, 1)->writer() == 0);  // before this node reuses that storage as an output
  assert(flow.read(3, 0)->writer() == 2);
  assert(flow.fresh.at(20) == std::make_pair(2, 0));
  assert(std::get<Output>(flow.writes[0][0].origin).index == 2);
  assert(flow.writes[1].size() == 6);  // three written leaves and three output aliases
  const auto& ordinary = std::get<Argument>(flow.writes[1][2].origin);
  assert(ordinary.index == 1 && ordinary.elements == std::vector<size_t>({2, 0}));
  const auto& alias = std::get<AliasedOutput>(flow.writes[1][3].origin);
  assert(alias.index == 1 && alias.argument.index == 1 && alias.argument.elements == std::vector<size_t>({0}));
  const auto written = flow.written_arguments(1);
  assert(written.size() == 3);  // alias returns do not duplicate the same argument paths
  assert(written[0].index == 1 && written[0].elements == std::vector<size_t>{0});
  assert(written[1].index == 1 && written[1].elements == std::vector<size_t>{1});
  assert(written[2].index == 1 && written[2].elements == std::vector<size_t>({2,0}));
  assert(flow.written_arguments(0).empty() && flow.written_arguments(3).empty());
  bool rejected = false;
  try { flow.written_arguments(4); } catch (const std::out_of_range&) { rejected = true; }
  assert(rejected);
  Graph aliases(1);
  aliases[0].args = {large, prefix};
  aliases[0].out_alias = {0,1};
  const auto alias_writes = trace(aliases).written_arguments(0);
  assert(alias_writes.size() == 2 && alias_writes[0].index == 0 && alias_writes[1].index == 1);
  // A retained read owns metadata, not a pointer into the temporary graph.
  graph[0].args[0].t.sizes[1] = 7;
  graph[1].args[1].list[0].t.strides[0] = 7;
  assert(flow.read(0, 0)->view.sizes[1] == 256 && flow.read(1, 1, {0})->view.strides[0] == 16384);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "graph.cpp", Path(folder) / "graph"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
