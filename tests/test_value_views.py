"""Logical composite projection uses catalogue rules and exact graph reads."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ValueViewsTest(unittest.TestCase):
    def test_concat_resize_order_boundaries_and_rejected_views(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "value_views.h"
#include <cassert>
using namespace step_graph;
Value tensor(int64_t sid, int64_t c, int64_t h) {
  Value value;
  value.kind = Value::Tensor_;
  value.t.sid = sid;
  value.t.sizes = {2, c, h, h};
  value.t.strides = {c * h * h, h * h, h, 1};
  value.t.dtype = "BFloat16";
  return value;
}
Value scalar(double number) { Value value; value.kind = Value::Scalar; value.num = number; return value; }
Value list(std::vector<Value> values) { Value value; value.kind = Value::List; value.list = std::move(values); return value; }
Value size(int64_t h) { Value value; value.kind = Value::Ints; value.ints = {h, h}; return value; }
Graph graph() {
  Graph result(5);
  result[0].out = {tensor(0, 64, 4).t};
  result[1].out = {tensor(1, 128, 4).t};
  result[2].op = "view::join";
  result[2].args = {list({tensor(0, 64, 4), tensor(1, 128, 4)}), scalar(1)};
  result[2].out = {tensor(2, 192, 4).t};
  result[3].op = "view::up";
  result[3].args = {tensor(2, 192, 4), size(8), {}, {}};
  result[3].out = {tensor(3, 192, 8).t};
  result[4].args = {tensor(3, 192, 8)};
  return result;
}
int main() {
  value_views::Catalogue catalogue;
  catalogue.emplace("view::join", value_views::Concat{0, 1});
  catalogue.emplace("view::up", value_views::Nearest2x{0, 1, {2, 3}});
  auto nodes = graph();
  const auto flow = trace(nodes);
  const std::unordered_set<size_t> known{0, 1};
  auto projected = value_views::project(nodes, flow, {4, {0, {}}}, catalogue, known);
  const auto& parts = std::get<value_views::Parts>(projected.value);
  assert(parts.fixed() && parts.inputs.size() == 2 && parts.producer == 3);
  const auto& declared_source = std::get<value_views::StageValue>(parts.inputs[0].source);
  assert(declared_source.producer == 0 && declared_source.view.sizes[1] == 64);
  assert(declared_source.view.offset == 0 && declared_source.view.dtype == "BFloat16");
  assert(parts.inputs[0].channels == 64 && parts.inputs[1].channels == 128);
  assert(parts.inputs[0].up == 2 && parts.inputs[1].up == 2);
  assert(value_views::source_read(parts.inputs[0].source).node == 2);
  assert(value_views::source_read(parts.inputs[1].source).argument.elements == std::vector<size_t>{1});
  auto boundary = value_views::project(nodes, flow, {4, {0, {}}}, catalogue, {});
  assert(!std::get<value_views::Parts>(boundary.value).fixed());
  assert(std::holds_alternative<value_views::BoundaryValue>(std::get<value_views::Parts>(boundary.value).inputs[0].source));
  int snapshots = 0;
  auto no_snapshot = [&](const value_views::Read&, int64_t) -> std::optional<value_views::GeometryParts> {
    ++snapshots;
    return std::nullopt;
  };
  auto stage_geometry = value_views::resolve_parts(parts, no_snapshot);
  assert(stage_geometry && stage_geometry->size() == 2 && snapshots == 0);
  assert(!value_views::resolve_parts(std::get<value_views::Parts>(boundary.value), no_snapshot));
  assert(snapshots == 0);  // Opaque producers in this graph are not ready boundary inputs.
  value_views::Parts ready;
  ready.inputs.push_back({value_views::BoundaryValue{{4, {0, {}}}, std::nullopt}, 192, 2});
  auto resolved = value_views::resolve_parts(ready, [&](const value_views::Read& read, int64_t channels)
      -> std::optional<value_views::GeometryParts> {
    assert(read.node == 4 && read.argument.index == 0 && channels == 192);
    ++snapshots;
    return value_views::GeometryParts{{64, 1}, {128, 2}};
  });
  assert(resolved && resolved->size() == 2 && snapshots == 1);
  assert((*resolved)[0].channels == 64 && (*resolved)[0].up == 2 && (*resolved)[1].up == 4);
  assert(!value_views::resolve_parts(ready, no_snapshot));
  assert(!value_views::resolve_parts(ready, [](const value_views::Read&, int64_t)
      -> std::optional<value_views::GeometryParts> { return value_views::GeometryParts{{64, 1}}; }));
  ready.inputs[0].up = std::numeric_limits<int64_t>::max();
  assert(!value_views::resolve_parts(ready, [](const value_views::Read&, int64_t)
      -> std::optional<value_views::GeometryParts> { return value_views::GeometryParts{{192, 2}}; }));
  auto direct = value_views::project(nodes, flow, {4, {0, {}}}, catalogue, {3});
  assert(std::holds_alternative<value_views::Direct>(direct.value));

  // Another same-shaped result is not the stage's primary row output.
  nodes[0].out.push_back(tensor(10, 64, 4).t);
  nodes[2].args[0].list[0] = tensor(10, 64, 4);
  auto secondary = value_views::project(nodes, trace(nodes), {4, {0, {}}}, catalogue, known);
  assert(!std::get<value_views::Parts>(secondary.value).fixed());
  assert(std::holds_alternative<value_views::BoundaryValue>(std::get<value_views::Parts>(secondary.value).inputs[0].source));
  nodes = graph();
  nodes[2].args[1] = scalar(-3);
  assert(std::holds_alternative<value_views::Parts>(value_views::project(nodes, trace(nodes), {4, {0, {}}}, catalogue, known).value));
  nodes[2].args[1] = scalar(0);
  assert(std::holds_alternative<value_views::Unsupported>(value_views::project(nodes, trace(nodes), {4, {0, {}}}, catalogue, known).value));
  nodes = graph(); nodes[3].args[2] = scalar(1.5);
  assert(std::holds_alternative<value_views::Unsupported>(value_views::project(nodes, trace(nodes), {4, {0, {}}}, catalogue, known).value));
  nodes = graph(); nodes[4].args[0].t.offset = 1;
  assert(std::holds_alternative<value_views::Unsupported>(value_views::project(nodes, trace(nodes), {4, {0, {}}}, catalogue, known).value));
  nodes = graph(); nodes[2].args[0].list[0].t.strides[0] = 1;
  assert(std::holds_alternative<value_views::Unsupported>(value_views::project(nodes, trace(nodes), {4, {0, {}}}, catalogue, known).value));

  // A new compatible op name uses the same data rule, not another matcher.
  nodes = graph(); nodes[2].op = "another::join";
  catalogue.emplace("another::join", value_views::Concat{0, 1});
  assert(std::get<value_views::Parts>(value_views::project(nodes, trace(nodes), {4, {0, {}}}, catalogue, known).value).inputs.size() == 2);

  // Upsample before cat has the same part factors as cat before upsample.
  nodes.resize(6);
  nodes[2].op = "view::up"; nodes[2].args = {tensor(0, 64, 4), size(8), {}, {}}; nodes[2].out = {tensor(2, 64, 8).t};
  nodes[3].args = {tensor(1, 128, 4), size(8), {}, {}}; nodes[3].out = {tensor(3, 128, 8).t};
  nodes[4].op = "view::join"; nodes[4].args = {list({tensor(2, 64, 8), tensor(3, 128, 8)}), scalar(1)};
  nodes[4].out = {tensor(4, 192, 8).t}; nodes[5].args = {tensor(4, 192, 8)};
  auto reversed = value_views::project(nodes, trace(nodes), {5, {0, {}}}, catalogue, known);
  assert(std::get<value_views::Parts>(reversed.value).inputs[0].up == 2);
  assert(std::get<value_views::Parts>(reversed.value).inputs[1].up == 2);

  // Nested resize retains factor 4. A consumer may still lack that mode.
  nodes = graph(); nodes[4].op = "view::up"; nodes[4].args = {tensor(3, 192, 8), size(16), {}, {}};
  nodes[4].out = {tensor(4, 192, 16).t}; nodes.push_back(Node{}); nodes[5].args = {tensor(4, 192, 16)};
  auto nested = value_views::project(nodes, trace(nodes), {5, {0, {}}}, catalogue, known);
  assert(std::get<value_views::Parts>(nested.value).inputs[0].up == 4);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "views.cpp", Path(folder) / "views"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
