"""Channel writes keep exact pre-write versions, observers and assignment order."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import tempfile
import unittest


def retained_graph_source(path):
    graph = json.loads(path.read_text())
    vector = lambda values: ' '.join(str(int(v)) for v in (len(values), *values))

    def value(item):
        if isinstance(item, dict) and 's' in item:
            return ' '.join(('T', str(item['s']), str(item.get('o', 0)), json.dumps(item['dt']),
                str(int(item.get('x', True))), vector(item['sh']), vector(item['st'])))
        if isinstance(item, list):
            return 'L ' + str(len(item)) + ' ' + ' '.join(value(v) for v in item)
        return 'N'

    records = [str(len(graph))]
    for node in graph:
        records.extend((str(len(node['args'])), *(value(v) for v in node['args']), vector(node['w'])))
        outputs = node.get('out', [])
        records.append(str(len(outputs)))
        for item in outputs:
            if isinstance(item, dict) and 's' in item:
                records.append(value(item))
            elif isinstance(item, dict) and 'alias' in item:
                records.append('A ' + str(int(item['alias'])))
            else:
                records.append('N')
        records.append('Z' if node['op'] == 'aten::zero_.' else 'C' if node['op'] == 'aten::_copy_from.' else 'U')
    # Parse data at runtime. Hundreds of C++ initializer expressions made the
    # sanitizer compiler optimize the graph construction instead of our core.
    lines = [r'''
#include <iomanip>
#include <sstream>
std::vector<int64_t> read_vector(std::istream& input) {
  size_t count; assert(input >> count);
  std::vector<int64_t> result(count);
  for (auto& value : result) assert(input >> value);
  return result;
}
step_graph::Value read_value(std::istream& input, char tag) {
  if (tag == 'N') return {};
  if (tag == 'L') {
    size_t count; assert(input >> count);
    std::vector<step_graph::Value> values;
    for (size_t i = 0; i < count; ++i) { char child; assert(input >> child); values.push_back(read_value(input,child)); }
    return list_value(std::move(values));
  }
  assert(tag == 'T');
  int64_t sid, offset; std::string dtype; bool xdna;
  assert(input >> sid >> offset >> std::quoted(dtype) >> xdna);
  auto sizes = read_vector(input), strides = read_vector(input);
  return tensor_value(sid,std::move(sizes),std::move(strides),offset,std::move(dtype),xdna);
}
void retained_graph() {
''', '  std::istringstream input(R"GRAPH(' + '\n'.join(records) + ')GRAPH");', r'''
  size_t count; assert(input >> count);
  Graph graph(count);
  for (size_t index = 0; index < count; ++index) {
    auto& node = graph[index]; size_t arguments; assert(input >> arguments);
    for (size_t i = 0; i < arguments; ++i) { char tag; assert(input >> tag); node.args.push_back(read_value(input,tag)); }
    for (const auto write : read_vector(input)) node.writes.push_back(int(write));
    size_t outputs; assert(input >> outputs); node.out.resize(outputs); node.out_alias.assign(outputs,-1);
    for (size_t i = 0; i < outputs; ++i) {
      char tag; assert(input >> tag);
      if (tag == 'A') assert(input >> node.out_alias[i]);
      else { auto value = read_value(input,tag); if (value.kind == step_graph::Value::Tensor_) node.out[i] = std::move(value.t); }
    }
    char semantic; assert(input >> semantic);
    if (semantic == 'Z') node.op = "fixture::zero";
    else if (semantic == 'C') node.op = "fixture::copy";
    else assert(semantic == 'U');
  }
  input >> std::ws; assert(input.eof());
''']
    # Locate by operation/dataflow, not the captured model's node numbers.
    lines += ['  const auto flow = trace(graph);', '  size_t found = 0;',
              '  const channel_writes::Catalogue catalogue{{"fixture::zero",Zero{{0,{}}}}, {"fixture::copy",Copy{{0,{}},{1,{}}}}};',
              '  for (const auto& candidate : project(graph,flow,catalogue)) {',
              '      if (const auto* value = std::get_if<channel_writes::Value>(&candidate.description)) {',
              '        if (value->assignments.empty()) continue;',
              '        assert(value->view.sizes == std::vector<int64_t>({64,4,64,64}));',
              '        assert(value->assignments.size() == 1 && value->observers.empty());',
              '        const auto& assignment = value->assignments[0];',
              '        assert((assignment.first == 0 && assignment.channels == 3) ||',
              '               (assignment.first == 3 && assignment.channels == 1));',
              '        assert(assignment.source.producer && *assignment.source.producer < assignment.node);',
              '        const auto init = std::get<Initialization>(initialize_copy(graph,flow,catalogue,assignment.node));',
              '        assert(same_view(init.value.view,value->view) && init.value.zero == value->zero);',
              '        assert(init.value.assignments.size() == 1 && init.value.assignments[0].first == assignment.first);',
              '        ++found;', '      }', '  }',
              '  assert(found == 2);', '  std::cout << "Retained graph: two exact zero-based channel values\\n";', '}']
    return '\n'.join(lines)


class ChannelWritesTest(unittest.TestCase):
    graph = None

    def test_exact_channel_versions_and_mutation_events(self):
        compiler = shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        source = r'''
#include "channel_writes.h"
#include <cassert>
#include <iostream>
using namespace step_graph;
using namespace channel_writes;
step_graph::Value tensor_value(int64_t sid, std::vector<int64_t> sizes, std::vector<int64_t> strides,
                              int64_t offset, std::string dtype, bool xdna) {
  step_graph::Value result;
  result.kind = step_graph::Value::Tensor_;
  result.t = {sid, std::move(sizes), std::move(strides), offset, std::move(dtype), xdna, false};
  return result;
}
step_graph::Value list_value(std::vector<step_graph::Value> values) {
  step_graph::Value result;
  result.kind = step_graph::Value::List;
  result.list = std::move(values);
  return result;
}
step_graph::Value image(int64_t sid, int64_t channels, int64_t offset = 0, int64_t parent = 0) {
  return tensor_value(sid, {2,channels,2,3}, {(parent ? parent : channels)*6,6,3,1}, offset, "BFloat16", true);
}
struct Fixture {
  Graph graph{6};
  std::vector<Operation> operations{6};
  Fixture() {
    graph[0].out = {image(10,3).t};
    graph[1].args = {image(20,4)};
    graph[1].writes = {0}; graph[1].out_alias = {0}; operations[1] = Zero{{0,{}}};
    graph[2].args = {image(10,3),image(20,3,0,4)};
    graph[2].out_alias = {1}; operations[2] = Copy{{0,{}},{1,{}}};
    graph[3].args = {image(20,4)};
    graph[4].args = {image(11,1),image(20,1,18,4)};
    graph[4].out_alias = {1}; operations[4] = Copy{{0,{}},{1,{}}};
    graph[5].args = {image(20,4)};
  }
  Description describe_read() const {
    const auto flow = trace(graph);
    return describe(flow, operations, 5, *flow.read(5,0));
  }
};
void synthetic() {
  Fixture original;
  auto result = original.describe_read();
  const auto& value = std::get<channel_writes::Value>(result);
  assert(value.zero == 1 && value.assignments.size() == 2);
  assert(value.assignments[0].node == 2 && value.assignments[0].first == 0 && value.assignments[0].channels == 3);
  assert(value.assignments[1].node == 4 && value.assignments[1].first == 3 && value.assignments[1].channels == 1);
  assert(value.assignments[0].source.producer == 0 && !value.assignments[1].source.producer);
  assert(value.observers.size() == 1 && value.observers[0].node == 3);
  assert(value.observers[0].read.producer == 2); // the earlier partial value must remain observable
  original.graph.clear(); original.operations.clear();
  assert(value.view.sizes[1] == 4 && value.assignments[0].source.view.sid == 10);

  Fixture overlap;
  overlap.graph[4].args[1] = image(20,1,6,4);
  const auto overwritten = std::get<channel_writes::Value>(overlap.describe_read());
  std::vector<int> lanes(4,0);
  for (const auto& assignment : overwritten.assignments)
    for (int64_t lane = 0; lane < assignment.channels; ++lane)
      lanes[assignment.first + lane] = int(100*assignment.node + lane);
  assert(lanes == std::vector<int>({200,400,202,0})); // never sum overlapping copies

  const auto rejects = [](const Fixture& fixture) { assert(std::holds_alternative<Unsupported>(fixture.describe_read())); };
  Fixture unknown; unknown.operations[1] = Unknown{}; rejects(unknown);
  Fixture partial_zero; partial_zero.graph[1].args[0] = image(20,3); rejects(partial_zero);
  Fixture source_write; source_write.graph[3].args = {image(10,3)}; source_write.graph[3].writes = {0}; rejects(source_write);
  Fixture opaque; opaque.graph[3].writes = {0}; rejects(opaque);
  Fixture extra_write; extra_write.graph[2].args.push_back(image(99,1)); extra_write.graph[2].writes = {2}; rejects(extra_write);
  Fixture bad_source; bad_source.graph[2].args[0] = image(10,2); rejects(bad_source);
  Fixture bad_target; bad_target.graph[2].args[1] = image(20,3); rejects(bad_target);
  Fixture bad_channels; bad_channels.graph[4].args[1] = image(20,1,24,4); rejects(bad_channels);
  Fixture unaligned; unaligned.graph[4].args[1].t.offset = 19; rejects(unaligned);
  Fixture self; self.graph[4].args[0] = image(20,1); rejects(self);
  Fixture wrong_dtype; wrong_dtype.graph[2].args[0].t.dtype = "Float"; rejects(wrong_dtype);
  Fixture wrong_device; wrong_device.graph[2].args[0].t.xdna = false; rejects(wrong_device);
  Fixture noncontiguous; noncontiguous.graph[5].args[0].t.strides[3] = 2; rejects(noncontiguous);
  Fixture overflow; overflow.graph[5].args[0].t.sizes[2] = std::numeric_limits<int64_t>::max(); rejects(overflow);
  Fixture short_semantics; short_semantics.operations.pop_back(); rejects(short_semantics);
  const auto flow = trace(Fixture{}.graph);
  auto wrong = *flow.read(5,0); wrong.producer = 2;
  assert(std::holds_alternative<Unsupported>(describe(flow, Fixture{}.operations, 5, wrong)));
  auto cyclic = flow; cyclic.reads[4][0].producer = 4;
  assert(std::holds_alternative<Unsupported>(describe(cyclic, Fixture{}.operations, 5, *cyclic.read(5,0))));
  assert(std::holds_alternative<Unsupported>(describe(flow, Fixture{}.operations, 99, wrong)));

  Fixture nested;
  nested.graph[4].args = {list_value({image(11,1)}), list_value({image(20,1,18,4)})};
  nested.operations[4] = Copy{{0,{0}},{1,{0}}};
  assert(std::get<channel_writes::Value>(nested.describe_read()).assignments[1].source.argument.elements == std::vector<size_t>{0});
  Fixture shifted;
  for (auto& node : shifted.graph)
    for (auto& argument : node.args)
      if (argument.kind == step_graph::Value::Tensor_ && argument.t.sid == 20) argument.t.offset += 7;
  const auto shifted_value = std::get<channel_writes::Value>(shifted.describe_read());
  assert(shifted_value.view.offset == 7 && shifted_value.assignments[1].first == 3);
  Graph zero(2); zero[0].args = {image(20,4)}; zero[0].out_alias = {0}; zero[1].args = {image(20,4)};
  std::vector<Operation> semantics{Zero{{0,{}}}, Unknown{}};
  const auto zero_flow = trace(zero);
  const auto only_zero = std::get<channel_writes::Value>(describe(zero_flow,semantics,1,*zero_flow.read(1,0)));
  assert(only_zero.zero == 0 && only_zero.assignments.empty());
  assert(!channel_offset(image(20,1).t, Tensor{}));
  auto malformed = image(20,4).t; malformed.strides.clear();
  assert(!channel_offset(image(20,1).t, malformed));

  Fixture declared;
  declared.graph[1].op = "test::zero";
  declared.graph[2].op = declared.graph[4].op = "test::copy";
  const auto declared_flow = trace(declared.graph);
  channel_writes::Catalogue catalogue{{"test::zero",Zero{{0,{}}}}, {"test::copy",Copy{{0,{}},{1,{}}}}};
  const auto projections = project(declared.graph,declared_flow,catalogue);
  assert(projections.size() == 3);
  assert(projections[0].consumer == 3 && std::holds_alternative<channel_writes::Value>(projections[0].description));
  assert(projections[1].consumer == 4 && std::holds_alternative<Unsupported>(projections[1].description));
  assert(projections[2].consumer == 5 && std::get<channel_writes::Value>(projections[2].description).assignments.size() == 2);
  auto short_graph=declared.graph; short_graph.resize(3);
  auto short_flow=trace(short_graph);
  auto init=std::get<Initialization>(initialize_copy(short_graph,short_flow,catalogue,2));
  assert(init.value.zero==1 && init.value.view.sizes[1]==4 && init.value.assignments.size()==1);
  assert(init.value.assignments[0].target.sizes[1]==3 && init.value.assignments[0].source.producer==0);
  assert(same_argument(init.zero.target,{0,{}}) && same_argument(init.copy.target,{1,{}}));
  init=std::get<Initialization>(initialize_copy(declared.graph,declared_flow,catalogue,4));
  assert(init.value.assignments.size()==2 && init.value.assignments.back().node==4);
  assert(init.basis.node==2 && same_argument(init.basis.target.argument,{1,{}}));
  assert(init.basis.target.view.sizes[1]==3 && init.value.observers.size()==1);
  auto replacement=declared.graph;replacement[4].args[1]=image(20,1,6,4);
  init=std::get<Initialization>(initialize_copy(replacement,trace(replacement),catalogue,4));
  assert(init.value.assignments.back().first==1 && init.basis.node==2);
  auto opaque_basis=declared.graph;opaque_basis[2].op="test::unknown_writer";
  assert(std::holds_alternative<Unsupported>(initialize_copy(opaque_basis,trace(opaque_basis),catalogue,4)));
  assert(std::holds_alternative<Unsupported>(initialize_copy(short_graph,short_flow,catalogue,99)));
  auto wrong_trace=short_flow; wrong_trace.reads.pop_back();
  assert(std::holds_alternative<Unsupported>(initialize_copy(short_graph,wrong_trace,catalogue,2)));
  auto observed=short_graph; observed.push_back(observed[2]);
  observed[2]=Node{}; observed[2].args={image(20,4)};
  auto observed_flow=trace(observed);
  init=std::get<Initialization>(initialize_copy(observed,observed_flow,catalogue,3));
  assert(init.value.observers.size()==1 && init.value.observers[0].node==2);
  auto changed=short_graph; changed.push_back(Node{});
  changed[3].args={image(10,3)}; changed[3].writes={0};
  init=std::get<Initialization>(initialize_copy(changed,trace(changed),catalogue,2));
  assert(init.value.assignments[0].source.producer==0); // snapshot input version, not later source bytes
  auto late=short_graph; std::swap(late[0],late[1]);
  init=std::get<Initialization>(initialize_copy(late,trace(late),catalogue,2));
  assert(init.value.zero==0 && init.value.assignments[0].source.producer==1);
  // A valid copy event does not prove its source was ready at the zero event.
  auto nested_copy=short_graph;
  nested_copy[1].args[0]=list_value({image(20,4)});
  nested_copy[2].args[1]=list_value({image(20,3,0,4)});
  auto nested_rules=catalogue;
  nested_rules["test::zero"]=Zero{{0,{0}}}; nested_rules["test::copy"]=Copy{{0,{}},{1,{0}}};
  init=std::get<Initialization>(initialize_copy(nested_copy,trace(nested_copy),nested_rules,2));
  assert(init.zero.target.elements==std::vector<size_t>{0} && init.copy.target.elements==std::vector<size_t>{0});
  catalogue.erase("test::zero");
  for (const auto& candidate : project(declared.graph,declared_flow,catalogue))
    assert(std::holds_alternative<Unsupported>(candidate.description));
  auto incomplete = declared_flow; incomplete.reads.pop_back();
  bool rejected = false;
  try { project(declared.graph,incomplete,catalogue); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  std::cout << "Channel write versions, observers, order and rejection contracts pass\n";
}
'''
        if self.graph is not None:
            source += retained_graph_source(self.graph)
        source += '\nint main() { synthetic();' + (' retained_graph();' if self.graph is not None else '') + ' }\n'
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'writes.cc', Path(folder) / 'writes'
            cpp.write_text(source)
            build = subprocess.run([compiler, '-std=c++17', '-O0', '-g0', '-fsanitize=address,undefined',
                '-fno-omit-frame-pointer', '-no-pie', '-I' + str(root / 'xdna_train/_native'),
                str(cpp), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            print(run.stdout, end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--graph', type=Path)
    args, remaining = parser.parse_known_args()
    ChannelWritesTest.graph = args.graph
    unittest.main(argv=[__file__, *remaining])
