#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace step_graph {
// native_batch_norm mutates these inputs although its schema does not mark
// them writable. They are also read, before the mutation.
inline bool batch_norm_running_write(const std::string& name, size_t argument) {
  return name == "aten::native_batch_norm" && (argument == 3 || argument == 4);
}
// Owner-free description copied only from an actual stamped completed field.
// It describes storage coordinates, never a root inferred from an alias.
struct FieldRoot {
  int64_t values; size_t field; int64_t cin=0,cout=0;
  // Persisted Dense order. Separate from the native 3x3 cin/cout ABI.
  int64_t dense_k=0,dense_o=0,dense_c=0,dense_pixels=0;
};
struct Tensor {
  int64_t sid = -1;
  std::vector<int64_t> sizes, strides;
  int64_t offset = 0;
  std::string dtype;
  bool xdna = true;
  bool pending = false;  // a deferred output not made yet (backend graphs only)
  std::optional<FieldRoot> field_root;
  std::vector<int64_t> row_root_shape; // actual ready row owner's full shape, not view-derived
  std::vector<int64_t> pool_stripe_signature; // non-owning geometry of the stamped index producer
  bool ready_relu_mask = false; // versioned plain ReLU over whole ready rows, for threshold only
  // k, o, fold channels, fold pixels of a current Dense P pack cached on a
  // compact weight: an earlier dense consumer's physical order demand.
  std::vector<int64_t> dense_weight_order;
  std::optional<bool> dense_forward_bias; // observed majority for this P version
};
struct Value {
  enum Kind { None, Tensor_, Scalar, Bool, Ints, Bools, List } kind = None;
  Tensor t;
  double num = 0;
  bool b = false;
  std::vector<int64_t> ints;
  std::vector<bool> bools;
  std::vector<Value> list;
  // Preserve the integer before forming the compatibility numeric field.
  std::optional<int64_t> scalar_int;
  static Value integer(int64_t n) {
    Value v;
    v.kind=Scalar;
    v.scalar_int=n;
    v.num=double(n);
    return v;
  }
};
struct Node {
  std::string op;  // "aten::add.Tensor": schema name "." overload
  int64_t seq = 0;
  std::vector<Value> args;
  std::vector<int> writes;          // written arguments, including known hidden writes
  std::vector<std::optional<Tensor>> out;  // fresh outputs (sid, meta)
  std::vector<int> out_alias;       // per output: the argument it aliases, or -1
};
using Graph = std::vector<Node>;

inline bool contiguous(const Tensor& tensor) {
  if (tensor.strides.size() != tensor.sizes.size()) return false;
  int64_t stride = 1;
  for (size_t d = tensor.sizes.size(); d-- > 0;) {
    const int64_t size = tensor.sizes[d];
    if (size < 0 || (size != 1 && tensor.strides[d] != stride)) return false;
    if (size && stride > std::numeric_limits<int64_t>::max() / size) return false;
    stride *= size;
  }
  return true;
}

struct Argument {
  size_t index;
  std::vector<size_t> elements;
};
struct Output { size_t index; };
struct AliasedOutput { size_t index; Argument argument; };
using WriteOrigin = std::variant<Argument, Output, AliasedOutput>;
struct Read {
  Tensor view;
  Argument argument;
  std::optional<size_t> producer;

  int writer() const { return producer ? int(*producer) : -1; }
};
struct Write {
  Tensor view;
  WriteOrigin origin;
};
struct Dataflow {
  std::vector<std::vector<Read>> reads;
  std::vector<std::vector<Write>> writes;
  // Compatibility form matching still asks for the last fresh output by sid.
  // Read identities themselves retain their actual writer version and view.
  std::unordered_map<int64_t, std::pair<int, int>> fresh;

  std::vector<Argument> written_arguments(size_t node) const {
    if (node >= writes.size()) throw std::out_of_range("write barrier node is outside the graph");
    std::vector<Argument> result;
    for (const auto& write : writes[node]) {
      const auto* argument = std::get_if<Argument>(&write.origin);
      if (const auto* alias = std::get_if<AliasedOutput>(&write.origin)) argument = &alias->argument;
      if (argument && std::none_of(result.begin(), result.end(), [&](const auto& previous) {
            return previous.index == argument->index && previous.elements == argument->elements;
          })) result.push_back(*argument);
    }
    return result;
  }

  const Write* output_write(const Read& read) const {
    if (!read.producer) return nullptr;
    const Write* result = nullptr;
    for (const auto& write : writes.at(*read.producer)) {
      if (write.view.sid != read.view.sid ||
          (!std::holds_alternative<Output>(write.origin) && !std::holds_alternative<AliasedOutput>(write.origin))) continue;
      if (result) return nullptr;
      result = &write;
    }
    return result;
  }
  std::optional<size_t> output(const Read& read) const {
    const auto* write = output_write(read);
    if (!write) return std::nullopt;
    if (const auto* fresh = std::get_if<Output>(&write->origin)) return fresh->index;
    return std::get<AliasedOutput>(write->origin).index;
  }

  const Read* read(size_t node, size_t argument, const std::vector<size_t>& elements = {}) const {
    if (node >= reads.size()) return nullptr;
    for (const auto& value : reads[node])
      if (value.argument.index == argument && value.argument.elements == elements) return &value;
    return nullptr;
  }
};

template <class Visit>
void tensor_leaves(const Value& value, std::vector<size_t>& elements, Visit&& visit) {
  if (value.kind == Value::Tensor_) visit(value.t, elements);
  else if (value.kind == Value::List)
    for (size_t i = 0; i < value.list.size(); ++i) {
      elements.push_back(i);
      tensor_leaves(value.list[i], elements, visit);
      elements.pop_back();
    }
}

inline Dataflow trace(const Graph& graph) {
  if (graph.size() > size_t(std::numeric_limits<int>::max())) throw std::length_error("too many step graph nodes");
  Dataflow flow;
  flow.reads.resize(graph.size());
  flow.writes.resize(graph.size());
  std::unordered_map<int64_t, size_t> last;
  std::vector<size_t> elements;
  for (size_t i = 0; i < graph.size(); ++i) {
    const auto& node = graph[i];
    for (size_t a = 0; a < node.args.size(); ++a)
      tensor_leaves(node.args[a], elements, [&](const Tensor& tensor, const std::vector<size_t>& path) {
        const auto writer = last.find(tensor.sid);
        std::optional<size_t> producer;
        if (writer != last.end()) producer = writer->second;
        flow.reads[i].push_back({tensor, {a, path}, producer});
      });
    auto write_argument = [&](int argument, std::optional<size_t> output) {
      if (argument < 0 || size_t(argument) >= node.args.size()) return;
      tensor_leaves(node.args[size_t(argument)], elements, [&](const Tensor& tensor, const std::vector<size_t>& path) {
        Argument source{size_t(argument), path};
        WriteOrigin origin = output ? WriteOrigin{AliasedOutput{*output, source}} : WriteOrigin{source};
        flow.writes[i].push_back({tensor, std::move(origin)});
      });
    };
    for (int argument : node.writes) write_argument(argument, std::nullopt);
    for (size_t j = 0; j < node.out_alias.size(); ++j)
      if (node.out_alias[j] >= 0) write_argument(node.out_alias[j], j);
    for (size_t j = 0; j < node.out.size(); ++j)
      if (node.out[j]) {
        if (j > size_t(std::numeric_limits<int>::max())) throw std::length_error("too many step graph outputs");
        flow.writes[i].push_back({*node.out[j], Output{j}});
        flow.fresh[node.out[j]->sid] = {int(i), int(j)};
      }
    // Reads precede this node's writes, including in-place/aliased results.
    for (const auto& write : flow.writes[i]) last[write.view.sid] = i;
  }
  return flow;
}
}  // namespace step_graph
