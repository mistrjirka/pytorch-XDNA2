#pragma once

#include "channel_writes.h"
#include "row_declarations.h"

namespace row_initialization {
// Keep scalar values in original arguments. Uniform elementwise results retain
// exact tensor reads and execute only a one-element CPU calculation, with the
// original tensor ranks/dtypes, before the integer row renderer runs.
struct UniformOperands { std::vector<step_graph::Read> inputs; };
struct ZeroScalar {};
struct Constant {
  step_graph::Read target;
  std::variant<step_graph::Argument, UniformOperands, ZeroScalar> scalar;
  // Actual argument and raster geometry are distinct for whole reshapes.
  std::optional<step_graph::Tensor> geometry;
};
struct DirectCompatibility {};
struct SnapshotRequired {};
using CopySourceContract = std::variant<DirectCompatibility, SnapshotRequired>;
struct ZeroRoot { size_t node; channel_writes::Zero operation; };
struct WrittenRoot { size_t node; };
struct OutputRoot { size_t node,output; };
using CopyRoot=std::variant<ZeroRoot,WrittenRoot,OutputRoot>;
struct CopyPredecessor {
  size_t node;
  step_graph::Tensor view;
  std::variant<step_graph::Argument,step_graph::Output> origin;
  CopyPredecessor(channel_writes::WriteBasis previous)
      : node(previous.node),view(std::move(previous.target.view)),origin(std::move(previous.target.argument)) {}
  CopyPredecessor(size_t writer,step_graph::Tensor parent,step_graph::Output output)
      : node(writer),view(std::move(parent)),origin(output) {}
};
struct CopyValue {
  step_graph::Tensor view;
  std::vector<channel_writes::Assignment> assignments;
};
struct PreservedTarget { CopyPredecessor basis; CopyRoot root; };
struct WholeTarget { step_graph::Read read; };
struct ReadyTarget { step_graph::Read read; };
// Cached plans retain geometry only. The live weak stamp is bound per invocation.
using ReadyParents=std::map<row_declarations::Boundary,step_graph::Tensor>;
struct CopyWrite {
  CopyValue value;
  channel_writes::Copy copy;
  std::variant<PreservedTarget,WholeTarget,ReadyTarget> target;
  CopyWrite(channel_writes::Initialization declaration)
      : value{std::move(declaration.value.view),std::move(declaration.value.assignments)},
        copy(std::move(declaration.copy)),target(PreservedTarget{CopyPredecessor{std::move(declaration.basis)},
            ZeroRoot{declaration.value.zero,std::move(declaration.zero)}}) {}
  CopyWrite(step_graph::Tensor parent,std::vector<channel_writes::Assignment> assignments,
            channel_writes::Copy operation,channel_writes::WriteBasis previous,size_t root_node)
      : CopyWrite(std::move(parent),std::move(assignments),std::move(operation),
                  CopyPredecessor{std::move(previous)},WrittenRoot{root_node}) {}
  CopyWrite(step_graph::Tensor parent,std::vector<channel_writes::Assignment> assignments,
            channel_writes::Copy operation,CopyPredecessor previous,CopyRoot origin)
      : value{std::move(parent),std::move(assignments)},copy(std::move(operation)),
        target(PreservedTarget{std::move(previous),std::move(origin)}) {}
  CopyWrite(step_graph::Read destination,channel_writes::Assignment assignment,channel_writes::Copy operation)
      : value{destination.view,{std::move(assignment)}},copy(std::move(operation)),target(WholeTarget{std::move(destination)}) {}
  CopyWrite(step_graph::Read destination,step_graph::Tensor geometry,channel_writes::Assignment assignment,
            channel_writes::Copy operation,WholeTarget)
      : value{std::move(geometry),{std::move(assignment)}},copy(std::move(operation)),target(WholeTarget{std::move(destination)}) {}
  CopyWrite(step_graph::Read destination,step_graph::Tensor parent,channel_writes::Assignment assignment,
            channel_writes::Copy operation)
      : value{std::move(parent),{std::move(assignment)}},copy(std::move(operation)),target(ReadyTarget{std::move(destination)}) {}
  PreservedTarget& preserved() { return std::get<PreservedTarget>(target); }
  const PreservedTarget& preserved() const { return std::get<PreservedTarget>(target); }
  const step_graph::Read* whole_target() const {
    const auto* whole=std::get_if<WholeTarget>(&target);
    return whole ? &whole->read : nullptr;
  }
  const step_graph::Read* ready_target() const {
    const auto* ready=std::get_if<ReadyTarget>(&target);
    return ready ? &ready->read : nullptr;
  }
  bool reads_previous_rows() const {
    const auto* previous=std::get_if<PreservedTarget>(&target);
    return ready_target() || (previous && (!std::holds_alternative<ZeroRoot>(previous->root) || value.assignments.size()>1));
  }
};

inline bool whole_image(const step_graph::Tensor& view) {
  return channel_writes::dense_planes(view) && step_graph::contiguous(view) && view.offset==0 &&
      view.strides[0]==view.sizes[1]*view.strides[1];
}
inline const step_graph::Read* whole_target(const step_graph::Dataflow& flow,size_t writer,
                                           const step_graph::Argument& target);

inline std::optional<Constant> declare_uniform(const step_graph::Graph& graph,const step_graph::Dataflow& flow,
                                               size_t writer);

// Whole fills, uniform writes and exact fresh outputs can supply predecessor bits.
// A partial return never supplies its parent's view or a fabricated zero.
// Ready parents name an actual boundary read, not a graph writer. Their full
// view must come from ready row metadata, never slice strides or byte capacity.
inline std::variant<CopyWrite,channel_writes::Unsupported> declare_copy(
    const step_graph::Graph& graph,const step_graph::Dataflow& flow,
    const channel_writes::Catalogue& catalogue,size_t writer,const ReadyParents& ready_parents={}) {
  auto zero=channel_writes::initialize_copy(graph,flow,catalogue,writer);
  if (auto* declaration=std::get_if<channel_writes::Initialization>(&zero))
    return CopyWrite{std::move(*declaration)};
  const auto failure=std::get<channel_writes::Unsupported>(zero);
  if (writer>=graph.size() || flow.reads.size()!=graph.size() || flow.writes.size()!=graph.size()) return failure;
  const auto rule=catalogue.find(graph[writer].op);
  const auto* copy=rule==catalogue.end() ? nullptr : std::get_if<channel_writes::Copy>(&rule->second);
  const auto* target=copy ? flow.read(writer,copy->target.index,copy->target.elements) : nullptr;
  if (!target) return failure;
  // A whole overwrite can use a recorded image solely for its geometry.
  // The original reads and their writer identities remain unchanged.
  if (target->view.sizes.size() != 4 && channel_writes::writes_only(flow,writer,copy->target,target->view)) {
    const auto* source=flow.read(writer,copy->source.index,copy->source.elements);
    auto geometry=channel_writes::reshape_witness(flow,target->view);
    auto source_geometry=source ? channel_writes::reshape_witness(flow,source->view) : std::nullopt;
    if (source && !source->producer && !source_geometry) {
      const auto ready=ready_parents.find({writer,source->argument.index});
      if (ready != ready_parents.end() && channel_writes::whole_reshape(source->view,ready->second))
        source_geometry=ready->second;
    }
    if (source && geometry && source_geometry && source->view.sid != target->view.sid &&
        source_geometry->sizes == geometry->sizes && (!source->producer || *source->producer < writer)) {
      channel_writes::Assignment assignment{writer,*source,target->view,0,geometry->sizes[1],*source_geometry};
      return CopyWrite{*target,std::move(*geometry),std::move(assignment),*copy,WholeTarget{*target}};
    }
  }
  // Complete overwrites need no old pixels. Actual whole-storage capacity is
  // still required before allocation and again at the original write event.
  if (const auto* whole=whole_target(flow,writer,copy->target)) {
    auto described=channel_writes::assignment(flow,writer,*copy,whole->view);
    if (const auto* unsupported=std::get_if<channel_writes::Unsupported>(&described)) return *unsupported;
    return CopyWrite{*whole,std::get<channel_writes::Assignment>(std::move(described)),*copy};
  }
  std::vector<std::pair<size_t,channel_writes::Copy>> chain{{writer,*copy}};
  const auto finish=[&](const step_graph::Tensor& parent,CopyPredecessor basis,CopyRoot root)
      -> std::variant<CopyWrite,channel_writes::Unsupported> {
    if (!whole_image(parent)) return failure;
    std::vector<channel_writes::Assignment> assignments;
    for (auto item=chain.rbegin();item!=chain.rend();++item) {
      auto described=channel_writes::assignment(flow,item->first,item->second,parent);
      if (const auto* unsupported=std::get_if<channel_writes::Unsupported>(&described)) return *unsupported;
      assignments.push_back(std::get<channel_writes::Assignment>(std::move(described)));
    }
    if (chain.size()>1) {
      const auto& previous=chain[1];
      const auto* read=flow.read(previous.first,previous.second.target.index,previous.second.target.elements);
      if (!read) return failure;
      basis=CopyPredecessor{channel_writes::WriteBasis{previous.first,*read}};
    }
    return CopyWrite{parent,std::move(assignments),*copy,std::move(basis),std::move(root)};
  };
  size_t before=writer;
  const step_graph::Read* previous=target;
  for (;;) {
    if (!previous->producer) {
      if (previous->view.pending || !previous->argument.elements.empty()) return failure;
      const auto parent=ready_parents.find({before,previous->argument.index});
      if (parent==ready_parents.end() || !whole_image(parent->second)) return failure;
      if (chain.size()>1)
        return finish(parent->second,CopyPredecessor{channel_writes::WriteBasis{before,*previous}},WrittenRoot{before});
      auto assignment=channel_writes::assignment(flow,writer,*copy,parent->second);
      if (const auto* unsupported=std::get_if<channel_writes::Unsupported>(&assignment)) return *unsupported;
      return CopyWrite{*previous,parent->second,std::get<channel_writes::Assignment>(std::move(assignment)),*copy};
    }
    if (*previous->producer>=before) return failure;
    const size_t node=*previous->producer;
    const auto prior=catalogue.find(graph[node].op);
    const auto* action=prior==catalogue.end() ? nullptr : &prior->second;
    if (const auto* fill=action ? std::get_if<channel_writes::Fill>(action) : nullptr) {
      const auto* parent=flow.read(node,fill->target.index,fill->target.elements);
      if (!parent || !channel_writes::writes_only(flow,node,fill->target,parent->view)) return failure;
      return finish(parent->view,CopyPredecessor{channel_writes::WriteBasis{node,*parent}},WrittenRoot{node});
    }
    const auto* predecessor=action ? std::get_if<channel_writes::Copy>(action) : nullptr;
    if (!predecessor) {
      // Structured fresh-return calls can delegate to a uniform out= writer.
      // Reuse its exact written argument, never relabel it as a fresh output.
      if (auto uniform=declare_uniform(graph,flow,node))
        return finish(uniform->target.view,CopyPredecessor{channel_writes::WriteBasis{node,uniform->target}},WrittenRoot{node});
      const auto* output=flow.output_write(*previous);
      const auto* role=output ? std::get_if<step_graph::Output>(&output->origin) : nullptr;
      if (!role) return failure;
      return finish(output->view,CopyPredecessor{node,output->view,*role},OutputRoot{node,role->index});
    }
    chain.push_back({node,*predecessor});
    previous=flow.read(node,predecessor->target.index,predecessor->target.elements);
    if (!previous) return failure;
    before=node;
  }
}
struct Copy {
  CopyWrite write;
  CopySourceContract source;
  Copy(CopyWrite declaration, CopySourceContract contract)
      : write(std::move(declaration)), source(std::move(contract)) {}
};
using Initialization = std::variant<Copy, Constant>;

struct ZeroTile {};
struct CopyTile {
  int64_t source_block, source_first, destination_first, channels, source_channels;
};
struct FromZero {};
struct FromWritten {};
struct FromTemporary {};
struct Destination {};
struct Temporary {};
using CopyBasis = std::variant<FromZero, FromWritten>;
struct CopyPass {
  int64_t block;
  std::variant<ZeroTile, CopyTile> source;
  std::variant<FromZero, FromWritten, FromTemporary> previous;
  std::variant<Destination, Temporary> output;
};

// A destination plane intersects at most two source planes. The first pass
// writes a private temporary only when the second must preserve its bits.
// Publication still happens once, after every pass, at the original copy event.
inline std::vector<CopyPass> copy_passes(const channel_writes::Assignment& copy,
                                       int64_t channels, CopyBasis basis) {
  constexpr int64_t width = 128;
  if (channels <= 0 || copy.first < 0 || copy.first > channels || copy.channels <= 0 ||
      copy.channels > channels - copy.first)
    throw std::invalid_argument("channel copy needs a bounded source and destination");
  const auto initial = std::visit([](const auto& value) -> decltype(CopyPass::previous) { return value; }, basis);
  const size_t blocks = size_t((channels - 1) / width + 1);
  std::vector<CopyPass> passes;
  if (blocks > passes.max_size() / 2) throw std::overflow_error("channel copy pass count overflow");
  passes.reserve(blocks * 2);
  for (size_t block = 0; block < blocks; ++block) {
    const int64_t begin = int64_t(block) * width;
    const int64_t end = begin + std::min(width, channels - begin);
    int64_t at = std::max(begin, copy.first);
    const int64_t last = std::min(end, copy.first + copy.channels);
    if (at >= last) {
      passes.push_back({int64_t(block), ZeroTile{}, initial, Destination{}});
      continue;
    }
    bool first = true;
    while (at < last) {
      const int64_t offset = at - copy.first, source_block = offset / width;
      const int64_t count = std::min(last - at, width - offset % width);
      CopyTile source{source_block, offset % width, at - begin, count,
                      std::min(width, copy.channels - source_block * width)};
      auto previous = first ? initial : decltype(CopyPass::previous){FromTemporary{}};
      auto output = at + count == last ? decltype(CopyPass::output){Destination{}}
                                      : decltype(CopyPass::output){Temporary{}};
      passes.push_back({int64_t(block), std::move(source), std::move(previous), std::move(output)});
      at += count;
      first = false;
    }
  }
  return passes;
}

inline const step_graph::Tensor& view(const Initialization& initialization) {
  return std::visit([](const auto& value) -> const step_graph::Tensor& {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_same_v<T, Constant>) return value.geometry ? *value.geometry : value.target.view;
    else return value.write.value.view;
  }, initialization);
}

inline const step_graph::Read* whole_target(const step_graph::Dataflow& flow, size_t writer,
                                             const step_graph::Argument& target) {
  if (writer >= flow.reads.size() || writer >= flow.writes.size()) return nullptr;
  const auto* read = flow.read(writer, target.index, target.elements);
  if (!read || !whole_image(read->view) ||
      !channel_writes::writes_only(flow, writer, target, read->view)) return nullptr;
  return read;
}

// This declares a whole-value write, not an early mutation. Publication still
// validates actual storage capacity and old readers at the original event.
inline std::variant<Constant, channel_writes::Unsupported> declare_constant(
    const step_graph::Graph& graph, const step_graph::Dataflow& flow, size_t writer,
    const step_graph::Argument& target, const step_graph::Argument& scalar) {
  using channel_writes::Unsupported;
  if (writer >= graph.size() || flow.reads.size() != graph.size() || flow.writes.size() != graph.size())
    return Unsupported{"constant initialization needs the complete graph trace"};
  const auto& node = graph[writer];
  if (!target.elements.empty() || !scalar.elements.empty() || target.index == scalar.index ||
      scalar.index >= node.args.size() ||
      (node.args[scalar.index].kind != step_graph::Value::Scalar && node.args[scalar.index].kind != step_graph::Value::Bool) ||
      node.out_alias.size() != 1 || node.out_alias[0] < 0 || size_t(node.out_alias[0]) != target.index)
    return Unsupported{"constant initialization needs a scalar argument and one flat alias return"};
  const auto* read = whole_target(flow, writer, target);
  if (!read) return Unsupported{"constant initialization needs one canonical whole BF16 image write"};
  return Constant{*read, scalar};
}

inline std::variant<Constant, channel_writes::Unsupported> declare_zero(
    const step_graph::Graph& graph,const step_graph::Dataflow& flow,size_t writer,const step_graph::Argument& target) {
  using channel_writes::Unsupported;
  if (writer>=graph.size() || flow.reads.size()!=graph.size() || flow.writes.size()!=graph.size())
    return Unsupported{"zero initialization needs the complete graph trace"};
  const auto& node=graph[writer];
  if (!target.elements.empty() || node.out_alias.size()!=1 || node.out_alias[0]<0 || size_t(node.out_alias[0])!=target.index)
    return Unsupported{"zero initialization needs one flat alias return"};
  const auto* read=whole_target(flow,writer,target);
  if (read) return Constant{*read,ZeroScalar{}};
  read=flow.read(writer,target.index,target.elements);
  auto geometry=read ? channel_writes::reshape_witness(flow,read->view) : std::nullopt;
  if (!read || read->view.sizes.empty() || read->view.sizes.size()>2 || !geometry ||
      !channel_writes::writes_only(flow,writer,target,read->view))
    return Unsupported{"zero initialization needs one canonical whole BF16 image write"};
  return Constant{*read,ZeroScalar{},std::move(geometry)};
}

// Elementwise catalogue entries may produce an image from scalar storage. Do
// not move ordinary scalar chains onto the NPU or infer uniformity from data.
inline std::optional<Constant> declare_uniform(const step_graph::Graph& graph, const step_graph::Dataflow& flow,
                                              size_t writer) {
  if (writer >= graph.size() || flow.reads.size() != graph.size() || flow.writes.size() != graph.size()) return std::nullopt;
  const auto& node = graph[writer];
  if (node.out_alias.size() != 1 || node.out_alias[0] < 0) return std::nullopt;
  const step_graph::Argument target{size_t(node.out_alias[0]), {}};
  const auto* output = whole_target(flow, writer, target);
  if (!output) return std::nullopt;
  UniformOperands operands;
  bool expanded = false;
  for (size_t argument = 0; argument < node.args.size(); ++argument) {
    if (argument == target.index) continue;
    const auto& value = node.args[argument];
    if (value.kind == step_graph::Value::Scalar || value.kind == step_graph::Value::Bool || value.kind == step_graph::Value::None) continue;
    if (value.kind != step_graph::Value::Tensor_) return std::nullopt;
    const auto* read = flow.read(writer, argument);
    if (!read || read->view.offset < 0) return std::nullopt;
    const bool image = read->view.sizes == output->view.sizes && read->view.strides.size() == 4 &&
        std::all_of(read->view.strides.begin(), read->view.strides.end(), [](int64_t stride) { return stride == 0; });
    const bool scalar = read->view.sizes.size() <= 4 && read->view.strides.size() == read->view.sizes.size() &&
        std::all_of(read->view.sizes.begin(), read->view.sizes.end(), [](int64_t size) { return size == 1; });
    if (!image && !scalar) return std::nullopt;
    if (read->view.sid == output->view.sid) return std::nullopt;
    expanded = expanded || image;
    operands.inputs.push_back(*read);
  }
  if (!expanded) return std::nullopt;
  return Constant{*output, std::move(operands)};
}
}  // namespace row_initialization
