#pragma once

#include "adam_layout.h"
#include "parameter_layout.h"
#include "parameter_pack_layout.h"
#include "program_stream.h"
#include "deferred_batches.h"
#include "deferred_jobs.h"
#include "float_loss_plan.h"
#include "step_graph.h"
#include <bit>
#include <memory>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace program_selection { struct Program; }

namespace optimizer_execution {
struct StateInputs {
  step_graph::Read parameter, first_moment, second_moment;
};
// One canonical update recipe for a tied Linear root, regardless of how
// many producers contributed its gradient. The caller must bind the same
// device owner for G/P/M/V and publish only the completed successor.
struct DenseUpdate {
  StateInputs inputs;
  dense_linear::RootPlan root;
  bool forward_bias;

  DenseUpdate(StateInputs reads, dense_linear::RootPlan plan, bool bias = false)
      : inputs(std::move(reads)), root(std::move(plan)), forward_bias(bias) {
    const std::vector<int64_t> shape{root.state.o, root.state.k};
    for (const auto* read : {&inputs.parameter, &inputs.first_moment, &inputs.second_moment}) {
      const auto& view = read->view;
      if (view.sizes != shape || !view.xdna || view.dtype != "BFloat16" || view.offset != 0 ||
          !step_graph::contiguous(view) || view.sid < 0)
        throw std::invalid_argument("dense Adam requires canonical logical BF16 state views");
    }
    if (inputs.parameter.view.sid == inputs.first_moment.view.sid ||
        inputs.parameter.view.sid == inputs.second_moment.view.sid ||
        inputs.first_moment.view.sid == inputs.second_moment.view.sid)
      throw std::invalid_argument("dense Adam state views alias");
  }
  adam_layout::StateLayout layout() const { return adam_layout::flat_layout(root.adam_chunks()); }
  int64_t forward_bytes() const { return root.contraction(0,dense_linear::Direction::Forward,forward_bias).weight_bytes(); }
  int64_t dx_bytes() const { return root.contraction(0,dense_linear::Direction::InputGradient).weight_bytes(); }
  void validate_packs(uint64_t limit) const {
    if (uint64_t(forward_bytes()) >= limit || uint64_t(dx_bytes()) >= limit)
      throw std::invalid_argument("dense Adam F/D must each fit below 256 MiB");
  }
  program_stream::Stream fused_stream(const program_stream::Catalogue& cat) const {
    const auto k=std::to_string(root.state.k_padded), o=std::to_string(root.state.o_padded),
               j=std::to_string(forward_bias), p=std::to_string(root.state.panel_channels());
    return {"dense_adam",cat.submission_key("dense_adam","k"+k+"_o"+o+"_j"+j+"_p"+p),
            "--k "+k+" --o "+o+" --bias "+j+" --panel "+p,{}};
  }
  bool accepts_gradient_order(const dense_linear::WeightLayout& order) const { return root.state.same_order(order); }
  float_loss_plan::Bf16AddStream gradient_add_stream() const {
    // All active tiled chunks including coefficient pads, but not Adam's
    // storage-only extra chunks needed to fill its final worker round.
    const auto values = adam_layout::layout_product(root.state.chunks, adam_layout::kChunk);
    if (uint64_t(values) > UINT32_MAX) throw std::invalid_argument("dense G add requires bounded stream parts");
    return float_loss_plan::Bf16AddStream(size_t(values));
  }
};

// The add runs at its original event, on separately rounded BF16 terms.
// Resolve by read version, not by SID alone (an add_ publishes a successor
// with the same SID). Runtime must retain both owners until the add drains.
struct DenseGradient {
  struct Add {
    size_t event;
    step_graph::Read left, right;
    bool aliases_left;
  };
  step_graph::Read result;
  std::vector<Add> adds;  // graph order, preserving the original add DAG
  std::vector<size_t> terms;
};

inline DenseGradient dense_gradient(const DenseUpdate& update, const step_graph::Graph& graph,
                                    const step_graph::Dataflow& flow, size_t optimizer_node,
                                    const step_graph::Argument& argument) {
  const auto* result = flow.read(optimizer_node, argument.index, argument.elements);
  if (!result) throw std::invalid_argument("dense Adam gradient read is absent");
  const auto shape = update.inputs.parameter.view.sizes;
  DenseGradient recipe{*result, {}, {}};
  std::set<size_t> seen_adds, seen_terms;
  const auto visit = [&](auto&& self, const step_graph::Read& read, size_t reader) -> void {
    // A gradient finished in an earlier flush (e.g. read by the host before
    // the step) is the optimizer's whole external input. Its compact owner
    // is checked at execution (dense_gradient_owner); there are no terms here.
    if (!read.producer && reader == optimizer_node && update.root.gradients.empty() && !read.view.pending &&
        read.view.sid >= 0 && read.view.sizes == shape && read.view.xdna && read.view.dtype == "BFloat16" &&
        read.view.offset == 0 && step_graph::contiguous(read.view))
      return;
    if (!read.producer || *read.producer >= std::min(reader, graph.size()) || read.view.sid < 0 ||
        read.view.sizes != shape || !read.view.xdna || read.view.dtype != "BFloat16" ||
        read.view.offset != 0 || !step_graph::contiguous(read.view))
      throw std::invalid_argument("dense gradient must be a completed whole BF16 producer value");
    const size_t at = *read.producer;
    const auto* write = flow.output_write(read);
    if (!write || write->view.sizes != read.view.sizes || write->view.offset != read.view.offset ||
        write->view.strides != read.view.strides || write->view.dtype != read.view.dtype ||
        write->view.xdna != read.view.xdna || flow.output(read) != 0)
      throw std::invalid_argument("dense gradient read has no exact declared output");
    for (const auto& term : update.root.gradients) {
      if (term.first != at) continue;
      if (!std::holds_alternative<step_graph::Output>(write->origin) || !update.accepts_gradient_order(term.second.state))
        throw std::invalid_argument("dense dW term has no independent canonical gradient");
      if (seen_terms.insert(at).second) recipe.terms.push_back(at);
      return;
    }
    const auto& n = graph[at];
    const bool inplace = n.op == "aten::add_.Tensor";
    if ((!inplace && n.op != "aten::add.Tensor") || n.args.size() < 2 || n.args.size() > 3 ||
        (n.args.size() == 3 && (n.args[2].kind != step_graph::Value::Scalar || n.args[2].num != 1)))
      throw std::invalid_argument("dense gradient is not a unit-alpha BF16 add of declared terms");
    const auto* alias = std::get_if<step_graph::AliasedOutput>(&write->origin);
    if (inplace ? (!alias || alias->argument.index != 0 || !alias->argument.elements.empty()) : bool(alias))
      throw std::invalid_argument("dense gradient add alias does not match its mutation");
    const auto* left = flow.read(at, 0);
    const auto* right = flow.read(at, 1);
    if (!left || !right || (inplace && left->view.sid != read.view.sid))
      throw std::invalid_argument("dense gradient add inputs do not match its graph event");
    if (!seen_adds.insert(at).second) return;
    self(self, *left, at);
    self(self, *right, at);
    recipe.adds.push_back({at, *left, *right, inplace});
  };
  visit(visit, recipe.result, optimizer_node);
  std::sort(recipe.adds.begin(), recipe.adds.end(), [](const auto& a, const auto& b) { return a.event < b.event; });
  if (seen_terms.size() != update.root.gradients.size())
    throw std::invalid_argument("dense Adam gradient omits a declared tied contribution");
  return recipe;
}
// Both views are inputs: the compact BF16 result of the captured add/dW
// and the complete P/M/V owner. No DMA writes the dead FP32 G prefix.
struct DenseGradientHandoff {
  int64_t source, state, active_chunks, state_chunks;
  int64_t source_bytes() const { return adam_layout::layout_product(state_chunks,adam_layout::kChunk*2); }
  int64_t state_bytes() const { return adam_layout::layout_product(state_chunks,adam_layout::kInObj*2); }
};

inline DenseGradientHandoff bind_dense_gradient(const DenseUpdate& update, const DenseGradient& gradient,
    const step_graph::Read& published, const dense_linear::WeightLayout& order,
    int64_t source, int64_t source_capacity, int64_t state, int64_t state_capacity,
    bool zero_padded_worker_tail) {
  const auto& a = gradient.result;
  const auto& b = published;
  if (a.producer != b.producer || a.view.sid != b.view.sid || a.view.offset != b.view.offset ||
      a.view.sizes != b.view.sizes || a.view.strides != b.view.strides || a.view.dtype != b.view.dtype ||
      a.view.xdna != b.view.xdna || !update.accepts_gradient_order(order))
    throw std::invalid_argument("dense Adam compact G owner differs from the planned read");
  const DenseGradientHandoff binding{source, state, order.chunks, order.state_chunks()};
  if (binding.state_chunks != binding.active_chunks && !zero_padded_worker_tail)
    throw std::invalid_argument("dense Adam G has no initialized worker padding");
  if (source < 0 || source % 4 || source > source_capacity || binding.source_bytes() > source_capacity - source ||
      state < 0 || state % 4 || state > state_capacity || binding.state_bytes() > state_capacity - state)
    throw std::invalid_argument("dense Adam G binding exceeds its aligned BO views");
  return binding;
}

struct ParameterRequest {
  size_t index;
  program_stream::Required<adam_layout::StateLayout> initial;
  StateInputs inputs;

  ParameterRequest(size_t index, program_stream::Required<adam_layout::StateLayout> initial, StateInputs inputs)
      : index(index), initial(std::move(initial)), inputs(std::move(inputs)) {}
};

inline bool native_pack_supported(const ParameterRequest& parameter) {
  const auto& state=parameter.initial.recipe;
  return state.cin>0 && state.cout>0 && state.cin<=2048 && state.cout<=2048;
}

inline program_stream::Required<adam_layout::StateLayout> require_state(adam_layout::StateLayout layout,
                                                                       const program_stream::Catalogue& catalogue) {
  auto selection = catalogue.select("adam", std::nullopt);
  return {std::move(layout), std::move(selection.needs)};
}
inline ParameterRequest state_request(size_t index, program_stream::Required<adam_layout::StateLayout> initial,
                                      const step_graph::Dataflow& flow, size_t node,
                                      const step_graph::Argument& parameter, const step_graph::Argument& first,
                                      const step_graph::Argument& second) {
  const auto* p = flow.read(node, parameter.index, parameter.elements);
  const auto* m = flow.read(node, first.index, first.elements);
  const auto* v = flow.read(node, second.index, second.elements);
  if (!p || !m || !v) throw std::invalid_argument("optimizer state input read is missing");
  return {index, std::move(initial), {*p, *m, *v}};
}

// A parameter the 3x3 state layout cannot hold (a bias, a BatchNorm
// parameter, a 1x1 / 4x4 / narrow weight): stepped in the call's flat arena.
struct FlatRequest {
  size_t index;
  StateInputs inputs;
  std::optional<program_stream::Required<parameter_pack::Shape>> packing;
  // The packing engine's needs when a stage reads the parameter as a
  // coefficient field (catalogue coefficient_fields). The field shape is
  // the consumer's, known only when it registers its objects.
  std::optional<program_partition::Requirement> fields;
  // The graph selects a producer of completed canonical BF16, not a dW job.
  bool compact_gradient = false;
};
// Admission is limited to verified resident-wave bounds; other geometries
// keep the existing full flat Adam and mapped pack routes.
inline bool resident_four_shape(const parameter_pack::Shape& shape) {
  return shape.kernel==4 && ((shape.cin<=3 && shape.cout<=32) ||
      (shape.cin<=64 && shape.cout<=128 && shape.cin%32==0 && shape.cout%32==0));
}
// The resident ABI has one FourForward/Stem port and one FourReverse port.
// A ConvTranspose forward consumes FourReverse; the logical F/D names do
// not identify these physical ports. Bind them without changing either layout.
struct ResidentFourPacks {
  std::array<std::optional<size_t>, 2> port_to_pack;
  int64_t forward_mode = 1;
  bool reverse_bias = false;
  std::optional<parameter_matrix::Stem> stem;
  int64_t dx_slot = 10;

  unsigned directions() const {
    return unsigned(port_to_pack[0].has_value()) | (unsigned(port_to_pack[1].has_value()) << 1);
  }
};

inline std::optional<ResidentFourPacks> resident_four_packs(const parameter_layout::Demand& demand) {
  ResidentFourPacks result;
  const auto bind = [&](size_t logical, int64_t slot, int64_t mode, const parameter_matrix::Projection& projection) {
    size_t port;
    if (const auto* forward = std::get_if<parameter_matrix::FourForward>(&projection)) {
      if (slot != 10 || mode != (1 | (forward->prologue ? 2 : 0) | (forward->bias ? 4 : 0))) return false;
      port = 0;
      result.forward_mode = mode;
    } else if (const auto* reverse = std::get_if<parameter_matrix::FourReverse>(&projection)) {
      if (slot != 10 || mode != 1) return false;
      port = 1;
      result.reverse_bias = reverse->bias;
    } else if (const auto* stem = std::get_if<parameter_matrix::Stem>(&projection)) {
      if (logical != 0 || slot != 10 || mode || demand.dx) return false;
      port = 0;
      result.forward_mode = 0;
      result.stem = *stem;
    } else {
      return false;
    }
    if (result.port_to_pack[port]) return false;
    result.port_to_pack[port] = logical;
    return true;
  };
  if ((demand.forward && !bind(0, 10, demand.forward->stride2, demand.forward->projection)) ||
      (demand.dx && !bind(1, demand.dx->slot, demand.dx->stride2, demand.dx->projection)) || !result.directions())
    return std::nullopt;
  return result;
}

inline bool resident_pointwise_shape(const parameter_pack::Shape& shape) {
  // Whole aligned power-of-two input rows let each eight-row dX exponent
  // group stay inside at most four flat chunks. The output cap also bounds
  // the immutable per-band control BO of the resident engine.
  return shape.kernel == 1 && shape.cin >= 32 && shape.cin <= 512 &&
      std::has_single_bit(uint64_t(shape.cin)) && shape.cout > 0 && shape.cout <= 512;
}

inline std::optional<ResidentFourPacks> resident_pointwise_packs(const parameter_layout::Demand& demand) {
  ResidentFourPacks result;
  if (demand.forward) {
    const auto& f = *demand.forward;
    if (!std::holds_alternative<parameter_matrix::Original>(f.projection) ||
        (f.stride2 != 0 && f.stride2 != 1 && f.stride2 != 3 && f.stride2 != 5 && f.stride2 != 7))
      return std::nullopt;
    result.forward_mode = f.stride2;
    result.port_to_pack[0] = 0;
  }
  if (demand.dx) {
    const auto& d = *demand.dx;
    if (!std::holds_alternative<parameter_matrix::Original>(d.projection) || d.stride2 ||
        (d.slot != 9 && d.slot != 10)) return std::nullopt;
    result.dx_slot = d.slot;
    result.port_to_pack[1] = 1;
  }
  return result.directions() ? std::optional{result} : std::nullopt;
}

inline bool resident_four_request(const FlatRequest& request) {
  return request.packing && (resident_four_shape(request.packing->recipe) ||
                             resident_pointwise_shape(request.packing->recipe));
}
inline FlatRequest flat_request(size_t index, const step_graph::Dataflow& flow, size_t node,
                                const step_graph::Argument& parameter, const step_graph::Argument& first,
                                const step_graph::Argument& second) {
  const auto* p = flow.read(node, parameter.index, parameter.elements);
  const auto* m = flow.read(node, first.index, first.elements);
  const auto* v = flow.read(node, second.index, second.elements);
  if (!p || !m || !v) throw std::invalid_argument("optimizer state input read is missing");
  FlatRequest result{index, {*p, *m, *v}, {}};
  const auto& sizes=p->view.sizes;
  // Coefficient projections are selected by actual consumers, not root kernel
  // names. Declaring this engine never allocates a pack without that demand.
  if(const auto shape=parameter_pack::original_shape(sizes.size(),[&](size_t i){return sizes[i];})) {
    result.packing=program_stream::Required<parameter_pack::Shape>{*shape,
        program_stream::catalogue().select("parameter_pack",std::nullopt).needs};
  }
  return result;
}

inline const ParameterRequest* parameter_request(const std::vector<ParameterRequest>& parameters, size_t index) {
  const auto found = std::lower_bound(parameters.begin(), parameters.end(), index,
      [](const ParameterRequest& request, size_t at) { return request.index < at; });
  return found != parameters.end() && found->index == index ? &*found : nullptr;
}

struct ExternalGradient {};
struct DwGradient { uint64_t producer; };
struct ValueGradient { uint64_t producer; };
using GradientSource = std::variant<ExternalGradient, DwGradient, ValueGradient>;
struct Gradient {
  size_t parameter;
  step_graph::Argument argument;
  GradientSource source;
};

template <class Output>
GradientSource gradient_source(const step_graph::Dataflow& flow, size_t node,
                               const step_graph::Argument& argument, Output&& output) {
  const auto* read = flow.read(node, argument.index, argument.elements);
  if (!read) throw std::invalid_argument("optimizer gradient read is missing");
  if (!read->producer) return ExternalGradient{};
  const auto producer = *read->producer;
  if (producer >= flow.writes.size()) throw std::invalid_argument("optimizer gradient writer is outside the graph");
  if (const auto slot = output(producer)) {
    size_t matches = 0;
    bool declared = false;
    for (const auto& write : flow.writes[producer]) {
      if (write.view.sid != read->view.sid) continue;
      ++matches;
      if (const auto* origin = std::get_if<step_graph::Output>(&write.origin)) declared = origin->index == *slot;
    }
    if (matches == 1 && declared) return DwGradient{producer};
  }
  return ValueGradient{producer};
}

inline const Gradient* gradient_request(const std::vector<Gradient>& gradients, size_t parameter) {
  const auto found = std::lower_bound(gradients.begin(), gradients.end(), parameter,
      [](const Gradient& gradient, size_t index) { return gradient.parameter < index; });
  return found != gradients.end() && found->parameter == parameter ? &*found : nullptr;
}

inline bool permits_state_gradient(const GradientSource& source, const deferred_jobs::Inputs& inputs, uint64_t id) {
  const auto* known = std::get_if<deferred_jobs::Known>(&inputs);
  if (!known) return false;
  for (const auto& job : known->jobs) {
    if (job.id != id) continue;
    if (std::holds_alternative<ExternalGradient>(source)) return true;
    const auto* dw = std::get_if<DwGradient>(&source);
    return dw && job.producer && *job.producer == dw->producer;
  }
  return false;
}

struct DenseRequest {
  size_t index;
  DenseUpdate update;
  DenseGradient gradient;
};

enum class Origin { Captured, SingleOp };

// Invocation metadata has no tensor/buffer owners. An empty parameter list
// is authoritative for both captured and single-op plans.
struct Invocation {
  std::string handler;
  std::vector<ParameterRequest> parameters;
  std::map<std::string, deferred_batches::Demand> batches;
  std::vector<step_graph::Argument> writes;
  std::vector<Gradient> gradients;
  std::shared_ptr<parameter_layout::Demands> packing;
  Origin origin = Origin::Captured;
  // Per parameter request, from the whole-step choice. Empty: compatibility image.
  std::vector<std::shared_ptr<const program_selection::Program>> programs;
  // Parameters of the flat arena, by index (sorted).
  std::vector<FlatRequest> flat;
  // The flat arena's program from the whole-step choice. Null: compatibility image.
  std::shared_ptr<const program_selection::Program> flat_program;
  // Potential stamped BF16 field -> FP32 G prefix, before every update.
  std::shared_ptr<const program_selection::Program> gradient_program;
  std::shared_ptr<const program_selection::Program> parameter_pack_program;
  // Old-value layout copies execute at preparation, before any dW claim.
  std::shared_ptr<const program_selection::Program> preservation_program;
  std::shared_ptr<const program_selection::Program> state_input_program;
  std::vector<DenseRequest> dense;
  std::shared_ptr<const program_selection::Program> dense_ingress_program, dense_update_program, conv_update_program,
      conv4_update_program;

  bool has_resident_four() const {
    return std::any_of(flat.begin(),flat.end(),resident_four_request);
  }

  bool has_parameter_packing() const {
    return std::any_of(parameters.begin(),parameters.end(),native_pack_supported) ||
           std::any_of(flat.begin(),flat.end(),[](const auto& parameter){
             return parameter.packing.has_value() || parameter.fields.has_value();});
  }

  const deferred_batches::Demand* batch(const std::string& engine) const {
    const auto found = batches.find(engine);
    return found == batches.end() ? nullptr : &found->second;
  }
};

// The original recipe outlives this node execution. Preparation binds actual
// input jobs before engine admission, including an empty current-graph scope.
struct BoundInvocation {
  const Invocation& recipe;
  std::shared_ptr<const deferred_batches::Bound> dw;

  BoundInvocation(const Invocation& recipe, std::shared_ptr<const deferred_batches::Bound> dw)
      : recipe(recipe), dw(std::move(dw)) {
    if (!this->dw) throw std::invalid_argument("optimizer invocation needs bound inputs");
  }
};
}  // namespace optimizer_execution
