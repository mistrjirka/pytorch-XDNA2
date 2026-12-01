// Part of torch_xdna_device.cpp (included there, one translation unit):
// the step planner (step_plan): graph -> placement, stages, submissions,
// Split out along the plan's structure (S12); it relies on everything the
// main file defines before the #include.

// programs.  Pure: no NPU calls.
#include "captured_row_parents.h"
#include "threshold_backward_rows.h"
#include "max_pool_stripe_plan.h"

// ---------------------------------------------------------------------------
// Plan step 4: the step planner (NPU_Execution_Architecture_v3 section 4).
// A pure function from the captured step graph to a plan of the WHOLE
// graph: every node is placed (an engine stage, a fragment of one, a result
// made lazy by a fusion, or the host with a reason), and the stages are
// grouped into submissions (one joined NPU stream each) on a program.
// The catalogue is what the chain executors run today: conv 3x3 s1 128 ch
// (forward with stats, dX with epilogue / identity skip), BatchNorm forward
// (coef stage + consumer prologue) and backward (coef bwd + sum), LeakyReLU /
// ReLU forward (consumer prologue), LeakyReLU backward (dX epilogue), residual
// add (sum stage, identity tap).  New engines (plan step 5) are new entries.
// Submissions: stages in record order; a stage joins the open submission of
// its program and grid when everything it reads is ready at that
// submission's start (made before it, or by an earlier submission, or by a
// stage of it that it links to) and no node in between writes it; else a new
// submission starts at the stage.  So a host node between two stages (a
// crossing) splits them.  Each stage needs some optional code fragments
// (stats, coef, epilogue); the whole-step image partition (program_partition)
// chooses images for the step's kernels and splits a submission where its
// kernels need two images, so fragments never split a submission here.
// Channels: every handoff is 64 (narrow rows) or 128 channels wide, each
// stage reading and writing its tensors' own widths.
namespace step_plan {

// Optional fragments a stage's streams use (conv3x3w.py window_program
// FRAGMENTS), as the catalogue's lowerings list them.
enum Fragment : unsigned { kStats = 1, kCoef = 2, kEpilogue = 4, kPhase = 8, kPool = 16, kMax = 32 };
constexpr const char* kFragmentNames[] = {"stats", "coef", "epilogue", "phase", "pool", "max"};
constexpr int kFragments = 6;

// The engine catalogue (xdna_train/planner_catalogue.py, set by
// set_planner_catalogue): per graph op its lowering, i.e. the named check
// that accepts the node and fills its stage, the fragments the stage adds to
// its program, and for an attached epilogue the gradient producers it can
// follow, in order.  The planner core dispatches through it; an op without
// an entry runs on the host ("no engine").
struct Lowering {
  std::string name, check, executor;
  std::string deferred_batch;
  std::optional<size_t> deferred_output;
  // Arguments the stage reads as optimizer-written coefficient fields (a
  // BatchNorm's weight and bias): their optimizer step declares the packing
  // engine that writes the fields (adam_engine coefficient objects).
  std::vector<size_t> coefficient_fields;
  // Consumer format requirements and lazy-result dependencies are catalogue
  // roles, not op-name matching. Conditional roles reuse the lowering's own
  // accepted operand selection (currently scalar-affine combine).
  std::vector<size_t> completed_inputs, value_dependencies;
  std::string completed_predicate;
  std::vector<std::string> stages;
  // Act backward: per sorted gradient-term sum its source, and the terms that
  // may be read as finished tensors ("outside") when their form is not listed.
  std::map<std::string, std::string> forms;
  std::set<std::string> outside_terms;
  // Plan B2: the stage's link as data.  The stage reads argument link_arg
  // from a stage of one of link_producers (kinds), which must be in the same
  // submission when link_local; label names it in the reasons.  link_arg < 0:
  // the check links the stage itself.  link_arg2 >= 0: a second argument
  // (src2). Either or both may be boundary inputs. Placement validates their
  // read versions and availability before the submission can run.
  int link_arg = -1, link_arg2 = -1, grid_arg = -1;  // grid_arg: the tensor whose grid it runs on (default link_arg)
  std::vector<std::string> link_producers;
  bool link_local = false;
  std::string label, why_producer, why_place;  // reasons ("" = generic)
  unsigned needs = 0;
};
struct Catalogue {
  std::vector<Lowering> lowerings;
  // Per executor its data-path profile; per profile the one image its engines
  // are built into, or "" when the whole-step partition chooses it.  Another
  // profile is a data-path boundary.
  std::map<std::string, std::string> profile_of, image_of;
  std::map<std::string, std::set<std::string>> consumed_batches;
  std::map<std::string, std::string> node_handlers;
  std::map<std::string, std::map<std::string, std::string>> stage_handlers;
  value_views::Catalogue value_views;
  std::map<std::string,std::vector<size_t>> value_dependencies;
  channel_writes::Catalogue value_writes;
  std::map<std::string, std::vector<stage_reads::Rule>> read_rules;
  const std::string& profile(const std::string& executor) const { return profile_of.at(executor); }
  bool by_fragments(const std::string& executor) const { return image_of.at(profile(executor)).empty(); }
  std::unordered_map<std::string, size_t> by_op;
  std::unordered_set<std::string> in_place;  // ops whose written self is the stage's output
  const Lowering* find(const std::string& op) const {
    auto it = by_op.find(op);
    return it == by_op.end() ? nullptr : &lowerings[it->second];
  }
  // The fragments a stage of this kind adds (the lowering that makes it first).
  unsigned stage_needs(const std::string& kind) const {
    for (const auto& l : lowerings)
      if (!l.stages.empty() && l.stages[0] == kind) return l.needs;
    TORCH_CHECK(false, "XDNA planner catalogue: no lowering makes a ", kind, " stage");
  }
};
Catalogue& catalogue() {
  static auto* c = new Catalogue();  // set once at configure time
  return *c;
}
unsigned fragment_bit(const std::string& name) {
  for (int f = 0; f < kFragments; ++f)
    if (name == kFragmentNames[f]) return 1u << f;
  TORCH_CHECK(false, "XDNA planner catalogue: unknown fragment ", name);
}
// Checks and gradient sources the planner implements (the catalogue names them).
const std::unordered_set<std::string> kChecks = {"dense_linear", "convolution", "pixel_linear", "pixel_weight_gradient", "max_pool", "max_pool_backward", "batch_norm", "activation", "unary", "channel_sum", "channel_init", "constant_init", "fold_pixels", "broadcast_pixels", "unfold_pixels", "mean", "scalar_norm", "adaptive_average", "image_linear", "float_mse", "float_cast", "float_log_softmax", "float_nll",
                                                 "activation_backward", "batch_norm_backward", "add",
                                                 "upsample_backward", "convolution_backward", "optimizer"};
const std::unordered_set<std::string> kGradientSources = {"slice", "dx", "dx_outside", "up", "skip", "dx2", "dxt", "dx2_pair",
                                                          "pool", "add"};

using step_graph::Tensor;
using step_graph::Value;
using step_graph::Node;
using step_graph::Graph;
using step_graph::contiguous;

// Pool: a 2x2 max pool, its output grid's stage (a pool run before the
// submission reads its input, as a stride-2 conv's phase run does).  Forward
// kinds come before Epi (forward_chain vs backward_chain).
// Dx: a conv backward's whole dX as rows (the node's result; its dW runs
// per op), when the dX is read as channel slices (a cat's backward: a
// reader per part): every slice reads its block of those rows.
// Up: likewise a nearest 2x upsample's backward read as channel slices
// (style_net: cat, then upsample): its whole result as rows (per 128-channel
// block: [the conv's dX block,] the split, the identity sum of the phases).
// Dw: a conv backward's weight gradient into its parameter's optimizer state
// (conv: that node); Opt: the optimizer step of the parameters the engine
// steps.  Both run in the weight-update submission at the optimizer node,
// after every dX of the step.
// Unary: tanh / sigmoid / clamp as an export of the conv stage that makes its
// input (src; c0: its first channel of that conv's output).
enum class Kind { Conv, Bn, Act, Add, Pool, Unary, Mean, Layout, Fold, Broadcast, Epi, BnB, Sum, Dx, Up, Dw, Opt };
constexpr const char* kKindNames[] = {"conv", "bn", "act", "add", "pool", "unary", "mean", "layout", "fold", "broadcast", "epi", "bnb", "sum", "dx", "up",
                                      "dw", "opt"};
// FromEpi: a second BatchNorm backward of an Epi stage's gradient (resnet's
// downsample: bn2 and the shortcut's BatchNorm read the same g): an identity
// conv of that g whose epilogue sums g and g z for this BatchNorm's input z.
// TODO(step 5): a second dot phase in the epilogue instead (saves a pass).
// FromPool: its gradient is a 2x2 max pool backward's (conv: that node),
// alone or added to an outside gradient (add: that add): per phase an
// identity conv of dY keeping it where the forward pool's index is that
// phase, the merge, then the identity conv with the epilogue (as FromDx2).
// FromUp: its gradient is a nearest 2x upsample's backward of a conv
// backward's dX (conv: that node, up: the upsample backward; either may be
// read as a channel slice, a cat's backward): that dX block on the full
// grid (dY from outside), the split (conv3x3w --split: its 4 phases as rows
// of 4 c channels), then an identity conv summing the phases with the
// epilogue.  c0: the first dX channel it reads (FromDx too: its gradient a
// slice of the dX), a multiple of 128.  FromUp of a Dx stage's dX
// (dx_rows) splits those rows instead.
// An add of a stage's gradient and an outside one (add: that add; in place
// too, autograd accumulating): FromPool's, FromDx2's (one stride-2 conv
// backward) and FromOutside's (both operands outside) other operand is one
// more identity source of the last conv (style_net: an encoder conv's dX
// plus its skip's slice of a decoder cat gradient).
// FromSlice: its gradient is a block-aligned channel slice of a Dx or Up
// stage's result (dz: that stage): an identity conv of that block with the
// epilogue.
// TODO: the epilogue in that stage's own last conv when no other reader
// needs the block raw (saves the identity pass).
// FromDxT: its gradient is a 4x4 stride-2 transposed conv backward's dX (a
// 4x4 stride-2 conv of dY, W_T its weight): the split of dY, the _f4 conv
// with the epilogue.
struct Stage {
  Kind kind = Kind::Conv;
  int node = 0;
  int src = -1, src2 = -1;           // forward links; BnB: its Epi
  std::string legacy_gradient = "out";  // Report compatibility only, never execution policy.
  int conv = -1, add = -1;           // Epi FromDx / FromSkip / FromDx2 / FromPool, Sum: the conv / pool backward, add node
  int conv2 = -1;                    // FromDx2: the second stride-2 conv backward of the add (a 1x1)
  int up = -1;                       // FromUp: the upsample backward
  int64_t c0 = 0;                    // FromDx, FromUp, FromSlice: the first dX channel of the gradient
  bool dx_rows = false;              // FromUp, Up: its dX a Dx stage's rows
  std::string terms;                 // Epi of an act backward: its gradient's terms (gradient_terms)
  gradient_source::Sum gradient;     // original dense/prerequisite/finished reads
  gradient_source::Selected gradient_inputs;
  std::optional<backward_mask::Plan> mask;
  backward_results::Plan results;
  backward_results::Recipe result_recipe;
  std::optional<value_views::Parts> forward_parts;
  // Finished terms retain their tensor read and optional producing-stage
  // slice together, through placement and executor lowering.
  std::vector<gradient_source::Finished> extras;
  std::vector<int> sum_adds;      // every add of its gradient's sum (their results lazy)
  bool extras_only = false;       // FromOutside: no gradient of its own, only the extras
  bool im2col = false;               // Conv: a KxK conv of an outside input as a 1x1 conv of its im2col
  bool tconv = false;                // Conv: a transposed conv (tconv_node)
  // Conv, stride 2: its input comes from the phase run (zero-padded rows of
  // the four phases with the producer's prologue), not the split, because a
  // planned dW reads those rows as X in place (dw_phase_input).
  bool phase_rows = false;
  // Conv reading parts (a cat / upsample): a planned dW reads its input as X
  // on one strip, so the stage also copies the parts (sum engine, x * 1) into
  // zero-padded rows the dW reads in place (no host pack of the cat).
  bool copy_input = false;
  int dz = -1, skip = -1;            // Epi, Sum: the BnB stage of the dY, the skip's Epi stage
  int consumer = -1;                 // Epi: the BnB stage reading it
  int sub = -1;
  // Add: its sources' operations (conv3x3w combine, byte j for argument j:
  // bits 0-1 0 add / 1 multiply, bits 2-5 a channel broadcast count); 0 a sum.
  bool total = false;  // Mean of aten::sum (fp32): the channel sums' total, not divided
  std::optional<row_initialization::Initialization> row_init;
  std::array<std::optional<row_input_projection::Declaration>, 2> input_projections;
  std::optional<window_stream::UnfoldPixels> pixel_unfold;
  std::optional<pixel_linear::Matrix> pixel_matrix;
  unary_parameters::Outputs unary_outputs = unary_parameters::Outputs::Value;
  bool raster_unary = false;
  int64_t combine = 0;
  bool subtract = false;  // Add: a - b, source 1's prologue negated (exact: -b, then one rounding)
  // Add: x op c with a constant c (a scalar, a 0-dim tensor or one value per
  // channel): "add", "mul", "div", "sub" or "rsub" (c - x, the tensor is
  // argument 1). Source 0's prologue applies x * scale + shift (one rounding,
  // as torch's single op), multiplied by ones (exact for every value).
  std::string scalar;
  // Add with a constant: the tensor's argument (1 for c - x, c * x, c + x).
  int scalar_tensor = 0;
  // The constant is one value repeated (a 0-d value expanded with stride 0,
  // or an elementwise result of such values: a mean's gradient g / N), so
  // its first element is the value.
  bool uniform_constant = false;
  bool dropped = false;
};
struct Submission {
  std::string grid;
  std::string executor;  // the lowering's: "fwd", "bwd" (chain executors) or "weight_update"
  std::string boundary;  // why its data path differs from the previous submission's ("" if it does not)
  unsigned needs = 0;  // fragments its stages use
  int start = 0;  // node: the submission runs before it
  std::vector<int> stages;
};
// TODO(B2/B3): replace this remaining planner-role padding policy with full
// producer/consumer layout declarations. An epilogue mask does not prove its
// stored border rows are zero. Preserve the existing local-extra policy once,
// before localization, so input projection consumes only declared instructions.
gradient_source::Selected backward_input_recipe(const std::vector<Stage>& stages, const Submission& sub, size_t k) {
  const auto& stage = stages.at(k);
  auto selected = stage.gradient_inputs;
  if (auto* window = std::get_if<gradient_source::Window>(&selected); window && stage.kind == Kind::Epi) {
    for (const auto& term : stage.extras) {
      if (const auto* rows = std::get_if<gradient_source::StageRows>(&term.source)) {
        if (std::find(sub.stages.begin(), sub.stages.end(), rows->stage) != sub.stages.end())
          window->prologue = window->prologue || stages.at(size_t(rows->stage)).kind != Kind::Epi;
      } else {
        // A finished tensor: NPU rows of an earlier stage hold junk at the
        // padding rows; the prologue zeroes them, so they are read in place
        // instead of through a host copy (grad_rows).  Host rows are already
        // zero there: the identity prologue keeps them exact.
        window->prologue = true;
      }
    }
    for (const auto& input : window->inputs)
      if (const auto* identity = std::get_if<gradient_source::Identity>(&input))
        if (std::holds_alternative<gradient_source::Read>(identity->source)) window->prologue = true;
  }
  return selected;
}

struct DeferredProducer { int node; std::string engine; };
struct BatchStart {
  int after;
  std::string engine;
};
struct OptimizerStep {
  int node;
  std::vector<optimizer_execution::ParameterRequest> parameters;
  std::map<std::string, std::vector<int>> batches;
  std::string handler;
  std::vector<step_graph::Argument> writes;
  std::vector<optimizer_execution::Gradient> gradients;
  std::vector<optimizer_execution::FlatRequest> flat;
  std::vector<optimizer_execution::DenseRequest> dense;
};
// Bind graph-local versions once for either captured replay or a one-node
// plan. Sequence lookup is explicit and never runs tensor/graph input work.
template <class Sequence>
optimizer_execution::Invocation bind_optimizer(const OptimizerStep& step, const std::vector<DeferredProducer>& producers,
                                               Sequence&& sequence, std::shared_ptr<parameter_layout::Demands> packing,
                                               optimizer_execution::Origin origin) {
  optimizer_execution::Invocation invocation{step.handler, step.parameters, {}, step.writes, step.gradients,
                                             std::move(packing), origin};
  for (auto& parameter : invocation.parameters)
    for (auto* read : {&parameter.inputs.parameter, &parameter.inputs.first_moment, &parameter.inputs.second_moment})
      if (read->producer) read->producer = sequence(*read->producer);
  invocation.flat = step.flat;
  invocation.dense = step.dense;
  for (auto& parameter : invocation.flat)
    for (auto* read : {&parameter.inputs.parameter, &parameter.inputs.first_moment, &parameter.inputs.second_moment})
      if (read->producer) read->producer = sequence(*read->producer);
  for (auto& gradient : invocation.gradients) {
    if (auto* dw = std::get_if<optimizer_execution::DwGradient>(&gradient.source)) dw->producer = sequence(size_t(dw->producer));
    else if (auto* value = std::get_if<optimizer_execution::ValueGradient>(&gradient.source))
      value->producer = sequence(size_t(value->producer));
  }
  for (const auto& [engine, available_nodes] : step.batches) {
    std::vector<uint64_t> scope, available;
    for (const auto& producer : producers)
      if (producer.engine == engine) scope.push_back(sequence(size_t(producer.node)));
    for (int producer : available_nodes) available.push_back(sequence(size_t(producer)));
    invocation.batches.emplace(engine, deferred_batches::Demand(std::move(scope), std::move(available)));
  }
  return invocation;
}

struct Plan {
  std::shared_ptr<const execution_pipeline::Timeline> timeline;
  // Prepared metadata can outlive its cache entry during a nested flush.
  std::shared_ptr<const step_graph::Dataflow> dataflow;
  std::vector<value_views::Projection> value_parts;
  std::vector<channel_writes::Projection> channel_reads;
  std::vector<Stage> stages;
  std::vector<Submission> subs;
  std::vector<BatchStart> batch_starts;
  std::vector<DeferredProducer> deferred_producers;
  std::vector<OptimizerStep> optimizer_steps;
  std::vector<size_t> scalar_norms; // registered scalar reductions at their own read event
  flat_composite::Operations composite_operations;
  std::map<size_t,max_pool_plan::Operation> stripe_pools;
  std::map<size_t,step_graph::Read> tiled_pools;
  std::map<size_t,spatial_window::Geometry> spatial_convolutions, spatial_backwards;
  std::map<size_t,spatial_window::WeightGradient> spatial_weight_gradients;
  std::map<size_t,grouped_spatial::Geometry> grouped_forwards, grouped_backwards, grouped_weight_gradients;
  std::map<size_t,std::array<step_graph::Read,3>> tiled_pool_backwards;
  std::map<size_t,adaptive_pool::SweepPlan> adaptive_pools;
  std::map<size_t,adaptive_pool::SweepPlan> adaptive_float_pools;
  std::map<size_t,float_loss_plan::Operation> float_losses;
  std::map<size_t,size_t> compact_zeros;
  std::vector<size_t> threshold_backward_rows;
  std::map<size_t,bf16_mse_plan::Operation> bf16_mse_operations;
  std::vector<size_t> conv_biases;
  std::vector<size_t> bn_running_updates;
  std::map<size_t,scalar_fold_plan::Operation> scalar_folds;
  std::map<size_t,float_ce_plan::Operation> float_ce_operations;
  std::map<size_t,image_linear::Plan> image_linears;
  std::map<size_t,dense_linear::Logical> dense_linears;
  std::map<size_t,dense_linear::Backward> dense_backwards;
  std::map<size_t,std::pair<optimizer_execution::DenseGradient::Add,dense_linear::WeightLayout>> dense_adds;
  std::vector<dw_execution::Declaration> dw_declarations;
  std::vector<std::string> placement;  // per node
  std::vector<int> dropped;            // openers of submissions without an engine (plan_step reruns)
};

// Deferred kernels per node, before any job or state exists. Run counts depend
// on layouts and on selection at use, so each stays declared with a late count.
inline step_schedule::Declarations deferred_schedule(const Plan& plan) {
  step_schedule::Declarations declared;
  const auto add = [](step_schedule::Kernels& kernels, const program_partition::Requirement& needs) {
    kernels.emplace_back(needs, true);
  };
  const auto geometry = [&](step_schedule::Kernels& kernels, const dw_execution::Geometry& candidate) {
    if (const auto* native = std::get_if<dw_execution::Native>(&candidate)) add(kernels, native->work.needs);
  };
  for (const auto& dw : plan.dw_declarations) {
    auto& kernels = declared.producers[size_t(dw.node)].deferred;
    if (const auto* native = std::get_if<dw_execution::Native>(&dw.recipe)) {
      add(kernels, native->work.needs);
    } else if (const auto* pixel=std::get_if<dw_execution::Pixel>(&dw.recipe)) {
      add(kernels,pixel->work.needs);
    } else {
      const auto& transformed = std::get<dw_execution::Transformed>(dw.recipe);
      geometry(kernels, transformed.primary);
      if (transformed.stem) geometry(kernels, *transformed.stem);
      if (transformed.padded) geometry(kernels, *transformed.padded);
    }
  }
  for (const auto& step : plan.optimizer_steps) {
    auto& optimizer = declared.optimizers[size_t(step.node)];
    auto& kernels = optimizer.update;
    // Old device fields must be copied before preparation can claim dW.
    // This is potential layout work, not authority for an uncomputed value.
    if (!step.parameters.empty()) add(optimizer.before_claims, step.parameters.front().initial.needs);
    else if (!step.flat.empty()) add(optimizer.before_claims, program_stream::catalogue().select("adam", std::nullopt).needs);
    // Capture incoming P/M/V fields in private destination order before any
    // state preparation or producer claim can overwrite a shared source.
    if (!step.parameters.empty() || !step.flat.empty())
      add(optimizer.before_claims,program_stream::catalogue().select("parameter_pack",std::nullopt).needs);
    if (!step.parameters.empty() || !step.flat.empty())
      add(kernels,program_stream::catalogue().select("parameter_pack",std::nullopt).needs);
    for (const auto& parameter : step.parameters) add(kernels, parameter.initial.needs);
    // The flat arena runs the same Adam stage (its windows differ only in
    // stream arguments).
    if (!step.flat.empty()) add(kernels, program_stream::catalogue().select("adam", std::nullopt).needs);
    const auto pack=std::find_if(step.flat.begin(),step.flat.end(),[](const auto& parameter){return parameter.packing.has_value();});
    const auto field=std::find_if(step.flat.begin(),step.flat.end(),[](const auto& parameter){return parameter.fields.has_value();});
    if(std::any_of(step.parameters.begin(),step.parameters.end(),optimizer_execution::native_pack_supported))
      add(kernels,program_stream::catalogue().select("parameter_pack",std::nullopt).needs);
    else if(pack!=step.flat.end()) add(kernels,pack->packing->needs);
    else if(field!=step.flat.end()) add(kernels,*field->fields);
    if(!step.parameters.empty())
      add(kernels,program_stream::catalogue().select("conv_adam",std::nullopt).needs);
    if(std::any_of(step.flat.begin(),step.flat.end(),optimizer_execution::resident_four_request))
      add(kernels,program_stream::catalogue().select("conv4_adam",std::nullopt).needs);
    if(!step.dense.empty()) {
      add(kernels,program_stream::catalogue().select("adam",std::nullopt).needs);
      add(kernels,program_stream::catalogue().select("dense_adam",std::nullopt).needs);
    }
  }
  return declared;
}

// Batch timing is plan data, not a second schema scan in the executor.
// A consuming submission owns its batch. Otherwise start after the final
// producer has registered its work, preserving the last-dX barrier.
std::vector<DeferredProducer> plan_deferred_producers(const Graph& graph) {
  std::vector<DeferredProducer> producers;
  for (size_t i = 0; i < graph.size(); ++i)
    if (const auto* lowering = catalogue().find(graph[i].op); lowering && !lowering->deferred_batch.empty())
      producers.push_back({int(i), lowering->deferred_batch});
  return producers;
}
std::vector<BatchStart> plan_batch_starts(const std::vector<DeferredProducer>& producers,
                                        const std::vector<Submission>& submissions) {
  const auto& cat = catalogue();
  std::map<std::string, int> last;
  for (const auto& producer : producers) last[producer.engine] = producer.node;
  for (const auto& submission : submissions) {
    if (submission.stages.empty()) continue;
    const auto consumed = cat.consumed_batches.find(submission.executor);
    if (consumed != cat.consumed_batches.end())
      for (const auto& engine : consumed->second) {
        // A before-node consumer cannot own work registered at/after it.
        const auto producer = last.find(engine);
        if (producer != last.end() && producer->second < submission.start) last.erase(producer);
      }
  }
  std::vector<BatchStart> result;
  for (const auto& [engine, node] : last) result.push_back({node, engine});
  std::sort(result.begin(), result.end(), [](const auto& left, const auto& right) {
    return std::make_pair(left.after, left.engine) < std::make_pair(right.after, right.engine);
  });
  return result;
}

const Tensor* T(const Node& n, size_t i) {
  return i < n.args.size() && n.args[i].kind == Value::Tensor_ ? &n.args[i].t : nullptr;
}
bool ints_are(const Value& v, int64_t x) {
  if (v.kind != Value::Ints) return false;
  for (auto e : v.ints)
    if (e != x) return false;
  return true;
}
double num(const Value& v) { return v.kind == Value::Bool ? double(v.b) : v.num; }
std::optional<dw_execution::Native> native_dw_geometry(const Node& node) {
  const auto* gradient = T(node, 0);
  const auto* input = T(node, 1);
  const auto* weight = T(node, 2);
  if (node.args.size() < 10 || !gradient || !input || !weight || gradient->sizes.size() != 4 ||
      input->sizes.size() != 4 || weight->sizes.size() != 4 || gradient->dtype != "BFloat16" ||
      input->dtype != "BFloat16" || weight->dtype != "BFloat16" ||
      node.args[8].kind != Value::Scalar || num(node.args[8]) != 1 || node.args[9].kind != Value::Bools ||
      node.args[9].bools.size() != 3 || !node.args[9].bools[1]) return std::nullopt;
  for (size_t i : {size_t(3), size_t(4), size_t(5), size_t(7)})
    if (node.args[i].kind != Value::Ints || node.args[i].ints.size() != 2) return std::nullopt;
  const auto& stride = node.args[3].ints;
  if (stride[0] != stride[1] || !ints_are(node.args[4], 1) || !ints_are(node.args[5], 1) ||
      !ints_are(node.args[7], 0) || node.args[6].kind != Value::Bool || node.args[6].b) return std::nullopt;
  auto shape = [](const Tensor& tensor) {
    return dw_stream::Shape{tensor.sizes[0], tensor.sizes[1], tensor.sizes[2], tensor.sizes[3]};
  };
  return dw_execution::declare_native({shape(*input), shape(*gradient), shape(*weight), stride[0], 1, false},
                                      conv3x3w_strips, program_stream::catalogue());
}
std::optional<dw_operand_geometry::Choices> transformed_dw_operands(const Node& node) {
  const auto* gradient = T(node, 0);
  const auto* input = T(node, 1);
  const auto* weight = T(node, 2);
  if (node.args.size() < 10 || !gradient || !input || !weight || gradient->sizes.size() != 4 ||
      input->sizes.size() != 4 || weight->sizes.size() != 4 || weight->dtype != "BFloat16" ||
      node.args[8].kind != Value::Scalar || num(node.args[8]) != 1 || node.args[9].kind != Value::Bools ||
      node.args[9].bools.size() != 3 || !node.args[9].bools[1]) return std::nullopt;
  for (size_t i : {size_t(3), size_t(4), size_t(5)})
    if (node.args[i].kind != Value::Ints || node.args[i].ints.size() != 2) return std::nullopt;
  const auto& stride = node.args[3].ints;
  const auto& padding = node.args[4].ints;
  if (stride[0] != stride[1] || padding[0] != padding[1] || !ints_are(node.args[5], 1) ||
      node.args[6].kind != Value::Bool) return std::nullopt;
  const bool transposed = node.args[6].b;
  if (transposed && (node.args[7].kind != Value::Ints || node.args[7].ints.size() != 2 || !ints_are(node.args[7], 0)))
    return std::nullopt;
  auto shape = [](const Tensor& tensor) {
    return dw_operand_geometry::Shape{tensor.sizes[0], tensor.sizes[1], tensor.sizes[2], tensor.sizes[3]};
  };
  return dw_operand_geometry::plan(shape(*input), shape(*gradient), shape(*weight), stride[0], padding[0], transposed);
}

bool whole(const Tensor* t) {
  return t && t->sizes.size() == 4 && t->dtype == "BFloat16" && t->xdna && t->offset == 0 && contiguous(*t);
}
// A channel slice of a contiguous NCHW bf16 XDNA tensor (x[:, c0:c1]): its
// planes are contiguous, the batch stride is the base's. A conv packs it from
// the host when no stage made it (conv_reason; HostInputs copies it first).
bool channel_view(const Tensor* t) {
  if (!t || t->sizes.size() != 4 || t->dtype != "BFloat16" || !t->xdna || t->strides.size() != 4) return false;
  const int64_t plane = t->sizes[2] * t->sizes[3];
  return t->strides[3] == 1 && t->strides[2] == t->sizes[3] && t->strides[1] == plane &&
         t->strides[0] >= t->sizes[1] * plane && t->strides[0] % plane == 0;
}
// Channels a stage handoff can carry: 64 (narrow rows) or 128.
// TODO(step 5): C > 128 (several 128-channel blocks per stage), C < 64 (the
// image: a zero-padded chunk); revisit with those networks' census.
// One block of 64 / 128 channels, or C > 128 as 128-channel blocks
// (Grid::blocks; the stride-2 stages take one block only).
// Other counts are padded (Grid::pad: zero channels up to 64 / 128 / blocks).
bool single_block(int64_t c) { return c >= 1 && c <= 128; }
// The widest handoff: dense layers (a Linear as a 1x1 conv over 1x1 images)
// carry thousands of channels; convs read them in parts of <= 8 chunks.
// TODO(D1): VGG's 25088-wide classifier input; revisit with its census.
constexpr int64_t kMaxStageChannels = instruction_binding::kMaxWindowChannels;
bool width_ok(int64_t c) { return c >= 1 && (c <= 128 || (c + 127) / 128 * 128 <= kMaxStageChannels); }
bool per_channel(const Tensor* t, int64_t c) {
  return t && t->sizes.size() == 1 && t->sizes[0] == c && t->dtype == "BFloat16" && t->xdna;
}
// Any width: a grid wider than 64 reads its windows as 3 segments (conv_win_span).
bool grid_ok(const Tensor* t) { return whole(t) && width_ok(t->sizes[1]); }
bool same_grid(const Tensor& a, const Tensor& b) {
  return a.sizes.size() == 4 && b.sizes.size() == 4 && a.sizes[0] == b.sizes[0] && a.sizes[2] == b.sizes[2] &&
         a.sizes[3] == b.sizes[3];
}
std::string grid_of(const Tensor& t) {
  return std::to_string(t.sizes[0]) + "x" + std::to_string(t.sizes[2]) + "x" + std::to_string(t.sizes[3]);
}

// A KxK conv of few input channels (a stem): a 1x1 conv of its im2col at
// the output grid (im2col_input), input from outside.
bool im2col_node(const Node& n) {
  const auto *x = T(n, 0), *w = T(n, 1);
  if (!x || !w || x->dtype != "BFloat16" || w->dtype != "BFloat16" || x->sizes.size() != 4 || w->sizes.size() != 4 ||
      n.args.size() < 9 || num(n.args[6]) != 0 || num(n.args[8]) != 1 || !ints_are(n.args[5], 1)) {
    return false;
  }
  const int64_t k = w->sizes[2];
  return w->sizes[3] == k && k != 1 && k != 3 && x->sizes[1] == w->sizes[1] && x->sizes[1] * k * k <= 512 &&
         n.args[3].kind == Value::Ints && n.args[3].ints.size() == 2 && n.args[4].kind == Value::Ints &&
         n.args[4].ints.size() == 2 && whole(x) && width_ok(w->sizes[0]) &&
         (n.args[2].kind == Value::None || per_channel(&n.args[2].t, w->sizes[0]));
}
// A 4x4 stride-2 pad-1 transposed conv (the autoencoder's decoder): on its
// output grid, the 4 output phases as convs of its input (class 4: the
// stride-2 dX's phase convs, W_T as their weight), then the merge.
// TODO(step 5): an input of several blocks (a phase conv source per block),
// a BatchNorm after it (stats over the merged rows).
bool tconv_node(const Node& n) {
  const auto *x = T(n, 0), *w = T(n, 1);
  return x && w && x->dtype == "BFloat16" && w->dtype == "BFloat16" && w->sizes.size() == 4 && w->sizes[2] == 4 &&
         w->sizes[3] == 4 && n.args.size() >= 9 && num(n.args[6]) != 0 && ints_are(n.args[3], 2) &&
         ints_are(n.args[4], 1) && ints_are(n.args[5], 1) && ints_are(n.args[7], 0) && num(n.args[8]) == 1 && whole(x) &&
         x->sizes[1] == w->sizes[0] && single_block(w->sizes[0]) && width_ok(w->sizes[1]) &&
         (n.args[2].kind == Value::None || per_channel(&n.args[2].t, w->sizes[1]));
}

// Why the conv3x3w stages do not take forward conv n natively, without
// the im2col ("" when they do).
std::string native_conv_reason(const Node& n) {
  const auto *x = T(n, 0), *w = T(n, 1);
  if (!x || !w || x->dtype != "BFloat16") return "conv: not bf16";
  // 3x3 (pad 1), 1x1 (pad 0: the centre tap, tap class 1), or 4x4 stride 2
  // pad 1 (conv3x3w --kernel 4: its phases' 2x2 taps).
  const bool k1 = w->sizes.size() == 4 && w->sizes[2] == 1 && w->sizes[3] == 1;
  const bool k4 = w->sizes.size() == 4 && w->sizes[2] == 4 && w->sizes[3] == 4 && ints_are(n.args[3], 2);
  if (w->sizes.size() != 4 || ((w->sizes[2] != 3 || w->sizes[3] != 3) && !k1 && !k4)) {
    return "conv: kernel " + (w->sizes.size() == 4 ? std::to_string(w->sizes[2]) + "x" + std::to_string(w->sizes[3]) : "?");
  }
  const bool s2 = ints_are(n.args[3], 2);
  if (!ints_are(n.args[3], 1) && !s2) return "conv: stride";
  if (s2 && x->sizes.size()!=4) return "conv: stride-two rank";
  if (s2 && (x->sizes[2]%2 || x->sizes[3]%2) &&
      (k1 || k4 || !whole(x) || !conv_input_geometry::odd_phase_grid(x->sizes[0],x->sizes[2],x->sizes[3],w->sizes[1],w->sizes[0])))
    return "conv: stride 2 with odd sizes";
  if (!ints_are(n.args[4], k1 ? 0 : 1) || !ints_are(n.args[5], 1) || num(n.args[6]) != 0 || num(n.args[8]) != 1) {
    return "conv: padding/dilation/transposed/groups";
  }
  if (n.args[2].kind != Value::None && !per_channel(&n.args[2].t, w->sizes[0])) return "conv: bias not bf16 per channel";
  // A stride-2 input of several blocks: a phase run per block.
  if (!width_ok(w->sizes[1])) return "conv: cin " + std::to_string(w->sizes[1]);
  if (!width_ok(w->sizes[0])) return "conv: cout " + std::to_string(w->sizes[0]);
  // Ordinary K3 can read wider full-grid phases in resident row bands.
  // Its half grid then uses the existing wide direct-input windows.
  if (s2 && x->sizes[3] > kConv3x3wMaxWidth &&
      (k1 || k4 || x->sizes[3] > conv_input_geometry::kStride2MaxWidth || w->sizes[1]<128 || w->sizes[1]>512 ||
       w->sizes[1]%128 || w->sizes[0]<128 || w->sizes[0]>512 || w->sizes[0]%128 || !whole(x)))
    return "conv: stride 2 on width " + std::to_string(x->sizes[3]);
  if (!whole(x) && !channel_view(x)) return "conv: input not a whole NPU tensor";
  return "";
}
// Why the stages do not take forward conv n ("" when they do: natively, or
// as the 1x1 conv of its im2col).
std::string conv_reason(const Node& n) {
  if (tconv_node(n)) return "";
  auto why = native_conv_reason(n);
  return why.empty() || im2col_node(n) ? "" : why;
}
std::optional<spatial_window::Geometry> spatial_convolution(const Node& n,bool reverse) {
  const auto* x=T(n,0);const auto* w=T(n,reverse?2:1);
  if(n.args.size()<9 || !whole(x) || !whole(w) || x->sizes[1]!=w->sizes[reverse?0:1] ||
     x->sizes[1]>64 || w->sizes[reverse?1:0]>128 || n.args[5].ints.size()!=2 || num(n.args[6])!=0 || num(n.args[8])!=1)
    return std::nullopt;
  if (reverse) {
    if(n.args.size()<10 || n.args[9].kind!=Value::Bools || n.args[9].bools.size()!=3 || !n.args[9].bools[0])
      return std::nullopt;
  } else if(n.args[2].kind!=Value::None) {
    const auto* bias=T(n,2);
    if(!per_channel(bias,w->sizes[0]) || bias->offset || !step_graph::contiguous(*bias))return std::nullopt;
  }
  const auto k=w->sizes[2];
  if(k<1 || k>4 || w->sizes[3]!=k || n.args[3].ints.size()!=2 || n.args[4].ints.size()!=2)
    return std::nullopt;
  const auto s=n.args[3].ints[0],p=n.args[4].ints[0],d=n.args[5].ints[0];
  if(!ints_are(n.args[5],d) || (d!=1 && ((d!=2 && d!=4) || k!=3 || s!=1))) return std::nullopt;
  const auto last=(k-1)*d;
  if(s<1 || (reverse && s!=1) || !ints_are(n.args[3],s) || p<0 || p>last || !ints_are(n.args[4],p))return std::nullopt;
  spatial_window::Geometry shape{x->sizes[0],x->sizes[2],x->sizes[3],k,s,reverse?last-p:p,d};
  const auto recipe=spatial_window::make(shape,64,1<<20);
  if(!recipe || n.out.empty() || !n.out[0] || !whole(&*n.out[0])) return std::nullopt;
  const auto& out=n.out[0]->sizes;
  if(out[0]!=shape.batch || out[1]!=w->sizes[reverse?1:0] || out[2]!=recipe->out_height || out[3]!=recipe->out_width)
    return std::nullopt;
  return shape;
}
std::optional<grouped_spatial::Geometry> group_geometry(const Node& n,bool backward) {
  const size_t weight=backward?2:1,stride=3,groups=8;
  if(n.args.size()<=groups || num(n.args[6])!=0 || !ints_are(n.args[4],1) || !ints_are(n.args[5],1) ||
      n.args[stride].ints.size()!=2 || !ints_are(n.args[stride],n.args[stride].ints[0]) ||
      (!backward && n.args[2].kind!=Value::None)) return std::nullopt;
  const auto* x=T(n,backward?1:0);
  const auto* w=T(n,weight);
  const double count=num(n.args[groups]);
  if(!whole(x) || !whole(w) || x->sizes[0]!=1 || count<2 || count>x->sizes[1] || count!=std::floor(count))
    return std::nullopt;
  const grouped_spatial::Geometry geometry{x->sizes[2],x->sizes[3],x->sizes[1],int64_t(count),n.args[stride].ints[0]};
  if(!geometry.admits())return std::nullopt;
  const auto expected=geometry.weight();
  if(!std::equal(expected.begin(),expected.end(),w->sizes.begin()))return std::nullopt;
  const Tensor* y=backward?T(n,0):(!n.out.empty() && n.out[0]?&*n.out[0]:nullptr);
  if(!whole(y) || y->sizes!=std::vector<int64_t>{1,geometry.channels,geometry.out_height(),geometry.out_width()})
    return std::nullopt;
  if(backward && (n.args.size()<=9 || n.args[9].kind!=Value::Bools || n.args[9].bools.size()!=3))
    return std::nullopt;
  return geometry;
}
std::optional<spatial_window::WeightGradient> spatial_dw_geometry(const Node& n) {
  const auto* d=T(n,0);const auto* x=T(n,1);const auto* w=T(n,2);
  if(n.args.size()<10 || !whole(d) || !whole(x) || !whole(w) || x->sizes[1]!=32 || d->sizes[1]!=32 ||
     !ints_are(n.args[3],1) || n.args[5].ints.size()!=2 || num(n.args[6])!=0 || num(n.args[8])!=1 ||
     n.args[9].kind!=Value::Bools || n.args[9].bools.size()!=3 || !n.args[9].bools[1] ||
     n.out.size()<2 || !n.out[1] || !whole(&*n.out[1]))return std::nullopt;
  const auto k=w->sizes[2], dilation=n.args[5].ints[0];
  if(w->sizes[3]!=k || w->sizes[0]!=32 || w->sizes[1]!=32 || !ints_are(n.args[5],dilation) ||
     d->sizes[0]!=x->sizes[0] || d->sizes[0]<1) return std::nullopt;
  if(dilation!=1) {
    if(k!=3 || (dilation!=2 && dilation!=4) || !ints_are(n.args[4],dilation) || x->sizes!=d->sizes ||
       x->sizes[0]>2 || x->sizes[2]<8 || x->sizes[2]>32 || x->sizes[3]<8 || x->sizes[3]>32) return std::nullopt;
  } else if((k!=2 && k!=4) || !ints_are(n.args[4],0) || d->sizes[2]!=x->sizes[2]-k+1 ||
            d->sizes[3]!=x->sizes[3]-k+1 || d->sizes[0]>64 || d->sizes[2]<1 || d->sizes[3]<1 ||
            d->sizes[2]>4096/d->sizes[0]/d->sizes[3]) return std::nullopt;
  return spatial_window::WeightGradient{{32,32,k,k},dilation};
}
bool stride2(const Node& n) { return n.args.size() > 3 && ints_are(n.args[3], 2); }
// A 4x4 stride-2 pad-1 transposed conv backward whose dX the chain computes
// (FromDxT), one block of dY and of dX; the split moves each phase in
// MERGE_OBJ (256) element objects.
// The transposed conv's planned dW reads the phases of its dY (TransposedPhases,
// or PaddedPhases for a dY that is not whole 64-channel chunks): its dX stage
// writes them with the phase run instead of the split (TransposedSplit::phases).
// One dY block only, as the transposed dX stage.
bool transposed_dw_phases(const Node& n) {
  const auto operands = transformed_dw_operands(n);
  if (!operands || !std::holds_alternative<dw_operand_geometry::TransposedPhases>(operands->primary.transform)) return false;
  const int64_t c = operands->request.gradient[1];
  // The phase mode reads packed windows: no wide grid (conv3x3w.py: wide grids
  // are direct-input convs only), so a dY wider than 64 keeps the split.
  return c <= 128 && operands->request.gradient[3] + 2 <= dw_stream::kMaxPackedWp && (c % 64 == 0 || operands->padded) &&
         4 * dw_operand_geometry::padded_width(c) < dw_stream::kMaxDirectRowStride;
}
bool tconv_bwd_ok(const Node& n) {
  if (n.op != "aten::convolution_backward_overrideable." || n.args.size() < 10) return false;
  const auto *g = T(n, 0), *x = T(n, 1), *w = T(n, 2);
  return grid_ok(g) && grid_ok(x) && x->sizes[0] == g->sizes[0] && g->sizes[2] == 2 * x->sizes[2] &&
         g->sizes[3] == 2 * x->sizes[3] && w && w->sizes.size() == 4 && w->sizes[0] == x->sizes[1] &&
         w->sizes[1] == g->sizes[1] && w->sizes[2] == 4 && w->sizes[3] == 4 && w->dtype == "BFloat16" &&
         num(n.args[6]) != 0 && ints_are(n.args[3], 2) && ints_are(n.args[4], 1) && ints_are(n.args[5], 1) &&
         ints_are(n.args[7], 0) && num(n.args[8]) == 1 && n.args[9].kind == Value::Bools && n.args[9].bools.size() == 3 &&
         n.args[9].bools[0] && single_block(g->sizes[1]) && single_block(x->sizes[1]) &&
         x->sizes[0] * x->sizes[2] * x->sizes[3] * (g->sizes[1] <= 64 ? 64 : 128) % 256 == 0;
}
// A 3x3 / 1x1 / 4x4 (pad 1) stride-2 conv backward whose dX the chain
// computes (FromDx2: 4 phase convs on dY's grid, the merge, an identity conv
// with the epilogue).  The merge moves each phase in MERGE_OBJ (256) element
// objects.
bool split_fits(int64_t b,int64_t h,int64_t w,int64_t c);
bool conv_bwd_s2_ok(const Node& n) {
  if (n.op != "aten::convolution_backward_overrideable." || n.args.size() < 10) return false;
  const auto *g = T(n, 0), *x = T(n, 1), *w = T(n, 2);
  // dY and dX may be 128-channel blocks (the phase convs read dY's blocks as
  // sources; the phase convs and the merge run per dX block).
  if(!grid_ok(g) || !grid_ok(x) || !w || w->sizes.size()!=4 || x->sizes[0]!=g->sizes[0])return false;
  const bool odd=x->sizes[2]%2 || x->sizes[3]%2;
  const auto half=conv_input_geometry::half_ceil;
  const bool geometry=odd ? w->sizes[2]==3 && conv_input_geometry::odd_phase_grid(x->sizes[0],x->sizes[2],x->sizes[3],
      x->sizes[1],g->sizes[1]) : split_fits(x->sizes[0],x->sizes[2],x->sizes[3],x->sizes[1]);
  return geometry && half(x->sizes[2])==g->sizes[2] && half(x->sizes[3])==g->sizes[3] &&
         w->sizes[0] == g->sizes[1] && w->sizes[1] == x->sizes[1] && w->sizes[2] == w->sizes[3] &&
         (w->sizes[2] == 3 || w->sizes[2] == 1 || w->sizes[2] == 4) && w->dtype == "BFloat16" && ints_are(n.args[3], 2) &&
         ints_are(n.args[4], w->sizes[2] == 1 ? 0 : 1) && ints_are(n.args[5], 1) &&
         num(n.args[6]) == 0 && num(n.args[8]) == 1 && n.args[9].kind == Value::Bools && !n.args[9].bools.empty() &&
         // Phase streams and merge transfer padded64/128-channel blocks,
         // not the logical channel count of a narrow tensor.
         n.args[9].bools[0];
}
// A stride-2 dX the phase convs compute alone (FromDx2): a 1x1 only as
// the shortcut beside a 3x3 (s2_dx_pair), the phase weights take its
// centre tap there.  TODO: a lone 1x1 (phase (0, 0) only, the others 0).
bool conv_bwd_s2_alone_ok(const Node& n) { return conv_bwd_s2_ok(n) && T(n, 2)->sizes[2] != 1; }
// A stride-1 conv backward whose dX the chain computes: 3x3 pad 1, or 1x1
// pad 0 as a 3x3 with only the centre tap (the executor pads its weights:
// dx_taps; lab04's head).
bool conv_bwd_ok(const Node& n) {
  if (n.op != "aten::convolution_backward_overrideable." || n.args.size() < 10) return false;
  const auto *g = T(n, 0), *x = T(n, 1), *w = T(n, 2);
  if (!w || w->sizes.size() != 4) return false;
  const bool k1 = w->sizes[2] == 1 && w->sizes[3] == 1;
  return grid_ok(g) && grid_ok(x) && same_grid(*x, *g) && w->sizes[0] == g->sizes[1] &&
         w->sizes[1] == x->sizes[1] && ((w->sizes[2] == 3 && w->sizes[3] == 3) || k1) &&
         w->dtype == "BFloat16" && ints_are(n.args[3], 1) && ints_are(n.args[4], k1 ? 0 : 1) && ints_are(n.args[5], 1) &&
         num(n.args[6]) == 0 && num(n.args[8]) == 1 && n.args[9].kind == Value::Bools && !n.args[9].bools.empty() &&
         n.args[9].bools[0];
}

// A max pool's window (kernel k, stride, padding), from its node's arguments.
struct PoolShape {
  int64_t k = 0, s = 0, p = 0;
};
std::optional<PoolShape> pool_shape(const std::vector<Value>& a) {
  if (a.size() < 6 || a[1].ints.size() != 2 || a[1].ints[0] != a[1].ints[1] || !ints_are(a[4], 1) || num(a[5]) != 0) {
    return std::nullopt;
  }
  PoolShape ps{a[1].ints[0], a[1].ints[0], 0};
  if (!a[2].ints.empty()) {
    if (a[2].ints.size() != 2 || a[2].ints[0] != a[2].ints[1]) return std::nullopt;
    ps.s = a[2].ints[0];
  }
  if (a[3].ints.size() != 2 || a[3].ints[0] != a[3].ints[1]) return std::nullopt;
  ps.p = a[3].ints[0];
  return ps;
}
// The max mode's pools (conv3x3w --max: a window reduce over the conv's
// taps, in the submission's program): 2x2 stride 2, 3x3 stride 2 pad 1 on
// the split's phase rows, 3x3 stride 1 pad 1 on the rows themselves.
bool max_mode_shape(const PoolShape& ps) {
  return (ps.k == 2 && ps.s == 2 && ps.p == 0) || (ps.k == 3 && ps.s == 2 && ps.p == 1) ||
         (ps.k == 3 && ps.s == 1 && ps.p == 1);
}
// Whether the split moves a stride-2 input of batch b, h x w, c channels (its
// DMA moves 256-element pieces of each phase block).
bool split_fits(int64_t b, int64_t h, int64_t w, int64_t c) {
  return b * (h / 2) * (w / 2) * std::min<int64_t>(c <= 64 ? 64 : (c + 127) / 128 * 128, 128) % 256 == 0;
}
// Why the pool stage does not take max pool node n ("" when it does); *max:
// whether it runs as the max mode (else the 2x2 pool run, conv3x3w --pool,
// on its own program).
// A stride-2 max mode reads the split's half grid: one window row wide
// (conv3x3w MAX_WIDTH) even when the input grid is wider (vgg11_128's 128).
bool half_grid_fits(int64_t width) { return width % 2 == 0 && width / 2 <= kConv3x3wMaxWidth; }
// Several 128-channel blocks: the split moves each block and the max mode
// runs one stream per 64-channel chunk, so every block must be whole.
bool pool_blocks_ok(int64_t c) { return single_block(c) || c % 128 == 0; }
// TODO(step 5): 4x4 / other windows (tap tables), stride-1 widths past 96
// (segment windows); revisit with a network that has them.
std::string pool_reason(const Node& n, bool* max = nullptr) {
  const auto* x = T(n, 0);
  const auto ps = pool_shape(n.args);
  if (!ps || !max_mode_shape(*ps)) return "pool: window";
  if (!whole(x) || x->sizes[2] % 2 || x->sizes[3] % 2) return "pool: input not a whole even NPU grid";
  const bool by_max = ps->s == 1 || split_fits(x->sizes[0], x->sizes[2], x->sizes[3], x->sizes[1]);
  // The pool run (its own program) holds the full-grid window: W <= 96.
  const bool split_max = by_max && ps->s == 2;
  if (x->sizes[3] > 96 && !(split_max && half_grid_fits(x->sizes[3])))
    return "pool: width " + std::to_string(x->sizes[3]);
  if (!(by_max ? pool_blocks_ok(x->sizes[1]) : single_block(x->sizes[1])))
    return "pool: channels " + std::to_string(x->sizes[1]);
  if (!by_max && ps->k != 2) return "pool: sizes the split cannot move";
  if (max) *max = by_max;
  return "";
}
// t as channels [c0, c0 + c) of a whole contiguous 4-D tensor of its
// storage (a cat's backward slices its gradient so): c0, or -1.
int64_t channel_slice(const Tensor* t) {
  if (!t || t->sizes.size() != 4 || t->dtype != "BFloat16" || !t->xdna) return -1;
  const int64_t hw = t->sizes[2] * t->sizes[3];
  if (hw == 0 || t->strides[3] != 1 || t->strides[2] != t->sizes[3] || t->strides[1] != hw || t->strides[0] % hw ||
      t->offset % hw) {
    return -1;
  }
  const int64_t c0 = t->offset / hw;
  return c0 + t->sizes[1] <= t->strides[0] / hw ? c0 : -1;
}
// A nearest 2x upsample's backward (scales 2 or none).
bool up_bwd_ok(const Node& n) {
  if (n.op != "aten::upsample_nearest2d_backward." || n.args.size() < 5) return false;
  const auto& o = n.args[1];
  const auto& i = n.args[2];
  auto scale_ok = [&](const Value& v) { return v.kind == Value::None || num(v) == 2.0; };
  return o.kind == Value::Ints && i.kind == Value::Ints && o.ints.size() == 2 && i.ints.size() == 4 &&
         o.ints[0] == 2 * i.ints[2] && o.ints[1] == 2 * i.ints[3] && scale_ok(n.args[3]) && scale_ok(n.args[4]);
}

// The max pool backward of the forward pool stage's indices.
bool pool_bwd_ok(const Node& n) {
  if (n.op != "aten::max_pool2d_with_indices_backward." || n.args.size() < 8) return false;
  const auto *gy = T(n, 0), *x = T(n, 1);
  // The selects run on the half grid and the merge writes the full one, so
  // the full grid may be wide. 2x2: per 128-channel block its selects and
  // merge. TODO(step 5): 3x3 (pool3) over several blocks; its sums and
  // selects bind one block (bind_pool3). Revisit with such a network.
  const bool k2 = ints_are(n.args[2], 2);
  return grid_ok(gy) && grid_ok(x) && (single_block(x->sizes[1]) || (k2 && x->sizes[1] % 128 == 0)) &&
         gy->sizes[1] == x->sizes[1] &&
         x->sizes[0] == gy->sizes[0] && x->sizes[2] == 2 * gy->sizes[2] && x->sizes[3] == 2 * gy->sizes[3] &&
         (x->sizes[3] <= 96 || half_grid_fits(x->sizes[3])) && ints_are(n.args[5], 1) && num(n.args[6]) == 0 &&
         ((ints_are(n.args[2], 2) && (n.args[3].ints.empty() || ints_are(n.args[3], 2)) && ints_are(n.args[4], 0)) ||
          (ints_are(n.args[2], 3) && ints_are(n.args[3], 2) && ints_are(n.args[4], 1)));
}

// A parameter the optimizer engine steps (adam_engine::eligible, with the
// graph's metadata): a bf16 3x3 conv weight of multiples of 128 channels,
// its gradient and moments of the same shape, all whole NPU tensors.
bool optimizer_writable(const Tensor& t) {
  if(!t.xdna || t.dtype!="BFloat16")return false;
  if(!t.field_root)return contiguous(t) && t.offset==0;
  try {
    const state_field_view::View view{t.field_root->values,t.offset,t.sizes,t.strides};
    view.check_one_to_one();
    return true;
  } catch(const std::invalid_argument&) {return false;}
    catch(const std::overflow_error&) {return false;}
}
bool optimizer_param_ok(const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v) {
  auto ok = [&](const Tensor& t) {return optimizer_writable(t) && t.sizes==p.sizes;};
  // Exact G views remain declared candidates. Runtime must bind a finished
  // physical reader before noncontiguous G can bypass canonical host packing.
  const bool gradient=g.xdna && g.dtype=="BFloat16" && g.sizes==p.sizes;
  return ok(p) && gradient && ok(m) && ok(v) && p.sizes.size() == 4 && p.sizes[2] == 3 && p.sizes[3] == 3 &&
         adam_layout::native_state_supported(p.sizes[1],p.sizes[0]);
}
// A parameter of the flat arena: plain bf16 XDNA tensors of one shape.
bool optimizer_flat_ok(const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v) {
  auto ok = [&](const Tensor& t) {return optimizer_writable(t) && t.sizes==p.sizes;};
  if(!ok(p) || !ok(m) || !ok(v) || !g.xdna || g.dtype!="BFloat16" || g.sizes!=p.sizes) return false;
  int64_t values = 1;
  for (int64_t size : p.sizes) {
    if(size<=0 || values>std::numeric_limits<int64_t>::max()/size) return false;
    values*=size;
  }
  return values>0;
}

bool optimizer_plain(const Node& node) {
  return node.args.size() >= 15 && !num(node.args[11]) && !num(node.args[12]) &&
         node.args[13].kind == Value::None && node.args[14].kind == Value::None;
}

bool activation_slope_exact(const Node& node) {
  if(node.op.rfind("aten::leaky_relu",0)!=0) return true;
  if(node.args.size()<2 || (node.args[1].kind!=Value::Scalar && node.args[1].kind!=Value::Bool)) return false;
  const float slope=float(num(node.args[1]));
  uint32_t bits;
  std::memcpy(&bits,&slope,sizeof bits);
  // The prologue carries non-BF16-exact slopes as FP32. Its multiplier
  // flushes FP32 subnormals: retain the legacy BF16-exact domain, but do not
  // newly claim exactness for non-BF16-exact subnormal scalars.
  const uint32_t magnitude=bits&0x7fffffffu;
  return magnitude<0x7f800000u && ((bits&0xffffu)==0 || magnitude>=0x00800000u);
}

// A consumer requiring a value, rather than a prologue, must have a completed
// producer. Exact list reads keep mutations and shared-storage views distinct.
std::set<size_t> optimizer_gradient_writers(const Graph& graph,const step_graph::Dataflow& flow) {
  std::set<size_t> writers;
  for(size_t node=0;node<graph.size();++node) {
    const auto& op=graph[node];
    const auto* lowering=catalogue().find(op.op);
    if(!lowering || lowering->check!="optimizer" || !optimizer_plain(op)) continue;
    if(std::any_of(op.args.begin(),op.args.begin()+4,[](const auto& value){return value.kind!=Value::List;})) continue;
    const size_t count=std::min({op.args[0].list.size(),op.args[1].list.size(),op.args[2].list.size(),op.args[3].list.size()});
    for(size_t parameter=0;parameter<count;++parameter) {
      const auto at=[&](size_t argument)->const Value&{return op.args[argument].list[parameter];};
      if(at(0).kind!=Value::Tensor_ || at(1).kind!=Value::Tensor_ ||
         at(2).kind!=Value::Tensor_ || at(3).kind!=Value::Tensor_) continue;
      if(!optimizer_param_ok(at(0).t,at(1).t,at(2).t,at(3).t) &&
         !optimizer_flat_ok(at(0).t,at(1).t,at(2).t,at(3).t)) continue;
      const auto* read=flow.read(node,1,{parameter});
      if(read && read->producer) writers.insert(*read->producer);
    }
  }
  return writers;
}

// Concrete consumers need the values of their expression inputs, not a
// flattened transform of their leaves. Follow recorded reads backwards, so
// aliases, list elements and mutations retain the version read at each event.
// This only demands materialization; each producer's ordinary lowering still
// decides support (unknown operations are not made into executable recipes).
std::set<size_t> expression_writers(const Graph& graph,const step_graph::Dataflow& flow,
                                    const std::set<size_t>& required={}) {
  auto writers=optimizer_gradient_writers(graph,flow);
  writers.insert(required.begin(),required.end());
  std::vector<size_t> pending(writers.begin(),writers.end());
  auto demand=[&](const step_graph::Read& read) {
    if(read.producer && writers.insert(*read.producer).second) pending.push_back(*read.producer);
  };
  const auto inputs=[&](size_t node,const std::vector<size_t>& arguments) {
    for(const auto& read:flow.reads.at(node))
      if(std::find(arguments.begin(),arguments.end(),read.argument.index)!=arguments.end()) demand(read);
  };
  for(size_t node=0;node<graph.size();++node)
    if(const auto* lowering=catalogue().find(graph[node].op)) {
      inputs(node,lowering->completed_inputs);
      // Conditional dW gradient completion is resolved after placement:
      // requesting dX alone does not prove publication of its input sum.
    }
  for(size_t next=0;next<pending.size();++next) {
    const size_t node=pending[next];
    const auto& op=graph.at(node);
    if(const auto* lowering=catalogue().find(op.op)) inputs(node,lowering->value_dependencies);
    if(const auto alias=catalogue().value_dependencies.find(op.op); alias!=catalogue().value_dependencies.end())
      inputs(node,alias->second);
    if(const auto view=catalogue().value_views.find(op.op); view!=catalogue().value_views.end())
      inputs(node,{std::visit([](const auto& rule){return rule.input;},view->second)});
    // Concrete catalogue stages publish results already; do not force copies
    // of their legal input prologues merely because their result is demanded.
  }
  return writers;
}

constexpr std::string_view kAdamDeviceBookkeeping="scalar bookkeeping: fused Adam step";
constexpr auto kUnclaimedGradientSum = "add: a gradient sum its backward reader takes";

Plan plan_pass(const Graph& g, const std::unordered_set<int>& banned, const step_graph::Dataflow& dataflow,
               const row_initialization::ReadyParents& ready_parents,std::set<size_t>& required) {
  Plan p;
  const int nn = int(g.size());
  const auto demanded_writers=expression_writers(g,dataflow,required);
  required=demanded_writers;
  p.placement.assign(size_t(nn), "");
  const auto& reads = dataflow.reads;
  std::unordered_set<int64_t> adam_device_counters;
  for(size_t event=0;event<g.size();++event) {
    const auto& node=g[event];
    if(node.op!="aten::_fused_adam_." && node.op!="aten::_fused_adamw_.")continue;
    for(const auto& read:reads.at(event))
      if(read.argument.index==5 && read.argument.elements.size()==1 && read.view.sid>=0 &&
         read.view.xdna && read.view.dtype=="Float" && read.view.sizes.empty() && !read.view.offset)
        adam_device_counters.insert(read.view.sid);
  }
  std::map<int64_t,std::vector<dense_linear::WeightLayout>> dense_uses;
  std::map<int64_t,std::array<size_t,2>> dense_bias_votes;
  for(size_t event=0;event<g.size();++event) {
    const auto& node=g[event];
    const bool backward=node.op=="xdna::_dense_linear_backward.";
    if(!backward && node.op!="xdna::_dense_linear.")continue;
    const auto* root=dataflow.read(event,backward?2:3);
    if(!root || root->view.sid<0 || root->view.sizes.size()!=2)continue;
    const auto s=backward?3u:4u;
    if(node.args.size()<=(backward?3u:6u) || node.args[s].kind!=Value::Ints)continue;
    const bool folded=backward?!node.args[s].ints.empty():node.args[6].b;
    try {
      dense_uses[root->view.sid].emplace_back(root->view.sizes[1],root->view.sizes[0],
          dense_linear::Logical::projection(node.args[s].ints,folded));
      if(!backward && node.args[5].kind==Value::Scalar && node.args[5].num==0)
        ++dense_bias_votes[root->view.sid][dataflow.read(event,2) != nullptr];
    } catch(const std::invalid_argument&) {} catch(const std::overflow_error&) {}
  }
  // A compact weight's cached Dense P order from an earlier flush's consumer.
  const auto cached_dense=[](const Tensor& root)->std::optional<dense_linear::WeightLayout> {
    const auto& d=root.dense_weight_order;
    if(d.size()!=4 || root.sizes.size()!=2 || d[0]!=root.sizes[1] || d[1]!=root.sizes[0])return std::nullopt;
    std::optional<pixel_columns::Layout> fold;
    if(d[2] || d[3])fold.emplace(d[2],d[3]);
    return dense_linear::WeightLayout(d[0],d[1],fold);
  };
  const auto dense_order=[&](const Tensor& root,const dense_linear::WeightLayout& requested) {
    if(root.field_root && root.field_root->dense_k)
      return std::get<state_fields::Dense>(state_field_reads::root_order(*root.field_root));
    const auto found=dense_uses.find(root.sid);
    if(found!=dense_uses.end() && !found->second.empty())return dense_linear::canonical_weight(found->second);
    if(const auto cached=cached_dense(root))return *cached;
    return requested;
  };
  const auto& writes = dataflow.writes;
  const auto& fresh = dataflow.fresh;
  auto tensors = [](const Value& value, auto&& visit) {
    std::vector<size_t> elements;
    step_graph::tensor_leaves(value, elements, [&](const Tensor& tensor, const std::vector<size_t>&) { visit(tensor); });
  };
  // Compatibility form matching still asks by storage. Placement and value
  // lowering retain exact argument identities through Dataflow::read.
  auto read_of = [&](int i, const Tensor* t) -> const step_graph::Read* {
    for (const auto& read : reads[size_t(i)])
      if (t && read.view.sid == t->sid) return &read;
    return nullptr;
  };
  auto producer_of = [&](int i, const Tensor* t) {
    const auto* read = read_of(i, t);
    return read ? read->writer() : -1;
  };
  std::vector<int> stage_of(static_cast<size_t>(nn), -1);
  // The stage whose node made t whole as its output j (default 0).
  // ... or the in-place activation stage that wrote it last.
  // A contiguous clone (lab04's `x_in = x.clone()`) is its input's value as
  // the clone read it: a stage reading it links to that value's stage. Reads
  // are per node, so a later in-place write of the source (the reason for the
  // clone) does not change what the clone's read names. The clone node
  // itself stays a host node, a lazy alias (clone_xdna), for host readers.
  auto clone_source = [&](int pr, const Tensor* t) -> const Tensor* {
    const auto& cn = g[size_t(pr)];
    if (cn.op != "aten::clone." || !T(cn, 0) || cn.args.size() < 2) return nullptr;
    const auto& format = cn.args[1];  // c10::MemoryFormat: 0 contiguous, 1 preserve
    if (format.kind != Value::None && (format.kind != Value::Scalar || (num(format) != 0 && num(format) != 1))) return nullptr;
    auto f = fresh.find(t->sid);
    return f != fresh.end() && f->second.first == pr && f->second.second == 0 ? T(cn, 0) : nullptr;
  };
  auto from = [&](int i, const Tensor* t, int j = 0) {
    if (!whole(t)) return -1;
    int pr = producer_of(i, t);
    while (pr >= 0 && j == 0) {
      const auto* source = clone_source(pr, t);
      if (!source || !whole(source)) break;
      i = pr;
      t = source;
      pr = producer_of(i, t);
    }
    if (pr < 0) return -1;
    auto f = fresh.find(t->sid);
    if (f != fresh.end() && f->second.first == pr && f->second.second == j) return stage_of[size_t(pr)];
    const auto& pn = g[size_t(pr)];
    if (catalogue().in_place.count(pn.op) && T(pn, 0) && T(pn, 0)->sid == t->sid) {
      return stage_of[size_t(pr)];
    }
    // An out= overload's result (tanh.out writes its out argument): output j
    // of its producer through the aliased write.
    if (const auto* read = read_of(i, t))
      if (const auto output = dataflow.output(*read); output && int(*output) == j) return stage_of[size_t(pr)];
    return -1;
  };
  auto kind_of = [&](int s) { return s < 0 ? -1 : int(p.stages[size_t(s)].kind); };
  // Unary stages exporting from conv stage s.
  auto exports_of = [&](int s) {
    return std::count_if(p.stages.begin(), p.stages.end(), [&](const Stage& x) { return x.kind == Kind::Unary && x.src == s; });
  };
  std::map<std::string, int> open;  // program + grid -> submission

  // What stage s reads from outside its links: (reader node, operand).
  auto outside_reads = [&](const Stage& st) {
    std::vector<gradient_source::Read> r;
    for (int argument : stage_reads::external_arguments(catalogue().read_rules.at(kKindNames[int(st.kind)]), {st.src, st.src2}))
      r.push_back({st.node, argument});
    if (st.mask) {
      r.push_back(st.mask->read());
      if (const auto buffer=st.mask->buffer_read()) r.push_back(*buffer);
    }
    if (st.row_init) {
      if (const auto* recipe = std::get_if<row_initialization::Copy>(&*st.row_init)) {
        const auto& init=recipe->write;
        if (st.src < 0) r.push_back({st.node, int(init.copy.source.index)});
        // Nonzero bases and later assignments read the completed predecessor.
        // A first zero-based copy needs only its zero version, not zero pixels.
        // Whole overwrites need no old pixels, but their destination allocation
        // must exist before whole-storage preflight, just as for constant fills.
        if (init.reads_previous_rows() || init.whole_target()) r.push_back({st.node,int(init.copy.target.index)});
      } else {
        const auto& fill=std::get<row_initialization::Constant>(*st.row_init);
        // Preflight needs the preceding writer's real allocation, not its
        // pixels. A fresh deferred target cannot be checked at that writer's
        // submission start. Keep this storage dependency until allocation
        // promises can replace the live whole-storage check.
        r.push_back({st.node,int(fill.target.argument.index)});
        if (const auto* uniform=std::get_if<row_initialization::UniformOperands>(&fill.scalar))
          for (const auto& input:uniform->inputs) r.push_back({st.node,int(input.argument.index)});
      }
    }
    for (const auto& read : gradient_source::external_reads(st.gradient_inputs, st.extras))
      r.push_back(read);
    return r;
  };
  // Stage s (not yet in p.stages) joins submission k, or opens one.  Links
  // that must be local (in the same submission) are given in must_local.
  // family: "fwd" or "bwd" (the chain executor that runs it); needs: the
  // fragments the stage adds to its submission.
  auto place = [&](Stage st, const std::string& family, const std::string& grid,
                   const std::vector<int>& must_local, unsigned needs = 0) -> int {
    st.results = backward_results::compose(st.result_recipe, st.extras, st.sum_adds);
    std::string key = family + "/" + grid;
    auto it = open.find(key);
    // st with its links into other submissions dropped (they read the
    // finished tensor instead).
    auto local_to = [&](int k) {
      Stage e = st;
      for (int* l : {&e.src, &e.src2})
        if (*l >= 0 && p.stages[size_t(*l)].sub != k) *l = -1;
      return e;
    };
    // Replacing work must run before the original node releases its inputs.
    const int start = backward_results::before_node(st.node, st.results);
    // Every outside read is written before a submission starting at `at`
    // (by an earlier node or an earlier submission). A stage replacing an
    // early node's result starts there: an act backward of a stride-2 block
    // whose 1x1 shortcut's conv backward is recorded before the main path's
    // (Down: c2(...) + ds(h): autograd runs the later-created branch first)
    // starts before the submission making its dY. Placed anyway, it read
    // that dY through a nested flush that ran the dY's stages per op, and
    // their own submission then found its nodes finished.
    // TODO(B4): run such a stage on the NPU too: retain the replaced node's
    // operands until the later start (the node then runs its dW first).
    // Cost: the block input's act and BN backward run on the host each step
    // for blocks written main + shortcut. Revisit: a zoo or lab model with
    // that order (resnet18 records the main path first).
    auto ready_at = [&](const Stage& e, int at, int own) {
      for (const auto& read : outside_reads(e)) {
        const auto* r = dataflow.read(size_t(read.reader), size_t(read.operand));
        if (!r) continue;
        if (r->writer() < 0) {
          if (r->view.pending) return false;
          continue;
        }
        const auto* producer=catalogue().find(g[size_t(r->writer())].op);
        if (producer && producer->deferred_output && dataflow.output(*r)==producer->deferred_output) {
          // A deferred result is registered at its original node event, not
          // when an earlier submission publishes another output (such as dX).
          // A consumer prefix may bind it only after that registration.
          if (r->writer()>=at) return false;
          continue;
        }
        const int ps = stage_of[size_t(r->writer())];
        if (ps >= 0 && p.stages[size_t(ps)].sub == own) return false;  // an unlinked read of its own submission
        if (ps >= 0 ? p.subs[size_t(p.stages[size_t(ps)].sub)].start >= at : r->writer() >= at) return false;
      }
      return true;
    };
    auto can_join = [&](int k) {
      const auto& sub = p.subs[size_t(k)];
      if (sub.start > start) return false;
      for (int l : must_local)
        if (l < 0 || p.stages[size_t(l)].sub != k) return false;
      const Stage e = local_to(k);
      if (!ready_at(e, sub.start, k)) return false;
      // Initializers publish at their original node events. A later direct
      // alias result must not publish first and then be overwritten by them.
      for (int earlier : sub.stages) {
        const auto& initialization = p.stages[size_t(earlier)].row_init;
        if (!initialization) continue;
        const int64_t storage = row_initialization::view(*initialization).sid;
        for (const auto& write : writes[size_t(st.node)])
          if (write.view.sid == storage) return false;
      }
      // No other node between the start and this stage writes what it reads,
      // or what it writes: an out= target (Normalize's sub_ into the clone
      // recorded just before it) publishes at the submission's results, so a
      // host node making that storage later would overwrite the result, or
      // find the storage not yet allocated.
      std::unordered_set<int64_t> rd;
      for (const auto& read : outside_reads(e))
        if (const auto* r = dataflow.read(size_t(read.reader), size_t(read.operand))) rd.insert(r->view.sid);
      // Act is a logical prologue only: it has no output allocation or
      // results publication in the executor, and its alias mutation still
      // executes at the original node event. A clone creating that target
      // before the event therefore is not an early-publication conflict.
      // Materialized activation copies are Add stages and keep this barrier.
      if (st.kind != Kind::Act)
        for (const auto& write : writes[size_t(st.node)]) rd.insert(write.view.sid);
      for (int i = sub.start; i < st.node; ++i) {
        if (stage_of[size_t(i)] >= 0) continue;
        for (const auto& write : writes[size_t(i)])
          if (rd.count(write.view.sid)) return false;
      }
      return true;
    };
    int k = -1;
    // The submission of its local links when the grid's open one is a later
    // submission: a pure stage the lazy graph records after the backward
    // (lab04's L1 sgn of the forward difference) joins its producer's.
    const int linked = must_local.empty() || must_local[0] < 0 ? -1 : p.stages[size_t(must_local[0])].sub;
    const bool linked_ok = linked >= 0 && (it == open.end() || it->second != linked) &&
                           p.subs[size_t(linked)].executor == family && p.subs[size_t(linked)].grid == grid &&
                           std::all_of(must_local.begin(), must_local.end(),
                                       [&](int l) { return l >= 0 && p.stages[size_t(l)].sub == linked; });
    if (it != open.end() && can_join(it->second)) {
      k = it->second;
    } else if (linked_ok && can_join(linked)) {
      k = linked;
    } else {
      // A new submission at this node; local links cannot cross into it.
      if (!must_local.empty()) return -1;
      if (!ready_at(local_to(-1), start, -1)) return -1;
      k = int(p.subs.size());
      p.subs.push_back({grid, family, "", 0, start, {}});
      open[key] = k;
    }
    st = local_to(k);
    st.sub = k;
    p.subs[size_t(k)].needs |= needs;
    const int s = int(p.stages.size());
    p.stages.push_back(st);
    p.subs[size_t(k)].stages.push_back(s);
    stage_of[size_t(st.node)] = s;
    return s;
  };

  // Backward helpers.  The stage that made conv backward c's dY: a
  // BatchNorm backward's dz, or a skip sum (the dY of a conv between blocks
  // without BatchNorm, e.g. a channel transition), or an act backward's
  // epilogue rows (conv-relu nets without BatchNorm: VGG, lab04's perceptual
  // loss; run_epilogue_dx_hw.py).
  auto dz_of = [&](int c) {
    if (!conv_bwd_ok(g[size_t(c)])) return -1;
    const int b = from(c, T(g[size_t(c)], 0));
    return kind_of(b) == int(Kind::BnB) || kind_of(b) == int(Kind::Sum) || kind_of(b) == int(Kind::Epi) ? b : -1;
  };
  std::unordered_set<int> fused_adds;
  // a + b with alpha 1. Autograd accumulates a gradient in place (add_) when
  // it owns the buffer (a clone's identity backward hands it its input
  // gradient): the same sum, written into a (from() follows that write).
  auto unit_sum = [&](const Node& an) {
    return (an.op == "aten::add.Tensor" || an.op == "aten::add_.Tensor") && an.args.size() >= 3 && num(an.args[2]) == 1.0;
  };
  auto skip_add = [&](int a, Stage& st) {
    const auto& an = g[size_t(a)];
    if (!unit_sum(an)) return false;
    for (size_t u : {0, 1}) {
      const auto* tu = T(an, u);
      const auto* tv = T(an, 1 - u);
      if (!whole(tu) || !whole(tv)) continue;
      auto fu = fresh.find(tu->sid);
      const int e = from(a, tv);
      if (fu == fresh.end() || fu->second.second != 0 || producer_of(a, tu) != fu->second.first ||
          kind_of(e) != int(Kind::Epi)) {
        continue;
      }
      if (int b = dz_of(fu->second.first); b >= 0) {
        st.conv = fu->second.first;
        st.dz = b;
        st.skip = e;
        st.add = a;
        auto inputs = gradient_source::dense(b, false, gradient_source::dx_operands(fu->second.first));
        inputs.inputs.push_back(gradient_source::Identity{gradient_source::StageRead{{e, 0}, false}});
        st.gradient_inputs = std::move(inputs);
        st.result_recipe.sources = {{st.conv, LazyResult::ConvDx}};
        return true;
      }
    }
    return false;
  };
  // An add of a 3x3 and a 1x1 stride-2 conv backward's dX of one input (the
  // downsample block's input gradient): st.conv the 3x3, conv2 the 1x1.
  // Autograd sums them in place (add_ into the first dX) or not (add).
  // Plan B2: the gradient t (read by node r) as a sum of terms, sorted and
  // joined by "+": dx (a conv's dX whose dY is a BatchNorm-backward or sum
  // stage), rows (a dX or upsample backward a Dx / Up stage computes), up (an
  // upsample backward of a conv's dX), dx2 / dx2_1x1 (a stride-2 conv's dX,
  // 3x3 / 1x1), dxt (a transposed conv's dX), pool (a pool backward), stage
  // (an act-backward stage's gradient), outside (anything else).  Adds of
  // alpha 1 split into their operands.
  std::function<void(int, int, const Tensor*, gradient_source::Sum&)> decompose =
      [&](int r, int operand, const Tensor* t, gradient_source::Sum& out) {
        const int c = t ? producer_of(r, t) : -1;
        if (c < 0) return out.terms.push_back({"outside", r, operand});
        const auto& cn = g[size_t(c)];
        auto ft = fresh.find(t->sid);
        const bool out0 = ft != fresh.end() && ft->second == std::make_pair(c, 0);
        // An add a stage computes is a finished term (a sum stage's rows; a
        // forward add stage's output, e.g. after a lone backward product):
        // read, not recomputed or claimed as a lazy add.
        const bool add = (cn.op == "aten::add.Tensor" || cn.op == "aten::add_.Tensor") && cn.args.size() >= 3 &&
                         num(cn.args[2]) == 1.0 && T(cn, 0) && T(cn, 1) && T(cn, 0)->sizes == T(cn, 1)->sizes &&
                         whole(t) && stage_of[size_t(c)] < 0;
        if (add) {
          out.adds.push_back(c);
          decompose(c, 0, T(cn, 0), out);
          decompose(c, 1, T(cn, 1), out);
          return;
        }
        const int k = kind_of(stage_of[size_t(c)]);
        if (out0 && (k == int(Kind::Dx) || k == int(Kind::Up) || k == int(Kind::Sum))) return out.terms.push_back({"rows", r, operand});
        if (out0 && cn.op == "aten::convolution_backward_overrideable.") {
          if (dz_of(c) >= 0) return out.terms.push_back({"dx", r, operand});
          // No backward stage behind its dY (a loss gradient): the dX of the
          // finished tensor (gradient_source::Dense with no stage).
          if (conv_bwd_ok(cn) && whole(T(cn, 0))) return out.terms.push_back({"dx_outside", r, operand});
          if (conv_bwd_s2_alone_ok(cn)) return out.terms.push_back({"dx2", r, operand});
          if (conv_bwd_s2_ok(cn)) return out.terms.push_back({"dx2_1x1", r, operand});
          if (tconv_bwd_ok(cn)) return out.terms.push_back({"dxt", r, operand});
        }
        if (out0 && up_bwd_ok(cn)) return out.terms.push_back({"up", r, operand});
        if (!p.stripe_pools.count(size_t(c)) && pool_bwd_ok(cn) && !cn.out.empty() && cn.out[0] && cn.out[0]->sid == t->sid)
          return out.terms.push_back({"pool", r, operand});
        if (k == int(Kind::Epi)) return out.terms.push_back({"stage", r, operand});
        out.terms.push_back({"outside", r, operand});
      };
  auto gradient_sum = [&](int r, int operand, const Tensor* t) {
    gradient_source::Sum sum;
    sum.root = gradient_source::Read{r, operand};
    decompose(r, operand, t, sum);
    return sum;
  };
  auto gradient_terms = [&](int r, int operand, const Tensor* t) {
    return gradient_source::form_key(gradient_sum(r, operand, t).terms);
  };
  auto s2_dx_pair = [&](int a, Stage& st) {
    if (a < 0) return false;
    const auto& an = g[size_t(a)];
    if ((an.op != "aten::add.Tensor" && an.op != "aten::add_.Tensor") || an.args.size() < 3 || num(an.args[2]) != 1.0) {
      return false;
    }
    int cv[2] = {-1, -1};
    for (size_t u : {0, 1}) {
      const auto* t = T(an, u);
      if (!whole(t)) return false;
      const int c = producer_of(a, t);  // its writer before the add
      if (c < 0 || !conv_bwd_s2_ok(g[size_t(c)]) || g[size_t(c)].out.empty() || !g[size_t(c)].out[0] ||
          g[size_t(c)].out[0]->sid != t->sid) {
        return false;
      }
      cv[u] = c;
    }
    const auto k = [&](int c) { return T(g[size_t(c)], 2)->sizes[2]; };
    if (k(cv[0]) == 1) std::swap(cv[0], cv[1]);
    if (k(cv[0]) != 3 || k(cv[1]) != 1 || !same_grid(*T(g[size_t(cv[0])], 0), *T(g[size_t(cv[1])], 0))) return false;
    st.conv = cv[0];
    st.conv2 = cv[1];
    st.add = a;
    st.result_recipe.sources = {{cv[0], LazyResult::ConvDx}, {cv[1], LazyResult::ConvDx}, {a, LazyResult::Add}};
    return true;
  };
  auto phase_inputs = [&](int convolution, int shortcut = -1) {
    std::optional<gradient_source::DxOperands> extra;
    if (shortcut >= 0) extra = gradient_source::dx_operands(shortcut);
    return gradient_source::identity(
        {gradient_source::Merged{gradient_source::PhaseDx{gradient_source::dx_operands(convolution), extra,
                                                         T(g[size_t(convolution)], 2)->sizes[2]}}}, true);
  };
  // Whether add node a is read by a LeakyReLU backward later (that stage then
  // takes the sum as FromSkip).
  // An in-place sum (add_) is read through its self argument; the chain does
  // not write self, so its act backward must be self's only later reader.
  auto read_by_act_bwd = [&](int a) {
    const auto& an = g[size_t(a)];
    const bool inplace = !an.out_alias.empty() && an.out_alias[0] >= 0;
    const Tensor* out = inplace ? T(an, size_t(an.out_alias[0])) : an.out.empty() || !an.out[0] ? nullptr : &*an.out[0];
    if (!out) return false;
    bool read = false;
    for (int i = a + 1; i < nn; ++i) {
      const bool act_bwd = (g[size_t(i)].op == "aten::leaky_relu_backward." || g[size_t(i)].op == "aten::threshold_backward.") &&
                           producer_of(i, T(g[size_t(i)], 0)) == a && T(g[size_t(i)], 0)->sid == out->sid;
      if (act_bwd) read = true;
      else if (inplace && read_of(i, out)) return false;
    }
    return read;
  };

  // Whether node i's output 0 is read as a channel slice (a cat's backward).
  // Add i (alpha 1, in place or not) of two whole finished gradient terms
  // (an act backward stage's rows, a Dx / Up / Sum stage's rows, or outside
  // tensors), at least one a stage's, whose result only conv backwards
  // (conv_bwd_ok) read as their dY: an extras-only Epi stage summing them.
  auto conv_dy_sum = [&](int i, Stage& st, std::vector<int>& locals) {
    const auto& n = g[size_t(i)];
    if (!unit_sum(n) || !grid_ok(T(n, 0)) || !grid_ok(T(n, 1)) || T(n, 0)->sizes != T(n, 1)->sizes) return false;
    const bool inplace = n.op == "aten::add_.Tensor";
    const auto* value = inplace ? T(n, 0) : (!n.out.empty() && n.out[0] ? &*n.out[0] : nullptr);
    if (!value) return false;
    bool read = false;
    for (int j = i + 1; j < nn; ++j)
      for (size_t a = 0; a < g[size_t(j)].args.size(); ++a) {
        bool reads = false;
        tensors(g[size_t(j)].args[a], [&](const Tensor& t) { reads = reads || (t.sid == value->sid && producer_of(j, &t) == i); });
        if (!reads) continue;
        if (a != 0 || !conv_bwd_ok(g[size_t(j)]) || !whole(T(g[size_t(j)], 0))) return false;
        read = true;
      }
    if (!read) return false;
    gradient_source::Sum sum;
    for (int u : {0, 1}) decompose(i, u, T(n, size_t(u)), sum);
    int local = 0;
    std::vector<gradient_source::Finished> extras;
    locals.clear();
    for (const auto& term : sum.terms) {
      if (term.kind != "stage" && term.kind != "rows" && term.kind != "outside") return false;
      const auto* t = T(g[size_t(term.reader)], size_t(term.operand));
      if (!whole(t)) return false;
      const int pr = producer_of(term.reader, t);
      const int ps = term.kind == "outside" || pr < 0 ? -1 : stage_of[size_t(pr)];
      extras.push_back(gradient_source::finished(term.reader, term.operand, ps, 0));
      if (ps >= 0) { ++local; locals.push_back(ps); }
    }
    if (!local || extras.size() < 2) return false;
    st = Stage();
    st.kind = Kind::Epi;
    st.node = i;
    st.legacy_gradient = "out";
    st.gradient_inputs = gradient_source::Window{};
    st.extras_only = true;
    st.extras = std::move(extras);
    st.sum_adds = sum.adds;
    st.mask = backward_mask::Plan{{i, 1}, backward_mask::Linear{}};
    st.result_recipe.publication = backward_results::NoNode{};
    st.result_recipe.sources = {{i, LazyResult::Add}};
    return true;
  };
  // Add i (alpha 1) is a gradient sum a backward stage takes: an act /
  // BatchNorm / conv backward reads it as its gradient (argument 0),
  // directly or through more such adds (they fuse it as a skip sum or an
  // extra; it must not become a forward add stage first). A forward residual
  // add an act backward reads as its mask (argument 1) is not one.
  std::function<bool(int)> backward_gradient_sum = [&](int i) {
    const auto& n = g[size_t(i)];
    if (!unit_sum(n)) return false;
    const auto* value = n.op == "aten::add_.Tensor" ? T(n, 0) : (!n.out.empty() && n.out[0] ? &*n.out[0] : nullptr);
    if (!value) return false;
    for (int j = i + 1; j < nn; ++j) {
      const auto& args = g[size_t(j)].args;
      for (size_t a = 0; a < args.size(); ++a) {
        bool reads = false;
        tensors(args[a], [&](const Tensor& t) { reads = reads || (t.sid == value->sid && producer_of(j, &t) == i); });
        if (!reads) continue;
        const auto* low = catalogue().find(g[size_t(j)].op);
        const std::string check = low ? low->check : "";
        if (a == 0 && (check == "activation_backward" || check == "batch_norm_backward" || check == "convolution_backward"))
          return true;
        if (a <= 1 && backward_gradient_sum(j)) return true;
      }
    }
    return false;
  };
  // Conv backward i's dX read (whole) by max pool backwards only (as their gradient).
  auto dx_read_only_by_pool_backward = [&](int i) {
    const auto& o = g[size_t(i)].out;
    if (o.empty() || !o[0]) return false;
    bool any = false;
    for (int j = i + 1; j < nn; ++j)
      for (size_t a = 0; a < g[size_t(j)].args.size(); ++a) {
        bool reads = false;
        tensors(g[size_t(j)].args[a], [&](const Tensor& t) {
          reads = reads || (t.sid == o[0]->sid && producer_of(j, &t) == i);
        });
        if (!reads) continue;
        // Any max pool backward (one without an NPU engine reads the rows
        // from the host, as it would the per-op dX).
        if (g[size_t(j)].op != "aten::max_pool2d_with_indices_backward." || a != 0 || !whole(T(g[size_t(j)], 0)))
          return false;
        any = true;
      }
    return any;
  };
  // Whether a later conv backward reads node i's output as its input X with a
  // native dW of one strip on the forward grid, which reads stored rows in
  // place (conv_direct_input) only when they hold zeros at the grid's padding.
  // TODO(step 7): still packed on the host:
  //  - dW grids of 2 strips (W > 64, unet 96x96: 3 X packs per step): a strip's
  //    halo columns are real neighbours, not the forward grid's rows; needs the
  //    dW to read wide-grid rows (window data path, plan A1).
  //  - X under 64 channels (the dW reads whole 64-channel chunks of a row).
  //  - a cat with a part narrower than a 128-channel block (unet decoders,
  //    192 = 128 + 64) or a boundary part (style_net's image): cats of whole
  //    blocks are copied by their reading conv (Stage::copy_input).
  auto dw_input = [&](int i) {
    // An in-place activation (resnet's relu_) writes its argument 0.
    const auto& o = g[size_t(i)].out;
    const Tensor* out = !o.empty() && o[0] ? &*o[0]
        : catalogue().in_place.count(g[size_t(i)].op) ? T(g[size_t(i)], 0) : nullptr;
    // Whole 8-channel groups (bfp16 blocks): the copy writes whole 64-channel
    // planes, and the dW drops the gradient columns of padded channels
    // (conv_direct_input partial_chunks).
    if (!out || out->sizes.size() != 4 || out->sizes[1] % 8) return false;
    for (int j = i + 1; j < nn; ++j) {
      const auto& n = g[size_t(j)];
      const Lowering* low = catalogue().find(n.op);
      const auto* x = T(n, 1);
      if (!low || low->check != "convolution_backward" || !x || !whole(x)) continue;
      // Through contiguous clones (style_net's ResBlock input), as from().
      int r = j, pr = producer_of(r, x);
      while (pr >= 0 && pr != i) {
        const auto* source = clone_source(pr, x);
        if (!source || !whole(source)) break;
        r = pr;
        x = source;
        pr = producer_of(r, x);
      }
      if (pr != i || x->sid != out->sid) continue;
      if(spatial_dw_geometry(n))return true;
      if(const auto grouped=group_geometry(n,true); grouped && n.args[9].bools[1])return true;
      const auto native = native_dw_geometry(n);
      if (native && native->work.recipe.strips == 1 && !native->work.recipe.stride2) return true;
      // A 1x1 stride-1 dW (style_net's conv12) is the centre tap of the 3x3
      // dW of the same X (dw_by_3x3 Center passes X unchanged): the same rows.
      // A transposed 4x4 stride-2 dW is the 3x3 dW with the conv's input as
      // its dY (dw_by_3x3 TransposedPhases): the same rows, read as dY.
      if (const auto operands = transformed_dw_operands(n);
          operands && (std::holds_alternative<dw_operand_geometry::Center>(operands->primary.transform) ||
                       std::holds_alternative<dw_operand_geometry::TransposedPhases>(operands->primary.transform))) {
        const auto& e = operands->primary;
        const auto inner = dw_execution::declare_native({e.input, e.gradient, e.weight, 1, 1, false}, conv3x3w_strips,
                                                        program_stream::catalogue());
        if (inner && inner->work.recipe.strips == 1) return true;
      }
    }
    return false;
  };
  // Whether a later conv backward reads stride-2 conv i's input as its X with
  // a dW that the phase run's rows serve in place: a 3x3 stride-2 dW (the four
  // phases as channels) or a 1x1 stride-2 one (phase (0, 0)).  Then the
  // forward makes the input's phases with the phase run (zero-padded rows,
  // the producer's prologue applied) instead of the split, and the dW reads
  // them: no host phase split and pack of X every step.  Rows of 4 C channels
  // the dW can read directly only (dw_stream::kMaxDirectRowStride).
  auto dw_phase_input = [&](int i) {
    const auto* x = T(g[size_t(i)], 0);
    if (!x || x->sizes.size() != 4 || 4 * dw_operand_geometry::padded_width(x->sizes[1]) >= dw_stream::kMaxDirectRowStride)
      return false;
    // Native stride-2 dW reads the half-grid phase raster. Its wide
    // reader takes resident rows; transformed consumers stay narrow.
    if (x->sizes[3] > conv_input_geometry::kStride2MaxWidth) return false;
    // Whole 64-channel chunks: every reader below; else only a 4x4 dW, which
    // reads the padded phases (dw_operand_geometry::PaddedPhases).
    const bool whole_chunks = x->sizes[1] % 64 == 0;
    const int px = producer_of(i, x);
    for (int j = i + 1; j < nn; ++j) {
      const auto& n = g[size_t(j)];
      const Lowering* low = catalogue().find(n.op);
      const auto* xj = T(n, 1);
      if (!low || low->check != "convolution_backward" || !xj || !whole(xj) || xj->sid != x->sid ||
          producer_of(j, xj) != px)
        continue;
      if (const auto native = native_dw_geometry(n); whole_chunks && native && native->work.recipe.stride2) return true;
      if (x->sizes[3] + 2 > dw_stream::kMaxPackedWp) continue;
      // Phase00: a 1x1 stride-2 dW reads phase (0, 0); Phases: a 4x4 stride-2
      // dW is the 3x3 dW of all four phases as channels (phase_channels, the
      // phase run's channel order).
      if (const auto operands = transformed_dw_operands(n);
          operands && ((whole_chunks && std::holds_alternative<dw_operand_geometry::Phase00>(operands->primary.transform)) ||
                       (std::holds_alternative<dw_operand_geometry::Phases>(operands->primary.transform) &&
                        (whole_chunks || operands->padded))))
        return true;
    }
    return false;
  };
  // Conv backward i's dX has no reader that takes it as a gradient term (an
  // activation or BatchNorm backward fuses it, dx_outside; a gradient add
  // sums it): none (an input's gradient), max pool backwards, slices and
  // other host readers take the Dx rows.
  auto dx_unfused = [&](int i) {
    static const std::unordered_set<std::string> fusing = {
        "aten::threshold_backward.", "aten::threshold_backward.grad_input", "aten::leaky_relu_backward.",
        "aten::leaky_relu_backward.grad_input", "aten::sigmoid_backward.", "aten::sigmoid_backward.grad_input",
        "aten::tanh_backward.", "aten::tanh_backward.grad_input", "aten::native_batch_norm_backward.",
        "aten::add.Tensor", "aten::add_.Tensor", "aten::add.out"};
    const auto& o = g[size_t(i)].out;
    if (o.empty() || !o[0]) return false;
    for (int j = i + 1; j < nn; ++j) {
      bool reads = false;
      for (const auto& arg : g[size_t(j)].args)
        tensors(arg, [&](const Tensor& t) { reads = reads || (t.sid == o[0]->sid && producer_of(j, &t) == i); });
      const auto* lowering=catalogue().find(g[size_t(j)].op);
      if (reads && (fusing.count(g[size_t(j)].op) || (lowering && lowering->check=="activation_backward"))) return false;
    }
    return true;
  };
  const auto dx_read_by_direct_spatial = [&](int producer) {
    for(int node=producer+1;node<nn;++node) {
      const auto* read=dataflow.read(size_t(node),0);
      if(!read || read->writer()!=producer || dataflow.output(*read)!=0)continue;
      const auto& consumer=g[size_t(node)];
      if(consumer.op!="aten::convolution_backward_overrideable.")continue;
      if(group_geometry(consumer,true))return true;
      if(const auto shape=spatial_convolution(consumer,true); shape && shape->dilation!=1)return true;
      if(const auto dw=spatial_dw_geometry(consumer); dw && dw->dilation!=1)return true;
    }
    return false;
  };
  auto read_sliced = [&](int i) {
    const auto& o = g[size_t(i)].out;
    if (o.empty() || !o[0]) return false;
    bool sliced = false;
    for (int j = i + 1; j < nn && !sliced; ++j)
      for (const auto& a : g[size_t(j)].args)
        tensors(a, [&](const Tensor& t) {
          sliced = sliced || (t.sid == o[0]->sid && producer_of(j, &t) == i && !whole(&t) && channel_slice(&t) >= 0);
        });
    return sliced;
  };

  const auto& cat = catalogue();
  TORCH_CHECK(!cat.lowerings.empty(), "XDNA step planner: no engine catalogue (set_planner_catalogue)");
  // The catalogue's link of a stage (Lowering::link_*): sets st.src, "" when
  // a stage of an allowed kind makes the argument.
  auto linked = [&](Stage& st, const Lowering& low, const Node& n) -> std::string {
    const int i = int(&n - &g[0]);
    auto allowed = [&](int s) {
      const int k = kind_of(s);
      for (const auto& kind : low.link_producers)
        if (k >= 0 && kind == kKindNames[k]) return true;
      return false;
    };
    const auto source_stage = [&](int argument) {
      if (argument >= 0 && size_t(argument) < st.input_projections.size())
        if (const auto& projected = st.input_projections[size_t(argument)]) {
          const auto& read=row_input_projection::read_value(*projected);
          return read.producer ? stage_of.at(*read.producer) : -1;
        }
      return from(i, T(n, size_t(argument)));
    };
    st.src = source_stage(low.link_arg);
    if (low.link_arg2 >= 0) {
      st.src2 = source_stage(low.link_arg2);
      if ((st.src < 0 || allowed(st.src)) && (st.src2 < 0 || allowed(st.src2))) return "";
    } else if (allowed(st.src)) {
      return "";
    }
    if (!low.why_producer.empty()) return low.label + ": " + low.why_producer;
    std::string names;
    for (const auto& kind : low.link_producers)
      names += (names.empty() ? "" : " / ") + std::string(kind == "bn" ? "BN" : kind);
    return low.label + ": input not an NPU " + names + " stage";
  };
  // Placed in its input's grid, beside its producer when the link is local.
  auto place_linked = [&](Stage& st, const Lowering& low, const Node& n, int* s = nullptr) -> std::string {
    std::vector<int> local;
    if (low.link_local) local.push_back(st.src);
    const int k = place(st, low.executor, grid_of(*T(n, size_t(low.grid_arg >= 0 ? low.grid_arg : low.link_arg))),
                        local, low.needs);
    if (s) *s = k;
    if (k < 0) return low.label + ": " + (low.why_place.empty() ? "input in another submission" : low.why_place);
    return "";
  };
  const auto spatial_raster_input = [&](size_t reader,size_t argument) {
    const auto* read = dataflow.read(reader,argument);
    if (!read || !read->producer || (!p.spatial_convolutions.count(*read->producer) &&
                                     !p.grouped_forwards.count(*read->producer))) return false;
    const auto* output = dataflow.output_write(*read);
    return output && dataflow.output(*read) == 0 && row_declarations::same_view(output->view,read->view);
  };
  auto projected_input = [&](size_t reader,size_t argument,bool include_prefix=false) -> std::optional<row_input_projection::Declaration> {
    const auto* tensor=T(g[reader],argument);
    const auto* read=dataflow.read(reader,argument);
    if (!tensor || !read) return std::nullopt;
    // Batch1 prefixes can be contiguous while still naming only part of a
    // larger parent. Copy snapshots must retain that parent's exact read role.
    if (grid_ok(tensor) && (!include_prefix || tensor->strides[0]==tensor->sizes[1]*tensor->strides[1]))
      return std::nullopt;
    if (!read->producer) {
      if (!read->view.pending && channel_slice(tensor)>=0) return row_input_projection::ExternalRead{*read};
      return std::nullopt;
    }
    const int producer=stage_of.at(*read->producer);
    if (producer<0) return std::nullopt;
    const auto& source=p.stages[size_t(producer)];
    const auto* output=dataflow.output_write(*read);
    const auto* parent=source.row_init ? &row_initialization::view(*source.row_init) : output ? &output->view : nullptr;
    auto projected=parent ? row_input_projection::project_read(dataflow,reader,argument,*parent) : std::nullopt;
    return projected ? std::optional<row_input_projection::Declaration>{std::move(*projected)} : std::nullopt;
  };
  // A value that is one number repeated: a 0-d tensor, a stride-0 expand of
  // one element, or the result (as node i read it) of an elementwise op of
  // such values and scalars. Bounded depth: these chains are short.
  std::function<bool(int, const Tensor*, int)> uniform = [&](int i, const Tensor* t, int depth) -> bool {
    if (!t || t->dtype != "BFloat16" && t->dtype != "Float") return false;
    if (t->sizes.empty() || std::all_of(t->strides.begin(), t->strides.end(), [](int64_t v) { return v == 0; }))
      return true;
    const int pr = depth < 6 ? producer_of(i, t) : -1;
    if (pr < 0) return false;
    const auto& pn = g[size_t(pr)];
    static const std::set<std::string> kElementwise = {
        "aten::add.Tensor", "aten::sub.Tensor", "aten::mul.Tensor", "aten::div.Tensor",
        "aten::add.out", "aten::sub.out", "aten::mul.out", "aten::div.out"};
    if (!kElementwise.count(pn.op)) return false;
    // t must be pr's result: its output, or the out= argument it writes.
    const bool result = (!pn.out.empty() && pn.out[0] && pn.out[0]->sid == t->sid) ||
                        (!pn.out_alias.empty() && pn.out_alias[0] >= 0 && T(pn, size_t(pn.out_alias[0])) &&
                         T(pn, size_t(pn.out_alias[0]))->sid == t->sid);
    if (!result) return false;
    for (size_t a : {size_t(0), size_t(1)}) {
      if (a >= pn.args.size()) return false;
      const auto& v = pn.args[a];
      if (v.kind == Value::Scalar) continue;
      if (v.kind != Value::Tensor_ || !uniform(pr, &v.t, depth + 1)) return false;
    }
    return true;
  };
  auto no_engine = [](const Node& n) {
    auto dot = n.op.find("::");
    std::string why = "no engine (" + n.op.substr(dot == std::string::npos ? 0 : dot + 2) + ")";
    if (why[why.size() - 2] == '.') why.erase(why.size() - 2, 1);
    return why;
  };
  for (int i = 0; i < nn; ++i) {
    const auto& n = g[size_t(i)];
    Stage st;
    st.node = i;
    std::string why;
    const Lowering* low = cat.find(n.op);
    const std::string check = low ? low->check : "";
    if(n.op=="aten::relu_." && n.out_alias==std::vector<int>{0} && n.args.size()==1) {
      if(const auto* read=dataflow.read(size_t(i),0);read && read->producer) {
        const auto dense=p.dense_linears.find(*read->producer);
        if(dense!=p.dense_linears.end() && dataflow.output(*read)==std::optional<size_t>(0))
          if(auto op=float_loss_plan::dense_relu(read->view,dense->second)) {
            p.float_losses.emplace(size_t(i),std::move(*op));
            p.placement[size_t(i)]="completed compact BF16 ReLU";
            continue;
          }
      }
    }
    if (check=="activation_backward" && n.op=="aten::threshold_backward." && n.args.size()==3 &&
        n.args[2].kind==Value::Scalar && num(n.args[2])==0 && n.out.size()==1 && n.out[0] &&
        n.out_alias==std::vector<int>{-1}) {
      const auto* grad=dataflow.read(size_t(i),0);
      const auto* saved=dataflow.read(size_t(i),1);
      if (grad && saved && grid_ok(&grad->view) && whole(&saved->view) && whole(&*n.out[0]) &&
          grad->view.sizes==saved->view.sizes && grad->view.sizes==n.out[0]->sizes &&
          threshold_backward_rows::declared_relu_mask(g,dataflow,*saved)) {
        bool direct=false;
        if (grad->producer) {
          const auto writer=*grad->producer;
          const int stage=stage_of.at(writer);
          if (stage>=0 && p.stages[size_t(stage)].kind==Kind::Broadcast &&
              g[writer].op=="xdna::_broadcast_pixels.out")
            direct=threshold_backward_rows::direct_gradient(dataflow,*grad,3);
          else if (p.tiled_pool_backwards.count(writer) ||
                   (p.stripe_pools.count(writer) && p.stripe_pools.at(writer).backward))
            direct=threshold_backward_rows::direct_gradient(dataflow,*grad,std::nullopt);
          else if (p.dense_linears.count(writer))
            direct=threshold_backward_rows::direct_dense_gradient(dataflow,*grad);
        }
        const bool finished=direct || threshold_backward_rows::finished_gradient(g,dataflow,*grad,
            [&](size_t writer)->const Tensor* {
              const int stage=stage_of.at(writer);
              if (stage<0) return nullptr;
              const auto& init=p.stages[size_t(stage)].row_init;
              return init ? &row_initialization::view(*init) : nullptr;
            });
        const auto& shape=grad->view.sizes;
        // Match the bounded worker raster before choosing this dedicated
        // standalone engine. Do not displace fused dX/gradient forms.
        if (finished && shape[0]>0 && shape[2]>0 && shape[3]>0 &&
            shape[0]<=8192 && shape[2]<=8192 && shape[3]<=8192 &&
            threshold_backward_rows::plane_frames(shape[0]*(shape[2]+2)*(shape[3]+2),shape[1]<=64?64:128)) {
          p.threshold_backward_rows.push_back(size_t(i));
          p.placement[size_t(i)]="rows: BF16 threshold backward";
          continue;
        }
      }
    }
    // Original Float loss events use the same bounded device frame as MSE.
    // Do not intercept BF16 events, which retain their existing row recipes.
    if (T(n,0) && T(n,0)->dtype=="Float" &&
        (n.op=="aten::sub.out" || n.op=="aten::mul.out" || n.op=="aten::div.out" ||
         n.op=="aten::abs.out" || n.op=="aten::sgn.out" || n.op=="aten::sigmoid.out" ||
         n.op=="aten::mean." || n.op=="aten::fill_.Scalar" || n.op=="aten::log_sigmoid_forward.")) {
      using namespace float_loss_plan;
      std::string reason="Float loss event requires bounded whole operands and output";
      try {
        Operation operation{};
        const bool mean=n.op=="aten::mean.", fill=n.op=="aten::fill_.Scalar", log=n.op=="aten::log_sigmoid_forward.";
        const bool sub=n.op=="aten::sub.out", mul=n.op=="aten::mul.out", div=n.op=="aten::div.out";
        operation.mode=mean?Mode::Mean:fill?Mode::Fill:log?Mode::LogSigmoid:sub?Mode::Sub:mul?Mode::Mul:
          div?Mode::DivCount:n.op=="aten::abs.out"?Mode::Abs:n.op=="aten::sgn.out"?Mode::Sign:Mode::Sigmoid;
        const bool fresh=mean || log;
        operation.output_argument=fill?0:sub?3:(mul || div)?2:1;
        const auto* output=fresh?(n.out.size()>0 && n.out[0]?&*n.out[0]:nullptr):T(n,operation.output_argument);
        if(!output || !float_device_layout::whole_bytes(*output) || n.out.empty() ||
            n.out_alias.size()!=n.out.size() || n.out_alias[0]!=(fresh?-1:int(operation.output_argument)))
          throw std::invalid_argument(reason);
        const auto* source=T(n,0);
        const auto bytes=mean?float_device_layout::whole_bytes(*source):float_device_layout::whole_bytes(*output);
        if(!bytes || !*bytes || (mean && !output->sizes.empty()))
          throw std::invalid_argument(reason);
        operation.count=*bytes/4;
        if(log && (n.out.size()!=2 || n.out_alias[1]!=-1 ||
            (n.out[1] && (!float_device_layout::whole_bytes(*n.out[1]) || n.out[1]->sizes!=output->sizes))))
          throw std::invalid_argument(reason);
        if(sub && (n.args.size()!=4 || num(n.args[2])!=1))throw std::invalid_argument(reason);
        if(fill) {
          if(n.args.size()!=2 || n.args[1].kind!=Value::Scalar)throw std::invalid_argument(reason);
          const float scalar=float(num(n.args[1]));std::memcpy(&operation.literal,&scalar,sizeof scalar);
        } else {
          const size_t inputs=(sub || mul)?2:1;
          for(size_t arg=0;arg<inputs;++arg) {
            const auto* value=T(n,arg);
            if(!value || !value->xdna || value->dtype!="Float" || value->offset || !dataflow.read(size_t(i),arg))
              throw std::invalid_argument(reason);
            const bool scalar=value->sizes.empty() || (!value->strides.empty() &&
              std::all_of(value->strides.begin(),value->strides.end(),[](int64_t stride){return stride==0;}));
            if(!scalar && (!float_device_layout::whole_bytes(*value) || *float_device_layout::whole_bytes(*value)!=*bytes))
              throw std::invalid_argument(reason);
            operation.arguments.push_back(arg);operation.scalar_inputs.push_back(scalar);
          }
        }
        const bool stream_map=(operation.mode==Mode::Abs || operation.mode==Mode::Sign || sub || mul) &&
            std::none_of(operation.scalar_inputs.begin(),operation.scalar_inputs.end(),[](bool scalar){return scalar;});
        if(operation.count>(mean?size_t(UINT32_MAX):stream_map?size_t(INT32_MAX):values*4096))
          throw std::invalid_argument(reason);
        if(div && (n.args.size()!=3 || !T(n,1) || T(n,1)->xdna || T(n,1)->dtype!="Long" || !T(n,1)->sizes.empty()))
          throw std::invalid_argument(reason);
        p.float_losses.emplace(size_t(i),std::move(operation));reason.clear();
      } catch(const std::invalid_argument& error) {reason=error.what();}
      p.placement[size_t(i)]=reason.empty()?"completed Float loss event":"host: "+reason;
      continue;
    }
    if(check=="float_log_softmax" || check=="float_nll") {
      using namespace float_ce_plan;
      std::string reason="CE requires bounded contiguous rank-two rows and checked operands";
      try {
        const bool log=check=="float_log_softmax";
        const bool back=log?n.op=="aten::_log_softmax_backward_data.":n.op=="aten::nll_loss_backward.";
        const size_t input_index=back?1:0;
        const auto* input=T(n,input_index);
        const auto whole=[](const Tensor* t,const std::string& dtype) {
          if(!t || !t->xdna || t->dtype!=dtype || t->offset!=0 || !contiguous(*t))return false;
          size_t count=1;
          for(const auto n:t->sizes){if(n<=0 || size_t(n)>size_t(1<<28)/count)return false;count*=size_t(n);}
          return count<=size_t(1<<28)/(dtype=="Float"?4:2);
        };
        if(!input || (input->dtype!="Float" && input->dtype!="BFloat16") || !whole(input,input->dtype) || input->sizes.size()!=2 ||
            input->sizes[0]<=0 || input->sizes[1]<=0 ||
            !dataflow.read(size_t(i),input_index))throw std::invalid_argument(reason);
        const size_t rows=size_t(input->sizes[0]),classes=size_t(input->sizes[1]);
        Operation operation{log?(back?Mode::LogSoftmaxBackward:Mode::LogSoftmax):
            (back?Mode::NllBackward:Mode::NllForward),rows,classes};
        operation.bf16=input->dtype=="BFloat16";
        if((operation.bf16 && classes%2) || (log && (rows>4096 || classes>classes_per_frame) && !direct_log_softmax(operation)))
          throw std::invalid_argument(reason);
        const auto output_ok=[&](size_t index,const std::vector<int64_t>& sizes) {
          return index<n.out.size() && n.out[index] && whole(&*n.out[index],input->dtype) &&
              n.out[index]->sizes==sizes && index<n.out_alias.size() && n.out_alias[index]<0;
        };
        if(log) {
          const size_t dim=back?2:1;
          if(n.args.size()!=(back?4:3) || n.args[dim].kind!=Value::Scalar ||
              (num(n.args[dim])!=1 && num(n.args[dim])!=-1) ||
              (!back && (n.args[2].kind!=Value::Bool || n.args[2].b)) || !output_ok(0,input->sizes))
            throw std::invalid_argument(reason);
          if(back) {
            const auto* grad=T(n,0);const auto* source=dataflow.read(size_t(i),1);
            if(!grad || !whole(grad,input->dtype) || grad->sizes!=input->sizes ||
                n.args[3].kind!=Value::Scalar || num(n.args[3])!=int(operation.bf16?at::ScalarType::BFloat16:at::ScalarType::Float) ||
                !dataflow.read(size_t(i),0) || !source || !source->producer ||
                !p.float_ce_operations.count(*source->producer) ||
                p.float_ce_operations.at(*source->producer).mode!=Mode::LogSoftmax)
              throw std::invalid_argument(reason);
          }
        } else {
          const size_t label=back?2:1,weight=back?3:2,red=back?4:3,ignore=back?5:4;
          if(n.args.size()!=(back?7:5) || !T(n,label) || !T(n,label)->xdna || T(n,label)->dtype!="Long" ||
              T(n,label)->offset!=0 || !contiguous(*T(n,label)) || T(n,label)->sizes!=std::vector<int64_t>{int64_t(rows)} ||
              !dataflow.read(size_t(i),label) || n.args[red].kind!=Value::Scalar ||
              n.args[ignore].kind!=Value::Scalar)throw std::invalid_argument(reason);
          const auto r=num(n.args[red]);
          const auto k=n.args[ignore].scalar_int;
          if(r<0 || r>2 || r!=std::floor(r) || !k)throw std::invalid_argument(reason);
          operation.reduction=Reduction(int(r));operation.ignore=*k;
          if(operation.bf16 && (operation.reduction==Reduction::None || n.args[weight].kind!=Value::None))
            throw std::invalid_argument(reason);
          if(const auto* w=T(n,weight)) {
            if(!float_device_layout::whole_bytes(*w) || w->sizes!=std::vector<int64_t>{int64_t(classes)} ||
                !dataflow.read(size_t(i),weight))throw std::invalid_argument(reason);
            operation.weighted=true;
          } else if(n.args[weight].kind!=Value::None)throw std::invalid_argument(reason);
          const auto expected=back?input->sizes:(operation.reduction==Reduction::None?std::vector<int64_t>{int64_t(rows)}:std::vector<int64_t>{});
          if(!output_ok(0,expected) || (!back && !output_ok(1,{})))throw std::invalid_argument(reason);
          if(back) {
            const auto* grad=T(n,0);const auto* total=T(n,6);
            const auto grad_shape=operation.reduction==Reduction::None?std::vector<int64_t>{int64_t(rows)}:std::vector<int64_t>{};
            if(!grad || !total || !whole(grad,input->dtype) || !whole(total,input->dtype) ||
                grad->sizes!=grad_shape || !total->sizes.empty() || !dataflow.read(size_t(i),0) || !dataflow.read(size_t(i),6))
              throw std::invalid_argument(reason);
            operation.literal_gradient_producer=float_scalar_literal::producer(g,dataflow,cat.value_writes,*dataflow.read(size_t(i),0));
          }
        }
        if(!log && !direct_nll(operation))throw std::invalid_argument("NLL weight table or row exceeds direct NLL coverage");
        p.float_ce_operations.emplace(size_t(i),operation);reason.clear();
      } catch(const std::invalid_argument& error){reason=error.what();}
      p.placement[size_t(i)]=reason.empty()?"completed Float CE":"host: "+reason;
      continue;
    }
    // Rank-zero arithmetic of whole device scalars (scalar_fold_plan.h). Only
    // operations whose tensor operands are all rank zero come here; they had
    // no image engine before either.
    if(check=="add" && (n.op=="aten::add.Tensor" || n.op=="aten::div.Tensor" || n.op=="aten::div.out") &&
        T(n,0) && T(n,0)->xdna && T(n,0)->sizes.empty() && n.args.size()>=2 &&
        (n.args[1].kind==Value::Scalar || (T(n,1) && T(n,1)->sizes.empty()))) {
      using namespace scalar_fold_plan;
      std::string reason="scalar fold requires whole FP32 operands for a sum, or an exact integer divisor and a BF16 quotient";
      const auto whole=[](const Tensor* t,const char* dtype) {
        return t && t->xdna && t->dtype==dtype && t->sizes.empty() && t->offset==0;
      };
      const bool add=n.op=="aten::add.Tensor",out=n.op=="aten::div.out";
      const auto* result=out?(n.args.size()==3?T(n,2):nullptr):(n.out.size()==1 && n.out[0]?&*n.out[0]:nullptr);
      const auto* read0=dataflow.read(size_t(i),0);
      std::optional<Operation> operation;
      if(add && n.args.size()==3 && num(n.args[2])==1.0 && whole(T(n,0),"Float") && whole(T(n,1),"Float") &&
          whole(result,"Float") && (n.out_alias.empty() || n.out_alias[0]<0) && read0 && dataflow.read(size_t(i),1)) {
        operation=Operation{scalar_fold_plan::Kind::Add};
      } else if(!add && (whole(T(n,0),"Float") || whole(T(n,0),"BFloat16")) && whole(result,"BFloat16") &&
          read0 && n.out_alias.size()==1 && n.out_alias[0]==(out?2:-1) &&
          (n.args[1].kind==Value::Scalar ? exact_divisor(num(n.args[1])).has_value() : !T(n,1)->xdna)) {
        operation=Operation{scalar_fold_plan::Kind::Divide,T(n,0)->dtype=="BFloat16"};
        if(n.args[1].kind==Value::Scalar)operation->divisor=exact_divisor(num(n.args[1]));
        operation->literal_producer=float_scalar_literal::producer(g,dataflow,cat.value_writes,*read0);
      }
      if(operation) {
        for(size_t argument=0;argument<(add?2u:1u);++argument)
          if(const auto* read=dataflow.read(size_t(i),argument);read && read->producer && read->producer!=operation->literal_producer)
            required.insert(*read->producer);
        p.scalar_folds.emplace(size_t(i),*operation);reason.clear();
      }
      p.placement[size_t(i)]=reason.empty()?"completed scalar fold":"host: "+reason;
      continue;
    }
    if(check=="float_mse" && T(n,n.op=="aten::mse_loss_backward."?1:0) &&
        T(n,n.op=="aten::mse_loss_backward."?1:0)->dtype=="BFloat16") {
      std::string reason="BF16 MSE requires whole NCHW mean rows and an exact divisor";
      const bool back=n.op=="aten::mse_loss_backward.";
      const size_t self=back?1:0,other=back?2:1,red=back?3:2;
      const auto* x=T(n,self);const auto* y=T(n,other);
      const auto whole=[](const Tensor* t) {
        return t && t->xdna && t->dtype=="BFloat16" && t->offset==0 && contiguous(*t) &&
            std::all_of(t->sizes.begin(),t->sizes.end(),[](int64_t d){return d>0;});
      };
      if(n.args.size()==red+1 && n.args[red].kind==Value::Scalar && num(n.args[red])==1 &&
          whole(x) && whole(y) && x->sizes.size()==4 && x->sizes==y->sizes &&
          (back || x->sizes[1]<=4096) && x->sizes[1]<(1<<24) && n.out.size()==1 && n.out[0] && whole(&*n.out[0]) &&
          n.out_alias.size()==1 && n.out_alias[0]<0 && dataflow.read(size_t(i),self) && dataflow.read(size_t(i),other) &&
          n.out[0]->sizes==(back?x->sizes:std::vector<int64_t>{})) {
        try {
          const auto& s=x->sizes;
          const auto count=adam_layout::layout_product(adam_layout::layout_product(s[0],s[1]),adam_layout::layout_product(s[2],s[3]));
          if(count>(1<<24))throw std::invalid_argument(reason);
          std::optional<size_t> literal;
          if(back) {
            const auto* seed=T(n,0);const auto* read=dataflow.read(size_t(i),0);
            if(!whole(seed) || !seed->sizes.empty() || !read)throw std::invalid_argument(reason);
            literal=float_scalar_literal::producer(g,dataflow,cat.value_writes,*read);
          }
          p.bf16_mse_operations.emplace(size_t(i),bf16_mse_plan::Operation{{s[0],s[1],s[2],s[3]},back,literal});
          reason.clear();
        } catch(const std::invalid_argument& error){reason=error.what();}
          catch(const std::overflow_error& error){reason=error.what();}
      }
      p.placement[size_t(i)]=reason.empty()?"completed BF16 MSE":"host: "+reason;
      continue;
    }
    if (check == "float_mse") {
      using namespace float_loss_plan;
      std::string reason="Float MSE requires equal whole contiguous operands and supported reduction";
      try {
        const bool back=n.op=="aten::mse_loss_backward.";
        const size_t self=back?1:0,other=back?2:1,red=back?3:2;
        if(n.args.size()!=red+1 || n.args[red].kind!=Value::Scalar || !T(n,self) || !T(n,other) ||
            !float_device_layout::whole_bytes(*T(n,self)) || !float_device_layout::whole_bytes(*T(n,other)) ||
            T(n,self)->sizes!=T(n,other)->sizes || !dataflow.read(size_t(i),self) || !dataflow.read(size_t(i),other) ||
            n.out.size()!=1 || !n.out[0] || !float_device_layout::whole_bytes(*n.out[0]) ||
            (!n.out_alias.empty() && n.out_alias[0]>=0))throw std::invalid_argument(reason);
        const double r=num(n.args[red]);
        if(r<0 || r>2 || r!=std::floor(r))throw std::invalid_argument(reason);
        const auto reduction=Reduction(int(r));
        const auto bytes=*float_device_layout::whole_bytes(*T(n,self));
        const size_t count=bytes/4;
        if(count>size_t(INT32_MAX))throw std::invalid_argument("Float MSE exceeds the signed i32 streaming count ABI");
        const auto expected=(!back && reduction!=Reduction::None)?std::vector<int64_t>{}:T(n,self)->sizes;
        if(n.out[0]->sizes!=expected)throw std::invalid_argument(reason);
        std::optional<size_t> literal_gradient;
        if(back) {
          const auto* grad=T(n,0);
          if(!grad || !float_device_layout::whole_bytes(*grad) || !dataflow.read(size_t(i),0) ||
              grad->sizes!=(reduction==Reduction::None?T(n,self)->sizes:std::vector<int64_t>{}))
            throw std::invalid_argument(reason);
          literal_gradient=float_scalar_literal::producer(g,dataflow,cat.value_writes,*dataflow.read(size_t(i),0));
        }
        p.float_losses.emplace(size_t(i),Operation{back?Mode::Backward:Mode::Forward,reduction,count,{},literal_gradient});
        reason.clear();
      } catch(const std::invalid_argument& error){reason=error.what();}
      p.placement[size_t(i)]=reason.empty()?"completed Float MSE":"host: "+reason;
      continue;
    }
    if(n.op=="aten::zero_." || n.op=="aten::add_.Tensor") {
      const auto* target=dataflow.read(size_t(i),0);
      const auto* rhs=n.op=="aten::add_.Tensor"?T(n,1):nullptr;
      if(target && target->view.sizes.empty() && target->view.dtype=="Float" &&
          target->view.xdna && !target->view.offset && adam_device_counters.count(target->view.sid) &&
          (n.op=="aten::zero_." || (rhs && rhs->sizes.empty())) &&
          channel_writes::writes_only(dataflow,size_t(i),target->argument,target->view)) {
        p.placement[size_t(i)]=kAdamDeviceBookkeeping;
        continue;
      }
    }
    if(check=="constant_init" && n.op=="aten::zero_." && n.out_alias==std::vector<int>{0}) {
      const auto* target=dataflow.read(size_t(i),0);
      if(target && !target->view.sizes.empty() && target->view.sizes.size()<=2 &&
          channel_writes::writes_only(dataflow,size_t(i),target->argument,target->view)) {
        if(auto bytes=float_device_layout::compact_bytes(target->view);bytes && *bytes<=instruction_binding::kRegion) {
          p.compact_zeros.emplace(size_t(i),*bytes);
          p.placement[size_t(i)]="completed compact DMA zero";
          continue;
        }
      }
    }
    if(check=="float_cast" || (check=="channel_init" && T(n,0) && T(n,1) && T(n,0)->dtype!=T(n,1)->dtype &&
        ((T(n,0)->dtype=="BFloat16" && T(n,1)->dtype=="Float") ||
         (T(n,0)->dtype=="Float" && T(n,1)->dtype=="BFloat16")))) {
      using namespace float_loss_plan;
      std::string reason="Float cast requires whole contiguous views and a bounded device layout";
      const bool fresh=check=="float_cast";
      const auto* source=T(n,0);const auto* target=fresh?(n.out.size()==1 && n.out[0]?&*n.out[0]:nullptr):T(n,1);
      const auto canonical=[](const Tensor* t){return t && t->xdna && t->offset==0 && contiguous(*t) &&
          std::all_of(t->sizes.begin(),t->sizes.end(),[](int64_t d){return d>0;});};
      if(canonical(source) && canonical(target) && source->sizes==target->sizes && source->sid!=target->sid &&
          ((source->dtype=="BFloat16" && target->dtype=="Float") ||
           (source->dtype=="Float" && target->dtype=="BFloat16")) &&
          n.out_alias.size()==1 && n.out_alias[0]==(fresh?-1:1) && dataflow.read(size_t(i),0)) {
        const auto* value=source->dtype=="Float"?source:target;
        const auto& s=source->sizes;
        const bool direct_raster=fresh && s.size()==4 && s[1]==3;
        if(auto bytes=float_device_layout::whole_bytes(*value);bytes &&
            (*bytes/4<=values*4096 || (direct_raster && *bytes/4<=size_t(INT32_MAX)/128))) {
          const bool image=s.size()==4;
          const bool flat=!image;
          const bool scalar_narrow=s.empty() && source->dtype=="Float";
          if(!flat || scalar_narrow || (!s.empty() && fresh && (source->dtype=="BFloat16" || (*bytes/4)%2==0))) {
            std::array<int64_t,4> shape{};
            if(image)shape={s[0],s[1],s[2],s[3]};
            p.float_losses.emplace(size_t(i),Operation{source->dtype=="Float"?Mode::Narrow:Mode::Widen,
                Reduction::None,*bytes/4,shape,std::nullopt,flat});
            reason.clear();
          }
        }
      }
      p.placement[size_t(i)]=reason.empty()?"completed Float cast":"host: "+reason;
      continue;
    }
    if (check == "dense_linear") {
      try {
        if(n.op=="xdna::_dense_linear_backward.") {
          const auto* x=T(n,0);const auto* dy=T(n,1);const auto* w=T(n,2);
          if(n.args.size()!=6 || !x || !dy || !w || !x->xdna || !dy->xdna || !w->xdna ||
             x->dtype!="BFloat16" || dy->dtype!="BFloat16" || w->dtype!="BFloat16" ||
             x->offset || dy->offset || w->offset || !contiguous(*x) || !contiguous(*dy) || !contiguous(*w) ||
             w->sizes.size()!=2 || n.args[3].kind!=Value::Ints || n.args[4].kind!=Value::Bool || n.args[5].kind!=Value::Bool)
            throw std::invalid_argument("invalid dense backward views");
          const bool folded=!n.args[3].ints.empty();
          dense_linear::Logical op(folded?n.args[3].ints:x->sizes,w->sizes[1],w->sizes[0],0,false,folded);
          if(op.batch<=0 || x->sizes!=op.shape || dy->sizes!=op.result || (!n.args[4].b && !n.args[5].b))
            throw std::invalid_argument("invalid dense backward logical shape");
          op.selected=dense_order(*w,op.weight);
          p.dense_backwards.emplace(size_t(i),dense_linear::Backward{std::move(op),n.args[4].b,n.args[5].b});
          p.placement[size_t(i)]="dense Linear paired backward original event";
          continue;
        }
        const auto whole=[](const Tensor* t) {
          return t && t->sid>=0 && t->xdna && t->dtype=="BFloat16" && t->offset==0 && contiguous(*t);
        };
        const auto* x=T(n,0); const auto* w=T(n,1); const auto* b=T(n,2); const auto* root=T(n,3);
        if(n.args.size()!=7 || !whole(x) || !whole(w) || !whole(root) || w->sid!=root->sid || w->sizes!=root->sizes ||
           w->sizes.size()!=2 || n.args[4].kind!=Value::Ints || n.args[5].kind!=Value::Scalar ||
           (n.args[5].num!=0 && n.args[5].num!=1) || n.args[6].kind!=Value::Bool ||
           (b && (!whole(b) || b->sizes!=std::vector<int64_t>{w->sizes[0]})))
          throw std::invalid_argument("unsupported dense Linear operand views");
        dense_linear::Logical op(n.args[4].ints,w->sizes[1],w->sizes[0],int64_t(n.args[5].num),b!=nullptr,n.args[6].b);
        if(op.batch<=0 || x->sizes!=op.input_shape() || n.out.size()!=1 || !n.out[0] || n.out[0]->sizes!=op.output_shape())
          throw std::invalid_argument("dense Linear logical shape mismatch or empty stage");
        op.selected=dense_order(*root,op.weight);
        p.dense_linears.emplace(size_t(i),std::move(op));
        p.placement[size_t(i)]="dense Linear original event";
      } catch(const std::invalid_argument& e) {p.placement[size_t(i)]=std::string("host: ")+e.what();}
        catch(const std::overflow_error& e) {p.placement[size_t(i)]=std::string("host: ")+e.what();}
      continue;
    }
    if (check == "image_linear") {
      std::string reason="image Linear: outside canonical logical image-root contract";
      try {
        const auto canonical=[](const Tensor* t) {
          return t && t->xdna && t->dtype=="BFloat16" && t->offset==0 && contiguous(*t) &&
              std::all_of(t->sizes.begin(),t->sizes.end(),[](int64_t n){return n>0;});
        };
        if(n.args.size()!=6 || n.args[3].kind!=Value::Ints || n.args[3].ints.size()!=4 ||
            n.args[4].kind!=Value::Scalar || n.args[5].kind!=Value::Scalar || !canonical(T(n,0)) ||
            n.out.size()!=1 || !canonical(n.out[0]?&*n.out[0]:nullptr))throw std::invalid_argument(reason);
        const auto outputs=num(n.args[4]),direction=num(n.args[5]);
        if(outputs<1 || outputs>INT32_MAX || outputs!=std::floor(outputs) || direction<0 || direction>3 || direction!=std::floor(direction))
          throw std::invalid_argument(reason);
        const auto& s=n.args[3].ints;
        image_linear::Plan operation{{{s[0],s[1],s[2],s[3]},int64_t(outputs)},image_linear::Direction(int64_t(direction)),T(n,2)!=nullptr};
        const std::vector<int64_t> image{s[0],s[1],s[2],s[3]},compact{s[0],int64_t(outputs),1,1};
        if(T(n,0)->sizes!=(direction==0?image:compact))throw std::invalid_argument(reason);
        if(direction<3) {
          const auto* other=T(n,1);const auto expected=direction==2?image:
              std::vector<int64_t>{int64_t(outputs),operation.root.columns.logical_columns()};
          if(!canonical(other) || other->sizes!=expected)throw std::invalid_argument(reason);
        } else if(n.args[1].kind!=Value::None)throw std::invalid_argument(reason);
        if(const auto* bias=T(n,2);bias && (!canonical(bias) || direction!=0 || bias->sizes!=std::vector<int64_t>{int64_t(outputs)}))
          throw std::invalid_argument(reason);
        const auto expected=direction==0?compact:direction==1?image:direction==2?
            std::vector<int64_t>{int64_t(outputs),operation.root.columns.logical_columns()}:std::vector<int64_t>{int64_t(outputs)};
        if(n.out[0]->sizes!=expected || !dataflow.read(size_t(i),0) ||
            (direction<3 && !dataflow.read(size_t(i),1)) || (operation.bias && !dataflow.read(size_t(i),2)) ||
            (!n.out_alias.empty() && n.out_alias[0]>=0))throw std::invalid_argument(reason);
        p.image_linears.emplace(size_t(i),std::move(operation));reason.clear();
      } catch(const std::invalid_argument& error){reason=error.what();}
        catch(const std::overflow_error& error){reason=error.what();}
      p.placement[size_t(i)]=reason.empty()?"completed image Linear":reason;
      continue;
    }
    if (check == "adaptive_average") {
      const bool back=n.op=="aten::_adaptive_avg_pool2d_backward.";
      const auto* x=T(n,back?1:0);const auto* dy=back?T(n,0):nullptr;
      const bool is_float=x && x->dtype=="Float";
      const auto canonical=[is_float](const Tensor* t) {
        if(!t || t->sizes.size()!=4 ||
           (is_float ? !float_device_layout::whole_bytes(*t) : !whole(t)) ||
           std::any_of(t->sizes.begin(),t->sizes.end(),[](int64_t n){return n<=0 || n>INT32_MAX;}))return false;
        return t->strides==std::vector<int64_t>{t->sizes[1]*t->sizes[2]*t->sizes[3],
            t->sizes[2]*t->sizes[3],t->sizes[3],1};
      };
      // Distinguish degenerate channels-last strides too: ATen's backward
      // channels-last path has different division/rounding boundaries.
      std::string reason="adaptive average: canonical whole NCHW grids of one supported dtype required";
      if(canonical(x) && (!back || canonical(dy)) &&
          !n.out.empty() && n.out[0] && canonical(&*n.out[0]) &&
          (n.out_alias.empty() || n.out_alias[0]<0) && dataflow.read(size_t(i),0)) {
        try {
          const auto& target=back?dy->sizes:n.out[0]->sizes;
          if(target[0]!=x->sizes[0] || target[1]!=x->sizes[1] ||
             (back && n.out[0]->sizes!=x->sizes) ||
             (!back && (n.args.size()!=2 || n.args[1].ints!=std::vector<int64_t>{target[2],target[3]})))
            throw std::invalid_argument("adaptive average output geometry mismatch");
          const std::array<int64_t,4> shape{x->sizes[0],x->sizes[1],x->sizes[2],x->sizes[3]};
          auto& operations=is_float?p.adaptive_float_pools:p.adaptive_pools;
          operations.emplace(size_t(i),adaptive_pool::SweepPlan(shape,target[2],target[3],back));
          reason.clear();
        } catch(const std::invalid_argument& error){reason=error.what();}
          catch(const std::overflow_error& error){reason=error.what();}
      }
      p.placement[size_t(i)]=reason.empty()?"completed adaptive average":("host: "+reason);
      continue;
    }
    if (check=="scalar_norm") {
      const auto* input=T(n,0);
      const auto* output=n.args.size()==6?T(n,5):nullptr;
      if(input && input->xdna && input->dtype=="BFloat16" &&
         (n.args.size()==5 || (n.args.size()==6 && output && output->xdna && output->dtype=="BFloat16" &&
          output->sizes.empty() && output->strides.empty() && output->offset==0)) &&
         n.args[1].kind==Value::Scalar && num(n.args[1])==2 && n.args[2].kind==Value::None &&
         n.args[3].kind==Value::Bool && !n.args[3].b && n.args[4].kind==Value::None) {
        p.scalar_norms.push_back(size_t(i));
        p.placement[size_t(i)]="gradient_norm: default BF16 L2 scalar";
      } else p.placement[size_t(i)]="host: scalar norm arguments outside default BF16 L2";
      continue;
    }
    auto uniform_rows = check == "add" ? row_initialization::declare_uniform(g, dataflow, size_t(i)) : std::nullopt;
    if (uniform_rows && !grid_ok(&uniform_rows->target.view)) uniform_rows.reset();
    // Dropping a dX stage does not erase its requested weight gradient.
    if (check == "pixel_weight_gradient" && n.args.size()==5 && whole(T(n,0)) && whole(T(n,1)) && whole(T(n,2))) {
      auto dimension=[&](size_t index) {
        const double value=num(n.args[index]);
        return n.args[index].kind==Value::Scalar && value>=1 && value<=kMaxStageChannels && value==std::floor(value)
            ? int64_t(value) : int64_t(0);
      };
      const auto channels=dimension(3),pixels=dimension(4);
      if (channels && pixels) {
        const auto shape=[](const Tensor& tensor){return dw_stream::Shape{tensor.sizes[0],tensor.sizes[1],tensor.sizes[2],tensor.sizes[3]};};
        const dw_operand_geometry::Request request{shape(*T(n,1)),shape(*T(n,0)),shape(*T(n,2)),1,0,false};
        if (auto pixel=dw_execution::declare_pixel(request,pixel_columns::Layout(channels,pixels),conv3x3w_strips,
                                                  program_stream::catalogue()))
          p.dw_declarations.push_back({i,gradient_source::dx_operands(i),std::move(*pixel)});
      }
    }
    if (check == "convolution_backward") {
      if(auto grouped=group_geometry(n,true); grouped && n.args[9].bools[1] && n.out.size()>1 && n.out[1] &&
          whole(&*n.out[1]) && dataflow.read(size_t(i),0) && dataflow.read(size_t(i),1))
        p.grouped_weight_gradients.emplace(size_t(i),*grouped);
      else if(auto spatial=spatial_dw_geometry(n); spatial && dataflow.read(size_t(i),0) && dataflow.read(size_t(i),1))
        p.spatial_weight_gradients.emplace(size_t(i),*spatial);
      else if (auto native = native_dw_geometry(n))
        p.dw_declarations.push_back({i, gradient_source::dx_operands(i), std::move(*native)});
      else if (auto operands = transformed_dw_operands(n))
        p.dw_declarations.push_back({i, gradient_source::dx_operands(i),
            dw_execution::declare_transformed(std::move(*operands), conv3x3w_strips, program_stream::catalogue())});
    }
    if (banned.count(i)) {
      p.placement[size_t(i)] = "host: alone in its submission";
      continue;
    }
    // A forward op whose output nobody holds has no recorded output (the
    // capture keeps outputs weakly): no grid to place it on, so the host.
    // TODO: drop such dead nodes instead of running them (revisit when a
    // step profile shows one).
    const bool output_recorded = !n.out.empty() && n.out[0];
    if ((check == "convolution" || check == "max_pool") && !output_recorded) {
      why = check == "convolution" ? "conv: output unused (not recorded)" : "pool: output unused (not recorded)";
    } else if (check == "convolution") {
      if(const auto grouped=group_geometry(n,false); grouped && dataflow.read(size_t(i),0)) {
        p.grouped_forwards.emplace(size_t(i),*grouped);
        p.placement[size_t(i)]="completed grouped spatial window";
        continue;
      }
      if (const auto* read=dataflow.read(size_t(i),0); read && read->producer &&
          !native_conv_reason(n).empty()) {
        if(auto spatial=spatial_convolution(n,false)) {
          p.spatial_convolutions.emplace(size_t(i),*spatial);
          p.placement[size_t(i)]="completed direct spatial window";
          continue;
        }
      }
      why = conv_reason(n);
      if (why.empty()) {
        st.kind = Kind::Conv;
        // A stride-2 conv runs in its output grid's submission; its input is
        // read (by the phase run) from outside it.  An im2col conv reads its
        // input from the host (im2col_input): an outside input (the image:
        // far fewer channels than the native taps read), or a kernel the
        // native taps do not have.
        st.im2col = im2col_node(n) && (from(i, T(n, 0)) < 0 || !native_conv_reason(n).empty());
        // A transposed conv runs in its output grid's submission too, its
        // input read (by the phase convs) from outside it.
        st.tconv = tconv_node(n);
        const bool s2 = stride2(n) && !st.im2col && !st.tconv;
        st.phase_rows = s2 && dw_phase_input(i);
        st.src = s2 || st.tconv ? -1 : from(i, T(n, 0));
        // A channel view runs from host rows of it: only of a value no stage
        // made (a stage's rows would need a sliced read).
        if (!whole(T(n, 0))) {
          const int pr = producer_of(i, T(n, 0));
          if (st.im2col || s2 || st.tconv || (pr >= 0 && stage_of[size_t(pr)] >= 0))
            why = "conv: a channel view of a stage's output";
        }
        if (st.im2col && st.src >= 0) why = "conv: KxK of a stage's output";  // TODO: an NPU im2col (phase-run style)
        // Every conv runs on its output's grid (stride 2: the half grid,
        // transposed: the double one).
        if (why.empty() && place(st, "fwd", grid_of(*n.out[0]), {}, low->needs) < 0) why = "conv: input not ready for a submission";
      }
    } else if (check == "pixel_weight_gradient") {
      why="pixel weight gradient: deferred dW";
    } else if (check == "max_pool") {
      bool by_max = false;
      why = pool_reason(n, &by_max);
      const auto shape=pool_shape(n.args);
      const auto* input=T(n,0);
      const bool adaptive_next = size_t(i)+1<g.size() &&
          g[size_t(i)+1].op=="aten::_adaptive_avg_pool2d." &&
          dataflow.read(size_t(i)+1,0) && dataflow.read(size_t(i)+1,0)->producer==size_t(i);
      const bool wide_tiled = input && input->sizes.size()==4 && input->sizes[3]>96 &&
          (input->sizes[1]==64 || input->sizes[1]==128);
      // The terminal half-grid has no following convolution to supply geometry.
      const bool terminal_tiled = why.empty() && adaptive_next && input && input->sizes[1]==512;
      const auto stripe=max_pool_plan::describe(n,false);
      const bool split_max=by_max && shape && shape->s==2;
      // Replace split-max's per-block streams by one stripe: at the event
      // the executor borrows completed rows or feeds a compact NCHW BO.
      const auto* pool_read=dataflow.read(size_t(i),0);
      if ((split_max || wide_tiled || terminal_tiled || !why.empty()) && stripe && pool_read && max_pool_plan::fits(*stripe) &&
          (max_pool_plan::candidate_raster(pool_read,false) || (!pool_read->view.pending && max_pool_plan::compact_forward(*stripe)))) {
        p.stripe_pools.emplace(size_t(i),*stripe);
        p.placement[size_t(i)]="completed max pool stripe";why.clear();
      } else if(((!why.empty() && wide_tiled) || terminal_tiled) && shape && input && shape->k==2 && shape->s==2 && shape->p==0 &&
          whole(input) && input->sizes[2]%2==0 && input->sizes[3]%2==0 && dataflow.read(size_t(i),0)) {
        p.tiled_pools.emplace(size_t(i),*dataflow.read(size_t(i),0));
        p.placement[size_t(i)]="completed tiled pool";why.clear();
      } else if (split_max) {
        why = "pool: split-max retired; stripe needs supported geometry and completed rows or a word-aligned compact NCHW allocation";
      } else if (why.empty()) {
        st.kind = Kind::Pool;
        if (place(st, "fwd", grid_of(*n.out[0]), {}, low->needs | (by_max ? fragment_bit("max") : 0u)) < 0) {
          why = "pool: input not ready for a submission";
        }
      } else if (stripe && !max_pool_plan::fits(*stripe)) {
        why = "pool: stripe exceeds core/row limits or has no vertical input; general tap sweep not implemented";
      } else if (stripe && !max_pool_plan::candidate_raster(dataflow.read(size_t(i),0),false)) {
        why = "pool: stripe source is not a resident whole BF16 raster";
      }
    } else if(check=="max_pool_backward") {
      const auto* gradient=T(n,0);const auto* input=T(n,1);const auto* indices=T(n,7);
      why="pool backward: outside whole BF16 stripe and tiled index contracts";
      const auto stripe=max_pool_plan::describe(n,true);
      const auto* owner_read=dataflow.read(size_t(i),7);
      const auto matching_owner=[&] {
        if (!stripe || !owner_read) return false;
        const auto signature=stripe->signature();
        if (!owner_read->producer)
          return !owner_read->view.pending && owner_read->view.pool_stripe_signature==
              std::vector<int64_t>(signature.begin(),signature.end());
        const auto owner=p.stripe_pools.find(*owner_read->producer);
        const auto* write=dataflow.output_write(*owner_read);
        const auto* output=write ? std::get_if<step_graph::Output>(&write->origin) : nullptr;
        return owner!=p.stripe_pools.end() && !owner->second.backward && output && output->index==1 &&
            owner->second.signature()==signature;
      };
      if (stripe && max_pool_plan::fits(*stripe) && matching_owner()) {
        p.stripe_pools.emplace(size_t(i),*stripe);
        p.placement[size_t(i)]="completed max pool stripe backward";why.clear();
      } else if(!pool_bwd_ok(n) && n.args.size()>=8 && whole(gradient) && whole(input) && indices &&
          (input->sizes[1]==64 || input->sizes[1]==128) && input->sizes[3]>96 &&
          input->sizes[0]==gradient->sizes[0] && input->sizes[1]==gradient->sizes[1] &&
          input->sizes[2]==2*gradient->sizes[2] && input->sizes[3]==2*gradient->sizes[3] &&
          indices->xdna && indices->dtype=="Long" && indices->sizes==gradient->sizes && indices->offset==0 && contiguous(*indices) &&
          ints_are(n.args[2],2) && (n.args[3].ints.empty() || ints_are(n.args[3],2)) && ints_are(n.args[4],0) &&
          ints_are(n.args[5],1) && num(n.args[6])==0 && !n.out.empty() && n.out[0] &&
          whole(&*n.out[0]) && n.out[0]->sizes==input->sizes && (n.out_alias.empty() || n.out_alias[0]<0)) {
        const auto* dy=dataflow.read(size_t(i),0);const auto* x=dataflow.read(size_t(i),1);const auto* ix=dataflow.read(size_t(i),7);
        if(dy && x && ix && (ix->producer?p.tiled_pools.count(*ix->producer)!=0:!ix->view.pending)) {
          p.tiled_pool_backwards.emplace(size_t(i),std::array<step_graph::Read,3>{*dy,*x,*ix});
          p.placement[size_t(i)]="completed tiled pool backward";why.clear();
        }
      }
      if (!why.empty() && stripe) {
        if (!matching_owner())
          why="pool backward: no matching stamped stripe indices; arbitrary-index stable scatter not implemented";
        else if (!max_pool_plan::fits(*stripe))
          why="pool backward: stripe exceeds core/row limits; general tap sweep not implemented";
      }
    } else if (check == "batch_norm") {
      const bool train = n.args.size() >= 8 && num(n.args[5]) != 0;
      st.kind = Kind::Bn;
      if (!train) why = "BN: eval mode";
      else if (const int64_t c = T(n, 0) ? T(n, 0)->sizes[1] : 0;
               !per_channel(T(n, 1), c) || !per_channel(T(n, 2), c) ||
               // The runtime accepts a pair of running statistics or neither.
               ((n.args[3].kind != Value::None || n.args[4].kind != Value::None) &&
                (!per_channel(T(n, 3), c) || !per_channel(T(n, 4), c)))) {
        why = "BN: parameters not bf16 per channel";
      } else if (why = linked(st, *low, n); why.empty() && p.stages[size_t(st.src)].tconv) {
        why = "BN: of a transposed conv";  // TODO: stats over the merged rows
      } else if (why.empty() && exports_of(st.src)) {
        why = "BN: its conv has unary exports";  // exports and statistics are exclusive per stream
      }
      if (why.empty()) why = place_linked(st, *low, n);
    } else if (check == "pixel_linear") {
      st.kind=Kind::Conv;
      const auto* input=T(n,0);const auto* weight=T(n,1);
      if (!whole(input) || !whole(weight) || n.args.size()!=6 || n.out.size()!=1 || !n.out[0])
        why="pixel Linear: needs whole BF16 compact input and original weights";
      else {
        try {
          auto dimension=[&](size_t index) {
            const double value=num(n.args[index]);
            if (n.args[index].kind!=Value::Scalar || value<1 || value>kMaxStageChannels || value!=std::floor(value))
              throw std::invalid_argument("invalid pixel dimension");
            return int64_t(value);
          };
          if (n.args[5].kind!=Value::Bool) throw std::invalid_argument("invalid pixel matrix direction");
          const bool direction=n.args[5].b;
          st.pixel_matrix.emplace(dw_stream::Shape{weight->sizes[0],weight->sizes[1],weight->sizes[2],weight->sizes[3]},
              pixel_columns::Layout(dimension(3),dimension(4)),
              direction?pixel_linear::Direction::Transpose:pixel_linear::Direction::Forward);
          const auto expected=st.pixel_matrix->output_shape({input->sizes[0],input->sizes[1],input->sizes[2],input->sizes[3]});
          if (n.out[0]->sizes!=std::vector<int64_t>(expected.begin(),expected.end()))
            throw std::invalid_argument("invalid pixel matrix output");
        } catch (const std::invalid_argument& error) { why=std::string("pixel Linear: ")+error.what(); }
      }
      if (why.empty()) {
        st.src=from(i,input);
        if (place(st,low->executor,grid_of(*n.out[0]),{},low->needs)<0) why="pixel Linear: input not ready";
      }
    } else if (check == "fold_pixels") {
      st.kind = Kind::Fold;
      const auto* x = T(n, 0);
      if (!whole(x) || !window_stream::spatial_channels(x->sizes[0], x->sizes[1], x->sizes[2], x->sizes[3], kMaxStageChannels)) {
        why = "pixel fold: unsupported grid, channel chunks or DMA extent";
      } else if (n.out.size() != 1 || !n.out[0] || n.out[0]->sizes != std::vector<int64_t>{
                     x->sizes[0], window_stream::folded_channels(x->sizes[1], x->sizes[2], x->sizes[3]), 1, 1}) {
        why = "pixel fold: invalid output geometry";
      } else if (place(st, low->executor, grid_of(*n.out[0]), {}, low->needs) < 0) {
        why = "pixel fold: input not ready";
      }
    } else if (check == "unfold_pixels") {
      st.kind = Kind::Broadcast;
      const auto* x = T(n, 0);
      auto dimension = [&](size_t argument, int64_t maximum) {
        if (n.args.size() <= argument || n.args[argument].kind != Value::Scalar) return int64_t(0);
        const double value = num(n.args[argument]);
        return value >= 1 && value <= maximum && std::floor(value) == value ? int64_t(value) : int64_t(0);
      };
      const int64_t channels = dimension(1, kMaxStageChannels), height = dimension(2, 64), width = dimension(3, kMaxStageChannels);
      const auto padded = whole(x) ? window_stream::spatial_channels(x->sizes[0], channels, height, width, kMaxStageChannels)
                                   : std::nullopt;
      if (!padded || x->sizes[2] != 1 || x->sizes[3] != 1 || x->sizes[1] != *padded * height * width ||
          n.out.size() != 1 || !n.out[0] || n.out[0]->sizes != std::vector<int64_t>{x->sizes[0], channels, height, width}) {
        why = "inverse pixel fold: unsupported source or output geometry";
      } else {
        const int64_t stride = channels <= 64 ? 64 : 128;
        st.pixel_unfold.emplace(window_stream::PixelCopyGeometry{x->sizes[0], height, width, stride / 64, stride}, channels);
        if (place(st, low->executor, grid_of(*n.out[0]), {}, low->needs) < 0)
          why = "inverse pixel fold: input not ready";
      }
    } else if (check == "broadcast_pixels") {
      st.kind = Kind::Broadcast;
      const auto* x = T(n, 0);
      const auto* out = T(n, 3);
      const auto extent = [&](size_t argument, int64_t limit) {
        if (n.args.size() <= argument || n.args[argument].kind != Value::Scalar) return int64_t(0);
        const double value = num(n.args[argument]);
        return value >= 1 && value <= limit && std::floor(value) == value ? int64_t(value) : int64_t(0);
      };
      const int64_t height = extent(1, 64), width = extent(2, kMaxStageChannels);
      if (!whole(x) || x->sizes[2] != 1 || x->sizes[3] != 1 ||
          !window_stream::spatial_channels(x->sizes[0], x->sizes[1], height, width, kMaxStageChannels) || !whole(out) ||
          out->sizes != std::vector<int64_t>{x->sizes[0], x->sizes[1], height, width}) {
        why = "pixel broadcast: unsupported grid, channels or destination";
      } else if (place(st, low->executor, grid_of(*out), {}, low->needs) < 0) {
        why = "pixel broadcast: input not ready";
      }
    } else if (check == "mean") {
      st.kind = Kind::Mean;
      const auto* x = T(n, 0);
      // aten::sum with dtype float32 (ScalarType 6): the fp32 total.
      st.total = n.op == "aten::sum.";
      if (st.total ? n.args.size() < 2 || n.args[1].kind != Value::Scalar || num(n.args[1]) != 6
                   : n.args.size() < 2 || n.args[1].kind != Value::None) {
        why = st.total ? "sum: not an fp32 sum" : "mean: a dtype argument";
      } else if (!x || x->dtype != "BFloat16" || x->sizes.size() != 4) {
        // Any width: the sum stream sums per 128-channel block (reduce over
        // one or two planes), the executor adds the blocks' sums.
        why = "mean: input not a bf16 grid";
      } else if (!st.total && x->sizes[0] * x->sizes[1] * x->sizes[2] * x->sizes[3] > (int64_t(1) << 24)) {
        why = "mean: count exceeds the device fold's exact FP32 division";
      } else if (why = linked(st, *low, n); why.empty()) {
        const int src = st.src;
        if (exports_of(src)) {
          why = "mean: its sum has unary exports";  // exports and statistics are exclusive per stream
        } else if (std::any_of(p.stages.begin(), p.stages.end(), [&](const Stage& s) {
                     return s.kind == Kind::Mean && s.src == src;
                   })) {
          why = "mean: its sum has a mean";  // TODO: share the sums (revisit when a graph has two)
        } else {
          why = place_linked(st, *low, n);
        }
      }
    } else if (check == "channel_init") {
      auto described = row_initialization::declare_copy(g, dataflow, cat.value_writes, size_t(i),ready_parents);
      if (const auto* unsupported = std::get_if<channel_writes::Unsupported>(&described)) {
        why = "channel initialization: " + unsupported->reason;
      } else {
        auto init = std::get<row_initialization::CopyWrite>(std::move(described));
        const auto& source = init.value.assignments.back().source;
        const auto alias = [](const Node& node, size_t argument) {
          return node.out_alias.size() == 1 && node.out_alias[0] >= 0 && size_t(node.out_alias[0]) == argument;
        };
        bool predecessor_ready=true,predecessor_roles=true;
        if (!init.whole_target() && !init.ready_target()) {
          const auto& previous=init.preserved();
          const size_t root=std::visit([](const auto& origin){return origin.node;},previous.root);
          const int root_stage=stage_of.at(root);
          const auto* root_constant=root_stage>=0 && p.stages[size_t(root_stage)].row_init
              ? std::get_if<row_initialization::Constant>(&*p.stages[size_t(root_stage)].row_init) : nullptr;
          const auto* root_copy=root_stage>=0 && p.stages[size_t(root_stage)].row_init
              ? std::get_if<row_initialization::Copy>(&*p.stages[size_t(root_stage)].row_init) : nullptr;
          const bool root_ready=std::holds_alternative<row_initialization::OutputRoot>(previous.root) ? root_stage>=0 :
              (root_constant && channel_writes::same_view(root_constant->target.view,init.value.view) &&
               (!std::holds_alternative<row_initialization::ZeroRoot>(previous.root) ||
                std::holds_alternative<row_initialization::ZeroScalar>(root_constant->scalar))) ||
              (std::holds_alternative<row_initialization::WrittenRoot>(previous.root) && root_copy &&
               root_copy->write.ready_target() && channel_writes::same_view(root_copy->write.value.view,init.value.view));
          const int basis_stage=stage_of.at(previous.basis.node);
          const auto* basis_copy=basis_stage>=0 && p.stages[size_t(basis_stage)].row_init
              ? std::get_if<row_initialization::Copy>(&*p.stages[size_t(basis_stage)].row_init) : nullptr;
          predecessor_ready=root_ready && (previous.basis.node==root || (basis_copy &&
              !basis_copy->write.value.assignments.empty() && basis_copy->write.value.assignments.back().node==previous.basis.node &&
              channel_writes::same_view(basis_copy->write.value.view,init.value.view)));
          predecessor_roles=!root_constant || (root_constant->target.argument.elements.empty() &&
              alias(g[root],root_constant->target.argument.index));
        }
        bool source_changes = false;
        for (size_t later = size_t(i) + 1; later < g.size(); ++later)
          for (const auto& write : dataflow.writes[later]) source_changes |= write.view.sid == source.view.sid;
        st.input_projections[0]=projected_input(size_t(i),init.copy.source.index,true);
        if (init.copy.source.index != 0 || !init.copy.source.elements.empty() || !init.copy.target.elements.empty() ||
            !alias(n, init.copy.target.index) || !predecessor_roles) {
          // TODO: nested/list return roles need an event sink with exact paths.
          why = "channel initialization: unsupported tensor argument or return roles";
        } else if ((!st.input_projections[0] &&
                    (!whole(init.value.assignments.back().source_geometry ? &*init.value.assignments.back().source_geometry : &source.view) ||
                     !grid_ok(init.value.assignments.back().source_geometry ? &*init.value.assignments.back().source_geometry : &source.view))) ||
                   init.value.view.offset != 0 || !grid_ok(&init.value.view) ||
                   init.value.view.strides[0] != init.value.view.sizes[1] * init.value.view.strides[1]) {
          // A projected read retains its full parent. Private outputs still
          // require canonical whole-parent strides, including singleton batches.
          why = "channel initialization: needs canonical whole source and parent rows";
        } else if (!predecessor_ready) {
          why = "channel initialization: predecessor has no declared row producer";
        } else if (!source.producer && source.view.pending) {
          why = "channel initialization: source is pending outside this graph";
        } else {
          st.kind = Kind::Layout;
          st.src = st.input_projections[0] ? -1 : from(i, T(n, init.copy.source.index));
          const bool snapshot=source_changes || st.input_projections[0].has_value();
          st.row_init = row_initialization::Copy{std::move(init),snapshot
              ? row_initialization::CopySourceContract{row_initialization::SnapshotRequired{}}
              : row_initialization::CopySourceContract{row_initialization::DirectCompatibility{}}};
          if (place(st, low->executor, grid_of(row_initialization::view(*st.row_init)), {}, low->needs) < 0)
            why = "channel initialization: operands are not ready";
        }
      }
    } else if (check == "constant_init") {
      const auto operation = cat.value_writes.find(n.op);
      const auto* fill = operation == cat.value_writes.end() ? nullptr : std::get_if<channel_writes::Fill>(&operation->second);
      const auto* zero = operation == cat.value_writes.end() ? nullptr : std::get_if<channel_writes::Zero>(&operation->second);
      if (!fill && !zero) {
        why = "constant initialization: missing catalogue constant semantics";
      } else {
        auto declaration = fill ? row_initialization::declare_constant(g, dataflow, size_t(i), fill->target, fill->scalar)
                                : row_initialization::declare_zero(g, dataflow, size_t(i), zero->target);
        if (const auto* unsupported = std::get_if<channel_writes::Unsupported>(&declaration)) {
          why = "constant initialization: " + unsupported->reason;
        } else {
          auto constant = std::get<row_initialization::Constant>(std::move(declaration));
          if (!grid_ok(constant.geometry ? &*constant.geometry : &constant.target.view)) {
            why = "constant initialization: unsupported output grid";
          } else {
            st.kind = Kind::Layout;
            st.row_init = std::move(constant);
            if (place(st, low->executor, grid_of(row_initialization::view(*st.row_init)), {}, low->needs) < 0)
              why = "constant initialization: target dependencies are not ready";
          }
        }
      }
    } else if (check == "unary" || check == "channel_sum") {
      st.kind = Kind::Unary;
      const auto* x = T(n, 0);
      const int pr = x ? producer_of(i, x) : -1;
      const auto f = x ? fresh.find(x->sid) : fresh.end();
      st.src = pr >= 0 && f != fresh.end() && f->second.first == pr && f->second.second == 0 ? stage_of[size_t(pr)] : -1;
      // A whole out= result (mul.out writing the blend) links through its
      // aliased write like any stage input.
      if (st.src < 0 && x && whole(x)) st.src = from(i, x);
      st.c0 = x && !whole(x) ? channel_slice(x) : 0;
      const auto* conv = st.src >= 0 ? &p.stages[size_t(st.src)] : nullptr;
      const auto& cn = conv ? g[size_t(conv->node)] : n;
      // torch.clamp needs at least one bound; a Tensor bound is another overload.
      const bool bounded = n.op != "aten::clamp.out" ||
          (n.args.size() >= 3 && (n.args[1].kind != Value::None || n.args[2].kind != Value::None));
      const auto* unary_out=T(n,1);
      const auto* conv_weight=T(cn,1);
      const bool compact_sigmoid = conv && conv->kind==Kind::Conv && conv->tconv &&
          conv_weight && conv_weight->sizes.size()==4 && conv_weight->sizes[2]==4 && conv_weight->sizes[3]==4 &&
          n.op=="aten::sigmoid.out" && whole(x) && x->sizes.size()==4 && whole(unary_out) &&
          unary_out->sizes==x->sizes && unary_out->dtype==x->dtype && unary_out->sid!=x->sid &&
          x->sizes[1]==3 && x->sizes[2]==128 && x->sizes[3]==128;
      const bool log_sigmoid = n.op == "aten::log_sigmoid_forward.";
      const auto valid_log_output = [&](size_t output) {
        return x && output < n.out.size() && n.out[output] && whole(&*n.out[output]) &&
            n.out[output]->dtype == "BFloat16" && n.out[output]->sizes == x->sizes;
      };
      const bool log_outputs = !log_sigmoid || (n.out.size() == 2 && valid_log_output(0) &&
          (!n.out[1] || valid_log_output(1)));
      if (log_sigmoid && n.out.size() == 2 && n.out[1])
        st.unary_outputs = unary_parameters::Outputs::ValueAndBuffer;
      const bool channel_sum = check == "channel_sum";
      const bool channel_axis = n.args.size() >= 4 && n.args[1].kind == Value::Ints &&
          n.args[1].ints.size() == 1 && (n.args[1].ints[0] == 1 || n.args[1].ints[0] == -3) &&
          n.args[2].kind == Value::Bool && n.args[2].b && n.args[3].kind == Value::None;
      const auto* sum_output = channel_sum ? T(n, 4) : nullptr;
      const bool sum_shape = x && x->sizes.size() == 4 && sum_output && whole(sum_output) &&
          sum_output->dtype == "BFloat16" &&
          sum_output->sizes == std::vector<int64_t>{x->sizes[0], 1, x->sizes[2], x->sizes[3]};
      if (!log_outputs) {
        why = "unary: invalid log-sigmoid outputs";
      } else if (channel_sum && (!channel_axis || !sum_shape)) {
        // TODO: other axes, dropped dimensions and explicit output dtypes need
        // their own layout/reduction recipe, not this per-pixel tile export.
        why = "channel sum: needs channel axis, keepdim and input dtype";
      } else if (!x || x->dtype != "BFloat16" || st.c0 < 0) {
        why = "unary: input not a bf16 channel range";
      } else if (spatial_raster_input(size_t(i),0) && grid_ok(x) && single_block(x->sizes[1])) {
        st.src = -1;
        st.raster_unary = true;
        if (!bounded) why = "unary: clamp without bounds";
        else if (place(st,low->executor,grid_of(*x),{},low->needs) < 0)
          why = "unary: raster dependency is not ready";
      } else if (!compact_sigmoid && (!conv || (conv->kind == Kind::Add ? x->sizes.size() != 4 || x->sizes[1] > 64
                           : conv->kind != Kind::Conv || conv->im2col || conv->tconv || stride2(cn) ||
                             (T(cn, 1)->sizes[2] != 3 && T(cn, 1)->sizes[2] != 1)))) {
        // A 1x1 (pad 0) is the same window conv with only its centre tap, on
        // the same output grid: lab04's output head. A sum or combine stage
        // exports from its one 64-channel plane (lab04's clamp of the blend).
        why = "unary: input not a plain 3x3 or 1x1 NPU conv or a 64-channel sum stage";
      } else if (conv->kind != Kind::Add && (cn.out.empty() || !cn.out[0] || !single_block(cn.out[0]->sizes[1]))) {
        why = "unary: conv wider than 128 channels";
      } else if (std::any_of(p.stages.begin(), p.stages.end(), [&](const Stage& s) {
                   return (s.kind == Kind::Bn || s.kind == Kind::Mean) && s.src == st.src;
                 })) {
        why = "unary: its conv feeds a BatchNorm";
      } else if (!bounded) {
        why = "unary: clamp without bounds";
      } else if (place(st, "fwd", grid_of(*x), {st.src}, low->needs) < 0) {
        why = "unary: input in another submission";
      }
    } else if (check == "activation") {
      // In place too: a consumer then reads the act's input storage, last
      // written by this node (from()).
      st.kind = Kind::Act;
      const auto* input=dataflow.read(size_t(i),0);
      const auto* input_lowering=input && input->producer ? cat.find(g[*input->producer].op) : nullptr;
      const bool deferred_input=input_lowering && input_lowering->deferred_output &&
          dataflow.output(*input)==input_lowering->deferred_output &&
          std::find(low->completed_inputs.begin(),low->completed_inputs.end(),size_t(0))!=low->completed_inputs.end() &&
          std::any_of(p.dw_declarations.begin(),p.dw_declarations.end(),[&](const auto& declaration) {
            return size_t(declaration.node)==*input->producer;
          });
      if (n.op.rfind("aten::leaky_relu", 0) == 0 && num(n.args[1]) > 1.0) why = "act: slope > 1";
      else if((demanded_writers.count(size_t(i)) || deferred_input || spatial_raster_input(size_t(i),0)) &&
              grid_ok(T(n,0)) && activation_slope_exact(n)) {
        // Reuse the existing copy engine at the activation's original event.
        // Every consumer reads real completed rows, including another
        // activation: each original BF16 rounding remains a separate pass.
        // No future buffer or callback after dW jobs have been claimed.
        st.kind=Kind::Add;
        st.scalar="act";
        st.combine=int64_t(1)<<8;
        st.src=from(i,T(n,0));
        if(place(st,low->executor,grid_of(*T(n,0)),{},low->needs)<0)
          why="act: gradient source not ready for a submission";
      } else if (why = linked(st, *low, n); why.empty()) why = place_linked(st, *low, n);
      // A dW reads it as X: the stage writes it instead (a copy: the sum
      // engine's act(prologue) times ones), as zero-padded rows the dW reads
      // in place. Otherwise the act stays its consumers' prologue and the dW
      // packs act(BN(z)) on the host every step. One more pass and buffer.
      // place() stored the stage: change the stored one.
      if (why.empty() && stage_of[size_t(i)] >= 0 && dw_input(i)) {
        auto& placed = p.stages[size_t(stage_of[size_t(i)])];
        placed.kind = Kind::Add;
        placed.scalar = "act";
        placed.combine = int64_t(1) << 8;
      }
    } else if (check == "activation_backward") {
      // ReLU's backward is threshold_backward(grad, result, 0).
      const auto *gt = T(n, 0), *x = T(n, 1);
      st.kind = Kind::Epi;
      st.result_recipe.publication = backward_results::EpilogueRows{};
      // Finished gradients may carry unwritten padding (for example a DMA
      // broadcast). Mask it in the prologue instead of packing on the host.
      st.gradient_inputs = gradient_source::identity({gradient_source::Read{i, 0}}, true);
      const bool relu = n.op == "aten::threshold_backward.";
      // tanh / sigmoid backward read the saved output (argument 1) like a
      // ReLU's result; their derivative is a tagged unary export.
      const bool tanh = n.op == "aten::tanh_backward.grad_input", sigmoid = n.op == "aten::sigmoid_backward.grad_input";
      const bool log_sigmoid = n.op == "aten::log_sigmoid_backward." || n.op == "aten::log_sigmoid_backward.grad_input";
      using backward_mask::Derivative;
      const auto mask_plan = log_sigmoid
          ? backward_mask::Plan{{i,1},backward_mask::LogSigmoid{{i,2}}}
          : tanh || sigmoid
          ? backward_mask::Plan{{i, 1}, backward_mask::Unary{tanh ? Derivative::Tanh : Derivative::Sigmoid}}
          : relu ? backward_mask::Plan{{i, 1}, backward_mask::Relu{}}
                 : backward_mask::Plan{{i, 1}, backward_mask::Leaky{float(num(n.args[2]))}};
      st.mask = mask_plan;
      // Every stage this check builds for the node publishes the same way.
      const backward_results::Publication publication = log_sigmoid && n.op == "aten::log_sigmoid_backward."
          ? backward_results::Publication{backward_results::Rows{}}
          : tanh || sigmoid || log_sigmoid
          ? backward_results::Publication{backward_results::OutRows{}}
          : backward_results::Publication{backward_results::EpilogueRows{}};
      if (tanh || sigmoid || log_sigmoid) {
        st.result_recipe.publication = publication;
      } else if (relu ? num(n.args[2]) != 0 : num(n.args[3]) != 0 || num(n.args[2]) > 1.0) {
        why = "act backward: result form / slope / threshold";
      }
      // A channel slice (a cat's backward) of a dX or an upsample backward
      // (FromDx, FromUp only).
      const int64_t gc0 = whole(gt) ? 0 : channel_slice(gt);
      const bool sliced = gc0 > 0 || !whole(gt);
      bool projected_gradient = false, field_gradient = false;
      if (sliced) {
        const auto* read = dataflow.read(size_t(i), 0);
        if (log_sigmoid) {
          const auto* output = read ? dataflow.output_write(*read) : nullptr;
          const int producer = read && read->producer ? stage_of.at(*read->producer) : -1;
          // Ready external parents resolve from their real row metadata in the
          // handoff pass, never from a slice's strides or an invented output 0.
          projected_gradient = read && !read->producer && !read->view.pending;
          if (producer >= 0) {
            const auto& source = p.stages[size_t(producer)];
            const auto* parent = source.row_init ? &row_initialization::view(*source.row_init) : output ? &output->view : nullptr;
            projected_gradient = parent && row_input_projection::project_read(dataflow, size_t(i), 0, *parent).has_value();
          }
        }
        if (!projected_gradient && read && read->producer) {
          const auto writer=std::find_if(p.optimizer_steps.begin(),p.optimizer_steps.end(),[&](const auto& step) {
            return size_t(step.node)==*read->producer;
          });
          // The full selected state write supplies authority, not a guessed
          // row parent or a dense-gradient fusion of the strided read.
          field_gradient=writer!=p.optimizer_steps.end() && state_field_reads::declared_view(dataflow,*writer,*read).has_value();
          projected_gradient=field_gradient;
        }
      }
      if (why.empty() && ((gc0 < 0 && !field_gradient) || (sliced ? !(single_block(gt->sizes[1]) || (projected_gradient && width_ok(gt->sizes[1]))) : !grid_ok(gt)) || !x ||
                          x->sizes != gt->sizes || x->dtype != "BFloat16")) {
        why = "act backward: not a 64 / 128-ch grid";
      }
      if (why.empty() && log_sigmoid) {
        const auto* buffer=T(n,2);
        if (!buffer || buffer->dtype!="BFloat16" || buffer->sizes!=x->sizes)
          why="log-sigmoid backward: saved buffer is not a matching BF16 grid";
      }
      if (why.empty()) {
        std::vector<int> local;
        // The source's stage fields for gradient gt read by node r (the act
        // backward, or an add whose other operand is an extra term).
        auto match_at = [&](int r, const Tensor* gt, const std::string& source) -> bool {
          st.result_recipe.before_inputs.clear();
          st.result_recipe.sources.clear();
          const int pg = producer_of(r, gt);
          auto fg = fresh.find(gt->sid);
          const bool dx_of_pg = pg >= 0 && fg != fresh.end() && fg->second == std::make_pair(pg, 0);
          // FromUp: pg the upsample backward of (a slice of) conv cv's dX.
          auto from_up = [&] {
            if (!dx_of_pg || !up_bwd_ok(g[size_t(pg)])) return false;
            const auto* u = T(g[size_t(pg)], 0);
            const int cv = producer_of(pg, u);
            auto fu = u ? fresh.find(u->sid) : fresh.end();
            const int64_t uc0 = channel_slice(u);
            if (cv < 0 || uc0 < 0 || fu == fresh.end() || fu->second != std::make_pair(cv, 0) || !conv_bwd_ok(g[size_t(cv)]) ||
                u->sizes[2] != 2 * gt->sizes[2] || u->sizes[3] != 2 * gt->sizes[3] || (gc0 + uc0) % 128) {
              return false;
            }
            st.conv = cv;
            st.up = pg;
            st.c0 = gc0 + uc0;
            st.dx_rows = kind_of(stage_of[size_t(cv)]) == int(Kind::Dx);
            return true;
          };
          const int pdx = pg >= 0 && (kind_of(stage_of[size_t(pg)]) == int(Kind::Dx) || kind_of(stage_of[size_t(pg)]) == int(Kind::Up))
                              ? stage_of[size_t(pg)] : -1;
          auto from_pool = [&] {
                       // A pool backward's result, alone or added to another
                       // gradient (unet: the skip's cat slice).
                       auto fresh_of = [&](int r, const Tensor* t) {
                         const int c = producer_of(r, t);
                         return c >= 0 && !p.stripe_pools.count(size_t(c)) && pool_bwd_ok(g[size_t(c)]) && !g[size_t(c)].out.empty() && g[size_t(c)].out[0] &&
                                g[size_t(c)].out[0]->sid == t->sid ? c : -1;
                       };
                       if (dx_of_pg && !p.stripe_pools.count(size_t(pg)) && pool_bwd_ok(g[size_t(pg)])) {
                         st.conv = pg;
                         st.result_recipe.sources = {{pg, LazyResult::PoolDx}};
                         return true;
                       }
                       const auto& an = g[size_t(pg)];
                       const bool inplace = an.op == "aten::add_.Tensor";
                       if ((an.op != "aten::add.Tensor" && !inplace) || an.args.size() < 3 || num(an.args[2]) != 1.0) return false;
                       // In place (autograd accumulating into the other gradient):
                       // the chain does not write self, so nothing else may read it.
                       if (inplace && T(an, 0))
                         for (int j = pg + 1; j < nn; ++j)
                           if (j != i && read_of(j, T(an, 0))) return false;
                       for (size_t u : {0, 1}) {
                         const auto* other = T(an, 1 - u);
                         if (int c = whole(T(an, u)) ? fresh_of(pg, T(an, u)) : -1; c >= 0 && other &&
                             other->sizes == T(an, u)->sizes) {
                           st.conv = c;
                           st.add = pg;
                           st.extras = {gradient_source::finished(pg, int(1 - u))};
                           st.result_recipe.sources = {{c, LazyResult::PoolDx}, {pg, LazyResult::Add}};
                           return true;
                         }
                       }
                       return false;
                             };
          auto from_add = [&] {
                       // An add of an outside gradient and a stride-2 dX
                       // (FromDx2) or another outside one (FromOutside).
                       const auto& an = g[size_t(pg)];
                       const bool inplace = an.op == "aten::add_.Tensor";
                       if ((an.op != "aten::add.Tensor" && !inplace) || an.args.size() < 3 || num(an.args[2]) != 1.0 ||
                           !T(an, 0) || !T(an, 1) || T(an, 0)->sizes != T(an, 1)->sizes) {
                         return false;
                       }
                       if (inplace)  // the chain does not write self: nothing else may read it
                         for (int j = pg + 1; j < nn; ++j)
                           if (j != i && read_of(j, T(an, 0))) return false;
                       for (size_t u : {0, 1}) {
                         const auto* t = T(an, u);
                         const int c = producer_of(pg, t);
                         auto ft = fresh.find(t->sid);
                         if (c >= 0 && whole(t) && ft != fresh.end() && ft->second == std::make_pair(c, 0) &&
                             conv_bwd_s2_alone_ok(g[size_t(c)])) {
                           st.conv = c;
                           st.add = pg;
                           st.legacy_gradient = "dx2";
                           st.gradient_inputs = phase_inputs(c);
                           st.extras = {gradient_source::finished(pg, int(1 - u))};
                           st.result_recipe.before_inputs = {{pg, LazyResult::Add}};
                           st.result_recipe.sources = {{c, LazyResult::ConvDx}};
                           return true;
                         }
                       }
                       if (channel_slice(T(an, 0)) < 0 || channel_slice(T(an, 1)) < 0) return false;
                       st.add = pg;
                       st.legacy_gradient = "out";
                       st.gradient_inputs = gradient_source::identity({gradient_source::Read{pg, 0}});
                       st.extras = {gradient_source::finished(pg, 1)};  // operand 0: its own gradient
                       st.result_recipe.before_inputs = {{pg, LazyResult::Add}};
                       return true;
                             };
          // The gradient's producer, in the catalogue's order (first match
          // wins; none: an identity pass of an outside gradient).  Only slice,
          // dx and up follow a channel slice of their gradient.
          auto match = [&](const std::string& source) -> bool {
            if (source == "slice") {
              if (!(pdx >= 0 && dx_of_pg && gc0 % 128 == 0)) return false;
              st.legacy_gradient = "slice";
              st.dz = pdx;
              st.c0 = gc0;
              st.gradient_inputs = gradient_source::identity({gradient_source::StageRead{{pdx, gc0}, true}}, true);
              local = {pdx};
              return true;
            }
            if (source == "dx") {
              const int b = dx_of_pg && gc0 % 128 == 0 ? dz_of(pg) : -1;
              if (b < 0) return false;
              st.legacy_gradient = "dx";
              st.result_recipe.sources = {{pg, LazyResult::ConvDx}};
              st.conv = pg;
              st.c0 = gc0;
              st.dz = b;
              st.gradient_inputs = gradient_source::dense(
                  b, p.stages[size_t(b)].kind == Kind::Sum, gradient_source::dx_operands(pg, gc0));
              local = {b};
              return true;
            }
            if (source == "dx_outside") {
              if (!(dx_of_pg && gc0 % 128 == 0 && conv_bwd_ok(g[size_t(pg)]) && whole(T(g[size_t(pg)], 0)) &&
                    dz_of(pg) < 0 && stage_of[size_t(pg)] < 0))
                return false;
              // The fusing stage publishes the conv's dX (ConvDx): a dX two act
              // backwards read (a residual head's r + u) stays one host dX.
              // TODO: several readers of distinct channel slices (a cat after
              // a loss head), as "dx" allows; revisit when a graph has one.
              const auto& dx_out = g[size_t(pg)].out;
              if (dx_out.empty() || !dx_out[0]) return false;
              for (int j = pg + 1; j < nn; ++j)
                if (j != i && read_of(j, &*dx_out[0])) return false;
              st.legacy_gradient = "dx";
              st.result_recipe.sources = {{pg, LazyResult::ConvDx}};
              st.conv = pg;
              st.c0 = gc0;
              st.dz = -1;
              // An identity prologue zeroes the finished dY's padding rows, so
              // NPU rows of an earlier stage (junk at padding) are read in
              // place instead of through a host copy (grad_rows).
              st.gradient_inputs = gradient_source::dense(-1, true, gradient_source::dx_operands(pg, gc0));
              local = {};
              return true;
            }
            if (source == "up") {
              if (!from_up()) return false;
              st.legacy_gradient = "up";
              if (!st.dx_rows) st.result_recipe.sources.push_back({st.conv, LazyResult::ConvDx});
              st.result_recipe.sources.push_back({st.up, LazyResult::Op});
              const auto input = st.dx_rows ? gradient_source::UpsampleSplit{gradient_source::Read{pg, 0}}
                                            : gradient_source::UpsampleSplit{gradient_source::dx_operands(st.conv, st.c0)};
              st.gradient_inputs = gradient_source::identity({input}, true);
              return true;
            }
            if (sliced) return false;
            if (source == "skip") {
              if (!(pg >= 0 && skip_add(pg, st))) return false;
              st.legacy_gradient = "skip";
              st.result_recipe.sources.push_back({st.add, LazyResult::Add});
              local = {st.dz, st.skip};
              return true;
            }
            if (source == "dx2") {
              if (!(dx_of_pg && conv_bwd_s2_alone_ok(g[size_t(pg)]))) return false;
              st.legacy_gradient = "dx2";
              st.result_recipe.sources = {{pg, LazyResult::ConvDx}};
              st.gradient_inputs = phase_inputs(pg);
              st.conv = pg;
              return true;
            }
            if (source == "dxt") {
              if (!(dx_of_pg && tconv_bwd_ok(g[size_t(pg)]))) return false;
              st.legacy_gradient = "dxt";
              st.result_recipe.sources = {{pg, LazyResult::ConvDx}};
              st.gradient_inputs = gradient_source::TransposedSplit{gradient_source::dx_operands(pg),
                                                                    transposed_dw_phases(g[size_t(pg)])};
              st.conv = pg;
              return true;
            }
            if (source == "dx2_pair") {
              if (!s2_dx_pair(pg, st)) return false;
              st.legacy_gradient = "dx2";  // resnet's downsample block: conv1 + the 1x1 shortcut
              st.gradient_inputs = phase_inputs(st.conv, st.conv2);
              return true;
            }
            if (source == "pool") {
              if (!(pg >= 0 && from_pool())) return false;
              st.legacy_gradient = "pool";
              const int64_t kernel = ints_are(g[size_t(st.conv)].args[2], 3) ? 3 : 2;
              st.gradient_inputs = gradient_source::identity(
                  {gradient_source::Merged{gradient_source::PoolDx{{st.conv, 0}, {st.conv, 1}, {st.conv, 7}, kernel}}}, true);
              return true;
            }
            if (source == "add") return pg >= 0 && from_add();  // sets FromDx2 or FromOutside
            TORCH_CHECK(false, "XDNA step planner: unknown gradient source ", source);
          };
          return match(source);
        };
        // The gradient's terms pick the source (catalogue gradient_forms);
        // an unlisted sum is tried with its finished-tensor terms as outside,
        // then peeled: outer adds whose other operand is one finished term
        // become extra identity sources (extras) of the form inside them;
        // last as the top-level add of two finished operands.
        auto gradient = gradient_sum(i, 0, gt);
        st.terms = gradient_source::form_key(gradient.terms);
        auto form = low->forms.find(st.terms);
        // Plan B2: a sum the catalogue does not list, of one conv's dX (dY
        // from a BatchNorm-backward or sum stage) and finished terms, is that
        // dX with the finished terms as extra identity sources (skip
        // connections in any add order); a sum of finished terms only, one of
        // them a stage's rows, an identity sum of them.
        // An unaligned slice is a finished value. Its declared projection
        // must run before materialize, not enter a dense/BFP16 gradient fusion.
        bool matched = projected_gradient;
        if (projected_gradient) st.legacy_gradient = "out";
        if (form == low->forms.end() && !sliced && !log_sigmoid) {
          const auto& recs = gradient.terms;
          const auto& adds = gradient.adds;
          int dx = -1, finished = 0, local_rows = 0;
          for (size_t e = 0; e < recs.size(); ++e) {
            if (recs[e].kind == "dx") dx = dx == -1 ? int(e) : -2;
            else finished += recs[e].kind == "outside" || low->outside_terms.count(recs[e].kind);
            local_rows += recs[e].kind == "rows" || recs[e].kind == "stage";
          }
          auto at_of = [&](const gradient_source::Term& rec) { return T(g[size_t(rec.reader)], size_t(rec.operand)); };
          const bool by_dx = dx >= 0 && finished == int(recs.size()) - 1;
          const bool by_sum = dx == -1 && finished == int(recs.size()) && finished >= 2 && local_rows > 0;
          if (by_dx || by_sum) {
            local.clear();
            if (by_dx) {
              const int cv = producer_of(recs[size_t(dx)].reader, at_of(recs[size_t(dx)]));
              st.legacy_gradient = "dx";
              st.conv = cv;
              st.result_recipe.sources = {{cv, LazyResult::ConvDx}};
              st.dz = dz_of(cv);
              st.gradient_inputs = gradient_source::dense(
                  st.dz, p.stages[size_t(st.dz)].kind == Kind::Sum, gradient_source::dx_operands(cv));
              local.push_back(st.dz);
            } else {
              st.legacy_gradient = "out";
              st.gradient_inputs = gradient_source::Window{};
              st.extras_only = true;
            }
            for (size_t e = 0; e < recs.size(); ++e) {
              if (int(e) == dx) continue;
              const auto* et = at_of(recs[e]);
              const int pr = producer_of(recs[e].reader, et);
              const int ps = recs[e].kind == "outside" || pr < 0 ? -1 : stage_of[size_t(pr)];
              const int64_t ec0 = whole(et) ? 0 : channel_slice(et);
              if (!whole(et) && (ps < 0 || ec0 < 0 || ec0 % 128)) {  // only a stage's block-aligned slice
                st.extras.clear();
                break;
              }
              st.extras.push_back(gradient_source::finished(recs[e].reader, recs[e].operand, ps, ec0));
              if (ps >= 0) local.push_back(ps);
            }
            matched = st.extras.size() + (by_dx ? 1 : 0) == recs.size();
            if (matched) {
              st.sum_adds = adds;
            } else {
              st = Stage();
              st.kind = Kind::Epi;
              st.result_recipe.publication = publication;
              st.node = i;
              st.gradient_inputs = gradient_source::identity({gradient_source::Read{i, 0}});
              st.mask = mask_plan;
              local.clear();
            }
          }
        }
        if (!matched && form == low->forms.end()) {
          std::vector<std::string> v;
          for (size_t a = 0, b; a <= st.terms.size(); a = b + 1) {
            b = st.terms.find('+', a);
            if (b == std::string::npos) b = st.terms.size();
            const auto x = st.terms.substr(a, b - a);
            v.push_back(low->outside_terms.count(x) ? "outside" : x);
          }
          std::sort(v.begin(), v.end());
          std::string key;
          for (const auto& x : v) key += (key.empty() ? "" : "+") + x;
          form = low->forms.find(key);
        }
        if (!matched) matched = form != low->forms.end() && match_at(i, gt, form->second);
        if (!matched && form == low->forms.end() && !sliced && !log_sigmoid) {
          std::vector<std::pair<int, int>> peeled;
          int r = i;
          const Tensor* t = gt;
          for (bool deeper = true; deeper && !matched;) {
            deeper = false;
            const int a = producer_of(r, t);
            if (a < 0) break;
            const auto& an = g[size_t(a)];
            if (!unit_sum(an) || !T(an, 0) || !T(an, 1) || T(an, 0)->sizes != T(an, 1)->sizes) {
              break;
            }
            for (size_t u : {0, 1}) {
              const auto fin = gradient_terms(a, int(u), T(an, u));
              if (fin != "outside" && !low->outside_terms.count(fin)) continue;
              // Whole, or a block-aligned channel slice of a stage's rows
              // (a cat's backward), and the form inside whole.
              const int64_t sc0 = whole(T(an, u)) ? 0 : channel_slice(T(an, u));
              if (!whole(T(an, 1 - u)) || (!whole(T(an, u)) && (fin != "rows" || sc0 < 0 || sc0 % 128))) continue;
              peeled.emplace_back(a, int(u));
              // A transposed dX's stream has no extra source.
              // TODO: dxt and dx2_pair with extras; revisit with a net whose
              // step leaves such a sum to the host.
              static const std::set<std::string> kTakesExtras = {"slice", "up", "dx2", "pool", "dx", "skip"};
              if (auto inner = low->forms.find(gradient_terms(a, int(1 - u), T(an, 1 - u)));
                  inner != low->forms.end() && kTakesExtras.count(inner->second) &&
                  match_at(a, T(an, 1 - u), inner->second)) {
                matched = true;
              } else {
                r = a;
                t = T(an, 1 - u);
                deeper = true;
              }
              break;
            }
          }
          if (matched) {
            // A peeled term a stage makes (a Dx / Up stage's rows, an act
            // backward's gradient) is read from that stage: same submission.
            for (auto [a, u] : peeled) {
              const int pr = producer_of(a, T(g[size_t(a)], size_t(u)));
              const int ps = pr >= 0 ? stage_of[size_t(pr)] : -1;
              const auto* et = T(g[size_t(a)], size_t(u));
              st.extras.push_back(gradient_source::finished(a, u, ps, whole(et) ? 0 : channel_slice(et)));
              if (ps >= 0) local.push_back(ps);
            }
          }
        }
        if (!matched && form == low->forms.end() && st.terms.find('+') != std::string::npos) {
          // The top-level add's operands as finished tensors.
          if (auto top = low->forms.find("outside+outside"); top != low->forms.end()) matched = match_at(i, gt, top->second);
        }
        // The compatibility matcher can reset Stage after a speculative
        // match. Retain origins independently without changing that policy.
        // TODO(B2): retire reset-dependent matching after generic lowering.
        // Legacy source labels remain report data, not scheduling policy.
        st.gradient = std::move(gradient);
        if (!matched && sliced) why = "act backward: a channel slice of another gradient";
        const int s = why.empty() ? place(st, "bwd", grid_of(*gt), local, low->needs) : -1;
        if (!why.empty() || (s < 0 && sliced)) {
          // A slice is no outside gradient (an identity conv of whole rows).
          if (why.empty()) why = "act backward: gradient not ready";
        } else if (s < 0 && !local.empty()) {
          // Its dX in another submission: the gradient as an outside input.
          Stage o;
          o.kind = Kind::Epi;
          o.result_recipe.publication = publication;
          o.node = i;
          o.gradient = st.gradient;
          o.gradient_inputs = gradient_source::identity({gradient_source::Read{i, 0}}, true);
          o.mask = mask_plan;
          if (place(o, "bwd", grid_of(*gt), {}, low->needs) < 0) why = "act backward: gradient not ready";
        } else if (s < 0) {
          why = "act backward: gradient not ready";
        } else {
          for (const auto& effect : p.stages[size_t(s)].results.deferred)
            if (effect.kind == LazyResult::Add) fused_adds.insert(effect.node);
        }
      }
    } else if (check == "batch_norm_backward") {
      st.kind = Kind::BnB;
      st.result_recipe.publication = backward_results::BatchNormRows{};
      const auto* z = T(n, 1);
      if (n.args.size() < 10 || num(n.args[7]) == 0) why = "BN backward: eval mode";
      else if (!grid_ok(z) || !per_channel(T(n, 2), z->sizes[1])) why = "BN backward: not a 64 / 128-ch bf16 grid";
      else if (why = linked(st, *low, n); !why.empty()) {
      } else if (const auto& e = p.stages[size_t(st.src)]; e.mask && e.mask->tagged()) {
        why = "BN backward: of a unary backward";  // its tagged exports carry no statistic sums
      } else if (p.stages[size_t(st.src)].consumer >= 0 &&
                 [&] {
                   Stage d;  // a second BatchNorm of that gradient (FromEpi)
                   d.kind = Kind::Epi;
                   d.node = i;
                   d.legacy_gradient = "epi";
                   d.result_recipe.publication = backward_results::NoNode{};
                   d.mask = backward_mask::Plan{{i, 1}, backward_mask::Linear{}};
                   d.skip = st.src;
                   d.gradient_inputs = gradient_source::identity({gradient_source::StageRead{{st.src, 0}, false}});
                   const int ds = place(d, "bwd", grid_of(*z), {st.src}, cat.stage_needs("epi"));
                   if (ds >= 0) st.src = ds;
                   return ds < 0;
                 }()) {
        why = "BN backward: its gradient's second reader in another submission";
      } else if (int s = -1; (why = place_linked(st, *low, n, &s)).empty()) {
        p.stages[size_t(st.src)].consumer = s;
      }
    } else if (uniform_rows) {
      st.kind = Kind::Layout;
      st.row_init = std::move(*uniform_rows);
      if (place(st, low->executor, grid_of(row_initialization::view(*st.row_init)), {}, cat.stage_needs("layout")) < 0)
        why = "uniform rows: scalar operands are not ready";
    } else if (check == "add" && n.op == "aten::add_.Tensor" && !grid_ok(T(n, 0))) {
      why = no_engine(n);  // an in-place add of anything but a stage grid (BatchNorm's counter)
    } else if (check == "add") {
      const auto* composite_read0=dataflow.read(size_t(i),0);
      const auto* composite_read1=dataflow.read(size_t(i),1);
      const auto composite0=composite_read0?flat_composite::operand(g,dataflow,*composite_read0,cat.value_views,p.composite_operations):std::nullopt;
      const auto composite1=composite_read1?flat_composite::operand(g,dataflow,*composite_read1,cat.value_views,p.composite_operations):std::nullopt;
      const bool composite=composite0 && composite1 && composite0->layout.same(composite1->layout) &&
          !n.out.empty() && n.out[0] && composite0->layout.whole(*n.out[0]) &&
          (n.out_alias.empty() || n.out_alias[0]<0);
      for (size_t argument : {size_t(0), size_t(1)})
        st.input_projections[argument]=projected_input(size_t(i),argument);
      // Forward residual add (in place too: torchvision's out += identity,
      // a reader of its self then links to it in from()), or a backward
      // skip sum no act backward takes.
      Stage sk;
      sk.node = i;
      // Written snapshots are finished values. Keep their ordinary BF16 add:
      // an identity-gradient sum would requantize them through BFP16.
      // Explicit completed-value consumers need original-event Combine,
      // not a promise that some backward reader will take this sum.
      bool written_sum = demanded_writers.count(size_t(i))!=0;
      if (unit_sum(n))
        for (size_t argument : {size_t(0), size_t(1)}) {
          const auto& projection = st.input_projections[argument];
          const auto projected_writer = projection ? row_input_projection::read_value(*projection).producer : std::nullopt;
          const int producer = projection ? (projected_writer ? stage_of.at(*projected_writer) : -1) : from(i, T(n, argument));
          written_sum = written_sum || (producer >= 0 && p.stages[size_t(producer)].row_init.has_value());
        }
      // TODO: an in-place skip sum as its own stage (its rows written back
      // into self); revisit when a graph leaves one to the host.
      if (!composite && !written_sum && n.op == "aten::add.Tensor" && skip_add(i, sk) && !read_by_act_bwd(i)) {
        sk.kind = Kind::Sum;
        sk.result_recipe.publication = backward_results::Rows{};
        if (place(sk, "bwd", grid_of(*T(n, 0)), {sk.dz, sk.skip}, low->needs) < 0) {
          why = "skip add: operands in another submission";
        }
      } else if (!composite && !written_sum && skip_add(i, sk) && read_by_act_bwd(i)) {
        why = "";  // the act backward that reads it takes it (FromSkip)
      } else if (std::vector<int> locals; !composite && !written_sum && conv_dy_sum(i, sk, locals)) {
        // A gradient sum of finished terms that only conv backwards read as
        // their dY (lab04: the first VGG conv's dY, the clone's part
        // gradient plus the relu path's): an identity sum stage (a linear
        // epilogue of its extras); the add runs on the host only if read.
        if (place(sk, "bwd", grid_of(*T(n, 0)), locals, cat.stage_needs("epi")) < 0)
          why = "gradient sum: terms in another submission";
      } else if (!composite && !written_sum && backward_gradient_sum(i)) {
        // A gradient sum its backward reader takes (skip sum, extra).
        why = kUnclaimedGradientSum;
      } else {
        const auto *a = T(n, 0), *b = T(n, 1);
        const auto grid = [&](size_t argument) {
          return composite || grid_ok(T(n, argument)) || st.input_projections[argument].has_value();
        };
        st.kind = Kind::Add;
        // A product (the combine engine): exact like torch (one rounding of
        // the exact fp32 product). A 1-channel operand broadcasts into the
        // other's channels (lab04's mask) when those fit one 8-channel block.
        const bool product = n.op == "aten::mul.Tensor" || n.op == "aten::mul.out";
        // a - b as a + (-b): negation is exact, so one rounding like torch.
        const bool difference = n.op == "aten::sub.Tensor" || n.op == "aten::sub.out";
        const bool quotient = n.op == "aten::div.Tensor" || n.op == "aten::div.out";
        // A constant operand: a scalar, a 0-dim tensor (read at run time) or
        // one bf16 value per channel of x ([1, C, 1, 1] or [C, 1, 1]).
        const auto constant = [&](size_t argument, const Tensor* x) {
          if (argument >= n.args.size()) return false;
          const auto& v = n.args[argument];
          if (v.kind == Value::Scalar) return true;
          if (v.kind != Value::Tensor_) return false;
          const auto& c = v.t;
          if (c.sizes.empty()) return true;
          if (x && c.sizes == x->sizes && uniform(i, &c, 0)) return true;
          const int64_t channels = x && x->sizes.size() == 4 ? x->sizes[1] : -1;
          return c.dtype == "BFloat16" && ((c.sizes.size() == 4 && c.sizes[0] == 1 && c.sizes[1] == channels &&
                                            c.sizes[2] == 1 && c.sizes[3] == 1) ||
                                           (c.sizes.size() == 3 && c.sizes[0] == channels && c.sizes[1] == 1 &&
                                            c.sizes[2] == 1));
        };
        // A [1, C, 1, 1] constant is a 4-D grid too: it is the constant
        // whenever its shape differs from the tensor operand's.
        const auto other = [&](const Tensor* c, const Tensor* x) { return !grid(c == a ? 0 : 1) || c->sizes != x->sizes; };
        // pow(x, 2) is x * x (torch squares in float: one rounding of the
        // exact product), pow(x, 1) a copy and -x exact: the affine path
        // with no constant operand ("square" reads x twice).
        const bool power = n.op.rfind("aten::pow.Tensor_Scalar", 0) == 0, negation = n.op.rfind("aten::neg", 0) == 0;
        if (power && grid(0) && n.args.size() >= 2 && (num(n.args[1]) == 2.0 || num(n.args[1]) == 1.0))
          st.scalar = num(n.args[1]) == 2.0 ? "square" : "copy";
        else if (negation && grid(0))
          st.scalar = "neg";
        else if (power || negation)
          why = power ? "pow: input not a whole bf16 NPU grid or an exponent other than 1 and 2"
                      : "neg: input not a whole bf16 NPU grid";
        else if (grid(0) && constant(1, a) && other(b, a) && (product || difference || quotient || n.op == "aten::add.Tensor"))
          st.scalar = product ? "mul" : difference ? "sub" : quotient ? "div" : "add";
        else if (difference && grid(1) && constant(0, b) && other(a, b))
          st.scalar = "rsub";
        else if ((product || n.op == "aten::add.Tensor") && grid(1) && constant(0, b) && other(a, b))
          st.scalar = product ? "mul" : "add";  // c * x, c + x: the tensor is argument 1
        if (!st.scalar.empty() && st.scalar != "square" && st.scalar != "copy" && st.scalar != "neg") {
          st.scalar_tensor = st.scalar == "rsub" || (constant(0, b) && grid(1) && !(grid(0) && constant(1, a))) ? 1 : 0;
          const auto& c = n.args[size_t(1 - st.scalar_tensor)];
          st.uniform_constant = c.kind == Value::Tensor_ && !c.t.sizes.empty() && uniform(i, &c.t, 0);
        }
        if (!st.scalar.empty()) st.input_projections[size_t(1 - st.scalar_tensor)].reset();
        if (!n.out_alias.empty() && n.out_alias[0] >= 0 && !whole(T(n, size_t(n.out_alias[0]))))
          why = "add: needs a whole BF16 output destination";
        const auto broadcast = [&](const Tensor* one, const Tensor* many) {
          return one && many && one->sizes.size() == 4 && same_grid(*one, *many) && one->sizes[1] == 1 &&
                 many->sizes[1] > 1 && many->sizes[1] <= 8;
        };
        if (!why.empty()) {
        } else if (!st.scalar.empty()) {
          st.combine = int64_t(1) << 8;  // x's affine prologue times source 1 (ones, or x for a square)
          // Reuse this lowering's selected scalar operand and alpha guard.
          // The catalogue predicate requests its previous rounded value even
          // when that value is an external pending expression, not a link.
          const bool alpha_ok=product || quotient || power || negation ||
              (n.args.size()>=3 && num(n.args[2])==1.0);
          if(alpha_ok && low->completed_predicate=="scalar_combine")
            if(const auto* read=dataflow.read(size_t(i),size_t(st.scalar_tensor)); read && read->producer)
              required.insert(*read->producer);
          // The constant is no stage: only the tensor operand links.
          if (!alpha_ok) {
            why = st.scalar + ": alpha";
          } else if (why = linked(st, *low, n); why.empty()) {
            const int tensor_stage = st.scalar_tensor ? st.src2 : st.src;
            if (tensor_stage >= 0 && (p.stages[size_t(tensor_stage)].kind == Kind::Bn ||
                                      p.stages[size_t(tensor_stage)].kind == Kind::Act))
              why = st.scalar + ": operand a pending BatchNorm / activation";
            else if (!st.scalar_tensor)
              why = place_linked(st, *low, n);
            else if (place(st, low->executor, grid_of(*b), {}, low->needs) < 0)  // argument 0 is the constant
              why = st.scalar + ": inputs not ready";
          }
        } else if (quotient) {
          // TODO: a tensor divisor (one rounding of x / y needs a divide, not
          // the combine engine's multiply).
          why = grid_ok(a) ? "div: not a constant divisor" : "div: dividend not a whole bf16 NPU grid";
        } else if (!product && (n.args.size() < 3 || num(n.args[2]) != 1.0)) {
          why = "add: alpha";
        } else if ((product || difference) && (!a || !b)) {
          // TODO: a materialize prologue (x * c, c - x: one rounding like torch).
          why = product ? "mul: a scalar operand" : "sub: a scalar operand";
        } else if (!grid(0) || !grid(1)) {
          why = product ? "mul: operands not whole bf16 NPU grids"
                : difference ? "sub: operands not whole bf16 NPU grids"
                             : "add: not two 64 / 128-ch (blocks) grids";
        } else if (a->sizes != b->sizes && !(product && (broadcast(a, b) || broadcast(b, a)))) {
          why = product ? "mul: operands neither equal nor a 1-channel broadcast into <= 8 channels"
                : difference ? "sub: operands of different shapes"
                             : "add: not two 64 / 128-ch (blocks) grids";
        } else {
          if (product) {
            st.combine = int64_t(1) << 8;  // source 1 multiplies source 0
            if (broadcast(a, b)) st.combine |= b->sizes[1] << 2;
            if (broadcast(b, a)) st.combine |= a->sizes[1] << 10;
          }
          st.subtract = difference;
          if(composite) {
            // Operation/alpha/shape eligibility above is shared with ordinary
            // Combine lowering. Only its completed-value storage is piecewise.
            p.composite_operations.emplace(size_t(i),flat_composite::Operation{size_t(i),composite0->layout,
                {composite0->sources,composite1->sources},{*composite_read0,*composite_read1},difference?int64_t(2)<<8:st.combine,false});
            p.placement[size_t(i)]="completed composite combine";
          }
          why = composite ? std::string{} : linked(st, *low, n);
          // The negation folds into source 1's prologue only without a pending
          // BatchNorm or activation there (-act(z) is no affine of z). With
          // one, or an outside subtrahend (its lazy value may carry one the
          // plan cannot see), the combine engine subtracts (operation 2), one
          // rounding too.
          if (!composite && why.empty() && difference &&
              (st.src2 < 0 || p.stages[size_t(st.src2)].kind == Kind::Bn ||
               p.stages[size_t(st.src2)].kind == Kind::Act)) {
            st.subtract = false;
            st.combine = int64_t(2) << 8;
          }
          if (!composite && why.empty()) why = place_linked(st, *low, n);
        }
      }
    } else if (check == "upsample_backward") {
      if (!(up_bwd_ok(n) && read_sliced(i) && [&] {
                 // Its input (a slice of) a conv backward's dX.
                 const auto* u = T(n, 0);
                 const int cv = producer_of(i, u);
                 auto fu = u ? fresh.find(u->sid) : fresh.end();
                 const int64_t uc0 = channel_slice(u);
                 if (cv < 0 || uc0 < 0 || uc0 % 128 || fu == fresh.end() || fu->second != std::make_pair(cv, 0) ||
                     !conv_bwd_ok(g[size_t(cv)]) || !n.out[0] || !grid_ok(&*n.out[0])) {
                   return false;
                 }
                 st.kind = Kind::Up;
                 st.result_recipe.publication = backward_results::Rows{};
                 st.conv = cv;
                 st.c0 = uc0;
                 st.dx_rows = kind_of(stage_of[size_t(cv)]) == int(Kind::Dx);
                 if (!st.dx_rows) st.result_recipe.sources = {{cv, LazyResult::ConvDx}};
                 const auto input = st.dx_rows ? gradient_source::UpsampleSplit{gradient_source::Read{i, 0}}
                                               : gradient_source::UpsampleSplit{gradient_source::dx_operands(cv, uc0)};
                 st.gradient_inputs = gradient_source::Upsample{input};
                 return place(st, "bwd", grid_of(*n.out[0]), {}, low->needs) >= 0;
               }())) {
        why = no_engine(n);
      }
    } else if (check == "convolution_backward") {
      if(const auto grouped=group_geometry(n,true); grouped && dataflow.read(size_t(i),0)) {
        if(n.args[9].bools[0] && !n.out.empty() && n.out[0] && whole(&*n.out[0]))
          p.grouped_backwards.emplace(size_t(i),*grouped);
        if(p.grouped_backwards.count(size_t(i)) || p.grouped_weight_gradients.count(size_t(i))) {
          p.placement[size_t(i)]="completed grouped spatial backward";
          continue;
        }
      }
      if(const auto* read=dataflow.read(size_t(i),0); read && read->producer &&
         !conv_bwd_ok(n) && !conv_bwd_s2_ok(n) && !tconv_bwd_ok(n)) {
        if(auto spatial=spatial_convolution(n,true)) {
          p.spatial_backwards.emplace(size_t(i),*spatial);
          p.placement[size_t(i)]="completed direct spatial window dX";
          continue;
        }
      }
      // Fused ones get "dX in #k" below; the rest run per op (NPU or CPU).
      why = conv_bwd_ok(n) || conv_bwd_s2_ok(n) ? "conv backward: dX not part of a submission"
                                                 : "conv backward: outside the stage set";
      // TODO(step 5): a Dx of an outside dY (a cat read by the net's last
      // conv, no BatchNorm after it): its dX conv from outside rows, as
      // FromUp's; not in the benchmark set's census (their cat convs are
      // followed by a BatchNorm).
      // A dX read in channel slices, or only by max pool backwards (unet's
      // and vgg's encoder: the pool backward reads the Dx rows; an act
      // backward reading the dX fuses it instead).
      if (int b = read_sliced(i) || dx_read_only_by_pool_backward(i) || dx_read_by_direct_spatial(i) ? dz_of(i) : -1; b >= 0) {
        st.kind = Kind::Dx;
        st.result_recipe.publication = backward_results::DxRows{};
        st.result_recipe.sources = {{i, LazyResult::DwOnly}};
        st.conv = i;
        st.dz = b;
        st.gradient_inputs = gradient_source::dense(b, p.stages[size_t(b)].kind == Kind::Sum, gradient_source::dx_operands(i));
        if (place(st, "bwd", grid_of(*T(n, 1)), {b}, low->needs) >= 0) why = "";
      } else if (int b = conv_bwd_ok(n) && whole(T(n, 0)) ? dz_of(i) : -1;
                 b >= 0 && p.stages[size_t(b)].extras_only && p.stages[size_t(b)].node > 0 &&
                 unit_sum(g[size_t(p.stages[size_t(b)].node)])) {
        // dY an identity sum stage (conv_dy_sum): the dX of its rows.
        st.kind = Kind::Dx;
        st.result_recipe.publication = backward_results::DxRows{};
        st.result_recipe.sources = {{i, LazyResult::DwOnly}};
        st.conv = i;
        st.dz = b;
        st.gradient_inputs = gradient_source::dense(b, false, gradient_source::dx_operands(i));
        if (place(st, "bwd", grid_of(*T(n, 1)), {b}, low->needs) >= 0) why = "";
      } else if (conv_bwd_ok(n) && dz_of(i) < 0 && whole(T(n, 0)) &&
                 (dx_read_only_by_pool_backward(i) || read_sliced(i) || dx_read_by_direct_spatial(i) || dx_unfused(i))) {
        // A finished dY (a loss gradient part) whose dX only max pool
        // backwards read (lab04's perceptual VGG), that is read in channel
        // slices (a cat's sources, run_conv_multi_source) or that no reader
        // fuses (dx_unfused: a lone conv's input gradient): the dX rows as a
        // Dx stage of the tensor (gradient_source::Dense with no stage), a
        // one-node plan when nothing else joins; the pool backward's epilogue
        // reads them as a finished tensor (prepare_pool), the host the
        // slices. An act backward reading the whole dX fuses it instead
        // (dx_outside). Phase and transposed gradients retain their own
        // input recipes below.
        st.kind = Kind::Dx;
        st.result_recipe.publication = backward_results::DxRows{};
        st.result_recipe.sources = {{i, LazyResult::DwOnly}};
        st.conv = i;
        st.dz = -1;
        // Prologue: the finished dY's padding rows zeroed (as dx_outside).
        st.gradient_inputs = gradient_source::dense(-1, true, gradient_source::dx_operands(i));
        if (place(st, "bwd", grid_of(*T(n, 1)), {}, low->needs) >= 0) why = "";
      } else if (conv_bwd_s2_alone_ok(n) && dz_of(i) < 0 && whole(T(n, 0)) && dx_unfused(i)) {
        // A stride-2 dX of a finished dY that no reader fuses (a lone
        // stride-2 conv's input gradient): the FromDx2 epilogue stage at the
        // conv node itself, its mask linear (the phase convs, the merge,
        // the identity conv; no activation backward to fold in).
        st.kind = Kind::Epi;
        st.conv = i;
        st.legacy_gradient = "dx2";
        st.gradient_inputs = phase_inputs(i);
        st.mask = backward_mask::Plan{{i, 1}, backward_mask::Linear{}};
        // The original node still owns dW/dB. Publishing no rows here would
        // compute device dX, then replace it with a deferred CPU recomputation.
        st.result_recipe.publication = backward_results::DxRows{};
        st.result_recipe.sources = {{i, LazyResult::DwOnly}};
        if (place(st, "bwd", grid_of(*T(n, 1)), {}, low->needs | kEpilogue) >= 0) why = "";
      } else if (tconv_bwd_ok(n) && dz_of(i) < 0 && whole(T(n, 0)) && dx_unfused(i)) {
        st.kind = Kind::Dx;
        st.conv = i;
        st.legacy_gradient = "dxt";
        st.gradient_inputs = gradient_source::TransposedSplit{gradient_source::dx_operands(i),transposed_dw_phases(n)};
        st.result_recipe.publication = backward_results::DxRows{};
        st.result_recipe.sources = {{i, LazyResult::DwOnly}};
        if (place(st, "bwd", grid_of(*T(n, 1)), {}, low->needs) >= 0) why = "";
      }
    } else if (check == "optimizer") {
      // _fused_adam_ / _fused_adamw_: self, grads, exp_avgs, exp_avg_sqs,
      // max_exp_avg_sqs, state_steps, lr, beta1, beta2, weight_decay, eps,
      // amsgrad, maximize, grad_scale, found_inf.  One weight-update
      // submission at this node: every parameter's dW that a conv backward of
      // this graph made (the host-stepped ones' too: run_dw_batch joins them),
      // then the optimizer step of the engine's parameters.  The other
      // parameters take the host optimizer.
      const bool plain = optimizer_plain(n);
      std::vector<int> dws;
      std::vector<optimizer_execution::ParameterRequest> parameters;
      std::vector<optimizer_execution::Gradient> gradients;
      std::vector<optimizer_execution::FlatRequest> flat;
      std::vector<optimizer_execution::DenseRequest> dense;
      for (size_t k = 0; plain && k < n.args[0].list.size(); ++k) {
        auto at = [&](size_t a) -> const Value& { return n.args[a].list[k]; };
        if (n.args[1].list.size() <= k || n.args[2].list.size() <= k || n.args[3].list.size() <= k) break;
        if (at(1).kind != Value::Tensor_) continue;
        // Every optimizer argument needs its original gradient read, even
        // when Dense owns the update and bypasses flat/native admission.
        const step_graph::Argument read{1, {k}};
        const auto& source = gradients.emplace_back(optimizer_execution::Gradient{k, read,
            optimizer_execution::gradient_source(dataflow, size_t(i), read, [&](size_t producer) {
              const auto* lowering = cat.find(g[producer].op);
              return lowering && lowering->deferred_batch == "dw" ? lowering->deferred_output : std::optional<size_t>{};
            })}).source;
        const auto* parameter=dataflow.read(size_t(i),0,{k});
        const auto* m=dataflow.read(size_t(i),2,{k});
        const auto* v=dataflow.read(size_t(i),3,{k});
        bool dense_root=parameter && ((parameter->view.field_root && parameter->view.field_root->dense_k) || dense_uses.count(parameter->view.sid));
        if(parameter && !dense_root) {
          try { dense_root=bool(cached_dense(parameter->view)); }
          catch(const std::invalid_argument&) {} catch(const std::overflow_error&) {}
        }
        if(dense_root && m && v && parameter->view.sizes.size()==2) {
          try {
            const auto state=dense_order(parameter->view,dense_linear::WeightLayout(parameter->view.sizes[1],parameter->view.sizes[0]));
            std::vector<dense_linear::RootPlan::Term> terms;
            for(const auto& [event,op]:p.dense_backwards) {
              const auto* weight=dataflow.read(event,2);
              if(op.need_weight && weight && weight->view.sid==parameter->view.sid && weight->producer==parameter->producer)
                terms.push_back({event,op.forward.weight});
            }
            const auto votes=dense_bias_votes[parameter->view.sid];
            optimizer_execution::DenseUpdate update{{*parameter,*m,*v},dense_linear::RootPlan({state},terms,state),
                (votes[0] || votes[1]) ? votes[1]>=votes[0] : parameter->view.dense_forward_bias.value_or(false)};
            auto gradient=optimizer_execution::dense_gradient(update,g,dataflow,size_t(i),{1,{k}});
            for(const auto& add:gradient.adds) p.dense_adds.try_emplace(add.event,add,state);
            dense.push_back({k,std::move(update),std::move(gradient)});
          } catch(const std::invalid_argument&) {} catch(const std::overflow_error&) {}
          if(!dense.empty() && dense.back().index==k)
            dense.back().update.validate_packs(instruction_binding::kRegion);
          continue;
        }
        if (at(0).kind == Value::Tensor_ && at(2).kind == Value::Tensor_ && at(3).kind == Value::Tensor_ &&
            optimizer_param_ok(at(0).t, at(1).t, at(2).t, at(3).t)) {
          parameters.push_back(optimizer_execution::state_request(k, optimizer_execution::require_state(adam_layout::initial_state_layout(
              at(0).t.sizes[1], at(0).t.sizes[0], adam_engine::stride2_tap_counts()), program_stream::catalogue()),
              dataflow, size_t(i), {0, {k}}, {2, {k}}, {3, {k}}));
        }
        bool flat_source = true, spatial_gradient = false;
        if (const auto* dw = std::get_if<optimizer_execution::DwGradient>(&source)) {
          dws.push_back(int(dw->producer));
          flat_source = false;
          if (at(0).kind == Value::Tensor_) {
            const auto& sizes = at(0).t.sizes;
            if (const auto shape=parameter_pack::original_shape(sizes.size(),[&](size_t d){return sizes[d];})) {
              const dw_stream::Shape weight{shape->cout,shape->cin,shape->kernel,shape->kernel};
              const auto spatial = p.spatial_weight_gradients.find(dw->producer);
              const auto grouped = p.grouped_weight_gradients.find(dw->producer);
              spatial_gradient = (spatial != p.spatial_weight_gradients.end() && spatial->second.weight == weight) ||
                                 (grouped != p.grouped_weight_gradients.end() && grouped->second.weight() == weight);
              flat_source = spatial_gradient;
              for (const auto& declared : p.dw_declarations)
                if (declared.node == int(dw->producer) && dw_execution::flat_output(declared.recipe, weight))
                  flat_source = true;
            }
          }
        }
        // TODO: other inverse transforms and already-completed raw gradients
        // need declared device transfers, not a host bridge.
        if (flat_source && (parameters.empty() || parameters.back().index != k) && at(0).kind == Value::Tensor_ &&
            at(2).kind == Value::Tensor_ && at(3).kind == Value::Tensor_ &&
            optimizer_flat_ok(at(0).t, at(1).t, at(2).t, at(3).t)) {
          flat.push_back(optimizer_execution::flat_request(k, dataflow, size_t(i), {0, {k}}, {2, {k}}, {3, {k}}));
          flat.back().compact_gradient = spatial_gradient;
          // A stage of this graph reads the parameter as a coefficient field:
          // the step can write it there. Without that reader no field exists
          // and the packing engine is not declared for it.
          const int64_t sid = at(0).t.sid;
          for (size_t r = 0; sid >= 0 && !flat.back().fields && r < g.size(); ++r)
            if (const auto* reader = cat.find(g[r].op))
              for (size_t a : reader->coefficient_fields)
                if (a < g[r].args.size() && g[r].args[a].kind == Value::Tensor_ && g[r].args[a].t.sid == sid)
                  flat.back().fields = program_stream::catalogue().select("parameter_pack", std::nullopt).needs;
        }
      }
      const auto stepped = parameters.size() + flat.size() + dense.size();
      if (plain) p.optimizer_steps.push_back({i, parameters, {}, cat.node_handlers.at(low->executor), dataflow.written_arguments(size_t(i)), std::move(gradients), std::move(flat), std::move(dense)});
      if (!plain) why = "optimizer: amsgrad / maximize / grad scaling";
      else if (!stepped) why = "optimizer: no parameter the engine steps";
      if (plain && (stepped || !dws.empty())) {
        const int k = int(p.subs.size());
        p.subs.push_back({"", low->executor, "", low->needs, i, {}});
        for (int c : dws) {
          Stage d;
          d.kind = Kind::Dw;
          d.node = c;
          d.conv = c;
          d.sub = k;
          p.subs.back().stages.push_back(int(p.stages.size()));
          p.stages.push_back(d);
        }
        if (stepped) {
          st.kind = Kind::Opt;
          st.sub = k;
          p.subs.back().stages.push_back(int(p.stages.size()));
          stage_of[size_t(i)] = int(p.stages.size());
          p.stages.push_back(st);
        }
      }
    } else if (n.op == "aten::cat." || n.op == "aten::upsample_nearest2d." || n.op == "aten::clone.") {
      // Their private-use node can attach a virtual value, launch a copy, or
      // write bytes on the host. The owning route accounts for the last case.
      p.placement[size_t(i)] = "runtime: virtual value or copy";
    } else {
      why = no_engine(n);
    }
    if (stage_of[size_t(i)] < 0 && !why.empty()) p.placement[size_t(i)] = "host: " + why;
  }

  // Drop view-only submissions, not supported engines merely because they
  // have one stage. Their real kernel work must stay on the NPU.
  for (size_t k = 0; k < p.subs.size(); ++k) {
    auto& sub = p.subs[k];
    if (!cat.by_fragments(sub.executor) || sub.stages.empty()) continue;  // an image's own submission (the optimizer)
    bool engine = false, lone_ok = false;
    for (int s : sub.stages) {
      const auto& st = p.stages[size_t(s)];
      const auto kd = st.kind;
      const bool dx = !gradient_source::identity_only(st.gradient_inputs);
      const bool cpu_per_op = kd == Kind::Conv && (st.tconv || st.im2col || T(g[size_t(st.node)], 1)->sizes[2] == 4);
      // An identity matrix with an activation-gradient epilogue is real NPU
      // work too. Dropping it because its matrix is an identity forced a
      // full-tensor host pass between a broadcast gradient and dW.
      const bool epilogue = kd == Kind::Epi;
      // A supported elementwise stage may open at a boundary input. Keeping
      // it on the host would force preprocessing and its next NPU consumer
      // through another host pass. Readiness still comes from exact reads.
      const bool product = kd == Kind::Add || st.raster_unary;
      // A max pool is NPU work too (its max-mode streams), even when only the
      // host reads its result (vgg's last pool before the adaptive average).
      const bool pool = kd == Kind::Pool;
      engine = engine || kd == Kind::Conv || kd == Kind::BnB || kd == Kind::Layout || kd == Kind::Fold || kd == Kind::Broadcast || dx || epilogue || product || pool;
      // A lone conv is a one-node plan (step 6: the per-op conv path goes).
      lone_ok = lone_ok || dx || cpu_per_op || epilogue || product || pool || kd == Kind::Conv || kd == Kind::Layout || kd == Kind::Fold || kd == Kind::Broadcast;
    }
    if (engine && (sub.stages.size() >= 2 || lone_ok)) continue;
    // Only the stage that opened the submission is banned: the others joined
    // it because it was the open one for their grid, and may join an earlier
    // submission without it (forward loss ops the lazy graph records after
    // the backward, behind a backward elementwise op on the same grid).
    for (int s : sub.stages) p.stages[size_t(s)].dropped = true;
    p.dropped.push_back(p.stages[size_t(sub.stages.front())].node);
    sub.stages.clear();
  }
  // Why the data path changes between submissions (plan rule: every boundary
  // has a reason): another profile (the window family's static FIFOs vs the
  // shared weight-update profile, until the window port, plan A1).  The
  // wrap-around to the next step's first submission counts too.  Image
  // splits inside one profile are the partition's (resource reasons there).
  std::vector<size_t> run_order;
  for (size_t k = 0; k < p.subs.size(); ++k)
    if (!p.subs[k].stages.empty()) run_order.push_back(k);
  std::stable_sort(run_order.begin(), run_order.end(),
                   [&](size_t a, size_t b) { return p.subs[a].start < p.subs[b].start; });
  for (size_t q = 0; q < run_order.size(); ++q) {
    auto& cur = p.subs[run_order[q]];
    const auto& prev = p.subs[run_order[(q + run_order.size() - 1) % run_order.size()]];
    if (run_order.size() < 2 || cat.profile(prev.executor) == cat.profile(cur.executor)) continue;
    cur.boundary = "data path: " + cat.profile(prev.executor) + " vs " + cat.profile(cur.executor) + " profile";
  }
  const auto& kinds = kKindNames;
  for (const auto& st : p.stages) {
    if (st.dropped) continue;
    if (st.kind == Kind::Dw) {
      auto& at = p.placement[size_t(st.node)];
      const auto& mask = g[size_t(st.node)].args.at(9);
      // A frozen-input convolution has no dX to place. Its original node
      // binds the dW job, and actual mapped dW/dBias is accounted at runtime.
      if (at.starts_with("host:") && mask.kind == Value::Bools && mask.bools.size() == 3 && !mask.bools[0])
        at.clear();
      if (auto per_op = at.find(" (dW per op)"); per_op != std::string::npos) at.erase(per_op);
      at += std::string(at.empty() ? "" : "; ") + "dW in weight_update #" + std::to_string(st.sub);
      continue;
    }
    p.placement[size_t(st.node)] = p.subs[size_t(st.sub)].executor + " #" + std::to_string(st.sub) +
                                   " " + kinds[int(st.kind)];
    for (const auto& effect : st.results.deferred) {
      std::string label, tail = " (lazy)";
      switch (effect.kind) {
        case LazyResult::ConvDx: label = "dX"; tail = " (dW per op)"; break;
        case LazyResult::PoolDx: label = "pool backward"; break;
        case LazyResult::Add: label = "skip sum"; break;
        case LazyResult::Op: {
          const auto& op = g[size_t(effect.node)].op;
          const auto* lowering = cat.find(op);
          label = lowering ? lowering->name : op;
          std::replace(label.begin(), label.end(), '_', ' ');
          break;
        }
        case LazyResult::DwOnly: continue;
      }
      p.placement[size_t(effect.node)] = label + " in #" + std::to_string(st.sub) + tail;
    }
  }
  for (int i = 0; i < nn; ++i)
    if (p.placement[size_t(i)].empty()) p.placement[size_t(i)] = "host: per op";
  return p;
}

// A folded gradient can serve dW only if its original output is actually
// published after the submission fence. NoNode/deferred Add effects prove
// computation for another reader, not the rounded original logical value.
void demand_deferred_gradient_values(const Graph& graph,const step_graph::Dataflow& flow,
    const Plan& plan,std::set<size_t>& required) {
  for(size_t node=0;node<graph.size();++node) {
    const auto* lowering=catalogue().find(graph[node].op);const auto& args=graph[node].args;
    if(!lowering || lowering->completed_predicate!="dw_gradient" || args.size()<=9 ||
        args[9].kind!=Value::Bools || args[9].bools.size()!=3 || !args[9].bools[1])continue;
    const auto* read=flow.read(node,0);if(!read || !read->producer)continue;
    const auto output=flow.output(*read);const auto* original=flow.output_write(*read);
    const bool published=output==std::optional<size_t>{0} && original &&
        std::any_of(plan.stages.begin(),plan.stages.end(),[&](const Stage& stage) {
          // Rows is the existing original-node finish_node contract, not a
          // fused dX/epilogue row or an arbitrary similarly shaped buffer.
          return !stage.dropped && stage.node==int(*read->producer) && stage.sub>=0 &&
              size_t(stage.sub)<plan.subs.size() &&
              std::find(plan.subs[size_t(stage.sub)].stages.begin(),plan.subs[size_t(stage.sub)].stages.end(),
                  int(&stage-plan.stages.data()))!=plan.subs[size_t(stage.sub)].stages.end() &&
              std::holds_alternative<backward_results::Rows>(stage.results.publication) &&
              !graph[*read->producer].out.empty() && graph[*read->producer].out[0] &&
              (graph[*read->producer].out_alias.empty() || graph[*read->producer].out_alias[0]<0) &&
              row_declarations::same_view(original->view,*graph[*read->producer].out[0]);
        });
    if(!published)required.insert(*read->producer);
  }
}

// Placements of later stages may rely on a stage that turns out alone in its
// submission (its node then runs per op, later than the submission start
// they assumed): plan again without the openers of those submissions until
// nothing is dropped. Each pass bans one node per dropped submission.
Plan plan_step(const Graph& g,const row_initialization::ReadyParents& ready_parents={},
               std::shared_ptr<const step_graph::Dataflow> provenance={}) {
  if (!provenance) provenance=std::make_shared<const step_graph::Dataflow>(step_graph::trace(g));
  const auto& dataflow=*provenance;
  std::unordered_set<int> banned;
  auto required=expression_writers(g,dataflow);
  for (;;) {
    const auto previous=required.size();
    Plan p = plan_pass(g, banned, dataflow,ready_parents,required);
    demand_deferred_gradient_values(g,dataflow,p,required);
    // A successful backward fusion replaces this provisional reason with its
    // published skip sum. If no reader claimed it, complete the rounded add
    // at its original event with the existing Combine path instead.
    for (size_t node = 0; node < g.size(); ++node)
      if (p.placement[node] == std::string("host: ") + kUnclaimedGradientSum)
        required.insert(node);
    // Conditional consumer contracts can discover a required completion only
    // after their ordinary lowering selects its actual operand. Resolve the
    // monotone demand closure before accepting placements or banning stages.
    if(required.size()!=previous) continue;
    if (p.dropped.empty()) {
      p.deferred_producers = plan_deferred_producers(g);
      for (auto& step : p.optimizer_steps) {
        const auto* lowering = catalogue().find(g[size_t(step.node)].op);
        const bool active = std::any_of(p.subs.begin(), p.subs.end(), [&](const auto& sub) {
          return !sub.stages.empty() && sub.start == step.node && sub.executor == lowering->executor;
        });
        if (!active) continue;
        const auto consumed = catalogue().consumed_batches.find(lowering->executor);
        if (consumed == catalogue().consumed_batches.end()) continue;
        for (const auto& engine : consumed->second) {
          auto& producers = step.batches[engine];
          for (const auto& producer : p.deferred_producers)
            if (producer.engine == engine && producer.node < step.node) producers.push_back(producer.node);
        }
      }
      p.batch_starts = plan_batch_starts(p.deferred_producers, p.subs);
      // Attached dW owns bias for a compatible declaration. Otherwise
      // schedule the streaming column reduction on original dY, before
      // executing this same backward event's remaining masked results.
      for (size_t i = 0; i < g.size(); ++i) {
        const auto& n = g[i];
        if (n.op != "aten::convolution_backward_overrideable." || n.args.size() <= 9 ||
            n.args[9].kind != Value::Bools || n.args[9].bools.size() != 3 || !n.args[9].bools[2] ||
            n.out.size() < 3 || !n.out[2] || !dataflow.read(i, 0)) continue;
        const auto* dy = T(n, 0);
        const auto& db = *n.out[2];
        if (!dy || !dy->xdna || dy->dtype != "BFloat16" || dy->sizes.size() != 4 ||
            !db.xdna || db.dtype != "BFloat16" || db.sizes != std::vector<int64_t>{dy->sizes[1]} ||
            db.offset != 0 || !contiguous(db)) continue;
        // Reserve a conditional fallback; the actual dW claim is only
        // known when the original backward event binds its operands.
        p.conv_biases.push_back(i);
      }
      for (const auto& stage : p.stages) {
        if (stage.dropped || stage.kind != Kind::Bn || stage.node < 0) continue;
        const size_t node = size_t(stage.node);
        if (T(g[node], 3) && T(g[node], 4)) p.bn_running_updates.push_back(node);
      }
      std::vector<size_t> before=p.scalar_norms;
      for (const auto node:p.bn_running_updates) before.push_back(node);
      for (const auto node:p.conv_biases) before.push_back(node);
      for(const auto& [node,operation]:p.composite_operations)before.push_back(node);
      for(const auto& [node,pool]:p.stripe_pools)before.push_back(node);
      for(const auto& [node,read]:p.tiled_pools)before.push_back(node);
      for(const auto& [node,shape]:p.spatial_convolutions)before.push_back(node);
      for(const auto& [node,shape]:p.spatial_backwards)before.push_back(node);
      for(const auto& [node,shape]:p.spatial_weight_gradients)before.push_back(node);
      for(const auto& [node,shape]:p.grouped_forwards)before.push_back(node);
      for(const auto& [node,shape]:p.grouped_backwards)before.push_back(node);
      for(const auto& [node,shape]:p.grouped_weight_gradients)before.push_back(node);
      for(const auto& [node,reads]:p.tiled_pool_backwards)before.push_back(node);
      for(const auto& [node,operation]:p.adaptive_pools)before.push_back(node);
      for(const auto& [node,operation]:p.adaptive_float_pools)before.push_back(node);
      for(const auto& [node,operation]:p.float_losses)before.push_back(node);
      for(const auto& [node,bytes]:p.compact_zeros)before.push_back(node);
      for(const auto node:p.threshold_backward_rows)before.push_back(node);
      for(const auto& [node,operation]:p.bf16_mse_operations)before.push_back(node);
      for(const auto& [node,operation]:p.scalar_folds)before.push_back(node);
      for(const auto& [node,operation]:p.float_ce_operations)before.push_back(node);
      for(const auto& [node,operation]:p.image_linears)before.push_back(node);
      for(const auto& [node,operation]:p.dense_linears)before.push_back(node);
      for(const auto& [node,operation]:p.dense_backwards)before.push_back(node);
      for(const auto& [node,operation]:p.dense_adds)before.push_back(node);
      for (const auto& sub : p.subs)
        if (!sub.stages.empty() && catalogue().stage_handlers.count(sub.executor)) before.push_back(size_t(sub.start));
      std::vector<execution_pipeline::Batch> after;
      for (const auto& start : p.batch_starts) after.push_back({size_t(start.after), start.engine});
      p.timeline = std::make_shared<const execution_pipeline::Timeline>(
          execution_pipeline::timeline(g.size(), std::move(before), std::move(after)));
      std::unordered_set<size_t> single_values;
      for (const auto& stage : p.stages)
        if (!stage.dropped && catalogue().stage_handlers.at("fwd").count(kKindNames[int(stage.kind)]))
          single_values.insert(size_t(stage.node));
      for (auto& stage : p.stages) {
        if (stage.dropped || stage.kind != Kind::Conv || stage.src >= 0) continue;
        const size_t node = size_t(stage.node);
        if (!dataflow.read(node, 0)) continue;
        auto projected = value_views::project(g, dataflow, {node, {0, {}}}, catalogue().value_views, single_values);
        if (const auto* parts = std::get_if<value_views::Parts>(&projected.value)) {
          // A conv reading parts addresses part j at stream region j (256 MiB,
          // conv3x3w.py SRC_REGION): a larger part (B4 584x564 cats) would
          // overlap the next one.  Then the conv reads the materialized cat as
          // one input instead (still on the NPU; the cat runs on the host).
          // TODO(step 7): an NPU cat stage would keep that copy off the host.
          const auto& x = *T(g[node], 0);
          const int64_t rows = x.sizes[0] * (x.sizes[2] + 2) * (x.sizes[3] + 2) + 2 * (x.sizes[3] + 2) + 3;
          const auto pad = [](int64_t c) { return c <= 64 ? 64 : c <= 128 ? 128 : (c + 127) / 128 * 128; };
          const bool fits = std::all_of(parts->inputs.begin(), parts->inputs.end(), [&](const auto& part) {
            return rows * pad(part.channels) * 2 <= (int64_t(1) << 28);
          });
          if (fits) stage.forward_parts = *parts;
          // A copy stream per input block of whole 128-channel parts, else
          // per 64-channel chunk (the executor's planes): every part but the
          // last whole chunks, the last whole 8-channel groups (the dW drops
          // padded columns), unet's 128 + 64 and 64 + 32.
          // A boundary last part (style_net's and the lab models' 3-channel
          // image) may end anywhere: the executor copies it only from host
          // rows, whose padded channels are 0, else the dW packs X as before.
          bool chunks = true;
          for (size_t i = 0; chunks && i < parts->inputs.size(); ++i) {
            const auto& part = parts->inputs[i];
            const bool boundary = std::holds_alternative<value_views::BoundaryValue>(part.source);
            chunks = i + 1 == parts->inputs.size() ? part.channels % 8 == 0 || boundary : part.channels % 64 == 0;
          }
          for (int j = int(node) + 1; fits && chunks && !stage.copy_input && j < int(g.size()); ++j) {
            const auto& n = g[size_t(j)];
            const Lowering* low = catalogue().find(n.op);
            const auto* xj = T(n, 1);
            if (!low || low->check != "convolution_backward" || !xj || !whole(xj) || xj->sid != x.sid) continue;
            const auto native = native_dw_geometry(n);
            stage.copy_input = native && native->work.recipe.strips == 1 && !native->work.recipe.stride2;
          }
        }
        if (!std::holds_alternative<value_views::Direct>(projected.value)) p.value_parts.push_back(std::move(projected));
      }
      p.channel_reads = channel_writes::project(g, dataflow, catalogue().value_writes);
      p.dataflow = std::move(provenance);
      return p;
    }
    banned.insert(p.dropped.begin(), p.dropped.end());
  }
}
}  // namespace step_plan

namespace step_plan {
// A graph's structure (everything plan_step reads: ops, argument values,
// tensor ids and metadata, writes, outputs; not the record's seq), the
// replay key.
std::string structure_key(const Graph& g,const row_initialization::ReadyParents& ready_parents={}) {
  std::string k;
  std::function<void(const Value&)> val = [&](const Value& v) {
    k += char('A' + int(v.kind));
    switch (v.kind) {
      case Value::Tensor_: {
        const auto& t = v.t;
        k += std::to_string(t.sid) + ":" + t.dtype + (t.xdna ? "x" : "c") + (t.pending ? "p" : "") + "@" +
             std::to_string(t.offset);
        for (auto e : t.sizes) k += "," + std::to_string(e);
        k += "/";
        for (auto e : t.strides) k += "," + std::to_string(e);
        if(!t.row_root_shape.empty()) {
          k+="R";for(auto size:t.row_root_shape)k+=","+std::to_string(size);
        }
        if(t.ready_relu_mask) k+="M";
        if(!t.pool_stripe_signature.empty()) {
          k+="P";for(auto extent:t.pool_stripe_signature)k+=","+std::to_string(extent);
        }
        if(!t.dense_weight_order.empty()) {
          k+="D";for(auto extent:t.dense_weight_order)k+=","+std::to_string(extent);
        }
        if(t.dense_forward_bias) k+=*t.dense_forward_bias ? "J1" : "J0";
        if(t.field_root) {
          const auto& root=*t.field_root;
          k+="F"+std::to_string(root.values)+","+std::to_string(root.field)+","+std::to_string(root.cin)+","+std::to_string(root.cout)+
              ","+std::to_string(root.dense_k)+","+std::to_string(root.dense_o)+","+std::to_string(root.dense_c)+","+std::to_string(root.dense_pixels);
        }
        break;
      }
      case Value::Scalar: {
        if(v.scalar_int) {
          k += 'i';
          k += std::to_string(*v.scalar_int);
        } else {
          char buf[32];
          std::snprintf(buf, sizeof buf, "%.17g", v.num);
          k += 'f';
          k += buf;
        }
        break;
      }
      case Value::Bool: k += v.b ? "1" : "0"; break;
      case Value::Ints:
        for (auto e : v.ints) k += "," + std::to_string(e);
        break;
      case Value::Bools:
        for (bool e : v.bools) k += e ? "1" : "0";
        break;
      case Value::List:
        for (const auto& e : v.list) val(e);
        k += ")";
        break;
      case Value::None: break;
    }
    k += ";";
  };
  for (const auto& n : g) {
    k += n.op + "(";
    for (const auto& a : n.args) val(a);
    k += "w";
    for (int w : n.writes) k += std::to_string(w) + ",";
    k += "o";
    for (size_t i = 0; i < n.out.size(); ++i) {
      if (n.out[i]) {
        Value v;
        v.kind = Value::Tensor_;
        v.t = *n.out[i];
        val(v);
      }
      k += std::to_string(i < n.out_alias.size() ? n.out_alias[i] : -1) + ",";
    }
    k += ")\n";
  }
  if (!ready_parents.empty()) {
    k += "ready-parents\n";
    for (const auto& [read,parent]:ready_parents) {
      k += std::to_string(read.node)+":"+std::to_string(read.argument)+":";
      Value value;value.kind=Value::Tensor_;value.t=parent;
      val(value);
    }
  }
  return k;
}
}  // namespace step_plan

namespace step_plan {
// Graph-local identities and full argument views are shared by captured and
// single-op planning. This encoder never resolves storage or retains owners.
struct GraphEncoder {
  std::unordered_map<const c10::StorageImpl*, int64_t> ids;
  int64_t next = 0;
  int64_t id(const c10::StorageImpl* st, bool fresh) {
    if (fresh) return ids[st] = next++;
    auto [it, added] = ids.emplace(st, next);
    if (added) ++next;
    return it->second;
  }
  Value tensor(const c10::StorageImpl* st, c10::IntArrayRef sizes, c10::IntArrayRef strides, int64_t offset,
               at::ScalarType dtype, bool xdna) {
    Value v;
    v.kind = Value::Tensor_;
    v.t.sid = id(st, false);
    v.t.sizes.assign(sizes.begin(), sizes.end());
    v.t.strides.assign(strides.begin(), strides.end());
    v.t.offset = offset;
    v.t.dtype = c10::toString(dtype);
    v.t.xdna = xdna;
    v.t.pending = marker_of(const_cast<c10::StorageImpl*>(st)) != nullptr;
    if(xdna) {
      v.t.field_root=adam_engine::field_root_metadata(st);
      if (dtype==at::kBFloat16 && !v.t.field_root) v.t.dense_weight_order=adam_engine::dense_weight_order_metadata(st);
      if (dtype==at::kBFloat16 && sizes.size()==2) v.t.dense_forward_bias=adam_engine::dense_forward_bias_metadata(st);
      v.t.row_root_shape=ready_row_root_shape(st);
      if (dtype==at::kLong) v.t.pool_stripe_signature=max_pool_stripe_exec::index_signature(st);
      if (dtype==at::kBFloat16 && v.t.row_root_shape.empty())
        v.t.ready_relu_mask=threshold_relu_mask_source(st,sizes,strides,offset).defined();
    }
    return v;
  }
  Value value(const c10::IValue& iv) {
    Value v;
    if (iv.isTensor()) {
      const auto& t = iv.toTensor();
      if (t.defined()) {
        v = tensor(t.storage().unsafeGetStorageImpl(), t.sizes(), t.strides(), t.storage_offset(), t.scalar_type(),
                   is_xdna(t));
      }
    } else if (iv.isIntList()) {
      v.kind = Value::Ints;
      v.ints = iv.toIntVector();
    } else if (iv.isBoolList()) {
      v.kind = Value::Bools;
      for (bool b : iv.toBoolList()) v.bools.push_back(b);
    } else if (iv.isTensorList()) {
      v.kind = Value::List;
      for (const at::Tensor t : iv.toTensorList()) v.list.push_back(value(c10::IValue(t)));
    } else if (iv.isList()) {
      v.kind = Value::List;
      for (const auto& e : iv.toListRef()) v.list.push_back(value(e));
    } else if (iv.isBool()) {
      v.kind = Value::Bool;
      v.b = iv.toBool();
    } else if (iv.isInt()) {
      return Value::integer(iv.toInt());
    } else if (iv.isDouble() || iv.isScalar()) {
      v.kind = Value::Scalar;
      v.num = iv.isDouble() ? iv.toDouble() : iv.toScalar().toDouble();
    }
    return v;
  }

  static Node node(const c10::OperatorHandle& op) {
    Node result;
    result.op = op.schema().name() + "." + op.schema().overload_name();
    const auto& args = op.schema().arguments();
    for (size_t i = 0; i < args.size(); ++i)
      if ((args[i].alias_info() && args[i].alias_info()->isWrite()) ||
          step_graph::batch_norm_running_write(op.schema().name(), i)) result.writes.push_back(int(i));
    return result;
  }
};

// The planner's graph of a flush's nodes (as capture_node records them:
// storage ids, a fresh output always a new id).
Graph graph_of(const std::vector<std::shared_ptr<DeferredNode>>& order) {
  GraphEncoder encoder;
  auto weak = [&](const DeferredNode::WeakView& w) {
    auto st = w.storage.lock();
    return w.defined && st ? encoder.tensor(st.get(), w.sizes, w.strides, w.offset, w.dtype, true) : Value();
  };
  Graph g;
  g.reserve(order.size());
  for (const auto& np : order) {
    const auto& n = *np;
    Node pn = encoder.node(n.op);
    pn.seq = int64_t(n.seq);
    for (size_t i = 0; i < n.inputs.size(); ++i) {
      auto ww = std::find_if(n.weak_writes.begin(), n.weak_writes.end(), [&](const auto& w) { return w.arg == i; });
      if (ww == n.weak_writes.end()) {
        pn.args.push_back(encoder.value(n.inputs[i]));
      } else if (ww->list) {
        Value l;
        l.kind = Value::List;
        for (const auto& w : ww->views) l.list.push_back(weak(w));
        pn.args.push_back(std::move(l));
      } else {
        pn.args.push_back(weak(ww->views.at(0)));
      }
    }
    for (size_t j = 0; j < n.out_meta.size(); ++j) {
      const auto& m = n.out_meta[j];
      pn.out_alias.push_back(m.alias_arg);
      auto so = m.alias_arg < 0 && j < n.outputs.size() ? n.outputs[j].lock() : c10::intrusive_ptr<c10::StorageImpl>();
      if (!m.defined || !so) {
        pn.out.emplace_back();
        continue;
      }
      Tensor t;
      t.sid = encoder.id(so.get(), true);
      t.sizes = m.sizes;
      t.strides = m.strides;
      t.dtype = c10::toString(m.dtype);
      pn.out.emplace_back(std::move(t));
    }
    g.push_back(std::move(pn));
  }
  return g;
}

// The planner's graph of captured nodes (xdna_train.lazy_graph_capture JSON,
// as Python objects): tests plan captured steps without the NPU.
Graph graph_of(const pybind11::list& nodes) {
  namespace py = pybind11;
  std::function<Value(py::handle)> value = [&](py::handle h) {
    Value v;
    if (h.is_none()) return v;
    if (py::isinstance<py::bool_>(h)) {
      v.kind = Value::Bool;
      v.b = h.cast<bool>();
    } else if (py::isinstance<py::int_>(h)) {
      return Value::integer(h.cast<int64_t>());
    } else if (py::isinstance<py::float_>(h)) {
      v.kind = Value::Scalar;
      v.num = h.cast<double>();
    } else if (py::isinstance<py::dict>(h)) {
      auto d = h.cast<py::dict>();
      if (!d.contains("s")) return v;
      v.kind = Value::Tensor_;
      v.t.sid = d["s"].cast<int64_t>();
      v.t.sizes = d["sh"].cast<std::vector<int64_t>>();
      v.t.strides = d["st"].cast<std::vector<int64_t>>();
      v.t.offset = d.contains("o") ? d["o"].cast<int64_t>() : 0;
      v.t.dtype = d["dt"].cast<std::string>();
      if(d.contains("rr"))v.t.row_root_shape=d["rr"].cast<std::vector<int64_t>>();
      if(d.contains("relu_mask_rows"))v.t.ready_relu_mask=d["relu_mask_rows"].cast<bool>();
      if(d.contains("pool_stripe"))v.t.pool_stripe_signature=d["pool_stripe"].cast<std::vector<int64_t>>();
      if(d.contains("dense_weight"))v.t.dense_weight_order=d["dense_weight"].cast<std::vector<int64_t>>();
      if(d.contains("dense_forward_bias"))v.t.dense_forward_bias=d["dense_forward_bias"].cast<bool>();
      v.t.xdna = !d.contains("x") || d["x"].cast<int>() != 0;
    } else if (py::isinstance<py::list>(h)) {
      auto l = h.cast<py::list>();
      bool ints = true, bools = true;
      for (auto e : l) {
        ints = ints && py::isinstance<py::int_>(e) && !py::isinstance<py::bool_>(e);
        bools = bools && py::isinstance<py::bool_>(e);
      }
      if (l.size() && bools) {
        v.kind = Value::Bools;
        for (auto e : l) v.bools.push_back(e.cast<bool>());
      } else if (l.size() && ints) {
        v.kind = Value::Ints;
        for (auto e : l) v.ints.push_back(e.cast<int64_t>());
      } else {
        v.kind = Value::List;
        for (auto e : l) v.list.push_back(value(e));
      }
    }
    return v;
  };
  Graph g;
  for (auto h : nodes) {
    auto d = h.cast<py::dict>();
    Node n;
    n.op = d["op"].cast<std::string>();
    n.seq = d["seq"].cast<int64_t>();
    for (auto a : d["args"].cast<py::list>()) n.args.push_back(value(a));
    n.writes = d["w"].cast<std::vector<int>>();
    for (auto o : d["out"].cast<py::list>()) {
      if (o.is_none()) {
        n.out.emplace_back();
        n.out_alias.push_back(-1);
        continue;
      }
      auto od = o.cast<py::dict>();
      if (od.contains("alias")) {
        n.out.emplace_back();
        n.out_alias.push_back(od["alias"].cast<int>());
        continue;
      }
      Tensor t;
      t.sid = od["s"].cast<int64_t>();
      t.sizes = od["sh"].cast<std::vector<int64_t>>();
      t.strides = od["st"].cast<std::vector<int64_t>>();
      t.dtype = od["dt"].cast<std::string>();
      n.out.emplace_back(std::move(t));
      n.out_alias.push_back(-1);
    }
    g.push_back(std::move(n));
  }
  return g;
}

Plan plan_captured_step(const Graph& g) {
  auto provenance=std::make_shared<const step_graph::Dataflow>(step_graph::trace(g));
  const auto parents=captured_row_parents::whole_copy_sources(g,*provenance,catalogue().value_writes);
  return plan_step(g,parents,std::move(provenance));
}

// The plan as Python objects: per node its placement; per submission its
// program, grid, start (record seq) and stages ("kind#seq").
pybind11::dict describe(const Graph& g, const Plan& p) {
  namespace py = pybind11;
  const auto& kinds = kKindNames;
  py::list placement, subs, batches, optimizers;
  for (const auto& step : p.optimizer_steps) {
    py::dict action;
    action["node"] = g[size_t(step.node)].seq;
    action["handler"] = step.handler;
    py::list writes;
    for (const auto& write : step.writes) {
      py::dict target;
      target["argument"] = write.index;
      target["elements"] = write.elements;
      writes.append(target);
    }
    action["writes"] = writes;
    py::list gradients;
    for (const auto& gradient : step.gradients) {
      py::dict read;
      read["parameter"] = gradient.parameter;
      read["argument"] = gradient.argument.index;
      read["elements"] = gradient.argument.elements;
      if (const auto* dw = std::get_if<optimizer_execution::DwGradient>(&gradient.source)) {
        read["kind"] = "dw";
        read["producer"] = g[size_t(dw->producer)].seq;
      } else if (const auto* value = std::get_if<optimizer_execution::ValueGradient>(&gradient.source)) {
        read["kind"] = "value";
        read["producer"] = g[size_t(value->producer)].seq;
      } else read["kind"] = "external";
      gradients.append(read);
    }
    action["gradients"] = gradients;
    py::list parameters, initial_states;
    for (const auto& parameter : step.parameters) {
      parameters.append(parameter.index);
      const auto& layout = parameter.initial.recipe;
      py::dict initial;
      initial["parameter"] = parameter.index;
      py::dict reads;
      auto describe_read = [&](const char* role, const step_graph::Read& read) {
        py::dict value;
        value["argument"] = read.argument.index;
        value["elements"] = read.argument.elements;
        value["storage"] = read.view.sid;
        value["shape"] = read.view.sizes;
        value["strides"] = read.view.strides;
        value["offset"] = read.view.offset;
        value["dtype"] = read.view.dtype;
        value["xdna"] = read.view.xdna;
        value["producer"] = read.producer ? g[*read.producer].seq : -1;
        reads[role] = value;
      };
      describe_read("parameter", parameter.inputs.parameter);
      describe_read("first_moment", parameter.inputs.first_moment);
      describe_read("second_moment", parameter.inputs.second_moment);
      initial["reads"] = reads;
      py::dict needs;
      py::list capabilities;
      for (const auto& capability : parameter.initial.needs.capabilities) capabilities.append(capability);
      needs["profile"] = parameter.initial.needs.profile; needs["capabilities"] = capabilities;
      initial["needs"] = needs;
      initial["cin"] = layout.cin;
      initial["cout"] = layout.cout;
      initial["chunks"] = layout.chunks;
      initial["state_bytes"] = layout.state_bytes;
      initial["parameter_bytes"] = layout.parameter_bytes;
      initial["forward_bytes"] = layout.forward_bytes;
      initial["dx_bytes"] = layout.dx_bytes;
      initial["key"] = layout.key;
      initial["arguments"] = layout.args;
      initial_states.append(initial);
    }
    action["parameters"] = parameters;
    action["initial_states"] = initial_states;
    py::list flat, flat_fields;
    for (const auto& parameter : step.flat) {
      flat.append(parameter.index);
      if (parameter.fields) flat_fields.append(parameter.index);
    }
    action["flat"] = flat;
    // Additive: flat parameters whose step may write coefficient fields.
    if (!flat_fields.empty()) action["flat_fields"] = flat_fields;
    py::dict batches;
    for (const auto& [engine, producers] : step.batches) {
      py::list nodes;
      for (int node : producers) nodes.append(g[size_t(node)].seq);
      batches[engine.c_str()] = nodes;
    }
    action["batches"] = batches;
    optimizers.append(action);
  }
  for (const auto& start : p.batch_starts) {
    py::dict action;
    action["after"] = g[size_t(start.after)].seq;
    action["engine"] = start.engine;
    batches.append(action);
  }
  for (size_t i = 0; i < g.size(); ++i) placement.append(py::make_tuple(g[i].seq, g[i].op, p.placement[i]));
  for (const auto& s : p.subs) {
    if (s.stages.empty()) continue;
    py::list st;
    for (int k : s.stages) {
      const auto& x = p.stages[size_t(k)];
      std::string d = std::string(kinds[int(x.kind)]) + "#" + std::to_string(g[size_t(x.node)].seq);
      if (x.kind == Kind::Epi) d += std::string("/") + x.legacy_gradient;
      st.append(d);
    }
    py::dict o;
    o["executor"] = s.executor;
    o["grid"] = s.grid;
    o["start"] = g[size_t(s.start)].seq;
    o["stages"] = st;
    o["boundary"] = s.boundary;
    subs.append(o);
  }
  // Every field the executors read, for planner equivalence checks.
  py::list stages;
  auto seq = [&](int node) { return node < 0 ? int64_t(-1) : g[size_t(node)].seq; };
  for (const auto& x : p.stages) {
    if (x.dropped) continue;
    py::dict d;
    d["kind"] = kinds[int(x.kind)];
    d["node"] = seq(x.node);
    d["grad"] = x.kind == Kind::Epi ? x.legacy_gradient : "";
    for (auto [name, v] : {std::pair{"conv", x.conv}, {"add", x.add}, {"conv2", x.conv2}, {"up", x.up}}) d[name] = seq(v);
    for (auto [name, v] : {std::pair{"src", x.src}, {"src2", x.src2}, {"dz", x.dz}, {"skip", x.skip},
                           {"consumer", x.consumer}, {"sub", x.sub}}) {
      d[name] = v;
    }
    d["c0"] = x.c0;
    d["dx_rows"] = x.dx_rows;
    d["im2col"] = x.im2col;
    d["tconv"] = x.tconv;
    // Only when set: other plans' reports stay byte-identical.  An Epi stage's
    // transposed dY phases for the dW (TransposedSplit::phases) report the same.
    const auto* tsplit = std::get_if<gradient_source::TransposedSplit>(&x.gradient_inputs);
    if (x.phase_rows || (tsplit && tsplit->phases)) d["phase_rows"] = true;
    if (x.copy_input) d["copy_input"] = true;
    if (x.kind == Kind::Epi || x.kind == Kind::BnB || x.kind == Kind::Sum || x.kind == Kind::Dx || x.kind == Kind::Up) {
      py::dict result;
      result["publish"] = backward_results::publication_name(x.results.publication);
      py::list deferred;
      for (const auto& effect : x.results.deferred) {
        py::dict action;
        action["node"] = seq(effect.node);
        action["kind"] = backward_results::deferred_name(effect.kind);
        deferred.append(action);
      }
      result["deferred"] = deferred;
      d["result"] = result;
    }
    if (!x.terms.empty()) d["terms"] = x.terms;
    if (!x.gradient.terms.empty()) {
      py::list terms, adds;
      for (const auto& term : x.gradient.terms) {
        py::dict origin;
        origin["kind"] = term.kind;
        origin["reader"] = seq(term.reader);
        origin["operand"] = term.operand;
        terms.append(origin);
      }
      for (int add : x.gradient.adds) adds.append(seq(add));
      d["gradient_reads"] = terms;
      d["gradient_adds"] = adds;
    }
    if (!x.extras.empty()) d["extras"] = int64_t(x.extras.size());
    py::list projections;
    for (size_t argument = 0; argument < x.input_projections.size(); ++argument) {
      const auto& input = x.input_projections[argument];
      if (!input) continue;
      py::dict projection;
      projection["argument"] = argument;
      projection["producer"] = seq(row_input_projection::read_value(*input).writer());
      if (const auto* known=std::get_if<row_input_projection::Read>(&*input)) {
        projection["parent_shape"] = known->parent.sizes;
        projection["parent_stride"] = known->parent.strides;
        projection["parent_offset"] = known->parent.offset;
        projection["first"] = known->first;
        projection["channels"] = known->channels;
      } else {
        projection["boundary"] = true;
      }
      projections.append(projection);
    }
    if (projections.size()) d["input_projections"] = projections;
    stages.append(d);
  }
  const auto describe_read = [&](size_t reader, const step_graph::Read& read) {
    py::dict value;
    value["reader"] = g[reader].seq;
    value["argument"] = read.argument.index;
    value["elements"] = read.argument.elements;
    value["producer"] = seq(read.writer());
    value["storage"] = read.view.sid;
    value["shape"] = read.view.sizes;
    value["stride"] = read.view.strides;
    value["offset"] = read.view.offset;
    value["dtype"] = read.view.dtype;
    if(read.view.field_root) {
      const auto& root=*read.view.field_root;
      py::dict field;
      field["values"]=root.values;field["field"]=root.field;
      field["cin"]=root.cin;field["cout"]=root.cout;
      if(root.dense_k) {
        field["dense_k"]=root.dense_k; field["dense_o"]=root.dense_o;
        field["dense_c"]=root.dense_c; field["dense_pixels"]=root.dense_pixels;
      }
      value["field_root"]=field;
    }
    return value;
  };
  py::list value_reads;
  for (size_t i = 0; i < p.dataflow->reads.size(); ++i)
    for (const auto& read : p.dataflow->reads[i]) value_reads.append(describe_read(i, read));
  py::list channel_reads;
  for (const auto& projected : p.channel_reads) {
    py::dict value = describe_read(projected.consumer, projected.read);
    if (const auto* description = std::get_if<channel_writes::Value>(&projected.description)) {
      value["zero"] = g[description->zero].seq;
      py::list assignments, observers;
      for (const auto& assignment : description->assignments) {
        py::dict write = describe_read(assignment.node, assignment.source);
        write["first"] = assignment.first;
        write["channels"] = assignment.channels;
        write["target_shape"] = assignment.target.sizes;
        write["target_stride"] = assignment.target.strides;
        write["target_offset"] = assignment.target.offset;
        assignments.append(write);
      }
      for (const auto& observer : description->observers) observers.append(describe_read(observer.node, observer.read));
      value["assignments"] = assignments;
      value["observers"] = observers;
    } else value["unsupported"] = std::get<channel_writes::Unsupported>(projected.description).reason;
    channel_reads.append(value);
  }
  py::dict out;
  out["channel_reads"] = channel_reads;
  py::list value_parts;
  auto read_ref = [&](const value_views::Read& read) {
    py::dict source;
    source["reader"] = g[read.node].seq;
    source["argument"] = read.argument.index;
    source["elements"] = read.argument.elements;
    return source;
  };
  for (const auto& projected : p.value_parts) {
    py::dict value = read_ref(projected.read);
    if (const auto* parts = std::get_if<value_views::Parts>(&projected.value)) {
      py::list inputs;
      for (const auto& part : parts->inputs) {
        py::dict input = read_ref(value_views::source_read(part.source));
        input["channels"] = part.channels;
        input["up"] = part.up;
        input["kind"] = std::holds_alternative<value_views::StageValue>(part.source) ? "stage" : "boundary";
        inputs.append(input);
      }
      value["parts"] = inputs;
      value["fixed_parts"] = parts->fixed();
    } else value["unsupported"] = std::get<value_views::Unsupported>(projected.value).why;
    value_parts.append(value);
  }
  out["value_parts"] = value_parts;
  out["value_reads"] = value_reads;
  out["placement"] = placement;
  out["submissions"] = subs;
  out["batch_starts"] = batches;
  py::list dw_operands;
  auto operand_plan = [](const dw_operand_geometry::Plan& plan) {
    py::dict value;
    value["transform"] = dw_operand_geometry::transform_name(plan.transform);
    value["input"] = plan.input;
    value["gradient"] = plan.gradient;
    value["weight"] = plan.weight;
    return value;
  };
  auto scalar_geometry = [](const auto& native) {
    const auto& geometry = native.work.recipe;
    const auto& source = native.request;
    py::dict value, request, numeric, needs;
    request["input"] = source.input; request["gradient"] = source.gradient; request["weight"] = source.weight;
    request["stride"] = source.stride; request["padding"] = source.padding; request["transposed"] = source.transposed;
    numeric["batch"] = geometry.batch; numeric["cin"] = geometry.cin; numeric["cout"] = geometry.cout;
    numeric["h"] = geometry.h; numeric["w"] = geometry.w; numeric["strips"] = geometry.strips;
    numeric["strip_out"] = geometry.strip_out; numeric["grid_w"] = geometry.grid_w;
    numeric["groups"] = geometry.groups; numeric["wp"] = geometry.wp;
    numeric["chunks"] = geometry.chunks; numeric["cochunks"] = geometry.cochunks;
    numeric["real_cin"] = geometry.real_cin; numeric["stride2"] = geometry.stride2;
    py::list capabilities;
    for (const auto& capability : native.work.needs.capabilities) capabilities.append(capability);
    needs["profile"] = native.work.needs.profile; needs["capabilities"] = capabilities;
    value["request"] = request; value["geometry"] = numeric; value["needs"] = needs;
    return value;
  };
  auto candidate_geometry = [&](const dw_execution::Geometry& candidate) {
    if (const auto* native = std::get_if<dw_execution::Native>(&candidate)) return scalar_geometry(*native);
    py::dict unsupported;
    unsupported["status"] = "unsupported";
    return unsupported;
  };
  py::list native_dws, transformed_geometries, pixel_dws;
  for (const auto& dw : p.dw_declarations) {
    if (const auto* pixel=std::get_if<dw_execution::Pixel>(&dw.recipe)) {
      auto value=scalar_geometry(*pixel);
      value["node"]=g[size_t(dw.node)].seq;
      value["channels"]=pixel->columns.channels();value["pixels"]=pixel->columns.pixels();
      py::list reads;
      for (const auto& read:{dw.inputs.gradient,dw.inputs.input,dw.inputs.weight}) {
        py::dict input;input["reader"]=g[size_t(read.reader)].seq;input["operand"]=read.operand;reads.append(input);
      }
      value["reads"]=reads;pixel_dws.append(value);
      continue;
    }
    const auto* candidates = std::get_if<dw_execution::Transformed>(&dw.recipe);
    const auto* transformed = candidates ? &candidates->operands : nullptr;
    const auto* native = std::get_if<dw_execution::Native>(&dw.recipe);
    py::dict value, request;
    const auto& source = transformed ? transformed->request : native->request;
    request["input"] = source.input;
    request["gradient"] = source.gradient;
    request["weight"] = source.weight;
    request["stride"] = source.stride;
    request["padding"] = source.padding;
    request["transposed"] = source.transposed;
    value["node"] = g[size_t(dw.node)].seq;
    value["request"] = request;
    if (transformed) {
      value["primary"] = operand_plan(transformed->primary);
      value["stem"] = transformed->stem ? py::object(operand_plan(*transformed->stem)) : py::none();
      if (transformed->padded) value["padded"] = operand_plan(*transformed->padded);
      py::dict candidates_report;
      candidates_report["node"] = g[size_t(dw.node)].seq;
      candidates_report["primary"] = candidate_geometry(candidates->primary);
      candidates_report["stem"] = candidates->stem ? py::object(candidate_geometry(*candidates->stem)) : py::none();
      // Only when present: other plans' reports stay byte-identical.
      if (candidates->padded) candidates_report["padded"] = candidate_geometry(*candidates->padded);
      transformed_geometries.append(candidates_report);
    } else {
      const auto scalar = scalar_geometry(*native);
      value["geometry"] = scalar["geometry"]; value["needs"] = scalar["needs"];
    }
    py::list reads;
    for (const auto& read : {dw.inputs.gradient, dw.inputs.input, dw.inputs.weight}) {
      py::dict input;
      input["reader"] = g[size_t(read.reader)].seq;
      input["operand"] = read.operand;
      reads.append(input);
    }
    value["reads"] = reads;
    if (transformed) dw_operands.append(value);
    else native_dws.append(value);
  }
  out["dw_operands"] = dw_operands;
  if (pixel_dws.size()) out["pixel_dw_geometry"]=pixel_dws;
  out["native_dw_geometry"] = native_dws;
  out["transformed_dw_geometry"] = transformed_geometries;
  out["optimizer_steps"] = optimizers;
  py::list timeline;
  if (p.timeline) for (const auto& event : *p.timeline) {
    py::dict action;
    const size_t node = std::visit([](const auto& value) { return value.node; }, event);
    action["node"] = g[node].seq;
    if (const auto* batch = std::get_if<execution_pipeline::Batch>(&event)) {
      action["kind"] = "batch";
      action["engine"] = batch->engine;
    } else action["kind"] = std::holds_alternative<execution_pipeline::Prepared>(event) ? "prepared" : "node";
    timeline.append(action);
  }
  out["timeline"] = timeline;
  py::list deferred_producers;
  for (const auto& producer : p.deferred_producers) {
    py::dict value;
    value["node"] = g[size_t(producer.node)].seq;
    value["engine"] = producer.engine;
    deferred_producers.append(value);
  }
  out["deferred_producers"] = deferred_producers;
  out["stages"] = stages;
  return out;
}
}  // namespace step_plan
