// Part of torch_xdna_device.cpp (included there, one translation unit):
// the step planner (step_plan): graph -> placement, stages, submissions,
// Split out along the plan's structure (S12); it relies on everything the
// main file defines before the #include.

// programs.  Pure: no NPU calls.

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
  std::vector<std::string> stages;
  // Act backward: per sorted gradient-term sum its source, and the terms that
  // may be read as finished tensors ("outside") when their form is not listed.
  std::map<std::string, std::string> forms;
  std::set<std::string> outside_terms;
  // Plan B2: the stage's link as data.  The stage reads argument link_arg
  // from a stage of one of link_producers (kinds), which must be in the same
  // submission when link_local; label names it in the reasons.  link_arg < 0:
  // the check links the stage itself.  link_arg2 >= 0: a second argument
  // (src2); then either may come from outside, but at least one from a stage.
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
const std::unordered_set<std::string> kChecks = {"convolution", "max_pool", "batch_norm", "activation", "unary", "channel_sum", "channel_init", "mean",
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
enum class Kind { Conv, Bn, Act, Add, Pool, Unary, Mean, Layout, Epi, BnB, Sum, Dx, Up, Dw, Opt };
constexpr const char* kKindNames[] = {"conv", "bn", "act", "add", "pool", "unary", "mean", "layout", "epi", "bnb", "sum", "dx", "up",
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
  std::optional<channel_writes::Initialization> channel_init;
  unary_parameters::Outputs unary_outputs = unary_parameters::Outputs::Value;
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
    auto& kernels = declared.producers[size_t(dw.node)];
    if (const auto* native = std::get_if<dw_execution::Native>(&dw.recipe)) {
      add(kernels, native->work.needs);
    } else {
      const auto& transformed = std::get<dw_execution::Transformed>(dw.recipe);
      geometry(kernels, transformed.primary);
      if (transformed.stem) geometry(kernels, *transformed.stem);
      if (transformed.padded) geometry(kernels, *transformed.padded);
    }
  }
  for (const auto& step : plan.optimizer_steps) {
    auto& kernels = declared.optimizers[size_t(step.node)];
    for (const auto& parameter : step.parameters) add(kernels, parameter.initial.needs);
    // The flat arena runs the same Adam stage (its windows differ only in
    // stream arguments).
    if (!step.flat.empty()) add(kernels, program_stream::catalogue().select("adam", std::nullopt).needs);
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
bool width_ok(int64_t c) { return c >= 1 && (c <= 128 || (c + 127) / 128 * 128 <= 512); }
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
// the output grid (im2col_operands), input from outside.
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
  // Stride 2: its input's 2x2 phases from a phase run before the submission
  // (conv3x3w --phase), so even sizes.
  const bool s2 = ints_are(n.args[3], 2);
  if (!ints_are(n.args[3], 1) && !s2) return "conv: stride";
  if (s2 && (x->sizes.size() != 4 || x->sizes[2] % 2 || x->sizes[3] % 2)) return "conv: stride 2 with odd sizes";
  if (!ints_are(n.args[4], k1 ? 0 : 1) || !ints_are(n.args[5], 1) || num(n.args[6]) != 0 || num(n.args[8]) != 1) {
    return "conv: padding/dilation/transposed/groups";
  }
  if (n.args[2].kind != Value::None && !per_channel(&n.args[2].t, w->sizes[0])) return "conv: bias not bf16 per channel";
  // A stride-2 input of several blocks: a phase run per block.
  if (!width_ok(w->sizes[1])) return "conv: cin " + std::to_string(w->sizes[1]);
  if (!width_ok(w->sizes[0])) return "conv: cout " + std::to_string(w->sizes[0]);
  // TODO(step 5): the phase run of a wide input (its windows; conv3x3w `wide`).
  if (s2 && x->sizes[3] > 64) return "conv: stride 2 on width " + std::to_string(x->sizes[3]);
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
bool conv_bwd_s2_ok(const Node& n) {
  if (n.op != "aten::convolution_backward_overrideable." || n.args.size() < 10) return false;
  const auto *g = T(n, 0), *x = T(n, 1), *w = T(n, 2);
  // dY and dX may be 128-channel blocks (the phase convs read dY's blocks as
  // sources; the phase convs and the merge run per dX block).
  return grid_ok(g) && grid_ok(x) && x->sizes[0] == g->sizes[0] &&
         x->sizes[2] == 2 * g->sizes[2] && x->sizes[3] == 2 * g->sizes[3] && w && w->sizes.size() == 4 &&
         w->sizes[0] == g->sizes[1] && w->sizes[1] == x->sizes[1] && w->sizes[2] == w->sizes[3] &&
         (w->sizes[2] == 3 || w->sizes[2] == 1 || w->sizes[2] == 4) && w->dtype == "BFloat16" && ints_are(n.args[3], 2) &&
         ints_are(n.args[4], w->sizes[2] == 1 ? 0 : 1) && ints_are(n.args[5], 1) &&
         num(n.args[6]) == 0 && num(n.args[8]) == 1 && n.args[9].kind == Value::Bools && !n.args[9].bools.empty() &&
         n.args[9].bools[0] && g->sizes[0] * g->sizes[2] * g->sizes[3] * x->sizes[1] % 256 == 0;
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
// TODO(step 5): 4x4 / other windows (tap tables), widths past 96 (segment
// windows), C > 128 (per block: the split's --out-rs, a stream per chunk).
std::string pool_reason(const Node& n, bool* max = nullptr) {
  const auto* x = T(n, 0);
  const auto ps = pool_shape(n.args);
  if (!ps || !max_mode_shape(*ps)) return "pool: window";
  if (!whole(x) || x->sizes[2] % 2 || x->sizes[3] % 2) return "pool: input not a whole even NPU grid";
  if (x->sizes[3] > 96) return "pool: width " + std::to_string(x->sizes[3]);
  if (!single_block(x->sizes[1])) return "pool: channels " + std::to_string(x->sizes[1]);
  const bool by_max = ps->s == 1 || split_fits(x->sizes[0], x->sizes[2], x->sizes[3], x->sizes[1]);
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
  return grid_ok(gy) && grid_ok(x) && single_block(x->sizes[1]) && gy->sizes[1] == x->sizes[1] &&
         x->sizes[0] == gy->sizes[0] && x->sizes[2] == 2 * gy->sizes[2] && x->sizes[3] == 2 * gy->sizes[3] &&
         x->sizes[3] <= 96 && ints_are(n.args[5], 1) && num(n.args[6]) == 0 &&
         ((ints_are(n.args[2], 2) && (n.args[3].ints.empty() || ints_are(n.args[3], 2)) && ints_are(n.args[4], 0)) ||
          (ints_are(n.args[2], 3) && ints_are(n.args[3], 2) && ints_are(n.args[4], 1)));
}

// A parameter the optimizer engine steps (adam_engine::eligible, with the
// graph's metadata): a bf16 3x3 conv weight of multiples of 128 channels,
// its gradient and moments of the same shape, all whole NPU tensors.
bool optimizer_param_ok(const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v) {
  auto ok = [&](const Tensor& t) {
    return t.xdna && t.dtype == "BFloat16" && contiguous(t) && t.offset == 0 && t.sizes == p.sizes;
  };
  return ok(p) && ok(g) && ok(m) && ok(v) && p.sizes.size() == 4 && p.sizes[2] == 3 && p.sizes[3] == 3 &&
         p.sizes[0] % 128 == 0 && p.sizes[1] % 128 == 0;
}
// A parameter of the flat arena: plain bf16 XDNA tensors of one shape.
bool optimizer_flat_ok(const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v) {
  auto ok = [&](const Tensor& t) {
    return t.xdna && t.dtype == "BFloat16" && contiguous(t) && t.offset == 0 && t.sizes == p.sizes;
  };
  int64_t values = 1;
  for (int64_t size : p.sizes) values *= size;
  return values > 0 && ok(p) && ok(g) && ok(m) && ok(v);
}

Plan plan_pass(const Graph& g, const std::unordered_set<int>& banned, const step_graph::Dataflow& dataflow) {
  Plan p;
  const int nn = int(g.size());
  p.placement.assign(size_t(nn), "");
  const auto& reads = dataflow.reads;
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
    if (st.mask) r.push_back(st.mask->read());
    if (st.channel_init) {
      const auto& init = *st.channel_init;
      if (st.src < 0) r.push_back({st.node, int(init.copy.source.index)});
      r.push_back({int(init.value.zero), int(init.zero.target.index)});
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
      // No other node between the start and this stage writes what it reads,
      // or what it writes: an out= target (Normalize's sub_ into the clone
      // recorded just before it) publishes at the submission's results, so a
      // host node making that storage later would overwrite the result, or
      // find the storage not yet allocated.
      std::unordered_set<int64_t> rd;
      for (const auto& read : outside_reads(e))
        if (const auto* r = dataflow.read(size_t(read.reader), size_t(read.operand))) rd.insert(r->view.sid);
      for (const auto& write : writes[size_t(st.node)]) rd.insert(write.view.sid);
      for (int i = sub.start; i < st.node; ++i) {
        if (stage_of[size_t(i)] >= 0) continue;
        // This stage computes separate immutable zero/copy values and stages
        // BOTH writes at their original events. The owned zero is not a
        // premature mutation of the buffer this GPU submission reads.
        if (st.channel_init && size_t(i) == st.channel_init->value.zero) continue;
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
        if (pool_bwd_ok(cn) && !cn.out.empty() && cn.out[0] && cn.out[0]->sid == t->sid) return out.terms.push_back({"pool", r, operand});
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
    // The phase run reads packed windows: no wide grid (conv3x3w.py).
    if (x->sizes[3] + 2 > dw_stream::kMaxPackedWp) return false;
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
      if (reads && fusing.count(g[size_t(j)].op)) return false;
    }
    return true;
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
    st.src = from(i, T(n, size_t(low.link_arg)));
    if (low.link_arg2 >= 0) {
      st.src2 = from(i, T(n, size_t(low.link_arg2)));
      if ((st.src >= 0 || st.src2 >= 0) && (st.src < 0 || allowed(st.src)) && (st.src2 < 0 || allowed(st.src2))) return "";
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
    // Dropping a dX stage does not erase its requested weight gradient.
    if (check == "convolution_backward") {
      if (auto native = native_dw_geometry(n))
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
      why = conv_reason(n);
      if (why.empty()) {
        st.kind = Kind::Conv;
        // A stride-2 conv runs in its output grid's submission; its input is
        // read (by the phase run) from outside it.  An im2col conv reads its
        // input from the host (im2col_operands): an outside input (the image:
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
    } else if (check == "max_pool") {
      bool by_max = false;
      why = pool_reason(n, &by_max);
      if (why.empty()) {
        st.kind = Kind::Pool;
        if (place(st, "fwd", grid_of(*n.out[0]), {}, low->needs | (by_max ? fragment_bit("max") : 0u)) < 0) {
          why = "pool: input not ready for a submission";
        }
      }
    } else if (check == "batch_norm") {
      const bool train = n.args.size() >= 8 && num(n.args[5]) != 0;
      st.kind = Kind::Bn;
      if (!train) why = "BN: eval mode";
      else if (const int64_t c = T(n, 0) ? T(n, 0)->sizes[1] : 0;
               !per_channel(T(n, 1), c) || !per_channel(T(n, 2), c) || !per_channel(T(n, 3), c) ||
               !per_channel(T(n, 4), c)) {
        why = "BN: parameters not bf16 per channel";
      } else if (why = linked(st, *low, n); why.empty() && p.stages[size_t(st.src)].tconv) {
        why = "BN: of a transposed conv";  // TODO: stats over the merged rows
      } else if (why.empty() && exports_of(st.src)) {
        why = "BN: its conv has unary exports";  // exports and statistics are exclusive per stream
      }
      if (why.empty()) why = place_linked(st, *low, n);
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
      auto described = channel_writes::initialize_copy(g, dataflow, cat.value_writes, size_t(i));
      if (const auto* unsupported = std::get_if<channel_writes::Unsupported>(&described)) {
        why = "channel initialization: " + unsupported->reason;
      } else {
        auto init = std::get<channel_writes::Initialization>(std::move(described));
        const auto& source = init.value.assignments[0].source;
        const auto& zero_node = g[init.value.zero];
        bool source_changes = false;
        for (size_t later = size_t(i) + 1; later < g.size(); ++later)
          for (const auto& write : dataflow.writes[later]) source_changes |= write.view.sid == source.view.sid;
        const auto alias = [](const Node& node, size_t argument) {
          return node.out_alias.size() == 1 && node.out_alias[0] >= 0 && size_t(node.out_alias[0]) == argument;
        };
        if (init.copy.source.index != 0 || !init.copy.source.elements.empty() || !init.copy.target.elements.empty() ||
            !init.zero.target.elements.empty() || !alias(n, init.copy.target.index) || !alias(zero_node, init.zero.target.index)) {
          // TODO: nested/list return roles need an event sink with exact paths.
          why = "channel initialization: unsupported tensor argument or return roles";
        } else if (!whole(&source.view) || init.value.view.offset != 0 || init.value.view.sizes[1] > 128 ||
                   source.view.sizes[1] > 128 ||
                   init.value.view.strides[0] != init.value.view.sizes[1] * init.value.view.strides[1]) {
          // Private result tensors use canonical logical strides, including
          // singleton batches. TODO: support their other strides and add a
          // multiple-block replace/layout mover when those inputs are needed.
          why = "channel initialization: needs canonical whole parent rows and one output tile";
        } else if (source_changes) {
          // Compatibility source lookup can resolve pending writers. Until
          // device snapshots bind the exact read, never request newer bytes.
          why = "channel initialization: source changes and needs a saved device version";
        } else if ((source.producer && *source.producer >= init.value.zero) || (!source.producer && source.view.pending)) {
          // A later source needs its own zero producer before the copy pass.
          why = "channel initialization: source is not available before zero";
        } else {
          st.kind = Kind::Layout;
          st.src = from(i, T(n, init.copy.source.index));
          st.result_recipe.before_inputs.push_back({int(init.value.zero), LazyResult::Op});
          st.channel_init = std::move(init);
          if (place(st, low->executor, grid_of(st.channel_init->value.view), {}, low->needs) < 0)
            why = "channel initialization: operands are not ready";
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
      } else if (!conv || (conv->kind == Kind::Add ? x->sizes.size() != 4 || x->sizes[1] > 64
                           : conv->kind != Kind::Conv || conv->im2col || conv->tconv || stride2(cn) ||
                             (T(cn, 1)->sizes[2] != 3 && T(cn, 1)->sizes[2] != 1))) {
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
      if (n.op.rfind("aten::leaky_relu", 0) == 0 && num(n.args[1]) > 1.0) why = "act: slope > 1";
      else if (why = linked(st, *low, n); why.empty()) why = place_linked(st, *low, n);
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
      st.gradient_inputs = gradient_source::identity({gradient_source::Read{i, 0}});
      const bool relu = n.op == "aten::threshold_backward.";
      // tanh / sigmoid backward read the saved output (argument 1) like a
      // ReLU's result; their derivative is a tagged unary export.
      const bool tanh = n.op == "aten::tanh_backward.grad_input", sigmoid = n.op == "aten::sigmoid_backward.grad_input";
      using backward_mask::Derivative;
      const auto mask_plan = tanh || sigmoid
          ? backward_mask::Plan{{i, 1}, backward_mask::Unary{tanh ? Derivative::Tanh : Derivative::Sigmoid}}
          : relu ? backward_mask::Plan{{i, 1}, backward_mask::Relu{}}
                 : backward_mask::Plan{{i, 1}, backward_mask::Leaky{float(num(n.args[2]))}};
      st.mask = mask_plan;
      // Every stage this check builds for the node publishes the same way.
      const backward_results::Publication publication = tanh || sigmoid
          ? backward_results::Publication{backward_results::OutRows{}}
          : backward_results::Publication{backward_results::EpilogueRows{}};
      if (tanh || sigmoid) {
        st.result_recipe.publication = publication;
      } else if (relu ? num(n.args[2]) != 0 : num(n.args[3]) != 0 || num(n.args[2]) > 1.0) {
        why = "act backward: result form / slope / threshold";
      }
      // A channel slice (a cat's backward) of a dX or an upsample backward
      // (FromDx, FromUp only).
      const int64_t gc0 = whole(gt) ? 0 : channel_slice(gt);
      const bool sliced = gc0 > 0 || !whole(gt);
      if (why.empty() && (gc0 < 0 || (sliced ? !single_block(gt->sizes[1]) : !grid_ok(gt)) || !x ||
                          x->sizes != gt->sizes || x->dtype != "BFloat16")) {
        why = "act backward: not a 64 / 128-ch grid";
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
                         return c >= 0 && pool_bwd_ok(g[size_t(c)]) && !g[size_t(c)].out.empty() && g[size_t(c)].out[0] &&
                                g[size_t(c)].out[0]->sid == t->sid ? c : -1;
                       };
                       if (dx_of_pg && pool_bwd_ok(g[size_t(pg)])) {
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
        bool matched = false;
        if (form == low->forms.end() && !sliced) {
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
        if (!matched && form == low->forms.end() && !sliced) {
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
          o.gradient_inputs = gradient_source::identity({gradient_source::Read{i, 0}});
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
      } else if (const auto& e = p.stages[size_t(st.src)]; e.mask && e.mask->unary()) {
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
    } else if (check == "add" && n.op == "aten::add_.Tensor" && !grid_ok(T(n, 0))) {
      why = no_engine(n);  // an in-place add of anything but a stage grid (BatchNorm's counter)
    } else if (check == "add") {
      // Forward residual add (in place too: torchvision's out += identity,
      // a reader of its self then links to it in from()), or a backward
      // skip sum no act backward takes.
      Stage sk;
      sk.node = i;
      // Written snapshots are finished values. Keep their ordinary BF16 add:
      // an identity-gradient sum would requantize them through BFP16.
      bool written_sum = false;
      if (unit_sum(n))
        for (size_t argument : {size_t(0), size_t(1)}) {
          const int producer = from(i, T(n, argument));
          written_sum = written_sum || (producer >= 0 && p.stages[size_t(producer)].channel_init.has_value());
        }
      // TODO: an in-place skip sum as its own stage (its rows written back
      // into self); revisit when a graph leaves one to the host.
      if (!written_sum && n.op == "aten::add.Tensor" && skip_add(i, sk) && !read_by_act_bwd(i)) {
        sk.kind = Kind::Sum;
        sk.result_recipe.publication = backward_results::Rows{};
        if (place(sk, "bwd", grid_of(*T(n, 0)), {sk.dz, sk.skip}, low->needs) < 0) {
          why = "skip add: operands in another submission";
        }
      } else if (!written_sum && skip_add(i, sk) && read_by_act_bwd(i)) {
        why = "";  // the act backward that reads it takes it (FromSkip)
      } else if (std::vector<int> locals; !written_sum && conv_dy_sum(i, sk, locals)) {
        // A gradient sum of finished terms that only conv backwards read as
        // their dY (lab04: the first VGG conv's dY, the clone's part
        // gradient plus the relu path's): an identity sum stage (a linear
        // epilogue of its extras); the add runs on the host only if read.
        if (place(sk, "bwd", grid_of(*T(n, 0)), locals, cat.stage_needs("epi")) < 0)
          why = "gradient sum: terms in another submission";
      } else if (!written_sum && backward_gradient_sum(i)) {
        // A gradient sum its backward reader takes (skip sum, extra).
        why = "add: a gradient sum its backward reader takes";
      } else {
        const auto *a = T(n, 0), *b = T(n, 1);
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
        const auto other = [&](const Tensor* c, const Tensor* x) { return !grid_ok(c) || c->sizes != x->sizes; };
        // pow(x, 2) is x * x (torch squares in float: one rounding of the
        // exact product), pow(x, 1) a copy and -x exact: the affine path
        // with no constant operand ("square" reads x twice).
        const bool power = n.op.rfind("aten::pow.Tensor_Scalar", 0) == 0, negation = n.op.rfind("aten::neg", 0) == 0;
        if (power && grid_ok(a) && n.args.size() >= 2 && (num(n.args[1]) == 2.0 || num(n.args[1]) == 1.0))
          st.scalar = num(n.args[1]) == 2.0 ? "square" : "copy";
        else if (negation && grid_ok(a))
          st.scalar = "neg";
        else if (power || negation)
          why = power ? "pow: input not a whole bf16 NPU grid or an exponent other than 1 and 2"
                      : "neg: input not a whole bf16 NPU grid";
        else if (grid_ok(a) && constant(1, a) && other(b, a) && (product || difference || quotient || n.op == "aten::add.Tensor"))
          st.scalar = product ? "mul" : difference ? "sub" : quotient ? "div" : "add";
        else if (difference && grid_ok(b) && constant(0, b) && other(a, b))
          st.scalar = "rsub";
        else if ((product || n.op == "aten::add.Tensor") && grid_ok(b) && constant(0, b) && other(a, b))
          st.scalar = product ? "mul" : "add";  // c * x, c + x: the tensor is argument 1
        if (!st.scalar.empty() && st.scalar != "square" && st.scalar != "copy" && st.scalar != "neg") {
          st.scalar_tensor = st.scalar == "rsub" || (constant(0, b) && grid_ok(b) && !(grid_ok(a) && constant(1, a))) ? 1 : 0;
          const auto& c = n.args[size_t(1 - st.scalar_tensor)];
          st.uniform_constant = c.kind == Value::Tensor_ && !c.t.sizes.empty() && uniform(i, &c.t, 0);
        }
        const auto broadcast = [&](const Tensor* one, const Tensor* many) {
          return one && many && one->sizes.size() == 4 && same_grid(*one, *many) && one->sizes[1] == 1 &&
                 many->sizes[1] > 1 && many->sizes[1] <= 8;
        };
        if (!why.empty()) {
        } else if (!st.scalar.empty()) {
          st.combine = int64_t(1) << 8;  // x's affine prologue times source 1 (ones, or x for a square)
          // The constant is no stage: only the tensor operand links.
          if (!product && !quotient && !power && !negation && (n.args.size() < 3 || num(n.args[2]) != 1.0)) {
            why = st.scalar + ": alpha";
          } else if (why = linked(st, *low, n); why.empty()) {
            const int tensor_stage = st.scalar_tensor ? st.src2 : st.src;
            if (tensor_stage >= 0 && (p.stages[size_t(tensor_stage)].kind == Kind::Bn ||
                                      p.stages[size_t(tensor_stage)].kind == Kind::Act))
              why = st.scalar + ": operand a pending BatchNorm / activation";  // no affine of act(z)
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
        } else if (!grid_ok(a) || !grid_ok(b)) {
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
          why = linked(st, *low, n);
          // The negation folds into source 1's prologue only without a pending
          // BatchNorm or activation there (-act(z) is no affine of z). With
          // one, or an outside subtrahend (its lazy value may carry one the
          // plan cannot see), the combine engine subtracts (operation 2), one
          // rounding too.
          if (why.empty() && difference &&
              (st.src2 < 0 || p.stages[size_t(st.src2)].kind == Kind::Bn ||
               p.stages[size_t(st.src2)].kind == Kind::Act)) {
            st.subtract = false;
            st.combine = int64_t(2) << 8;
          }
          if (why.empty()) why = place_linked(st, *low, n);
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
      if (int b = read_sliced(i) || dx_read_only_by_pool_backward(i) ? dz_of(i) : -1; b >= 0) {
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
                 (dx_read_only_by_pool_backward(i) || read_sliced(i) || dx_unfused(i))) {
        // A finished dY (a loss gradient part) whose dX only max pool
        // backwards read (lab04's perceptual VGG), that is read in channel
        // slices (a cat's sources, run_conv_multi_source) or that no reader
        // fuses (dx_unfused: a lone conv's input gradient): the dX rows as a
        // Dx stage of the tensor (gradient_source::Dense with no stage), a
        // one-node plan when nothing else joins; the pool backward's epilogue
        // reads them as a finished tensor (prepare_pool), the host the
        // slices. An act backward reading the whole dX fuses it instead
        // (dx_outside). TODO(step 6): a stride-2 dX of a finished dY (a lone
        // stride-2 conv backward) still runs per op: stride-2 dX exists only
        // inside an act-backward epilogue (FromDx2); a standalone phase Dx
        // stage is needed before the per-op conv runtime goes.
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
        st.result_recipe.sources = {{i, LazyResult::ConvDx}};
        if (place(st, "bwd", grid_of(*T(n, 1)), {}, low->needs | kEpilogue) >= 0) why = "";
      }
    } else if (check == "optimizer") {
      // _fused_adam_ / _fused_adamw_: self, grads, exp_avgs, exp_avg_sqs,
      // max_exp_avg_sqs, state_steps, lr, beta1, beta2, weight_decay, eps,
      // amsgrad, maximize, grad_scale, found_inf.  One weight-update
      // submission at this node: every parameter's dW that a conv backward of
      // this graph made (the host-stepped ones' too: run_dw_batch joins them),
      // then the optimizer step of the engine's parameters.  The other
      // parameters take the host optimizer.
      const bool plain = n.args.size() >= 15 && !num(n.args[11]) && !num(n.args[12]) &&
                         n.args[13].kind == Value::None && n.args[14].kind == Value::None;
      std::vector<int> dws;
      std::vector<optimizer_execution::ParameterRequest> parameters;
      std::vector<optimizer_execution::Gradient> gradients;
      std::vector<optimizer_execution::FlatRequest> flat;
      for (size_t k = 0; plain && k < n.args[0].list.size(); ++k) {
        auto at = [&](size_t a) -> const Value& { return n.args[a].list[k]; };
        if (n.args[1].list.size() <= k || n.args[2].list.size() <= k || n.args[3].list.size() <= k) break;
        if (at(1).kind != Value::Tensor_) continue;
        if (at(0).kind == Value::Tensor_ && at(2).kind == Value::Tensor_ && at(3).kind == Value::Tensor_ &&
            optimizer_param_ok(at(0).t, at(1).t, at(2).t, at(3).t)) {
          parameters.push_back(optimizer_execution::state_request(k, optimizer_execution::require_state(adam_layout::initial_state_layout(
              at(0).t.sizes[1], at(0).t.sizes[0], adam_engine::stride2_tap_counts()), program_stream::catalogue()),
              dataflow, size_t(i), {0, {k}}, {2, {k}}, {3, {k}}));
        }
        const step_graph::Argument read{1, {k}};
        auto source = optimizer_execution::gradient_source(dataflow, size_t(i), read, [&](size_t producer) {
          const auto* lowering = cat.find(g[producer].op);
          return lowering && lowering->deferred_batch == "dw" ? lowering->deferred_output : std::optional<size_t>{};
        });
        if (const auto* dw = std::get_if<optimizer_execution::DwGradient>(&source)) dws.push_back(int(dw->producer));
        // TODO: a flat parameter whose gradient is a dW of this submission (a
        // 1x1 / 4x4 weight) needs that dW to write G in flat order; it takes
        // the host optimizer until then (revisit when a model's such weight
        // dominates the host step).
        else if ((parameters.empty() || parameters.back().index != k) && at(0).kind == Value::Tensor_ &&
                 at(2).kind == Value::Tensor_ && at(3).kind == Value::Tensor_ &&
                 optimizer_flat_ok(at(0).t, at(1).t, at(2).t, at(3).t))
          flat.push_back(optimizer_execution::flat_request(k, dataflow, size_t(i), {0, {k}}, {2, {k}}, {3, {k}}));
        gradients.push_back({k, read, std::move(source)});
      }
      const auto stepped = parameters.size() + flat.size();
      if (plain) p.optimizer_steps.push_back({i, parameters, {}, cat.node_handlers.at(low->executor), dataflow.written_arguments(size_t(i)), std::move(gradients), std::move(flat)});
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
    } else {
      why = no_engine(n);
    }
    if (stage_of[size_t(i)] < 0 && !why.empty()) p.placement[size_t(i)] = "host: " + why;
  }

  // A submission without an engine runs nothing worth a dispatch: its nodes
  // go back to per-op execution; so does one of a single stage, which the
  // per-op path runs the same, unless that stage is a conv's dX with the act
  // backward as its epilogue (no BatchNorm to chain with, e.g. the
  // autoencoder's stride-2 layers, each on its own grid): per op that act
  // backward is a host pass, and a 4x4 dX has no per-op NPU path; nor do a
  // transposed, 4x4 or im2col conv (the autoencoder's last layer, alone
  // before the host sigmoid).
  for (size_t k = 0; k < p.subs.size(); ++k) {
    auto& sub = p.subs[k];
    if (!cat.by_fragments(sub.executor) || sub.stages.empty()) continue;  // an image's own submission (the optimizer)
    bool engine = false, lone_ok = false;
    for (int s : sub.stages) {
      const auto& st = p.stages[size_t(s)];
      const auto kd = st.kind;
      const bool dx = !gradient_source::identity_only(st.gradient_inputs);
      const bool cpu_per_op = kd == Kind::Conv && (st.tconv || st.im2col || T(g[size_t(st.node)], 1)->sizes[2] == 4);
      // A tanh / sigmoid backward computes its derivative on the NPU (an
      // export), unlike an identity epilogue the per-op path runs the same.
      const bool unary = st.mask && st.mask->unary();
      // An elementwise stage reading a stage's rows (from an earlier
      // submission: lab04's backward after the host finished a uniform):
      // per op the host would unpack those rows first; on the NPU its rows
      // feed the next stage. One of host tensors only stays on the host
      // (an NPU pass would only add a pack and an unpack).
      const auto& pn = g[size_t(st.node)];
      const bool product = kd == Kind::Add && [&] {
        for (size_t a : {size_t(0), size_t(1)}) {
          const auto* t = a < pn.args.size() ? T(pn, a) : nullptr;
          const int pr = t ? producer_of(st.node, t) : -1;
          if (pr >= 0 && stage_of[size_t(pr)] >= 0 && !p.stages[size_t(stage_of[size_t(pr)])].dropped) return true;
        }
        return false;
      }();
      engine = engine || kd == Kind::Conv || kd == Kind::BnB || kd == Kind::Layout || dx || unary || product;
      // A lone conv is a one-node plan (step 6: the per-op conv path goes).
      lone_ok = lone_ok || dx || cpu_per_op || unary || product || kd == Kind::Conv || kd == Kind::Layout;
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

// Placements of later stages may rely on a stage that turns out alone in its
// submission (its node then runs per op, later than the submission start
// they assumed): plan again without the openers of those submissions until
// nothing is dropped. Each pass bans one node per dropped submission.
Plan plan_step(const Graph& g) {
  auto dataflow = step_graph::trace(g);
  std::unordered_set<int> banned;
  for (;;) {
    Plan p = plan_pass(g, banned, dataflow);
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
      std::vector<size_t> before;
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
      p.dataflow = std::make_shared<const step_graph::Dataflow>(std::move(dataflow));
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
std::string structure_key(const Graph& g) {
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
        break;
      }
      case Value::Scalar: {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.17g", v.num);
        k += buf;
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
    } else if (iv.isInt() || iv.isDouble() || iv.isScalar()) {
      v.kind = Value::Scalar;
      v.num = iv.isInt() ? double(iv.toInt()) : iv.isDouble() ? iv.toDouble() : iv.toScalar().toDouble();
    }
    return v;
  }

  static Node node(const c10::OperatorHandle& op) {
    Node result;
    result.op = op.schema().name() + "." + op.schema().overload_name();
    const auto& args = op.schema().arguments();
    for (size_t i = 0; i < args.size(); ++i)
      if (args[i].alias_info() && args[i].alias_info()->isWrite()) result.writes.push_back(int(i));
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
    } else if (py::isinstance<py::int_>(h) || py::isinstance<py::float_>(h)) {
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
    py::list flat;
    for (const auto& parameter : step.flat) flat.append(parameter.index);
    action["flat"] = flat;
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
  auto scalar_geometry = [](const dw_execution::Native& native) {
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
  py::list native_dws, transformed_geometries;
  for (const auto& dw : p.dw_declarations) {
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
