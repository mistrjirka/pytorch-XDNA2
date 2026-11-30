// Side effect at the original BatchNorm event. The forward chain owns the
// exact saves and statistics; this executor never finishes the BN node.
namespace bn_running_exec {
using namespace chain_exec;
const ExecutorContract contract{"tracked BatchNorm", "npu_bn_running.metadata", "npu_bn_running.prepare", "npu_bn_running", []{return true;}};
struct Exec final : ExecBase {
  size_t node;
  std::optional<bn_tracked_plan::Direct> plan;
  std::shared_ptr<XdnaChannelStats> stats;
  std::array<at::Tensor, 2> running;
  Exec(size_t event, const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      : ExecBase(order, 1, bn_running_exec::contract, std::move(flow)), node(event) {}
  bool prepare_metadata() override {
    const auto& n = *order.at(node);
    const auto* x = chain_match::tensor_arg(n, 0);
    const auto* mean = chain_match::tensor_arg(n, 3);
    const auto* variance = chain_match::tensor_arg(n, 4);
    if (!x || !mean || !variance || !mean->defined() || !variance->defined() || x->dim() != 4 || x->scalar_type() != at::kBFloat16 ||
        !x->is_contiguous() || n.inputs.size() < 8 || !n.inputs[5].toBool()) return false;
    const int64_t channels = x->size(1);
    if (channels <= 0 || channels > 128 || (channels & 1)) return false;
    for (size_t argument : {1u, 2u, 3u, 4u}) {
      const auto* t = chain_match::tensor_arg(n, argument);
      if (!t || !t->defined()) {
        if (argument >= 3) return false;
        continue;
      }
      if (!is_xdna(*t) || t->scalar_type() != at::kBFloat16 || !t->is_contiguous() ||
          t->dim() != 1 || t->size(0) != channels) return false;
    }
    int64_t count = 1;
    for (const int dim : {0, 2, 3}) {
      if (x->size(dim) <= 0 || x->size(dim) > (int64_t(1) << 20) / count) return false;
      count *= x->size(dim);
    }
    if (count <= 1) return false;
    try {
      plan.emplace(size_t(channels), R::kN, kSumBytes, uint32_t(count),
                   c10::BFloat16(float(n.inputs[6].toDouble())).x);
    } catch (const std::invalid_argument&) { return false; }
      catch (const std::overflow_error&) { return false; }
    program_stages.emplace_back(program_stream::catalogue().select("float_bn", std::nullopt).needs);
    return true;
  }
  void declare_values(row_declarations::Table&) const override {}
  bool prepare_data() {
    if (!plan || order.at(node)->done) return false;
    const auto& n = *order.at(node);
    const auto* x = chain_match::tensor_arg(n, 0);
    const auto* mean = chain_match::tensor_arg(n, 3);
    const auto* variance = chain_match::tensor_arg(n, 4);
    if (!x || !mean || !variance || !mean->defined() || !variance->defined()) return false;
    stats = channel_stats_of(*x);
    if (!stats || stats->coef_owner != std::optional<uint64_t>(n.seq) || !stats->exact_coef ||
        !stats->coef_saves[0].defined() || !stats->coef_saves[1].defined() || stats->coef_affine.empty() ||
        stats->deferred_sums.size() != 1 || stats->coef_width != size_t(Grid::bw(x->size(1))) ||
        stats->count != double(x->size(0) * x->size(2) * x->size(3)) || !rows_of(*x)) return false;
    running = {*mean, *variance};
    for (size_t i = 0; i < 2; ++i) {
      auto* allocation = allocation_from_tensor(running[i]);
      if (!allocation || !allocation->bo || running[i].storage_offset()!=0 ||
          allocation->bytes<plan->channels*2 || !allocation_matches(stats->running_read_stamps[i], *allocation) ||
          allocation->pending_value.load() || virtual_value_of(running[i])) return false;
      {
        std::lock_guard<std::mutex> guard(allocation->pending_mutex);
        if (allocation->pending_host_write) return false;
      }
      ensure_device_current(running[i]);
      if (!allocation_matches(stats->running_read_stamps[i], *allocation)) return false;
    }
    return stats->deferred_sums[0] && stats->deferred_sums[0]->bytes>=plan->stats_extent;
  }
  void lower() {
    auto& cat = program_stream::catalogue();
    stream.push_back({"float_bn", cat.submission_key("float_bn", plan->key()), plan->args()});
  }
  bool load_programs() { return load_selected_stream(0); }
  bool run_prerequisites() { return true; }
  bool host_objects() { scratch = acquire_npu_out(kScratchBytes); return true; }
  bool bind() {
    targets.push_back({{0, {{stats->deferred_sums[0]->bo, 0}}},
                       {1, {{allocation_from_tensor(running[0])->bo, 0}}},
                       {2, {{allocation_from_tensor(running[1])->bo, 0}}}});
    return true;
  }
  void results() {
    for (size_t i = 0; i < 2; ++i) {
      mark_device_dirty(running[i]);
      stats->running_published_stamps[i] = allocation_stamp(*allocation_from_tensor(running[i]));
    }
    stats->running_published_owner = order.at(node)->seq;
  }
  bool run() override {
    TORCH_CHECK(read_event && *read_event == node, "tracked BatchNorm ran outside its original event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node, const std::vector<std::shared_ptr<DeferredNode>>& order,
                                        std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract, node, order, std::move(flow));
}
} // namespace bn_running_exec
