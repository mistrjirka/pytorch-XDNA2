// Column-mode streaming reduction at the original convolution backward event.
// This reads the original dY, including for transposed convolutions whose dW
// kernel reverses the roles of X and dY.
namespace column_bias_exec {
using namespace chain_exec;
const ExecutorContract contract{"column bias", "npu_column_bias.metadata", "npu_column_bias.prepare",
                                "npu_column_bias", [] { return true; }};
struct Exec final : ExecBase {
  size_t node;
  step_graph::Read read;
  std::optional<window_inputs::RowStorage> layout;
  std::optional<float_loss_plan::Bf16ColumnSumStream> recipe;
  std::optional<PublishedRowSource> source;
  at::Tensor result, compact_source;
  std::shared_ptr<Conv3x3wPacked> frame_partials;
  std::optional<allocation_version::Stamp> compact_stamp;
  at::Tensor* returned = nullptr;  // only set during the original event's callback
  const bool ordered_dw;

  Exec(size_t event, const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      : ExecBase(order, 1, column_bias_exec::contract, std::move(flow)), node(event), read(*provenance->read(event, 0)),
        ordered_dw([&] {
          const auto& recipe = order.at(event)->dw_recipe;
          const auto* transformed = recipe ? std::get_if<dw_execution::Transformed>(&*recipe) : nullptr;
          return transformed && std::holds_alternative<dw_operand_geometry::TransposedPhases>(
              transformed->operands.primary.transform);
        }()) {}

  bool prepare_metadata() override { return true; }
  void declare_values(row_declarations::Table&) const override {}
  void require_saved_sources(SavedSources& store, size_t consumer, size_t) const override {
    if (read.producer) if (auto output = provenance->output(read))
      store.require(row_declarations::Output{*read.producer, *output}, consumer);
  }
  RowRecipe snapshot_row_recipe() override { return row_recipe(*this, &Exec::layout, &Exec::recipe); }
  void plan_row_handoffs(const row_declarations::Table& table) override {
    if (const auto* declared = row_declarations::primary_rows(table, *provenance, read)) {
      if (row_declarations::same_view(declared->view, read.view)) layout = declared->value.rows;
    } else if (!read.producer) {
      if (const auto* t = chain_match::tensor_arg(*order.at(node), 0))
        if (auto ready = capture_row_storage(t->storage().unsafeGetStorageImpl()))
          if (row_declarations::same_view(ready->view, read.view)) layout = describe_row_storage(ready->rows);
    }
    const auto& s = read.view.sizes;
    try {
      if (layout) recipe.emplace(s.at(0), s.at(1), s.at(2), s.at(3), *layout);
      else if (!read.view.offset && step_graph::contiguous(read.view))
        recipe = float_loss_plan::Bf16ColumnSumStream::compact_nchw(s.at(0),s.at(1),s.at(2),s.at(3));
    }
    catch (const std::invalid_argument&) { return; }
    catch (const std::overflow_error&) { return; }
    if (!recipe) return;
    program_stages.emplace_back(program_stream::catalogue().select_handler("float_loss", "bias").needs);
  }
  bool prepare_data() {
    if (!recipe || order.at(node)->done) return false;
    const auto* t = chain_match::tensor_arg(*order.at(node), 0);
    if (!t || !tensor_view_matches(*t, read.view) || t->is_neg() || t->is_conj()) return false;
    if (read.producer && saved_sources) if (auto index = provenance->output(read))
      if (const auto* saved = saved_sources->find(row_declarations::Output{*read.producer, *index}))
        if (const auto* rows = std::get_if<PublishedRowSource>(saved)) source = *rows;
    if (ordered_dw && recipe->compact()) {
      const auto phase = phase_rows_of(*t);
      if (phase && phase->dw_compact) {
        // The old host phase pack implicitly materialized the original dY.
        // Compact split publication does not: bind the original raster, not
        // either of its phase rasters. Both descriptors use the same already
        // selected column-bias fragment; no re-selection or transfer.
        if (!source) source = capture_row_storage(t->storage().unsafeGetStorageImpl());
        layout = source ? describe_row_storage(source->rows) : std::nullopt;
        TORCH_CHECK(layout && row_declarations::same_view(source->view,read.view) &&
                        published_rows_current(*t,*source),
                    "compact split: ordered bias lacks the current original dY raster");
        const auto& s = read.view.sizes;
        recipe.emplace(s.at(0),s.at(1),s.at(2),s.at(3),*layout);
      }
    }
    if (recipe->compact()) {
      auto* allocation = xdna_allocation_of(t->storage().unsafeGetStorageImpl());
      if (!allocation || !allocation->bo || recipe->source_bytes() > allocation->bytes ||
          allocation->pending_value.load() || virtual_value_of(*t)) return false;
      { std::lock_guard<std::mutex> lock(allocation->pending_mutex); if (allocation->pending_host_write) return false; }
      ensure_device_current(*t);
      compact_source = *t;
      compact_stamp = allocation_stamp(*allocation);
    } else {
      if (!source) source = capture_row_storage(t->storage().unsafeGetStorageImpl());
      const auto actual = source ? describe_row_storage(source->rows) : std::nullopt;
      if (!actual || !row_copy::same(*actual, *layout) || !row_declarations::same_view(source->view, read.view) ||
          !published_rows_current(*t, *source)) return false;
    }
    result = xdna_empty_like_shape({c10::SymInt(recipe->destination_bytes() / 2)}, at::kBFloat16);
    result.unsafeGetTensorImpl()->set_sizes_contiguous({recipe->channels});
    prepare_npu_output(result);
    return true;
  }
  program_stream::Stream bias_stream() const {
    return {"float_loss", program_stream::catalogue().submission_key("float_loss", recipe->key()), recipe->args()};
  }
  at::Tensor attach_ordered_leg(Conv3x3wDwJob& job, const at::Tensor& original) {
    TORCH_CHECK(ordered_dw && prepare_data(), "ordered transposed dW cannot bind the original dY");
    const auto* input = chain_match::tensor_arg(*order.at(node), 0);
    TORCH_CHECK(input && tensor_view_matches(original, read.view) &&
                original.storage().unsafeGetStorageImpl() == input->storage().unsafeGetStorageImpl(),
                "ordered transposed dW did not bind the original dY allocation");
    auto* allocation = allocation_from_tensor(result);
    auto owner = std::make_shared<DwBiasBo>();
    owner->buffer = CachedBo{allocation->bo, allocation->mapped, allocation->bytes, false};
    allocation->dw_bias_bo = owner;
    job.bias_target = owner;
    const auto bytes = recipe->partials_bytes();
    job.ordered_bias.emplace(OrderedDwBias{bias_stream(), compact_source, compact_stamp,
        source ? std::optional{source->rows} : std::nullopt,
        bytes ? acquire_npu_out(bytes) : nullptr, recipe->source_offset});
    return std::move(result);
  }
  void lower() { stream.push_back(bias_stream()); }
  bool load_programs() { return load_selected_stream(0); }
  bool run_prerequisites() { return true; }
  bool host_objects() {
    scratch = acquire_npu_out(kScratchBytes);
    if (const auto bytes = recipe->partials_bytes()) frame_partials = acquire_npu_out(bytes);
    return true;
  }
  bool bind() {
    auto* bo = recipe->compact() ? allocation_from_tensor(compact_source)->bo : source->rows.npu->bo;
    targets.push_back({{0, {{bo, recipe->source_offset}}},
                       {2, {{allocation_from_tensor(result)->bo, 0}}}});
    if (frame_partials) targets.back()[3]={{frame_partials->bo,0}};
    return true;
  }
  void results() {
    const auto* tensor = chain_match::tensor_arg(*order.at(node), 0);
    TORCH_CHECK(tensor && tensor_view_matches(*tensor, read.view) &&
                (recipe->compact()?allocation_matches(compact_stamp,*allocation_from_tensor(*tensor)):
                                   published_rows_current(*tensor,*source)),
                "column bias dY changed during submission");
    mark_device_dirty(result);
    TORCH_INTERNAL_ASSERT(returned && !returned->defined());
    *returned = std::move(result);
  }
  bool run() override {
    TORCH_CHECK(read_event && *read_event == node, "column bias ran outside its original event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node, const std::vector<std::shared_ptr<DeferredNode>>& order,
                                         std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract, node, order, std::move(flow));
}
}
