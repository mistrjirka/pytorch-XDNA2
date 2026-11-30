// An optional side result at the original convolution backward event. The
// ordinary node still owns dX and dW, including DxRows/DwOnly publication.
namespace conv_bias_exec {
using namespace chain_exec;
const ExecutorContract contract{"conv bias", "npu_conv_bias.metadata", "npu_conv_bias.prepare", "npu_conv_bias", []{return true;}};
struct Exec final : ExecBase {
  size_t node;
  step_graph::Read read;
  std::array<int64_t,4> shape;
  std::optional<window_inputs::RowStorage> layout;
  std::optional<conv_bias_plan::Plan> plan;
  std::optional<PublishedRowSource> source;
  at::Tensor result;
  std::shared_ptr<Conv3x3wPacked> values, partial0, partial1, sums, controls, frame_input, frame_output;
  Exec(size_t event, const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      : ExecBase(order,1,conv_bias_exec::contract,std::move(flow)), node(event), read(*provenance->read(event,0)) {
    for (size_t i=0;i<4;++i) shape[i]=read.view.sizes[i];
  }
  bool prepare_metadata() override { return true; }
  void declare_values(row_declarations::Table&) const override {}
  void require_saved_sources(SavedSources& store,size_t consumer,size_t) const override {
    if (read.producer) if (auto output=provenance->output(read))
      store.require(row_declarations::Output{*read.producer,*output},consumer);
  }
  RowRecipe snapshot_row_recipe() override {
    return row_recipe(*this,&Exec::layout,&Exec::plan);
  }
  void plan_row_handoffs(const row_declarations::Table& table) override {
    if (const auto* declared=row_declarations::primary_rows(table,*provenance,read)) {
      if (row_declarations::same_view(declared->view,read.view)) layout=declared->value.rows;
    } else if (!read.producer) {
      if (const auto* tensor=chain_match::tensor_arg(*order.at(node),0))
        if (auto ready=capture_row_storage(tensor->storage().unsafeGetStorageImpl()))
          if (row_declarations::same_view(ready->view,read.view)) layout=describe_row_storage(ready->rows);
    }
    if (!layout) return;
    try { plan=conv_bias_plan::make(shape,*layout); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::overflow_error&) { return; }
    const auto copy=program_stream::catalogue().select("parameter_pack",std::nullopt).needs;
    const auto compute=program_stream::catalogue().select("float_loss",std::nullopt).needs;
    for (const auto& stage:plan->stages) {
      program_stages.emplace_back(copy); program_stages.emplace_back(copy);
      program_stages.emplace_back(compute); program_stages.emplace_back(copy);
    }
  }
  bool prepare_data() {
    if (!plan || order.at(node)->done) return false;
    const auto* tensor=chain_match::tensor_arg(*order.at(node),0);
    if (!tensor || !tensor_view_matches(*tensor,read.view) || tensor->is_neg() || tensor->is_conj()) return false;
    if (read.producer && saved_sources) if (auto index=provenance->output(read))
      if (const auto* saved=saved_sources->find(row_declarations::Output{*read.producer,*index}))
        if (const auto* rows=std::get_if<PublishedRowSource>(saved)) source=*rows;
    if (!source) source=capture_row_storage(tensor->storage().unsafeGetStorageImpl());
    const auto actual=source?describe_row_storage(source->rows):std::nullopt;
    if (!actual || !row_copy::same(*actual,*layout) || !row_declarations::same_view(source->view,read.view) ||
        !published_rows_current(*tensor,*source)) return false;
    const auto& meta=order.at(node)->out_meta.at(2);
    result=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),meta.dtype);
    prepare_npu_output(result);
    values=acquire_npu_out(plan->values_bytes); partial0=acquire_npu_out(plan->partial_bytes);
    partial1=acquire_npu_out(plan->partial_bytes); sums=acquire_npu_out(plan->sums_bytes);
    controls=acquire_npu_out(plan->controls.size()*sizeof(uint32_t));
    std::memcpy(controls->ptr,plan->controls.data(),plan->controls.size()*sizeof(uint32_t)); sync(controls);
    frame_input=acquire_npu_out(16*fp32_fold::frame);
    frame_output=acquire_npu_out(16*fp32_fold::frame);
    return true;
  }
  void lower() {
    auto& cat=program_stream::catalogue();
    for (const auto& stage:plan->stages) {
      stream.push_back({"parameter_pack",cat.submission_key("parameter_pack",stage.headers.plan.key()),stage.headers.plan.args()});
      stream.push_back({"parameter_pack",cat.submission_key("parameter_pack",stage.input.plan.key()),stage.input.plan.args()});
      stream.push_back({"float_loss",cat.submission_key("float_loss",stage.key()),stage.args()});
      stream.push_back({"parameter_pack",cat.submission_key("parameter_pack",stage.output.plan.key()),stage.output.plan.args()});
    }
  }
  bool load_programs() { return load_selected_stream(0); }
  bool run_prerequisites() { return true; }
  bool host_objects() { scratch=acquire_npu_out(kScratchBytes); return true; }
  ShimBo* buffer(conv_bias_plan::Buffer kind) const {
    using B=conv_bias_plan::Buffer;
    switch(kind) {
      case B::Rows:return source->rows.npu->bo;
      case B::Values:return values->bo;
      case B::Partial0:return partial0->bo;
      case B::Partial1:return partial1->bo;
      case B::Sums:return sums->bo;
      case B::Result:return allocation_from_tensor(result)->bo;
    }
    TORCH_INTERNAL_ASSERT(false);
    return nullptr;
  }
  bool bind() {
    for (const auto& s:plan->stages) {
      targets.push_back({{0,{{controls->bo,s.headers.source_offset}}},{2,{{frame_input->bo,s.headers.target_offset}}}});
      targets.push_back({{0,{{buffer(s.source),s.input.source_offset}}},{2,{{frame_input->bo,s.input.target_offset}}}});
      targets.push_back({{0,{{frame_input->bo,0}}},{2,{{frame_output->bo,0}}}});
      targets.push_back({{0,{{frame_output->bo,s.output.source_offset}}},{2,{{buffer(s.destination),s.output.target_offset}}}});
    }
    return true;
  }
  void results() {
    auto& n=*order.at(node);
    const auto* tensor=chain_match::tensor_arg(n,0);
    TORCH_CHECK(tensor && tensor_view_matches(*tensor,read.view) && published_rows_current(*tensor,*source),
                "conv bias row source changed during computation");
    mark_device_dirty(result);
    if (auto output=n.outputs.at(2).lock()) adopt_result(output,n.out_meta.at(2),std::move(result),n.op);
    const auto mask=n.inputs.at(9).toBoolList();
    n.inputs[9]=c10::IValue(c10::List<bool>({mask.get(0),mask.get(1),false}));
  }
  bool run() override {
    TORCH_CHECK(read_event && *read_event==node,"conv bias ran outside its original event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const std::vector<std::shared_ptr<DeferredNode>>& order,
                                        std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,order,std::move(flow));
}
}
