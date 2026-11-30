namespace adaptive_pool_exec {
using namespace chain_exec;
const ExecutorContract contract{"adaptive average","npu_adaptive.metadata","npu_adaptive.prepare","npu_adaptive",[]{return true;}};
struct Exec final:ExecBase {
  size_t node;
  adaptive_pool::SweepPlan operation;
  step_graph::Read read;
  Grid grid;
  window_inputs::OutputBuffer output;
  std::optional<window_inputs::RowStorage> source_layout;
  std::optional<adaptive_pool::SweepPlan::Stream> sweep;
  std::optional<PublishedRowSource> source;
  std::optional<at::Tensor> tensor;
  std::shared_ptr<Conv3x3wPacked> result;
  Exec(size_t event,adaptive_pool::SweepPlan plan,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
    :ExecBase(order,1,adaptive_pool_exec::contract,std::move(flow)),node(event),operation(std::move(plan)),
     read(*provenance->read(node,0)),grid(operation.output_shape()[0],operation.output_shape()[2],operation.output_shape()[3]),
     output(grid.output_plan(grid.conv_groups(operation.input[1])*R::kGroupOutRows,operation.input[1])){}
  bool prepare_metadata()override{return grid.groups<=R::kMaxGroups;}
  bool raster_output_accepted(const row_declarations::Table& table)const {
    return row_declarations::intersect(table.accepted_output({node,0}),row_declarations::Formats::Raster)!=
        row_declarations::Formats::None;
  }
  void declare_values(row_declarations::Table& table)const override {
    if(raster_output_accepted(table))if(auto view=output_view(node,0))
      table.declare({node,0},{*view,{node,output.rows,output.blocks,forward_row_values::Identity{}}});
  }
  void declare_input_formats(row_declarations::Table& table) const override {
    table.accept_input(node,read.argument,row_declarations::Formats::Raster);
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    if(read.producer)if(auto index=provenance->output(read))store.require(row_declarations::Output{*read.producer,*index},consumer);
  }
  RowRecipe snapshot_row_recipe() override {
    return row_recipe(*this,&Exec::source_layout,&Exec::sweep);
  }
  void plan_row_handoffs(const row_declarations::Table& table)override {
    if(!raster_output_accepted(table))
      throw std::invalid_argument("BF16 adaptive sweep cannot publish the requested non-raster gradient layout");
    if(const auto* declared=row_declarations::primary_rows(table,*provenance,read)) {
      if(row_declarations::same_view(declared->view,read.view))source_layout=declared->value.rows;
    } else if(!read.producer) {
      if(const auto* input=chain_match::tensor_arg(*order.at(node),0))
        if(auto ready=capture_row_storage(input->storage().unsafeGetStorageImpl()))
          if(row_declarations::same_view(ready->view,read.view))source_layout=describe_row_storage(ready->rows);
    }
    if(!source_layout)throw std::invalid_argument("BF16 adaptive sweep has no declared raster input");
    try {
      using Raster=adaptive_pool::SweepPlan::Raster;
      sweep=operation.stream(Raster::rows(*source_layout,operation.source_shape()),
                             Raster::rows(output.rows,operation.output_shape()),false);
    } catch(const std::invalid_argument&) { source_layout.reset(); return; }
      catch(const std::overflow_error&) { source_layout.reset(); return; }
    program_stages.emplace_back(program_stream::catalogue().select("adaptive_sweep",std::nullopt).needs);
  }

  bool shape_current()const {
    if(!operation.backward)return true;
    const auto* self=chain_match::tensor_arg(*order.at(node),1);
    const auto* declared=provenance->read(node,1);
    return self && declared && tensor_view_matches(*self,declared->view);
  }
  bool sources_ready() const override {
    return !producer_fell_back(read) || skip("adaptive source producer fell back");
  }
  bool prepare_data() {
    const auto* input=chain_match::tensor_arg(*order.at(node),0);
    TORCH_CHECK(source_layout && sweep.has_value() && input && !input->is_neg() && !input->is_conj() &&
        tensor_view_matches(*input,read.view) && shape_current(),"selected adaptive average lost its declared row operand");
    tensor=*input;
    if(read.producer && saved_sources)if(auto index=provenance->output(read))
      if(const auto* saved=saved_sources->find(row_declarations::Output{*read.producer,*index}))
        if(const auto* rows=std::get_if<PublishedRowSource>(saved))source=*rows;
    if(!source)source=capture_row_storage(input->storage().unsafeGetStorageImpl());
    const auto actual=source?describe_row_storage(source->rows):std::nullopt;
    TORCH_CHECK(actual && row_copy::same(*actual,*source_layout) && row_declarations::same_view(source->view,read.view) &&
        published_rows_current(*input,*source),"selected adaptive average source publication changed");
    result=tiled_pool_exec::Exec::zeros(output.rows.bytes);
    return true;
  }
  void lower() {
    stream.push_back({"adaptive_sweep",program_stream::catalogue().submission_key("adaptive_sweep",sweep->key()),sweep->args()});
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind() {
    targets.push_back({{0,{{source->rows.npu->bo,0}}},{2,{{result->bo,0}}}});
    return true;
  }
  void results() {
    TORCH_CHECK(published_rows_current(*tensor,*source) && tensor_view_matches(*tensor,read.view) &&
        !tensor->is_neg() && !tensor->is_conj() && shape_current(),"adaptive source changed during private computation");
    auto value=grid.rows_tensor(result,operation.input[1],0,true,false);virtual_value_of(value)->rows->zero_channels=true;
    std::vector<at::Tensor> values;values.push_back(std::move(value));finish_node(*order.at(node),std::move(values));
  }
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"adaptive average ran outside its original read event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const adaptive_pool::SweepPlan& plan,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,plan,order,std::move(flow));
}
} // namespace adaptive_pool_exec

namespace adaptive_float_pool_exec {
using namespace chain_exec;
const ExecutorContract contract{"Float adaptive average","npu_adaptive_float.metadata","npu_adaptive_float.prepare","npu_adaptive_float",[]{return true;}};
struct Exec final:ExecBase {
  size_t node;
  adaptive_pool::SweepPlan operation;
  step_graph::Read read;
  std::optional<adaptive_pool::SweepPlan::Stream> sweep;
  std::optional<at::Tensor> input;
  std::optional<FloatDeviceSource> source;
  at::Tensor target;
  Exec(size_t event,adaptive_pool::SweepPlan plan,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
    :ExecBase(order,1,adaptive_float_pool_exec::contract,std::move(flow)),node(event),operation(std::move(plan)),read(*provenance->read(node,0)){}
  bool prepare_metadata()override{return true;}
  // The result is a contiguous Float allocation, not a blocked row value.
  void declare_values(row_declarations::Table&)const override {}
  RowRecipe snapshot_row_recipe() override { return row_recipe(*this,&Exec::sweep); }
  void plan_row_handoffs(const row_declarations::Table&)override {
    using Raster=adaptive_pool::SweepPlan::Raster;
    sweep=operation.stream(Raster::nchw(operation.source_shape()),Raster::nchw(operation.output_shape()),true);
    program_stages.emplace_back(program_stream::catalogue().select("adaptive_sweep",std::nullopt).needs);
  }
  bool shape_current()const {
    if(!operation.backward)return true;
    const auto* self=chain_match::tensor_arg(*order.at(node),1);
    const auto* declared=provenance->read(node,1);
    return self && declared && tensor_view_matches(*self,declared->view);
  }
  bool sources_ready() const override {
    return !producer_fell_back(read) || skip("Float adaptive source producer fell back");
  }
  bool prepare_data() {
    const auto* value=chain_match::tensor_arg(*order.at(node),0);
    TORCH_CHECK(sweep.has_value() && value && tensor_view_matches(*value,read.view) &&
        !value->is_neg() && !value->is_conj() && shape_current(),"Float adaptive operand changed");
    if(read.producer) {
      TORCH_CHECK(order.at(*read.producer)->done,"Float adaptive producer has not completed");
    } else {
      auto* allocation=allocation_from_tensor(*value);
      TORCH_CHECK(allocation && !read.view.pending && !allocation->pending_value.load() && !virtual_value_of(*value),
          "Float adaptive external input is not a ready boundary");
      ensure_device_current(*value);
    }
    input=*value;source=capture_float_device(*value,read.view);
    TORCH_CHECK(source,"Float adaptive operand lost its current whole allocation");
    const auto& meta=order.at(node)->out_meta.at(0);
    target=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),at::kFloat);
    prepare_npu_output(target);
    return true;
  }
  void lower() {
    stream.push_back({"adaptive_sweep",program_stream::catalogue().submission_key("adaptive_sweep",sweep->key()),sweep->args()});
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind() {
    targets.push_back({{0,{{allocation_from_tensor(*input)->bo,0}}},{2,{{allocation_from_tensor(target)->bo,0}}}});
    return true;
  }
  void results() {
    TORCH_CHECK(float_device_current(*input,read.view,*source) && shape_current(),"Float adaptive source changed during private computation");
    mark_device_dirty(target);std::vector<at::Tensor> values;values.push_back(std::move(target));
    finish_node(*order.at(node),std::move(values));
  }
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"Float adaptive average ran outside its original read event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const adaptive_pool::SweepPlan& plan,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,plan,order,std::move(flow));
}
} // namespace adaptive_float_pool_exec
