#include "loss_reduce_stream.h"

namespace bf16_mse_exec {
using namespace chain_exec;
const ExecutorContract contract{"BF16 MSE","npu_bf16_mse.metadata","npu_bf16_mse.prepare","npu_bf16_mse",[]{return true;}};
struct Exec final:ExecBase {
  size_t node;
  bf16_mse_plan::Operation operation;
  step_graph::Read source_read,target_read;
  std::optional<step_graph::Read> seed_read;
  std::optional<window_inputs::RowStorage> source_layout;
  std::optional<loss_reduce_stream::Rows> forward;
  std::unique_ptr<Grid> grid;
  std::optional<window_inputs::OutputBuffer> row_output;
  std::optional<PublishedRowSource> source;
  struct Input {at::Tensor tensor;allocation_version::Stamp version;};
  std::optional<Input> target_input,seed_input;
  at::Tensor scalar_output;
  std::shared_ptr<Conv3x3wPacked> row_result,worker_partials;
  Exec(size_t event,bf16_mse_plan::Operation op,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
    :ExecBase(order,1,bf16_mse_exec::contract,std::move(flow)),node(event),operation(op),
     source_read(*provenance->read(node,op.backward?1:0)),target_read(*provenance->read(node,op.backward?2:1)) {
    if(op.backward) {
      seed_read=*provenance->read(node,0);
      grid=std::make_unique<Grid>(op.shape[0],op.shape[2],op.shape[3]);
    }
  }
  // Grid describes publication only. The actual stream advances in descriptor
  // waves (≤256 paired passes, with one of 16 shim BDs reserved for the seed).
  bool prepare_metadata()override{return true;}
  row_declarations::Formats output_format(const row_declarations::Table& table) const {
    using row_declarations::Formats;
    const auto accepted=table.accepted_output({node,0});
    if(row_declarations::intersect(accepted,Formats::Planar)!=Formats::None)
      return Formats::Planar;
    return row_declarations::intersect(accepted,Formats::Raster);
  }
  window_inputs::OutputBuffer raster_output() const {
    return grid->output_plan(grid->conv_groups(operation.shape[1])*R::kGroupOutRows,operation.shape[1]);
  }
  void declare_values(row_declarations::Table& table)const override {
    if(!operation.backward)return;
    if(auto view=output_view(node,0)) {
      const auto format=output_format(table);
      if(format==row_declarations::Formats::Raster) {
        const auto output=raster_output();
        table.declare({node,0},{*view,{node,output.rows,output.blocks,forward_row_values::Identity{}}});
      } else if(format==row_declarations::Formats::Planar) {
        size_t bytes=2;
        for(auto n:operation.shape)bytes*=size_t(n);
        table.declare_canonical({node,0},{*view,bytes});
      }
    }
  }
  const step_graph::Read& raster_read()const {return forward && forward->reverse?target_read:source_read;}
  const step_graph::Read& planar_read()const {return forward && forward->reverse?source_read:target_read;}
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    const auto& read=raster_read();
    if(read.producer)if(auto output=provenance->output(read))
      store.require(row_declarations::Output{*read.producer,*output},consumer);
  }
  RowRecipe snapshot_row_recipe() override {
    return row_recipe(*this,&Exec::source_layout,&Exec::forward,&Exec::row_output);
  }
  void plan_row_handoffs(const row_declarations::Table& table)override {
    if(operation.backward) {
      const auto format=output_format(table);
      if(format==row_declarations::Formats::None)
        throw std::invalid_argument("BF16 MSE gradient cannot publish a shared layout for its consumers");
      if(format==row_declarations::Formats::Raster)row_output=raster_output();
    }
    const auto layout_for=[&](const step_graph::Read& read)->std::optional<window_inputs::RowStorage> {
      if(const auto* declared=row_declarations::primary_rows(table,*provenance,read)) {
        if(row_declarations::same_view(declared->view,read.view))return declared->value.rows;
      } else if(!read.producer) {
        if(const auto* input=chain_match::tensor_arg(*order.at(node),read.argument.index))
          if(auto ready=capture_row_storage(input->storage().unsafeGetStorageImpl()))
            if(row_declarations::same_view(ready->view,read.view))return describe_row_storage(ready->rows);
      }
      return std::nullopt;
    };
    const auto left=layout_for(source_read),right=layout_for(target_read);
    if(bool(left)==bool(right))
      throw std::invalid_argument(left?"BF16 MSE does not support two raster operands":"BF16 MSE requires one published raster operand");
    const bool reverse=!left;
    source_layout=reverse?right:left;
    try { forward.emplace(operation.shape,*source_layout,row_output?&row_output->rows:nullptr,reverse,operation.backward && !row_output); }
    catch(const std::overflow_error& ex) { throw std::invalid_argument(ex.what()); }
    program_stages.emplace_back(program_stream::catalogue().select_handler("float_reduce",forward->blocked()?(operation.backward?"blocked_map":"blocked"):
        forward->word_planar()?"edge":operation.backward?"bf16_map":"bf16").needs);
  }
  Input bind_input(const step_graph::Read& read,bool literal) {
    const auto* tensor=chain_match::tensor_arg(*order.at(node),read.argument.index);
    TORCH_CHECK(tensor && tensor_view_matches(*tensor,read.view) && !tensor->is_neg() && !tensor->is_conj(),
        "BF16 MSE input changed");
    auto* allocation=allocation_from_tensor(*tensor);
    TORCH_CHECK(allocation && allocation->bo && tensor->storage_offset()==0 && tensor->is_contiguous() &&
        size_t(tensor->numel())*tensor->element_size()==tensor->storage().nbytes() &&
        tensor->storage().nbytes()<=allocation->bytes && allocation->bytes>=4 &&
        !allocation->pending_value.load(std::memory_order_acquire) && !virtual_value_of(*tensor),
        "BF16 MSE input is not its whole ordinary allocation");
    {std::lock_guard<std::mutex> guard(allocation->pending_mutex);
      TORCH_CHECK(!allocation->pending_host_write,"BF16 MSE input has pending host work");}
    if(read.producer) {
      TORCH_CHECK(order.at(*read.producer)->done,"BF16 MSE producer has not completed");
      if(literal && allocation->coherency==XdnaCoherency::HostDirty) {
        TORCH_CHECK(shim_bo_sync_to_device(allocation->bo)==0,"BF16 MSE literal sync failed: ",shim_last_error());
        allocation->coherency=XdnaCoherency::Clean;
      }
      TORCH_CHECK(allocation->coherency!=XdnaCoherency::HostDirty,"BF16 MSE internal input is host dirty");
    } else {
      TORCH_CHECK(!read.view.pending,"BF16 MSE boundary input became pending");ensure_device_current(*tensor);
    }
    return {*tensor,allocation_stamp(*allocation)};
  }
  bool sources_ready() const override {
    if(producer_fell_back(source_read) || producer_fell_back(target_read) ||
        (seed_read && producer_fell_back(*seed_read) && operation.literal_gradient_producer!=seed_read->producer))
      return skip("BF16 MSE source producer fell back");
    return true;
  }
  bool prepare_data() {
    TORCH_CHECK(forward && source_layout,"BF16 MSE lost its declared row source");
    const auto& read=raster_read();
    const auto* tensor=chain_match::tensor_arg(*order.at(node),read.argument.index);
    TORCH_CHECK(tensor && tensor_view_matches(*tensor,read.view) && !tensor->is_neg() && !tensor->is_conj() &&
        tensor->storage().nbytes()==size_t(tensor->numel())*2,"BF16 MSE source view changed");
    if(read.producer && saved_sources)if(auto index=provenance->output(read))
      if(const auto* saved=saved_sources->find(row_declarations::Output{*read.producer,*index}))
        if(const auto* rows=std::get_if<PublishedRowSource>(saved))source=*rows;
    if(!source)source=capture_row_storage(tensor->storage().unsafeGetStorageImpl());
    const auto actual=source?describe_row_storage(source->rows):std::nullopt;
    TORCH_CHECK(actual && row_copy::same(*actual,*source_layout) && row_declarations::same_view(source->view,read.view) &&
        published_rows_current(*tensor,*source),"BF16 MSE completed row source changed");
    target_input=bind_input(planar_read(),false);
    if(seed_read)seed_input=bind_input(*seed_read,operation.literal_gradient_producer==seed_read->producer && seed_read->producer.has_value());
    if(row_output) {
      row_result=tiled_pool_exec::Exec::zeros(row_output->rows.bytes);
    } else {
      const auto& meta=order.at(node)->out_meta.at(0);
      scalar_output=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),at::kBFloat16);
      prepare_npu_output(scalar_output);
    }
    return true;
  }
  void lower() {
    auto& cat=program_stream::catalogue();
    stream.push_back({"float_reduce",cat.submission_key("float_reduce",forward->key()),forward->args()});
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind() {
    auto* output=row_output?row_result->bo:allocation_from_tensor(scalar_output)->bo;
    auto* target=allocation_from_tensor(target_input->tensor);
    const auto bytes=target_input->tensor.storage().nbytes();
    TORCH_CHECK(target && target->bytes>=((bytes+3)&~size_t(3)),"BF16 MSE target lacks its word-aligned envelope");
    targets.push_back({{0,{{source->rows.npu->bo,forward->base}}},{1,{{target->bo,0}}},
                       {2,{{output,forward->output_base}}}});
    if(seed_input)targets.back()[3]={{allocation_from_tensor(seed_input->tensor)->bo,0}};
    else if(!forward->blocked()) {
      worker_partials=acquire_npu_out(loss_reduce_stream::partials_bytes);
      targets.back()[3]={{worker_partials->bo,0}};
    }
    return true;
  }
  void results() {
    const auto* tensor=chain_match::tensor_arg(*order.at(node),raster_read().argument.index);
    TORCH_CHECK(tensor && published_rows_current(*tensor,*source),"BF16 MSE row source changed during computation");
    for(const auto* input:{&target_input,&seed_input})if(*input)
      TORCH_CHECK(allocation_matches(std::optional<allocation_version::Stamp>{(*input)->version},
          *allocation_from_tensor((*input)->tensor)),"BF16 MSE input changed during computation");
    std::vector<at::Tensor> values;
    if(row_output) {
      auto value=grid->rows_tensor(row_result,operation.shape[1],0,true,false);
      virtual_value_of(value)->rows->zero_channels=true;values.push_back(std::move(value));
    } else {mark_device_dirty(scalar_output);values.push_back(std::move(scalar_output));}
    finish_node(*order.at(node),std::move(values));
  }
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"BF16 MSE ran outside its original event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const bf16_mse_plan::Operation& op,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,op,order,std::move(flow));
}
} // namespace bf16_mse_exec
