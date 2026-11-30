// Rank-zero Float/BF16 arithmetic (scalar_fold_plan.h) as an ordinary
// prepared submission at its original event. Operands are whole device
// scalars; no producer value is read on the host. The divisor is a CPU
// constant argument, never device data.
namespace scalar_fold_exec {
using namespace chain_exec;
const ExecutorContract contract{"scalar fold","npu_scalar_fold.metadata","npu_scalar_fold.prepare","npu_scalar_fold",[]{return true;}};
struct Exec final:ExecBase {
  size_t node;
  scalar_fold_plan::Operation operation;
  std::vector<step_graph::Read> reads;
  std::vector<scalar_fold_plan::Stage> stages;
  struct Input {at::Tensor tensor;allocation_version::Stamp version;};
  std::vector<Input> inputs;
  at::Tensor target;
  std::optional<allocation_version::Stamp> target_stamp;
  std::shared_ptr<Conv3x3wPacked> partial;
  struct Frame {std::shared_ptr<Conv3x3wPacked> input,output;};
  std::vector<Frame> frames;
  Exec(size_t event,scalar_fold_plan::Operation op,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
    :ExecBase(order,1,scalar_fold_exec::contract,std::move(flow)),node(event),operation(op) {
    const size_t operands=op.kind==scalar_fold_plan::Kind::Add?2:1;
    for(size_t i=0;i<operands;++i)reads.push_back(*provenance->read(node,i));
  }
  bool fresh_output()const {return order.at(node)->out_meta.at(0).alias_arg<0;}
  // A wrapped number or an integer tensor does not promote the dividend's
  // type, so torch divides in FP32 (BF16 inputs: in FP32 opmath).
  std::optional<uint32_t> divisor()const {
    if(operation.kind==scalar_fold_plan::Kind::Add)return 1;
    if(operation.divisor)return operation.divisor;
    const auto& value=order.at(node)->inputs.at(1);
    if(!value.isTensor())return std::nullopt;
    const auto& t=value.toTensor();
    if(!t.defined() || is_xdna(t) || t.dim()!=0 || t.is_complex() || t.scalar_type()==at::kBool ||
        !(t.unsafeGetTensorImpl()->is_wrapped_number() || at::isIntegralType(t.scalar_type(),false)))return std::nullopt;
    return scalar_fold_plan::exact_divisor(t.item<double>());
  }
  bool prepare_metadata()override {
    const auto value=divisor();
    if(!value)return skip("scalar fold: the divisor is not an exact non-promoting integer");
    // The plan is scalar-only: one add/divide frame, with at most one
    // extra exact BF16 widen. No stage loop scales with a tensor extent.
    try {stages=scalar_fold_plan::make(operation,*value);}
    catch(const std::invalid_argument& error){return skip(error.what());}
    const auto copy=program_stream::catalogue().select("parameter_pack",std::nullopt).needs;
    const auto compute=program_stream::catalogue().select("float_loss",std::nullopt).needs;
    for(const auto& stage:stages) {
      for(size_t i=0;i<stage.reads.size();++i)program_stages.emplace_back(copy);
      program_stages.emplace_back(compute);program_stages.emplace_back(copy);
    }
    return true;
  }
  void declare_values(row_declarations::Table&)const override {}
  Input bind_input(const step_graph::Read& read,bool literal) {
    const auto* tensor=chain_match::tensor_arg(*order.at(node),read.argument.index);
    TORCH_CHECK(tensor && tensor_view_matches(*tensor,read.view) && !tensor->is_neg() && !tensor->is_conj() &&
        tensor->dim()==0,"scalar fold input changed");
    auto* allocation=allocation_from_tensor(*tensor);
    TORCH_CHECK(allocation && allocation->bo && tensor->storage_offset()==0 &&
        tensor->storage().nbytes()==size_t(tensor->element_size()) && allocation->bytes>=4 &&
        !allocation->pending_value.load(std::memory_order_acquire) && !virtual_value_of(*tensor),
        "scalar fold input is not its whole ordinary allocation");
    {std::lock_guard<std::mutex> guard(allocation->pending_mutex);
      TORCH_CHECK(!allocation->pending_host_write,"scalar fold input has pending host work");}
    if(read.producer) {
      TORCH_CHECK(order.at(*read.producer)->done,"scalar fold producer has not completed");
      // Only a catalogue-declared literal fill is uploaded after its event.
      if(literal && allocation->coherency==XdnaCoherency::HostDirty) {
        TORCH_CHECK(shim_bo_sync_to_device(allocation->bo)==0,"scalar fold literal sync failed: ",shim_last_error());
        allocation->coherency=XdnaCoherency::Clean;
      }
      TORCH_CHECK(allocation->coherency!=XdnaCoherency::HostDirty,"scalar fold internal input is host dirty");
    } else {
      TORCH_CHECK(!read.view.pending,"scalar fold boundary input became pending");ensure_device_current(*tensor);
    }
    return {*tensor,allocation_stamp(*allocation)};
  }
  bool sources_ready() const override {
    for(const auto& read:reads)
      if(producer_fell_back(read) && !(operation.literal_producer && read.producer==operation.literal_producer))
        return skip("scalar fold source producer fell back");
    return true;
  }
  bool prepare_data() {
    TORCH_CHECK(!stages.empty(),"scalar fold lost its frames");
    inputs.clear();
    for(const auto& read:reads)
      inputs.push_back(bind_input(read,operation.literal_producer.has_value() && read.producer==operation.literal_producer));
    const auto& meta=order.at(node)->out_meta.at(0);
    if(fresh_output()) {
      target=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),meta.dtype);
    } else {
      torch::jit::Stack args;
      const auto alias=size_t(meta.alias_arg);
      TORCH_CHECK(node_arguments(*order.at(node),args) && alias<args.size() && args.at(alias).isTensor(),"scalar fold target expired");
      target=args.at(alias).toTensor();
      const auto declared=output_view(node,0,alias);
      TORCH_CHECK(declared && tensor_view_matches(target,*declared) && !target.is_neg() && !target.is_conj() &&
          target.dim()==0 && target.storage_offset()==0 && target.storage().nbytes()==size_t(target.element_size()),
          "scalar fold target changed");
    }
    prepare_npu_output(target);
    auto* allocation=allocation_from_tensor(target);
    TORCH_CHECK(allocation && allocation->bo && allocation->bytes>=4,"scalar fold target has no four-byte device word");
    if(!fresh_output())target_stamp=allocation_stamp(*allocation);
    partial=acquire_npu_out(4);
    frames.clear();
    for(const auto& stage:stages) {
      auto in=acquire_npu_out(stage.tasks*fp32_fold::frame),out=acquire_npu_out(stage.tasks*fp32_fold::frame);
      TORCH_CHECK(in->bytes>=stage.controls.size()*sizeof(uint32_t),"scalar fold frame allocation changed");
      std::memcpy(in->ptr,stage.controls.data(),stage.controls.size()*sizeof(uint32_t));sync(in);
      frames.push_back({std::move(in),std::move(out)});
    }
    return true;
  }
  void lower() {
    auto& cat=program_stream::catalogue();
    for(const auto& stage:stages) {
      for(const auto& read:stage.reads)stream.push_back({"parameter_pack",cat.submission_key("parameter_pack",read.plan.key()),read.plan.args()});
      stream.push_back({"float_loss",cat.submission_key("float_loss",stage.key()),stage.args()});
      stream.push_back({"parameter_pack",cat.submission_key("parameter_pack",stage.write.key()),stage.write.args()});
    }
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  ShimBo* buffer(scalar_fold_plan::Buffer kind)const {
    using B=scalar_fold_plan::Buffer;
    if(kind==B::Input0)return allocation_from_tensor(inputs.at(0).tensor)->bo;
    if(kind==B::Input1)return allocation_from_tensor(inputs.at(1).tensor)->bo;
    if(kind==B::Partial)return partial->bo;
    return allocation_from_tensor(target)->bo;
  }
  bool bind() {
    for(size_t i=0;i<stages.size();++i) {
      const auto& stage=stages[i];const auto& f=frames[i];
      for(const auto& read:stage.reads)targets.push_back({{0,{{buffer(read.source),0}}},{2,{{f.input->bo,0}}}});
      targets.push_back({{0,{{f.input->bo,0}}},{2,{{f.output->bo,0}}}});
      targets.push_back({{0,{{f.output->bo,0}}},{2,{{buffer(stage.destination),0}}}});
    }
    return true;
  }
  void results() {
    for(const auto& input:inputs)
      TORCH_CHECK(allocation_matches(std::optional<allocation_version::Stamp>{input.version},*allocation_from_tensor(input.tensor)),
          "scalar fold input changed during computation");
    if(target_stamp)TORCH_CHECK(allocation_matches(target_stamp,*allocation_from_tensor(target)),"scalar fold target changed during computation");
    mark_device_dirty(target);
    g_scalar_folds.fetch_add(1,std::memory_order_relaxed);
    if(fresh_output()) {
      std::vector<at::Tensor> values;values.push_back(std::move(target));
      finish_node(*order.at(node),std::move(values));
    } else finish_node(*order.at(node),{});
  }
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"scalar fold ran outside its original event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const scalar_fold_plan::Operation& op,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,op,order,std::move(flow));
}
} // namespace scalar_fold_exec
