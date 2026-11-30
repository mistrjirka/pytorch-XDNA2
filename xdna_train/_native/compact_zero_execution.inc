namespace compact_zero_exec {
using namespace chain_exec;
const ExecutorContract contract{"compact DMA zero","npu_compact_zero.metadata","npu_compact_zero.prepare","npu_compact_zero",[]{return true;}};
struct Exec final:ExecBase {
  size_t node,bytes;
  at::Tensor target;
  Exec(size_t event,size_t logical_bytes,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
    :ExecBase(order,1,compact_zero_exec::contract,std::move(flow)),node(event),bytes(logical_bytes) {}
  size_t dma_bytes()const {return (bytes+3)&~size_t(3);}
  bool prepare_metadata()override {
    program_stages.emplace_back(program_stream::catalogue().select("halfword_copy",std::nullopt).needs);
    return true;
  }
  void declare_values(row_declarations::Table&) const override {}
  bool prepare_data() {
    const auto* dst=chain_match::tensor_arg(*order.at(node),0);
    const auto& view=provenance->read(node,0)->view;
    if(!dst || !tensor_view_matches(*dst,view) || dst->is_neg() || dst->is_conj() ||
       dst->storage().nbytes()!=bytes || virtual_value_of(*dst))
      return skip("compact zero requires whole ordinary storage");
    auto* allocation=allocation_from_tensor(*dst);
    if(!allocation || !allocation->bo || allocation->bytes<dma_bytes() ||
        allocation->pending_value.load() || has_unresolved_host_value(*allocation))
      return skip("compact zero has no ready whole allocation");
    target=*dst;
    prepare_npu_output(target);
    return true;
  }
  void lower() {
    const auto size=std::to_string(dma_bytes());
    const auto& cat=program_stream::catalogue();
    stream.push_back({"halfword_copy",cat.submission_key("halfword_copy","z_"+size),"--halfword-copy z,"+size});
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind(){targets.push_back({{2,{{allocation_from_tensor(target)->bo,0}}}});return true;}
  void results(){mark_device_dirty(target);finish_node(*order.at(node),{});}
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"compact zero ran outside its original event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,size_t bytes,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,bytes,order,std::move(flow));
}
} // namespace compact_zero_exec
