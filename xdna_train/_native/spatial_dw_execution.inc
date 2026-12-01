// Spatial tap pairs consume exact X and dY publications. Their compact
// BF16 result has the original [Co,Ci,Ky,Kx] order, not a phase remap.
namespace spatial_dw_exec {
using namespace chain_exec;
const ExecutorContract contract{"spatial dW","npu_spatial_dw.metadata","npu_spatial_dw.prepare",
                                "npu_spatial_dw",[]{return true;}};
struct Exec final : ExecBase {
  static constexpr std::array<size_t,2> operands{1,0};
  size_t node;
  dw_stream::Shape weight_shape;
  std::array<step_graph::Read,2> reads;
  std::unordered_map<size_t,LazyResult>& lazy;
  std::array<std::optional<window_inputs::RowStorage>,2> layouts;
  std::array<std::optional<PublishedRowSource>,2> sources;
  std::array<size_t,2> offsets{};
  at::Tensor result;

  Exec(size_t event,dw_stream::Shape weight,const std::vector<std::shared_ptr<DeferredNode>>& nodes,
       std::shared_ptr<const step_graph::Dataflow> flow,std::unordered_map<size_t,LazyResult>& lazy)
      : ExecBase(nodes,1,spatial_dw_exec::contract,std::move(flow)),node(event),weight_shape(weight),
        reads{*provenance->read(event,operands[0]),*provenance->read(event,operands[1])},lazy(lazy) {}
  bool prepare_metadata() override{return true;}
  void declare_values(row_declarations::Table&) const override {}
  void require_saved_sources(SavedSources& store,size_t consumer,size_t) const override {
    for(const auto& read:reads)if(read.producer)if(auto index=provenance->output(read))
      store.require(row_declarations::Output{*read.producer,*index},consumer);
  }
  RowRecipe snapshot_row_recipe()override{return row_recipe(*this,&Exec::layouts);}
  void plan_row_handoffs(const row_declarations::Table& table) override {
    for(size_t i=0;i<reads.size();++i) {
      const auto& read=reads[i];
      if(const auto* declared=row_declarations::primary_rows(table,*provenance,read)) {
        if(row_declarations::same_view(declared->view,read.view) &&
           std::holds_alternative<forward_row_values::Identity>(declared->value.transform))layouts[i]=declared->value.rows;
      } else if(!read.producer) {
        if(const auto* t=chain_match::tensor_arg(*order.at(node),operands[i]))
          if(auto rows=capture_row_storage(t->storage().unsafeGetStorageImpl()))
            if(row_declarations::same_view(rows->view,read.view))layouts[i]=describe_row_storage(rows->rows);
      }
      if(!layouts[i] || (layouts[i]->row_stride!=64 && layouts[i]->row_stride!=128))return;
    }
    program_stages.emplace_back(program_stream::catalogue().select("dw_spatial",std::nullopt).needs);
  }
  bool sources_ready()const override {
    for(size_t i=0;i<reads.size();++i)
      if(!layouts[i] || producer_fell_back(reads[i]))return skip("direct spatial dW needs resident X and dY");
    return true;
  }
  bool source_current(size_t i) const {
    const auto* t=chain_match::tensor_arg(*order.at(node),operands[i]);
    return t && !t->is_neg() && !t->is_conj() && tensor_view_matches(*t,reads[i].view) && sources[i] &&
        row_declarations::same_view(sources[i]->view,reads[i].view) && published_rows_current(*t,*sources[i]);
  }
  bool prepare_data() {
    for(size_t i=0;i<reads.size();++i) {
      const auto* t=chain_match::tensor_arg(*order.at(node),operands[i]);
      if(!t || order.at(node)->done)return false;
      const auto& read=reads[i];
      if(read.producer && saved_sources)if(auto idx=provenance->output(read))
        if(const auto* saved=saved_sources->find(row_declarations::Output{*read.producer,*idx}))
          if(const auto* rows=std::get_if<PublishedRowSource>(saved))sources[i]=*rows;
      if(!sources[i])sources[i]=capture_row_storage(t->storage().unsafeGetStorageImpl());
      const auto actual=sources[i]?describe_row_storage(sources[i]->rows):std::nullopt;
      TORCH_CHECK(actual && row_copy::same(*actual,*layouts[i]) && source_current(i),
                  "spatial dW: versioned raster operand changed");
      const auto& s=read.view.sizes;
      const auto count=s.at(0)*(s.at(2)+2)*(s.at(3)+2), pitch=s.at(3)+2;
      const auto offset=window_inputs::read_offset(*actual,{pitch,count,s.at(1),count,0});
      TORCH_CHECK(offset,"spatial dW: direct rectangle exceeds its raster guard");
      offsets[i]=*offset;
      flush_for_npu_read(*sources[i]->rows.npu,"spatial dW input");
    }
    result=xdna_empty_like_shape({c10::SymInt(weight_shape[0]),c10::SymInt(weight_shape[1]),
                                 c10::SymInt(weight_shape[2]),c10::SymInt(weight_shape[3])},at::kBFloat16);
    prepare_npu_output(result);
    return true;
  }
  void lower() {
    const auto& x=reads[0].view.sizes;
    const auto n=[](auto value){return std::to_string(value);};
    const auto b=n(x[0]),h=n(x[2]),w=n(x[3]),k=n(weight_shape[2]);
    const auto xs=n(layouts[0]->row_stride),ds=n(layouts[1]->row_stride);
    const auto family=std::string("dw_spatial");
    stream.push_back({family,program_stream::catalogue().submission_key(family,"b"+b+"_h"+h+"_w"+w+"_k"+k+"_x"+xs+"_d"+ds),
                      "--batch "+b+" --height "+h+" --width "+w+" --kernel "+k+" --x-stride "+xs+" --dy-stride "+ds});
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind(){
    targets.push_back({{0,{{sources[0]->rows.npu->bo,offsets[0]}}},{1,{{sources[1]->rows.npu->bo,offsets[1]}}},
                       {2,{{allocation_from_tensor(result)->bo,0}}}});
    return true;
  }
  void results(){
    TORCH_CHECK(source_current(0) && source_current(1),"spatial dW: source changed during submission");
    mark_device_dirty(result);
    auto& op=*order.at(node);
    if(auto storage=op.outputs[1].lock()) adopt_result(storage,op.out_meta[1],std::move(result),op.op);
    const auto mask=op.inputs[9].toBoolList();
    op.inputs[9]=c10::IValue(c10::List<bool>({mask.get(0),false,mask.get(2)}));
    if(!mask.get(0) && !mask.get(2))lazy[node]=LazyResult::DwOnly;
  }
  bool run()override{return execution_pipeline::run(*this);}
};
inline std::unique_ptr<ExecBase> prepare(size_t node,dw_stream::Shape weight,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow,
    std::unordered_map<size_t,LazyResult>& lazy){
  return chain_exec::prepare<Exec>(contract,node,weight,order,std::move(flow),std::ref(lazy));
}
} // namespace spatial_dw_exec
