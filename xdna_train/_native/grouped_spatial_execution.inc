// Existing BF16 raster, compact gradients and flat P fields; group
// boundaries are DMA view metadata, not tensor-valued repacks.
namespace grouped_spatial_exec {
using namespace chain_exec;
using grouped_spatial::Pass;
const ExecutorContract contract{"grouped spatial","npu_grouped_spatial.metadata","npu_grouped_spatial.prepare",
                                "npu_grouped_spatial",[]{return true;}};
struct Exec final : ExecBase {
  struct Raster {
    size_t operand;
    int64_t height,width;
    step_graph::Read read;
    std::optional<window_inputs::RowStorage> layout;
    std::optional<row_declarations::Reference> reference;
    std::optional<PublishedRowSource> source;
    size_t offset=0;
  };
  size_t node;
  grouped_spatial::Geometry spatial;
  Pass pass;
  std::unordered_map<size_t,LazyResult>& lazy;
  std::vector<Raster> inputs;
  Grid grid;
  std::optional<window_inputs::OutputBuffer> output;
  std::shared_ptr<Conv3x3wPacked> result;
  at::Tensor gradient;
  std::shared_ptr<const adam_engine::FlatParameterValue> field;
  std::optional<allocation_version::Stamp> weight_version;
  ShimBo* weights=nullptr;
  uint64_t weights_offset=0;

  Exec(size_t event,grouped_spatial::Geometry shape,Pass pass,
       const std::vector<std::shared_ptr<DeferredNode>>& nodes,std::shared_ptr<const step_graph::Dataflow> flow,
       std::unordered_map<size_t,LazyResult>& lazy)
      : ExecBase(nodes,1,grouped_spatial_exec::contract,std::move(flow)),node(event),spatial(shape),pass(pass),lazy(lazy),
        grid(1,dx()?shape.height:shape.out_height(),dx()?shape.width:shape.out_width()) {
    const auto visit=[&](size_t operand,int64_t height,int64_t width){
      inputs.push_back({operand,height,width,*provenance->read(node,operand)});
    };
    if(dw()) {
      visit(1,shape.height,shape.width);
      visit(0,shape.out_height(),shape.out_width());
    } else {
      visit(0,dx()?shape.out_height():shape.height,dx()?shape.out_width():shape.width);
      output=grid.output_plan(grid.m_total,spatial.channels);
      // The write covers the complete physical rectangle from its first halo
      // row; keep Grid's logical origin but do not clear that prefix on host.
      output->written-=output->lead;
      output->lead=0;
    }
  }
  bool dx()const{return pass==Pass::InputGradient;}
  bool dw()const{return pass==Pass::WeightGradient;}
  size_t weight_arg()const{return dx()?2:1;}
  const at::Tensor* tensor(size_t arg) const {return chain_match::tensor_arg(*order.at(node),arg);}
  bool prepare_metadata()override{return true;}
  void declare_values(row_declarations::Table& table) const override {
    if(output)if(auto view=output_view(node,0))
      table.declare({node,0},{*view,{node,output->rows,output->blocks,forward_row_values::Identity{}}});
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    for(const auto& input:inputs)if(input.reference)store.require(*input.reference,consumer);
  }
  RowRecipe snapshot_row_recipe()override{return row_recipe(*this,&Exec::inputs);}
  void plan_row_handoffs(const row_declarations::Table& table)override {
    for(auto& input:inputs) {
      const auto& read=input.read;
      if(const auto writer=row_declarations::whole_raster(table,*provenance,read)) {
        input.layout=writer->declaration->value.rows;
        input.reference=writer->source;
      } else if(!read.producer) {
        if(const auto* t=tensor(input.operand))if(auto live=capture_row_storage(t->storage().unsafeGetStorageImpl()))
          if(row_declarations::same_view(live->view,read.view))input.layout=describe_row_storage(live->rows);
      }
      if(input.layout && !grouped_spatial::raster_offset(*input.layout,input.height,input.width,spatial.channels))
        input.layout.reset();
      if(!input.layout)return;
    }
    program_stages.emplace_back(program_stream::catalogue().select(spatial.family(pass),std::nullopt).needs);
  }
  bool sources_ready()const override {
    for(const auto& input:inputs)
      if(!input.layout || producer_fell_back(input.read))return skip("grouped convolution needs guarded resident raster operands");
    return true;
  }
  bool current(const Raster& input)const {
    const auto* t=tensor(input.operand);
    return t && !t->is_neg() && !t->is_conj() && tensor_view_matches(*t,input.read.view) && input.source &&
      row_declarations::same_view(input.source->view,input.read.view) && published_rows_current(*t,*input.source);
  }
  bool prepare_data() {
    for(auto& input:inputs) {
      const auto* t=tensor(input.operand);
      if(!t || order.at(node)->done)return false;
      input.source=saved_raster(saved_sources,input.reference);
      if(!input.source)input.source=capture_row_storage(t->storage().unsafeGetStorageImpl());
      const auto layout=input.source?describe_row_storage(input.source->rows):std::nullopt;
      TORCH_CHECK(layout && row_copy::same(*layout,*input.layout) && current(input),
                  "grouped convolution: raster operand changed");
      const auto offset=grouped_spatial::raster_offset(*layout,input.height,input.width,spatial.channels);
      TORCH_CHECK(offset,"grouped convolution: raster DMA exceeds current BO");
      input.offset=*offset;
      flush_for_npu_read(*input.source->rows.npu,"grouped spatial source");
    }
    if(dw()) {
      const auto shape=spatial.weight();
      gradient=xdna_empty_like_shape({c10::SymInt(shape[0]),c10::SymInt(shape[1]),c10::SymInt(shape[2]),c10::SymInt(shape[3])},at::kBFloat16);
      prepare_npu_output(gradient);
      return true;
    }
    const auto* w=tensor(weight_arg());
    const auto* declared=provenance->read(node,weight_arg());
    TORCH_CHECK(w && declared && tensor_view_matches(*w,declared->view) && w->is_contiguous() && !w->storage_offset() &&
                !w->is_neg() && !w->is_conj(),"grouped convolution: invalid weight view");
    auto* a=allocation_from_tensor(*w);
    field=adam_engine::flat_parameter_input(*w);
    if(field) {
      TORCH_CHECK(field->values==w->numel() && allocation_matches(field->stamp,*a),
                  "grouped convolution: optimizer weight version changed");
      weights=field->state->bo;
      weights_offset=uint64_t(field->first)*adam_layout::kInObj*2;
      weight_version=field->stamp;
    } else {
      TORCH_CHECK(a->bo && !a->pending_value.load() && !virtual_value_of(*w) && !has_unresolved_host_value(*a) &&
                  uint64_t(w->numel())<=a->bytes/2,"grouped convolution: no canonical BF16 weights");
      ensure_device_current(*w);
      weights=a->bo;
      weight_version=allocation_stamp(*a);
    }
    result=grid.out(*output);
    return true;
  }
  void lower() {
    const auto name=spatial.family(pass);
    const std::array<int64_t,7> values{spatial.height,spatial.width,spatial.channels,spatial.stride,dx(),
                                    inputs[0].layout->row_stride,dw()?inputs[1].layout->row_stride:output->rows.row_stride};
    const std::array<const char*,7> flags{"height","width","channels","stride","reverse","x-stride","y-stride"};
    std::string args,key;
    for(size_t i=0;i<values.size();++i) {
      const auto v=std::to_string(values[i]);
      args+=" --"+std::string(flags[i])+" "+v;key+=(key.empty()?"":"_")+v;
    }
    const std::string flat=field?"1":"0";
    stream.push_back({name,program_stream::catalogue().submission_key(name,key+"_"+flat),args+" --flat "+flat});
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind(){
    const auto& x=inputs[0];
    const auto other=dw()?Target{inputs[1].source->rows.npu->bo,inputs[1].offset}:Target{weights,weights_offset};
    targets.push_back({{0,{{x.source->rows.npu->bo,x.offset}}},{1,{other}},
                       {2,{{dw()?allocation_from_tensor(gradient)->bo:result->bo,0}}}});
    return true;
  }
  void results(){
    for(const auto& input:inputs)TORCH_CHECK(current(input),"grouped convolution: input changed during submission");
    auto& op=*order.at(node);
    if(dw()) {
      mark_device_dirty(gradient);
      if(auto storage=op.outputs[1].lock()) adopt_result(storage,op.out_meta[1],std::move(gradient),op.op);
      const auto mask=op.inputs[9].toBoolList();
      op.inputs[9]=c10::IValue(c10::List<bool>({mask.get(0),false,mask.get(2)}));
      if(!mask.get(0) && !mask.get(2))lazy[node]=LazyResult::DwOnly;
      return;
    }
    TORCH_CHECK(allocation_matches(weight_version,*allocation_from_tensor(*tensor(weight_arg()))),
                "grouped convolution: weights changed during submission");
    result->host_readback_pending=true;
    auto rows=grid.rows_tensor(result,spatial.channels,output->rows.row_stride,true,false);
    auto& meta=*virtual_value_of(rows)->rows;
    meta.block_stride=output->rows.block_stride;
    if(dx()) {
      if(auto storage=op.outputs[0].lock())adopt_result(storage,op.out_meta[0],std::move(rows),op.op);
      const auto mask=op.inputs[9].toBoolList();
      op.inputs[9]=c10::IValue(c10::List<bool>({false,mask.get(1),mask.get(2)}));
      lazy[node]=LazyResult::DwOnly;
    } else {
      std::vector<at::Tensor> values;
      values.push_back(std::move(rows));
      finish_node(op,std::move(values));
    }
  }
  bool run()override{return execution_pipeline::run(*this);}
};
inline std::unique_ptr<ExecBase> prepare(size_t node,grouped_spatial::Geometry g,Pass pass,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow,
    std::unordered_map<size_t,LazyResult>& lazy) {
  return chain_exec::prepare<Exec>(contract,node,g,pass,order,std::move(flow),std::ref(lazy));
}
} // namespace grouped_spatial_exec
