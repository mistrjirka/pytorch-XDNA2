// The source is the producer's versioned padded raster, not an im2col
// projection. The only other data read by this stage is its current B view.
namespace spatial_window_exec {
using namespace chain_exec;
const ExecutorContract contract{"spatial window","npu_spatial_window.metadata","npu_spatial_window.prepare",
                                "npu_spatial_window",[]{return true;}};
struct Exec final : ExecBase {
  size_t node;
  step_graph::Read read;
  spatial_window::Geometry geometry;
  std::unordered_map<size_t,LazyResult>* backward_results;
  Grid grid;
  int64_t cin,cout;
  window_inputs::OutputBuffer output;
  std::optional<window_inputs::RowStorage> source_layout;
  std::optional<spatial_window::Plan> recipe;
  std::optional<PublishedRowSource> source;
  std::optional<size_t> source_offset;
  std::shared_ptr<Conv3x3wPacked> result, coefficients, bias_coefficients;
  std::optional<step_graph::Read> bias_read;
  std::optional<allocation_version::Stamp> bias_version;
  at::Tensor bias_matrix;
  std::optional<row_copy::Plan> bias_copy;

  Exec(size_t event, spatial_window::Geometry shape,
       const std::vector<std::shared_ptr<DeferredNode>>& nodes,
       std::shared_ptr<const step_graph::Dataflow> flow,std::unordered_map<size_t,LazyResult>* backwards)
      : ExecBase(nodes,1,spatial_window_exec::contract,std::move(flow)),node(event),
        read(*provenance->read(event,0)),geometry(shape),backward_results(backwards),
        grid(geometry.batch,conv_input_geometry::output_axis(geometry.in_height,geometry.kernel,geometry.stride,geometry.padding),
             conv_input_geometry::output_axis(geometry.in_width,geometry.kernel,geometry.stride,geometry.padding)),
        cin(read.view.sizes.at(1)),cout(output_view(node,0)->sizes.at(1)),
        output(grid.output_plan(R::ceil_div(grid.m_total,spatial_window::kGroupRows)*spatial_window::kGroupRows,128)) {
    // The device writes the entire padded prefix, including the leading
    // gutter. Guard bytes after the last complete group stay zero.
    output.written-=output.lead;
    output.lead=0;
  }
  bool reverse() const { return backward_results!=nullptr; }
  bool biased() const { return bool(bias_read); }
  int64_t taps() const { return geometry.kernel*geometry.kernel; }
  std::string family() const { return biased()?"spatial_window_bias":"spatial_window"; }
  bool prepare_metadata() override {
    if(reverse())parameter_layouts[0].push_back(parameter_layout::request(*provenance,{int(node),2},
                                                   parameter_layout::Dx{9,0,parameter_matrix::Original{}}));
    else {
      parameter_layouts[0].push_back(parameter_layout::forward(*provenance,{int(node),1},false,false,false));
      if(const auto* read=provenance->read(node,2); read && chain_match::tensor_arg(*order.at(node),2)) {
        bias_read=*read;
        // The small bias object is written after the actual weight taps in
        // the existing F spare, not into any tap or parameter state field.
        bias_copy.emplace(row_copy::Plan{2*kObj,size_t(taps()+2)*kObj,{}});
        bias_copy->add(kObj,(taps()+1)*kObj,kObj,1,kObj,kObj);
      }
    }
    return true;
  }
  step_schedule::Kernels declared_kernels() const override {
    auto fields=parameter_field_kernels();
    if(biased())fields.emplace_back(program_stream::catalogue().select("parameter_pack",std::nullopt).needs);
    fields.insert(fields.end(),program_stages.begin(),program_stages.end());
    return fields;
  }
  void declare_values(row_declarations::Table& table) const override {
    if(auto view=output_view(node,0))
      table.declare({node,0},{*view,{node,output.rows,output.blocks,forward_row_values::Identity{}}});
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t) const override {
    if(read.producer) if(auto index=provenance->output(read))
      store.require(row_declarations::Output{*read.producer,*index},consumer);
  }
  RowRecipe snapshot_row_recipe() override { return row_recipe(*this,&Exec::source_layout,&Exec::recipe); }
  void plan_row_handoffs(const row_declarations::Table& table) override {
    if(const auto* declared=row_declarations::primary_rows(table,*provenance,read)) {
      if(row_declarations::same_view(declared->view,read.view) &&
         std::holds_alternative<forward_row_values::Identity>(declared->value.transform))
        source_layout=declared->value.rows;
    } else if(!read.producer) {
      if(const auto* t=chain_match::tensor_arg(*order.at(node),0))
        if(auto rows=capture_row_storage(t->storage().unsafeGetStorageImpl()))
          if(row_declarations::same_view(rows->view,read.view)) source_layout=describe_row_storage(rows->rows);
    }
    if(!source_layout || source_layout->row_stride<=0) return;
    const auto& layout=*source_layout;
    const auto rows=layout.bytes/sizeof(uint16_t)/size_t(layout.row_stride);
    recipe=spatial_window::make(geometry,layout.row_stride,int64_t(rows));
    if(!recipe || !recipe->bind(layout,cin)) {recipe.reset();return;}
    const auto& catalogue=program_stream::catalogue();
    if(biased())program_stages.emplace_back(catalogue.select("copy",std::nullopt).needs);
    program_stages.emplace_back(catalogue.select(family(),std::nullopt).needs);
  }
  bool sources_ready() const override {
    return (recipe && !producer_fell_back(read)) || skip("direct spatial source lacks a guarded resident raster");
  }
  bool current_source() const {
    const auto* t=chain_match::tensor_arg(*order.at(node),0);
    return t && !t->is_neg() && !t->is_conj() && tensor_view_matches(*t,read.view) &&
           source && row_declarations::same_view(source->view,read.view) && published_rows_current(*t,*source);
  }
  bool prepare_data() {
    const auto* t=chain_match::tensor_arg(*order.at(node),0);
    if(!recipe || !t || order.at(node)->done)return false;
    if(read.producer && saved_sources)if(auto index=provenance->output(read))
      if(const auto* saved=saved_sources->find(row_declarations::Output{*read.producer,*index}))
        if(const auto* rows=std::get_if<PublishedRowSource>(saved))source=*rows;
    if(!source)source=capture_row_storage(t->storage().unsafeGetStorageImpl());
    const auto actual=source?describe_row_storage(source->rows):std::nullopt;
    // The spatial map masks every halo lane before loading it. Only a
    // partial input-channel block needs a producer zero-channel guarantee.
    TORCH_CHECK(actual && row_copy::same(*actual,*source_layout) && current_source() &&
                (cin%32==0 || source->rows.zero_channels),
                "spatial convolution: input raster changed or lacks a channel guard");
    source_offset=recipe->bind(*actual,cin);
    TORCH_CHECK(source_offset,"spatial convolution: input waveform exceeds the current raster BO");
    flush_for_npu_read(*source->rows.npu,"spatial window source");
    result=grid.out(output);
    return true;
  }
  void lower() {
    const auto& catalogue=program_stream::catalogue();
    if(biased())stream.push_back({"copy",catalogue.submission_key("copy",bias_copy->copy_key()),bias_copy->copy_args()});
    const auto name=family();
    stream.push_back({name,catalogue.submission_key(name,recipe->key(cin,cout)),recipe->args(cin,cout)});
  }
  bool load_programs(){return load_selected_stream(biased()?1:0);}
  bool run_prerequisites(){
    if(!biased())return true;
    const auto* t=chain_match::tensor_arg(*order.at(node),2);
    TORCH_CHECK(t && !t->is_neg() && !t->is_conj() && tensor_view_matches(*t,bias_read->view),
                "spatial convolution: bias view changed");
    auto* storage=t->storage().unsafeGetStorageImpl();
    auto* allocation=xdna_allocation_of(storage);
    TORCH_CHECK(allocation,"spatial convolution: bias has no completed device allocation");
    bias_version=allocation_stamp(*allocation);
    const auto& version=t->unsafeGetTensorImpl()->version_counter();
    bias_matrix=tensor_on_storage(c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(storage),
                                  {cout,1,1,1},{1,1,1,1},0,at::kBFloat16,
                                  version.enabled()?version.current_version():0);
    // The existing Cin1 canonical coefficient pack reads exactly these
    // BF16 values. This metadata view does not copy or widen the vector.
    adam_engine::prepare_completed_parameter_field(bias_matrix,parameter_layout::Forward{0},
                                                   selected_kernels.at(parameter_field_requests.size()));
    return true;
  }
  bool host_objects(){
    const auto* w=chain_match::tensor_arg(*order.at(node),reverse()?2:1);
    const auto bytes=(taps()+int(!reverse())+int(biased()))*kObj;
    TORCH_CHECK(w,"spatial convolution: missing canonical weight");
    coefficients=npu_adam_b(*w,reverse(),0,bytes,reverse()?9:10);
    TORCH_CHECK(coefficients,"spatial convolution: declared current F/D object is missing");
    if(biased()) {
      bias_coefficients=npu_adam_b(bias_matrix,false,0,2*kObj,10);
      TORCH_CHECK(bias_coefficients && allocation_matches(bias_version,*allocation_from_tensor(bias_matrix)),
                  "spatial convolution: declared bias coefficient is not current");
    }
    scratch=acquire_npu_out(kScratchBytes);
    return true;
  }
  bool bind(){
    if(biased())targets.push_back({{0,{{bias_coefficients->bo,0}}},{2,{{coefficients->bo,0}}}});
    targets.push_back({{0,{{source->rows.npu->bo,*source_offset}}},{1,{{coefficients->bo,reverse()?0:kObj}}},
                       {2,{{result->bo,0}}}});
    return true;
  }
  void results(){
    TORCH_CHECK(current_source(),"spatial convolution: input raster renamed or written during submission");
    // Do not pay a D2H for an NPU reader of this version. Observation of
    // the mapped BO invalidates host lines on demand.
    result->host_readback_pending=true;
    if(biased())TORCH_CHECK(allocation_matches(bias_version,*allocation_from_tensor(bias_matrix)),
                           "spatial convolution: bias changed during submission");
    auto y=grid.rows_tensor(result,cout,128,!biased(),false);
    auto& rows=*virtual_value_of(y)->rows;
    rows.zero_channels=true;
    rows.block_stride=output.rows.block_stride;
    auto& op=*order.at(node);
    if(reverse()) {
      if(auto storage=op.outputs[0].lock()) adopt_result(storage,op.out_meta[0],std::move(y),op.op);
      (*backward_results)[node]=LazyResult::DwOnly;
    } else {
      std::vector<at::Tensor> outputs;
      outputs.push_back(std::move(y));
      finish_node(op,std::move(outputs));
    }
  }
  bool run()override{return execution_pipeline::run(*this);}
};
inline std::unique_ptr<ExecBase> prepare(size_t node,spatial_window::Geometry shape,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow,
    std::unordered_map<size_t,LazyResult>* backwards=nullptr) {
  return chain_exec::prepare<Exec>(contract,node,shape,order,std::move(flow),backwards);
}
} // namespace spatial_window_exec
