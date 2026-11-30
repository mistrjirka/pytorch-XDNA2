namespace threshold_backward_rows_exec {
using namespace chain_exec;
const ExecutorContract contract{"BF16 threshold backward","npu_threshold_rows.metadata",
    "npu_threshold_rows.prepare","npu_threshold_rows",[]{return true;}};

struct Exec final : ExecBase {
  size_t node;
  std::array<step_graph::Read,2> reads;
  int64_t channels;
  Grid grid;
  std::optional<window_inputs::OutputBuffer> output;
  std::optional<threshold_backward_rows::Stream> recipe;
  std::array<std::optional<PublishedRowSource>,2> source;
  std::array<at::Tensor,2> row_owners;
  std::array<std::optional<allocation_version::Stamp>,2> logical_versions;
  std::array<threshold_backward_rows::Plane,2> planes{};
  std::shared_ptr<Conv3x3wPacked> result;

  Exec(size_t event,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(order,1,threshold_backward_rows_exec::contract,std::move(flow)),node(event),
       reads{*provenance->read(node,0),*provenance->read(node,1)},channels(reads[0].view.sizes[1]),
       grid(reads[0].view.sizes[0],reads[0].view.sizes[2],reads[0].view.sizes[3]) {}

  bool prepare_metadata() override {
    const auto view=output_view(node,0);
    if (!view || view->sizes!=reads[0].view.sizes || view->dtype!="BFloat16" || !step_graph::contiguous(*view)) return false;
    auto frames=threshold_backward_rows::plane_frames(grid.m_total,Grid::bw(channels));
    if (!frames || grid.groups>R::kMaxGroups) return false;
    grid.read_rows=std::max(grid.read_rows,threshold_backward_rows::direct_extent(grid.groups,grid.wp));
    const size_t block_bytes=grid.dbytes(channels),blocks=Grid::blocks(channels);
    output=window_inputs::output_buffer(grid.row_storage(channels,block_bytes*blocks),blocks,block_bytes,
        0,*frames*threshold_backward_rows::frame_bytes);
    if (!output || !threshold_backward_rows::plane(output->rows,grid.wp,grid.m_total,
          Grid::bw(channels),blocks,*frames)) return false;
    recipe=threshold_backward_rows::Stream{*frames,blocks,{0,0,block_bytes}};
    program_stages.emplace_back(program_stream::catalogue().select_handler("float_loss","threshold").needs);
    return true;
  }

  void declare_values(row_declarations::Table& table) const override {
    if (const auto view=output_view(node,0))
      table.declare({node,0},{*view,{node,output->rows,output->blocks,forward_row_values::Identity{}}});
  }

  at::Tensor owner(size_t i,const at::Tensor& tensor) const {
    if (i != 1) return tensor;
    auto source = threshold_relu_mask_source(tensor.storage().unsafeGetStorageImpl(),tensor.sizes(),tensor.strides(),
                                            tensor.storage_offset());
    // An original ReLU may already have published real result rows. Both
    // sources are valid for the mask; a pending affine is neither one.
    if (source.defined() || reads[i].view.ready_relu_mask) return source;
    return tensor;
  }

  bool prepare_data() {
    for (size_t i=0;i<reads.size();++i) {
      const auto& read=reads[i];
      const auto* tensor=chain_match::tensor_arg(*order.at(node),read.argument.index);
      if (!tensor || !tensor_view_matches(*tensor,read.view) || tensor->is_neg() || tensor->is_conj() ||
          tensor->storage().nbytes()!=size_t(tensor->numel())*2 || (read.producer && !order.at(*read.producer)->done))
        return skip("threshold read is not the original completed whole tensor");
      // In particular, a clone has independent storage. Bind those completed
      // rows at this event, never the later version of the cloned destination.
      auto* logical=xdna_allocation_of(tensor->storage().unsafeGetStorageImpl());
      if (!logical) return skip("threshold read has no completed allocation");
      logical_versions[i]=allocation_stamp(*logical);
      row_owners[i]=owner(i,*tensor);
      if (!row_owners[i].defined()) return skip("threshold ReLU mask lost its source version");
      source[i]=capture_row_storage(row_owners[i].storage().unsafeGetStorageImpl());
      if (!source[i] || !published_rows_current(row_owners[i],*source[i])) return skip("threshold read is not resident");
      if (i==0 && reads[0].producer) {
        const auto& name=order.at(*reads[0].producer)->op.schema().name();
        if ((name=="xdna::_broadcast_pixels" || name=="aten::max_pool2d_with_indices_backward" ||
             name=="xdna::_dense_linear") &&
            (!source[i]->rows.zero_padding ||
             (channels%Grid::bw(channels)!=0 && !source[i]->rows.zero_channels)))
          return skip("threshold producer did not publish zero-padded dY");
      }
      const auto layout=describe_row_storage(source[i]->rows);
      if (!threshold_backward_rows::same_image(read.view,source[i]->view) || !layout)
        return skip("threshold read has a different resident view");
      const auto raster=threshold_backward_rows::plane(*layout,grid.wp,grid.m_total,Grid::bw(channels),
          recipe->planes,recipe->frames);
      if (!raster) return skip("threshold read does not match the padded raster");
      planes[i]=*raster;
      recipe->strides[i]=raster->stride;
      flush_for_npu_read(*source[i]->rows.npu,"BF16 threshold backward");
    }
    // The worker writes the prefix of each plane. Clear the unread tail with
    // the same output storage contract as other window consumers expect.
    result=grid.out(*output);
    return true;
  }
  void lower() {
    auto& catalogue=program_stream::catalogue();
    stream.push_back({"float_loss",catalogue.submission_key("float_loss",recipe->key()),recipe->args()});
  }
  bool load_programs() {return load_selected_stream(0);}
  bool run_prerequisites() {return true;}
  bool host_objects() {scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind() {
    targets.push_back({{0,{{source[0]->rows.npu->bo,planes[0].offset}}},
                       {1,{{source[1]->rows.npu->bo,planes[1].offset}}},{2,{{result->bo,0}}}});
    return true;
  }
  void results() {
    for (size_t i=0;i<reads.size();++i) {
      const auto* tensor=chain_match::tensor_arg(*order.at(node),reads[i].argument.index);
      auto* logical=tensor ? xdna_allocation_of(tensor->storage().unsafeGetStorageImpl()) : nullptr;
      const auto current=logical ? owner(i,*tensor) : at::Tensor{};
      TORCH_CHECK(logical && allocation_matches(logical_versions[i],*logical) && current.defined() &&
                  current.is_alias_of(row_owners[i]) && published_rows_current(current,*source[i]),
                  "BF16 threshold read changed during dispatch");
    }
    auto rows=grid.rows_tensor(result,channels,0,source[0]->rows.zero_padding);
    virtual_value_of(rows)->rows->zero_channels=source[0]->rows.zero_channels;
    std::vector<at::Tensor> values;
    values.emplace_back(std::move(rows));
    finish_node(*order.at(node),std::move(values));
  }
  bool run() override {
    TORCH_CHECK(read_event && *read_event==node,"BF16 threshold must run at its original graph event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const std::vector<std::shared_ptr<DeferredNode>>& order,
    std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,order,std::move(flow));
}
} // namespace threshold_backward_rows_exec
