namespace max_pool_stripe_exec {
using namespace chain_exec;
const ExecutorContract contract{"max pool stripe","npu_pool_stripe.metadata","npu_pool_stripe.prepare","npu_pool_stripe",[]{return true;}};
// Contiguous single-target ports can use consecutive regions of one BO.
constexpr size_t port_bytes=size_t(1)<<30;
struct IndexOwner final:deferred_jobs::DeviceValue {
  std::shared_ptr<Conv3x3wPacked> rows;
  window_inputs::RowStorage layout;
  std::array<int64_t,15> shape;
  allocation_version::Stamp stamp;
  IndexOwner(std::shared_ptr<Conv3x3wPacked> r,window_inputs::RowStorage l,std::array<int64_t,15> s,
             allocation_version::Stamp v):rows(std::move(r)),layout(l),shape(s),stamp(std::move(v)){}
  bool retain_after_host_read()const noexcept override{return true;}
};
inline std::shared_ptr<const IndexOwner> index_owner(const c10::StorageImpl* storage) {
  auto* a=xdna_allocation_of(storage);
  if(!a)return {};
  std::shared_ptr<DeferredHostJob> job;
  {std::lock_guard<std::mutex> lock(a->pending_mutex);job=a->pending_host_write;}
  if(!job)return {};
  std::lock_guard<std::mutex> lock(job->m);
  const auto owner=std::dynamic_pointer_cast<const IndexOwner>(job->value);
  return owner && !job->err && allocation_matches(owner->stamp,*a) &&
      (job->state==DeferredHostJob::State::Pending || job->state==DeferredHostJob::State::Done) ? owner:nullptr;
}
std::vector<int64_t> index_signature(const c10::StorageImpl* storage) {
  const auto owner=index_owner(storage);
  return owner ? std::vector<int64_t>(owner->shape.begin(),owner->shape.end()) : std::vector<int64_t>{};
}
inline std::shared_ptr<const IndexOwner> index_owner(const at::Tensor& t,const max_pool_plan::Operation& op) {
  const auto owner=is_xdna(t)?index_owner(t.storage().unsafeGetStorageImpl()):nullptr;
  return owner && owner->shape==op.signature() ? owner:nullptr;
}
struct Exec final:ExecBase {
  size_t node;
  max_pool_plan::Operation op;
  step_graph::Read read;
  Grid grid,index_grid;
  window_inputs::RowStorage index_layout;
  std::optional<window_inputs::OutputBuffer> output;
  std::optional<PublishedRowSource> source;
  std::shared_ptr<Conv3x3wPacked> result,indices;
  std::shared_ptr<const IndexOwner> saved_indices;
  at::Tensor input,owner,index_tensor;
  std::optional<allocation_version::Stamp> input_stamp, compact_stamp;
  std::shared_ptr<XdnaAffine> affine;
  std::optional<XdnaAffine::Device> coefficients;
  std::string geometry;

  Exec(size_t event,max_pool_plan::Operation o,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(order,1,max_pool_stripe_exec::contract,std::move(flow)),node(event),op(o),read(*provenance->read(node,0)),
       grid(o.batch,o.backward?o.y.input:o.y.output,o.backward?o.x.input:o.x.output),index_grid(o.batch,o.y.output,o.x.output) {}
  bool prepare_metadata() override {
    if(grid.groups>R::kMaxGroups)return skip("pool output exceeds the raster group limit");
    grid.read_rows=std::max(grid.read_rows,threshold_backward_rows::direct_extent(grid.groups,grid.wp));
    output=grid.output_plan(grid.groups*R::kGroupOutRows,op.channels);
    const auto bytes=index_grid.dbytes(op.channels)*size_t(Grid::blocks(op.channels));
    if(bytes>port_bytes/4 || output->rows.bytes>port_bytes)
      return skip("pool output or indices exceed the 1 GiB contiguous DDR port bound");
    index_layout=index_grid.row_storage(op.channels,bytes);
    program_stages.emplace_back(program_stream::catalogue().select("max_pool_stripe",std::nullopt).needs);
    return true;
  }
  void declare_values(row_declarations::Table& table)const override {
    if(auto view=output_view(node,0))table.declare({node,0},{*view,{node,output->rows,output->blocks,forward_row_values::Identity{}}});
  }
  void declare_input_formats(row_declarations::Table& table)const override {
    table.accept_input(node,read.argument,row_declarations::Formats::Raster);
  }
  bool sources_ready()const override {return !producer_fell_back(read) || skip("pool source producer fell back");}
  bool prepare_data() {
    const auto* t=chain_match::tensor_arg(*order.at(node),0);
    if(!t || !tensor_view_matches(*t,read.view) || t->is_neg() || t->is_conj() ||
       t->storage().nbytes()!=size_t(t->numel())*2 || (read.producer && !order.at(*read.producer)->done))
      return skip("pool source is not the original whole BF16 raster");
    input=*t;
    owner=input;
    source=capture_row_storage(input.storage().unsafeGetStorageImpl());
    if(!source && !op.backward) {
      const auto lazy=virtual_value_of(input);
      const auto* segment=single_segment(lazy.get());
      if(segment && segment->affine && segment->act==XdnaAct::Relu && segment->up==1 &&
          !segment->dx && !segment->dy && segment->source.sizes()==input.sizes() &&
          write_epoch_of(segment->source)==segment->source_epoch) {
        coefficients=segment->affine->device_coefficients();
        if(coefficients) {
          const auto width=coefficients->width;
          TORCH_CHECK((width==64 || width==128) && coefficients->channels==size_t(op.channels) &&
              coefficients->blocks.size()==(coefficients->channels+width-1)/width,
              "invalid tracked BatchNorm coefficient banks for max pool stripe");
          TORCH_CHECK(coefficients->blocks.size()<=4*256,
              "max_pool coefficient banks exceed standing DMA queue capacity");
          static_assert(4*256<=instruction_binding::kRegionsPerPort *
              (1+instruction_binding::kWindowLogicalPortEnd-instruction_binding::kPhysicalPorts));
          affine=segment->affine;
          input_stamp=allocation_stamp(*allocation_from_tensor(input));
          owner=segment->source;
          source=capture_row_storage(owner.storage().unsafeGetStorageImpl());
          TORCH_CHECK(source,"tracked BatchNorm max pool requires a device row owner");
        }
      }
    }
    if(!source && !op.backward) {
      auto relu=threshold_relu_mask_source(input.storage().unsafeGetStorageImpl(),input.sizes(),input.strides(),input.storage_offset());
      if(relu.defined()) {
        input_stamp=allocation_stamp(*allocation_from_tensor(input));
        owner=std::move(relu);
        source=capture_row_storage(owner.storage().unsafeGetStorageImpl());
      }
    }
    std::optional<window_inputs::RowStorage> layout;
    if(source) {
      if(!published_rows_current(owner,*source) || !threshold_backward_rows::same_image(read.view,source->view))
        return skip("pool row publication changed");
      layout=describe_row_storage(source->rows);
      const auto ih=op.backward?op.y.output:op.y.input,iw=op.backward?op.x.output:op.x.input;
      if(!layout || layout->wp!=iw+2 || layout->rows!=op.batch*(ih+2)*(iw+2) || layout->row_stride%8 ||
          source->rows.margin!=iw+3)return skip("pool source is outside the stripe port layout");
      if(layout->bytes>port_bytes)return skip("pool source exceeds the 1 GiB contiguous DDR port bound");
    } else {
      auto* a=allocation_from_tensor(input);
      if(!max_pool_plan::compact_forward(op) || !a || a->pending_value.load() || virtual_value_of(input))
        return skip("pool source needs completed rows or a whole word-aligned compact NCHW allocation");
      std::lock_guard<std::mutex> lock(a->pending_mutex);
      if(a->pending_host_write) return skip("compact pool source still has a deferred host writer");
      if(a->coherency==XdnaCoherency::HostDirty) {
        TORCH_CHECK(shim_bo_sync_to_device(a->bo)==0,"failed to flush the compact pool source");
        a->coherency=XdnaCoherency::Clean;
      }
      compact_stamp=allocation_stamp(*a);
    }
    if(op.backward) {
      const auto* i=chain_match::tensor_arg(*order.at(node),7);
      const auto* recorded=provenance->read(node,7);
      if(!i || !recorded || i->is_neg() || i->is_conj() || !tensor_view_matches(*i,recorded->view) ||
         !(saved_indices=index_owner(*i,op)))return skip("pool backward needs an unmodified stamped stripe index owner (stable scatter not implemented)");
      index_tensor=*i;
      index_layout=saved_indices->layout;
      const auto empty=max_pool_stripe::empty_coverage(op.y,op.x);
      TORCH_CHECK(empty!=max_pool_stripe::EmptyCoverage::OutsidePlane,max_pool_stripe::invalid_backward_index);
      if(empty!=max_pool_stripe::EmptyCoverage::None)return skip("pool backward needs the empty-window sweep");
    }
    // Layout offsets are in physical BF16-lane coordinates; saved indices
    // have the same raster coordinates with i64 elements.
    const auto put=[&](int64_t v){if(!geometry.empty())geometry+='x';geometry+=std::to_string(v);};
    auto fields=op.fields();
    if(compact_stamp)fields.back()=4;
    else if(coefficients)fields.back()=8;
    else if(input_stamp)fields.back()=2;
    for(auto v:fields)put(v);
    const auto physical=[&](const window_inputs::RowStorage& r,int64_t element) {
      put(r.base*element);put(r.wp*r.row_stride*element);put(r.row_stride*element);put(r.block_stride*element);
    };
    if(layout)physical(*layout,2);
    else for(int i=0;i<4;++i)put(0); // compact offsets come from the logical NCHW shape
    physical(index_layout,8);physical(output->rows,2);
    if(coefficients)put(coefficients->width);
    result=tiled_pool_exec::Exec::zeros(output->rows.bytes);
    if(!op.backward)indices=acquire_npu_out(index_layout.bytes*4);
    return true;
  }
  void lower() {
    stream.push_back({"max_pool_stripe",program_stream::catalogue().submission_key("max_pool_stripe",geometry),"--stripe "+geometry});
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  bool bind() {
    if(source)flush_for_npu_read(*source->rows.npu,"max pool stripe");
    const auto bo=source?source->rows.npu->bo:allocation_from_tensor(input)->bo;
    targets.push_back({{0,{{bo,0}}},{1,{{(op.backward?saved_indices->rows:indices)->bo,0}}},{2,{{result->bo,0}}}});
    if(coefficients) {
      using namespace instruction_binding;
      for(size_t i=0;i<coefficients->blocks.size();++i) {
        const auto group=i/kRegionsPerPort;
        targets.back()[group?kPhysicalPorts+group-1:3].push_back({coefficients->blocks[i]->bo,0});
      }
    }
    return true;
  }
  void results() {
    const bool current=compact_stamp ? allocation_matches(compact_stamp,*allocation_from_tensor(input))
                                    : published_rows_current(owner,*source);
    const auto lazy=affine?virtual_value_of(input):nullptr;
    const auto* segment=single_segment(lazy.get());
    const bool transform_current=affine ? segment && segment->affine==affine && segment->source.is_alias_of(owner) &&
                                          write_epoch_of(owner)==segment->source_epoch :
        !input_stamp || threshold_relu_mask_source(input.storage().unsafeGetStorageImpl(),input.sizes(),input.strides(),input.storage_offset()).is_alias_of(owner);
    TORCH_CHECK(current && (!op.backward || index_owner(index_tensor,op)==saved_indices) && transform_current &&
        (!input_stamp || allocation_matches(input_stamp,*allocation_from_tensor(input))),
                "max pool stripe source changed during dispatch");
    auto value=grid.rows_tensor(result,op.channels,0,true);
    virtual_value_of(value)->rows->zero_channels=true;
    std::vector<at::Tensor> values; values.push_back(std::move(value));
    if(!op.backward) {
      auto idx=empty_memory_format({c10::SymInt(op.batch),c10::SymInt(op.channels),c10::SymInt(op.y.output),c10::SymInt(op.x.output)},
          at::kLong,at::Layout::Strided,c10::Device(kXdnaType,0),false,at::MemoryFormat::Contiguous);
      auto host=cpu_alias_unchecked(idx);
      const auto buf=indices;const auto r=index_layout;const auto o=op;
      auto job=pool_index_host_observer([host,buf,r,o]()mutable {
        TORCH_CHECK(shim_bo_sync_from_device(buf->bo)==0,"failed to sync pool stripe indices");
        const auto* in=static_cast<const int64_t*>(buf->ptr);
        auto* out=host.data_ptr<int64_t>();
        for(int64_t b=0;b<o.batch;++b)for(int64_t c=0;c<o.channels;++c)
          for(int64_t y=0;y<o.y.output;++y)for(int64_t x=0;x<o.x.output;++x)
            out[((b*o.channels+c)*o.y.output+y)*o.x.output+x]=in[r.base+(c/r.row_stride)*r.block_stride+c%r.row_stride+
                ((b*(o.y.output+2)+y)*r.wp+x)*r.row_stride];
      });
      set_pending_host_write(idx,job);
      {std::lock_guard<std::mutex> lock(job->m);job->value=std::make_shared<const IndexOwner>(indices,index_layout,
          op.signature(),allocation_stamp(*allocation_from_tensor(idx)));}
      values.push_back(std::move(idx));
    }
    finish_node(*order.at(node),std::move(values));
  }
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"max pool stripe ran outside its original graph event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const max_pool_plan::Operation& op,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,op,order,std::move(flow));
}
} // namespace max_pool_stripe_exec
