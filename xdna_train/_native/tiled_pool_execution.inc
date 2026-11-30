// Wide 2x2/stride2 pooling uses bounded existing pool windows. Transfers
// gather/stitch real row BOs; no source value is ever read by the CPU.
namespace tiled_pool_exec {
using namespace chain_exec;
const ExecutorContract contract{"tiled pool","npu_pool.metadata","npu_pool.prepare","npu_pool",[]{return true;}};
struct IndexOwner final:deferred_jobs::DeviceValue {
  std::shared_ptr<Conv3x3wPacked> rows;
  window_inputs::RowStorage layout;
  std::array<int64_t,4> shape;
  allocation_version::Stamp stamp;
  IndexOwner(std::shared_ptr<Conv3x3wPacked> value,window_inputs::RowStorage physical,
             std::array<int64_t,4> logical,allocation_version::Stamp version)
      :rows(std::move(value)),layout(physical),shape(logical),stamp(std::move(version)){}
  bool retain_after_host_read()const noexcept override{return true;}
};
std::shared_ptr<const IndexOwner> completed_indices(const at::Tensor& tensor) {
  if(!tensor.defined() || !is_xdna(tensor) || tensor.scalar_type()!=at::kLong || tensor.dim()!=4 ||
      tensor.storage_offset()!=0 || !tensor.is_contiguous() || tensor.is_neg() || tensor.is_conj())return {};
  auto* allocation=xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());if(!allocation)return {};
  std::shared_ptr<DeferredHostJob> reader;
  {std::lock_guard<std::mutex> lock(allocation->pending_mutex);reader=allocation->pending_host_write;}
  if(!reader)return {};
  std::lock_guard<std::mutex> lock(reader->m);
  auto value=std::dynamic_pointer_cast<const IndexOwner>(reader->value);
  if(!value || reader->err || !allocation_matches(value->stamp,*allocation) ||
      (reader->state!=DeferredHostJob::State::Pending && reader->state!=DeferredHostJob::State::Done) ||
      tensor.sizes()!=c10::IntArrayRef(value->shape) || !value->rows || !value->rows->bo ||
      value->layout.bytes!=value->rows->bytes)return {};
  return value;
}
struct Exec final:ExecBase {
  size_t node;
  step_graph::Read read;
  Grid output_grid;
  int64_t channels;
  window_inputs::OutputBuffer output;
  window_inputs::RowStorage index_layout;
  std::optional<window_inputs::RowStorage> source_layout;
  bool source_relu = false;
  std::optional<RowsOperand> activation_source;
  std::optional<allocation_version::Stamp> input_version;
  struct Tile {
    int64_t first;
    Grid input,output;
    window_inputs::OutputBuffer input_plan;
    window_inputs::RowStorage raw_layout;
    window_stream::Descriptor pool;
    row_copy::Plan gather,values,indices;
    std::shared_ptr<Conv3x3wPacked> input_rows,raw,packet;
  };
  std::vector<Tile> tiles;
  std::shared_ptr<Conv3x3wPacked> values,indices;
  std::optional<PublishedRowSource> source;
  std::optional<at::Tensor> tensor;
  Exec(size_t event,step_graph::Read input,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(order,1,tiled_pool_exec::contract,std::move(flow)),node(event),read(std::move(input)),
       output_grid(read.view.sizes.at(0),read.view.sizes.at(2)/2,read.view.sizes.at(3)/2),channels(read.view.sizes.at(1)),
       output(output_grid.output_plan(output_grid.gs*kSumGroupRows,channels)),
       index_layout(output_grid.row_storage(channels,
           size_t(output_grid.read_rows+output_grid.wp+1)*size_t(channels)*2,channels)){}
  bool prepare_metadata()override{return output_grid.groups<=R::kMaxGroups;}
  void declare_values(row_declarations::Table& table)const override {
    if(auto view=output_view(node,0))table.declare({node,0},{*view,{node,output.rows,output.blocks,forward_row_values::Identity{}}});
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    if(read.producer)if(auto index=provenance->output(read))store.require(row_declarations::Output{*read.producer,*index},consumer);
  }
  RowRecipe snapshot_row_recipe() override {
    return row_recipe(*this,&Exec::source_layout,&Exec::source_relu,&Exec::tiles);
  }
  void plan_row_handoffs(const row_declarations::Table& table)override {
    if(const auto* declared=row_declarations::primary_rows(table,*provenance,read)) {
      if(row_declarations::same_view(declared->view,read.view)) {
        if(std::holds_alternative<forward_row_values::Identity>(declared->value.transform))source_layout=declared->value.rows;
        else if(const auto* act=std::get_if<forward_row_values::Activation>(&declared->value.transform);act && act->slope==0.f) {
          source_layout=declared->value.rows;source_relu=true;
        }
      }
    } else if(!read.producer) {
      if(const auto* t=chain_match::tensor_arg(*order.at(node),0))
        if(auto rows=capture_row_storage(t->storage().unsafeGetStorageImpl()))
          if(row_declarations::same_view(rows->view,read.view))source_layout=describe_row_storage(rows->rows);
    }
    if(!source_layout)return;
    const std::array<int64_t,4> shape{read.view.sizes[0],channels,read.view.sizes[2],read.view.sizes[3]};
    const auto copy_needs=program_stream::catalogue().select("copy",std::nullopt).needs;
    for(int64_t first=0;first<shape[3];first+=64) for(int64_t channel=0;channel<channels;channel+=128) {
      const int64_t width=std::min<int64_t>(64,shape[3]-first);
      const int64_t plane=std::min<int64_t>(128,channels-channel);
      Grid in(shape[0],shape[2],width),out(shape[0],shape[2]/2,width/2);
      auto in_plan=in.output_plan(in.gs*kSumGroupRows,plane);
      const int64_t stride=2*plane;
      const size_t raw_bytes=std::max(size_t(pool_plan(in.B,in.H,in.wp).units*64*stride*2),size_t(out.read_rows*stride*2));
      const auto raw=out.row_storage(plane,raw_bytes,stride);
      window_stream::Descriptor pool;pool.groups=in.B;pool.wp=in.wp;pool.chunks=plane/64;pool.in_cin=plane;pool.pool=in.H;
      row_copy::Plan gather{source_layout->bytes,in_plan.rows.bytes,{}},value{raw.bytes,output.rows.bytes,{}},index{raw.bytes,index_layout.bytes,{}};
      const std::array<int64_t,4> target_shape{shape[0],channels,shape[2]/2,shape[3]/2};
      for(int64_t b=0;b<shape[0];++b) {
        for(int64_t y=0;y<shape[2];++y) {
          const int64_t target=2*(in_plan.rows.base+((b*(in.H+2)+y)*in.wp)*plane);
          gather.add(row_copy::pixel(*source_layout,shape,b,channel,y,first),target,plane*2,width,source_layout->row_stride*2,plane*2);
        }
        for(int64_t y=0;y<out.H;++y) {
          const int64_t src=2*(raw.base+((b*(out.H+2)+y)*out.wp)*stride);
          const int64_t dst=row_copy::pixel(output.rows,target_shape,b,channel,y,first/2);
          const int64_t idst=2*(index_layout.base+((b*(output_grid.H+2)+y)*output_grid.wp+first/2)*channels+channel);
          value.add(src,dst,plane*2,out.W,stride*2,output.rows.row_stride*2);
          index.add(src+plane*2,idst,plane*2,out.W,stride*2,channels*2);
        }
      }
      program_stages.emplace_back(copy_needs);
      program_stages.emplace_back(program_stream::catalogue().select("conv3x3w",pool.selectors()).needs);
      program_stages.emplace_back(copy_needs);program_stages.emplace_back(copy_needs);
      tiles.push_back({first,in,out,std::move(in_plan),raw,pool,std::move(gather),std::move(value),std::move(index),{},{},{}});
    }
  }
  static std::shared_ptr<Conv3x3wPacked> zeros(size_t bytes) {
    auto buffer=acquire_npu_out(bytes);std::memset(buffer->ptr,0,bytes);sync(buffer);return buffer;
  }
  bool sources_ready() const override {
    return !producer_fell_back(read) || skip("pool source producer fell back");
  }
  bool prepare_data() {
    const auto* input=chain_match::tensor_arg(*order.at(node),0);
    if(!source_layout || tiles.empty() || !input || input->is_neg() || input->is_conj() || !tensor_view_matches(*input,read.view))return skip("pool has no declared completed raster");
    tensor=*input;
    if(source_relu) {
      activation_source=rows_operand(*input,false);
      const auto* seg=activation_source?activation_source->seg:nullptr;
      if(!seg || seg->act!=XdnaAct::Relu || seg->up!=1 || seg->dy || seg->dx || seg->affine ||
          !activation_source->rows || !activation_source->rows->npu || !activation_source->keep)
        return skip("pool activation publication changed");
      source=capture_row_storage(seg->source.storage().unsafeGetStorageImpl());
      auto* allocation=xdna_allocation_of(input->storage().unsafeGetStorageImpl());
      if(!allocation || !source || !same_row_publication(source->rows,*activation_source->rows) ||
          !published_rows_current(seg->source,*source))return skip("pool activation rows changed");
      input_version=allocation_stamp(*allocation);
    } else {
      if(read.producer && saved_sources)if(auto index=provenance->output(read))
        if(const auto* saved=saved_sources->find(row_declarations::Output{*read.producer,*index}))
          if(const auto* rows=std::get_if<PublishedRowSource>(saved))source=*rows;
      if(!source)source=capture_row_storage(input->storage().unsafeGetStorageImpl());
    }
    const auto actual=source?describe_row_storage(source->rows):std::nullopt;
    if(!actual || !row_copy::same(*actual,*source_layout) || !row_declarations::same_view(source->view,read.view) ||
        (!source_relu && !published_rows_current(*input,*source)))return skip("pool row publication changed");
    flush_for_npu_read(*source->rows.npu,"tiled pool source");
    values=zeros(output.rows.bytes);indices=zeros(index_layout.bytes);
    for(auto& tile:tiles){tile.input_rows=zeros(tile.input_plan.rows.bytes);tile.raw=zeros(tile.raw_layout.bytes);}
    return true;
  }
  void lower() {
    for(const auto& tile:tiles) {
      stream.push_back({"copy",program_stream::catalogue().submission_key("copy",tile.gather.copy_key()),tile.gather.copy_args()});add_stream(stream,tile.pool);
      stream.push_back({"copy",program_stream::catalogue().submission_key("copy",tile.values.copy_key()),tile.values.copy_args()});
      stream.push_back({"copy",program_stream::catalogue().submission_key("copy",tile.indices.copy_key()),tile.indices.copy_args()});
    }
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects() {
    scratch=acquire_npu_out(kScratchBytes);
    for(auto& tile:tiles) {
      const int64_t plane=tile.pool.in_cin;
      tile.packet=acquire_packed(size_t(plane/64)*kObj);
      for(int64_t c=0;c<plane;c+=64)write_prologue_object(static_cast<uint8_t*>(tile.packet->ptr)+size_t(c/64)*kObj,
          activation_source ? activation_source->seg : nullptr,c,plane,tile.input.wp,tile.input.H,tile.input.m_total,0);
      sync(tile.packet);
    }
    return true;
  }
  bool bind() {
    for(const auto& tile:tiles) {
      targets.push_back({{0,{{source->rows.npu->bo,0}}},{2,{{tile.input_rows->bo,0}}}});
      targets.push_back({{0,{{tile.input_rows->bo,0}}},{1,{{tile.packet->bo,0}}},{2,{{tile.raw->bo,0}}}});
      targets.push_back({{0,{{tile.raw->bo,0}}},{2,{{values->bo,0}}}});
      targets.push_back({{0,{{tile.raw->bo,0}}},{2,{{indices->bo,0}}}});
    }
    return true;
  }
  void results() {
    const bool current=source_relu ? activation_source && activation_source->seg && input_version &&
        allocation_matches(input_version,*allocation_from_tensor(*tensor)) &&
        virtual_value_of(*tensor)==activation_source->keep && published_rows_current(activation_source->seg->source,*source)
        : published_rows_current(*tensor,*source);
    TORCH_CHECK(current,"pool input changed during tiled materialization");
    auto y=output_grid.rows_tensor(values,channels,0,true,false);virtual_value_of(y)->rows->zero_channels=true;
    auto gi=empty_memory_format({c10::SymInt(output_grid.B),c10::SymInt(channels),c10::SymInt(output_grid.H),c10::SymInt(output_grid.W)},
        at::kLong,at::Layout::Strided,c10::Device(kXdnaType,0),false,at::MemoryFormat::Contiguous);
    auto dst=cpu_alias_unchecked(gi);const auto buffer=indices;const auto grid=output_grid;const auto width=read.view.sizes[3];const auto c=channels;
    auto job=pool_index_host_observer([dst,buffer,grid,width,c]()mutable {
      TORCH_CHECK(shim_bo_sync_from_device(buffer->bo)==0,"pool index observer sync failed");
      const auto* data=static_cast<const uint16_t*>(buffer->ptr);auto* out=dst.data_ptr<int64_t>();
      for(int64_t b=0;b<grid.B;++b)for(int64_t y=0;y<grid.H;++y)for(int64_t x=0;x<grid.W;++x)for(int64_t ch=0;ch<c;++ch) {
        const int t=int(float(c10::BFloat16(data[((b*(grid.H+2)+y+1)*grid.wp+x+1)*c+ch],c10::BFloat16::from_bits())));
        out[((b*c+ch)*grid.H+y)*grid.W+x]=(2*y+t/2)*width+2*x+t%2;
      }
    });
    set_pending_host_write(gi,job);
    {std::lock_guard<std::mutex> lock(job->m);job->value=std::make_shared<const IndexOwner>(indices,index_layout,
        std::array<int64_t,4>{output_grid.B,channels,output_grid.H,output_grid.W},allocation_stamp(*allocation_from_tensor(gi)));}
    auto index=std::make_shared<XdnaPoolIndex>();index->rows=indices;index->rs=channels;index->c0=0;attach_pool_index(gi,std::move(index));
    std::vector<at::Tensor> results;results.push_back(std::move(y));results.push_back(std::move(gi));finish_node(*order.at(node),std::move(results));
  }
  bool run()override{return execution_pipeline::run(*this);}
};
std::unique_ptr<ExecBase> prepare(size_t node,const step_graph::Read& read,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,read,order,std::move(flow));
}
} // namespace tiled_pool_exec
