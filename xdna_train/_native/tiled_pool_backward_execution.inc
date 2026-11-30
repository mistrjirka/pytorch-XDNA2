// Original-event wide k2/s2 pool dX: bounded existing select/merge windows,
// real BF16 gradient and saved-index BOs, then exact spatial DMA stitching.
namespace tiled_pool_backward_exec {
using namespace chain_exec;
const ExecutorContract contract{"tiled pool backward","npu_pool_dx.metadata","npu_pool_dx.prepare","npu_pool_dx",[]{return true;}};
struct Exec final:ExecBase {
  size_t node;
  std::array<step_graph::Read,3> reads; // gradient, shape-only input, saved indices
  bool future_indices;
  Grid output_grid;
  int64_t channels;
  window_inputs::OutputBuffer output;
  std::optional<window_inputs::RowStorage> gradient_layout,index_layout;
  struct Tile {
    int64_t first,valid_width;
    Grid half,full;
    window_inputs::OutputBuffer input_plan,merged_plan;
    size_t phase_bytes;
    program_stream::Required<window_stream::TapRows> select;
    window_stream::Descriptor merge;
    row_copy::Plan gradient_copy,index_copy,stitch;
    std::shared_ptr<Conv3x3wPacked> gradient,index,merged;
    std::array<std::shared_ptr<Conv3x3wPacked>,4> phases,packets;
  };
  std::vector<Tile> tiles;
  std::optional<PublishedRowSource> gradient;
  std::shared_ptr<const tiled_pool_exec::IndexOwner> index_owner;
  std::optional<at::Tensor> gradient_tensor,index_tensor;
  std::shared_ptr<Conv3x3wPacked> result,sums;
  Exec(size_t event,std::array<step_graph::Read,3> inputs,bool future,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(order,1,tiled_pool_backward_exec::contract,std::move(flow)),node(event),reads(std::move(inputs)),future_indices(future),
       output_grid(reads[1].view.sizes.at(0),reads[1].view.sizes.at(2),reads[1].view.sizes.at(3)),channels(reads[1].view.sizes.at(1)),
       output(output_grid.output_plan(output_grid.conv_groups(channels)*R::kGroupOutRows,channels)){}
  bool prepare_metadata()override{return output_grid.groups<=R::kMaxGroups;}
  void declare_values(row_declarations::Table& table)const override {
    if(auto view=output_view(node,0))table.declare({node,0},{*view,{node,output.rows,output.blocks,forward_row_values::Identity{}}});
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    const auto& read=reads[0];
    if(read.producer)if(auto index=provenance->output(read))store.require(row_declarations::Output{*read.producer,*index},consumer);
  }
  RowRecipe snapshot_row_recipe() override {
    return row_recipe(*this,&Exec::gradient_layout,&Exec::index_layout,&Exec::tiles);
  }
  void plan_row_handoffs(const row_declarations::Table& table)override {
    if(const auto* declared=row_declarations::primary_rows(table,*provenance,reads[0])) {
      if(row_declarations::same_view(declared->view,reads[0].view))gradient_layout=declared->value.rows;
    } else if(!reads[0].producer) {
      if(const auto* tensor=chain_match::tensor_arg(*order.at(node),0))
        if(auto rows=capture_row_storage(tensor->storage().unsafeGetStorageImpl()))
          if(row_declarations::same_view(rows->view,reads[0].view))gradient_layout=describe_row_storage(rows->rows);
    }
    const Grid indices(output_grid.B,output_grid.H/2,output_grid.W/2);
    if(future_indices)index_layout=indices.output_plan(indices.gs*kSumGroupRows,channels).rows;
    else if(const auto* tensor=chain_match::tensor_arg(*order.at(node),7))
      if(auto owner=tiled_pool_exec::completed_indices(*tensor))index_layout=owner->layout;
    if(!gradient_layout || !index_layout)return;
    const std::array<int64_t,4> shape{output_grid.B,channels,output_grid.H/2,output_grid.W/2};
    const auto copy_needs=program_stream::catalogue().select("copy",std::nullopt).needs;
    for(int64_t first=0;first<output_grid.W;first+=64) {
      const int64_t valid=std::min<int64_t>(64,output_grid.W-first);
      // MERGE_OBJ=256 counts unpadded phase pixels. A private work width
      // divisible by eight is aligned for every B, even H, and C64/C128.
      // Only the valid columns are gathered/stitched; the rest stay zero.
      const int64_t work=(valid+7)/8*8;
      TORCH_CHECK((output_grid.B*(output_grid.H/2)*(work/2)*channels)%256==0,
                  "private pool merge phase is not a complete DMA object");
      Grid half(output_grid.B,output_grid.H/2,work/2),full(output_grid.B,output_grid.H,work);
      auto input=half.output_plan(half.gs*kSumGroupRows,channels);
      auto merged=full.output_plan(full.conv_groups(channels)*R::kGroupOutRows,channels);
      const size_t phase_bytes=size_t(half.conv_groups(channels)*R::kGroupOutRows+half.wp+1)*size_t(channels)*2;
      auto select=pool_select_recipe(half,channels);auto merge=full.merge(channels/64);
      row_copy::Plan gc{gradient_layout->bytes,input.rows.bytes,{}},ic{index_layout->bytes,input.rows.bytes,{}},
          stitch{merged.rows.bytes,output.rows.bytes,{}};
      const std::array<int64_t,4> tile_shape{full.B,channels,full.H,full.W};
      for(int64_t b=0;b<output_grid.B;++b) {
        for(int64_t y=0;y<half.H;++y) {
          const int64_t target=2*(input.rows.base+((b*(half.H+2)+y)*half.wp)*channels);
          gc.add(row_copy::pixel(*gradient_layout,shape,b,0,y,first/2),target,channels*2,valid/2,gradient_layout->row_stride*2,channels*2);
          ic.add(row_copy::pixel(*index_layout,shape,b,0,y,first/2),target,channels*2,valid/2,index_layout->row_stride*2,channels*2);
        }
        for(int64_t y=0;y<full.H;++y) {
          const int64_t target=2*(output.rows.base+((b*(output_grid.H+2)+y)*output_grid.wp+first)*channels);
          stitch.add(row_copy::pixel(merged.rows,tile_shape,b,0,y,0),target,channels*2,valid,channels*2,channels*2);
        }
      }
      program_stages.emplace_back(copy_needs);program_stages.emplace_back(copy_needs);
      for(int phase=0;phase<4;++phase)program_stages.emplace_back(select.needs);
      program_stages.emplace_back(program_stream::catalogue().select("conv3x3w",merge.selectors()).needs);
      program_stages.emplace_back(copy_needs);
      tiles.push_back({first,valid,half,full,std::move(input),std::move(merged),phase_bytes,std::move(select),merge,
          std::move(gc),std::move(ic),std::move(stitch),{},{},{},{},{}});
    }
  }
  bool prepare_data() {
    const auto* dy=chain_match::tensor_arg(*order.at(node),0);const auto* index=chain_match::tensor_arg(*order.at(node),7);
    const auto* input=chain_match::tensor_arg(*order.at(node),1);
    if(!gradient_layout || !index_layout || tiles.empty() || !dy || !index || !input || dy->is_neg() || dy->is_conj() ||
        !tensor_view_matches(*input,reads[1].view) || !tensor_view_matches(*dy,reads[0].view) || !tensor_view_matches(*index,reads[2].view))return skip("pool dX has no declared exact operands");
    gradient_tensor=*dy;index_tensor=*index;
    if(reads[0].producer && saved_sources)if(auto output=provenance->output(reads[0]))
      if(const auto* saved=saved_sources->find(row_declarations::Output{*reads[0].producer,*output}))
        if(const auto* rows=std::get_if<PublishedRowSource>(saved))gradient=*rows;
    if(!gradient)gradient=capture_row_storage(dy->storage().unsafeGetStorageImpl());
    index_owner=tiled_pool_exec::completed_indices(*index);
    const auto rows=gradient?describe_row_storage(gradient->rows):std::nullopt;
    const auto registration=pool_index_of(*index);const auto registered=registration?registration->rows.lock():nullptr;
    if(!rows || !row_copy::same(*rows,*gradient_layout) || !row_declarations::same_view(gradient->view,reads[0].view) ||
        !published_rows_current(*dy,*gradient) || !index_owner || !row_copy::same(index_owner->layout,*index_layout) ||
        registered!=index_owner->rows || registration->rs!=channels || registration->c0!=0)return skip("pool dX source/index publication changed");
    flush_for_npu_read(*gradient->rows.npu,"tiled pool dY");flush_for_npu_read(*index_owner->rows,"tiled pool indices");
    result=tiled_pool_exec::Exec::zeros(output.rows.bytes);sums=acquire_npu_out(kSumBytes);
    for(auto& tile:tiles) {
      tile.gradient=tiled_pool_exec::Exec::zeros(tile.input_plan.rows.bytes);
      tile.index=tiled_pool_exec::Exec::zeros(tile.input_plan.rows.bytes);
      tile.merged=tiled_pool_exec::Exec::zeros(tile.merged_plan.rows.bytes);
      for(auto& phase:tile.phases)phase=tiled_pool_exec::Exec::zeros(tile.phase_bytes);
    }
    return true;
  }
  void lower() {
    for(const auto& tile:tiles) {
      stream.push_back({"copy",program_stream::catalogue().submission_key("copy",tile.gradient_copy.copy_key()),tile.gradient_copy.copy_args()});
      stream.push_back({"copy",program_stream::catalogue().submission_key("copy",tile.index_copy.copy_key()),tile.index_copy.copy_args()});
      window_stream::InputLayouts inputs{};inputs[0]={channels,1};
      const auto epilogue=window_stream::bind_epilogue(tile.select.recipe.matrix,channels,0);
      const auto select=window_stream::describe(tile.select.recipe,inputs,epilogue);
      for(int phase=0;phase<4;++phase)add_stream(stream,select);
      add_stream(stream,tile.merge);
      stream.push_back({"copy",program_stream::catalogue().submission_key("copy",tile.stitch.copy_key()),tile.stitch.copy_args()});
    }
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects() {
    scratch=acquire_npu_out(kScratchBytes);
    for(auto& tile:tiles)for(int phase=0;phase<4;++phase)
      tile.packets[size_t(phase)]=pool_select_packet(tile.half,channels,channels,channels,0,phase,{});
    return true;
  }
  bool bind() {
    for(const auto& tile:tiles) {
      targets.push_back({{0,{{gradient->rows.npu->bo,0}}},{2,{{tile.gradient->bo,0}}}});
      targets.push_back({{0,{{index_owner->rows->bo,0}}},{2,{{tile.index->bo,0}}}});
      for(int phase=0;phase<4;++phase) {
        const size_t shift=size_t(kStride2Phases[phase][0]*tile.half.wp+kStride2Phases[phase][1])*size_t(channels)*2;
        targets.push_back({{0,{{tile.gradient->bo,0}}},{1,{{tile.packets[size_t(phase)]->bo,0}}},
            {2,{{tile.phases[size_t(phase)]->bo,shift}}},{3,{{tile.index->bo,0}}},{4,{{sums->bo,0}}}});
      }
      Targets merge;for(const auto& phase:tile.phases)merge[0].push_back({phase->bo,0});
      merge[2]={tile.full.block(tile.merged,channels,0,true)};targets.push_back(std::move(merge));
      targets.push_back({{0,{{tile.merged->bo,0}}},{2,{{result->bo,0}}}});
    }
    return true;
  }
  void results() {
    TORCH_CHECK(published_rows_current(*gradient_tensor,*gradient) &&
        tiled_pool_exec::completed_indices(*index_tensor)==index_owner,"pool dX sources changed during private materialization");
    auto dx=output_grid.rows_tensor(result,channels,0,true,false);virtual_value_of(dx)->rows->zero_channels=true;
    std::vector<at::Tensor> values;values.push_back(std::move(dx));finish_node(*order.at(node),std::move(values));
  }
  bool run()override{return execution_pipeline::run(*this);}
};
std::unique_ptr<ExecBase> prepare(size_t node,const std::array<step_graph::Read,3>& reads,bool future,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,reads,future,order,std::move(flow));
}
} // namespace tiled_pool_backward_exec
