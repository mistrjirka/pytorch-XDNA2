// Original-event materialization of one functional logical root. Each piece
// has its independently declared source geometry; no piece is a whole-root row
// sidecar. All kernels participate in the enclosing COMMON image choice.
namespace composite_exec {
using namespace chain_exec;
const ExecutorContract contract{"composite combine","npu_composite.metadata","npu_composite.prepare",
                                "npu_composite",[]{return true;}};
struct Exec final : ExecBase {
  flat_composite::Operation recipe;
  struct Piece {
    Grid grid;
    int64_t channels;
    program_stream::Required<window_stream::Normal> work;
    window_inputs::OutputBuffer output;
    std::array<OutsideSource,2> inputs;
    std::shared_ptr<Conv3x3wPacked> rows;
    std::vector<std::shared_ptr<Conv3x3wPacked>> packets;
    size_t first=0;
    int64_t blocks=1;
  };
  std::vector<Piece> pieces;
  std::vector<std::shared_ptr<void>> keep;
  std::vector<std::shared_ptr<const CompletedCompositeRoot>> root_keep;
  std::vector<std::pair<at::Tensor,allocation_version::Stamp>> input_versions;
  Exec(flat_composite::Operation plan,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(order,1,composite_exec::contract,std::move(flow)),recipe(std::move(plan)){}
  void declare_values(row_declarations::Table&)const override {}
  bool prepare_metadata()override {
    for(const auto& shape:recipe.layout.shapes) {
      Grid grid(shape[0],shape[2],shape[3]);
      if(shape[1]>2048 || grid.groups>R::kMaxGroups)return skip("composite piece exceeds the existing grid");
      auto work=window_stream::require_program(window_stream::Normal{window_stream::Sum{grid.gs,grid.wp,Grid::bw(shape[1]),recipe.combine}},program_stream::catalogue());
      auto output=grid.output_plan(grid.gs*kSumGroupRows,shape[1]);
      // One stage per piece; the block walk lives in the banked template,
      // not in the stage list. Pieces are an op constant.
      program_stages.emplace_back(work.needs);
      pieces.push_back({grid,shape[1],std::move(work),std::move(output),{},{},{},0});
    }
    return !pieces.empty();
  }
  void require_saved_sources(SavedSources& values,size_t consumer,size_t event)const override {
    for(const auto& operand:recipe.sources)for(const auto& source:operand) {
      if(source.piece || !source.read.producer)continue;
      if(const auto output=provenance->output(source.read))
        values.require(row_declarations::Output{*source.read.producer,*output},consumer);
    }
  }
  std::optional<OutsideSource> source(size_t operand,size_t piece,const at::Tensor& root) {
    const auto& description=recipe.sources[operand][piece];
    auto& work=pieces[piece];
    if(description.piece) {
      auto value=completed_composite_root(root);
      if(!value || !value->layout.same(recipe.layout) || *description.piece!=piece)return {};
      root_keep.push_back(value);
      OutsideSource result;result.rs=value->pieces[piece]->row_stride;
      // Bound: one npu_rows view per 128-channel block (uniform block
      // stride by row-storage construction); binding views for one replayed
      // stream, no streams.
      for(int64_t block=0;block<Grid::blocks(work.channels);++block) {
        auto target=work.grid.npu_rows(*value->pieces[piece],work.channels,0,block);
        if(!target)return {};result.at.push_back(*target);
      }
      return result;
    }
    const auto alias=virtual_value_peek(root);
    if(!alias || alias->composite!=XdnaVirtualValue::Composite::FlatCat ||
        alias->operands.size()!=recipe.layout.shapes.size())return {};
    const auto& segment=alias->operands[piece];
    const auto& tensor=segment.source;
    if(!tensor_view_matches(tensor,description.parent) || tensor.is_neg() || tensor.is_conj())return {};
    auto* allocation=xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
    if(!allocation || allocation->write_epoch.load()!=segment.source_epoch)return {};
    std::optional<PublishedRowSource> current;
    const PublishedRowSource* rows=nullptr;
    if(description.read.producer) {
      const auto output=provenance->output(description.read);
      if(!output)return {};
      const auto storage=order.at(*description.read.producer)->outputs.at(*output).lock();
      if(!storage || storage.get()!=tensor.storage().unsafeGetStorageImpl())return {};
      const auto* saved=saved_sources?saved_sources->find(row_declarations::Output{*description.read.producer,*output}):nullptr;
      rows=saved?std::get_if<PublishedRowSource>(saved):nullptr;
    } else {
      current=capture_row_storage(tensor.storage().unsafeGetStorageImpl());
      if(current)rows=&*current;
    }
    if(!rows || !row_declarations::same_view(rows->view,description.parent))return {};
    keep.push_back(alias);
    input_versions.emplace_back(tensor,rows->version);
    return published_row_input(tensor,work.grid,work.channels,*rows,keep);
  }
  bool prepare_data() {
    auto& node=*order.at(recipe.node);
    for(size_t operand=0;operand<2;++operand) {
      const auto* tensor=chain_match::tensor_arg(node,operand);
      if(!tensor || !tensor_view_matches(*tensor,recipe.roots[operand].view))return skip("composite root view changed");
      input_versions.emplace_back(*tensor,allocation_stamp(*allocation_from_tensor(*tensor)));
      for(size_t piece=0;piece<pieces.size();++piece) {
        auto bound=source(operand,piece,*tensor);
        if(!bound || bound->seg)return skip("composite input has no completed declared rows");
        pieces[piece].inputs[operand]=std::move(*bound);
      }
    }
    for(auto& piece:pieces)piece.rows=piece.grid.out(piece.output);
    return true;
  }
  void lower() {
    for(auto& piece:pieces) {
      window_stream::InputLayouts inputs{};
      for(size_t operand=0;operand<2;++operand)inputs[operand]={piece.inputs[operand].rs,piece.inputs[operand].at.size()};
      auto descriptor=window_stream::describe(piece.work.recipe,inputs);
      // One template replayed per 128-channel block (two or more); a
      // single block stays a single direct stream. No per-block fan-out:
      // every block-varying port is banked (bind).
      piece.first=stream.size();
      piece.blocks=Grid::blocks(piece.channels);
      if(piece.blocks>=2)descriptor.block_replay=piece.blocks;
      add_stream(stream,descriptor);
    }
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects() {
    scratch=acquire_npu_out(kScratchBytes);
    // Per block: the block's prologue objects (banked per block at bind).
    // Only the chunk index varies per block; the packet layout is one
    // block's throughout the replayed template.
    for(auto& piece:pieces)for(int64_t block=0;block<Grid::blocks(piece.channels);++block) {
      const int64_t chunks=Grid::bw(piece.channels)/64;
      auto packet=acquire_packed(size_t(2*chunks)*kObj);
      for(int64_t chunk=0;chunk<chunks;++chunk)for(size_t operand=0;operand<2;++operand)
        write_prologue_object(static_cast<uint8_t*>(packet->ptr)+size_t(2*chunk+operand)*kObj,nullptr,
            (block*chunks+chunk)*R::kKStep,piece.channels,piece.grid.wp,piece.grid.H,piece.grid.m_total,0);
      sync(packet);piece.packets.push_back(std::move(packet));
    }
    return true;
  }
  bool bind() {
    targets.resize(stream.size());
    // Each piece binds block 0 and banks every block's views (ports 0, 1,
    // 2). The template addresses every replayed wave through these
    // regions, so each wave moves identical bytes to identical addresses
    // as the per-block stream it replaces.
    for(const auto& piece:pieces) {
      TORCH_CHECK(piece.packets.size()==size_t(piece.blocks) &&
                  piece.inputs[0].at.size()==size_t(piece.blocks) &&
                  piece.inputs[1].at.size()==size_t(piece.blocks),
                  "replayed composite inputs do not match the block walk");
      auto& t=targets[piece.first];
      t={{0,{piece.inputs[0].at.at(0),piece.inputs[1].at.at(0)}},
        {1,{{piece.packets[0]->bo,0}}},{2,{piece.grid.block(piece.rows,piece.channels,0,true)}}};
      if(piece.blocks<2)continue;
      std::vector<std::vector<Target>> x_b,b_b,c_b;
      for(int64_t block=0;block<piece.blocks;++block) {
        const size_t b=size_t(block);
        x_b.push_back({piece.inputs[0].at.at(b),piece.inputs[1].at.at(b)});
        b_b.push_back({Target{piece.packets[b]->bo,0}});
        c_b.push_back({piece.grid.block(piece.rows,piece.channels,block,true)});
      }
      bank_replay_port(t,0,x_b);
      bank_replay_port(t,1,b_b);
      bank_replay_port(t,2,c_b);
    }
    return true;
  }
  void results() {
    for(const auto& [tensor,version]:input_versions)
      TORCH_CHECK(allocation_matches(version,*allocation_from_tensor(tensor)),"composite source changed during materialization");
    std::vector<std::shared_ptr<XdnaConvRows>> rows;
    for(const auto& piece:pieces) {
      auto value=piece.grid.row_value(piece.rows,piece.channels,0,true);
      value->zero_channels=true;rows.push_back(std::move(value));
    }
    const auto& meta=order.at(recipe.node)->out_meta.at(0);
    auto output=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),at::kBFloat16);
    auto* destination=static_cast<uint16_t*>(cpu_alias_unchecked(output).data_ptr());
    auto reader=std::make_shared<DeferredHostJob>([layout=recipe.layout,rows,destination] {
      for(size_t piece=0;piece<rows.size();++piece) {
        TORCH_CHECK(shim_bo_sync_from_device(rows[piece]->npu->bo)==0,"composite observer sync failed: ",shim_last_error());
        const auto& shape=layout.shapes[piece];const int64_t count=shape[1]*shape[2]*shape[3];
        std::vector<uint16_t> temporary(size_t(layout.batch*count));
        unpack_rows_into(*rows[piece],temporary.data(),c10::IntArrayRef(shape));
        for(int64_t batch=0;batch<layout.batch;++batch)
          std::memcpy(destination+batch*layout.row+layout.starts[piece],temporary.data()+batch*count,size_t(count)*2);
      }
    },deferred_jobs::Known{});
    set_pending_host_write(output,reader);
    auto value=std::make_shared<const CompletedCompositeRoot>(recipe.layout,std::move(rows),allocation_stamp(*allocation_from_tensor(output)));
    {std::lock_guard<std::mutex> lock(reader->m);reader->value=std::move(value);}
    std::vector<at::Tensor> result;result.push_back(std::move(output));
    finish_node(*order.at(recipe.node),std::move(result));
  }
  bool run()override {return execution_pipeline::run(*this);}
};
std::unique_ptr<ExecBase> prepare(const flat_composite::Operation& recipe,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(composite_exec::contract,recipe,order,std::move(flow));
}
} // namespace composite_exec
