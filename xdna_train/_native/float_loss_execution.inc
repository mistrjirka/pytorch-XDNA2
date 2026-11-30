#include "loss_reduce_stream.h"
#include "float_cast_rows.h"

namespace float_loss_exec {
using namespace chain_exec;
const ExecutorContract contract{"Float cast/MSE","npu_float_loss.metadata","npu_float_loss.prepare","npu_float_loss",[]{return true;}};
struct Exec final:ExecBase {
  size_t node;
  float_loss_plan::Operation operation;
  std::vector<step_graph::Read> reads;
  std::vector<float_loss_plan::Chunk> chunks;
  std::vector<float_loss_plan::Batch> batches;
  std::optional<float_loss_plan::MeanStream> mean_stream;
  std::optional<loss_reduce_stream::Plan> mse_stream;
  std::optional<std::string> direct_cast;
  std::shared_ptr<Conv3x3wPacked> derivative, reduction_partials;
  std::optional<window_inputs::RowStorage> row_layout;
  std::optional<step_graph::Tensor> row_parent;
  std::optional<row_declarations::Reference> row_source;
  std::optional<window_inputs::OutputBuffer> row_output;
  std::optional<PublishedRowSource> rows;
  bool compact_producer = false;
  std::optional<std::pair<at::Tensor,CompactDeviceSource>> bf16_boundary;
  std::vector<std::pair<at::Tensor,FloatDeviceSource>> floats;
  at::Tensor target,auxiliary;
  std::optional<allocation_version::Stamp> target_stamp;
  std::shared_ptr<Conv3x3wPacked> output_rows;
  struct Frame {std::shared_ptr<Conv3x3wPacked> input,output;};
  std::vector<Frame> frames;
  Exec(size_t event,float_loss_plan::Operation op,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
    :ExecBase(order,1,float_loss_exec::contract,std::move(flow)),node(event),operation(op) {
    using M=float_loss_plan::Mode;
    const std::vector<size_t> args=uint32_t(op.mode)>=uint32_t(M::Sub)?op.arguments:
        op.mode==M::Backward?std::vector<size_t>{1,2,0}:
        op.mode==M::Forward?std::vector<size_t>{0,1}:std::vector<size_t>{0};
    for(auto arg:args)reads.push_back(*provenance->read(node,arg));
  }
  bool prepare_metadata()override {
    if(operation.mode==float_loss_plan::Mode::Narrow && !operation.flat) {
      try {
        // Check the extent before building the grid; keep all existing
        // window-reader spans as well as the direct dW span.
        const auto& shape=operation.shape;
        row_output=float_cast_rows::plan(shape,0);
        const Grid grid(shape[0],shape[2],shape[3]);
        row_output=float_cast_rows::plan(shape,grid.read_rows);
        float_loss_plan::check_bytes(row_output->rows.bytes);
      } catch(const std::invalid_argument&) { return false; }
        catch(const std::overflow_error&) { return false; }
    }
    if(operation.mode==float_loss_plan::Mode::Mean) {
      try { mean_stream.emplace(operation.count); }
      catch(const std::invalid_argument&) { return false; }
    }
    if(operation.mode==float_loss_plan::Mode::Forward || operation.mode==float_loss_plan::Mode::Backward) {
      using K=loss_reduce_stream::Kind;
      using Reduction=float_loss_plan::Reduction;
      const auto r=operation.reduction;
      const auto k=operation.mode==float_loss_plan::Mode::Forward ?
        (r==Reduction::Mean?K::FloatMean:r==Reduction::Sum?K::FloatSum:K::FloatMap) :
        (r==Reduction::Mean?K::BackwardMean:r==Reduction::Sum?K::BackwardSum:K::Derivative);
      try { mse_stream.emplace(operation.count,k); }
      catch(const std::invalid_argument&) { return false; }
    }
    using M=float_loss_plan::Mode;
    using K=loss_reduce_stream::Kind;
    if(std::none_of(operation.scalar_inputs.begin(),operation.scalar_inputs.end(),[](bool scalar){return scalar;})) {
      const auto kind=operation.mode==M::Bf16Relu?std::optional<K>{K::Bf16Relu}:operation.mode==M::Abs?std::optional<K>{K::Abs}:operation.mode==M::Sign?std::optional<K>{K::Sign}:
          operation.mode==M::Sub?std::optional<K>{K::Subtract}:operation.mode==M::Mul?std::optional<K>{K::Multiply}:std::nullopt;
      if(kind)try { mse_stream.emplace(operation.count,*kind); }
      catch(const std::invalid_argument&) { return false; }
    }
    if(operation.mode==float_loss_plan::Mode::LogSigmoid) {
      const auto& meta=order.at(node)->out_meta;
      if(meta.size()!=2 || !meta[0].defined || !meta[1].defined || meta[1].alias_arg!=-1 ||
          meta[0].dtype!=at::kFloat || meta[1].dtype!=at::kFloat ||
          meta[1].sizes!=meta[0].sizes || meta[1].strides!=meta[0].strides)return false;
    }
    return true;
  }
  const char* engine() const {
    if(mse_stream || direct_cast)return "float_reduce";
    if(mean_stream)return "float_mean";
    // Sigmoid/log-sigmoid maps run on the vector float_sigmoid engine, whose
    // translation unit alone defines FLOAT_SIGMOID_VECTOR. Other scalar
    // float_elementwise modes keep the exact scalar loop and their prior
    // image code size, so unrelated whole-step selection does not move.
    if(operation.mode==float_loss_plan::Mode::Sigmoid ||
       operation.mode==float_loss_plan::Mode::LogSigmoid)return "float_sigmoid";
    return !mean_stream && uint32_t(operation.mode)>=uint32_t(float_loss_plan::Mode::Sub)?"float_elementwise":"float_loss";
  }
  bool fresh_output()const {return order.at(node)->out_meta.at(0).alias_arg<0;}
  bool direct_div_out() const {
    return operation.mode==float_loss_plan::Mode::DivCount && operation.scalar_inputs.at(0) && !fresh_output();
  }
  void declare_input_formats(row_declarations::Table& table) const override {
    if(operation.mode!=float_loss_plan::Mode::Widen || !operation.flat)return;
    const auto& input=reads.at(0);
    if(input.view.sizes.size()!=2 || !float_device_layout::compact_bytes(input.view))return;
    const auto* write=provenance->output_write(input);
    // Ask a matrix producer for compact egress, not a padded 1x1 raster.
    // A matrix view of an image producer still uses the original row route.
    if(write && std::holds_alternative<step_graph::Output>(write->origin) &&
       row_declarations::same_view(write->view,input.view))
      table.accept_input(node,input.argument,row_declarations::Formats::Planar);
  }
  void declare_values(row_declarations::Table& table)const override {
    if(row_output)if(auto view=output_view(node,0,fresh_output()?std::nullopt:std::optional<size_t>{1}))
      table.declare({node,0},{*view,{node,row_output->rows,row_output->blocks,forward_row_values::Identity{}}});
    if((operation.mode==float_loss_plan::Mode::Widen || (operation.mode==float_loss_plan::Mode::Narrow && operation.flat)) && fresh_output())
      if(auto view=output_view(node,0))if(auto bytes=float_device_layout::compact_bytes(*view))
        table.declare_canonical({node,0},{*view,*bytes});
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    if(row_source)store.require(*row_source,consumer);
  }
  RowRecipe snapshot_row_recipe() override {
    return row_recipe(*this,&Exec::operation,&Exec::row_parent,&Exec::row_layout,&Exec::row_source,&Exec::chunks,&Exec::batches,
                      &Exec::mean_stream,&Exec::mse_stream,&Exec::direct_cast,&Exec::compact_producer);
  }
  void plan_row_handoffs(const row_declarations::Table& table)override {
    using M=float_loss_plan::Mode;
    if(direct_div_out()) {
      // An aliased Float out= already owns its destination. Bind the actual
      // producer to that storage instead of building ingress and drain BOs.
      program_stages.emplace_back(program_stream::catalogue().select(engine(),std::nullopt).needs);
      return;
    }
    if(mean_stream || mse_stream) {
      const auto& cat=program_stream::catalogue();
      const auto needs=mse_stream?cat.select_handler(engine(),mse_stream->kind==loss_reduce_stream::Kind::Bf16Relu?"relu":mse_stream->has_partials()?"float":"map").needs:
          cat.select(engine(),std::nullopt).needs;
      program_stages.emplace_back(needs);
      if(mse_stream && mse_stream->kind==loss_reduce_stream::Kind::Derivative)program_stages.emplace_back(needs);
      return;
    }
    if(operation.mode==M::Widen) {
      const auto accept=[&](const step_graph::Tensor& parent,const window_inputs::RowStorage& layout) {
        if(!parent.xdna || parent.dtype!="BFloat16" || parent.offset!=0 || parent.sizes.size()!=4 ||
            !step_graph::contiguous(parent) || parent.sizes[1]<=0)return;
        size_t count=1;
        for(const auto n:parent.sizes) {
          if(n<=0 || size_t(n)>operation.count/count)return;
          count*=size_t(n);
        }
        if(count!=operation.count || !step_graph::contiguous(reads[0].view) || reads[0].view.offset!=0)return;
        row_parent=parent;row_layout=layout;
        operation.shape={parent.sizes[0],parent.sizes[1],parent.sizes[2],parent.sizes[3]};
      };
      if(reads[0].producer) {
        if(auto writer=row_declarations::cast_writer_rows(table,*provenance,reads[0])) {
          accept(writer->declaration->view,writer->declaration->value.rows);
          if(row_layout)row_source=writer->source;
        }
      } else if(const auto* input=chain_match::tensor_arg(*order.at(node),0)) {
        if(auto ready=capture_row_storage(input->storage().unsafeGetStorageImpl()))
          if(auto layout=describe_row_storage(ready->rows))accept(ready->view,*layout);
      }
      if(!row_layout && reads[0].producer) {
        const auto* compact=table.canonical(*provenance,reads[0]);
        compact_producer=compact && row_declarations::same_view(compact->view,reads[0].view) &&
            compact->bytes==operation.count*sizeof(uint16_t);
        if(!compact_producer)return;
      }
    } else if(operation.mode==M::Narrow && !operation.flat) row_layout=row_output->rows;
    if(operation.mode==M::Widen || (operation.mode==M::Narrow && fresh_output())) {
      auto descriptor=std::to_string(operation.count)+","+std::to_string(operation.mode==M::Widen);
      if(row_layout && operation.shape[1]==3 && row_layout->wp==operation.shape[3]+2 &&
          (row_layout->row_stride==64 || row_layout->row_stride==128)) {
        for(auto n:operation.shape)descriptor+=","+std::to_string(n);
        descriptor+=","+std::to_string(row_layout->row_stride)+","+std::to_string(row_copy::pixel(*row_layout,operation.shape,0,0,0,0));
        direct_cast=std::move(descriptor);
      } else if(!row_layout && !(operation.count&1))direct_cast=std::move(descriptor);
      if(direct_cast) {
        program_stages.emplace_back(program_stream::catalogue().select_handler(engine(),"cast").needs);
        return;
      }
    }
    try {
      chunks=uint32_t(operation.mode)>=uint32_t(M::Sub)?float_loss_plan::elementwise(operation):
        operation.mode==M::Widen && !row_layout?float_loss_plan::widen_flat(operation.count):
        operation.mode==M::Narrow && operation.flat?float_loss_plan::narrow_flat(operation.count):
        (operation.mode==M::Widen || operation.mode==M::Narrow)?
        float_loss_plan::cast(operation.shape,*row_layout,operation.mode==M::Widen):
        float_loss_plan::mse(operation.count,operation.reduction,operation.mode==M::Backward);
      // One batch per op: the kernel loops all frames through an RTP task
      // count and the DMA replays one template per wave (no per-batch fan-out).
      batches=float_loss_plan::batch_all(chunks);
    } catch(const std::invalid_argument& error) {
      if(operation.mode==M::LogSigmoid && lazy_debug())
        std::fprintf(stderr,"lazy Float #%lu mode=%u handoff invalid: %s\n",
            (unsigned long)order.at(node)->seq,unsigned(operation.mode),error.what());
      chunks.clear();batches.clear();return;
    } catch(const std::overflow_error& error) {
      if(operation.mode==M::LogSigmoid && lazy_debug())
        std::fprintf(stderr,"lazy Float #%lu mode=%u handoff overflow: %s\n",
            (unsigned long)order.at(node)->seq,unsigned(operation.mode),error.what());
      chunks.clear();return;
    }
    // Frame gathers and drains are plain row copies, not parameter packets.
    // Requiring the pack body here can move the drain to a neighbouring
    // image even though the numerical frame and DMA-only copy fit together.
    const auto copy=program_stream::catalogue().select("copy",std::nullopt).needs;
    const auto compute=program_stream::catalogue().select(engine(),std::nullopt).needs;
    // One copy per read role, one compute, one write: the kernel loops all
    // frames through an RTP task count (no per-batch fan-out). The sequential
    // carry path is unreachable: those modes always take mean_stream or
    // mse_stream above (prepare_metadata declines otherwise), so a sequential
    // mode reaching batched lowering is a planning bug, never a fallback.
    TORCH_CHECK(!sequential(),"Float sequential mode reached batched lowering");
    for(const auto& batch:batches) {
      const auto append_frame_part = [&](const auto& needs, bool continuation) {
        program_stages.emplace_back(needs, false, std::string{}, continuation);
      };
      for(size_t i=0;i<batch.reads.size();++i)append_frame_part(copy, i != 0);
      append_frame_part(compute, !batch.reads.empty());
      if(batch.write)append_frame_part(copy, true);
      if(batch.write_aux)append_frame_part(copy, true);
    }
  }
  bool sequential() const {
    using M=float_loss_plan::Mode;
    return operation.mode==M::Mean || (operation.mode==M::Forward && operation.reduction!=float_loss_plan::Reduction::None);
  }
  bool sources_ready() const override {
    for(size_t i=0;i<reads.size();++i)
      if(producer_fell_back(reads[i]) && !(operation.mode==float_loss_plan::Mode::Backward && i==2 &&
          operation.literal_gradient_producer==reads[i].producer))
        return skip("Float source producer fell back");
    return true;
  }
  bool prepare_data() {
    using M=float_loss_plan::Mode;
    TORCH_CHECK(mean_stream || mse_stream || direct_cast || direct_div_out() || !chunks.empty(),"Float loss lost its declared frame geometry");
    if(operation.mode==M::Bf16Relu) {
      const auto& read=reads.at(0);
      const auto* tensor=chain_match::tensor_arg(*order.at(node),0);
      if(!tensor || !read.producer || !order.at(*read.producer)->done || !tensor_view_matches(*tensor,read.view) ||
         tensor->is_neg() || tensor->is_conj() || tensor->storage().nbytes()!=operation.count*2 || virtual_value_of(*tensor))
        return skip("compact BF16 ReLU lost its dense device input");
      auto* a=allocation_from_tensor(*tensor);
      if(!a || !a->bo || a->bytes<operation.count*2 || a->coherency==XdnaCoherency::HostDirty || a->pending_value.load())
        return skip("compact BF16 ReLU has no complete device allocation");
      {std::lock_guard<std::mutex> lock(a->pending_mutex);
       if(a->pending_host_write)return skip("compact BF16 ReLU input has a pending host writer");}
      target=*tensor;
      target_stamp=allocation_stamp(*a);
      return true;
    }
    for(size_t i=0;i<reads.size();++i) {
      const auto& read=reads[i];const auto* tensor=chain_match::tensor_arg(*order.at(node),read.argument.index);
      TORCH_CHECK(tensor && tensor_view_matches(*tensor,read.view) && !tensor->is_neg() && !tensor->is_conj(),"Float loss operand changed");
      if(operation.mode==M::Widen) {
        TORCH_CHECK(tensor->storage().nbytes()==operation.count*sizeof(uint16_t),
            "Float cast source is not its whole BF16 storage");
        if(row_layout) {
          if(row_source && saved_sources)if(const auto* saved=saved_sources->find(*row_source))
            if(const auto* value=std::get_if<PublishedRowSource>(saved))rows=*value;
          TORCH_CHECK(rows || !row_source || !std::holds_alternative<row_declarations::Written>(*row_source),
              "Float cast lacks the saved written-row owner");
          if(!rows)rows=capture_row_storage(tensor->storage().unsafeGetStorageImpl());
          const auto actual=rows?describe_row_storage(rows->rows):std::nullopt;
          TORCH_CHECK(actual && row_parent && row_copy::same(*actual,*row_layout) && row_declarations::same_view(rows->view,*row_parent) &&
              published_rows_current(*tensor,*rows),"Float cast source row publication is stale or has a different layout");
          TORCH_CHECK(!direct_cast || (rows->rows.initialized_c3_word &&
              row_declarations::same_view(read.view,rows->view)),
              "standalone raster cast unsupported: missing exact initialized C3 word publication");
        } else {
          if(read.producer) {
            TORCH_CHECK(compact_producer && order.at(*read.producer)->done,
                "BF16 cast has no completed compact producer for this read");
          } else {
            TORCH_CHECK(!read.view.pending && !virtual_value_of(*tensor),"BF16 cast boundary is not a ready external value");
            ensure_device_current(*tensor);
          }
          auto owner=capture_compact_device(*tensor,read.view);
          TORCH_CHECK(owner,"BF16 cast lost its exact ready compact allocation");
          bf16_boundary=std::make_pair(*tensor,std::move(*owner));
        }
      } else {
        if(read.producer) {
          TORCH_CHECK(order.at(*read.producer)->done,"Float operand producer has not completed");
          if(operation.mode==M::Backward && i==2 && operation.literal_gradient_producer==read.producer) {
            // Only this exact rank-zero catalogue-declared literal fill may be
            // uploaded after its original event. Never materialize a virtual
            // tensor or a deferred host result to satisfy an internal read.
            auto* allocation=allocation_from_tensor(*tensor);
            TORCH_CHECK(allocation && allocation->bo &&
                float_device_layout::whole(read.view,tensor->storage().nbytes(),allocation->bytes) &&
                !allocation->pending_value.load(std::memory_order_acquire) && !virtual_value_of(*tensor),
                "literal Float scalar lost its whole ready allocation");
            {
              std::lock_guard<std::mutex> guard(allocation->pending_mutex);
              TORCH_CHECK(!allocation->pending_host_write,"literal Float scalar became a deferred host value");
            }
            if(allocation->coherency==XdnaCoherency::HostDirty) {
              TORCH_CHECK(shim_bo_sync_to_device(allocation->bo)==0,
                  "literal Float scalar sync-to-device failed: ",shim_last_error());
              allocation->coherency=XdnaCoherency::Clean;
            }
          }
        } else {
          auto* allocation=allocation_from_tensor(*tensor);
          TORCH_CHECK(!read.view.pending && !allocation->pending_value.load() && !virtual_value_of(*tensor),"Float external input is not a ready boundary");
          ensure_device_current(*tensor);
        }
        at::Tensor actual=*tensor;
        auto view=read.view;
        if(uint32_t(operation.mode)>=uint32_t(M::Sub) && operation.scalar_inputs.at(i)) {
          actual=tensor_on_storage(tensor->storage().getWeakStorageImpl().lock(),{},{},0,at::kFloat);
          view.sizes.clear();view.strides.clear();view.offset=0;
        }
        auto current=capture_float_device(actual,view);
        TORCH_CHECK(current,"Float operand lost its current whole allocation");
        floats.emplace_back(std::move(actual),std::move(*current));
      }
    }
    if(uint32_t(operation.mode)>=uint32_t(M::Sub)) {
      if(operation.mode==M::DivCount) {
        const auto* divisor=chain_match::tensor_arg(*order.at(node),1);
        if(!divisor || divisor->device().type()!=c10::DeviceType::CPU || divisor->numel()!=1 ||
            divisor->scalar_type()!=at::kLong || divisor->item<int64_t>()!=int64_t(operation.count))
          return skip("Float mean gradient divisor changed");
      }
      if(fresh_output()) {
        const auto& meta=order.at(node)->out_meta.at(0);
        target=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),at::kFloat);
      } else {
        torch::jit::Stack args;
        TORCH_CHECK(node_arguments(*order.at(node),args) && args.at(operation.output_argument).isTensor(),
            "Float output target expired");
        target=args.at(operation.output_argument).toTensor();
        const auto declared=output_view(node,0,operation.output_argument);
        TORCH_CHECK(declared && tensor_view_matches(target,*declared),"Float output target changed");
      }
      prepare_npu_output(target);
      target_stamp=allocation_stamp(*allocation_from_tensor(target));
      if(operation.mode==M::LogSigmoid) {
        const auto& meta=order.at(node)->out_meta.at(1);
        auxiliary=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),at::kFloat);
        prepare_npu_output(auxiliary);
      }
    } else if(operation.mode==M::Widen || operation.mode==M::Narrow) {
      if(!fresh_output()) {
        torch::jit::Stack args;
        TORCH_CHECK(node_arguments(*order.at(node),args) && args.at(1).isTensor(),"Float cast target expired");
        target=args.at(1).toTensor();
        const auto declared=output_view(node,0,1);
        TORCH_CHECK(declared && tensor_view_matches(target,*declared) && !target.is_neg() && !target.is_conj(),
            "Float cast target changed");
        if(operation.mode==M::Widen) {
          auto* allocation=allocation_from_tensor(target);
          TORCH_CHECK(float_device_layout::whole(*declared,target.storage().nbytes(),allocation->bytes),
              "Float cast target is not its complete allocation");
          prepare_npu_output(target);
        } else if(operation.flat) {
          const auto* allocation=allocation_from_tensor(target);
          TORCH_CHECK(operation.count==1 && target.dim()==0 && !target.storage_offset() &&
              target.scalar_type()==at::kBFloat16 && target.storage().nbytes()==sizeof(uint16_t) &&
              allocation && allocation->bo && allocation->bytes>=sizeof(uint32_t),
              "Scalar narrow target does not own its complete aligned word");
          prepare_npu_output(target);
        }
        target_stamp=allocation_stamp(*allocation_from_tensor(target));
      } else if(operation.mode==M::Widen || operation.flat) {
        const auto& meta=order.at(node)->out_meta.at(0);
        target=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),meta.dtype);
        prepare_npu_output(target);
      }
      if(operation.mode==M::Narrow && !operation.flat)output_rows=tiled_pool_exec::Exec::zeros(row_output->rows.bytes);
    } else {
      const auto& meta=order.at(node)->out_meta.at(0);
      target=xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(),meta.sizes.end()),at::kFloat);
      prepare_npu_output(target);
    }
    // One frame pair for the single batch covering all chunks.
    // Direct streams already have their validated tensors and bind their BOs
    // in bind(); they never declare or allocate folded frame pairs.
    if(mean_stream || mse_stream || direct_cast || direct_div_out()) {
      TORCH_CHECK(batches.empty(),"Float direct stream unexpectedly has folded batches");
      return true;
    }
    TORCH_CHECK(batches.size()==1,"Float loss lost its single folded batch");
    for(const auto& batch:batches) {
      auto input=acquire_npu_out(batch.count*float_loss_plan::input_bytes),output=acquire_npu_out(batch.count*float_loss_plan::output_bytes);
      TORCH_CHECK(input->bytes==batch.count*float_loss_plan::input_bytes,"Float frame allocation changed");
      for(size_t k=0;k<batch.count;++k)
        std::memcpy(static_cast<uint8_t*>(input->ptr)+k*float_loss_plan::input_bytes,
                    chunks[batch.first+k].controls.data(),float_loss_plan::input_bytes);
      sync(input);frames.push_back({std::move(input),std::move(output)});
    }
    return true;
  }
  void lower() {
    auto& catalogue=program_stream::catalogue();
    if(direct_cast) {
      auto key=*direct_cast;
      std::replace(key.begin(),key.end(),',','_');
      stream.push_back({engine(),catalogue.submission_key(engine(),"cast_"+key),"--loss-reduce cast,"+*direct_cast});
      return;
    }
    if(direct_div_out()) {
      const auto count=std::to_string(operation.count);
      stream.push_back({engine(),catalogue.submission_key(engine(),"div_out_"+count),"--div-out "+count});
      return;
    }
    if(mean_stream) {
      stream.push_back({engine(),catalogue.submission_key(engine(),mean_stream->key()),mean_stream->args()});
      return;
    }
    if(mse_stream) {
      stream.push_back({engine(),catalogue.submission_key(engine(),mse_stream->key()),mse_stream->args()});
      if(mse_stream->kind==loss_reduce_stream::Kind::Derivative) {
        const loss_reduce_stream::Plan multiply(mse_stream->count,loss_reduce_stream::Kind::Multiply);
        stream.push_back({engine(),catalogue.submission_key(engine(),multiply.key()),multiply.args()});
      }
      return;
    }
    const auto copy=[&](const row_copy::Plan& plan) {
      stream.push_back({"copy",catalogue.submission_key("copy",plan.copy_key()),plan.copy_args()});
    };
    const auto compute=[&](size_t tasks) {
      stream.push_back({engine(),catalogue.submission_key(engine(),"n"+std::to_string(tasks)),"--tasks "+std::to_string(tasks)});
    };
    // One compute stream per op: the kernel loops all frames through an
    // RTP task count (sequential carry modes always take mean_stream or
    // mse_stream above and never reach batched lowering).
    for(const auto& batch:batches) {
      for(const auto& read:batch.reads)copy(read.plan);
      compute(batch.count);
      if(batch.write)copy(batch.write->plan);
      if(batch.write_aux)copy(batch.write_aux->plan);
    }
  }
  bool load_programs(){
    const bool loaded=load_selected_stream(0);
    if(!loaded && operation.mode==float_loss_plan::Mode::LogSigmoid && lazy_debug())
      std::fprintf(stderr,"lazy Float #%lu mode=%u load declined: kernels=%zu streams=%zu\n",
          (unsigned long)order.at(node)->seq,unsigned(operation.mode),selected_kernels.size(),stream.size());
    return loaded;
  }
  bool run_prerequisites(){return true;}
  bool host_objects(){scratch=acquire_npu_out(kScratchBytes);return true;}
  void check_direct_cast_owners() const {
    if(!direct_cast)return;
    if(rows) {
      const auto* tensor=chain_match::tensor_arg(*order.at(node),0);
      TORCH_CHECK(tensor && tensor_view_matches(*tensor,rows->view) && published_rows_current(*tensor,*rows),
          "standalone raster cast unsupported: stale exact source view or owner generation");
      const auto live=capture_row_storage(tensor->storage().unsafeGetStorageImpl());
      TORCH_CHECK(live && live->rows.initialized_c3_word && live->rows.buffer==rows->rows.buffer &&
          live->rows.npu==rows->rows.npu && live->rows.base==rows->rows.base &&
          row_declarations::same_view(live->view,rows->view),
          "standalone raster cast unsupported: changed physical row owner");
    }
    if(bf16_boundary) {
      const auto* tensor=chain_match::tensor_arg(*order.at(node),0);
      TORCH_CHECK(tensor && tensor->is_alias_of(bf16_boundary->first) &&
          compact_device_current(*tensor,reads.at(0).view,bf16_boundary->second),
          "standalone compact cast unsupported: stale exact source view or owner generation");
    }
    for(const auto& [tensor,source]:floats)
      TORCH_CHECK(float_device_current(tensor,source.view,source),
          "standalone narrow unsupported: stale exact Float source view or owner generation");
    if(target_stamp) {
      const auto declared=output_view(node,0,operation.output_argument);
      auto* allocation=allocation_from_tensor(target);
      TORCH_CHECK(declared && tensor_view_matches(target,*declared) && allocation &&
          allocation_matches(target_stamp,*allocation),
          "standalone cast unsupported: stale destination view or owner generation");
    }
  }
  bool bind() {
    check_direct_cast_owners();
    using M=float_loss_plan::Mode;
    auto* destination=operation.mode==M::Narrow && !operation.flat?output_rows->bo:allocation_from_tensor(target)->bo;
    if(direct_cast) {
      auto* source=operation.mode==M::Widen?(rows?rows->rows.npu->bo:allocation_from_tensor(bf16_boundary->first)->bo):
          allocation_from_tensor(floats.at(0).first)->bo;
      targets.push_back({{0,{{source,0}}},{2,{{destination,0}}}});
      return true;
    }
    if(direct_div_out()) {
      auto* source=allocation_from_tensor(floats.at(0).first);
      auto* output=allocation_from_tensor(target);
      TORCH_CHECK(source && source->bytes>=sizeof(uint32_t) && operation.count<=output->bytes/sizeof(uint32_t),
          "Float scalar divide lost its exact output allocation");
      targets.push_back({{0,{{source->bo,0}}},{2,{{destination,0}}}});
      return true;
    }
    if(mean_stream) {
      auto* source=allocation_from_tensor(floats.at(0).first);
      TORCH_CHECK(source && mean_stream->count<=source->bytes/4,"Float mean source lost complete payload");
      reduction_partials=acquire_npu_out(loss_reduce_stream::partials_bytes);
      targets.push_back({{0,{{source->bo,0}}},{2,{{destination,0}}},{3,{{reduction_partials->bo,0}}}});
      return true;
    }
    if(mse_stream) {
      if(operation.mode==M::Bf16Relu) {
        // Each disjoint frame is read by the worker before its result is drained.
        targets.push_back({{0,{{destination,0}}},{2,{{destination,0}}}});
        return true;
      }
      auto* x=allocation_from_tensor(floats.at(0).first);
      using K=loss_reduce_stream::Kind;
      if(mse_stream->kind==K::Abs || mse_stream->kind==K::Sign) {
        TORCH_CHECK(x && size_t(mse_stream->count)<=x->bytes/4,"Float unary payload exceeds its allocation");
        targets.push_back({{0,{{x->bo,0}}},{2,{{destination,0}}}});
        return true;
      }
      auto* y=allocation_from_tensor(floats.at(1).first);
      TORCH_CHECK(x && y && size_t(mse_stream->count)<=std::min(x->bytes,y->bytes)/4,"Float MSE payload exceeds its allocation");
      if(mse_stream->kind==loss_reduce_stream::Kind::Derivative) {
        auto* upstream=allocation_from_tensor(floats.at(2).first);
        TORCH_CHECK(upstream && size_t(mse_stream->count)<=upstream->bytes/4,"Float MSE upstream exceeds its allocation");
        derivative=acquire_npu_out(size_t(mse_stream->count)*4);
        targets.push_back({{0,{{x->bo,0}}},{1,{{y->bo,0}}},{2,{{derivative->bo,0}}}});
        targets.push_back({{0,{{derivative->bo,0}}},{1,{{upstream->bo,0}}},{2,{{destination,0}}}});
      } else {
        targets.push_back({{0,{{x->bo,0}}},{1,{{y->bo,0}}},{2,{{destination,0}}}});
        if(operation.mode==M::Backward)
          targets.back()[3]={{allocation_from_tensor(floats.at(2).first)->bo,0}};
        else if(mse_stream->has_partials()) {
          reduction_partials=acquire_npu_out(loss_reduce_stream::partials_bytes);
          targets.back()[3]={{reduction_partials->bo,0}};
        }
      }
      return true;
    }
    for(size_t i=0;i<batches.size();++i) {
      const auto& batch=batches[i];const auto& frame=frames[i];
      for(size_t j=0;j<batch.reads.size();++j) {
        const auto& read=batch.reads[j];
        auto* source=operation.mode==M::Widen?(rows?rows->rows.npu->bo:allocation_from_tensor(bf16_boundary->first)->bo):
          allocation_from_tensor(floats.at(j).first)->bo;
        targets.push_back({{0,{{source,read.source_offset}}},{2,{{frame.input->bo,read.target_offset}}}});
      }
      targets.push_back({{0,{{frame.input->bo,0}}},{2,{{frame.output->bo,0}}}});
      if(batch.write)targets.push_back({{0,{{frame.output->bo,batch.write->source_offset}}},{2,{{destination,batch.write->target_offset}}}});
      if(batch.write_aux)targets.push_back({{0,{{frame.output->bo,batch.write_aux->source_offset}}},
                                           {2,{{allocation_from_tensor(auxiliary)->bo,batch.write_aux->target_offset}}}});
    }
    return true;
  }
  void results() {
    using M=float_loss_plan::Mode;
    if(direct_cast) {
      check_direct_cast_owners();
    } else {
      for(const auto& [tensor,source]:floats)TORCH_CHECK(float_device_current(tensor,source.view,source),"Float source changed during computation");
      if(bf16_boundary)TORCH_CHECK(compact_device_current(bf16_boundary->first,reads[0].view,bf16_boundary->second),
          "BF16 cast boundary changed during computation");
      if(rows) {
        const auto* tensor=chain_match::tensor_arg(*order.at(node),0);
        TORCH_CHECK(tensor && published_rows_current(*tensor,*rows),"Float cast source changed during computation");
      }
      if(target_stamp)TORCH_CHECK(allocation_matches(target_stamp,*allocation_from_tensor(target)),
          "Float cast target changed during computation");
    }
    if(uint32_t(operation.mode)>=uint32_t(M::Sub)) {
      mark_device_dirty(target);
      if(auxiliary.defined())mark_device_dirty(auxiliary);
      if(fresh_output()) {
        std::vector<at::Tensor> values;values.push_back(std::move(target));
        if(auxiliary.defined())values.push_back(std::move(auxiliary));
        finish_node(*order.at(node),std::move(values));
      } else finish_node(*order.at(node),{});
    } else if(operation.mode==M::Narrow && !operation.flat) {
      const auto& raster=row_output->rows;
      auto value=xdna_empty_like_shape(std::vector<c10::SymInt>(operation.shape.begin(),operation.shape.end()),at::kBFloat16);
      auto published=std::make_shared<XdnaVirtualValue>();
      auto physical=std::make_shared<XdnaConvRows>();
      physical->base=static_cast<const uint16_t*>(output_rows->ptr)+raster.base;
      physical->wp=raster.wp;
      physical->rows=raster.rows;
      physical->strips=raster.strips;
      physical->margin=raster.margin;
      physical->row_stride=raster.row_stride;
      physical->block_stride=raster.block_stride;
      physical->npu=output_rows.get();
      physical->buffer=output_rows;
      physical->zero_padding=true;
      physical->zero_channels=true;
      physical->initialized_c3_word=direct_cast.has_value();
      published->rows=std::move(physical);
      set_virtual_value(value,std::move(published));
      if(fresh_output()) {
        std::vector<at::Tensor> values;values.push_back(std::move(value));
        finish_node(*order.at(node),std::move(values));
      } else {
        publish_out_rows(*order.at(node),std::move(value));
        finish_node(*order.at(node),{});
      }
    } else if((operation.mode==M::Widen || (operation.mode==M::Narrow && operation.flat)) && !fresh_output()) {
      mark_device_dirty(target);finish_node(*order.at(node),{});
    } else {
      mark_device_dirty(target);std::vector<at::Tensor> values;values.push_back(std::move(target));
      finish_node(*order.at(node),std::move(values));
    }
  }
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"Float operation ran outside its original read event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const float_loss_plan::Operation& op,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,op,order,std::move(flow));
}
} // namespace float_loss_exec
