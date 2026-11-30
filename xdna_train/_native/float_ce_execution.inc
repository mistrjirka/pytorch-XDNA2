namespace float_ce_exec {
using namespace chain_exec;
const ExecutorContract contract{"Float CE","npu_float_ce.metadata","npu_float_ce.prepare","npu_float_ce",[]{return true;}};
struct Exec final:ExecBase {
  size_t node;
  float_ce_plan::Operation operation;
  std::optional<float_ce_plan::DirectLogSoftmax> direct;
  std::optional<float_ce_plan::DirectNll> nll;
  struct Source {at::Tensor tensor;step_graph::Tensor view;allocation_version::Stamp version;};
  std::map<size_t,Source> sources;
  std::optional<window_inputs::RowStorage> row_layout;
  std::optional<step_graph::Tensor> row_parent;
  std::optional<PublishedRowSource> rows;
  std::vector<at::Tensor> output;
  std::shared_ptr<Conv3x3wPacked> status;
  Exec(size_t event,float_ce_plan::Operation op,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
    :ExecBase(order,1,float_ce_exec::contract,std::move(flow)),node(event),operation(op) {}
  bool is_nll()const{return operation.mode==float_ce_plan::Mode::NllForward || operation.mode==float_ce_plan::Mode::NllBackward;}
  bool prepare_metadata()override {
    try {
      direct=float_ce_plan::direct_log_softmax(operation);
      nll=float_ce_plan::direct_nll(operation);
      // The legacy frames required <=128 classes, <=4096 rows and, for
      // BF16, word-aligned unweighted rows. Every such case fits direct.
      return direct.has_value() || nll.has_value();
    }
    catch(const std::invalid_argument&){return false;}
    catch(const std::overflow_error&){return false;}
  }
  void declare_values(row_declarations::Table& table)const override {
    if(!operation.bf16 || operation.mode!=float_ce_plan::Mode::LogSoftmaxBackward)return;
    if(auto view=output_view(node,0)) {
      // The CE scatter writes the original rank-two layout into the tensor
      // BO. A compact-image consumer may read it in the same logical order.
      const size_t bytes=operation.rows*operation.classes*sizeof(uint16_t);
      table.declare_canonical({node,0},{*view,bytes});
    }
  }
  void declare_input_formats(row_declarations::Table& table) const override {
    if(operation.mode==float_ce_plan::Mode::LogSoftmaxBackward)
      for(size_t arg:{0u,1u})if(const auto* read=provenance->read(node,arg))
        table.accept_input(node,read->argument,row_declarations::Formats::Planar);
  }
  void require_saved_sources(SavedSources& store,size_t consumer,size_t)const override {
    if(!row_layout)return;
    if(const auto* read=provenance->read(node,0);read && read->producer)
      if(auto index=provenance->output(*read))store.require(row_declarations::Output{*read->producer,*index},consumer);
  }
  RowRecipe snapshot_row_recipe() override {
    return row_recipe(*this,&Exec::row_parent,&Exec::row_layout,&Exec::direct,&Exec::nll);
  }
  void plan_row_handoffs(const row_declarations::Table& table)override {
    if(operation.bf16 && operation.mode==float_ce_plan::Mode::LogSoftmax) {
      const auto* read=provenance->read(node,0);
      bool row_described=false;
      const auto accept=[&](const step_graph::Tensor& parent,const window_inputs::RowStorage& layout) {
        if(!read || !parent.xdna || parent.dtype!="BFloat16" || parent.offset || parent.sizes.size()!=4 ||
            !step_graph::contiguous(parent) || parent.sizes[0]!=int64_t(operation.rows) ||
            parent.sizes[1]<=0 || parent.sizes[1]%2 || parent.sizes[2]<=0 || parent.sizes[3]<=0 ||
            parent.sizes[1]>int64_t(operation.classes) || parent.sizes[2]>int64_t(operation.classes) ||
            parent.sizes[3]>int64_t(operation.classes) ||
            parent.sizes[1]*parent.sizes[2]*parent.sizes[3]!=int64_t(operation.classes))return;
        std::array<int64_t,4> shape{parent.sizes[0],parent.sizes[1],parent.sizes[2],parent.sizes[3]};
        try {
          if(!direct || !direct->use_raster(shape,layout))return;
          row_parent=parent;row_layout=layout;
        } catch(const std::invalid_argument&) {row_parent.reset();row_layout.reset();}
      };
      if(read && read->producer) {
        if(auto index=provenance->output(*read))
          if(const auto* entry=table.entry(row_declarations::Output{*read->producer,*index}))
            if(const auto* declaration=std::get_if<row_declarations::Declaration>(entry)) {
              row_described=true;accept(declaration->view,declaration->value.rows);
            }
      } else if(read) {
        if(const auto* input=chain_match::tensor_arg(*order.at(node),0))
          if(auto ready=capture_row_storage(input->storage().unsafeGetStorageImpl())) {
            row_described=true;
            if(auto layout=describe_row_storage(ready->rows))accept(ready->view,*layout);
          }
      }
      // A known row owner cannot be reinterpreted as an ordinary BF16 BO.
      if(row_described && !row_layout)
        throw std::invalid_argument("direct BF16 CE raster requires one word-aligned fitted plane");
    }
    const auto& cat=program_stream::catalogue();
    program_stages.emplace_back(nll?cat.select_handler("float_ce_nll",nll->indexed?"indexed":"fitted").needs:cat.select_handler("float_ce_log",direct->sweeps()?"sweeps":"rows").needs);
  }
  std::set<size_t> nll_arguments() const {
    if(!nll)return {};
    std::set<size_t> args{0,nll->label()};
    if(operation.weighted)args.insert(nll->weight());
    if(nll->backward())args.insert(6);
    return args;
  }
  bool sources_ready() const override {
    for(auto arg:nll_arguments())
      if(const auto* read=provenance->read(node,arg);read && producer_fell_back(*read) &&
          !(arg==0 && operation.literal_gradient_producer==read->producer))
        return skip("NLL source producer fell back");
    if(direct)for(size_t arg=0;arg<(direct->backward?2u:1u);++arg)
      if(const auto* read=provenance->read(node,arg);read && producer_fell_back(*read))
        return skip("Float CE source producer fell back");
    return true;
  }
  bool prepare_data() {
    auto arguments=nll_arguments();
    if(direct) {
      arguments.insert(0);
      if(direct->backward)arguments.insert(1);
    }
    for(const auto argument:arguments) {
      const auto* read=provenance->read(node,argument);
      const auto* tensor=chain_match::tensor_arg(*order.at(node),argument);
      TORCH_CHECK(read && tensor && tensor_view_matches(*tensor,read->view) && !tensor->is_neg() && !tensor->is_conj(),
          "Float CE operand changed");
      if(argument==0 && row_layout) {
        TORCH_CHECK(size_t(tensor->numel())*tensor->element_size()==tensor->storage().nbytes(),
            "BF16 CE row view is not its whole storage");
        if(read->producer && saved_sources)if(auto index=provenance->output(*read))
          if(const auto* saved=saved_sources->find(row_declarations::Output{*read->producer,*index}))
            if(const auto* value=std::get_if<PublishedRowSource>(saved))rows=*value;
        if(!rows)rows=capture_row_storage(tensor->storage().unsafeGetStorageImpl());
        const auto actual=rows?describe_row_storage(rows->rows):std::nullopt;
        TORCH_CHECK(actual && row_parent && row_copy::same(*actual,*row_layout) &&
            row_declarations::same_view(rows->view,*row_parent) && published_rows_current(*tensor,*rows),
            "BF16 CE completed row source changed");
        continue;
      }
      auto* allocation=allocation_from_tensor(*tensor);
      TORCH_CHECK(allocation && allocation->bo && tensor->storage_offset()==0 && tensor->is_contiguous() &&
          size_t(tensor->numel())*tensor->element_size()==tensor->storage().nbytes() &&
          tensor->storage().nbytes()<=allocation->bytes && !allocation->pending_value.load(std::memory_order_acquire) &&
          !virtual_value_of(*tensor),"Float CE source is not its complete device allocation");
      {
        std::lock_guard<std::mutex> guard(allocation->pending_mutex);
        TORCH_CHECK(!allocation->pending_host_write,"Float CE source has pending host work");
      }
      if(read->producer) {
        TORCH_CHECK(order.at(*read->producer)->done,"Float CE producer has not completed");
        if(argument==0 && operation.literal_gradient_producer==read->producer &&
            allocation->coherency==XdnaCoherency::HostDirty) {
          TORCH_CHECK(shim_bo_sync_to_device(allocation->bo)==0,"Float CE literal scalar sync failed: ",shim_last_error());
          allocation->coherency=XdnaCoherency::Clean;
        }
        TORCH_CHECK(allocation->coherency!=XdnaCoherency::HostDirty,"Float CE internal source is host dirty");
      } else {
        TORCH_CHECK(!read->view.pending,"Float CE boundary became pending");
        ensure_device_current(*tensor);
      }
      sources.emplace(argument,Source{*tensor,read->view,allocation_stamp(*allocation)});
    }
    const auto& meta=order.at(node)->out_meta;
    for(const auto& m:meta) {
      TORCH_CHECK(m.defined && m.alias_arg<0 && m.dtype==(operation.bf16?at::kBFloat16:at::kFloat),"CE output metadata changed");
      output.push_back(xdna_empty_like_shape(std::vector<c10::SymInt>(m.sizes.begin(),m.sizes.end()),m.dtype));
      prepare_npu_output(output.back());
    }
    if(is_nll())status=acquire_npu_out(4);
    return true;
  }
  void lower() {
    auto& catalogue=program_stream::catalogue();
    if(nll) {
      stream.push_back({"float_ce_nll",catalogue.submission_key("float_ce_nll",nll->key()),nll->args()});
      return;
    }
    if(direct) {
      // One stream, including fitted raster: the emitter tiles at the
      // 64 shim iteration and 4×256 queue bounds, not at sample boundaries.
      stream.push_back({"float_ce_log",catalogue.submission_key("float_ce_log",direct->key()),direct->args()});
      return;
    }
    TORCH_CHECK(false,"Float CE lost its declared stream");
  }
  bool load_programs(){return load_selected_stream(0);}
  bool run_prerequisites(){return true;}
  bool host_objects(){
    const size_t need=nll?nll->scratch_bytes():direct && direct->sweeps()?direct->scratch_bytes():0;
    scratch=acquire_npu_out(std::max(size_t(kScratchBytes),need));
    return true;
  }
  bool bind() {
    if(nll) {
      const auto bo=[&](size_t arg){return allocation_from_tensor(sources.at(arg).tensor)->bo;};
      const auto out=[&](size_t index){return allocation_from_tensor(output.at(index))->bo;};
      auto* weights=operation.weighted?bo(nll->weight()):status->bo;
      auto* total=nll->backward()?bo(6):status->bo;
      targets.push_back({{0,{{bo(0),0}}}, {1,{{bo(nll->label()),0},{weights,0},{total,0}}},
        {2,{{out(0),0},{nll->backward()?status->bo:out(1),0},{status->bo,0}}}});
      if(nll->indexed)targets.back().emplace(3,std::vector<chain_exec::Target>{{scratch->bo,0}});
      return true;
    }
    if(direct) {
      auto* src=rows?nullptr:allocation_from_tensor(sources.at(0).tensor);
      auto* dst=allocation_from_tensor(output.at(0));
      const auto bytes=direct->geometry.rows*direct->geometry.row_bytes();
      TORCH_CHECK((rows || (src && bytes<=src->bytes)) && dst && bytes<=dst->bytes,"CE direct payload no longer fits");
      targets.push_back({{0,{{rows?rows->rows.npu->bo:src->bo,0}}},{2,{{dst->bo,0}}}});
      if(direct->backward) {
        const auto* log=allocation_from_tensor(sources.at(1).tensor);
        TORCH_CHECK(log && bytes<=log->bytes,"CE direct saved logits no longer fit");
        targets.back().emplace(1,std::vector<chain_exec::Target>{{log->bo,0}});
      }
      if(direct->sweeps())targets.back().emplace(3,std::vector<chain_exec::Target>{{scratch->bo,0}});
      return true;
    }
    TORCH_CHECK(false,"Float CE lost its declared binding");
  }
  void results() {
    if(rows) {
      const auto* input=chain_match::tensor_arg(*order.at(node),0);
      TORCH_CHECK(input && published_rows_current(*input,*rows),"BF16 CE row source changed during computation");
    }
    for(const auto& [arg,source]:sources)TORCH_CHECK(tensor_view_matches(source.tensor,source.view) &&
        allocation_matches(std::optional<allocation_version::Stamp>{source.version},*allocation_from_tensor(source.tensor)),
        "Float CE source changed during computation");
    if(is_nll()) {
      // Only the device-generated validity flag crosses this scalar boundary;
      // neither labels nor loss/gradient values are copied to host.
      TORCH_CHECK(shim_bo_sync_from_device(status->bo)==0,"Float CE status sync failed: ",shim_last_error());
      uint32_t invalid=0;std::memcpy(&invalid,status->ptr,4);
      TORCH_CHECK(!invalid,"NLL target is out of bounds");
    }
    for(auto& t:output)mark_device_dirty(t);
    finish_node(*order.at(node),std::move(output));
  }
  bool run()override {
    TORCH_CHECK(read_event && *read_event==node,"Float CE ran outside its original event");
    return execution_pipeline::run(*this);
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const float_ce_plan::Operation& op,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,op,order,std::move(flow));
}
} // namespace float_ce_exec
