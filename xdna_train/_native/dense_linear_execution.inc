// BO bindings shared by the captured dense stages. The caller must prove
// producer/version ownership and retain these owners through the submission.
namespace dense_linear_exec {
inline program_stream::WindowSelectors window_mode(std::string_view field) {
  program_stream::WindowSelectors selectors{};
  selectors[program_stream::selector_index(field)]=1;
  return selectors;
}
struct Buffer {
  std::shared_ptr<Conv3x3wPacked> owner;
  uint64_t offset = 0;

  void validate(int64_t span) const {
    TORCH_CHECK(owner && owner->bo && span > 0 && offset % 4 == 0 && offset <= owner->bytes &&
        uint64_t(span) <= owner->bytes - offset, "dense stream has no complete aligned buffer");
  }
};

// Compute the origin and sample stride from the stamped published raster,
// not from a flattened tensor's logical strides or a shifted sub-BO.
inline std::optional<std::pair<dense_linear::FoldWorker, Buffer>> bind_fold_source(
    const at::Tensor& tensor, const chain_exec::PublishedRowSource& published, const dense_linear::WeightLayout& state) {
  if (!chain_exec::published_rows_current(tensor, published) || published.view.sizes.size() != 4) return std::nullopt;
  const auto rows = chain_exec::describe_row_storage(published.rows);
  if (!rows || !published.rows.buffer) return std::nullopt;
  const auto& s = published.view.sizes;
  if (rows->row_stride < s[1]) return std::nullopt;  // multiple channel planes are not affine
  try {
    const std::array<int64_t,4> shape{s[0], s[1], s[2], s[3]};
    const auto origin = row_copy::pixel(*rows, shape, 0, 0, 0, 0) / 2;
    const auto sample_stride = adam_layout::layout_product(
        adam_layout::layout_sum(s[2], 2), adam_layout::layout_product(rows->wp, rows->row_stride));
    dense_linear::FoldWorker recipe{s[0], s[1], s[2], s[3], rows->row_stride, rows->wp,
        sample_stride, origin, int64_t(rows->bytes / 2), state, false, false};
    recipe.validate();
    return std::pair{std::move(recipe), Buffer{std::shared_ptr<Conv3x3wPacked>(published.rows.buffer, published.rows.npu), 0}};
  } catch (const std::invalid_argument&) { return std::nullopt; }
    catch (const std::overflow_error&) { return std::nullopt; }
}

inline void append_fold(const dense_linear::FoldWorker& recipe, const Buffer& image, const Buffer& samples,
                        chain_exec::StreamList& streams, std::vector<chain_exec::Targets>& targets) {
  recipe.validate();
  image.validate(adam_layout::layout_product(recipe.extent, 2));
  samples.validate(dense_linear::SampleRows{recipe.batch, recipe.state.k_padded}.bytes());
  TORCH_CHECK(image.offset == 0 && image.owner->bo != samples.owner->bo,
              "fold worker requires an unshifted image BO and a distinct sample buffer");
  const auto& from = recipe.inverse ? samples : image;
  const auto& to = recipe.inverse ? image : samples;
  streams.push_back({"conv3x3w", program_stream::catalogue().submission_key("conv3x3w", recipe.key()), recipe.args(), window_mode("fold_worker")});
  targets.push_back({{0, {{from.owner->bo, from.offset}}}, {2, {{to.owner->bo, to.offset}}}});
}

inline void append_contraction(const dense_linear::Plan& recipe, const Buffer& x, const Buffer& weights,
                               const Buffer& c, chain_exec::StreamList& streams,
                               std::vector<chain_exec::Targets>& targets) {
  x.validate(recipe.activation_bytes());
  weights.validate(recipe.weight_bytes());
  c.validate(recipe.output_bytes());
  TORCH_CHECK(c.owner->bo != x.owner->bo && c.owner->bo != weights.owner->bo,
              "dense contraction requires a fresh output buffer");
  streams.push_back({"conv3x3w", program_stream::catalogue().submission_key("conv3x3w", recipe.key()), recipe.args(), window_mode("dense")});
  targets.push_back({{0, {{x.owner->bo, x.offset}}}, {1, {{weights.owner->bo, weights.offset}}}, {2, {{c.owner->bo, c.offset}}}});
}

// One stream reads X and dY for both outputs. The selected root's physical
// K includes projection holes; the sample publisher has already zeroed them.
inline void append_dw(int64_t batch, const dense_linear::WeightLayout& weights, const Buffer& x, const Buffer& dy,
                      const Buffer& g, const std::optional<Buffer>& bias, bool interleaved,
                      chain_exec::StreamList& streams, std::vector<chain_exec::Targets>& targets) {
  const dw_stream::Map1x1 recipe{batch, weights.k_padded, weights.o, weights.panel_channels()};
  x.validate(dense_linear::SampleRows{batch, weights.k_padded}.bytes());
  dy.validate(dense_linear::SampleRows{batch, weights.o_padded}.bytes());
  g.validate(interleaved ? weights.state_bytes() : adam_layout::layout_product(weights.chunks, 2048));
  TORCH_CHECK(g.owner->bo != x.owner->bo && g.owner->bo != dy.owner->bo,
              "dense dW requires a non-overlapping coefficient destination");
  chain_exec::Targets bindings{{0, {{x.owner->bo, x.offset}}}, {1, {{dy.owner->bo, dy.offset}}},
                               {2, {{g.owner->bo, g.offset}}}};
  if (bias) {
    bias->validate(dw_stream::BiasSum(weights.o).output_bytes());
    TORCH_CHECK(bias->owner->bo != x.owner->bo && bias->owner->bo != dy.owner->bo && bias->owner->bo != g.owner->bo,
                "dense dbias requires a separate padded destination");
    bindings.emplace(3, std::vector<chain_exec::Target>{{bias->owner->bo, bias->offset}});
  }
  const auto pass = dw_stream::describe(recipe, interleaved, bias.has_value());
  streams.push_back({"conv3x3w_dw", program_stream::catalogue().submission_key("conv3x3w_dw", pass.first), pass.second, {}});
  targets.push_back(std::move(bindings));
}

inline void append_column_sum(const float_loss_plan::Bf16ColumnSumStream& recipe, const Buffer& dy,
                              const Buffer& bias, chain_exec::StreamList& streams,
                              std::vector<chain_exec::Targets>& targets) {
  dy.validate(adam_layout::layout_sum(recipe.source_offset, recipe.source_bytes()));
  bias.validate(recipe.destination_bytes());
  TORCH_CHECK(bias.owner->bo != dy.owner->bo, "bias reduction requires a fresh destination");
  streams.push_back({"float_loss", program_stream::catalogue().submission_key("float_loss", recipe.key()), recipe.args(), {}});
  targets.push_back({{0, {{dy.owner->bo, dy.offset + recipe.source_offset}}}, {2, {{bias.owner->bo, bias.offset}}}});
}

// Adam's last worker round reads up to 31 storage-only chunks. Keep
// those words zero without clearing the coefficient matrix on the host.
inline Buffer compact_gradient_buffer(const dense_linear::WeightLayout& weight) {
  const auto active=adam_layout::layout_product(weight.chunks,2048);
  const auto bytes=adam_layout::layout_product(weight.state_chunks(),2048);
  Buffer out{acquire_npu_out_fresh(bytes)};
  if(bytes>active) {
    std::memset(static_cast<uint8_t*>(out.owner->ptr)+active,0,bytes-active);
    TORCH_CHECK(shim_bo_sync_to_device(out.owner->sub(active,bytes-active))==0,"cannot initialize dense G worker padding");
  }
  return out;
}

struct BackwardBuffers {
  std::optional<Buffer> g, bias;

  // The event executor retains this object until the selected submission
  // completes, then publishes present buffers at output indices 0 and 1.
  static BackwardBuffers lower(int64_t batch, const dense_linear::WeightLayout& root, const std::optional<Buffer>& x,
                               const Buffer& dy, bool need_weight, bool need_bias,
                               chain_exec::StreamList& streams, std::vector<chain_exec::Targets>& targets,
                               std::optional<Buffer> bias_destination={}) {
    BackwardBuffers outputs;
    if (need_bias) outputs.bias = bias_destination ? *bias_destination : Buffer{acquire_npu_out(dw_stream::BiasSum(root.o).output_bytes())};
    if (need_weight) {
      TORCH_CHECK(x, "dense dW requires the actual activation BO of this event");
      outputs.g = compact_gradient_buffer(root);
      append_dw(batch, root, *x, dy, *outputs.g, outputs.bias, false, streams, targets);
    } else if (need_bias) {
      // No X read, and importantly no extra dY read when dW was requested.
      // Include the physical final 64-lane plane and allocate for its
      // complete output. Publication exposes only the first root.o lanes.
      const auto recipe = float_loss_plan::Bf16ColumnSumStream(dense_linear::SampleRows{batch, root.o_padded});
      append_column_sum(recipe, dy, *outputs.bias, streams, targets);
    }
    return outputs;
  }
};

inline void append_gradient_add(const float_loss_plan::Bf16AddStream& recipe, const Buffer& left, const Buffer& right,
                                const Buffer& c, chain_exec::StreamList& streams,
                                std::vector<chain_exec::Targets>& targets) {
  left.validate(recipe.bytes());
  right.validate(recipe.bytes());
  c.validate(recipe.bytes());
  TORCH_CHECK(c.owner->bo != left.owner->bo && c.owner->bo != right.owner->bo,
              "dense BF16 gradient add needs a fresh physical destination");
  streams.push_back({"float_loss", program_stream::catalogue().submission_key("float_loss", recipe.key()), recipe.args(), {}});
  targets.push_back({{0, {{left.owner->bo, left.offset}}}, {1, {{right.owner->bo, right.offset}}}, {2, {{c.owner->bo, c.offset}}}});
}
inline void append_pack(const dense_linear::Plan& plan, const Buffer& state, const Buffer& packed,
                        const std::optional<Buffer>& bias, int bias_format,
                        chain_exec::StreamList& streams, std::vector<chain_exec::Targets>& targets,
                        bool bias_only=false) {
  if(!bias_only) state.validate(plan.weight.state_bytes());
  packed.validate(plan.weight_bytes());
  TORCH_CHECK(plan.bias==bool(bias) && (bias ? bias_format==1 || bias_format==2 : bias_format==0),
              "dense pack bias has no proven physical format");
  const auto n=[](int64_t v){return std::to_string(v);};
  std::string key="dense_pack_k"+n(plan.weight.k_padded)+"_o"+n(plan.weight.o_padded)+"_t"+n(plan.transpose())+"_j"+n(plan.bias);
  std::string args="--dense-pack-k "+n(plan.weight.k_padded)+" --dense-pack-o "+n(plan.weight.o_padded)+
      " --dense-pack-transpose "+n(plan.transpose())+" --dense-pack-bias "+n(plan.bias);
  chain_exec::Targets target{{2,{{packed.owner->bo,packed.offset}}}};
  if(!bias_only) target[0].push_back({state.owner->bo,state.offset});
  if(bias) {
    const auto count=bias_format==1?dense_linear::round_up(plan.weight.o,2)*2:
        dense_linear::ceil_div(plan.weight.o,adam_layout::kChunk)*adam_layout::kInObj*2;
    bias->validate(count);
    key+="_f"+n(bias_format)+"_v"+n(plan.weight.o);
    args+=" --dense-pack-bias-format "+n(bias_format)+" --dense-pack-bias-values "+n(plan.weight.o);
    target[1].push_back({bias->owner->bo,bias->offset});
  }
  key+="_p"+n(plan.weight.panel_channels());
  args+=" --dense-pack-panel "+n(plan.weight.panel_channels());
  if(bias_only) {
    TORCH_CHECK(bias && !plan.transpose(),"bias-only pack requires a forward bias");
    key+="_bonly";
    args+=" --dense-pack-bias-only 1";
  }
  streams.push_back({"adam",program_stream::catalogue().submission_key("adam",key),args,{}});
  targets.push_back(std::move(target));
}

// A sample result is reusable without materialization. External consumers
// can request its exact logical tensor through the ordinary deferred owner.
inline std::atomic<uint64_t> dense_pack_rebuilds{0};

struct SampleValue final : deferred_jobs::DeviceValue {
  Buffer buffer;
  dense_linear::SampleRows rows;
  std::optional<pixel_columns::Layout> fold;
  allocation_version::Stamp stamp;
  SampleValue(Buffer b,dense_linear::SampleRows r,std::optional<pixel_columns::Layout> f, allocation_version::Stamp s)
      :buffer(std::move(b)),rows(r),fold(f),stamp(std::move(s)) {}
  bool retain_after_host_read() const noexcept override { return true; }
};

inline std::shared_ptr<const SampleValue> sample_value(const at::Tensor& tensor) {
  auto* a=allocation_from_tensor(tensor);
  if (!a || !tensor.is_contiguous() || tensor.storage_offset()) return {};
  std::shared_ptr<DeferredHostJob> job;
  {std::lock_guard<std::mutex> lock(a->pending_mutex);job=a->pending_host_write;}
  if(!job)return {};
  return job->borrow_device_value<SampleValue>([&](const auto& value) {
    return allocation_matches(value.stamp,*a);
  });
}

inline const chain_exec::ExecutorContract contract{"dense Linear","npu_dense_linear.metadata","npu_dense_linear.prepare","npu_dense_linear",[]{return true;}};

inline Buffer borrow_allocation(const at::Tensor& tensor) {
  auto* a=allocation_from_tensor(tensor);
  auto hold=std::shared_ptr<Conv3x3wPacked>(new Conv3x3wPacked,[tensor](Conv3x3wPacked* p){delete p;});
  hold->bo=a->bo; hold->ptr=a->mapped; hold->bytes=a->bytes;
  return {std::move(hold),0};
}

inline std::optional<Buffer> compact_device(const at::Tensor& t) {
  if(t.scalar_type()!=at::kBFloat16 || !t.is_contiguous() || t.storage_offset() || t.is_neg() || t.is_conj())return {};
  auto* a=allocation_from_tensor(t);
  if(!a || !a->bo || a->pending_value.load(std::memory_order_acquire) || virtual_value_of(t))return {};
  if(has_unresolved_host_value(*a))return {};
  ensure_device_current(t);
  return borrow_allocation(t);
}
inline Buffer append_sample_stream(const dense_linear::SampleStream& recipe,const Buffer& input,
    chain_exec::StreamList& stream,std::vector<chain_exec::Targets>& targets,std::optional<Buffer> destination={}) {
  input.validate(recipe.inverse?recipe.sample_bytes():recipe.plain_bytes());
  const auto bytes=recipe.inverse?recipe.plain_bytes():recipe.sample_bytes();
  Buffer output=destination?*destination:Buffer{acquire_npu_out_fresh(bytes)};
  output.validate(bytes);
  TORCH_CHECK(!output.offset && output.owner->bo!=input.owner->bo,"dense sample transport requires nonaliased unshifted output");
  stream.push_back({"conv3x3w",program_stream::catalogue().submission_key("conv3x3w",recipe.key()),
      recipe.args(),window_mode("sample_stream")});
  targets.push_back({{0,{{input.owner->bo,input.offset}}},{2,{{output.owner->bo,0}}}});
  return output;
}
inline std::optional<Buffer> import_samples(const at::Tensor& tensor,const dense_linear::Logical& op,
    const dense_linear::WeightLayout& weight,bool dy, chain_exec::StreamList& stream,std::vector<chain_exec::Targets>& targets) {
  const auto channels=dy?weight.o_padded:weight.k_padded;
  const auto fold=dy?std::nullopt:weight.fold;
  if(auto v=sample_value(tensor);v && (fold?v->fold && fold->same(*v->fold):!v->fold) &&
      v->rows.batch==op.batch && v->rows.channels==channels)return v->buffer;
  const auto& logical_shape=dy?op.result:op.shape;
  if(tensor.sizes().vec()!=logical_shape || tensor.scalar_type()!=at::kBFloat16 ||
     !tensor.is_contiguous() || tensor.is_neg() || tensor.is_conj())return {};
  const auto source=chain_exec::capture_row_storage(tensor.storage().unsafeGetStorageImpl());
  const bool image=!dy && op.weight.fold.has_value();
  if(source) {
    // A flattened [B,C] alias of a singleton raster has the same column
    // order. Its compact PyTorch strides do not describe the backing BO.
    const std::vector<int64_t> singleton{op.batch,dy?weight.o:weight.k,1,1};
    const auto& shape=image?op.shape:singleton;
    const auto c=shape[1], h=shape[2], w=shape[3];
    const auto hw=adam_layout::layout_product(h,w);
    const auto chw=adam_layout::layout_product(c,hw);
    if(source->view.sizes!=shape || !output_storage::same_element_offsets(
           shape,source->view.strides,std::array<int64_t,4>{chw,hw,w,1}) ||
       source->view.offset!=0 || tensor.storage_offset()!=source->view.offset ||
       !chain_exec::published_rows_current(tensor,*source))return {};
    const auto rows=chain_exec::describe_row_storage(source->rows);
    const auto raster_rows=adam_layout::layout_product(op.batch,
        adam_layout::layout_product(adam_layout::layout_sum(h,2),adam_layout::layout_sum(w,2)));
    if(!rows || rows->strips!=1 || rows->bytes%2 || rows->rows!=raster_rows)return {};
    const bool direct=image?fold && op.weight.fold->same(*fold):!fold;
    if(direct) {
      const auto recipe=dense_linear::SampleStream::raster(op.batch,c,h,w,channels,
          rows->wp,rows->row_stride,rows->block_stride,rows->base,rows->bytes/2,false);
      return append_sample_stream(recipe,{std::shared_ptr<Conv3x3wPacked>(source->rows.buffer, source->rows.npu)},stream,targets);
    }
    if(!image)return {};
    auto binding=bind_fold_source(tensor,*source,weight);
    if(!binding)return {};
    Buffer target{acquire_npu_out_fresh(dense_linear::SampleRows{op.batch,channels}.bytes())};
    append_fold(binding->first,binding->second,target,stream,targets);
    return target;
  }
  if(image)return {};
  if(fold)return {};
  auto plain=compact_device(tensor);
  if(!plain)return {};
  return append_sample_stream(dense_linear::SampleStream::compact(op.batch,dy?weight.o:weight.k,channels,false),
      *plain,stream,targets);
}

inline Buffer append_parameter_ingress(const dense_linear::WeightLayout& weight,const Buffer& source,
    chain_exec::StreamList& stream,std::vector<chain_exec::Targets>& targets) {
  const dense_state_ingress::Recipe recipe{weight,dense_state_ingress::Mode::ParameterOnly};
  Buffer state{acquire_npu_out_fresh(recipe.state_bytes())};
  recipe.validate({dense_state_ingress::Span{source.owner->bo,int64_t(source.offset),int64_t(source.owner->bytes)}, {}, {}},
      {state.owner->bo,0,int64_t(state.owner->bytes)});
  stream.push_back({"adam",program_stream::catalogue().submission_key("adam",recipe.key()),recipe.args(),{}});
  targets.push_back({{0,{{source.owner->bo,source.offset}}},{2,{{state.owner->bo,0}}}});
  return state;
}

struct Exec final:chain_exec::ExecBase {
  size_t node;
  dense_linear::Logical logical;
  dense_linear::WeightLayout weight;
  // Set by plan_row_handoffs: an ordinary [B,C] result published as 1x1-grid rows.
  std::optional<chain_exec::Grid> row_grid;
  Exec(size_t event,const dense_linear::Logical& op,const std::vector<std::shared_ptr<DeferredNode>>& ordering,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(ordering,1,dense_linear_exec::contract,std::move(flow)),node(event),logical(op),weight(op.weight) {}
  std::optional<chain_exec::Grid> folded_dx_grid() const {
    if(logical.direction!=dense_linear::Direction::InputGradient || !logical.weight.fold)return std::nullopt;
    const auto& s=logical.shape;
    return chain_exec::Grid(s[0],s[2],s[3]);
  }
  // An ordinary [B,C] result goes to its readers' row format when they all
  // accept rows (the window ops on its 1x1 grid). Planar-only readers keep
  // the compact result. Folded dX is always a raster (folded_dx_grid).
  std::optional<chain_exec::Grid> ordinary_row_grid(const row_declarations::Table& table) const {
    using row_declarations::Formats;
    const auto& shape=logical.output_shape();
    if(folded_dx_grid() || shape.size()!=2 ||
       row_declarations::intersect(table.accepted_output({node,0}),Formats::Raster)==Formats::None)return std::nullopt;
    chain_exec::Grid grid(shape[0],1,1);
    if(grid.groups>chain_exec::R::kMaxGroups)return std::nullopt;
    return grid;
  }
  std::optional<chain_exec::Grid> output_grid() const { return row_grid?row_grid:folded_dx_grid(); }
  int64_t output_channels() const { return logical.output_shape()[1]; }
  window_inputs::RowStorage folded_dx_layout(const chain_exec::Grid& grid) const {
    const auto c=output_channels();
    const auto bytes=adam_layout::layout_product(int64_t(grid.dbytes(c)),grid.blocks(c));
    return grid.row_storage(c,bytes);
  }
  void plan_row_handoffs(const row_declarations::Table& table) override { row_grid=ordinary_row_grid(table); }
  RowRecipe snapshot_row_recipe() override { return row_recipe(*this,&Exec::row_grid); }
  void declare_values(row_declarations::Table& table) const override {
    const auto view=output_view(node,0);
    if(!view)return;
    auto grid=folded_dx_grid();
    if(!grid)grid=ordinary_row_grid(table);
    if(grid) {
      table.declare({node,0},{*view,{node,folded_dx_layout(*grid),size_t(grid->blocks(output_channels())),
          forward_row_values::Identity{}}});
    } else if(logical.direction==dense_linear::Direction::Forward && view->dtype=="BFloat16" &&
              view->sizes==logical.output_shape()) {
      if(auto bytes=float_device_layout::compact_bytes(*view)) table.declare_canonical({node,0},{*view,*bytes});
    }
  }
  bool prepare_metadata() override {
    const auto* w=provenance->read(node,3);
    if (!w) return false;
    if (w->view.field_root && w->view.field_root->dense_k)
      weight=std::get<state_fields::Dense>(state_field_reads::root_order(*w->view.field_root));
    else if(logical.selected) weight=*logical.selected;
    const auto& cat=program_stream::catalogue();
    program_stages.emplace_back(cat.select("conv3x3w",window_mode("sample_stream")).needs,true);
    program_stages.emplace_back(cat.select("conv3x3w",window_mode("fold_worker")).needs,true);
    const auto adam=cat.select("adam",std::nullopt).needs;
    program_stages.emplace_back(adam,true,cat.submission_key("adam","dense_ingress_"));
    program_stages.emplace_back(adam,true,cat.submission_key("adam","dense_pack_"));
    program_stages.emplace_back(cat.select("conv3x3w",window_mode("dense")).needs);
    program_stages.emplace_back(cat.select("conv3x3w",window_mode("sample_stream")).needs,true);
    if(logical.weight.fold && logical.direction==dense_linear::Direction::InputGradient)
      program_stages.emplace_back(cat.select("conv3x3w",window_mode("fold_worker")).needs,true);
    return true;
  }
  bool run() override {
    TORCH_CHECK(read_event && *read_event==node,"dense Linear ran outside its original event");
    const auto* x=chain_match::tensor_arg(*order[node],0);
    const auto* w=chain_match::tensor_arg(*order[node],1);
    const auto* b=chain_match::tensor_arg(*order[node],2);
    if(!x || !w || bool(b)!=logical.bias) return skip("missing dense operands");
    const auto owner=adam_engine::state_field_input(*w);
    if(owner && (owner->field!=state_fields::Field::Parameter || !state_fields::same_order(owner->order,weight)))
      return skip("completed weight uses another physical order");
    auto* wa=allocation_from_tensor(*w);
    std::shared_ptr<Conv3x3wPacked> cached_p, cold_pack;
    bool first_version=false;
    if(!owner) {
      std::lock_guard<std::mutex> lock(wa->packed_mutex);
      first_version=!wa->dense_first_stamp || allocation_matches(wa->dense_first_stamp,*wa);
      if(!first_version) {
        wa->dense_cold_f.reset(); wa->dense_cold_d.reset();
      }
      if(wa->dense_p_order && wa->dense_p_order->same_order(weight) && allocation_matches(wa->dense_p_stamp,*wa)) {
        cached_p=wa->dense_p;
        if(first_version) cold_pack=logical.direction==dense_linear::Direction::InputGradient ? wa->dense_cold_d :
            logical.bias==wa->dense_cold_bias ? wa->dense_cold_f : nullptr;
      }
    }
    const auto initial=owner || cached_p ? std::nullopt : compact_device(*w);
    if(!owner && !cached_p && !initial)return skip("no completed Dense P or compact coefficient owner");
    const auto version=allocation_stamp(*wa);
    const dense_linear::Plan plan(logical.batch,weight,logical.direction,logical.bias);
    const auto samples=import_samples(*x,logical,weight,plan.transpose(),stream,targets);
    if(!samples)return skip("no compatible device sample/image owner");
    std::optional<Buffer> bias;
    int format=0;
    if(b) {
      const auto field=adam_engine::state_field_input(*b);
      if(field && field->field==state_fields::Field::Parameter && std::holds_alternative<state_fields::Flat>(field->order)) {
        bias=Buffer{field->state,uint64_t(field->first)*adam_layout::kInObj*2};format=2;
      } else {
        auto* a=allocation_from_tensor(*b);
        if(!a->bo || a->pending_value.load(std::memory_order_acquire) || virtual_value_of(*b))
          return skip("bias has no compact device view");
        if(has_unresolved_host_value(*a))return skip("bias has an unknown pending writer");
        ensure_device_current(*b);bias=borrow_allocation(*b);format=1;
      }
    }
    Buffer packed, state;
    Buffer out{acquire_npu_out_fresh(plan.output_bytes()),0};
    const auto* resident=owner && owner->dense_packs ? &*owner->dense_packs : nullptr;
    const bool reuse=resident && (plan.transpose() || resident->bias==plan.bias);
    if(reuse || cold_pack) {
      packed={reuse ? (plan.transpose()?resident->dx:resident->forward) : cold_pack};
      // Event execution is serialized; dispatch waits on each piece before
      // starting the reader. Only bias slots of the stamped pack are mutable.
      if(bias) append_pack(plan,{},packed,bias,format,stream,targets,true);
    } else {
      packed={acquire_npu_out_fresh(plan.weight_bytes()),0};
      state=owner ? Buffer{owner->state,uint64_t(owner->first)*adam_layout::kInObj*2} : cached_p ? Buffer{cached_p} :
          append_parameter_ingress(weight,*initial,stream,targets);
      append_pack(plan,state,packed,bias,format,stream,targets);
      dense_pack_rebuilds.fetch_add(1,std::memory_order_relaxed);
      if(lazy_debug()) std::fprintf(stderr,"lazy dense_pack_rebuild %s %s\n",plan.transpose()?"dx":"forward",
          resident?"bias_mismatch":owner?"no_adam_pack":first_version?"first_ingress":"invalidated_or_non_adam");
    }
    append_contraction(plan,*samples,packed,out,stream,targets);
    at::Tensor result;
    Buffer egress;
    const auto raster=output_grid();
    if(raster) {
      const auto& s=logical.shape;
      const auto rows=folded_dx_layout(*raster);
      // Inverse leaves halo/margins untouched. Start with an explicitly
      // zeroed raster, not a reused ambient layout with unknown padding.
      egress={adam_engine::own_buffer(rows.bytes)};
      if(row_grid) {
        // Each sample is one pixel: the same raster transport as a folded
        // image, with a 1x1 image per sample.
        if(weight.fold && plan.transpose())return skip("ordinary dX cannot expose projected columns as rows");
        const auto transport=dense_linear::SampleStream::raster(logical.batch,output_channels(),1,1,
            plan.result().channels,rows.wp,rows.row_stride,rows.block_stride,rows.base,rows.bytes/2,true,true);
        append_sample_stream(transport,out,stream,targets,egress);
      } else if(weight.fold && logical.weight.fold->same(*weight.fold)) {
        const auto transport=dense_linear::SampleStream::raster(s[0],s[1],s[2],s[3],weight.k_padded,
            rows.wp,rows.row_stride,rows.block_stride,rows.base,rows.bytes/2,true,true);
        append_sample_stream(transport,out,stream,targets,egress);
      } else {
        if(rows.row_stride<s[1])return skip("mixed-order inverse fold needs a bounded affine image");
        const auto stride=adam_layout::layout_product(adam_layout::layout_sum(s[2],2),
            adam_layout::layout_product(rows.wp,rows.row_stride));
        const dense_linear::FoldWorker inverse{s[0],s[1],s[2],s[3],rows.row_stride,rows.wp,stride,
            rows.base,int64_t(rows.bytes/2),weight,true,true};
        append_fold(inverse,egress,out,stream,targets);
      }
    } else {
      if(plan.transpose() && weight.fold)return skip("ordinary dX cannot expose projected columns as compact");
      const auto& shape=logical.output_shape();
      result=xdna_empty_like_shape(std::vector<c10::SymInt>(shape.begin(),shape.end()),at::kBFloat16);
      prepare_npu_output(result);
      egress=borrow_allocation(result);
      append_sample_stream(dense_linear::SampleStream::compact(plan.batch,shape.back(),plan.result().channels,true),
          out,stream,targets,egress);
    }
    if(!load_selected_stream(0))return false;
    scratch=adam_engine::own_buffer(4096);
    dispatch();
    if(allocation_matches(version,*wa)) {
      std::lock_guard<std::mutex> lock(wa->packed_mutex);
      if(!plan.transpose()) {
        if(!allocation_matches(wa->dense_vote_stamp,*wa)) {
          wa->dense_votes={}; wa->dense_vote_stamp=version;
        }
        ++wa->dense_votes[plan.bias];
      }
      if(!owner && state.owner) {
        if(initial) {
          wa->dense_cold_f.reset(); wa->dense_cold_d.reset();
          wa->dense_p_order=weight; wa->dense_p_stamp=version; wa->dense_p=state.owner;
        }
        if(first_version) {
          if(!wa->dense_first_stamp) wa->dense_first_stamp=version;
          if(plan.transpose()) wa->dense_cold_d=packed.owner;
          else if(!wa->dense_cold_f) {wa->dense_cold_f=packed.owner; wa->dense_cold_bias=plan.bias;}
        }
      }
    }
    if(raster) {
      result=raster->rows_tensor(egress.owner,output_channels(),0,true,false);
      virtual_value_of(result)->rows->zero_channels=true;
      // The op returns [B,C]: the singleton raster's own tensor relabelled in
      // place, as a 1x1 convolution's output viewed by dense_layers. A
      // separate view alias would hold a second storage reference and force
      // adopt_result to copy the rows through the host.
      if(row_grid) {
        TORCH_CHECK(result.storage().use_count()==1,"dense row result must own its raster storage");
        result.unsafeGetTensorImpl()->set_sizes_contiguous(logical.output_shape());
      }
    } else {
      egress.owner.reset(); // release the temporary Tensor pin before adoption
      mark_device_dirty(result);
    }
    std::vector<at::Tensor> outputs;
    outputs.push_back(std::move(result));
    chain_exec::finish_node(*order[node],std::move(outputs));
    return true;
  }
};
inline std::unique_ptr<chain_exec::ExecBase> prepare(size_t node,const dense_linear::Logical& plan,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<Exec>(contract,node,plan,order,std::move(flow));
}
inline at::Tensor publish_gradient(const dense_linear::WeightLayout& weight, Buffer buffer, at::Tensor result={}) {
  if(!result.defined()) result=xdna_empty_like_shape({c10::SymInt(weight.o),c10::SymInt(weight.k)},at::kBFloat16);
  else release_pending_host_write(allocation_from_tensor(result));
  auto* dst=static_cast<uint16_t*>(cpu_alias_unchecked(result).data_ptr());
  auto read=std::make_shared<DeferredHostJob>([buffer,weight,dst] {
    ScopedMappedCpu phase("dense_linear.materialize");
    TORCH_CHECK(shim_bo_sync_from_device(buffer.owner->bo)==0,"cannot read completed dense gradient");
    const auto* words=static_cast<const uint16_t*>(buffer.owner->ptr)+buffer.offset/2;
    for(int64_t co=0;co<weight.o;++co)
      for(int64_t k=0;k<weight.k;++k)
        dst[co*weight.k+k]=words[weight.cell(co,weight.physical_column(k)).packed_element()];
  },deferred_jobs::Known{});
  read->ends_dw_epoch=false;
  set_pending_host_write(result,read);
  TORCH_CHECK(!buffer.offset,"compact dense G publisher requires its whole BO");
  {std::lock_guard<std::mutex> lock(read->m);
    read->value=std::make_shared<const adam_engine::DenseGradientValue>(buffer.owner,weight,allocation_stamp(*allocation_from_tensor(result)));}
  return result;
}

inline at::Tensor fresh_dense_bias_root(int64_t channels) {
  const dw_stream::BiasSum layout(channels);
  auto result=xdna_empty_like_shape({c10::SymInt(layout.output_bytes()/2)},at::kBFloat16);
  // Fresh root, not a narrow/as_strided view. Change only the logical
  // TensorImpl shape; keep the full padded storage for the dW DMA drain.
  result.unsafeGetTensorImpl()->set_sizes_contiguous({channels});
  prepare_npu_output(result);
  return result;
}

struct BackwardExec final : chain_exec::ExecBase {
  size_t node;
  dense_linear::Backward op;
  BackwardExec(size_t event,const dense_linear::Backward& value,const std::vector<std::shared_ptr<DeferredNode>>& ordering,
               std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(ordering,1,dense_linear_exec::contract,std::move(flow)),node(event),op(value) {}
  void declare_values(row_declarations::Table&) const override {}
  bool prepare_metadata() override {
    const auto& cat=program_stream::catalogue();
    program_stages.emplace_back(cat.select("conv3x3w",window_mode("sample_stream")).needs,true);
    if(op.need_weight) {
      program_stages.emplace_back(cat.select("conv3x3w",window_mode("sample_stream")).needs,true);
      program_stages.emplace_back(cat.select("conv3x3w",window_mode("fold_worker")).needs,true);
    }
    program_stages.emplace_back(op.need_weight?cat.select("conv3x3w_dw",std::nullopt).needs:cat.select_handler("float_loss","bias").needs);
    if (op.need_weight && order[node]->logical_bf16_outputs.count(0)) {
      program_stages.emplace_back(cat.select("conv3x3w_dw",std::nullopt).needs);
    }
    return true;
  }
  bool run() override {
    TORCH_CHECK(read_event && *read_event==node,"dense backward ran outside its original event");
    const auto* x=chain_match::tensor_arg(*order[node],0);
    const auto* dy=chain_match::tensor_arg(*order[node],1);
    const auto* w=chain_match::tensor_arg(*order[node],2);
    if(!x || !dy || !w)return skip("missing dense backward operands");
    const auto parameter=adam_engine::state_field_input(*w);
    const auto* weights=parameter?std::get_if<state_fields::Dense>(&parameter->order):nullptr;
    if(parameter && (!weights || parameter->field!=state_fields::Field::Parameter))return skip("dense backward has an incompatible P owner");
    // For an initial compact P, choose logical order unless the plan proved
    // all captured uses share an image-column projection.
    if(!weights)weights=op.forward.selected?&*op.forward.selected:&op.forward.weight;
    const auto batch=op.forward.batch;
    const auto d=import_samples(*dy,op.forward,*weights,true,stream,targets);
    if(!d)return skip("dense backward has no compatible device dY rows");
    const auto input=op.need_weight?import_samples(*x,op.forward,*weights,false,stream,targets):std::nullopt;
    if(op.need_weight && !input)return skip("dense backward has no compatible device X rows");
    at::Tensor bias_tensor;
    std::optional<Buffer> bias_destination;
    if(op.need_bias) {
      bias_tensor=fresh_dense_bias_root(weights->o);
      bias_destination=borrow_allocation(bias_tensor);
    }
    auto result=BackwardBuffers::lower(batch,*weights,input,*d,op.need_weight,op.need_bias,stream,targets,bias_destination);
    std::shared_ptr<Conv3x3wPacked> logical, words;
    const auto view = result.g && order[node]->logical_bf16_outputs.count(0) ? output_view(node,0) : std::nullopt;
    if (view) {
      const auto values = dw_logical::extent(*view);
      TORCH_CHECK(values <= INT32_MAX && values == adam_layout::layout_product(weights->k,weights->o),
                  "logical dense dW projection does not match its producer");
      const auto fields = std::to_string(weights->k)+"x"+std::to_string(weights->o)+"x"+
          std::to_string(weights->fold?weights->fold->channels():0)+"x"+
          std::to_string(weights->fold?weights->fold->pixels():0);
      words=adam_engine::own_buffer(dw_logical::dense_scratch_bytes);
      logical=adam_engine::own_buffer(dw_logical::padded_bytes(values));
      const auto& cat=program_stream::catalogue();
      stream.push_back({"conv3x3w_dw",cat.submission_key("conv3x3w_dw","project_dense_"+fields),"--dw-project-dense "+fields,{}});
      targets.push_back({{0,{{result.g->owner->bo,result.g->offset}}},{2,{{logical->bo,0}}},{3,{{words->bo,0}}}});
    }
    if(!load_selected_stream(0))return false;
    scratch=adam_engine::own_buffer(4096);
    dispatch();
    std::vector<at::Tensor> outputs(2);
    if(result.g) outputs[0]=publish_gradient(*weights,*result.g);
    if(result.bias) {
      // Commit the ordinary device-authoritative vector. Adam's existing
      // canonical device gradient admission stamps the allocation at use.
      bias_destination.reset(); result.bias.reset(); // release BO pins before adoption
      mark_device_dirty(bias_tensor);
      outputs[1]=std::move(bias_tensor);
    }
    chain_exec::finish_node(*order[node],std::move(outputs));
    if (logical) {
      auto& producer=*order[node];
      if (const auto root=producer.outputs.at(0).lock()) {
        auto* allocation=xdna_allocation_of(root.get());
        TORCH_CHECK(allocation,"dense dW logical drain has no published allocation");
        producer.logical_bf16_values.try_emplace(0,dw_logical::EventOutput{node,0},allocation_stamp(*allocation),
                                                 std::move(logical),0,*view);
      }
    }
    return true;
  }
};
inline std::unique_ptr<chain_exec::ExecBase> prepare(size_t node,const dense_linear::Backward& op,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<BackwardExec>(contract,node,op,order,std::move(flow));
}
using AddPlan=std::pair<optimizer_execution::DenseGradient::Add,dense_linear::WeightLayout>;
struct AddExec final:chain_exec::ExecBase {
  size_t node;
  AddPlan recipe;
  AddExec(size_t event,const AddPlan& r,const std::vector<std::shared_ptr<DeferredNode>>& ordering,
          std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(ordering,1,dense_linear_exec::contract,std::move(flow)),node(event),recipe(r) {}
  void declare_values(row_declarations::Table&) const override {}
  bool prepare_metadata() override {
    program_stages.emplace_back(program_stream::catalogue().select_handler("float_loss","add").needs);
    return true;
  }
  bool run() override {
    TORCH_CHECK(read_event && *read_event==node,"dense gradient add ran outside its original event");
    if(producer_fell_back(recipe.first.left) || producer_fell_back(recipe.first.right)) return false;
    torch::jit::Stack arguments;
    if(!node_arguments(*order[node],arguments) || arguments.size()<2 || !arguments[0].isTensor() || !arguments[1].isTensor())return false;
    auto lhs=arguments[0].toTensor(), rhs=arguments[1].toTensor();
    auto a=adam_engine::dense_gradient_owner(lhs),b=adam_engine::dense_gradient_owner(rhs);
    const auto& weight=recipe.second;
    if(!a || !b || !a->order.same_order(weight) || !b->order.same_order(weight))return skip("gradient add lost compact owners");
    const auto count=adam_layout::layout_product(weight.chunks,adam_layout::kChunk);
    if(uint64_t(count)>UINT32_MAX)return skip("gradient add needs bounded stream parts");
    const float_loss_plan::Bf16AddStream spec{size_t(count)};
    Buffer output=compact_gradient_buffer(weight);
    append_gradient_add(spec,{a->buffer},{b->buffer},output,stream,targets);
    if(!load_selected_stream(0))return false;
    scratch=adam_engine::own_buffer(4096);
    dispatch();
    if(recipe.first.aliases_left) {
      publish_gradient(weight,std::move(output),lhs);
      chain_exec::finish_node(*order[node],{});
    } else {
      std::vector<at::Tensor> outputs;
      outputs.push_back(publish_gradient(weight,std::move(output)));
      chain_exec::finish_node(*order[node],std::move(outputs));
    }
    return true;
  }
};
inline std::unique_ptr<chain_exec::ExecBase> prepare(size_t node,const AddPlan& op,
    const std::vector<std::shared_ptr<DeferredNode>>& order,std::shared_ptr<const step_graph::Dataflow> flow) {
  return chain_exec::prepare<AddExec>(contract,node,op,order,std::move(flow));
}
}  // namespace dense_linear_exec
