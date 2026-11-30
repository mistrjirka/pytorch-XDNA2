// Included in forward_exec::Exec. Fold is a DMA layout stage, not a matrix
// engine. Its output uses one wide row per sample so the following 1x1
// convolution can read every pixel as an input-channel group.
std::vector<std::optional<program_stream::Required<window_stream::FoldPixels>>> pixel_folds =
    per_stage<std::optional<program_stream::Required<window_stream::FoldPixels>>>();
std::vector<std::optional<chain_exec::OutsideSource>> pixel_fold_sources =
    per_stage<std::optional<chain_exec::OutsideSource>>();

conv_input_geometry::Shape folded_shape(size_t k) {
  const auto& x = *tensor_arg(node(k), 0);
  return {x.size(0), window_stream::folded_channels(x.size(1), x.size(2), x.size(3)), 1, 1};
}
void declare_fold_geometry(size_t k) {
  if (!x0) { x0 = folded_shape(k); k0 = k; }
}
void declare_fold_channels(size_t k) { cout_r[k] = folded_shape(k)[1]; }
void declare_fold_output(size_t k) {
  const int64_t stride = cout_r[k];
  const auto bytes = window_inputs::rows_bytes(g.read_rows + g.wp + 1, stride);
  TORCH_CHECK(bytes, "pixel fold output extent overflows");
  auto rows = g.row_storage(stride, *bytes, stride);
  // Channels are adjacent within one wide row, not separate 128-wide planes.
  // Host readback still visits 128-channel ranges and needs this increment.
  rows.block_stride = 128;
  const auto output = window_inputs::output_buffer(rows, 1, *bytes, 0, size_t(g.m_total * stride * 2));
  TORCH_CHECK(output, "pixel fold output does not cover its grid");
  declare_rows(k, *output);
  const auto& x = *tensor_arg(node(k), 0);
  pixel_folds[k] = window_stream::require_program(window_stream::FoldPixels{
      {x.size(0), x.size(2), x.size(3), Grid::bw(x.size(1)) / 64, stride}}, program_stream::catalogue());
}
std::optional<chain_exec::OutsideSource> pixel_source(const at::Tensor& tensor, const Grid& grid, int64_t channels) {
  // Ordinary convolution admission rejects strides >=1024. Pixel movers
  // and the explicit pixel-matrix recipe retain their own wide-row contract;
  // this checked binding does not relax ordinary convolution admission.
  auto operand = rows_operand(tensor);
  if (operand && !operand->seg && !tensor.is_neg() && !tensor.is_conj() &&
      operand->rows->row_stride > 0 && operand->rows->strips == 1) {
    chain_exec::OutsideSource source;
    source.rs = operand->rows->row_stride;
    source.zero_channels = operand->rows->zero_channels;
    const int64_t blocks = channels <= source.rs ? 1 : Grid::blocks(channels);
    for (int64_t block = 0; block < blocks; ++block) {
      const auto target = grid.npu_rows(*operand->rows, channels, 0, block);
      if (!target) return std::nullopt;
      source.at.push_back(*target);
    }
    keep.push_back(operand->rows);
    keep.push_back(operand->keep);
    return source;
  }
  return chain_exec::outside_source(tensor, grid, channels, host, keep);
}
bool prepare_fold_inputs(size_t k) {
  const auto& x = *tensor_arg(node(k), 0);
  const Grid full(x.size(0), x.size(2), x.size(3));
  auto input = pixel_source(x, full, Grid::pad(x.size(1)));
  // DMA cannot apply pending BatchNorm/activation coefficients. Materialize
  // those through the existing sum handler before selecting this layout.
  if (!input || input->seg || (x.size(1) % 64 && !input->zero_channels) || input->rs < Grid::bw(x.size(1)) ||
      (input->at.size() != 1 && input->at.size() != size_t(Grid::blocks(x.size(1)))))
    return skip_stage(k, "pixel fold needs finished raw rows");
  pixel_fold_sources[k] = std::move(input);
  return true;
}
template<class Apply>
void pixel_replay_windows(int64_t channels,Apply apply) {
  const auto chunks=window_stream::pixel_channels(channels)/64;
  const auto full=chunks/2;
  constexpr int64_t bank=instruction_binding::kWindowBlocks;
  for (int64_t first=0;first<full;first+=bank)
    apply(first,std::min(bank,full-first),2);
  if (chunks%2) apply(full,1,1);
}
void lower_fold(size_t k) {
  const auto& input = pixel_fold_sources[k].value();
  pixel_replay_windows(tensor_arg(node(k),0)->size(1),[&](int64_t,int64_t count,int64_t chunks) {
    auto block = pixel_folds[k].value().recipe;
    block.grid.chunks = chunks;
    auto descriptor=window_stream::describe(block,input.rs);
    if(count>1) descriptor.block_replay=count;
    sk[k].push_back(stream.size());
    add_stream(stream,descriptor);
  });
}
template<class Ports>
void bind_pixel_replays(size_t k,int64_t channels,Ports ports) {
  size_t index=0;
  pixel_replay_windows(channels,[&](int64_t first,int64_t count,int64_t) {
    auto& target=targets.at(sk[k].at(index++));
    const auto [source,dest]=ports(first);
    target[0]={source};
    target[2]={dest};
    if(count==1) return;
    std::vector<std::vector<Target>> src,dst;
    for(int64_t b=first;b<first+count;++b) {
      const auto [source,dest]=ports(b);
      src.push_back({source});
      dst.push_back({dest});
    }
    bank_replay_port(target,0,src);
    bank_replay_port(target,2,dst);
  });
}
void bind_fold(size_t k) {
  const auto& x = *tensor_arg(node(k), 0);
  const auto& input = pixel_fold_sources[k].value();
  bind_pixel_replays(k,x.size(1),[&](int64_t b) {
    auto source = input.at.at(input.at.size() == 1 ? 0 : b);
    source.off += uint64_t((x.size(3) + 3) * input.rs * 2);
    if (input.at.size() == 1) source.off += uint64_t(b) * 128 * 2;
    return std::pair{source,Target{out[k]->bo,uint64_t(b)*128*2}};
  });
}
void declare_fold_program_stages(size_t k) {
  pixel_replay_windows(tensor_arg(node(k),0)->size(1),[&](int64_t,int64_t,int64_t) {
    program_stages.push_back(pixel_folds[k].value().needs);
  });
}
void results_fold(size_t k) {
  std::vector<at::Tensor> results;
  auto result = g.rows_tensor(out[k], cout_r[k], cout_r[k]);
  virtual_value_of(result)->rows->block_stride = output_plans[k]->rows.block_stride;
  results.push_back(std::move(result));
  finish_node(node(k), std::move(results));
}

using PixelOutputWork = std::variant<program_stream::Required<window_stream::BroadcastPixels>,
                                     program_stream::Required<window_stream::UnfoldPixels>>;
std::vector<std::optional<PixelOutputWork>> pixel_broadcasts = per_stage<std::optional<PixelOutputWork>>();
std::vector<std::optional<chain_exec::OutsideSource>> pixel_broadcast_sources =
    per_stage<std::optional<chain_exec::OutsideSource>>();
std::vector<std::optional<row_padding::Plan>> broadcast_padding = per_stage<std::optional<row_padding::Plan>>();
conv_input_geometry::Shape broadcast_shape(size_t k) {
  const auto& x = *tensor_arg(node(k), 0);
  if (const auto& inverse = S[k].pixel_unfold)
    return {x.size(0), inverse->channels, inverse->grid.height, inverse->grid.width};
  return {x.size(0), x.size(1), node(k).inputs[1].toInt(), node(k).inputs[2].toInt()};
}
void declare_broadcast_geometry(size_t k) {
  if (!x0) { x0 = broadcast_shape(k); k0 = k; }
}
void declare_broadcast_channels(size_t k) { cout_r[k] = broadcast_shape(k)[1]; }
void declare_broadcast_output(size_t k) {
  // DMA writes only logical pixels, unlike a convolution's full group of
  // output rows. Clear the entire unused group tail before dW can read it.
  const size_t block_bytes = g.dbytes(cout[k]);
  const auto written = window_inputs::rows_bytes(g.m_total, Grid::bw(cout[k]));
  TORCH_CHECK(written, "broadcast grid extent overflows");
  const auto output = window_inputs::output_buffer(
      g.row_storage(cout[k], block_bytes * size_t(Grid::blocks(cout[k]))),
      size_t(Grid::blocks(cout[k])), block_bytes, g.margin(cout[k]), *written);
  TORCH_CHECK(output, "broadcast output does not cover its grid");
  declare_rows(k, *output);
  // DMA writes complete chunks, including their proven zero channel lanes.
  // Allocation clears only the remaining holes on cache-line boundaries.
  broadcast_padding[k].emplace(output_plans[k].value(), g.B, g.H, g.W,
                               window_stream::pixel_channels(cout_r[k]));
  if (const auto& inverse = S[k].pixel_unfold)
    pixel_broadcasts[k] = window_stream::require_program(*inverse, program_stream::catalogue());
  else pixel_broadcasts[k] = window_stream::require_program(window_stream::BroadcastPixels{
      {g.B, g.H, g.W, Grid::bw(cout_r[k]) / 64, Grid::bw(cout_r[k])}}, program_stream::catalogue());
}
void allocate_broadcast(size_t k) {
  allocate_rows(k);
  broadcast_padding[k].value().for_each_range([&](window_inputs::ByteRange range) {
    std::memset(static_cast<uint8_t*>(out[k]->ptr) + range.offset, 0, range.bytes);
    TORCH_CHECK(shim_bo_sync_to_device(out[k]->sub(range.offset, range.bytes)) == 0,
                "failed to sync broadcast padding: ", shim_last_error());
  });
}
bool prepare_broadcast_inputs(size_t k) {
  const auto& x = *tensor_arg(node(k), 0);
  const Grid compact(x.size(0), 1, 1);
  auto input = pixel_source(x, compact, S[k].pixel_unfold ? x.size(1) : Grid::pad(x.size(1)));
  if (!input || input->seg || (!S[k].pixel_unfold && x.size(1) % 64 && !input->zero_channels) || input->rs < Grid::bw(x.size(1)) ||
      (S[k].pixel_unfold ? input->at.size() != 1 :
       (input->at.size() != 1 && input->at.size() != size_t(Grid::blocks(x.size(1))))))
    return skip_stage(k, "pixel broadcast needs finished raw rows");
  pixel_broadcast_sources[k] = std::move(input);
  return true;
}
void lower_broadcast(size_t k) {
  const auto& input = pixel_broadcast_sources[k].value();
  pixel_replay_windows(cout_r[k],[&](int64_t,int64_t count,int64_t chunks) {
    std::visit([&](const auto& work) {
      auto block = work.recipe;
      block.grid.chunks = chunks;
      auto descriptor=window_stream::describe(block,input.rs);
      if(count>1) descriptor.block_replay=count;
      sk[k].push_back(stream.size());
      add_stream(stream,descriptor);
    }, pixel_broadcasts[k].value());
  });
}
void bind_broadcast(size_t k) {
  const auto& input = pixel_broadcast_sources[k].value();
  bind_pixel_replays(k,cout_r[k],[&](int64_t b) {
    auto source = input.at.at(input.at.size() == 1 ? 0 : b);
    source.off += uint64_t(4 * input.rs * 2);
    if (input.at.size() == 1) source.off += uint64_t(b) * 128 * 2;
    return std::pair{source,g.block(out[k],cout[k],b,true)};
  });
}
void declare_broadcast_program_stages(size_t k) {
  std::visit([&](const auto& work) {
    pixel_replay_windows(cout_r[k],[&](int64_t,int64_t,int64_t) { program_stages.push_back(work.needs); });
  }, pixel_broadcasts[k].value());
}
void results_broadcast(size_t k) {
  std::vector<at::Tensor> results;
  auto result = g.rows_tensor(out[k], cout_r[k], 0, true);
  virtual_value_of(result)->rows->zero_channels = !S[k].pixel_unfold || cout_r[k] % 64 == 0;
  results.push_back(std::move(result));
  if (S[k].pixel_unfold) finish_node(node(k), std::move(results));
  else stage_node_results(node(k), std::move(results));
}
