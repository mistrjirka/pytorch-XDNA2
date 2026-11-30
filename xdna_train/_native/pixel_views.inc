// Internal pixel-major view used by spatial reductions. This is not an
// NCHW flatten: channel c of pixel (y,x) becomes channel
// (y*W+x)*ceil(C/64)*64+c. Each pixel's final DMA chunk is zero-padded.
at::Tensor fold_pixels_meta(const at::Tensor& self) {
  TORCH_CHECK(self.dim() == 4 && self.size(0) > 0, "pixel fold needs a nonempty four-dimensional batch");
  return at::empty({self.size(0), window_stream::folded_channels(self.size(1), self.size(2), self.size(3)), 1, 1},
                   self.options().device(at::kMeta));
}
at::Tensor fold_pixels_xdna(const at::Tensor& self) {
  TORCH_CHECK(self.dim() == 4 && self.size(0) > 0, "pixel fold needs a nonempty four-dimensional batch");
  ensure_host_current(self);
  auto input = cpu_alias(self);
  const int64_t channels = window_stream::pixel_channels(self.size(1));
  if (channels != self.size(1)) {
    auto padded = at::zeros({self.size(0), channels, self.size(2), self.size(3)}, input.options());
    padded.narrow(1, 0, self.size(1)).copy_(input);
    input = std::move(padded);
  }
  const auto value = input.permute({0, 2, 3, 1}).contiguous().reshape(
      {self.size(0), window_stream::folded_channels(self.size(1), self.size(2), self.size(3)), 1, 1});
  return adopt_or_copy(value);
}

at::Tensor unfold_pixels_meta(const at::Tensor& self, int64_t channels, int64_t height, int64_t width) {
  TORCH_CHECK(self.dim() == 4 && self.size(0) > 0 && self.size(2) == 1 && self.size(3) == 1 &&
              self.size(1) == window_stream::folded_channels(channels, height, width),
              "inverse pixel fold has incompatible source geometry");
  return at::empty({self.size(0), channels, height, width}, self.options().device(at::kMeta));
}
at::Tensor unfold_pixels_xdna(const at::Tensor& self, int64_t channels, int64_t height, int64_t width) {
  unfold_pixels_meta(self, channels, height, width);
  ensure_host_current(self);
  const auto value = cpu_alias(self).reshape({self.size(0), height, width, window_stream::pixel_channels(channels)})
      .permute({0, 3, 1, 2}).narrow(1, 0, channels).contiguous();
  return adopt_or_copy(value);
}

bool spatial_mean_grid(const at::Tensor& self) {
  if (!is_xdna(self) || self.scalar_type() != at::kBFloat16 || self.dim() != 4 ||
      !self.is_contiguous() || self.is_neg() || self.is_conj() || self.storage_offset() != 0) return false;
  return window_stream::spatial_channels(self.size(0), self.size(1), self.size(2), self.size(3),
                                          step_plan::kMaxStageChannels).has_value();
}

at::Tensor spatial_mean_weight(int64_t channels, int64_t pixels) {
  static std::mutex mutex;
  static std::map<std::pair<int64_t, int64_t>, at::Tensor> weights;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(channels, pixels);
  if (const auto found = weights.find(key); found != weights.end()) return found->second;
  const int64_t padded = window_stream::pixel_channels(channels);
  auto matrix = at::zeros({channels, padded}, at::TensorOptions().dtype(at::kBFloat16));
  matrix.narrow(1, 0, channels).copy_(at::eye(channels, matrix.options()));
  const auto cpu = matrix.repeat({1, pixels}).reshape({channels, padded * pixels, 1, 1});
  auto weight = adopt_or_copy(cpu);
  if (weights.size() >= 16) weights.erase(weights.begin());
  weights.emplace(key, weight);
  return weight;
}

at::Tensor mean_dim_xdna(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                         std::optional<at::ScalarType> dtype) {
  bool spatial = dim && dim->size() == 2 &&
      (((*dim)[0] == 2 || (*dim)[0] == -2) && ((*dim)[1] == 3 || (*dim)[1] == -1) ||
       ((*dim)[1] == 2 || (*dim)[1] == -2) && ((*dim)[0] == 3 || (*dim)[0] == -1));
  if (!spatial || dtype || !spatial_mean_grid(self))
    return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::mean_dim>::call(self, dim, keepdim, dtype);
  static const auto fold = c10::Dispatcher::singleton().findSchemaOrThrow("xdna::_fold_pixels", "")
      .typed<at::Tensor(const at::Tensor&)>();
  // Materialize pending affine/activation fragments through the ordinary sum
  // engine. A DMA fold must never copy their unfinished underlying rows.
  const auto one = at::scalar_tensor(1, at::TensorOptions().dtype(at::kLong));
  auto folded = fold.call(at::mul(self, one));
  const int64_t pixels = self.size(2) * self.size(3);
  auto result = at::convolution(folded, spatial_mean_weight(self.size(1), pixels), std::nullopt,
                                {1, 1}, {0, 0}, {1, 1}, false, {0, 0}, 1);
  result = at::div(result, at::scalar_tensor(pixels, at::TensorOptions().dtype(at::kLong)));
  // This backend kernel stays below native MeanBackward. No gradient is
  // created for the constant convolution weights.
  return keepdim ? result : result.view({self.size(0), self.size(1)});
}

at::Tensor& broadcast_pixels_meta(const at::Tensor& self, int64_t height, int64_t width, at::Tensor& out) {
  TORCH_CHECK(self.dim() == 4 && self.size(2) == 1 && self.size(3) == 1 && height > 0 && width > 0 &&
              out.sizes() == at::IntArrayRef({self.size(0), self.size(1), height, width}) &&
              out.scalar_type() == self.scalar_type(), "pixel broadcast has incompatible input or output geometry");
  return out;
}
at::Tensor& broadcast_pixels_xdna(const at::Tensor& self, int64_t height, int64_t width, at::Tensor& out) {
  broadcast_pixels_meta(self, height, width, out);
  ensure_host_current(self);
  ensure_host_current(out);
  cpu_alias(out).copy_(cpu_alias(self).expand({self.size(0), self.size(1), height, width}));
  mark_host_dirty(out);
  return out;
}

bool divide_expanded_pixels(const std::string& name, torch::jit::Stack& stack) {
  if (name != "aten::div.out" || stack.size() != 3 || !stack[0].isTensor() ||
      !stack[1].isTensor() || !stack[2].isTensor()) return false;
  const auto expanded = stack[0].toTensor();
  auto out = stack[2].toTensor();
  if (expanded.dim() != 4 || expanded.stride(2) != 0 || expanded.stride(3) != 0 ||
      (expanded.size(2) == 1 && expanded.size(3) == 1) || out.sizes() != expanded.sizes() ||
      !spatial_mean_grid(out) || expanded.is_neg() || expanded.is_conj() || out.is_alias_of(expanded) ||
      out.is_alias_of(stack[1].toTensor()) || expanded.scalar_type() != at::kBFloat16 || !is_xdna(expanded) ||
      stack[1].toTensor().numel() != 1) return false;
  auto compact = expanded.as_strided({expanded.size(0), expanded.size(1), 1, 1},
                                     {expanded.stride(0), expanded.stride(1), 1, 1});
  auto divisor = stack[1].toTensor();
  // Native mean backward supplies a wrapped integer scalar. Its metadata
  // must not force eager shape learning and a compact-gradient host read.
  if (divisor.device().type() == at::kCPU && divisor.scalar_type() == at::kLong &&
      divisor.unsafeGetTensorImpl()->is_wrapped_number()) divisor = divisor.clone();
  auto divided = at::div(compact, divisor);
  static const auto broadcast = c10::Dispatcher::singleton().findSchemaOrThrow("xdna::_broadcast_pixels", "out")
      .typed<at::Tensor&(const at::Tensor&, int64_t, int64_t, at::Tensor&)>();
  broadcast.call(divided, expanded.size(2), expanded.size(3), out);
  stack.clear();
  stack.emplace_back(out);
  return true;
}
