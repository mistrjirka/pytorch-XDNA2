// Value computation is owned by the selected dense executor at this event.
using DenseBackwardResults = std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>>;

DenseBackwardResults dense_linear_backward_meta(const at::Tensor& input, const at::Tensor& dy,
    const at::Tensor& weight, at::IntArrayRef image_shape, bool need_weight, bool need_bias) {
  TORCH_CHECK(weight.dim() == 2 && dy.dim() > 0 && dy.size(-1) == weight.size(0),
              "dense Linear backward requires [O,K] and [...,O]");
  if (need_weight) {
    if (image_shape.empty()) {
      TORCH_CHECK(input.dim() == dy.dim() && input.dim() > 0 && input.size(-1) == weight.size(1) &&
                     input.sizes().slice(0, input.dim() - 1) == dy.sizes().slice(0, dy.dim() - 1),
                  "dense Linear backward activation shape differs from dY");
    } else {
      TORCH_CHECK(image_shape.size() == 4 && input.sizes() == image_shape && dy.dim() == 2 &&
                      image_shape[0] == dy.size(0) && weight.size(1) == adam_layout::layout_product(
                        image_shape[1], adam_layout::layout_product(image_shape[2], image_shape[3])),
                  "dense Linear backward image shape differs from the saved root");
    }
  }
  DenseBackwardResults results;
  if (need_weight) std::get<0>(results) = at::empty(weight.sizes(), weight.options().device(c10::kMeta));
  if (need_bias) std::get<1>(results) = at::empty({weight.size(0)}, dy.options().device(c10::kMeta));
  return results;
}

DenseBackwardResults dense_linear_backward_xdna(const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::IntArrayRef, bool need_weight, bool need_bias) {
  TORCH_CHECK(!need_weight && !need_bias,
              "XDNA missing coverage: no selected device producer for this dense Linear backward event");
  return {};
}
