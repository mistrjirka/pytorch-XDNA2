// Elementwise ops of dense-layer values recorded on 4-D views.
//
// A Linear runs as a 1x1 convolution of [B, K, 1, 1] (dense_layers.py) and
// returns its result viewed as [*, N]. The activation, dropout and their
// backward then run on that N-D view, and the planner's stages take 4-D grid
// tensors only, so the whole chain between two Linears went to the host.
// An elementwise op does not care how its operands are shaped, so when every
// non-0-d tensor operand is one contiguous non-image xdna shape, the op is
// recorded on exact 1x1-image views of the same storages. Dense-layer values
// keep [prod(lead), N, 1, 1]; vectors use an exact bounded-channel factorization
// so a large field does not become an unsupported oversized channel axis.
// Fresh results are viewed
// back to the caller's shape. 0-d operands (numbers, uniform values) stay as
// they are; any other operand (a broadcast bias [N]) keeps the op unchanged.
namespace dense_views {

// Purely elementwise ops (no dim arguments) among the lazily wrapped ones.
bool elementwise(const std::string& name) {
  static const std::unordered_set<std::string> ops = {
      "aten::relu.", "aten::relu_.", "aten::threshold_backward.", "aten::leaky_relu.",
      "aten::leaky_relu_backward.", "aten::add.Tensor", "aten::add_.Tensor", "aten::add.out", "aten::sub.out", "aten::mul.out",
      "aten::div.out", "aten::sigmoid.out"};
  return ops.count(name) != 0;
}

// The caller's shape when the operands at stack[base..] were replaced by
// their [prod(lead), N, 1, 1] views, else nothing (the stack is unchanged).
std::optional<std::vector<int64_t>> substitute(const std::string& name, torch::jit::Stack& stack, size_t base) {
  if (!elementwise(name)) return std::nullopt;
  std::optional<std::vector<int64_t>> shape;
  for (size_t i = base; i < stack.size(); ++i) {
    if (!stack[i].isTensor()) continue;
    const auto& t = stack[i].toTensor();
    if (!t.defined() || t.dim() == 0) continue;
    if (!is_xdna(t) || t.dim() == 4 || !t.numel() || !t.is_contiguous()) return std::nullopt;
    if (shape && t.sizes() != c10::IntArrayRef(*shape)) return std::nullopt;
    if (!shape) shape = t.sizes().vec();
  }
  if (!shape) return std::nullopt;
  int64_t n = shape->back();
  int64_t rows = 1;
  if (shape->size()==1) {
    n=std::min<int64_t>(n,128);
    while (shape->front()%n) --n;
    rows=shape->front()/n;
  } else {
    for (size_t d = 0; d + 1 < shape->size(); ++d)
      rows=adam_layout::layout_product(rows,(*shape)[d]);
  }
  for (size_t i = base; i < stack.size(); ++i) {
    if (!stack[i].isTensor()) continue;
    const auto& t = stack[i].toTensor();
    if (t.defined() && t.dim() != 0) stack[i] = t.view({rows, n, 1, 1});
  }
  return shape;
}

// The op's fresh results (4-D views' shape) back in the caller's shape.
void restore(torch::jit::Stack& stack, size_t base, const std::vector<int64_t>& shape) {
  for (size_t i = base; i < stack.size(); ++i) {
    if (!stack[i].isTensor()) continue;
    const auto& t = stack[i].toTensor();
    if (t.defined() && t.dim() == 4) stack[i] = t.view(shape);
  }
}

}  // namespace dense_views
