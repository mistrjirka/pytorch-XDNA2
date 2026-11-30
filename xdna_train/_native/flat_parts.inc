// Plan step 4(e): flat values split into their parts at record time.
//
// A perceptual loss flattens feature maps of different grids and concatenates
// them (cat dim 1 of x.view(B, -1)); its elementwise chain and mean run on
// that [B, N] tensor, and the backward reads each part back as a 4-D view.
// The planner keeps one stage per node and one grid per submission, so a 2-D
// op over parts of two grids has no stage. Here the lazy graph records it as
// one op per part instead (4-D grids the planner already lowers), and a 4-D
// view of one part resolves to that part's tensor. The flat result is still
// written (a cat.out of the parts: a lazy FlatCat value, no copy unless read),
// so every other reader stays correct.
//
// Only while recording (lazy graph on, outside node execution). Registry
// entries hold their flat storage weakly and die with it, or when anything
// else writes it.
namespace flat_parts {

struct Flat {
  c10::weak_intrusive_ptr<c10::StorageImpl> storage{c10::intrusive_ptr<c10::StorageImpl>()};
  int64_t offset = 0, B = 0, N = 0;
  std::vector<at::Tensor> parts;  // [B, C, H, W], each a whole tensor
  std::vector<int64_t> starts;    // element offset of part j in a row
};
// A tensor every element of which equals `value` (0-d, xdna): the result of an
// elementwise op of uniform operands and numbers (a mean's gradient / N).
struct Uniform {
  c10::weak_intrusive_ptr<c10::StorageImpl> storage{c10::intrusive_ptr<c10::StorageImpl>()};
  at::Tensor value;
};

// Guarded by lazy_graph_mutex().
std::unordered_map<c10::StorageImpl*, Flat>& flats() {
  static auto* map = new std::unordered_map<c10::StorageImpl*, Flat>();
  return *map;
}
std::unordered_map<c10::StorageImpl*, Uniform>& uniforms() {
  static auto* map = new std::unordered_map<c10::StorageImpl*, Uniform>();
  return *map;
}

template <class Map>
typename Map::mapped_type* live(Map& map, const at::Tensor& t) {
  auto* storage = t.storage().unsafeGetStorageImpl();
  auto it = map.find(storage);
  if (it == map.end()) return nullptr;
  auto locked = it->second.storage.lock();
  if (!locked || locked.get() != storage) {
    map.erase(it);
    return nullptr;
  }
  return &it->second;
}

// The 4-D parts of the flat result being assembled by the current thread's
// eager cat.out (set around it: the registry entry is made after it returns).
thread_local const std::vector<at::Tensor>* g_assembling = nullptr;

bool bf16_xdna(const at::Tensor& t) {
  return t.defined() && is_xdna(t) && t.scalar_type() == at::ScalarType::BFloat16;
}

// The registered flat value t is (the whole [B, N] view), if any.
const Flat* flat_of(const at::Tensor& t) {
  if (!bf16_xdna(t) || t.dim() != 2) return nullptr;
  const auto* f = live(flats(), t);
  if (!f || t.size(0) != f->B || t.size(1) != f->N || t.stride(0) != f->N || t.stride(1) != 1 ||
      t.storage_offset() != f->offset) {
    return nullptr;
  }
  return f;
}

// The part a 4-D view of a flat value reads (the cat backward's slice viewed
// as the feature map's shape), if it is exactly one.
std::optional<at::Tensor> part_of(const at::Tensor& t) {
  if (!bf16_xdna(t) || t.dim() != 4) return std::nullopt;
  const auto* f = live(flats(), t);
  if (!f) return std::nullopt;
  const int64_t delta = t.storage_offset() - f->offset;
  const int64_t hw = t.size(2) * t.size(3);
  if (t.stride(0) != f->N || t.stride(1) != hw || t.stride(2) != t.size(3) || t.stride(3) != 1) return std::nullopt;
  for (size_t j = 0; j < f->parts.size(); ++j)
    if (f->starts[j] == delta && f->parts[j].sizes() == t.sizes()) return f->parts[j];
  return std::nullopt;
}

// The 0-d value of a uniform tensor: every stride 0 (an expanded element), a
// registered uniform result, or a 0-d xdna tensor itself.
std::optional<at::Tensor> uniform_of(const at::Tensor& t) {
  if (!t.defined() || !is_xdna(t) || t.numel() == 0) return std::nullopt;
  if (t.dim() == 0) return t;
  if (std::all_of(t.strides().begin(), t.strides().end(), [](int64_t s) { return s == 0; }))
    return t.as_strided({}, {}, t.storage_offset());
  if (const auto* u = live(uniforms(), t); u && t.is_contiguous()) return u->value;
  return std::nullopt;
}

bool cpu_scalar(const at::Tensor& t) { return t.defined() && t.device().is_cpu() && t.dim() == 0; }

// The 4-D shape of a flattened [B, K] view of a whole 4-D value: the meta of
// the deferred node writing its storage, or the shape of its lazy value.
std::optional<at::Tensor> four_d_of(const at::Tensor& t) {
  if (!bf16_xdna(t) || t.dim() != 2 || !t.is_contiguous() || t.storage_offset() != 0) return std::nullopt;
  auto* storage = t.storage().unsafeGetStorageImpl();
  std::optional<std::vector<int64_t>> sizes;
  if (auto* marker = marker_of(storage); marker && marker->node) {
    const auto& node = *marker->node;
    for (size_t k = 0; k < node.outputs.size() && k < node.out_meta.size(); ++k) {
      auto locked = node.outputs[k].lock();
      if (locked && locked.get() == storage && node.out_meta[k].sizes.size() == 4) sizes = node.out_meta[k].sizes;
    }
  } else if (auto v = virtual_value_peek(t); v && v->sizes.size() == 4) {
    sizes = v->sizes;
  }
  if (!sizes || (*sizes)[0] != t.size(0) || (*sizes)[1] * (*sizes)[2] * (*sizes)[3] != t.size(1)) return std::nullopt;
  const auto& s = *sizes;
  return t.as_strided(s, {s[1] * s[2] * s[3], s[2] * s[3], s[3], 1}, 0);
}

// A recorded cat dim 1 of flattened 4-D values: register its result.
void register_cat(const std::vector<at::Tensor>& inputs, int64_t dim, const at::Tensor& out) {
  if (inputs.size() < 2 || !bf16_xdna(out) || out.dim() != 2 || c10::maybe_wrap_dim(dim, 2) != 1 ||
      !out.is_contiguous())
    return;
  Flat f;
  f.storage = out.storage().getWeakStorageImpl();
  f.offset = out.storage_offset();
  f.B = out.size(0);
  f.N = out.size(1);
  int64_t start = 0;
  for (const auto& t : inputs) {
    auto part = four_d_of(t);
    if (!part) return;
    f.parts.push_back(*part);
    f.starts.push_back(start);
    start += t.size(1);
  }
  if (start != f.N) return;
  flats()[out.storage().unsafeGetStorageImpl()] = std::move(f);
}

// Anything that writes a registered storage other than through this file
// makes its entry stale.
void forget_written(const LazyOpInfo& info, const torch::jit::Stack& stack, size_t base) {
  for (size_t i = base; i < stack.size(); ++i) {
    if (!info.arg_write[i - base]) continue;
    for_each_tensor(stack[i], [&](const at::Tensor& t) {
      if (!t.defined() || !is_xdna(t)) return;
      flats().erase(t.storage().unsafeGetStorageImpl());
      uniforms().erase(t.storage().unsafeGetStorageImpl());
    });
  }
}

// A 4-D view of one part, as an argument read: the part itself. True when an
// argument changed: the op then runs on these arguments, eager or recorded
// (an eager run on the view would read the flat value's composite while its
// parts still have pending writers).
bool substitute_parts(const LazyOpInfo& info, torch::jit::Stack& stack, size_t base) {
  bool changed = false;
  for (size_t i = base; i < stack.size(); ++i) {
    if (info.arg_write[i - base] || info.arg_view[i - base] || !stack[i].isTensor()) continue;
    if (auto part = part_of(stack[i].toTensor())) {
      stack[i] = *part;
      changed = true;
    }
  }
  return changed;
}

enum class Operand { Flat, Uniform, Number };

// The elementwise ops split per part, with their out= argument last.
bool splittable(const std::string& name) {
  static const std::unordered_set<std::string> ops = {"aten::sub.out", "aten::add.out", "aten::mul.out",
                                                       "aten::div.out", "aten::pow.Tensor_Scalar_out"};
  return ops.count(name) != 0;
}

std::string op_name(const c10::OperatorHandle& op) {
  const auto& s = op.schema();
  return s.name() + "." + s.overload_name();
}

// x op y into out (out= last). Every tensor operand flat with one parts
// layout, uniform or a number, at least one flat: one op per part into new
// part tensors, then out := cat of them. All operands uniform (no flat): the
// op on their 0-d values, and out registered as that uniform value (the op
// itself still runs: it writes out).  False: record the op as it is.
bool split_elementwise(const c10::OperatorHandle& op, torch::jit::Stack& stack, size_t base) {
  const size_t n = stack.size() - base, out_index = stack.size() - 1;
  if (!stack[out_index].isTensor()) return false;
  const auto out = stack[out_index].toTensor();
  if (!bf16_xdna(out)) return false;
  const Flat* layout = nullptr;
  std::vector<std::pair<size_t, Operand>> operands;
  std::vector<at::Tensor> uniform_values(n);
  for (size_t i = base; i < out_index; ++i) {
    if (!stack[i].isTensor()) continue;
    const auto t = stack[i].toTensor();
    if (const auto* f = flat_of(t)) {
      if (layout && (f->starts != layout->starts || f->parts.size() != layout->parts.size())) return false;
      if (layout)
        for (size_t j = 0; j < f->parts.size(); ++j)
          if (f->parts[j].sizes() != layout->parts[j].sizes()) return false;
      layout = layout ? layout : f;
      operands.push_back({i, Operand::Flat});
    } else if (auto u = uniform_of(t)) {
      uniform_values[i - base] = *u;
      operands.push_back({i, Operand::Uniform});
    } else if (cpu_scalar(t)) {
      operands.push_back({i, Operand::Number});
    } else {
      return false;
    }
  }
  if (operands.empty()) return false;
  if (!layout) {
    // Uniform result: its value from the 0-d operands (recorded too).
    if (out.numel() < 2 || !out.is_contiguous() ||
        std::none_of(operands.begin(), operands.end(), [](const auto& o) { return o.second == Operand::Uniform; }))
      return false;
    // An expanded seed of the original image shape does not need a second
    // scalar op for flat-part bookkeeping. Keep this write on its original
    // operands for the catalogue's uniform row initializer. Registered
    // uniform operands requiring substitution and true flat parts are not
    // covered by this early exit.
    if (out.dim() == 4 && out.storage_offset() == 0 && !out.is_neg() && !out.is_conj()) {
      bool expanded = false;
      const bool direct = std::all_of(operands.begin(), operands.end(), [&](const auto& operand) {
        const auto& [i, kind] = operand;
        if (kind == Operand::Number) return true;
        const auto t = stack[i].toTensor();
        if (t.is_alias_of(out) || t.is_neg() || t.is_conj()) return false;
        if (t.dim() == 0) return true;
        if (t.sizes() != out.sizes() || !std::all_of(t.strides().begin(), t.strides().end(),
                                                     [](int64_t stride) { return stride == 0; })) return false;
        expanded = true;
        return true;
      });
      if (direct && expanded) return false;
    }
    // For a 2-D expanded bf16 dividend and a CPU integer scalar, the
    // rank-zero division has the same promotion and rounding as the original
    // division. Record a real destination write from that immutable result;
    // uniform-aware readers use the scalar, while other readers execute the
    // deferred broadcast copy. Restrict this to a whole, non-aliased output.
    bool broadcast_write = false;
    if (op_name(op) == "aten::div.out" && n == 3 && out.dim() == 2 &&
        out.storage_offset() == 0 && !out.is_neg() && !out.is_conj() &&
        out.storage().nbytes() == out.numel() * out.element_size() &&
        stack[base].isTensor() && stack[base + 1].isTensor()) {
      const auto self = stack[base].toTensor();
      const auto other = stack[base + 1].toTensor();
      broadcast_write = bf16_xdna(self) && self.sizes() == out.sizes() &&
          !self.is_alias_of(out) && !self.is_neg() && !self.is_conj() &&
          std::all_of(self.strides().begin(), self.strides().end(), [](int64_t s) { return s == 0; }) &&
          cpu_scalar(other) && other.scalar_type() == at::kLong;
    }
    torch::jit::Stack scalar(stack.begin() + base, stack.end());
    for (const auto& [i, kind] : operands)
      if (kind == Operand::Uniform) scalar[i - base] = uniform_values[i - base];
    scalar.back() = at::empty({}, out.options());
    const auto value = scalar.back().toTensor();
    op.callBoxed(scalar);
    if (broadcast_write) {
      static const auto broadcast = c10::Dispatcher::singleton().findSchemaOrThrow("xdna::_broadcast_flat_scalar", "");
      torch::jit::Stack args{value, out};
      broadcast.callBoxed(args);
    }
    uniforms()[out.storage().unsafeGetStorageImpl()] = Uniform{out.storage().getWeakStorageImpl(), value};
    return broadcast_write;
  }
  if (out.dim() != 2 || out.size(0) != layout->B || out.size(1) != layout->N || !out.is_contiguous()) return false;
  const Flat parts_layout = *layout;  // the registry may rehash below
  std::vector<at::Tensor> results, flat_views;
  for (size_t j = 0; j < parts_layout.parts.size(); ++j) {
    const auto& shape = parts_layout.parts[j];
    torch::jit::Stack part(stack.begin() + base, stack.end());
    for (const auto& [i, kind] : operands) {
      const auto t = stack[i].toTensor();
      if (kind == Operand::Flat) part[i - base] = flat_of(t)->parts[j];
      else if (kind == Operand::Uniform) part[i - base] = uniform_values[i - base].expand(shape.sizes());
    }
    auto result = at::empty(shape.sizes(), out.options());
    part.back() = result;
    op.callBoxed(part);
    results.push_back(result);
    flat_views.push_back(result.view({shape.size(0), -1}));
  }
  // out := the parts (cat.out: a lazy FlatCat value of them when it runs).
  g_assembling = &results;
  try {
    at::cat_out(const_cast<at::Tensor&>(out), flat_views, 1);
  } catch (...) {
    g_assembling = nullptr;
    throw;
  }
  g_assembling = nullptr;
  Flat f = parts_layout;
  f.storage = out.storage().getWeakStorageImpl();
  f.offset = out.storage_offset();
  f.parts = std::move(results);
  flats()[out.storage().unsafeGetStorageImpl()] = std::move(f);
  return true;
}

// mean() of a flat value: the parts' fp32 sums, added, divided by the count
// and rounded to bf16 once (torch's bf16 mean accumulates in fp32 too; only
// the summation order differs). The division writes its BF16 out= directly:
// torch computes it in FP32 (a wrapped-number divisor does not promote) and
// rounds once on the store, the same value as an FP32 quotient cast to BF16,
// without an FP32 quotient that only a cast reads.
std::optional<at::Tensor> split_mean(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  if (dtype) return std::nullopt;
  const auto* f = flat_of(self);
  if (!f) return std::nullopt;
  const auto parts = f->parts;
  at::Tensor total;
  for (const auto& part : parts) {
    auto sum = at::sum(part, at::ScalarType::Float);
    total = total.defined() ? at::add(total, sum) : sum;
  }
  auto count = at::scalar_tensor(static_cast<double>(self.numel()), at::TensorOptions().dtype(at::kDouble));
  count.unsafeGetTensorImpl()->set_wrapped_number(true);
  auto result = at::empty({}, total.options().dtype(at::ScalarType::BFloat16));
  at::div_out(result, total, count);
  return result;
}

}  // namespace flat_parts

// cat.out: a lazy FlatCat value when cat_xdna makes one (the assembled flat
// result above), else the cat copied into out.
at::Tensor& cat_out_xdna(const at::ITensorListRef& tensors, int64_t dim, at::Tensor& out) {
  // The flat parts' assembly: 2-D bf16 [B, K_j] parts along dim 1 into a
  // contiguous out, always lazy (plain parts as [B, K, 1, 1] pieces).
  std::vector<at::Tensor> list(tensors.begin(), tensors.end());
  const bool flat = !list.empty() && is_xdna(out) && out.dim() == 2 && out.is_contiguous() &&
                    out.scalar_type() == at::ScalarType::BFloat16 && c10::maybe_wrap_dim(dim, 2) == 1 &&
                    std::all_of(list.begin(), list.end(), [&](const at::Tensor& t) {
                      return is_xdna(t) && t.dim() == 2 && t.size(0) == out.size(0) && t.is_contiguous() &&
                             t.scalar_type() == out.scalar_type();
                    });
  // Its 4-D parts (the pieces composite readers match a part's view against):
  // the eager assembly's, else the registry's for out.
  std::vector<at::Tensor> parts;
  if (flat) {
    if (flat_parts::g_assembling) {
      parts = *flat_parts::g_assembling;
    } else {
      std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
      if (const auto* f = flat_parts::live(flat_parts::flats(), out)) parts = f->parts;
    }
    bool same = parts.size() == list.size();
    for (size_t j = 0; same && j < parts.size(); ++j)
      same = parts[j].dim() == 4 && parts[j].size(0) == out.size(0) && parts[j].numel() / out.size(0) == list[j].size(1) &&
             parts[j].storage().is_alias_of(list[j].storage());
    if (same) {
      auto value = std::make_shared<XdnaVirtualValue>();
      value->composite = Composite::FlatCat;
      for (const auto& part : parts) value->operands.push_back(operand_of(part));
      set_lazy_out(out, std::move(value));
      return out;
    }
  }
  // A standalone fully overwritten flat allocation has no old payload
  // to preserve. Keep the existing lazy FlatCat above when its registered
  // consumers can read pieces, otherwise drain directly into out.
  if (flat && !out.storage_offset() && !out.is_neg() && !out.is_conj() && !virtual_value_peek(out) &&
      out.storage().nbytes()==uint64_t(out.numel())*sizeof(uint16_t)) {
    auto* allocation=allocation_from_tensor(out);
    auto width=out.size(1);
    bool exact=allocation && !allocation->pending_value.load(std::memory_order_acquire);
    if (exact) {
      std::lock_guard<std::mutex> lock(allocation->pending_mutex);
      exact=!allocation->pending_host_write;
    }
    for(const auto& input:list) {
      if(input.size(1)>width || input.storage().is_alias_of(out.storage())) {exact=false;break;}
      width-=input.size(1);
    }
    if(exact && !width && try_device_cat(tensors,out,1))return out;
  }
  auto result = cat_xdna(tensors, dim);
  auto value = composite_value(result, Composite::FlatCat);
  if (flat && value && out.sizes() == result.sizes()) {
    auto copy = std::make_shared<XdnaVirtualValue>();
    copy->composite = Composite::FlatCat;
    copy->operands = value->operands;
    set_lazy_out(out, std::move(copy));
    return out;
  }
  if (!out.sizes().equals(result.sizes())) at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
}
