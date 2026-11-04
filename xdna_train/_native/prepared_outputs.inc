// Prepared values own producer rows, never the destination storage. Publish at
// the original Node event so earlier readers still see the previous value.
std::shared_ptr<XdnaVirtualValue> prepared_row_value(const at::Tensor& tensor) {
  TORCH_CHECK(is_xdna(tensor), "XDNA prepared result must be an XDNA tensor");
  auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  TORCH_CHECK(allocation && !allocation->pending_value.load(), "XDNA prepared result is not ready");
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    TORCH_CHECK(!allocation->pending_host_write, "XDNA prepared result has pending host work");
  }
  std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
  const auto& value = allocation->virtual_value;
  TORCH_CHECK(value && value->rows && value->segments.empty() && value->operands.empty() &&
              !value->pending_dx && value->composite == XdnaVirtualValue::Composite::None,
              "XDNA prepared result must contain completed raw rows");
  TORCH_CHECK(tensor.sizes() == c10::IntArrayRef(value->sizes) &&
              tensor.strides() == c10::IntArrayRef(value->strides) &&
              tensor.storage_offset() == value->storage_offset && tensor.dtype() == value->dtype,
              "XDNA prepared result view changed");
  // The destination gets its own metadata. Sharing the row owner is enough.
  return std::make_shared<XdnaVirtualValue>(*value);
}

void stage_node_results(DeferredNode& node, std::vector<at::Tensor> results) {
  TORCH_CHECK(!node.done && !node.prepared_results, "XDNA node already has a prepared result");
  TORCH_CHECK(!results.empty() && results.size() == node.out_meta.size(), "XDNA prepared return count");
  std::vector<PreparedResult> prepared;
  prepared.reserve(results.size());
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& result = results[i];
    const auto& meta = node.out_meta[i];
    TORCH_CHECK(result.defined() == meta.defined, "XDNA prepared return definition changed");
    if (result.defined()) {
      TORCH_CHECK(result.sizes().equals(meta.sizes) && result.scalar_type() == meta.dtype,
                  "XDNA prepared return shape or dtype changed");
      auto rows = prepared_row_value(result);
      if (meta.alias_arg >= 0) {
        prepared.emplace_back(std::move(rows));
        continue;
      }
    }
    TORCH_CHECK(meta.alias_arg < 0, "XDNA prepared alias is undefined");
    prepared.emplace_back(std::move(results[i]));
  }
  // An alias retains only rows, even if the supplied tensor is the target
  // itself. Retaining that Tensor would cycle through its pending writer.
  node.prepared_results = std::move(prepared);
}

void publish_node_results(DeferredNode& node, torch::jit::Stack& arguments) {
  TORCH_CHECK(node.prepared_results && node.prepared_results->size() == node.out_meta.size(),
              "XDNA missing prepared returns");
  auto& results = *node.prepared_results;
  std::vector<std::shared_ptr<XdnaVirtualValue>> values(results.size());
  std::unordered_set<c10::StorageImpl*> written;
  torch::jit::Stack outputs;
  outputs.reserve(results.size());
  // Validate every destination and allocate all new metadata before any write.
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& meta = node.out_meta[i];
    if (meta.alias_arg < 0) {
      outputs.emplace_back(std::get<at::Tensor>(results[i]));
      continue;
    }
    TORCH_CHECK(size_t(meta.alias_arg) < arguments.size() && arguments[size_t(meta.alias_arg)].isTensor(),
                "XDNA prepared alias argument is missing");
    const auto& target = arguments[size_t(meta.alias_arg)].toTensor();
    TORCH_CHECK(is_xdna(target) && target.dim() == 4 && target.is_contiguous() &&
                target.storage_offset() == 0 && target.scalar_type() == at::ScalarType::BFloat16 &&
                target.sizes().equals(meta.sizes) && target.strides().equals(meta.strides) &&
                target.scalar_type() == meta.dtype && target.numel() > 0 &&
                uint64_t(target.numel()) <= SIZE_MAX / 2 &&
                uint64_t(target.numel()) * 2 == target.storage().nbytes(),
                "XDNA prepared alias requires its exact whole-storage view");
    TORCH_CHECK(written.insert(target.storage().unsafeGetStorageImpl()).second,
                "XDNA prepared returns write the same storage twice");
    values[i] = std::get<std::shared_ptr<XdnaVirtualValue>>(results[i]);
    TORCH_CHECK(values[i] && values[i]->rows, "XDNA prepared alias rows are missing");
    outputs.emplace_back(target);
  }
  for (size_t i = 0; i < results.size(); ++i) {
    if (!values[i]) continue;
    const auto& target = outputs[i].toTensor();
    auto* allocation = allocation_from_tensor(target);
    wait_pending_host_write(allocation);
    materialize_dependents(allocation);
    release_pending_host_write(allocation);
    allocation->pending_value.store(false, std::memory_order_release);
    set_virtual_value(target, std::move(values[i]));
    ++allocation->write_epoch;
  }
  // Fresh returns still go through adopt_result in the normal node executor.
  for (size_t i = 0; i < results.size(); ++i)
    if (node.out_meta[i].alias_arg < 0) outputs[i] = c10::IValue(std::move(std::get<at::Tensor>(results[i])));
  arguments.swap(outputs);
  node.prepared_results.reset();
}
