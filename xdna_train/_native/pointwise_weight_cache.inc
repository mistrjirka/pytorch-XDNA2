// Frozen 1x1 coefficients (including spatial-reduction identities) do not
// change between steps. Cache only their numerical objects, never prologues,
// targets or NPU program state. Mutable tensors still require an exact tag.
using PointwiseObjects = std::vector<std::vector<uint8_t>>;
std::shared_ptr<const PointwiseObjects> cached_pointwise_objects(const at::Tensor& weight, int64_t chunks) {
  struct Entry {
    c10::weak_intrusive_ptr<c10::StorageImpl> owner;
    std::array<int64_t, 12> tag;
    std::shared_ptr<const PointwiseObjects> objects;
  };
  static std::mutex mutex;
  static std::map<c10::StorageImpl*, Entry> entries;
  ensure_host_current(weight);
  const auto tag = packed_tag_of(weight, chunks);
  const auto storage = weight.storage();
  auto* identity = storage.unsafeGetStorageImpl();
  std::lock_guard<std::mutex> lock(mutex);
  for (auto it = entries.begin(); it != entries.end();)
    if (it->second.owner.expired()) it = entries.erase(it); else ++it;
  if (const auto it = entries.find(identity); it != entries.end() && it->second.tag == tag) return it->second.objects;
  ScopedMappedCpu phase("npu_conv3x3w.constant_weights");
  const auto w = cpu_alias_unchecked(weight).contiguous();
  auto w3 = at::zeros({w.size(0), w.size(1), 3, 3}, w.options());
  w3.select(3, 1).select(2, 1).copy_(w.select(3, 0).select(2, 0));
  std::vector<int> channels(size_t(chunks), 0), taps(size_t(chunks), 4);
  for (int64_t ch = 0; ch < chunks; ++ch) channels[size_t(ch)] = int(ch * 64);
  auto objects = std::make_shared<PointwiseObjects>();
  for (int64_t ob = 0; ob < Grid::blocks(w.size(0)); ++ob) {
    objects->emplace_back(size_t(chunks) * kObj);
    xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(w3.const_data_ptr()), objects->back().data(),
        int(w.size(0)), int(w.size(1)), int(chunks), channels.data(), taps.data(), int(ob));
  }
  // A shape-changing workload cannot retain an unbounded set of constants.
  // Existing users keep shared objects alive through their own dispatch.
  if (entries.size() >= 16 && !entries.count(identity)) entries.erase(entries.begin());
  entries.insert_or_assign(identity, Entry{storage.getWeakStorageImpl(), tag, objects});
  return objects;
}
