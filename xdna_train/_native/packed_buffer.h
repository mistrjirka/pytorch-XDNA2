#pragma once

#include "xrt_shim.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

// Packed conv3x3w input [groups][chunks][2182][64] bf16 in an XRT BO.  Packing
// writes only real pixels and channels, so a buffer is zeroed when created and
// again whenever the packed (B, C, H, W) changes; released buffers go back to
// a pool by size.  Forward and dX hand theirs to the deferred dW, which needs
// exactly these layouts (no repacking).
struct Conv3x3wPacked {
  ShimBo* bo = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;
  std::array<int64_t, 5> shape{};  // B, C, H, W, chunks of the last pack
  std::map<std::pair<size_t, size_t>, ShimBo*> subs;  // (offset, size)
  // Rows buffers (stage 6) are read by the deferred dW thread and by convs on
  // the main thread at the same time.
  std::mutex subs_mutex;
  // The CPU may hold dirty lines of it (flush_for_npu_read; guarded by
  // subs_mutex).
  bool host_dirty = true;
  // Some producers publish rows without a host crossing. The first actual
  // host observer invalidates mapped lines after the device's output fence.
  std::atomic<bool> host_readback_pending{false};
  // A native sub-BO keeps storage alive, but not this pool's reuse guard.
  std::shared_ptr<Conv3x3wPacked> parent;

  ~Conv3x3wPacked() {
    for (const auto& [range, bo] : subs) if (bo) shim_bo_free(bo);
  }

  // A device-side window of this buffer (cached).
  ShimBo* sub(size_t offset, size_t size) {
    if (offset == 0 && size == bytes) return bo;
    std::lock_guard<std::mutex> lock(subs_mutex);
    auto& b = subs[{offset, size}];
    if (!b) {
      b = shim_bo_subbuffer(bo, size, offset);
      if (!b) throw std::runtime_error(std::string("failed to create conv3x3w sub-buffer: ") + shim_last_error());
    }
    return b;
  }
};

namespace packed_buffer {

// Device-produced data has no dirty host lines. Callers flush later host
// edits before dispatch, just as they do for the whole buffer.
inline std::shared_ptr<Conv3x3wPacked> device_view(const std::shared_ptr<Conv3x3wPacked>& parent,
                                                 size_t offset, size_t bytes) {
  if (!parent || !bytes || offset > parent->bytes || bytes > parent->bytes - offset)
    throw std::invalid_argument("packed view exceeds its parent buffer");
  auto view = std::make_shared<Conv3x3wPacked>();
  view->parent = parent;
  view->bo = parent->sub(offset, bytes);
  view->ptr = static_cast<uint8_t*>(parent->ptr) + offset;
  view->bytes = bytes;
  view->host_dirty = false;
  return view;
}

}  // namespace packed_buffer
