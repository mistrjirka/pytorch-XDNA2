#pragma once

// Opt-in, deliberately intrusive diagnostics for run_resnet_determinism_hw.py.
// No tracing, buffer synchronization or additional tensor ownership in normal runs.
namespace determinism_fixture {
inline FILE* payload() {
  static FILE* const file = []() -> FILE* {
    const auto* path = std::getenv("XDNA_DETERMINISM_FIXTURE_PAYLOAD");
    if (!path) return nullptr;
    auto* f = std::fopen(path, "wb");
    TORCH_CHECK(f, "cannot open determinism fixture payload: ", path);
    return f;
  }();
  return file;
}

// Hash exact bytes, including NaN/sign-zero bits. Use word loads via memcpy
// (BO subviews need not be aligned). These hashes are not security digests.
inline uint64_t hash(const void* data, size_t bytes) {
  auto* p = static_cast<const unsigned char*>(data);
  uint64_t h = 14695981039346656037ull;
  for (; bytes >= 8; p += 8, bytes -= 8) {
    uint64_t w;
    std::memcpy(&w, p, sizeof w);
    h = (h ^ w) * 1099511628211ull;
  }
  for (; bytes; ++p, --bytes) h = (h ^ *p) * 1099511628211ull;
  return h;
}

// The full VGG captures can exceed the available disk space as raw BOs.
// A .zst payload stores each record as independent, length-prefixed zstd
// frames (at most 1 MiB uncompressed per frame), retaining random access.
inline bool write_payload(FILE* f, const void* ptr, size_t bytes) {
  static const bool compressed = std::string_view(std::getenv("XDNA_DETERMINISM_FIXTURE_PAYLOAD")).ends_with(".zst");
  if (!compressed) return bytes == 0 || std::fwrite(ptr, 1, bytes, f) == bytes;
  struct Codec {
    void* library = dlopen("libzstd.so.1", RTLD_NOW | RTLD_LOCAL);
    size_t (*compress)(void*, size_t, const void*, size_t, int) = library ?
        reinterpret_cast<decltype(compress)>(dlsym(library, "ZSTD_compress")) : nullptr;
    size_t (*bound)(size_t) = library ? reinterpret_cast<decltype(bound)>(dlsym(library, "ZSTD_compressBound")) : nullptr;
    unsigned (*error)(size_t) = library ? reinterpret_cast<decltype(error)>(dlsym(library, "ZSTD_isError")) : nullptr;
  };
  static const Codec codec;
  TORCH_CHECK(codec.compress && codec.bound && codec.error, "compressed determinism trace requires libzstd.so.1");
  constexpr size_t block = 1 << 20;
  // The caller serializes payload writes.
  static std::vector<unsigned char> data(codec.bound(block));
  auto* src = static_cast<const unsigned char*>(ptr);
  for (size_t i = 0; i < bytes;) {
    const auto raw = std::min(block, bytes-i);
    const auto encoded = codec.compress(data.data(), data.size(), src+i, raw, 1);
    TORCH_CHECK(!codec.error(encoded) && encoded < (1 << 22), "cannot compress determinism payload frame");
    const uint32_t size = uint32_t(encoded);
    if (std::fwrite(&size, sizeof size, 1, f) != 1 || std::fwrite(data.data(), 1, size, f) != size) return false;
    i += raw;
  }
  return true;
}

inline void emit(const char* kind, const std::string& label, const void* ptr, size_t bytes,
                 bool save, uint64_t before = 0) {
  auto* f = payload();
  if (!f) return;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  const auto offset = save ? std::ftell(f) : -1L;
  if (save) {
    TORCH_CHECK(offset >= 0 && write_payload(f, ptr, bytes) && std::fflush(f) == 0,
                "cannot write determinism fixture payload");
  }
  std::fprintf(stderr, "DET %s %s bytes=%zu before=%016llx hash=%016llx payload=%ld\n",
               kind, label.c_str(), bytes, static_cast<unsigned long long>(before),
               static_cast<unsigned long long>(hash(ptr, bytes)), offset);
}

inline std::vector<amdxdna_drm_query_hwctx> contexts() {
  // This fixture targets the single /dev/accel/accel0 device. Match the
  // dispatch by a delta in the driver's per-context submission counters.
  static const int fd = ::open("/dev/accel/accel0", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return {};
  std::vector<amdxdna_drm_query_hwctx> rows(64);
  amdxdna_drm_get_info info{DRM_AMDXDNA_QUERY_HW_CONTEXTS,
                           uint32_t(rows.size() * sizeof(rows.front())),
                           reinterpret_cast<uintptr_t>(rows.data())};
  if (::ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &info) != 0 ||
      info.buffer_size > rows.size() * sizeof(rows.front())) return {};
  rows.resize(info.buffer_size / sizeof(rows.front()));
  std::erase_if(rows, [](const auto& row) { return row.pid != ::getpid(); });
  return rows;
}

inline void placement(uint64_t dispatch, const std::vector<amdxdna_drm_query_hwctx>& before) {
  bool found = false;
  for (const auto& after : contexts()) {
    const auto old = std::find_if(before.begin(), before.end(), [&](const auto& row) {
      return row.context_id == after.context_id;
    });
    if (old == before.end() || after.command_submissions <= old->command_submissions) continue;
    std::fprintf(stderr, "DET placement %llu id=%u columns=%u+%u submits=%llu migrations=%llu\n",
                 static_cast<unsigned long long>(dispatch), after.context_id, after.start_col, after.num_col,
                 static_cast<unsigned long long>(after.command_submissions - old->command_submissions),
                 static_cast<unsigned long long>(after.migrations));
    found = true;
  }
  if (!found) std::fprintf(stderr, "DET placement %llu unknown\n", static_cast<unsigned long long>(dispatch));
}

inline void buffer(const char* kind, const std::string& label, ShimBo* bo) {
  if (!bo) return;
  TORCH_CHECK(shim_bo_sync_from_device(bo) == 0, "cannot sync determinism fixture buffer: ", shim_last_error());
  const auto* ptr = shim_bo_map(bo);
  TORCH_CHECK(ptr, "cannot map determinism fixture buffer: ", shim_last_error());
  emit(kind, label, ptr, shim_bo_size(bo), true);
}
}
