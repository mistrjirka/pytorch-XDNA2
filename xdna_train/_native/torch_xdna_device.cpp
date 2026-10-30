#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/InferSize.h>
#include <ATen/TensorUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/set_native.h>
#include <ATen/ops/unfold_native.h>
#include <ATen/native/ComplexHelper.h>
#include <ATen/ops/convolution_ops.h>
#include <ATen/ops/convolution_backward_ops.h>
#include <ATen/ops/mm_ops.h>
#include <ATen/ops/addmm_ops.h>
#include <ATen/ops/bmm_ops.h>
#include <ATen/ops/mul_ops.h>
#include <ATen/ops/div_ops.h>
#include <ATen/ops/sqrt_ops.h>
#include <ATen/ops/addcmul_ops.h>
#include <ATen/ops/addcdiv_ops.h>
#include <ATen/ops/lerp_ops.h>
#include <ATen/ops/sigmoid_ops.h>
#include <ATen/ops/sub_ops.h>
#include <ATen/ops/mse_loss_ops.h>
#include <ATen/ops/smooth_l1_loss_ops.h>
#include <ATen/ExpandUtils.h>
#include <ATen/ops/add.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/leaky_relu.h>
#include <ATen/ops/avg_pool3d.h>
#include <ATen/ops/avg_pool3d_backward.h>
#include <ATen/ops/leaky_relu_backward.h>
#include <ATen/ops/upsample_nearest2d.h>
#include <ATen/ops/upsample_nearest2d_backward.h>
#include <ATen/ops/native_batch_norm.h>
#include <ATen/ops/native_batch_norm_backward.h>
#include <ATen/ops/relu_ops.h>
#include <ATen/ops/threshold_backward_ops.h>
#include <ATen/ops/add_ops.h>
#include <ATen/ops/clone_native.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/autocast_mode.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/Allocator.h>
#include <c10/core/CPUAllocator.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StorageImpl.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <ATen/core/boxing/impl/boxing.h>
#include <ATen/core/enum_tag.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/extension.h>
#include "xrt_shim.h"
#include "conv_pack.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <array>
#include <filesystem>
#include <spawn.h>
#include <sys/wait.h>
#include <fstream>
#include <map>
#include <set>
#include <future>
#include <condition_variable>
#include <deque>
#include <functional>
#include <thread>
#include <memory>
#include <string>

extern "C" void* shim_bo_map(ShimBo*);
extern "C" size_t shim_bo_size(ShimBo*);
extern "C" void xdna_conv_set_threads(int);
extern "C" double xdna_region_sqdiff_sum_bf16(const uint16_t*, const uint16_t*, int64_t, int);
extern "C" void xdna_region_relu_bf16(const uint16_t*, uint16_t*, int64_t, int);
extern "C" void xdna_region_relu_maxpool2_bf16(
    const uint16_t*, uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int);
extern "C" void xdna_region_addtap_bf16(
    const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int64_t, float, int);
extern "C" void xdna_region_relu_bwd_bf16(
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int64_t,
    float, int);
extern "C" void xdna_region_bn_fwd_bf16(
    const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, uint16_t*, uint16_t*, float*,
    float*, int64_t, int64_t, int64_t, float, float, float, int, int);
extern "C" void xdna_region_bn_stats_bf16(
    const uint16_t*, uint16_t*, uint16_t*, float*, float*, float*, int64_t, int64_t, int64_t,
    float, float, int, int);
extern "C" void xdna_region_bn_bwd_bf16(
    const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, const float*, const float*,
    uint16_t*, uint16_t*, uint16_t*, int64_t, int64_t, int64_t, float, int, int);
extern "C" void xdna_region_maxpool2_bwd_bf16(
    const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int);
extern "C" void xdna_pack_conv3x3_halo_padded_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int);
extern "C" void xdna_pack_conv3x3_halo_padded_channels_last_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int);
extern "C" void xdna_yxbc_to_channels_last_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int);
extern "C" void xdna_pack_conv3x3_halo_padded_channels_last_stripe_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int, int);
extern "C" void xdna_yxbc_slice_stripe_to_channels_last_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int, int, int, int);
extern "C" void xdna_pack_conv3x3_weight_fwd_bf16(
    const uint16_t*, uint16_t*, int, int);
extern "C" void xdna_pack_conv3x3_weight_dx_slice_bf16(
    const uint16_t*, uint16_t*, int, int, int, int);
extern "C" void xdna_pack_conv3x3_weight_dx_slice_padded_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int);
extern "C" void xdna_yxbc_slice_stripe_to_channels_last_partial_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int, int, int, int, int);
extern "C" void xdna_conv3x3w_pack_input_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int);
extern "C" void xdna_nchw_to_rows_bf16(const uint16_t*, uint16_t*, int, int, int, int, int);
extern "C" void xdna_conv3x3w_pack_weights_bfp16(
    const uint16_t*, uint8_t*, int, int, int, int);
extern "C" void xdna_conv3x3w_pack_weights_dx_bfp16(
    const uint16_t*, uint8_t*, int, int, int, int);
extern "C" void xdna_conv3x3w_unpack_output_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int);
extern "C" void xdna_conv3x3w_pack_input_range_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int, int);
extern "C" void xdna_conv3x3w_unpack_output_range_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int, int, int);
extern "C" void xdna_conv3x3w_pack_input_strips_range_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int, int, int, int, int);
extern "C" void xdna_leaky_backward_pw_bf16(
    const uint16_t*, const uint16_t*, uint16_t*, int, int, long, const float*, const float*,
    float);
extern "C" void xdna_relu_backward_pw_bf16(
    const uint16_t*, const uint16_t*, uint16_t*, int, int, long, const float*, const float*);
extern "C" void xdna_add_pw_bf16(
    const uint16_t*, const float*, const float*, int, float,
    const uint16_t*, const float*, const float*, int, float,
    uint16_t*, int, int, long);
extern "C" void xdna_conv3x3w_unpack_output_strips_range_bf16(
    const uint16_t*, uint16_t*, int, int, int, int, int, int, int, int, int, int);
extern "C" int shim_dispatch_poisoned(void);
extern "C" ShimRun* shim_run_kernel_start(
    ShimKernel*, unsigned int, ShimBo*, size_t, ShimBo* const*, size_t);

// The boxed CPU fallback (defined below), for the eager path of ops that have
// an XDNA kernel only for some inputs.
void xdna_cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack);

namespace {

constexpr c10::DeviceType kXdnaType = c10::DeviceType::PrivateUse1;
constexpr size_t kPageAlignment = 4096;
constexpr uint64_t kXdnaAllocationMagic = 0x58444e41424f3031ULL; // "XDNABO01"
thread_local c10::DeviceIndex g_current_device = 0;

// Lazy graph (XDNA_LAZY_GRAPH): non-zero while a backend kernel, a deferred
// node or a host job runs.  Ops issued from there always run eagerly, and so
// never wait for the graph lock that the thread waiting for them may hold.
thread_local int g_lazy_inside = 0;
// The node execute_node is running on this thread (lookahead for its kernel).
thread_local const struct DeferredNode* g_lazy_running = nullptr;
struct LazyInside {
  LazyInside() { ++g_lazy_inside; }
  ~LazyInside() { --g_lazy_inside; }
  LazyInside(const LazyInside&) = delete;
  LazyInside& operator=(const LazyInside&) = delete;
};

// Intra-op width for host (CPU) compute issued from XDNA kernels.
//
// Autograd runs backward for non-CPU devices on its own worker thread, and the
// CPU dW overlap uses std::async/queue threads.  Fresh threads take their
// OpenMP width from ATen's process-wide value, which other code lowers:
// DataLoader(pin_memory=True) calls torch.set_num_threads(1) in its pin
// thread.  Every XDNA backward op then ran single-threaded (4x slower style-transfer
// step).  Follow the width the user sets on the thread that loaded the
// backend (the Python main thread) and apply it to every other thread
// before host compute.  XDNA_HOST_THREADS=N pins the width instead.
// Per-thread placement override for the general 3x3 conv family (set by training
// regions for their own convolutions): 0 = cost model, 1 = NPU if it can run,
// 2 = CPU.  g_conv3x3w_npu_runs counts convolutions actually executed on the NPU.
thread_local int g_conv_placement = 0;
// Set around the dW of a conv whose dX ran inside a backward chain: its dW
// goes to the NPU dW program whatever its size (the size floor is for a CPU
// dW that overlaps the conv's NPU dX; behind a chain there is none, it would
// be serial host work).
thread_local bool g_conv_dw_npu = false;

// Measured placement, per forward conv shape (like cudnn.benchmark): the cost
// model's CPU constant only holds in one power state (power-saver: lab04's
// stride-2 conv2 ran 11.3 ms on the CPU, the model expected 2.7; the NPU took
// 3.3).  The first forward calls of a shape run on the NPU (2 warm-up calls:
// the piece streams and their buffers come into use on the second; then the
// best of 2 timed) and on the CPU (1 warm-up: oneDNN builds its primitive;
// best of 2 timed); later calls, and the dX of that conv in backward, take
// the faster path.
// TODO: decided once per process; re-measure if the power state changes
// mid-run (trigger: a long run switching between AC and battery).
struct ConvMeasure {
  // Calls done: 0-1 NPU warm-up, 2-3 NPU timed, 4 CPU warm-up, 5-6 CPU timed,
  // kDecided: choice made.
  static constexpr int kCpuFirst = 4, kDecided = 7;
  int state = 0;
  double npu_ms = 1e30, cpu_ms = 1e30;  // best timed call
  bool npu = false;
};
using ConvMeasureKey = std::array<int64_t, 7>;  // B, cin, cout, H, W, stride, kernel

bool conv_measure_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("XDNA_CONV3X3W_MEASURE");
    const char* f = std::getenv("XDNA_CONV3X3W_FORCE");
    return !(e && e[0] == '0') && !(f && f[0] != 0 && std::strcmp(f, "0") != 0);
  }();
  return on;
}

// Stable addresses (std::map nodes); only the thread running convs updates
// them, and the step autotuner overrides `npu` between steps.
std::mutex& conv_measure_mutex() {
  static auto* m = new std::mutex();
  return *m;
}
std::map<ConvMeasureKey, ConvMeasure>& conv_measure_table() {
  static auto* table = new std::map<ConvMeasureKey, ConvMeasure>();
  return *table;
}
ConvMeasure* conv_measure(const ConvMeasureKey& k) {
  std::lock_guard<std::mutex> lock(conv_measure_mutex());
  return &conv_measure_table()[k];
}

std::optional<ConvMeasureKey> conv_measure_key(const at::Tensor& input, const at::Tensor& weight,
                                               c10::SymIntArrayRef stride) {
  if (input.dim() != 4 || weight.dim() != 4 || stride.size() != 2) return std::nullopt;
  return ConvMeasureKey{input.size(0), input.size(1), weight.size(0), input.size(2), input.size(3),
                        stride[0].expect_int(), weight.size(2)};
}

// A conv on the NPU whose input the core can read without a host pack (the
// stage 7 prologue, a P2 multi-source cat) runs that way ("direct") or packed,
// whichever its timed calls found faster.  The pack can hide behind the NPU
// (run() packs piece j + 1 while piece j runs), while the direct path adds
// NPU work (the dW input's materialize): lab04 conv11 17.1 ms packed vs 22.8
// direct, and its materialize delayed the next conv 8 ms.  Each timed call
// therefore waits for its own materialize.  Calls: 0 direct warm-up, 1-2
// direct timed, 3 packed warm-up, 4-5 packed timed.  Measured only once the
// shape's NPU placement is decided.
// TODO: shapes, not call sites (as ConvMeasure): lab04's 14 ResNet convs move
// together.  Revisit with a placement key per call site.
struct ConvVariantMeasure {
  static constexpr int kDecided = 6;
  int state = 0;
  double direct_ms = 1e30, pack_ms = 1e30;
  bool direct = true;
  bool direct_now() const { return state < kDecided ? state < 3 : direct; }
  bool timed() const { return state < kDecided && state % 3 != 0; }
};
// ConvMeasureKey + 1 prologue / 2 multi-source.
using ConvVariantKey = std::array<int64_t, 8>;
ConvVariantMeasure* conv_variant_measure(const ConvMeasureKey& k, int kind) {
  static auto* table = new std::map<ConvVariantKey, ConvVariantMeasure>();
  ConvVariantKey key{};
  std::copy(k.begin(), k.end(), key.begin());
  key[7] = kind;
  std::lock_guard<std::mutex> lock(conv_measure_mutex());
  return &(*table)[key];
}

// The placement plan() uses for 3x3 convs on this thread (0 cost model, 1 NPU,
// 2 CPU), set around a plan by the measuring callers.
thread_local int g_conv_choice = 0;
at::Tensor xdna_empty_like_layout(const at::Tensor& reference);
struct Conv3x3wPacked;
// Set by stride2_input_grad around its phase plans (Conv3x3wPlan::tap_class).
thread_local int g_conv_tap_class = 0;
// A packed input for the next run() on this thread whose input shape matches
// (the 4 dX phases share dY's pack); run() takes it, or packs and leaves it here.
thread_local std::shared_ptr<Conv3x3wPacked> g_conv_shared_input;
thread_local bool g_conv_share_input = false;
// The forward entry sets this around its try_forward: only there can the CPU
// alternative be timed.  try_forward leaves the shape to time on the CPU in
// g_conv_cpu_sample.
thread_local bool g_conv_measure_call = false;
thread_local ConvMeasure* g_conv_cpu_sample = nullptr;

// The measured choice for a conv shape, 0 while undecided.
int conv_measured_choice(const at::Tensor& input, const at::Tensor& weight, c10::SymIntArrayRef stride) {
  if (!conv_measure_enabled() || g_conv_placement != 0) return 0;
  auto k = conv_measure_key(input, weight, stride);
  if (!k) return 0;
  const auto* m = conv_measure(*k);
  return m->state == ConvMeasure::kDecided ? (m->npu ? 1 : 2) : 0;
}
// Program switches: consecutive dispatches on different hardware contexts
// (one per xclbin) make the firmware swap the array's configuration (~3 ms
// each, measured in plan step 4).  Counted per "from->to" for the stats.
std::mutex g_switch_mutex;
const void* g_last_kernel = nullptr;
std::string g_last_label;
std::map<std::string, uint64_t> g_switches;
void note_dispatch(const void* kernel, const std::string& label) {
  std::lock_guard<std::mutex> lock(g_switch_mutex);
  if (kernel != g_last_kernel) {
    if (g_last_kernel) ++g_switches[g_last_label + "->" + label];
    g_last_kernel = kernel;
    g_last_label = label;
  }
}
std::atomic<int64_t> g_conv3x3w_npu_runs{0};
std::atomic<int64_t> g_conv_epilogue_runs{0};  // stage 9: dX runs with the epilogue
std::atomic<int64_t> g_conv3x3w_prologue_runs{0};  // of those, with the stage 7 prologue
std::atomic<int64_t> g_conv3x3w_materialize_runs{0};  // P1: dW inputs written by the NPU
std::atomic<int64_t> g_conv3x3w_multi_runs{0};  // P2: cat inputs read from their sources' rows

std::atomic<int> g_host_threads{0};
std::thread::id g_host_threads_owner;
bool g_host_threads_fixed = false;

void init_host_threads() {
  g_host_threads_owner = std::this_thread::get_id();
  if (const char* raw = std::getenv("XDNA_HOST_THREADS")) {
    const int parsed = std::atoi(raw);
    if (parsed > 0) {
      g_host_threads.store(parsed, std::memory_order_relaxed);
      g_host_threads_fixed = true;
      return;
    }
  }
  g_host_threads.store(at::get_num_threads(), std::memory_order_relaxed);
}

void sync_host_threads() {
  if (std::this_thread::get_id() == g_host_threads_owner) {
    if (!g_host_threads_fixed) {
      g_host_threads.store(at::get_num_threads(), std::memory_order_relaxed);
    }
    return;
  }
  const int want = g_host_threads.load(std::memory_order_relaxed);
  if (want > 0 && at::get_num_threads() != want) {
    at::set_num_threads(want);
  }
}

ShimDevice* xdna_device();

// One hardware context per program file: families whose streams share a
// program (dW and Adam on weight_update.xclbin) then dispatch without a
// switch between them.  Contexts live as long as the process.
ShimKernel* load_program_kernel(const std::filesystem::path& xclbin) {
  static std::mutex mutex;
  static auto* kernels = new std::map<std::string, ShimKernel*>();
  std::lock_guard<std::mutex> lock(mutex);
  auto& kernel = (*kernels)[xclbin.string()];
  if (!kernel) kernel = shim_kernel_load(xdna_device(), xclbin.c_str(), nullptr, QOS_PRIORITY_NONE);
  return kernel;
}

// Instruction buffers come from one limited driver pool shared by every
// program's streams (CREATE_BO fails with EAGAIN when it is full: two zoo
// models in one process).  A failed allocation first releases cached
// streams (instr_evictors: replay arenas of other graphs, least recently
// used first) and retries.
// TODO: the per-op runtimes' stream caches are not evictable yet; the
// partition (plan B5) should count instruction memory as a resource.
std::vector<std::function<bool()>>& instr_evictors() {
  static auto* v = new std::vector<std::function<bool()>>();  // process lifetime
  return *v;
}
ShimBo* alloc_instr_bo(ShimKernel* kernel, size_t bytes) {
  for (;;) {
    if (auto* bo = shim_bo_alloc(xdna_device(), kernel, bytes, 1, shim_kernel_group_id(kernel, 1))) return bo;
    bool freed = false;
    for (auto& evict : instr_evictors())
      if ((freed = evict())) break;
    if (!freed) return nullptr;
  }
}

enum class XdnaCoherency : uint8_t {
  Clean = 0,
  HostDirty = 1,
  DeviceDirty = 2,
};

struct CachedBo {
  ShimBo* bo = nullptr;
  void* mapped = nullptr;
  size_t bytes = 0;
  // The CPU wrote this buffer after its last flush, so its cache lines may be
  // dirty.  A tensor recycling it starts HostDirty, not Clean.
  bool host_dirty = false;
};

// Tensor storage is host-only BOs (shim flag 2): mapped host memory the NPU DMAs
// from and to, which the coherency tracking below flushes explicitly.
constexpr int kTensorBoFlag = 2;

struct XdnaBoCache {
  std::mutex mutex;
  std::unordered_map<size_t, std::vector<CachedBo>> free;
  size_t cached_bytes = 0;
  size_t max_cached_bytes = size_t(512) << 20;
  uint64_t fresh_allocations = 0;
  uint64_t reuses = 0;

  XdnaBoCache() {
    if (const char* raw = std::getenv("XDNA_BO_CACHE_MB")) {
      char* end = nullptr;
      const unsigned long long mb = std::strtoull(raw, &end, 10);
      if (end != raw && mb > 0) {
        max_cached_bytes = static_cast<size_t>(mb) << 20;
      }
    }
  }

  CachedBo acquire(size_t bytes) {
    {
      std::lock_guard<std::mutex> guard(mutex);
      auto it = free.find(bytes);
      if (it != free.end() && !it->second.empty()) {
        CachedBo out = it->second.back();
        it->second.pop_back();
        cached_bytes -= out.bytes;
        ++reuses;
        return out;
      }
    }

    ShimBo* bo =
        shim_bo_alloc(xdna_device(), nullptr, bytes, kTensorBoFlag, 0);
    TORCH_CHECK(
        bo != nullptr,
        "XDNA XRT BO allocation failed for ",
        bytes,
        " bytes: ",
        shim_last_error());
    void* mapped = shim_bo_map(bo);
    if (mapped == nullptr) {
      shim_bo_free(bo);
      TORCH_CHECK(false, "XDNA XRT BO map failed: ", shim_last_error());
    }
    {
      std::lock_guard<std::mutex> guard(mutex);
      ++fresh_allocations;
    }
    return CachedBo{bo, mapped, bytes};
  }

  void release(CachedBo item) {
    if (item.bo == nullptr) {
      return;
    }
    // After an unabortable dispatch timeout the NPU may still write this
    // buffer: never recycle it into a tensor.
    if (shim_dispatch_poisoned()) {
      return;
    }
    std::lock_guard<std::mutex> guard(mutex);
    if (cached_bytes + item.bytes <= max_cached_bytes) {
      cached_bytes += item.bytes;
      free[item.bytes].push_back(item);
      return;
    }
    shim_bo_free(item.bo);
  }

  void empty() {
    std::unordered_map<size_t, std::vector<CachedBo>> old;
    {
      std::lock_guard<std::mutex> guard(mutex);
      old.swap(free);
      cached_bytes = 0;
    }
    for (auto& [_, items] : old) {
      for (auto& item : items) {
        if (item.bo != nullptr) {
          shim_bo_free(item.bo);
        }
      }
    }
  }
};

XdnaBoCache& bo_cache() {
  // Intentionally process-lifetime. Avoid static-destruction order hazards
  // between PyTorch storage and XRT during interpreter shutdown.
  static XdnaBoCache* cache = new XdnaBoCache();
  return *cache;
}


// A deferred host job (the NPU dW of a conv3x3w gradient) that fills a mapped
// BO after the producing op returned.  Whoever needs the result first runs it:
// the gradient's reader, or the launcher thread once the NPU input-gradient
// chain of the step has ended.  Unlike std::async(deferred), whose state
// always reports "deferred", the state here says whether the job has started,
// so the allocator can drop a job nobody started but must wait for a running
// one (it writes into the BO that is being released).
struct DeferredHostJob {
  enum class State { Pending, Running, Done, Dropped };

  explicit DeferredHostJob(std::function<void()> work) : fn(std::move(work)) {}

  // True if the caller now owns the run (Pending -> Running).
  bool claim() {
    std::lock_guard<std::mutex> lock(m);
    if (state != State::Pending) return false;
    state = State::Running;
    return true;
  }

  void run_claimed() {
    std::exception_ptr failure;
    LazyInside inside;
    try {
      fn();
    } catch (...) {
      failure = std::current_exception();
    }
    fn = nullptr;  // drops the packed operands
    {
      std::lock_guard<std::mutex> lock(m);
      err = failure;
      state = State::Done;
    }
    cv.notify_all();
  }

  // The claimer did the work another way (the weight-update submission runs
  // a dW job's passes inside its joined stream): drop the work, done.
  void complete_claimed(std::exception_ptr failure = nullptr) {
    fn = nullptr;
    {
      std::lock_guard<std::mutex> lock(m);
      err = failure;
      state = State::Done;
    }
    cv.notify_all();
  }

  // Reader side: run the job if nobody did, else wait for it; every call
  // rethrows a failure, like shared_future::get().
  void run_or_wait() {
    if (claim()) run_claimed();
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [&] { return state == State::Done || state == State::Dropped; });
    if (err) std::rethrow_exception(err);
  }

  // Allocator side: an unstarted job is dropped, a started one is awaited.
  // Returns the failure of a job that ended in error, never throws.
  std::exception_ptr release() {
    std::unique_lock<std::mutex> lock(m);
    if (state == State::Pending) {
      state = State::Dropped;
      fn = nullptr;
      cv.notify_all();
      return nullptr;
    }
    cv.wait(lock, [&] { return state == State::Done || state == State::Dropped; });
    return err;
  }

  std::mutex m;
  std::condition_variable cv;
  State state = State::Pending;
  std::exception_ptr err;
  std::function<void()> fn;
  std::atomic<bool> consumed{false};  // a reader has asked for it (epoch bookkeeping)
  bool ends_dw_epoch = true;  // a dW: its first reader ends the async dW epoch
};

// Runs registered DeferredHostJobs on a helper thread when kicked.  The kick
// comes from the conv backward after the last NPU dX of the step (learned from
// the previous steps, see AsyncDwPolicy), so the dW passes run while the CPU
// finishes the rest of backward.  A job a reader already started is skipped.
class DeferredJobLauncher {
 public:
  static DeferredJobLauncher& instance() {
    static auto* launcher = new DeferredJobLauncher();  // process lifetime
    return *launcher;
  }

  void add(std::shared_ptr<DeferredHostJob> job) {
    std::lock_guard<std::mutex> lock(m_);
    queue_.push_back(std::move(job));
  }

  // Wake the thread for everything registered so far.
  void kick() {
    {
      std::lock_guard<std::mutex> lock(m_);
      if (queue_.empty()) return;
      if (!thread_started_) {
        thread_started_ = true;
        std::thread([this] { loop(); }).detach();
      }
      for (auto& job : queue_) ready_.push_back(std::move(job));
      queue_.clear();
      ++kicks_;
    }
    cv_.notify_one();
  }

  // Jobs registered but not yet kicked are dropped from the list once they ran.
  void forget_unkicked() {
    std::lock_guard<std::mutex> lock(m_);
    queue_.clear();
  }

  uint64_t kicks() const { return kicks_.load(); }
  uint64_t started_by_thread() const { return started_.load(); }

 private:
  void loop() {
    for (;;) {
      std::shared_ptr<DeferredHostJob> job;
      {
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait(lock, [&] { return !ready_.empty(); });
        job = std::move(ready_.front());
        ready_.pop_front();
      }
      if (job->claim()) {
        ++started_;
        job->run_claimed();
      }
    }
  }

  std::mutex m_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<DeferredHostJob>> queue_, ready_;
  bool thread_started_ = false;
  std::atomic<uint64_t> kicks_{0};
  std::atomic<uint64_t> started_{0};
};


// When to start the deferred dWs early.  A training step has a fixed number K
// of NPU dX calls in backward; after the K-th one the NPU is idle while the CPU
// finishes the rest of backward, so the dWs run then instead of at the
// optimizer.  K is the dX count of the previous step, trusted once two steps in
// a row agree; any other graph never starts early and keeps the lazy behaviour.
// XDNA_ASYNC_DW=0 turns this off.
struct AsyncDwPolicy {
  std::atomic<int> epoch_dx{0};   // NPU dX calls since the last consumed dW
  std::atomic<int> last_epoch{0};
  std::atomic<int> stable{0};     // K, or 0 while not yet known
};

AsyncDwPolicy& async_dw_policy() {
  static auto* policy = new AsyncDwPolicy();
  return *policy;
}

bool async_dw_enabled() {
  static const bool enabled = []() {
    const char* raw = std::getenv("XDNA_ASYNC_DW");
    return !(raw != nullptr && raw[0] == '0');
  }();
  return enabled;
}

void async_dw_count_dx() {
  if (async_dw_enabled()) ++async_dw_policy().epoch_dx;
}

// A reader asked for a deferred dW: the step's backward is over.
void async_dw_epoch_end() {
  auto& policy = async_dw_policy();
  const int n = policy.epoch_dx.exchange(0);
  if (n <= 0) return;
  if (n == policy.last_epoch.load()) {
    policy.stable = n;
  } else {
    policy.last_epoch = n;
    policy.stable = 0;
  }
  DeferredJobLauncher::instance().forget_unkicked();
}

void async_dw_maybe_kick() {
  if (!async_dw_enabled()) return;
  auto& policy = async_dw_policy();
  const int k = policy.stable.load();
  // >=: a dW created after the learned point (a conv without dX) starts at once too.
  if (k > 0 && policy.epoch_dx.load() >= k) DeferredJobLauncher::instance().kick();
}

// Codes shared with the kernels in conv_pack.cpp (kAct*).
enum class XdnaAct : int { None = 0, Leaky = 1, Relu = 2 };

// Channels of a lazy value: act(up(source) * scale + shift) per channel, with
// up() a nearest upsample by an integer factor (XdnaPackSegment).
struct XdnaLazySegment {
  at::Tensor source;            // contiguous NCHW bf16, never lazy itself
  uint64_t source_epoch = 0;    // write_epoch of source when recorded
  int64_t up = 1;
  std::vector<float> scale, shift;  // per channel, empty: no affine
  XdnaAct act = XdnaAct::None;
  float slope = 0.f;            // Leaky only
  // An im2col tap (stem_im2col): pixel (y, x) reads source (y + dy, x + dx),
  // zero outside.  up == 1 and an NCHW source only.
  int dy = 0, dx = 0;
};

struct Conv3x3wPacked;

// Stage 4: a conv3x3w output kept as the NPU wrote it, or a host-computed
// tensor on the same grid, unpacked to NCHW only when something reads it that
// way.  Grid row r (strip layout) holds channel k at
// base[(k / 128) * block_stride + r * row_stride + k % 128] (XdnaRowsRef):
// the NPU writes 128-channel blocks (row_stride 128), the host NHWC.
// Stage 6: `npu` is set when the buffer is an NPU buffer the next conv can
// read as its input directly (no pack): grid row r at buffer row r + margin
// (margin = wp + 1, so buffer row q is padded-grid input row q), and every
// other buffer row (margin, padding pixels, tail) zero.
// Stage 7: a conv output the NPU wrote (block_stride != 128) can also have
// `npu` and a margin, but its padding rows hold the conv's border outputs:
// only a conv with the prologue (which zeroes them) reads it directly.
struct XdnaConvRows {
  std::shared_ptr<void> buffer;  // keeps the memory alive
  const uint16_t* base = nullptr;
  int64_t block_stride = 0, row_stride = 128;  // elements
  int64_t strips = 1, strip_out = 0, wp = 0, rows = 0;
  Conv3x3wPacked* npu = nullptr;  // owned by `buffer`
  int64_t margin = 0;
};

// A lazy value (XDNA_LAZY_POINTWISE): its segments concatenated along the
// channels, not written yet.  Or, with `rows` set instead of segments, the
// output of a conv that is still in the NPU's layout.  A consumer that reads every element anyway (the
// conv3x3w pack) computes it while reading the sources; any other access
// writes the bytes first (materialize_virtual).  Only for contiguous NCHW bf16.
struct PendingConvDx;

struct XdnaVirtualValue {
  std::vector<XdnaLazySegment> segments;
  std::shared_ptr<XdnaConvRows> rows;
  // Stage 9: a dX conv not run yet (rows empty until then): its gradient's
  // first reader runs it, or, if that is the activation backward it can fold
  // in, runs it with the epilogue instead (act_backward_by_epilogue).
  std::shared_ptr<PendingConvDx> pending_dx;
  // A composite of whole tensors, `operands` (producer views; their epochs are
  // checked like segment sources): a 2-D cat along dim 1 of flattened 4-D
  // tensors (FlatCat, a perceptual loss's feature vector), an elementwise op
  // of equally shaped tensors (Elementwise: ew_code, a kEw* code of
  // conv_pack.h, on operands a[, b]), or every element ew_alpha (Fill, a bf16
  // value: a mean's gradient).  No segments, no rows: only the composite
  // readers (run_ew) and materialize_virtual read it.  Never 4-D, so the
  // 4-D readers of segment / rows values (conv pack, rows kernels) never see
  // one.
  enum class Composite { None, FlatCat, Elementwise, Fill } composite = Composite::None;
  int ew_code = 0;
  float ew_alpha = 0.f;
  std::vector<XdnaLazySegment> operands;
  // Elementwise: piece p computed into rows (composite_piece_operand).
  struct PieceRows {
    std::mutex mutex;
    std::vector<at::Tensor> rows;
  };
  std::shared_ptr<PieceRows> piece_rows;  // set for Elementwise values
  // The producer's view, so it can be materialized from the storage alone (an
  // alias with other sizes, a storage resize, a dependent of another storage).
  std::vector<int64_t> sizes, strides;
  int64_t storage_offset = 0;
  caffe2::TypeMeta dtype;
};

std::atomic<uint64_t> g_lazy_created{0}, g_lazy_consumed{0}, g_lazy_materialized{0};
std::atomic<uint64_t> g_bn_stats_reused{0};

// Per-channel sum and sum of squares of a tensor's values, computed by the
// conv3x3w unpack that wrote it.  Valid while the allocation's write epoch and
// the tensor's view are unchanged.
struct XdnaChannelStats {
  std::vector<double> sum, sumsq;  // of the values (a conv output), empty for a gradient
  // A gradient written by an activation backward: sum of it and of it times
  // the raw rows at grad_source (the activation input's source, a BatchNorm's
  // input), so that BatchNorm backward skips its statistics pass.
  std::vector<double> grad_sum, grad_dot;
  const void* grad_source = nullptr;
  // A chain's coef stage computed the BatchNorm of this conv output on the
  // NPU (fp32 mean, invstd) and its consumers used those.  The BatchNorm
  // node takes the same values and attaches them to its save_mean, so the
  // backward chain uses them too: with the bf16-rounded saved mean instead,
  // the backward's centring differs from the forward's by the rounding of
  // the mean (it grows with |mean|; a conv bias before the BatchNorm made
  // dbeta 7 points worse than graph off).
  std::vector<float> coef_mean, coef_invstd;
  double count = 0;
  uint64_t epoch = 0;
  std::vector<int64_t> sizes;
  int64_t storage_offset = 0;
};

// Lazy graph (XDNA_LAZY_GRAPH, defined further down): a recorded op whose
// outputs are not computed yet.
struct DeferredNode;

// Recorded nodes that touch one storage, guarded by lazy_graph_mutex().
// Readers run before the next write to it; writers (pending, in record order)
// run before any later access.
struct LazyAccess {
  std::vector<std::weak_ptr<DeferredNode>> readers;
  std::vector<std::shared_ptr<DeferredNode>> writers;
};

struct XdnaAllocation {
  uint64_t magic = kXdnaAllocationMagic;
  ShimBo* bo = nullptr;
  void* mapped = nullptr;
  size_t bytes = 0;
  XdnaCoherency coherency = XdnaCoherency::Clean;
  // Bumped by every write (mark_host_dirty / mark_device_dirty / a deferred
  // gradient).  Unlike the autograd version counter it also sees writes made
  // through .data, which has its own counter.
  std::atomic<uint64_t> write_epoch{0};

  // Host work may fill this mapped BO after the producing ATen op returns.
  // Consumers fence on this future only when the storage is actually read.
  std::mutex pending_mutex;
  std::shared_ptr<DeferredHostJob> pending_host_write;
  // The pending job fills this storage's lazy value (a deferred dX), so a
  // reader of the value runs it first (run_pending_value).
  std::atomic<bool> pending_value{false};

  // conv3x3w: this tensor packed for the NPU, kept for its deferred dW
  // (Conv3x3wPacked).  The tag identifies the packed view, version and epoch.
  std::mutex packed_mutex;
  std::shared_ptr<void> packed;
  std::array<int64_t, 12> packed_tag{};
  // P1: this tensor's materialized rows for its deferred dW instead
  // (Conv3x3wMatRows), same tag rule, also guarded by packed_mutex.
  std::shared_ptr<void> mat_rows;
  std::array<int64_t, 12> mat_tag{};

  // This storage's own lazy value, and the storages whose lazy values read
  // this one.  Any access to this storage materializes those dependents first:
  // a write would change their input.  Both guarded by virtual_mutex.
  std::mutex virtual_mutex;
  std::shared_ptr<XdnaVirtualValue> virtual_value;
  std::shared_ptr<XdnaChannelStats> channel_stats;
  // A chain pool's indices: its index rows (struct XdnaPoolIndex).
  std::shared_ptr<struct XdnaPoolIndex> pool_index;
  // A stem conv's input rows (struct XdnaStemRows), for its dW.
  std::shared_ptr<struct XdnaStemRows> stem_rows;
  std::vector<c10::weak_intrusive_ptr<c10::StorageImpl>> dependents;

  // Lazy graph: recorded nodes that read or write this storage.
  LazyAccess lazy_access;
};

constexpr uint64_t kDeferredMarkerMagic = 0x58444e4144454630ULL; // "XDNADEF0"

// The DataPtr context of a deferred output's storage until its node runs.  The
// data pointer is null, so an unresolved data access fails ("data is not
// allocated").  The magic comes first, like XdnaAllocation's, so code that
// casts the context checks it and refuses.
struct DeferredMarker {
  uint64_t magic = kDeferredMarkerMagic;
  std::shared_ptr<DeferredNode> node;
  // Moves to the real allocation when the node runs.
  LazyAccess access;
};

void deferred_marker_deleter(void* ctx);
// Runs the node that produces this storage if it is still deferred, and,
// outside node execution, its pending writers.
void resolve_deferred_storage(c10::StorageImpl* storage);
bool lazy_graph_enabled();
bool lazy_debug();

// Lazy graph lookahead (plan A2): what the recorded consumers of an output of
// the running node do with it.  `known` is false outside node execution, when
// the running node is not `op` (a kernel called inside another op), or when
// nothing recorded reads the output yet (its readers may be eager ops or ops
// not recorded so far): then kernels keep their default behaviour.
struct LazyOutputUse {
  bool known = false;
  bool plain_reader = false;  // some consumer unpacks a conv output kept in rows anyway
  bool bn_reader = false;     // some consumer is a BatchNorm (wants channel statistics)
};
LazyOutputUse lazy_output_use(const char* op, size_t output);

ShimDevice* xdna_device() {
  static ShimDevice* device = []() {
    ShimDevice* d = shim_device_open(0);
    TORCH_CHECK(
        d != nullptr,
        "failed to open XDNA device 0: ",
        shim_last_error());
    return d;
  }();
  return device;
}

XdnaAllocation* allocation_from_tensor(const at::Tensor& tensor) {
  TORCH_CHECK(
      tensor.defined() && tensor.device().type() == kXdnaType,
      "expected an XDNA tensor");
  // Safety net for native code that reads a deferred output directly (the
  // dispatcher entry points resolve their arguments before this).
  if (lazy_graph_enabled()) resolve_deferred_storage(tensor.storage().unsafeGetStorageImpl());
  auto* ctx = tensor.storage().data_ptr().get_context();
  auto* allocation = static_cast<XdnaAllocation*>(ctx);
  TORCH_CHECK(
      allocation != nullptr && allocation->magic == kXdnaAllocationMagic &&
          allocation->bo != nullptr,
      "XDNA tensor is not backed by the XRT allocator");
  return allocation;
}

at::Tensor cpu_alias_unchecked(const at::Tensor& t) {
  auto options = at::TensorOptions()
                     .dtype(t.scalar_type())
                     .device(c10::DeviceType::CPU);
  auto alias = at::from_blob(
      const_cast<void*>(t.const_data_ptr()),
      t.sizes(),
      t.strides(),
      [](void*) {},
      options);
  // Lazy conjugate / negative views share storage with their base and differ
  // only in a flag.  The alias must carry the flag, or every CPU kernel reads
  // the physical values (complex gradients lost their conjugation).
  if (t.is_conj()) alias = at::_conj(alias);
  if (t.is_neg()) alias = at::_neg_view(alias);
  return alias;
}

void wait_pending_host_write(XdnaAllocation* allocation) {
  std::shared_ptr<DeferredHostJob> pending;
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    pending = allocation->pending_host_write;
  }
  if (pending) {
    if (!pending->consumed.exchange(true) && pending->ends_dw_epoch) async_dw_epoch_end();
    pending->run_or_wait();
  }
}

// A deferred dX fills the storage's lazy value: run it before the value is read.
void run_pending_value(XdnaAllocation* allocation) {
  if (!allocation->pending_value.load(std::memory_order_acquire)) return;
  wait_pending_host_write(allocation);
  allocation->pending_value.store(false, std::memory_order_release);
}

void set_pending_host_write(
    const at::Tensor& tensor,
    std::shared_ptr<DeferredHostJob> pending) {
  auto* allocation = allocation_from_tensor(tensor);
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    TORCH_CHECK(
        !allocation->pending_host_write,
        "XDNA allocation already has pending host work");
    allocation->pending_host_write = std::move(pending);
  }
  // The producer is a host writer.  A host consumer needs only the completion
  // fence; a device consumer additionally performs the normal sync-to-device.
  allocation->coherency = XdnaCoherency::HostDirty;
  ++allocation->write_epoch;
}

// Coherency only: the finished bytes of `allocation`, current for the CPU.
void sync_host(XdnaAllocation* allocation) {
  wait_pending_host_write(allocation);
  if (allocation->coherency == XdnaCoherency::DeviceDirty) {
    TORCH_CHECK(
        shim_bo_sync_from_device(allocation->bo) == 0,
        "XDNA sync-from-device failed: ",
        shim_last_error());
    allocation->coherency = XdnaCoherency::Clean;
  }
}

XdnaAllocation* xdna_allocation_of(c10::StorageImpl* storage);

bool lazy_pointwise_enabled() {
  static const bool on = [] {
    const char* raw = std::getenv("XDNA_LAZY_POINTWISE");
    return raw == nullptr || raw[0] == 0 || std::strcmp(raw, "0") != 0;
  }();
  return on;
}

// Stage 4: conv3x3w outputs stay in the NPU's rows.  Rows are lazy values, so
// they go with XDNA_LAZY_POINTWISE (its =0 is the eager reference of tests).
bool conv_rows_enabled() { return lazy_pointwise_enabled(); }

std::shared_ptr<XdnaVirtualValue> virtual_value_peek(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.device().type() != kXdnaType) return nullptr;
  auto* allocation = allocation_from_tensor(tensor);
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  return allocation->virtual_value;
}

std::shared_ptr<XdnaVirtualValue> virtual_value_of(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.device().type() != kXdnaType) return nullptr;
  run_pending_value(allocation_from_tensor(tensor));
  return virtual_value_peek(tensor);
}

// The sources of `value`, current for the CPU.  A source written after the
// value was recorded would change it: an error, never stale data.
// The rows a tensor is still kept in (stage 4), if any.
std::shared_ptr<XdnaConvRows> rows_of(const at::Tensor& t) {
  auto value = virtual_value_of(t);
  return value ? value->rows : nullptr;
}

// Sources are never lazy, except a conv output still kept in its rows: the
// readers below read those rows instead.
void sync_value_sources(const XdnaVirtualValue& value) {
  for (const auto& seg : value.segments) {
    auto* src = allocation_from_tensor(seg.source);
    TORCH_CHECK(src->write_epoch.load() == seg.source_epoch,
                "XDNA: the input of a lazy value was modified after the value was created "
                "(set XDNA_LAZY_POINTWISE=0 to compute such ops eagerly)");
    if (!rows_of(seg.source)) sync_host(src);
  }
  for (const auto& op : value.operands) {
    auto* src = allocation_from_tensor(op.source);
    TORCH_CHECK(src->write_epoch.load() == op.source_epoch,
                "XDNA: the input of a lazy value was modified after the value was created "
                "(set XDNA_LAZY_POINTWISE=0 to compute such ops eagerly)");
    // A lazy operand is read through its own value (run_ew, write_composite_into).
    if (!virtual_value_peek(op.source)) sync_host(src);
  }
}

void materialize_virtual(c10::StorageImpl* storage, XdnaAllocation* allocation);

// dst (contiguous NCHW of `sizes`) = the tensor kept in `rows`.
void unpack_rows_into(const XdnaConvRows& rows, uint16_t* dst, at::IntArrayRef sizes) {
  const int64_t C = sizes[1];
  for (int64_t nb = 0; nb * 128 < C; ++nb) {
    xdna_conv3x3w_unpack_output_strips_range_stats_bf16(
        rows.base + nb * rows.block_stride, dst, int(sizes[0]), int(sizes[2]), int(sizes[3]),
        int(rows.strips), int(rows.strip_out), int(std::min<int64_t>(128, C - nb * 128)), int(C),
        int(nb * 128), 0, int(rows.rows), nullptr, nullptr, long(rows.row_stride));
  }
}

void record_lazy_write(const char* kind, std::chrono::steady_clock::time_point t0);

// Before a kernel reads a segment's source as NCHW: unpacks a source still kept
// in conv rows.  Not a write (the bytes become what the value says), so the
// values that read the source stay valid.
void make_source_readable(const at::Tensor& src) {
  auto* allocation = allocation_from_tensor(src);
  materialize_virtual(src.storage().unsafeGetStorageImpl(), allocation);
  sync_host(allocation);
}

// The lazy value of `tensor` when `tensor` is exactly the view it was created
// with, so a consumer can read the value's sources in its place.
std::shared_ptr<XdnaVirtualValue> consumable_value_of(const at::Tensor& tensor) {
  auto value = virtual_value_of(tensor);
  if (!value || tensor.sizes() != c10::IntArrayRef(value->sizes) ||
      tensor.strides() != c10::IntArrayRef(value->strides) ||
      tensor.storage_offset() != value->storage_offset) {
    return nullptr;
  }
  sync_value_sources(*value);
  return value;
}

// The one segment of a value that is a per-channel pointwise of an equally
// shaped source (what the elementwise consumers read), else nullptr.
const XdnaLazySegment* single_segment(const XdnaVirtualValue* value) {
  return value && value->segments.size() == 1 && value->segments[0].up == 1
      ? &value->segments[0] : nullptr;
}

// A whole contiguous NCHW bf16 tensor as a segment, read as it is.
XdnaLazySegment plain_segment(const at::Tensor& t) {
  XdnaLazySegment seg;
  seg.source = t;
  return seg;
}

// A value's segments as a consumer composes them: a conv output kept in its
// rows is one plain segment of the tensor itself.
std::vector<XdnaLazySegment> segments_of(const at::Tensor& t, const XdnaVirtualValue& value) {
  return value.rows ? std::vector<XdnaLazySegment>{plain_segment(t)} : value.segments;
}

// The segments in the kernels' form (conv_pack.h), channel offsets assigned.
// A source still kept in conv rows is read from them; `rows_alive` (if given)
// holds those rows while the result is used.
std::vector<XdnaPackSegment> pack_segments(
    const std::vector<XdnaLazySegment>& segments,
    std::vector<std::shared_ptr<XdnaConvRows>>* rows_alive = nullptr) {
  std::vector<XdnaPackSegment> out;
  int c0 = 0;
  for (const auto& seg : segments) {
    const int channels = int(seg.source.size(1));
    XdnaPackSegment ps{static_cast<const uint16_t*>(seg.source.const_data_ptr()), c0, channels,
                       int(seg.up), 1, 0, 0, seg.scale.empty() ? nullptr : seg.scale.data(),
                       seg.shift.empty() ? nullptr : seg.shift.data(), int(seg.act), seg.slope,
                       nullptr, 0, 0, 0, 0, 0, seg.dy, seg.dx};
    if (auto rows = rows_of(seg.source)) {
      TORCH_CHECK(rows_alive, "XDNA: conv rows read without holding them");
      ps.rows = rows->base;
      ps.block_stride = long(rows->block_stride);
      ps.row_stride = long(rows->row_stride);
      ps.rows_s = int(rows->strips);
      ps.rows_so = int(rows->strip_out);
      ps.rows_wp = int(rows->wp);
      rows_alive->push_back(std::move(rows));
    }
    out.push_back(ps);
    c0 += channels;
  }
  return out;
}

void set_virtual_value(const at::Tensor& tensor, std::shared_ptr<XdnaVirtualValue> value) {
  auto* allocation = allocation_from_tensor(tensor);
  value->sizes.assign(tensor.sizes().begin(), tensor.sizes().end());
  value->strides.assign(tensor.strides().begin(), tensor.strides().end());
  value->storage_offset = tensor.storage_offset();
  value->dtype = tensor.dtype();
  for (auto* list : {&value->segments, &value->operands}) for (auto& seg : *list) {
    auto* src = allocation_from_tensor(seg.source);
    seg.source_epoch = src->write_epoch.load();
    std::lock_guard<std::mutex> guard(src->virtual_mutex);
    auto& deps = src->dependents;
    deps.erase(std::remove_if(deps.begin(), deps.end(),
                              [](const auto& w) { return w.expired(); }),
               deps.end());
    deps.push_back(tensor.storage().getWeakStorageImpl());
  }
  // Keep the coherency state: a recycled buffer may hold CPU-dirty lines, and
  // if this value is dropped unread the buffer must return to the cache dirty.
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->virtual_value = std::move(value);
  g_lazy_created.fetch_add(1, std::memory_order_relaxed);
}

void clear_virtual_value(XdnaAllocation* allocation) {
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->virtual_value.reset();
}

// Writes the lazy value of `storage`, if any, through the producer's recorded
// view: the access that triggers it may come through any alias of the storage.
// The NCHW bytes of `value` (sizes [B, C, H, W]) into dst laid out as
// [B][C_total][H][W] from channel c0: the materialize (C_total = C, c0 0),
// or one input's slice of a cat that reads it in place.
void write_virtual_into(const XdnaVirtualValue& value, uint16_t* dst, at::IntArrayRef sizes,
                        int64_t C_total, int64_t c_off) {
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  const int64_t B = sizes[0], hw = sizes[2] * sizes[3];
  if (const auto& rows = value.rows) {
    // The unpack the conv skipped.
    for (int64_t nb = 0; nb * 128 < sizes[1]; ++nb) {
      xdna_conv3x3w_unpack_output_strips_range_stats_bf16(
          rows->base + nb * rows->block_stride, dst, int(B), int(sizes[2]), int(sizes[3]), int(rows->strips),
          int(rows->strip_out), int(std::min<int64_t>(128, sizes[1] - nb * 128)), int(C_total),
          int(c_off + nb * 128), 0, int(rows->rows), nullptr, nullptr, long(rows->row_stride));
    }
    return;
  }
  // A segment over rows: unpacked straight into its channels, then its
  // pointwise in place, so the source keeps its rows for its other readers
  // (a pool or activation backward reading them directly).
  std::vector<XdnaLazySegment> rest;
  int64_t c0 = c_off;
  for (const auto& seg : value.segments) {
    const int64_t n = seg.source.size(1);
    auto rows = seg.up == 1 ? rows_of(seg.source) : nullptr;
    if (rows) {
      for (int64_t nb = 0; nb * 128 < n; ++nb) {
        xdna_conv3x3w_unpack_output_strips_range_stats_bf16(
            rows->base + nb * rows->block_stride, dst, int(B), int(sizes[2]), int(sizes[3]),
            int(rows->strips), int(rows->strip_out), int(std::min<int64_t>(128, n - nb * 128)), int(C_total),
            int(c0 + nb * 128), 0, int(rows->rows), nullptr, nullptr, long(rows->row_stride));
      }
      if (!seg.scale.empty() || seg.act != XdnaAct::None) {
        xdna_pointwise_planes_bf16(dst, int(B), int(C_total), int(c0), int(n), long(hw),
                                   seg.scale.empty() ? nullptr : seg.scale.data(),
                                   seg.shift.empty() ? nullptr : seg.shift.data(), int(seg.act), seg.slope);
      }
    } else {
      if (rows_of(seg.source)) make_source_readable(seg.source);
    }
    c0 += n;
  }
  // The other segments, at the offsets pack_segments assigns in order.
  std::vector<std::shared_ptr<XdnaConvRows>> alive;
  auto segs = pack_segments(value.segments, &alive);
  std::vector<XdnaPackSegment> keep;
  for (auto sg : segs) {
    if (sg.rows) continue;
    sg.c0 += int(c_off);
    keep.push_back(sg);
  }
  if (!keep.empty()) {
    xdna_lazy_segments_write_bf16(keep.data(), int(keep.size()), dst, int(B), int(C_total), int(sizes[2]),
                                  int(sizes[3]));
  }
}

// Defined with the composite values: writes a composite value into out (its
// producer view).  Called with out's virtual_mutex held.
void write_composite_into(const XdnaVirtualValue& value, const at::Tensor& out);

void materialize_virtual(c10::StorageImpl* storage, XdnaAllocation* allocation) {
  run_pending_value(allocation);
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  auto value = allocation->virtual_value;
  if (!value) return;
  const auto t0 = std::chrono::steady_clock::now();
  sync_value_sources(*value);
  auto impl = c10::make_intrusive<c10::TensorImpl>(
      c10::TensorImpl::VIEW,
      c10::Storage(c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(storage)),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), value->dtype);
  impl->set_sizes_and_strides(value->sizes, value->strides);
  impl->set_storage_offset(value->storage_offset);
  auto out = at::Tensor(std::move(impl));
  if (value->composite != XdnaVirtualValue::Composite::None) {
    write_composite_into(*value, out);
  } else {
    write_virtual_into(*value, static_cast<uint16_t*>(out.mutable_data_ptr()), out.sizes(), out.size(1), 0);
  }
  allocation->virtual_value.reset();
  allocation->coherency = XdnaCoherency::HostDirty;
  g_lazy_materialized.fetch_add(1, std::memory_order_relaxed);
  record_lazy_write(value->rows ? "rows" : "values", t0);
}

// Before any access to `allocation`: materialize the lazy values that read it.
void materialize_dependents(XdnaAllocation* allocation) {
  std::vector<c10::weak_intrusive_ptr<c10::StorageImpl>> deps;
  {
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    if (allocation->dependents.empty()) return;
    deps.swap(allocation->dependents);
  }
  for (auto& weak : deps) {
    auto storage = weak.lock();
    if (!storage) continue;
    if (auto* dep = xdna_allocation_of(storage.get())) materialize_virtual(storage.get(), dep);
  }
}

void ensure_host_current(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.device().type() != kXdnaType) {
    return;
  }
  auto* allocation = allocation_from_tensor(tensor);
  materialize_dependents(allocation);
  materialize_virtual(tensor.storage().unsafeGetStorageImpl(), allocation);
  sync_host(allocation);
}

void ensure_device_current(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.device().type() != kXdnaType) {
    return;
  }
  auto* allocation = allocation_from_tensor(tensor);
  materialize_dependents(allocation);
  materialize_virtual(tensor.storage().unsafeGetStorageImpl(), allocation);
  wait_pending_host_write(allocation);
  if (allocation->coherency == XdnaCoherency::HostDirty) {
    TORCH_CHECK(
        shim_bo_sync_to_device(allocation->bo) == 0,
        "XDNA sync-to-device failed: ",
        shim_last_error());
    allocation->coherency = XdnaCoherency::Clean;
  }
}

// Before the NPU writes a tensor: flush CPU-dirty cache lines (a recycled
// buffer the CPU wrote earlier), or they are written back over the NPU result.
// Free for a fresh or already flushed buffer.
void prepare_npu_output(const at::Tensor& tensor) {
  ensure_device_current(tensor);
}

void mark_host_dirty(const at::Tensor& tensor) {
  if (tensor.defined() && tensor.device().type() == kXdnaType) {
    auto* allocation = allocation_from_tensor(tensor);
    clear_virtual_value(allocation);
    allocation->coherency = XdnaCoherency::HostDirty;
    ++allocation->write_epoch;
  }
}

void mark_device_dirty(const at::Tensor& tensor) {
  if (tensor.defined() && tensor.device().type() == kXdnaType) {
    auto* allocation = allocation_from_tensor(tensor);
    clear_virtual_value(allocation);
    allocation->coherency = XdnaCoherency::DeviceDirty;
    ++allocation->write_epoch;
  }
}

uint64_t write_epoch_of(const at::Tensor& tensor) {
  return allocation_from_tensor(tensor)->write_epoch.load();
}

void attach_channel_stats(const at::Tensor& t, std::shared_ptr<XdnaChannelStats> stats) {
  auto* allocation = allocation_from_tensor(t);
  stats->epoch = allocation->write_epoch.load();
  stats->sizes.assign(t.sizes().begin(), t.sizes().end());
  stats->storage_offset = t.storage_offset();
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->channel_stats = std::move(stats);
}

// The index rows a chain max pool wrote (conv3x3w --pool: rows of rs
// channels, the first max's phase 0-3 at channel c0 + ch, standard half
// grid), attached to its indices tensor, whose values they are: the
// backward's select reads them, a host reader converts them (a pending host
// write).  weak: the pending write and the pool's output hold the buffer.
struct XdnaPoolIndex {
  std::weak_ptr<Conv3x3wPacked> rows;
  int64_t rs = 0, c0 = 0;
  uint64_t epoch = 0;
};
void attach_pool_index(const at::Tensor& t, std::shared_ptr<XdnaPoolIndex> index) {
  auto* allocation = allocation_from_tensor(t);
  index->epoch = allocation->write_epoch.load();
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->pool_index = std::move(index);
}
bool is_xdna(const at::Tensor& t);
std::shared_ptr<XdnaPoolIndex> pool_index_of(const at::Tensor& t) {
  if (!is_xdna(t)) return nullptr;
  auto* allocation = allocation_from_tensor(t);
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  auto index = allocation->pool_index;
  if (!index || index->epoch != allocation->write_epoch.load() || index->rows.expired()) return nullptr;
  return index;
}

// A KxK stride-s pad-p stem conv's input as the 3x3 conv's rows
// (chain_exec::stem_shift_operands), attached to the input it was made
// from: its dW is the 3x3 dW of those rows (dw_by_3x3), no host im2col.
struct XdnaStemRows {
  at::Tensor rows;
  int64_t k = 0, s = 0, p = 0;
  uint64_t epoch = 0;
};
void attach_stem_rows(const at::Tensor& t, std::shared_ptr<XdnaStemRows> sr) {  // null: detach
  auto* allocation = allocation_from_tensor(t);
  if (sr) sr->epoch = allocation->write_epoch.load();
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->stem_rows = std::move(sr);
}
std::shared_ptr<XdnaStemRows> stem_rows_of(const at::Tensor& t, int64_t k, int64_t s, int64_t p) {
  if (!is_xdna(t)) return nullptr;
  auto* allocation = allocation_from_tensor(t);
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  auto sr = allocation->stem_rows;
  if (!sr || sr->epoch != allocation->write_epoch.load() || sr->k != k || sr->s != s || sr->p != p) return nullptr;
  return sr;
}
// stem_shift_operands' tap geometry: kernel row s d + a + p meets input row
// s (i + d) + a; 3x3 tap ty of shift group gy has d = ty - 1 + shift(gy),
// shift(gy) = dmin + 3 gy + 1; groups per axis G.  Calls f(channel of (gy,
// gx, a, b) at c = 0, ty, tx, ky, kx) for every pair inside the kernel.
template <typename F>
void stem_shift_taps(int64_t K, int64_t s, int64_t p, int64_t C, F&& f) {
  auto fdiv = [](int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  const int64_t dmin = fdiv(-p, s), G = (fdiv(K - 1 - p, s) - dmin + 3) / 3;
  for (int64_t gy = 0; gy < G; ++gy)
    for (int64_t gx = 0; gx < G; ++gx)
      for (int64_t a = 0; a < s; ++a)
        for (int64_t b = 0; b < s; ++b)
          for (int64_t ty = 0; ty < 3; ++ty)
            for (int64_t tx = 0; tx < 3; ++tx) {
              const int64_t ky = s * (ty - 1 + dmin + 3 * gy + 1) + a + p, kx = s * (tx - 1 + dmin + 3 * gx + 1) + b + p;
              if (ky >= 0 && ky < K && kx >= 0 && kx < K) f((((gy * G + gx) * s + a) * s + b) * C, ty, tx, ky, kx);
            }
}

// The statistics attached to t, if they still describe its values.
std::shared_ptr<XdnaChannelStats> channel_stats_of(const at::Tensor& t) {
  auto* allocation = allocation_from_tensor(t);
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  auto stats = allocation->channel_stats;
  if (!stats || stats->epoch != allocation->write_epoch.load() ||
      t.sizes() != c10::IntArrayRef(stats->sizes) || t.storage_offset() != stats->storage_offset) {
    return nullptr;
  }
  return stats;
}

// Frees the deferred host write of an allocation being released.  A job that
// has not started is dropped: nothing else holds it, and running it would
// only compute a gradient nobody reads.  A started job must finish before the
// BO is reused; its error cannot leave a destructor, so it is reported here.
void release_pending_host_write(XdnaAllocation* allocation) {
  std::shared_ptr<DeferredHostJob> pending;
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    pending = std::move(allocation->pending_host_write);
  }
  if (!pending) return;
  const std::exception_ptr failure = pending->release();
  if (failure && !pending->consumed.load()) {
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "XDNA: deferred host write failed: %s\n", e.what());
    } catch (...) {
    }
  }
}

struct XdnaAllocator final : c10::Allocator {
  static void deleter(void* ctx) {
    auto* allocation = static_cast<XdnaAllocation*>(ctx);
    if (allocation == nullptr) {
      return;
    }
    if (allocation->bo != nullptr) {
      release_pending_host_write(allocation);
      bo_cache().release(CachedBo{
          allocation->bo,
          allocation->mapped,
          allocation->bytes,
          allocation->coherency == XdnaCoherency::HostDirty,
      });
      allocation->bo = nullptr;
    }
    allocation->magic = 0;
    delete allocation;
  }

  c10::DataPtr allocate(size_t nbytes) override {
    const size_t requested = std::max<size_t>(nbytes, 1);
    const size_t actual =
        (requested + kPageAlignment - 1) & ~(kPageAlignment - 1);
    // Data tensors use generic host-visible XRT memory group 0. Physical
    // experiments confirmed that current whole-array kernels accept these BOs
    // directly even though xrt::kernel::group_id() carries a context tag in
    // its high bits.
    CachedBo cached = bo_cache().acquire(actual);
    auto* allocation = new XdnaAllocation();
    allocation->magic = kXdnaAllocationMagic;
    allocation->bo = cached.bo;
    allocation->mapped = cached.mapped;
    allocation->bytes = cached.bytes;
    // A recycled buffer may still hold CPU-dirty cache lines.  Keeping it
    // HostDirty makes ensure_device_current() flush it before the NPU writes
    // or reads it; marking it Clean let those lines be written back over NPU
    // results.
    allocation->coherency =
        cached.host_dirty ? XdnaCoherency::HostDirty : XdnaCoherency::Clean;
    return c10::DataPtr(
        cached.mapped,
        allocation,
        &XdnaAllocator::deleter,
        c10::Device(kXdnaType, g_current_device));
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &XdnaAllocator::deleter;
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    if (count != 0) {
      std::memcpy(dest, src, count);
    }
  }
};

XdnaAllocator g_xdna_allocator;

XdnaAllocation* xdna_allocation_of(c10::StorageImpl* storage) {
  if (storage == nullptr || storage->data_ptr().get_deleter() != &XdnaAllocator::deleter)
    return nullptr;
  auto* a = static_cast<XdnaAllocation*>(storage->data_ptr().get_context());
  return a != nullptr && a->magic == kXdnaAllocationMagic ? a : nullptr;
}

// Output adoption for host compute.
//
// Many XDNA ops run a CPU kernel on aliases of XRT memory.  CPU kernels that
// only exist functionally (convolution, convolution_backward, and anything in
// the boxed fallback) allocate their result with the CPU allocator, which used
// to cost a full copy into XDNA storage per output (~10% of a style-transfer step).
// Inside an AdoptHostAllocations scope, large CPU allocations are served from
// the XRT BO cache instead, so adopt_host_tensor() can hand the result over
// to an XDNA tensor without copying.  Outside a scope, and for small or
// unadopted tensors, behavior is the ordinary CPU allocator's.
thread_local int g_adopt_depth = 0;
constexpr size_t kAdoptMinBytes = size_t(64) << 10;

std::mutex& host_bo_mutex() {
  static auto* value = new std::mutex();
  return *value;
}

// data pointer -> XRT allocation, for CPU DataPtrs served from the BO cache.
std::unordered_map<void*, XdnaAllocation*>& host_bo_map() {
  static auto* value = new std::unordered_map<void*, XdnaAllocation*>();
  return *value;
}

struct XdnaHostAllocator final : c10::Allocator {
  c10::Allocator* base = nullptr;

  // Context is the data pointer itself, as raw_allocate() requires.
  static void deleter(void* data);

  c10::DataPtr allocate(size_t nbytes) override {
    if (g_adopt_depth > 0 && nbytes >= kAdoptMinBytes) {
      auto dp = g_xdna_allocator.allocate(nbytes);
      auto* allocation = static_cast<XdnaAllocation*>(dp.release_context());
      // The CPU writes this memory.  If it is freed without being adopted,
      // the deleter must cache the BO as HostDirty, not Clean.
      allocation->coherency = XdnaCoherency::HostDirty;
      void* data = allocation->mapped;
      {
        std::lock_guard<std::mutex> guard(host_bo_mutex());
        host_bo_map()[data] = allocation;
      }
      return c10::DataPtr(
          data, data, &XdnaHostAllocator::deleter, c10::Device(c10::DeviceType::CPU));
    }
    return base->allocate(nbytes);
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &XdnaHostAllocator::deleter;
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    std::memcpy(dest, src, count);
  }
};

XdnaHostAllocator g_host_allocator;

void XdnaHostAllocator::deleter(void* data) {
  XdnaAllocation* allocation = nullptr;
  {
    std::lock_guard<std::mutex> guard(host_bo_mutex());
    auto& map = host_bo_map();
    auto it = map.find(data);
    if (it != map.end()) {
      allocation = it->second;
      map.erase(it);
    }
  }
  if (allocation != nullptr) {
    XdnaAllocator::deleter(allocation);
  } else {
    // A raw_allocate() served by the base allocator.
    g_host_allocator.base->raw_deleter()(data);
  }
}

void install_host_allocator() {
  g_host_allocator.base = c10::GetCPUAllocator();
  c10::SetCPUAllocator(&g_host_allocator, /*priority=*/1);
}

struct AdoptHostAllocations {
  AdoptHostAllocations() { ++g_adopt_depth; }
  ~AdoptHostAllocations() { --g_adopt_depth; }
  AdoptHostAllocations(const AdoptHostAllocations&) = delete;
  AdoptHostAllocations& operator=(const AdoptHostAllocations&) = delete;
};

// The XDNA tensor sharing `t`'s memory, when `t` is a CPU tensor whose sole
// storage came from the BO cache; std::nullopt otherwise (caller copies).
std::optional<at::Tensor> adopt_host_tensor(const at::Tensor& t) {
  if (!t.defined() || t.device().type() != c10::DeviceType::CPU) {
    return std::nullopt;
  }
  const c10::Storage& handle = t.unsafeGetTensorImpl()->storage();
  c10::StorageImpl* storage = handle.unsafeGetStorageImpl();
  if (storage->data_ptr().get_deleter() != &XdnaHostAllocator::deleter ||
      handle.use_count() != 1) {
    return std::nullopt;
  }
  void* data = storage->mutable_data();
  XdnaAllocation* allocation = nullptr;
  {
    std::lock_guard<std::mutex> guard(host_bo_mutex());
    auto& map = host_bo_map();
    auto it = map.find(data);
    if (it == map.end()) return std::nullopt;
    allocation = it->second;
    map.erase(it);
  }
  // The CPU tensor gives up its memory without running a deleter.
  auto old = storage->set_data_ptr(c10::DataPtr(nullptr, c10::Device(c10::DeviceType::CPU)));
  old.release_context();
  auto xdna_storage = c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      storage->nbytes(),
      c10::DataPtr(data, allocation, &XdnaAllocator::deleter, c10::Device(kXdnaType, 0)),
      &g_xdna_allocator,
      /*resizable=*/true);
  storage->set_nbytes(0);
  auto impl = c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(std::move(xdna_storage)),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      t.dtype());
  impl->set_sizes_and_strides(t.sizes(), t.strides(), t.storage_offset());
  at::Tensor out(std::move(impl));
  allocation->coherency = XdnaCoherency::HostDirty;
  return out;
}

c10::intrusive_ptr<c10::StorageImpl> make_xdna_storage_impl(
    c10::StorageImpl::use_byte_size_t,
    c10::SymInt size_bytes,
    c10::DataPtr data_ptr,
    c10::Allocator* allocator,
    bool resizable) {
  c10::Allocator* alloc = allocator ? allocator : &g_xdna_allocator;
  if (data_ptr == nullptr) {
    return c10::make_intrusive<c10::StorageImpl>(
        c10::StorageImpl::use_byte_size_t(),
        std::move(size_bytes),
        alloc,
        resizable);
  }
  return c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      std::move(size_bytes),
      std::move(data_ptr),
      alloc,
      resizable);
}

struct XdnaGuardImpl final : c10::impl::DeviceGuardImplInterface {
  c10::DeviceType type() const override {
    return kXdnaType;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kXdnaType, "expected XDNA/PrivateUse1 device");
    TORCH_CHECK(d.index() <= 0, "only xdna:0 is currently supported");
    auto old = getDevice();
    g_current_device = 0;
    return old;
  }

  c10::Device getDevice() const override {
    return c10::Device(kXdnaType, g_current_device);
  }

  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kXdnaType, "expected XDNA/PrivateUse1 device");
    TORCH_CHECK(d.index() <= 0, "only xdna:0 is currently supported");
    g_current_device = 0;
    // No sync_host_threads() here: DataLoader's pin thread sets the device
    // right after torch.set_num_threads(1), and widening it to the full
    // intra-op width added a third spinning OpenMP team (+25% style-transfer step).
    // Host compute entry points (ScopedMappedCpu, fallback, dW workers)
    // apply the width where it is actually used.
  }

  void uncheckedSetDevice(c10::Device) const noexcept override {
    g_current_device = 0;
  }

  c10::Stream getStream(c10::Device d) const override {
    return c10::Stream(
        c10::Stream::DEFAULT,
        c10::Device(kXdnaType, d.index() < 0 ? 0 : d.index()));
  }

  c10::Stream getDefaultStream(c10::Device d) const override {
    return getStream(d);
  }

  c10::Stream exchangeStream(c10::Stream s) const override {
    return getStream(s.device());
  }

  c10::DeviceIndex deviceCount() const noexcept override {
    return 1;
  }

  bool queryStream(const c10::Stream&) const override {
    return true;
  }

  void synchronizeStream(const c10::Stream&) const override {}
  void synchronizeDevice(const c10::DeviceIndex) const override {}
};

void resize_xdna_storage(c10::StorageImpl* storage, size_t newsize) {
  TORCH_CHECK(storage != nullptr, "XDNA resize received null storage");
  // A deferred storage gets its bytes before it moves.
  if (lazy_graph_enabled()) resolve_deferred_storage(storage);
  const size_t oldsize = storage->nbytes();
  if (newsize <= oldsize) {
    storage->set_nbytes(newsize);
    return;
  }
  auto next = g_xdna_allocator.allocate(newsize);
  if (oldsize != 0 && storage->data() != nullptr) {
    // Move the finished bytes: a deferred dW or a device write may still be
    // outstanding for the old allocation, and it is released right below.
    if (auto* old = xdna_allocation_of(storage)) {
      // The copy below must see a lazy value's bytes, and lazy values reading
      // this storage must be written before it moves.
      materialize_dependents(old);
      materialize_virtual(storage, old);
      wait_pending_host_write(old);
      if (old->coherency == XdnaCoherency::DeviceDirty) {
        TORCH_CHECK(
            shim_bo_sync_from_device(old->bo) == 0,
            "XDNA sync-from-device failed: ",
            shim_last_error());
        old->coherency = XdnaCoherency::Clean;
      }
    }
    std::memcpy(next.get(), storage->data(), oldsize);
    // The CPU wrote the new buffer.
    static_cast<XdnaAllocation*>(next.get_context())->coherency =
        XdnaCoherency::HostDirty;
  }
  storage->set_data_ptr(std::move(next));
  storage->set_nbytes(newsize);
  storage->set_allocator(&g_xdna_allocator);
  storage->set_resizable(true);
}

struct XdnaHooks final : at::PrivateUse1HooksInterface {
  bool isBuilt() const override {
    return true;
  }

  bool isAvailable() const override {
    return true;
  }

  const at::Generator& getDefaultGenerator(c10::DeviceIndex) const override {
    return at::detail::getDefaultCPUGenerator();
  }

  at::Generator getNewGenerator(c10::DeviceIndex = -1) const override {
    return at::detail::createCPUGenerator();
  }

  at::Device getDeviceFromPtr(void*) const override {
    return c10::Device(kXdnaType, 0);
  }

  c10::Allocator* getPinnedMemoryAllocator() const override {
    return c10::GetAllocator(c10::DeviceType::CPU);
  }

  bool hasPrimaryContext(c10::DeviceIndex device_index) const override {
    return device_index == 0 || device_index == -1;
  }

  void resizePrivateUse1Bytes(
      const c10::Storage& storage, size_t newsize) const override {
    resize_xdna_storage(storage.unsafeGetStorageImpl(), newsize);
  }
};

XdnaHooks g_xdna_hooks;

at::Tensor empty_memory_format(
    c10::SymIntArrayRef size,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<at::MemoryFormat> memory_format_opt) {
  TORCH_CHECK(
      at::layout_or_default(layout_opt) == at::Layout::Strided,
      "XDNA currently supports strided tensors only");
  TORCH_CHECK(
      !at::pinned_memory_or_default(pin_memory_opt),
      "pin_memory is not meaningful for XDNA tensors");
  auto device = at::device_or_default(device_opt);
  TORCH_CHECK(device.type() == kXdnaType, "expected XDNA device");
  TORCH_CHECK(device.index() <= 0, "only xdna:0 is currently supported");
  const auto dtype = at::dtype_or_default(dtype_opt);
  constexpr c10::DispatchKeySet ks(c10::DispatchKey::PrivateUse1);
  return at::detail::empty_generic_symint(
      size, &g_xdna_allocator, ks, dtype, memory_format_opt);
}

at::Tensor empty_strided(
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> device_opt,
    std::optional<bool> pin_memory_opt) {
  TORCH_CHECK(
      at::layout_or_default(layout_opt) == at::Layout::Strided,
      "XDNA currently supports strided tensors only");
  TORCH_CHECK(
      !at::pinned_memory_or_default(pin_memory_opt),
      "pin_memory is not meaningful for XDNA tensors");
  auto device = at::device_or_default(device_opt);
  TORCH_CHECK(device.type() == kXdnaType, "expected XDNA device");
  TORCH_CHECK(device.index() <= 0, "only xdna:0 is currently supported");
  const auto dtype = at::dtype_or_default(dtype_opt);
  constexpr c10::DispatchKeySet ks(c10::DispatchKey::PrivateUse1);
  return at::detail::empty_strided_symint_generic(
      size, stride, &g_xdna_allocator, ks, dtype);
}

at::Tensor make_alias(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    c10::SymInt storage_offset) {
  auto impl = c10::make_intrusive<c10::TensorImpl>(
      c10::TensorImpl::VIEW,
      c10::Storage(self.storage()),
      self.key_set(),
      self.dtype());
  at::Tensor result(std::move(impl));
  // Same checks as CPU as_strided: no negative offset or stride, and the view
  // must stay inside the storage, so no view can reach past the allocation.
  at::native::setStrided(result, size, stride, std::move(storage_offset));
  return result;
}

at::Tensor as_strided_xdna(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    std::optional<c10::SymInt> storage_offset) {
  return make_alias(
      self,
      size,
      stride,
      storage_offset.value_or(self.sym_storage_offset()));
}

at::Tensor reshape_alias_xdna(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride) {
  return make_alias(self, size, stride, self.sym_storage_offset());
}

at::Tensor view_xdna(
    const at::Tensor& self,
    c10::SymIntArrayRef requested_size) {
  auto size = at::infer_size_dv(requested_size, self.sym_numel());
  auto stride = at::detail::computeStride(
      self.sym_sizes(), self.sym_strides(), c10::SymIntArrayRef(size));
  TORCH_CHECK(
      stride.has_value(),
      "view size is not compatible with input tensor's size and stride "
      "(at least one dimension spans across two contiguous subspaces). "
      "Use .reshape(...) instead.");
  return make_alias(
      self,
      c10::SymIntArrayRef(size),
      c10::SymIntArrayRef(*stride),
      self.sym_storage_offset());
}

const at::Tensor& resize_xdna_(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    std::optional<at::MemoryFormat> memory_format) {
  TORCH_CHECK(
      !memory_format.has_value() ||
          *memory_format == at::MemoryFormat::Contiguous ||
          *memory_format == at::MemoryFormat::Preserve,
      "XDNA resize_ currently supports contiguous storage only");

  auto* impl = self.unsafeGetTensorImpl();
  // Like at::native::resize_impl_cpu_: an unchanged size keeps the strides
  // (and the storage); only an explicit contiguous format restrides.
  if (!self.sym_sizes().equals(size)) {
    const auto nbytes_sym = at::detail::computeStorageNbytesContiguous(
        size,
        c10::SymInt(static_cast<int64_t>(self.element_size())),
        self.sym_storage_offset());
    const auto nbytes = static_cast<size_t>(
        nbytes_sym.guard_int(__FILE__, __LINE__));
    auto storage = self.storage();
    const bool grows = nbytes > storage.nbytes();
    // Growing moves the old bytes: materialize a logical value while the
    // tensor still has the shape it was produced with.
    if (grows && storage.nbytes() != 0) ensure_host_current(self);
    impl->generic_set_sizes_contiguous(size);
    if (grows) {
      resize_xdna_storage(storage.unsafeGetStorageImpl(), nbytes);
    }
  }
  if (memory_format == at::MemoryFormat::Contiguous) {
    impl->empty_tensor_restride(at::MemoryFormat::Contiguous);
  }
  return self;
}

// set_(source, offset, size, stride): CPU's implementation works on any
// storage whose allocator can resize it, which the XDNA allocator can.
at::Tensor& set_storage_xdna_(
    at::Tensor& self,
    at::Storage source,
    c10::SymInt storage_offset,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride) {
  // Validate before touching the source: CPU's set_ checks the device only
  // after the growth below would already have altered a foreign storage.
  TORCH_CHECK(
      source.device() == self.storage().device(),
      "Attempted to set the storage of a tensor on device \"",
      self.storage().device(), "\" to a storage on different device \"",
      source.device(), "\".  This is no longer allowed; the devices must match.");
  // CPU's set_ grows a too-small storage with its own raw copy, which would
  // copy a pending (deferred dW) or device-written allocation before it
  // is finished.  Grow it here through the XDNA path first.  An omitted stride
  // means contiguous; a malformed one is left to CPU's set_ to reject.
  const auto size_i = c10::asIntArrayRefSlow(size, __FILE__, __LINE__);
  std::vector<int64_t> stride_i(stride.size());
  for (size_t d = 0; d < stride.size(); ++d) {
    stride_i[d] = stride[d].guard_int(__FILE__, __LINE__);
  }
  if (stride.empty()) {
    stride_i.assign(size_i.size(), 1);
    for (int64_t d = static_cast<int64_t>(size_i.size()) - 2; d >= 0; --d) {
      stride_i[d] = stride_i[d + 1] * std::max<int64_t>(size_i[d + 1], 1);
    }
  }
  const bool well_formed = size_i.size() == stride_i.size() &&
      storage_offset.guard_int(__FILE__, __LINE__) >= 0 &&
      std::all_of(stride_i.begin(), stride_i.end(), [](int64_t v) { return v >= 0; });
  if (well_formed && source.resizable()) {
    const size_t needed_bytes = at::detail::computeStorageNbytes(
        size_i, stride_i, self.element_size(),
        storage_offset.guard_int(__FILE__, __LINE__));
    if (source.nbytes() < needed_bytes) {
      resize_xdna_storage(source.unsafeGetStorageImpl(), needed_bytes);
    }
  }
  return at::native::set_storage_cpu_(
      self,
      std::move(source),
      storage_offset.guard_int(__FILE__, __LINE__),
      c10::asIntArrayRefSlow(size, __FILE__, __LINE__),
      c10::asIntArrayRefSlow(stride, __FILE__, __LINE__));
}

at::Tensor& set_source_storage_xdna_(at::Tensor& self, at::Storage source) {
  return at::native::set_(self, std::move(source));
}

at::Tensor& set_source_tensor_xdna_(
    at::Tensor& self,
    const at::Tensor& source) {
  return at::native::set_tensor_(self, source);
}

// set_(): CPU's version installs an empty CPU storage, which XDNA must refuse.
at::Tensor& set_empty_xdna_(at::Tensor& self) {
  c10::Storage storage(
      c10::Storage::use_byte_size_t(), 0, &g_xdna_allocator, true);
  return self.set_(std::move(storage), 0, {0}, {});
}

at::Tensor cpu_alias(const at::Tensor& t) {
  ensure_host_current(t);
  return cpu_alias_unchecked(t);
}

// A copy (typically a dtype cast, e.g. autocast turning the BF16 weight gradient
// into the FP32 parameter gradient) whose source is still a pending deferred
// write (an NPU dW) must not force that job: the cast would end the overlap of the
// dW with the rest of backward.  The copy becomes a deferred job on the
// destination that runs behind the source's job; whoever reads the destination
// first (normally the optimizer) pays the wait.  Returns false when not applicable.
bool defer_copy_behind_pending_write(const at::Tensor& src, const at::Tensor& dst) {
  if (src.device().type() != kXdnaType || dst.device().type() != kXdnaType ||
      src.numel() == 0 || !async_dw_enabled()) {
    return false;
  }
  auto* src_alloc = allocation_from_tensor(src);
  auto* dst_alloc = allocation_from_tensor(dst);
  if (src_alloc == dst_alloc) return false;
  std::shared_ptr<DeferredHostJob> src_job;
  {
    std::lock_guard<std::mutex> guard(src_alloc->pending_mutex);
    src_job = src_alloc->pending_host_write;
  }
  if (!src_job) return false;
  {
    std::lock_guard<std::mutex> lock(src_job->m);
    if (src_job->state == DeferredHostJob::State::Done ||
        src_job->state == DeferredHostJob::State::Dropped) {
      return false;
    }
  }
  {
    std::lock_guard<std::mutex> guard(dst_alloc->pending_mutex);
    if (dst_alloc->pending_host_write) return false;
  }
  // Views without any waiting: the memory of both allocations is fixed.  The job
  // keeps the source tensor alive; the destination is protected by the allocator,
  // which drops an unstarted job or awaits a running one before freeing it.
  auto src_view = cpu_alias_unchecked(src);
  auto dst_view = cpu_alias_unchecked(dst);
  auto job = std::make_shared<DeferredHostJob>(
      [src_job, keep = src, src_view, dst_view]() mutable {
        src_job->run_or_wait();
        dst_view.copy_(src_view, false);
      });
  set_pending_host_write(dst, job);
  DeferredJobLauncher::instance().add(job);
  return true;
}

void host_storage_copy(
    const at::Tensor& src,
    const at::Tensor& dst) {
  // dst is written: a pending host write (a deferred gradient) must finish
  // first, or it would overwrite this copy when it runs.
  ensure_host_current(dst);
  TORCH_CHECK(
      src.sizes().equals(dst.sizes()),
      "XDNA copy requires identical shapes, got ",
      src.sizes(),
      " and ",
      dst.sizes());
  if (defer_copy_behind_pending_write(src, dst)) {
    return;
  }
  ensure_host_current(src);
  if (src.numel() == 0) {
    return;
  }
  if (src.scalar_type() == dst.scalar_type() &&
      src.is_contiguous() && dst.is_contiguous() &&
      !src.is_conj() && !src.is_neg() && !dst.is_conj() && !dst.is_neg()) {
    std::memcpy(
        dst.mutable_data_ptr(),
        src.const_data_ptr(),
        static_cast<size_t>(src.numel()) * src.element_size());
    mark_host_dirty(dst);
    return;
  }

  // XDNA canonical storage is page-aligned host/SVM memory. Re-expose the
  // same bytes as non-owning CPU tensors so ATen handles dtype conversion and
  // arbitrary strides without staging allocations.
  auto src_cpu = cpu_alias(src);
  auto dst_cpu = cpu_alias(dst);
  dst_cpu.copy_(src_cpu, false);
  mark_host_dirty(dst);
}

at::Tensor copy_from_and_resize(
    const at::Tensor& src,
    const at::Tensor& dst) {
  if (dst.device().type() == kXdnaType) {
    resize_xdna_(dst, src.sym_sizes(), std::nullopt);
  } else {
    dst.resize_(src.sizes());
  }
  host_storage_copy(src, dst);
  return dst;
}

at::Tensor copy_from(
    const at::Tensor& src,
    const at::Tensor& dst,
    bool) {
  // Like CPU copy_: a partially overlapping source would be read after it was
  // overwritten (and memcpy on overlap is undefined).  Copying onto itself is
  // a no-op.
  at::assert_no_partial_overlap(dst, src);
  if (src.is_same(dst) ||
      (at::get_overlap_status(dst, src) == at::MemOverlapStatus::Full &&
       src.strides().equals(dst.strides()) && src.dtype() == dst.dtype())) {
    return dst;
  }
  host_storage_copy(src, dst);
  return dst;
}

struct XdnaGemmStream {
  int64_t m = 0;
  int64_t k = 0;
  int64_t n = 0;
  ShimBo* instr = nullptr;
  ShimBo* tmp = nullptr;
  ShimBo* trace = nullptr;
  size_t instr_words = 0;
};

struct XdnaGemmRuntime {
  ShimKernel* kernel = nullptr;
  std::array<XdnaGemmStream, 3> streams;
  std::mutex mutex;

  ~XdnaGemmRuntime() {
    for (auto& stream : streams) {
      if (stream.instr) shim_bo_free(stream.instr);
      if (stream.tmp) shim_bo_free(stream.tmp);
      if (stream.trace) shim_bo_free(stream.trace);
    }
    if (kernel) shim_kernel_close(kernel);
  }

  static std::vector<char> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    TORCH_CHECK(in.good(), "failed to open XDNA artifact ", path);
    const auto end = in.tellg();
    TORCH_CHECK(end >= 0, "failed to size XDNA artifact ", path);
    std::vector<char> data(static_cast<size_t>(end));
    in.seekg(0, std::ios::beg);
    if (!data.empty()) {
      in.read(data.data(), static_cast<std::streamsize>(data.size()));
      TORCH_CHECK(in.good(), "failed to read XDNA artifact ", path);
    }
    return data;
  }

  void open(
      const std::string& xclbin_path,
      const std::array<std::string, 3>& instr_paths) {
    TORCH_CHECK(kernel == nullptr, "XDNA GEMM runtime already configured");
    kernel = shim_kernel_load(
        xdna_device(), xclbin_path.c_str(), nullptr, QOS_PRIORITY_NONE);
    TORCH_CHECK(
        kernel != nullptr,
        "failed to load XDNA GEMM family: ",
        shim_last_error());

    const std::array<std::array<int64_t, 3>, 3> shapes = {{
        {{256, 768, 3072}},
        {{256, 3072, 768}},
        {{3072, 256, 768}},
    }};

    for (size_t i = 0; i < streams.size(); ++i) {
      auto blob = read_file(instr_paths[i]);
      TORCH_CHECK(
          blob.size() % 4 == 0,
          "XDNA GEMM instruction blob is not word aligned: ",
          instr_paths[i]);
      auto& stream = streams[i];
      stream.m = shapes[i][0];
      stream.k = shapes[i][1];
      stream.n = shapes[i][2];
      const int gid_instr = shim_kernel_group_id(kernel, 1);
      const int gid_tmp = shim_kernel_group_id(kernel, 6);
      const int gid_trace = shim_kernel_group_id(kernel, 7);
      TORCH_CHECK(
          gid_instr >= 0 && gid_tmp >= 0 && gid_trace >= 0,
          "failed to query XDNA GEMM memory groups: ",
          shim_last_error());
      stream.instr = shim_bo_alloc(
          xdna_device(), kernel, blob.size(), 1, gid_instr);
      stream.tmp = shim_bo_alloc(xdna_device(), kernel, 1, 2, gid_tmp);
      stream.trace = shim_bo_alloc(xdna_device(), kernel, 4, 2, gid_trace);
      TORCH_CHECK(
          stream.instr && stream.tmp && stream.trace,
          "failed to allocate XDNA GEMM control buffers: ",
          shim_last_error());
      TORCH_CHECK(
          shim_bo_write(stream.instr, blob.data(), blob.size(), 0) == 0,
          "failed to write XDNA GEMM instructions: ",
          shim_last_error());
      TORCH_CHECK(
          shim_bo_sync_to_device(stream.instr) == 0,
          "failed to sync XDNA GEMM instructions: ",
          shim_last_error());
      stream.instr_words = blob.size() / 4;
    }
  }

  XdnaGemmStream* find(int64_t m, int64_t k, int64_t n) {
    for (auto& stream : streams) {
      if (stream.m == m && stream.k == k && stream.n == n) {
        return &stream;
      }
    }
    return nullptr;
  }

  at::Tensor run(
      const at::Tensor& lhs,
      const at::Tensor& rhs,
      XdnaGemmStream& stream) {
    ensure_device_current(lhs);
    ensure_device_current(rhs);
    auto out = empty_memory_format(
        {c10::SymInt(stream.m), c10::SymInt(stream.n)},
        at::ScalarType::BFloat16,
        at::Layout::Strided,
        c10::Device(kXdnaType, 0),
        false,
        at::MemoryFormat::Contiguous);

    prepare_npu_output(out);
    auto* a = allocation_from_tensor(lhs);
    auto* b = allocation_from_tensor(rhs);
    auto* c = allocation_from_tensor(out);
    {
      std::lock_guard<std::mutex> guard(mutex);
      note_dispatch(kernel, "gemm");
      TORCH_CHECK(
          shim_run_matmul8(
              kernel,
              3,
              stream.instr,
              stream.instr_words,
              a->bo,
              b->bo,
              c->bo,
              stream.tmp,
              stream.trace) == 0,
          "XDNA GEMM dispatch failed: ",
          shim_last_error());
    }
    mark_device_dirty(out);
    return out;
  }
};

// Which NPU paths may run: 2 = all, 1 = no NPU weight gradients (they live in
// a second xclbin, so every step pays two ~2.6 ms context switches), 0 = CPU
// only.  Set from Python (the step autotuner in device.py) between steps.
std::atomic<int> g_npu_mode{2};

std::unique_ptr<XdnaGemmRuntime>& gemm_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaGemmRuntime>();
  return *slot;
}

struct MappedCpuStat {
  uint64_t calls = 0;
  uint64_t total_ns = 0;
};

std::mutex& mapped_cpu_stats_mutex() {
  static auto* value = new std::mutex();
  return *value;
}

std::unordered_map<std::string, MappedCpuStat>& mapped_cpu_stats_map() {
  static auto* value =
      new std::unordered_map<std::string, MappedCpuStat>();
  return *value;
}

bool profile_mapped_cpu() {
  static const bool enabled = []() {
    const char* raw = std::getenv("XDNA_PROFILE_MAPPED_CPU");
    return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
  }();
  return enabled;
}

void record_mapped_cpu_ns(const char* name, uint64_t ns) {
  if (!profile_mapped_cpu()) return;
  std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
  auto& stat = mapped_cpu_stats_map()[name];
  ++stat.calls;
  stat.total_ns += ns;
}

// The innermost host op running on this thread (profiling only): lazy writes
// are counted under the op that forced them.
thread_local const char* g_mapped_phase = nullptr;

// "lazy.write[<op>].<rows|values>" in mapped_cpu_stats: which ops write lazy
// values, so where a lazy chain breaks.
void record_lazy_write(const char* kind, std::chrono::steady_clock::time_point t0) {
  if (!profile_mapped_cpu()) return;
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - t0).count();
  static thread_local std::string key;
  key = std::string("lazy.write[") + (g_mapped_phase ? g_mapped_phase : "fallback") + "]." + kind;
  std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
  auto& stat = mapped_cpu_stats_map()[key];
  ++stat.calls;
  stat.total_ns += uint64_t(ns);
}

// XDNA_PROFILE_MAPPED_CPU=2 also keeps every scope as (thread, name, start,
// end), for critical-path analysis (mapped_cpu_timeline()).
struct MappedCpuSpan {
  uint64_t tid;
  const char* name;
  int64_t t0, t1;  // steady_clock ns
};

bool profile_timeline() {
  static const bool enabled = [] {
    const char* raw = std::getenv("XDNA_PROFILE_MAPPED_CPU");
    return raw != nullptr && raw[0] == '2';
  }();
  return enabled;
}

std::vector<MappedCpuSpan>& mapped_cpu_timeline_spans() {
  static auto* spans = new std::vector<MappedCpuSpan>();
  return *spans;
}

class ScopedMappedCpu {
 public:
  explicit ScopedMappedCpu(const char* name)
      : name_(name), enabled_(profile_mapped_cpu()) {
    sync_host_threads();
    if (enabled_) {
      prev_phase_ = g_mapped_phase;
      g_mapped_phase = name;
      start_ = std::chrono::steady_clock::now();
    }
  }
  ~ScopedMappedCpu() {
    if (!enabled_) return;
    g_mapped_phase = prev_phase_;
    const auto end = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            end - start_).count());
    record_mapped_cpu_ns(name_, ns);
    if (profile_timeline()) {
      const uint64_t tid = std::hash<std::thread::id>()(std::this_thread::get_id());
      std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
      mapped_cpu_timeline_spans().push_back(
          {tid, name_, start_.time_since_epoch().count(), end.time_since_epoch().count()});
    }
  }
 private:
  const char* name_;
  bool enabled_;
  const char* prev_phase_ = nullptr;
  std::chrono::steady_clock::time_point start_{};
};

// conv3x3w: 3x3 / stride 1 / pad 1 convolution on the whole array for any
// batch, height, channel count and width <= 64 (xdna_train/_designs/conv3x3w.py).
// One xclbin; an instruction stream per (groups, padded width, channel chunks),
// compiled on first use by a background job and cached on disk.  Until a
// stream exists the conv takes the next path (full-frame families or CPU), so
// a new shape never blocks the op itself; the Python side pauses training at
// the next optimizer step until the builds are done (device.py, XDNA_WAIT_FOR_BUILDS).
// Arithmetic: bf16 activations x bfp16
// weights with a bf16 running sum (~1.2% rel. RMS vs fp32; CPU bf16 ~0.2%).
// User-visible state of the background kernel builds, shared by all IRON
// families (conv3x3w forward/dX and the dW programs).  A "batch" starts when
// the first build is queued and ends when none is left.  Messages go to
// stderr, prefixed "torch-xdna2:": a start line (once the shapes of the first
// step have been collected, or when Python is about to wait), a progress line
// every 20 s, and a done line.  Nothing is printed on a warm cache.
struct IronBuildReport {
  std::mutex m;
  std::condition_variable cv;
  int pending = 0, done = 0, failed = 0, total = 0;  // current batch
  int running = 0;                                    // builds in flight
  int jobs = 0;
  bool announced = false;
  bool thread_started = false;
  std::chrono::steady_clock::time_point t0{}, last_print{};

  // XDNA_BUILD_JOBS, default min(4, max(1, cpus / 4)): a build is mostly one
  // single-threaded compiler process plus short parallel phases.
  int max_jobs() {
    if (jobs == 0) {
      int n = 0;
      if (const char* raw = std::getenv("XDNA_BUILD_JOBS")) n = std::atoi(raw);
      if (n <= 0) {
        const int cpus = static_cast<int>(std::thread::hardware_concurrency());
        n = std::min(4, std::max(1, cpus / 4));
      }
      jobs = n;
    }
    return jobs;
  }

  static std::string duration(double seconds) {
    const int s = static_cast<int>(seconds + 0.5);
    char buf[32];
    if (s < 60) std::snprintf(buf, sizeof buf, "%ds", s);
    else std::snprintf(buf, sizeof buf, "%dm%02ds", s / 60, s % 60);
    return buf;
  }
  double elapsed() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  // Callers hold `m`.
  void announce_locked() {
    if (announced || pending == 0) return;
    announced = true;
    last_print = std::chrono::steady_clock::now();
    std::fprintf(stderr,
        "torch-xdna2: compiling %d NPU kernel program%s (first run after an install or "
        "update; cached afterwards)...\n", total, total == 1 ? "" : "s");
    std::fflush(stderr);
  }

  void progress_loop() {
    using namespace std::chrono;
    std::unique_lock<std::mutex> lock(m);
    for (;;) {
      cv.wait(lock, [&] { return pending > 0; });
      while (pending > 0) {
        const auto now = steady_clock::now();
        if (!announced) {
          if (now - t0 >= seconds(2)) announce_locked();
        } else if (now - last_print >= seconds(20)) {
          last_print = now;
          std::fprintf(stderr, "torch-xdna2: NPU kernel programs: %d/%d compiled, %s elapsed\n",
                       done, total, duration(elapsed()).c_str());
          std::fflush(stderr);
        }
        cv.wait_for(lock, seconds(1));
      }
    }
  }

  void add() {
    std::lock_guard<std::mutex> lock(m);
    if (pending == 0) {
      done = failed = total = 0;
      announced = false;
      t0 = std::chrono::steady_clock::now();
    }
    ++pending;
    ++total;
    if (!thread_started) {
      thread_started = true;
      std::thread([this] { progress_loop(); }).detach();
    }
    cv.notify_all();
  }

  void finish(bool ok) {
    std::lock_guard<std::mutex> lock(m);
    ++done;
    if (!ok) ++failed;
    if (--pending == 0 && announced) {
      if (failed > 0) {
        std::fprintf(stderr,
            "torch-xdna2: NPU kernel programs ready: %d compiled in %s, %d failed "
            "(those convolutions use the CPU)\n",
            done - failed, duration(elapsed()).c_str(), failed);
      } else {
        std::fprintf(stderr, "torch-xdna2: NPU kernel programs ready: %d compiled in %s\n",
                     done, duration(elapsed()).c_str());
      }
      std::fflush(stderr);
    }
    cv.notify_all();
  }

  // At most max_jobs() builds run at once across all families.
  void acquire_slot() {
    std::unique_lock<std::mutex> lock(m);
    const int limit = max_jobs();
    cv.wait(lock, [&] { return running < limit; });
    ++running;
  }
  void release_slot() {
    std::lock_guard<std::mutex> lock(m);
    --running;
    cv.notify_all();
  }

  // Python: announce now (it is about to wait), then wait for the batch to end.
  void announce() {
    std::lock_guard<std::mutex> lock(m);
    announce_locked();
  }
  int wait(double timeout_s) {
    std::unique_lock<std::mutex> lock(m);
    cv.wait_for(lock, std::chrono::duration<double>(timeout_s), [&] { return pending == 0; });
    return pending;
  }
};

IronBuildReport& iron_build_report() {
  static auto* r = new IronBuildReport();
  return *r;
}

// Compiles IRON instruction streams in the background, up to
// XDNA_BUILD_JOBS at a time (shared by all families), each key at most once
// per process.  `cmd` is the design script invocation; a build appends
// "--out <dir> <args>" and must write <dir>/<key>.bin (atomically: the file
// existing means it is complete).  Every build also tries to create the shared
// <dir>/<xclbin> (rename of a per-key temp file, same content for every key),
// so while that file is missing only one build runs.
struct IronStreamBuilder {
  std::string dir;
  std::string cmd;  // empty: only streams already on disk are used
  std::string xclbin;  // shared program file name inside dir
  // A family whose streams run on another design's program (dW and Adam on
  // weight_update.py): the design subcommand, also the stream files' prefix.
  std::string prefix;
  bool sync = false;

  std::mutex m;
  std::condition_variable cv;
  std::deque<std::pair<std::string, std::string>> queue;  // key, args
  std::set<std::string> seen;
  int workers = 0;
  int running = 0;                  // builds of this family in flight
  std::atomic<int> outstanding{0};  // queued or building (async mode)

  std::filesystem::path path(const std::string& key) const {
    return std::filesystem::path(dir) / ((prefix.empty() ? "" : prefix + "_") + key + ".bin");
  }
  bool exists(const std::string& key) const { return std::filesystem::exists(path(key)); }

  // posix_spawn, not std::system: fork() would mark this process's memory
  // copy-on-write, and the first host write to a pinned XRT buffer after it
  // moves the page away from the NPU, which keeps reading the stale copy.
  // glibc's posix_spawn shares the address space (vfork semantics).
  static std::string shell_quote(const std::string& value) {
    std::string result = "'";
    for (const char ch : value) {
      if (ch == '\'') result += "'\\''";
      else result += ch;
    }
    return result + "'";
  }

  // Each build logs to its own file, then appends it to build.log in one piece
  // so that parallel builds do not interleave.
  void append_log(const std::string& key_log, const std::string& log, const std::string& key) {
    static std::mutex log_mutex;
    std::lock_guard<std::mutex> lock(log_mutex);
    std::ifstream in(key_log, std::ios::binary);
    std::ofstream out(log, std::ios::binary | std::ios::app);
    out << "== " << key << " ==\n" << in.rdbuf();
    in.close();
    std::error_code ec;
    std::filesystem::remove(key_log, ec);
  }

  bool build(const std::string& key, const std::string& args) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string log = dir + "/build.log";
    const std::string key_log = dir + "/build-" + key + ".log";
    const std::string line = cmd + " --out " + shell_quote(dir) + " " + (prefix.empty() ? "" : prefix + " ") + args +
        " > " + shell_quote(key_log) + " 2>&1";
    std::string sh = "/bin/sh", flag = "-c";
    char* argv[] = {sh.data(), flag.data(), const_cast<char*>(line.c_str()), nullptr};
    pid_t pid = 0;
    int status = 0;
    const int rc = posix_spawn(&pid, "/bin/sh", nullptr, nullptr, argv, environ);
    pid_t waited = -1;
    if (rc == 0) {
      do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    }
    append_log(key_log, log, key);
    const bool ok = rc == 0 && waited >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
        exists(key);
    if (!ok) {
      std::fprintf(stderr,
          "torch-xdna2: convolution program build failed (%s); using CPU fallback. "
          "See %s and run torch-xdna2-doctor.\n", key.c_str(), log.c_str());
      std::fflush(stderr);
    }
    return ok;
  }

  void worker() {
    auto& report = iron_build_report();
    for (;;) {
      std::string key, args;
      {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] {
          return !queue.empty() &&
                 (running == 0 || std::filesystem::exists(std::filesystem::path(dir) / xclbin));
        });
        key = queue.front().first;
        args = queue.front().second;
        queue.pop_front();
        ++running;
      }
      report.acquire_slot();
      const bool ok = build(key, args);
      report.release_slot();
      {
        std::lock_guard<std::mutex> lock(m);
        --running;
      }
      cv.notify_all();
      --outstanding;
      report.finish(ok);
    }
  }

  // Make sure a build of `key` is under way (or done).
  void request(const std::string& key, const std::string& args) {
    if (cmd.empty()) return;
    std::unique_lock<std::mutex> lock(m);
    if (!seen.insert(key).second) return;
    if (sync) {
      lock.unlock();
      std::fprintf(stderr,
          "torch-xdna2: compiling NPU kernel program %s (synchronous build)...\n", key.c_str());
      std::fflush(stderr);
      const auto t0 = std::chrono::steady_clock::now();
      build(key, args);
      std::fprintf(stderr, "torch-xdna2: %s done in %s\n", key.c_str(),
                   IronBuildReport::duration(std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0).count()).c_str());
      std::fflush(stderr);
      return;
    }
    queue.emplace_back(key, args);
    ++outstanding;
    iron_build_report().add();
    if (workers < iron_build_report().max_jobs()) {
      ++workers;
      std::thread([this] { worker(); }).detach();
    }
    cv.notify_all();
  }

  // True if the stream exists; otherwise queues its build.
  bool ready(const std::string& key, const std::string& args) {
    if (exists(key)) return true;
    request(key, args);
    return exists(key);
  }
};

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

  // A device-side window of this buffer (cached).
  ShimBo* sub(size_t offset, size_t size) {
    if (offset == 0 && size == bytes) return bo;
    std::lock_guard<std::mutex> lock(subs_mutex);
    auto& b = subs[{offset, size}];
    if (!b) {
      b = shim_bo_subbuffer(bo, size, offset);
      TORCH_CHECK(b, "failed to create conv3x3w sub-buffer: ", shim_last_error());
    }
    return b;
  }
};

// Before an NPU dispatch reads a buffer of host-written rows: flushes the CPU
// cache once per acquire.  The host writes such a buffer only between
// acquire_rows_buffer and the end of its kernel (rows tensors are immutable),
// and the lines it reads back afterwards stay clean, which the NPU's reads of
// DRAM never see.  (Streaming stores do not make a flush unnecessary: with
// the lines cached the NPU read stale data on hardware, scratchpad
// spike9/probe_nt.py.)  The dX and the dW of a conv read the same rows, so
// this saves the second flush; the lock keeps the other reader from
// dispatching before the flush ends.
void flush_for_npu_read(Conv3x3wPacked& b, const char* what) {
  std::lock_guard<std::mutex> lock(b.subs_mutex);
  if (!b.host_dirty) return;
  TORCH_CHECK(shim_bo_sync_to_device(b.bo) == 0, "failed to sync ", what, ": ", shim_last_error());
  b.host_dirty = false;
}

std::mutex& packed_pool_mutex() {
  static auto* m = new std::mutex();
  return *m;
}

std::multimap<size_t, Conv3x3wPacked*>& packed_pool() {
  static auto* pool = new std::multimap<size_t, Conv3x3wPacked*>();
  return *pool;
}

// Replay (step 4, increment 4): a flush of a graph seen before takes its
// buffers in the same order as last time, so the k-th buffer it acquires is
// the one its k-th acquire got then (same addresses: its submissions'
// patched streams repeat, ReplayArena::Instr).  A buffer is reused only if
// nothing else holds it any more (a result tensor kept from last step gets a
// fresh one; its submission is then patched again).
// A graph gets an arena from its second flush on (the first steps learn
// shapes: each a new graph), and at most kReplayArenas are kept (least
// recently used freed: buffers and streams).
struct ReplayArena {
  struct Buf {
    bool out = false;  // acquire_npu_out (else acquire_packed)
    std::shared_ptr<Conv3x3wPacked> p;
  };
  std::vector<Buf> bufs;
  size_t next = 0;
  // Per submission of the flush (in order): its program, the signature of
  // its stream keys and target addresses, its uploaded stream.
  struct Instr {
    std::string program;
    std::vector<uint64_t> sig;
    ShimBo* bo = nullptr;
    size_t bytes = 0, words = 0;
  };
  std::vector<Instr> instr;
  size_t next_instr = 0;

  void clear() {
    for (auto& in : instr)
      if (in.bo) shim_bo_free(in.bo);
    instr.clear();
    bufs.clear();
  }
  ~ReplayArena() { clear(); }

  template <class Fresh>
  std::shared_ptr<Conv3x3wPacked> take(bool out, size_t bytes, Fresh fresh) {
    const size_t i = next++;
    if (i < bufs.size() && bufs[i].out == out && bufs[i].p && bufs[i].p->bytes == bytes && bufs[i].p.use_count() == 1) {
      if (out) bufs[i].p->host_dirty = false;  // as acquire_npu_out's pool reuse
      return bufs[i].p;
    }
    auto p = fresh();
    if (i >= bufs.size()) bufs.resize(i + 1);
    bufs[i] = {out, p};
    return p;
  }
};
thread_local ReplayArena* g_replay = nullptr;

std::shared_ptr<Conv3x3wPacked> acquire_packed_fresh(size_t bytes);
std::shared_ptr<Conv3x3wPacked> acquire_npu_out_fresh(size_t bytes);
std::shared_ptr<Conv3x3wPacked> acquire_packed(size_t bytes) {
  if (g_replay) return g_replay->take(false, bytes, [&] { return acquire_packed_fresh(bytes); });
  return acquire_packed_fresh(bytes);
}
std::shared_ptr<Conv3x3wPacked> acquire_npu_out(size_t bytes) {
  if (g_replay) return g_replay->take(true, bytes, [&] { return acquire_npu_out_fresh(bytes); });
  return acquire_npu_out_fresh(bytes);
}

std::shared_ptr<Conv3x3wPacked> acquire_packed_fresh(size_t bytes) {
  Conv3x3wPacked* buf = nullptr;
  {
    std::lock_guard<std::mutex> lock(packed_pool_mutex());
    auto it = packed_pool().find(bytes);
    if (it != packed_pool().end()) {
      buf = it->second;
      packed_pool().erase(it);
    }
  }
  if (!buf) {
    buf = new Conv3x3wPacked();
    buf->bo = shim_bo_alloc(xdna_device(), nullptr, bytes, 2, 0);
    TORCH_CHECK(buf->bo, "failed to allocate conv3x3w input: ", shim_last_error());
    buf->ptr = shim_bo_map(buf->bo);
    TORCH_CHECK(buf->ptr, "failed to map conv3x3w input: ", shim_last_error());
    buf->bytes = bytes;
    std::memset(buf->ptr, 0, bytes);
  }
  return std::shared_ptr<Conv3x3wPacked>(buf, [](Conv3x3wPacked* b) {
    if (shim_dispatch_poisoned()) return;  // a stuck command may still use it: leak
    std::lock_guard<std::mutex> lock(packed_pool_mutex());
    packed_pool().emplace(b->bytes, b);
  });
}

std::mutex& out_pool_mutex() {
  static auto* m = new std::mutex();
  return *m;
}

std::multimap<size_t, Conv3x3wPacked*>& out_pool() {
  static auto* pool = new std::multimap<size_t, Conv3x3wPacked*>();
  return *pool;
}

// An NPU output buffer the CPU only ever reads.  Host memory is not coherent
// with NPU writes: a dirty cache line the CPU left in an output buffer (e.g. a
// recycled tensor) can be written back after the NPU wrote it, silently
// replacing its result.  So outputs never come from the tensor allocator, and
// a new buffer is flushed once.
std::shared_ptr<Conv3x3wPacked> acquire_npu_out_fresh(size_t bytes) {
  Conv3x3wPacked* buf = nullptr;
  {
    std::lock_guard<std::mutex> lock(out_pool_mutex());
    auto it = out_pool().find(bytes);
    if (it != out_pool().end()) {
      buf = it->second;
      out_pool().erase(it);
    }
  }
  if (!buf) {
    buf = new Conv3x3wPacked();
    buf->bo = shim_bo_alloc(xdna_device(), nullptr, bytes, 2, 0);
    TORCH_CHECK(buf->bo, "failed to allocate conv3x3w output: ", shim_last_error());
    buf->ptr = shim_bo_map(buf->bo);
    TORCH_CHECK(buf->ptr, "failed to map conv3x3w output: ", shim_last_error());
    buf->bytes = bytes;
    TORCH_CHECK(shim_bo_sync_to_device(buf->bo) == 0,
                "failed to sync conv3x3w output: ", shim_last_error());
  }
  buf->host_dirty = false;  // the CPU only reads it
  return std::shared_ptr<Conv3x3wPacked>(buf, [](Conv3x3wPacked* b) {
    if (shim_dispatch_poisoned()) return;  // a stuck command may still use it: leak
    std::lock_guard<std::mutex> lock(out_pool_mutex());
    out_pool().emplace(b->bytes, b);
  });
}

// XDNA_CONV_DIRECT_INPUT=0 turns stage 6 off (convs pack every input).
bool conv_direct_input_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("XDNA_CONV_DIRECT_INPUT");
    return !(e && e[0] == '0');
  }();
  return on;
}

// Stage 7 (conv3x3w --prologue): a conv applies its input's lazy
// BatchNorm/activation on the NPU core and reads the source rows directly.
bool conv_prologue_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("XDNA_CONV_PROLOGUE");
    return !(e && e[0] == '0');
  }();
  return on && conv_direct_input_enabled();
}

// Host-written rows the next conv may read directly (stage 6,
// XdnaConvRows::npu).  Its own pool: the CPU writes these buffers, so they
// must never become NPU outputs (a dirty line could land over an NPU result).
// The writers fill only valid rows, so a buffer is zeroed when created and
// whenever its geometry tag (B, row stride, H, W) changes; a reader flushes
// it to the device before a dispatch.
std::shared_ptr<Conv3x3wPacked> acquire_rows_buffer(size_t bytes, std::array<int64_t, 5> tag) {
  static auto* mutex = new std::mutex();
  static auto* pool = new std::multimap<size_t, Conv3x3wPacked*>();
  Conv3x3wPacked* buf = nullptr;
  {
    std::lock_guard<std::mutex> lock(*mutex);
    auto range = pool->equal_range(bytes);
    auto pick = range.first;
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second->shape == tag) { pick = it; break; }
    }
    if (pick != range.second) {
      buf = pick->second;
      pool->erase(pick);
    }
  }
  if (!buf) {
    buf = new Conv3x3wPacked();
    buf->bo = shim_bo_alloc(xdna_device(), nullptr, bytes, 2, 0);
    TORCH_CHECK(buf->bo, "failed to allocate conv rows: ", shim_last_error());
    buf->ptr = shim_bo_map(buf->bo);
    TORCH_CHECK(buf->ptr, "failed to map conv rows: ", shim_last_error());
    buf->bytes = bytes;
    std::memset(buf->ptr, 0, bytes);
    buf->shape = tag;
  } else if (buf->shape != tag) {
    std::memset(buf->ptr, 0, bytes);
    buf->shape = tag;
  }
  {
    std::lock_guard<std::mutex> lock(buf->subs_mutex);
    buf->host_dirty = true;  // its new writer writes it next
  }
  return std::shared_ptr<Conv3x3wPacked>(buf, [](Conv3x3wPacked* b) {
    if (shim_dispatch_poisoned()) return;  // a stuck command may still use it: leak
    std::lock_guard<std::mutex> lock(*mutex);
    pool->emplace(b->bytes, b);
  });
}

// Width tiling: images wider than 64 run as S vertical strips of `so` output
// columns, each a virtual image of so + 2 data columns (one real neighbour
// column per side); S == 1 is the plain layout.  Mirrors
// conv3x3w_host.strip_geometry.
constexpr int64_t kConv3x3wMaxWidth = 64;
constexpr int64_t kConv3x3wMaxStrip = 62;
// Rows of one core's input window (conv3x3w.WIN_ROWS): a direct read of rows
// group g reads buffer rows [g * 2048, g * 2048 + 2048 + this - 64).
constexpr int64_t kConv3x3wWinRows = 64 + 2 * (kConv3x3wMaxWidth + 2) + 2;
// Rows a conv window spans past its first row: a wide grid (wp > 66, chains
// only) reads 3 segments of 66 rows at stride wp, a sum its window from the
// core's first output pixel (conv3x3w.py `wide`, `add_shift`).
int64_t conv_win_span(int64_t wp) {
  return wp > kConv3x3wMaxWidth + 2 ? std::max(2 * wp + kConv3x3wWinRows / 3, wp + 1 + kConv3x3wWinRows)
                                    : kConv3x3wWinRows;
}

struct Conv3x3wStrips {
  int64_t s = 1, so = 0, wg = 0;  // strips, output columns per strip, grid data width
};

Conv3x3wStrips conv3x3w_strips(int64_t w) {
  Conv3x3wStrips g;
  if (w <= kConv3x3wMaxWidth) {
    g.s = 1; g.so = w; g.wg = w;
  } else {
    g.s = (w + kConv3x3wMaxStrip - 1) / kConv3x3wMaxStrip;
    g.so = (w + g.s - 1) / g.s;
    g.wg = g.so + 2;
  }
  return g;
}

// What a conv pack reads for a tensor: a lazy tensor's segments (its own
// bytes are never written unless something else reads them), else the
// tensor itself.  Holds the sources alive while segs points into them.
struct ConvPackInput {
  std::shared_ptr<XdnaVirtualValue> lazy;
  std::vector<XdnaLazySegment> segments;
  std::vector<std::shared_ptr<XdnaConvRows>> rows_alive;
  std::vector<XdnaPackSegment> segs;
};

ConvPackInput conv_pack_input(const at::Tensor& t) {
  ConvPackInput in;
  in.lazy = consumable_value_of(t);
  if (in.lazy) {
    g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
    in.segments = segments_of(t, *in.lazy);
  } else {
    auto x = cpu_alias(t);
    in.segments.push_back(plain_segment(x.is_contiguous() ? x : x.contiguous()));
  }
  in.segs = pack_segments(in.segments, &in.rows_alive);
  return in;
}

// x (NCHW bf16 of `sizes`, as conv_pack_input) -> buf, then sync to the
// device.  halo_zero: zero halo columns (dY for the weight gradient) when the
// image is tiled.
void pack_conv3x3w_input(Conv3x3wPacked& buf, const ConvPackInput& x, at::IntArrayRef sizes,
                         int64_t chunks, bool halo_zero = false) {
  const std::array<int64_t, 5> shape = {sizes[0], sizes[1], sizes[2], sizes[3], chunks};
  if (buf.shape != shape) {
    if (buf.shape != std::array<int64_t, 5>{}) std::memset(buf.ptr, 0, buf.bytes);
    buf.shape = shape;
  }
  const auto g = conv3x3w_strips(shape[3]);
  const int64_t groups = (shape[0] * g.s * (shape[2] + 2) * (g.wg + 2) + 2047) / 2048;
  xdna_conv3x3w_pack_segments_bf16(
      x.segs.data(), int(x.segs.size()), static_cast<uint16_t*>(buf.ptr),
      int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3]), int(g.s), int(g.so),
      halo_zero ? 1 : 0, int(chunks), 0, int(groups));
  TORCH_CHECK(shim_bo_sync_to_device(buf.bo) == 0,
              "failed to sync conv3x3w input: ", shim_last_error());
}

std::array<int64_t, 12> packed_tag_of(const at::Tensor& t, int64_t chunks) {
  return {reinterpret_cast<int64_t>(t.const_data_ptr()),
          static_cast<int64_t>(t.unsafeGetTensorImpl()->version_counter().current_version()),
          static_cast<int64_t>(write_epoch_of(t)),
          t.size(0), t.size(1), t.size(2), t.size(3),
          t.stride(0), t.stride(1), t.stride(2), t.stride(3), chunks};
}

void attach_packed(const at::Tensor& t, int64_t chunks, std::shared_ptr<Conv3x3wPacked> buf) {
  auto* a = allocation_from_tensor(t);
  std::lock_guard<std::mutex> lock(a->packed_mutex);
  a->packed = std::move(buf);
  a->packed_tag = packed_tag_of(t, chunks);
}

// The packed copy attached to t (and detaches it), if it still matches t.
std::shared_ptr<Conv3x3wPacked> take_packed(const at::Tensor& t, int64_t chunks) {
  auto* a = allocation_from_tensor(t);
  std::lock_guard<std::mutex> lock(a->packed_mutex);
  std::shared_ptr<Conv3x3wPacked> buf;
  if (a->packed && a->packed_tag == packed_tag_of(t, chunks)) {
    buf = std::static_pointer_cast<Conv3x3wPacked>(a->packed);
  }
  a->packed.reset();
  return buf;
}

// Defined with the dW runtime: would a conv of this shape get an NPU dW?
bool conv3x3w_dw_wants(int64_t batch, int64_t cin, int64_t cout, int64_t h, int64_t w);

// Stride-2 phases in tap-class order (classes 1-4) with their half-grid taps
// (ty, tx), as conv3x3w.py lists them.  Phase (a, b) at half-grid tap t reads
// kernel index kStride2Kernel[a][t] (dy for rows, dx for columns): a 0 only
// meets t 1 (dy 1); a 1 meets t 0 (dy 0) and t 1 (dy 2).
constexpr int kStride2Phases[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
const std::vector<std::pair<int, int>> kStride2Taps[4] = {
    {{1, 1}}, {{1, 0}, {1, 1}}, {{0, 1}, {1, 1}}, {{0, 0}, {0, 1}, {1, 0}, {1, 1}}};
constexpr int kStride2Kernel[2][2] = {{-1, 1}, {0, 2}};
// A 4x4 stride-2 pad-1 conv's phases (conv3x3w.TAPS4 classes 1-4): phase
// (a, b) meets half-grid rows {1, 2} when a is 0, else {0, 1} (kernel row
// 2 ty - 1 + a), columns alike.
const std::vector<std::pair<int, int>> kStride2Taps4[4] = {{{1, 1}, {1, 2}, {2, 1}, {2, 2}},
                                                           {{1, 0}, {1, 1}, {2, 0}, {2, 1}},
                                                           {{0, 1}, {0, 2}, {1, 1}, {1, 2}},
                                                           {{0, 0}, {0, 1}, {1, 0}, {1, 1}}};

struct Conv3x3wPlan {
  int64_t batch = 0, cin = 0, cout = 0, h = 0, w = 0;  // the real tensor
  int64_t strips = 1, strip_out = 0, grid_w = 0;       // width tiling (see conv3x3w_strips)
  int64_t groups = 0, wp = 0, chunks = 0;              // of the (virtual) padded grid
  int64_t in_rs = 0;  // > 0: reads its input directly from rows (conv_direct_input)
  // Stage 7: in_rs rows of conv_prologue_input(x), the pointwise applied on
  // the core (stream key _p: B carries a prologue object per chunk).
  bool prologue = false;
  // P1 materialize stream (conv3x3w.py --mat): no taps, the prologue's output
  // as rows (Conv3x3wMatRows).
  bool mat = false;
  // P2 (conv3x3w.py --srcs): the input chunks come from several rows tensors
  // (ConvMultiInput), in_rs 0; out_rs (materialize): output row stride.
  std::string srcs;
  int64_t out_rs = 0;
  // Stride 2 (forward only): run as a stride-1 conv on the half grid (h, w
  // are the output size) over the input's four 2x2 phases, chunks = 4 cin /
  // 64, each phase in its tap class (conv3x3w.TAPS: 9 taps per input channel).
  bool stride2 = false;
  // 1x1 conv (stride 1, no padding): every chunk in tap class 1, the single
  // centre tap of the padded grid, so the output grid is the 3x3 one.
  bool k1 = false;
  // cout <= 64: 64-channel output rows (conv3x3w --narrow), groups even.
  bool narrow = false;
  // Stage 9 (dX only): > 0, the activation-backward epilogue reading the
  // forward output x from direct rows of this row stride (conv3x3w
  // --epilogue; see Conv3x3wEpilogue).
  int64_t epi_rs = 0;
  // > 0: every chunk in this one tap class (conv3x3w.TAPS), its taps from
  // kStride2Taps[tap_class - 1].  1x1 convs (class 1) and the phases of a
  // stride-2 dX (stride2_input_grad).
  int tap_class = 0;
  std::string key;
  // 64-row blocks of K (the weight operand) per output block.
  int64_t k_blocks() const {
    return tap_class ? chunks * int64_t(kStride2Taps[tap_class - 1].size())
                     : stride2 ? 9 * chunks / 4 : 9 * chunks;
  }
  // Channels of the packed value (all four phases for stride 2).
  int64_t pack_channels() const { return stride2 ? 4 * cin : cin; }
  // Channels per output row (the rows' row_stride).
  int64_t out_width() const { return narrow ? 64 : 128; }
};

// Groups an output or host-rows buffer reserves: even, since a narrow conv
// reading it as its input runs its groups in pairs (the last one may be past
// the data: zero or zeroed by the prologue).
int64_t rows_alloc_groups(int64_t groups) { return groups + (groups & 1); }


// The pack segments of a value -> those of its four 2x2 phases (space to
// depth, phase ph at channels [ph * cin, +cin)), as a stride-2 conv packs it.
std::vector<XdnaPackSegment> stride2_phases(const std::vector<XdnaPackSegment>& segs,
                                            int64_t cin) {
  std::vector<XdnaPackSegment> phased;
  for (int ph = 0; ph < 4; ++ph) {
    for (auto sg : segs) {
      sg.c0 += ph * int(cin);
      sg.down = 2;
      sg.pa = kStride2Phases[ph][0];
      sg.pb = kStride2Phases[ph][1];
      phased.push_back(sg);
    }
  }
  return phased;
}

// Stage 6: the rows of x when the conv can read them as its input directly
// (a host-written rows tensor in an NPU buffer, XdnaConvRows::npu), else null.
std::shared_ptr<XdnaConvRows> conv_direct_input(const at::Tensor& x);

// Stage 7: x as rows in an NPU buffer plus the per-channel pointwise the
// conv prologue applies to them (seg null: the rows as they are), when a conv
// with the prologue can read it.  keep holds both alive.
struct ConvPrologueInput {
  std::shared_ptr<XdnaConvRows> rows;
  const XdnaLazySegment* seg = nullptr;
  std::shared_ptr<XdnaVirtualValue> keep;
};
std::optional<ConvPrologueInput> conv_prologue_input(const at::Tensor& x);
// P2: a forward conv input that is a channel cat (lazy segments) of tensors in
// direct rows.  The core reads each source's whole 64-channel chunks from its
// own rows with its own prologue (conv3x3w.py --srcs), so the cat is never
// packed.  A source without NPU rows (the RGB image a U-Net concatenates, a
// CPU conv's output) gets host-written raw rows: only it is copied, and the
// core still applies its pointwise.
struct ConvMultiSource {
  std::shared_ptr<XdnaConvRows> rows;  // null until conv_multi_rows for host rows
  int64_t rs = 0;                      // its row stride
  int seg = 0;                     // its segment in ConvMultiInput::segments
  int64_t chunk0 = 0, chunks = 0;  // its chunks in the conv input
};
struct ConvMultiInput {
  std::shared_ptr<XdnaVirtualValue> value;
  std::vector<XdnaLazySegment> segments;
  std::vector<ConvMultiSource> srcs;
  // Source and chunk of input chunk c.
  std::pair<int, int64_t> source_of(int64_t c) const {
    for (int j = 0; j < int(srcs.size()); ++j)
      if (c < srcs[j].chunk0 + srcs[j].chunks) return {j, c - srcs[j].chunk0};
    TORCH_CHECK(false, "XDNA conv3x3w: chunk outside the sources");
  }
};
std::optional<ConvMultiInput> conv_multi_input(const at::Tensor& x, int64_t wp, int64_t m_total);
// Writes the host rows of mi's sources without NPU rows (once the plan uses it).
void conv_multi_rows(ConvMultiInput& mi, int64_t wp, int64_t m_total, int64_t groups);
// The --srcs spec ("n:rs,...") of input chunks [c0, c0 + n) of mi.
std::string conv_srcs_spec(const ConvMultiInput& mi, int64_t c0, int64_t n);
// XDNA_CONV3X3W_TRACE: why a rows input of a packing conv was not read directly.
void trace_no_prologue(const at::Tensor& x, const char* phase, int plan_prologue);
// Defined with conv_prologue_input: one chunk's prologue B object.
void write_prologue_object(uint8_t* o, const XdnaLazySegment* seg, int64_t c0, int64_t channels,
                           int64_t wp, int64_t h, int64_t m_total, int64_t row0);

struct Conv3x3wWeightSlot {
  ShimBo* bo = nullptr;
  void* ptr = nullptr;
  bool valid = false;
  // Tag: storage pointer, TensorImpl version counter and write epoch identify
  // the contents; the storage is pinned while tagged so its address cannot be
  // reused.
  at::Storage pin;
  const void* data = nullptr;
  uint32_t version = 0;
  uint64_t epoch = 0;
  std::array<int64_t, 8> geom{};  // sizes, strides
  bool dx = false;
  int64_t nb = 0;
  uint64_t last_use = 0;
  // Prologue streams: the BO holds one B per piece (they differ only in the
  // prologue objects' first row); sub-buffer of each, made on first use.
  std::vector<ShimBo*> piece_bos;
};

// Waits for (and frees) an in-flight async dispatch, also when unwinding.
struct Conv3x3wRun {
  ShimRun* r = nullptr;
  Conv3x3wRun() = default;
  Conv3x3wRun(const Conv3x3wRun&) = delete;
  ~Conv3x3wRun() {
    if (r) {
      shim_run_wait(r);
      shim_run_free(r);
    }
  }
  void wait() {
    ShimRun* h = r;
    r = nullptr;
    const int rc = shim_run_wait(h);
    // After a timeout the shim aborts the command; if it cannot, it keeps the
    // run and its buffers alive (this free leaks) and refuses further dispatch.
    shim_run_free(h);
    TORCH_CHECK(rc == 0, "conv3x3w dispatch failed: ", shim_last_error());
  }
};

// P1 materialize mode (conv3x3w.py --mat): act(x * scale + shift) of a
// forward conv's lazy input, written by the NPU as direct rows (buffer row q =
// padded grid row q, 128-channel rows) for that conv's separate dW program,
// so neither the forward nor the dW packs x on the host.  The dispatch runs
// while the CPU goes on; the dW waits for it (wait()).
struct Conv3x3wMatRows {
  std::shared_ptr<XdnaConvRows> rows;
  // Kept until the runs end: the input rows they read, their prologue
  // objects and patched instruction streams (one run per chunk pair).
  std::vector<std::shared_ptr<XdnaConvRows>> src;
  std::vector<std::shared_ptr<Conv3x3wPacked>> b;
  std::vector<ShimBo*> instr;
  std::mutex m;
  std::vector<ShimRun*> runs;
  void wait() {
    std::lock_guard<std::mutex> lock(m);
    int rc = 0;
    for (auto* r : runs) {
      rc |= shim_run_wait(r);
      shim_run_free(r);  // see Conv3x3wRun::wait
    }
    runs.clear();
    TORCH_CHECK(rc == 0, "conv3x3w materialize dispatch failed: ", shim_last_error());
  }
  ~Conv3x3wMatRows() {
    for (auto* r : runs) {
      shim_run_wait(r);
      shim_run_free(r);
    }
    for (auto* i : instr) shim_bo_free(i);
  }
};

void attach_mat_rows(const at::Tensor& t, std::shared_ptr<Conv3x3wMatRows> m) {
  auto* a = allocation_from_tensor(t);
  std::lock_guard<std::mutex> lock(a->packed_mutex);
  a->mat_rows = std::move(m);
  a->mat_tag = packed_tag_of(t, 0);
}

// The materialized rows attached to t if they still match t; `take` detaches.
// Materialize dispatches still queued on the NPU.  A timed placement call
// (ConvMeasure) waits for them first: their NPU time is the producer's, and
// counted against the next conv it moved that conv to the CPU (lab04 conv12:
// 13.8 vs 0.6 ms).
std::mutex g_mat_inflight_mutex;
std::vector<std::weak_ptr<Conv3x3wMatRows>> g_mat_inflight;

void wait_mat_inflight() {
  std::vector<std::weak_ptr<Conv3x3wMatRows>> v;
  {
    std::lock_guard<std::mutex> lock(g_mat_inflight_mutex);
    v.swap(g_mat_inflight);
  }
  for (auto& w : v)
    if (auto m = w.lock()) m->wait();
}

std::shared_ptr<Conv3x3wMatRows> mat_rows_of(const at::Tensor& t, bool take) {
  auto* a = allocation_from_tensor(t);
  std::lock_guard<std::mutex> lock(a->packed_mutex);
  std::shared_ptr<Conv3x3wMatRows> m;
  if (a->mat_rows && a->mat_tag == packed_tag_of(t, 0)) {
    m = std::static_pointer_cast<Conv3x3wMatRows>(a->mat_rows);
  }
  if (take) a->mat_rows.reset();
  return m;
}

struct Conv3x3wStream;
struct Conv3x3wPiece {
  int64_t g0 = 0, ng = 0;
  Conv3x3wStream* stream = nullptr;
};

struct Conv3x3wStream {
  ShimBo* instr = nullptr;
  size_t instr_words = 0;
  // --srcs streams: the words as built, and the BOs of the per-dispatch copy
  // with the sources' address patches (conv3x3w_patch_sources).
  std::vector<uint32_t> words;
  ShimBo* patched[2] = {nullptr, nullptr};
  int next_patched = 0;
  // bfp16 weight BOs, one per (weight tensor, fwd/dx, 128-channel block): the
  // stream is shared by every layer with the same shape key, so the tag says
  // which encoding a BO currently holds.
  std::vector<Conv3x3wWeightSlot> wslots;
  uint64_t use_clock = 0;
};

// Set by the conv entry kernels right before the run they mean; run() takes it.
thread_local LazyOutputUse g_conv_out_use;

// Stage 9: a dX whose gradient goes straight into the backward of a
// LeakyReLU/ReLU of a BatchNorm of x (the forward conv output, in direct NPU
// rows).  The core returns g = dz * (bf16(x*scale+shift) > 0 ? 1 : slope)
// instead of dz and sums g and g*x per channel (the rows BatchNorm backward
// then skips its statistics pass).  scale is rounded to bf16 on the core, as
// the stage 7 prologue does.
struct Conv3x3wEpilogue {
  std::shared_ptr<XdnaConvRows> x;
  XdnaLazySegment seg;  // the BatchNorm affine and the activation (act, slope)
  std::vector<double> grad_sum, grad_dot;  // out, per channel
};

struct XdnaConv3x3wRuntime {
  static constexpr int64_t kN = 128;
  static constexpr int64_t kKStep = 64;
  static constexpr int64_t kGroupOutRows = 2048;
  static constexpr int64_t kGroupRows = 2182;
  static constexpr int64_t kMaxGroups = 1024;

  IronStreamBuilder builder;
  int64_t min_macs = 0;

  std::mutex mutex;  // kernel, streams, dispatch
  ShimKernel* kernel = nullptr;
  std::map<std::string, std::unique_ptr<Conv3x3wStream>> streams;

  static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

  std::filesystem::path xclbin_path() const {
    return std::filesystem::path(builder.dir) / "conv3x3w.xclbin";
  }

  static double env_double(const char* name, double fallback) {
    if (const char* raw = std::getenv(name)) {
      const double v = std::atof(raw);
      if (v > 0.0) return v;
    }
    return fallback;
  }

  // The NPU computes the padded (H+2)x(W+2) grid with Cin padded to 64-channel
  // chunks and Cout to 128-channel blocks, plus host pack/unpack of the real
  // bf16 tensors, so skinny convs (RGB input) lose to the CPU.  Rates are per
  // millisecond: NPU_GMACS / CPU_GMACS in 1e9 MAC/ms, HOST_GBS in 1e9 B/s.
  // XDNA_CONV3X3W_FORCE=1 bypasses the model.
  static bool cost_model_prefers_npu(const Conv3x3wPlan& p, int64_t real_macs) {
    static const bool force = [] {
      const char* raw = std::getenv("XDNA_CONV3X3W_FORCE");
      return raw != nullptr && raw[0] != 0 && std::strcmp(raw, "0") != 0;
    }();
    if (g_conv_placement == 2) return false;
    if (g_conv_placement == 1 || force) return true;
    if (g_conv_choice == 2) return false;
    if (g_conv_choice == 1) return true;
    static const double overhead_ms = env_double("XDNA_CONV3X3W_NPU_OVERHEAD_MS", 0.5);
    static const double npu_gmacs = env_double("XDNA_CONV3X3W_NPU_GMACS", 5.5);
    static const double host_gbs = env_double("XDNA_CONV3X3W_HOST_GBS", 20.0);
    static const double cpu_gmacs = env_double("XDNA_CONV3X3W_CPU_GMACS", 0.9);
    const double padded_macs = double(p.groups * kGroupOutRows) *
        double(p.k_blocks() * kKStep) * double(ceil_div(p.cout, kN) * kN);
    const double io_bytes =
        2.0 * double(p.batch) * (double(p.pack_channels()) + double(p.cout)) * p.h * p.w;  // real tensors
    const double npu_ms =
        overhead_ms + padded_macs / (npu_gmacs * 1e9) + io_bytes / (host_gbs * 1e6);
    const double cpu_ms = double(real_macs) / (cpu_gmacs * 1e9);
    // Break-even convs lose in practice (host-thread contention, extra memory
    // traffic), so require a margin.
    static const double margin = env_double("XDNA_CONV3X3W_MARGIN", 0.8);
    return npu_ms < margin * cpu_ms;
  }

  // Shape check only (no stream lookup).  `x` is the conv input (or dY for
  // dX), `weight_cout`/`weight_cin` the effective output/input channels.
  std::optional<Conv3x3wPlan> plan(
      const at::Tensor& x,
      const at::Tensor& weight,
      bool for_dx,
      c10::SymIntArrayRef stride,
      c10::SymIntArrayRef padding,
      c10::SymIntArrayRef dilation,
      bool transposed,
      c10::SymIntArrayRef output_padding,
      const c10::SymInt& groups,
      bool allow_prologue = false) const {
    const bool k1 = weight.dim() == 4 && weight.size(2) == 1 && weight.size(3) == 1;
    if (x.scalar_type() != at::ScalarType::BFloat16 ||
        weight.scalar_type() != at::ScalarType::BFloat16 ||
        x.dim() != 4 || weight.dim() != 4 ||
        !(k1 || (weight.size(2) == 3 && weight.size(3) == 3)) ||
        stride.size() != 2 || stride[0] != stride[1] ||
        !(stride[0] == 1 || (stride[0] == 2 && !for_dx && !k1)) ||
        padding.size() != 2 || padding[0] != (k1 ? 0 : 1) || padding[1] != (k1 ? 0 : 1) ||
        dilation.size() != 2 || dilation[0] != 1 || dilation[1] != 1 ||
        transposed ||
        output_padding.size() != 2 ||
        output_padding[0] != 0 || output_padding[1] != 0 ||
        groups != 1) {
      return std::nullopt;
    }
    Conv3x3wPlan p;
    p.batch = x.size(0);
    p.cin = for_dx ? weight.size(0) : weight.size(1);
    p.cout = for_dx ? weight.size(1) : weight.size(0);
    p.stride2 = stride[0] == 2;
    p.k1 = k1;
    // A stride-2 dX phase (stride2_input_grad): a stride-1 3x3 conv in one tap class.
    p.tap_class = k1 ? 1 : (!for_dx && !p.stride2 ? g_conv_tap_class : 0);
    p.h = x.size(2);
    p.w = x.size(3);
    if (x.size(1) != p.cin || p.batch < 1 || p.h < 1 || p.w < 1 ||
        p.cin < 1 || p.cout < 1) {
      return std::nullopt;
    }
    if (p.stride2) {
      // Whole 64-channel chunks per phase, and even sizes (then the output is
      // exactly the half grid).
      if (p.cin % kKStep != 0 || p.h % 2 != 0 || p.w % 2 != 0) return std::nullopt;
      p.h /= 2;
      p.w /= 2;
    }
    const int64_t real_macs = p.batch * p.h * p.w * p.cin * p.cout *
        (p.tap_class ? int64_t(kStride2Taps[p.tap_class - 1].size()) : 9);
    if (real_macs < min_macs) return std::nullopt;
    const auto tiles = conv3x3w_strips(p.w);
    p.strips = tiles.s; p.strip_out = tiles.so; p.grid_w = tiles.wg;
    p.wp = p.grid_w + 2;
    p.groups = ceil_div(p.batch * p.strips * (p.h + 2) * p.wp, kGroupOutRows);
    p.chunks = ceil_div(p.pack_channels(), kKStep);
    // conv3x3w --narrow: a conv with at most 64 output channels writes
    // 64-channel rows (the NPU's two output objects hold two groups instead of
    // two channel halves), so it and every rows op after it move no unused half.
    p.narrow = p.cout <= 64;
    if (p.narrow) p.groups = rows_alloc_groups(p.groups);
    if (!cost_model_prefers_npu(p, real_macs)) return std::nullopt;
    if (p.groups > kMaxGroups) return std::nullopt;
    if (auto direct = p.stride2 ? nullptr : conv_direct_input(x)) {
      p.in_rs = direct->row_stride;
    } else if (allow_prologue && !for_dx && !p.stride2 && !p.tap_class) {  // the core's prologue: dense chunks only
      if (auto pro = conv_prologue_input(x)) {
        p.in_rs = pro->rows->row_stride;
        p.prologue = true;
      }
    }
    p.key = plan_key(p);
    return p;
  }

  // Chunks per tap class (conv3x3w --classes), "" for the dense conv.
  static std::string classes_of(const Conv3x3wPlan& p, char sep) {
    if (p.tap_class) {
      std::string r = "0";
      for (int c = 1; c <= 4; ++c) r += sep + std::string(c == p.tap_class ? std::to_string(p.chunks) : "0");
      return r;
    }
    if (!p.stride2) return "";
    const std::string n = std::to_string(p.chunks / 4);
    return "0" + std::string(1, sep) + n + sep + n + sep + n + sep + n;
  }

  static std::string plan_key(const Conv3x3wPlan& p) {
    return "g" + std::to_string(p.groups) + "_w" + std::to_string(p.wp) +
        "_c" + std::to_string(p.chunks) + (p.in_rs ? "_i" + std::to_string(p.in_rs) : "") +
        (p.srcs.empty() ? "" : "_s" + srcs_key(p.srcs)) +
        (p.stride2 || p.tap_class ? "_t" + classes_of(p, '-') : "") + (p.prologue ? "_p" : "") +
        (p.narrow ? "_n" : "") + (p.epi_rs ? "_e" + std::to_string(p.epi_rs) : "") +
        (p.mat ? "_m" : "") + (p.out_rs ? "_o" + std::to_string(p.out_rs) : "");
  }

  // conv3x3w.stream_key's form of a --srcs spec ("2:128,1:64" -> "2x128-1x64").
  static std::string srcs_key(std::string v) {
    for (auto& ch : v) ch = ch == ':' ? 'x' : ch == ',' ? '-' : ch;
    return v;
  }

  static std::string build_args(const Conv3x3wPlan& p) {
    return "--groups " + std::to_string(p.groups) + " --wp " + std::to_string(p.wp) +
        " --chunks " + std::to_string(p.chunks) +
        (p.in_rs ? " --in-cin " + std::to_string(p.in_rs) : "") +
        (p.stride2 || p.tap_class ? " --classes " + classes_of(p, ',') : "") + (p.prologue ? " --prologue 1" : "") +
        (p.narrow ? " --narrow 1" : "") + (p.epi_rs ? " --epilogue " + std::to_string(p.epi_rs) : "") +
        (p.mat ? " --mat 1" : "") + (p.srcs.empty() ? "" : " --srcs " + p.srcs) +
        (p.out_rs ? " --out-rs " + std::to_string(p.out_rs) : "");
  }

  // A --srcs stream's instruction words with each source's address patches
  // (its fills address region j of argument 0, conv3x3w.SRC_REGION) moved to
  // its rows from grid row g0 * 2048 (+ chunk0 chunks into the row), relative
  // to x_arg, the BO passed as argument 0.  DDR_PATCH (12 words): opcode
  // 0x81, size 48, argument index at +8, 64-bit byte offset at +10.  The
  // offset may point into any BO, also below x_arg (any-BO probe).
  static void patch_sources(std::vector<uint32_t>& w, ShimBo* x_arg, int64_t g0,
                            const std::vector<std::pair<const XdnaConvRows*, int64_t>>& srcs) {
    constexpr uint64_t kRegionBytes = uint64_t(1) << 28;  // SRC_REGION elements * 2
    const uint64_t base = shim_bo_address(x_arg);
    for (size_t i = 0; i + 11 < w.size(); ++i) {
      if ((w[i] & 0xFF) != 0x81 || w[i + 1] != 48) continue;
      if (w[i + 8] == 0) {
        const uint64_t old = uint64_t(w[i + 10]) | (uint64_t(w[i + 11]) << 32);
        const size_t j = static_cast<size_t>(old / kRegionBytes);
        TORCH_CHECK(j < srcs.size(), "XDNA conv3x3w: address patch outside the sources");
        const auto& r = *srcs[j].first;
        const uint64_t row0 = static_cast<uint64_t>(
            r.base - r.margin * r.row_stride - static_cast<const uint16_t*>(r.npu->ptr)) * 2;
        const uint64_t v = shim_bo_address(r.npu->bo) + row0 +
            static_cast<uint64_t>(g0 * kGroupOutRows * r.row_stride * 2 + srcs[j].second * kKStep * 2) +
            (old - j * kRegionBytes) - base;
        w[i + 10] = static_cast<uint32_t>(v);
        w[i + 11] = static_cast<uint32_t>(v >> 32);
      }
      i += 11;
    }
  }

  // The instruction BO for one dispatch of a --srcs stream (run() keeps at
  // most one in flight per stream; two copies for slack).
  ShimBo* patched_instr(Conv3x3wStream& st, ShimBo* x_arg, int64_t g0, const ConvMultiInput& mi) {
    std::vector<std::pair<const XdnaConvRows*, int64_t>> srcs;
    for (const auto& src : mi.srcs) srcs.emplace_back(src.rows.get(), 0);
    auto w = st.words;
    patch_sources(w, x_arg, g0, srcs);
    ShimBo*& bo = st.patched[st.next_patched];
    st.next_patched ^= 1;
    if (!bo) bo = alloc_instr_bo(kernel, w.size() * 4);
    TORCH_CHECK(bo && shim_bo_write(bo, w.data(), w.size() * 4, 0) == 0 &&
                    shim_bo_sync_to_device(bo) == 0,
                "failed to upload a patched conv3x3w stream: ", shim_last_error());
    return bo;
  }

  // The materialize streams' plans for a forward prologue plan q: the same
  // input and grid, never narrow (128-channel rows), one dispatch per pair of
  // chunks.  Several pairs (a multi-source input mi of up to 4 chunks) write
  // side by side into one buffer (out_rs).
  static std::vector<Conv3x3wPlan> materialize_plans(const Conv3x3wPlan& q,
                                                     const ConvMultiInput* mi) {
    if (!q.prologue || q.strips != 1 || q.tap_class || q.stride2 || q.chunks > (mi ? 4 : 2)) return {};
    const int64_t pairs = ceil_div(q.chunks, 2);
    std::vector<Conv3x3wPlan> out;
    for (int64_t pr = 0; pr < pairs; ++pr) {
      Conv3x3wPlan m = q;
      m.narrow = false;
      m.epi_rs = 0;
      m.mat = true;
      m.groups = ceil_div(m.batch * (m.h + 2) * m.wp, kGroupOutRows);
      m.chunks = std::min<int64_t>(2, q.chunks - 2 * pr);
      m.out_rs = pairs > 1 ? pairs * kN : 0;
      if (mi) m.srcs = conv_srcs_spec(*mi, 2 * pr, m.chunks);
      m.key = plan_key(m);
      out.push_back(std::move(m));
    }
    return out;
  }

  // Starts the materialize dispatches of x (Conv3x3wMatRows): plans[i] with
  // its stream ms[i]; mi for a multi-source input, else x's single source.
  std::shared_ptr<Conv3x3wMatRows> materialize(const at::Tensor& x, const std::vector<Conv3x3wPlan>& plans,
                                               const std::vector<Conv3x3wStream*>& ms,
                                               const ConvMultiInput* mi) {
    std::optional<ConvPrologueInput> pro;
    if (!mi) {
      pro = conv_prologue_input(x);
      TORCH_CHECK(pro && pro->seg && pro->rows->row_stride == plans[0].in_rs,
                  "XDNA conv3x3w: materialize input changed after planning");
    }
    const auto& m0 = plans[0];
    const int64_t m_total = m0.batch * (m0.h + 2) * m0.wp;
    const int64_t out_rs = m0.out_rs ? m0.out_rs : kN;
    const size_t row_bytes = static_cast<size_t>(out_rs) * 2;
    const size_t out_off = static_cast<size_t>(m0.wp + 1) * row_bytes;
    const size_t c_bytes = static_cast<size_t>(m0.groups * kGroupOutRows) * row_bytes;
    const size_t tail = static_cast<size_t>(kConv3x3wWinRows) * row_bytes;
    auto raw = acquire_npu_out(out_off + c_bytes + tail);
    // The dW reads these rows raw: the top margin (padding pixels 0..wp) and
    // the rows after the last group must read zero, and a pooled buffer holds
    // another layout's rows there (NaN * 0 would poison the sums).
    std::memset(raw->ptr, 0, out_off);
    std::memset(static_cast<uint8_t*>(raw->ptr) + out_off + c_bytes, 0, tail);
    TORCH_CHECK(shim_bo_sync_to_device(raw->sub(0, out_off)) == 0 &&
                    shim_bo_sync_to_device(raw->sub(out_off + c_bytes, tail)) == 0,
                "failed to sync conv3x3w materialize margins: ", shim_last_error());
    constexpr size_t kProObj = static_cast<size_t>(kKStep * kN / 8 * 9);
    auto mr = std::make_shared<Conv3x3wMatRows>();
    if (pro) mr->src.push_back(pro->rows);
    if (mi) for (const auto& src : mi->srcs) mr->src.push_back(src.rows);
    for (const auto& src : mr->src) flush_for_npu_read(*src->npu, "conv3x3w materialize input");
    std::lock_guard<std::mutex> guard(mutex);
    for (size_t pr = 0; pr < plans.size(); ++pr) {
      const auto& m = plans[pr];
      auto b = acquire_packed(static_cast<size_t>(m.chunks) * kProObj);
      // Pair pr reads input chunks 2 pr, 2 pr + 1: their sources (patched in
      // the stream's order) and prologue parameters.
      std::vector<std::pair<const XdnaConvRows*, int64_t>> srcs;
      for (int64_t c = 0; c < m.chunks; ++c) {
        const int64_t chunk = 2 * static_cast<int64_t>(pr) + c;
        const XdnaLazySegment* seg = pro ? pro->seg : nullptr;
        int64_t c0 = chunk * kKStep, channels = m.cin;
        if (mi) {
          const auto [j, k] = mi->source_of(chunk);
          const auto& src = mi->srcs[j];
          seg = &mi->segments[src.seg];
          c0 = k * kKStep;
          channels = mi->segments[src.seg].source.size(1);
          if (srcs.empty() || srcs.back().first != src.rows.get()) srcs.emplace_back(src.rows.get(), k);
        }
        write_prologue_object(static_cast<uint8_t*>(b->ptr) + static_cast<size_t>(c) * kProObj,
                              seg, c0, channels, m.wp, m.h, m_total, 0);
      }
      TORCH_CHECK(shim_bo_sync_to_device(b->bo) == 0,
                  "failed to sync conv3x3w materialize parameters: ", shim_last_error());
      ShimBo* x_bo = nullptr;
      ShimBo* instr = ms[pr]->instr;
      if (mi) {
        x_bo = srcs[0].first->npu->bo;
        auto w = ms[pr]->words;
        patch_sources(w, x_bo, 0, srcs);
        instr = alloc_instr_bo(kernel, w.size() * 4);
        TORCH_CHECK(instr && shim_bo_write(instr, w.data(), w.size() * 4, 0) == 0 &&
                        shim_bo_sync_to_device(instr) == 0,
                    "failed to upload a patched conv3x3w stream: ", shim_last_error());
        mr->instr.push_back(instr);
      } else {
        const auto& src = *pro->rows;
        const size_t row0 = static_cast<size_t>(
            src.base - src.margin * m.in_rs - static_cast<const uint16_t*>(src.npu->ptr)) * 2;
        x_bo = src.npu->sub(row0, static_cast<size_t>(m.groups * kGroupOutRows + kConv3x3wWinRows) *
                                      static_cast<size_t>(m.in_rs) * 2);
      }
      // Pair pr's 128 channels at channel 128 pr of the out_rs-wide rows.
      ShimBo* c_bo = raw->sub(out_off + pr * kN * 2, c_bytes - pr * kN * 2);
      ShimBo* data[5] = {x_bo, b->bo, c_bo, c_bo, c_bo};  // Xe, S unused
      note_dispatch(kernel, "conv");
      auto* run = shim_run_kernel_start(kernel, 3, instr, mi ? ms[pr]->words.size() : ms[pr]->instr_words,
                                        data, 5);
      TORCH_CHECK(run, "conv3x3w materialize dispatch failed: ", shim_last_error());
      mr->runs.push_back(run);
      mr->b.push_back(std::move(b));
    }
    g_conv3x3w_materialize_runs.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(g_mat_inflight_mutex);
      g_mat_inflight.erase(std::remove_if(g_mat_inflight.begin(), g_mat_inflight.end(),
                                          [](const auto& w) { return w.expired(); }),
                           g_mat_inflight.end());
      g_mat_inflight.push_back(mr);
    }
    auto rows = std::make_shared<XdnaConvRows>();
    rows->base = static_cast<const uint16_t*>(raw->ptr) + out_off / 2;
    rows->npu = raw.get();
    rows->margin = m0.wp + 1;
    rows->block_stride = static_cast<int64_t>(c_bytes / 2);
    rows->row_stride = out_rs;
    rows->wp = m0.wp;
    rows->rows = m_total;
    rows->buffer = std::move(raw);
    mr->rows = std::move(rows);
    return mr;
  }

  // The stream for p if it is ready, else nullptr (and a build is queued,
  // together with the builds of its pieces so that one wait covers them all).
  Conv3x3wStream* stream(const Conv3x3wPlan& p, bool with_pieces = true) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = streams.find(p.key);
      if (it != streams.end()) return it->second.get();
    }
    if (!builder.ready(p.key, build_args(p))) {
      if (with_pieces) {
        for (const auto& [g0, q] : piece_plans(p)) builder.request(q.key, build_args(q));
      }
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex);
    return load_stream_locked(p.key);
  }

  // A built stream by key, e.g. a materialize one (conv3x3w.py --mat): nullptr
  // until built (the build is queued).
  Conv3x3wStream* stream_by_key(const std::string& key, const std::string& args) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = streams.find(key);
      if (it != streams.end()) return it->second.get();
    }
    if (!builder.ready(key, args)) return nullptr;
    std::lock_guard<std::mutex> lock(mutex);
    return load_stream_locked(key);
  }

  void load_kernel_locked() {
    if (kernel) return;
    kernel = shim_kernel_load(
        xdna_device(), xclbin_path().c_str(), nullptr, QOS_PRIORITY_NONE);
    TORCH_CHECK(kernel != nullptr, "failed to load conv3x3w xclbin: ", shim_last_error());
  }

  Conv3x3wStream* load_stream_locked(const std::string& key) {
    auto it = streams.find(key);  // another thread may have loaded it
    if (it != streams.end()) return it->second.get();
    load_kernel_locked();
    auto blob = XdnaGemmRuntime::read_file(builder.path(key).string());
    TORCH_CHECK(blob.size() % 4 == 0, "conv3x3w stream is not word aligned: ", key);
    auto s = std::make_unique<Conv3x3wStream>();
    s->instr = alloc_instr_bo(kernel, blob.size());
    TORCH_CHECK(s->instr, "failed to allocate conv3x3w stream: ", shim_last_error());
    TORCH_CHECK(
        shim_bo_write(s->instr, blob.data(), blob.size(), 0) == 0 &&
            shim_bo_sync_to_device(s->instr) == 0,
        "failed to upload conv3x3w stream: ", shim_last_error());
    s->instr_words = blob.size() / 4;
    if (key.find("_s") != std::string::npos) {
      s->words.resize(s->instr_words);
      std::memcpy(s->words.data(), blob.data(), blob.size());
    }
    auto* raw = s.get();
    streams.emplace(key, std::move(s));
    return raw;
  }

  static bool weight_cache_enabled() {
    const char* e = std::getenv("XDNA_CONV3X3W_WEIGHT_CACHE");
    return !(e && e[0] == '0');
  }

  // The weight BO for (weight, dx, nb) in s.  Sets `hit` when it already holds
  // that encoding; otherwise the caller encodes into it.  Slots used by the
  // current call (last_use >= call_start) are never taken.
  Conv3x3wWeightSlot& weight_slot(
      Conv3x3wStream& s, const at::Tensor& weight, bool dx, int64_t nb,
      size_t b_bytes, uint64_t call_start, bool& hit) {
    constexpr size_t kMaxSlots = 256;
    const bool cache = weight_cache_enabled() && !weight.is_inference();
    std::array<int64_t, 8> geom{};
    for (int i = 0; i < 4; ++i) {
      geom[i] = weight.size(i);
      geom[4 + i] = weight.stride(i);
    }
    const void* data = weight.data_ptr();
    const uint32_t version = cache
        ? static_cast<uint32_t>(weight.unsafeGetTensorImpl()->version_counter().current_version())
        : 0;
    const uint64_t epoch = cache ? write_epoch_of(weight) : 0;
    Conv3x3wWeightSlot* slot = nullptr;
    hit = false;
    if (cache) {
      for (auto& c : s.wslots) {
        if (c.valid && c.data == data && c.version == version && c.epoch == epoch && c.dx == dx &&
            c.nb == nb && c.geom == geom) {
          slot = &c;
          hit = true;
          break;
        }
      }
    }
    if (!slot) {
      for (auto& c : s.wslots) {
        if (!c.valid && c.last_use < call_start) { slot = &c; break; }
      }
    }
    if (!slot && s.wslots.size() < kMaxSlots) {
      auto* bo = shim_bo_alloc(xdna_device(), kernel, b_bytes, 2, 0);
      TORCH_CHECK(bo, "failed to allocate conv3x3w weights: ", shim_last_error());
      void* ptr = shim_bo_map(bo);
      TORCH_CHECK(ptr, "failed to map conv3x3w weights: ", shim_last_error());
      s.wslots.emplace_back();
      slot = &s.wslots.back();
      slot->bo = bo;
      slot->ptr = ptr;
    }
    if (!slot) {
      for (auto& c : s.wslots) {
        if (c.last_use < call_start && (!slot || c.last_use < slot->last_use)) slot = &c;
      }
    }
    TORCH_CHECK(slot, "conv3x3w: out of weight buffers");
    slot->last_use = ++s.use_clock;
    if (!hit) {
      slot->valid = false;
      slot->pin = at::Storage();
      if (cache) {
        slot->pin = weight.storage();
        slot->data = data;
        slot->version = version;
        slot->epoch = epoch;
        slot->geom = geom;
        slot->dx = dx;
        slot->nb = nb;
      }
    }
    return *slot;
  }

  static int64_t piece_count(int64_t groups) {
    if (const char* e = std::getenv("XDNA_CONV3X3W_PIECES")) {
      const int64_t n = std::atoll(e);
      if (n >= 1) return std::min(n, groups);
    }
    return groups >= 16 ? 4 : groups >= 6 ? 2 : 1;
  }

  // p split into pieces of consecutive groups (first group, plan); empty when
  // p runs as one.
  std::vector<std::pair<int64_t, Conv3x3wPlan>> piece_plans(const Conv3x3wPlan& p) const {
    std::vector<std::pair<int64_t, Conv3x3wPlan>> out;
    const int64_t k = piece_count(p.groups);
    if (k <= 1) return out;
    int64_t ng = ceil_div(p.groups, k);
    if (p.narrow) ng = rows_alloc_groups(ng);  // a narrow stream runs group pairs
    for (int64_t g0 = 0; g0 < p.groups; g0 += ng) {
      Conv3x3wPlan q = p;
      q.groups = std::min(ng, p.groups - g0);
      q.key = plan_key(q);
      out.emplace_back(g0, q);
    }
    return out;
  }

  // Pieces of p as (first group, groups, stream).  Falls back to one piece
  // (the full stream s) until every piece stream is built.
  std::vector<Conv3x3wPiece> piece_streams(const Conv3x3wPlan& p, Conv3x3wStream& s) {
    std::vector<Conv3x3wPiece> out;
    bool all = true;
    for (const auto& [g0, q] : piece_plans(p)) {
      auto* st = stream(q, false);  // every missing piece is queued, not just the first
      if (!st) all = false;
      else out.push_back({g0, q.groups, st});
    }
    if (!all || out.empty()) {
      out.clear();
      out.push_back({0, p.groups, &s});
    }
    return out;
  }

  // out[:, :, :, :] = conv3x3(x, weight) (+ bias).  `weight` is the forward
  // weight [cout][cin][3][3]; for_dx convolves with its flipped/transposed form.
  at::Tensor run(
      const at::Tensor& x,
      const at::Tensor& weight,
      bool for_dx,
      const std::optional<at::Tensor>& bias,
      const Conv3x3wPlan& p,
      Conv3x3wStream& s,
      const char* phase,
      std::shared_ptr<Conv3x3wPacked>* keep_input = nullptr,
      Conv3x3wEpilogue* epi = nullptr,
      const std::shared_ptr<XdnaConvRows>* direct_in = nullptr,
      const ConvMultiInput* multi = nullptr) {
    TORCH_CHECK(bool(epi) == bool(p.epi_rs) && (!epi || epi->x->row_stride == p.epi_rs),
                "XDNA conv3x3w: epilogue does not match the plan");
    g_conv3x3w_npu_runs.fetch_add(1, std::memory_order_relaxed);
    if (p.prologue) g_conv3x3w_prologue_runs.fetch_add(1, std::memory_order_relaxed);
    // Lookahead from the entry point (plan A2), for this run only.
    const LazyOutputUse use = std::exchange(g_conv_out_use, LazyOutputUse{});
    static const bool trace = [] {
      const char* e = std::getenv("XDNA_CONV3X3W_TRACE");
      return e != nullptr && e[0] != 0 && e[0] != '0';
    }();
    const auto trace_t0 = std::chrono::steady_clock::now();
    double trace_wait_ms = 0.0, trace_pack_ms = 0.0, trace_unpack_ms = 0.0, trace_sync_ms = 0.0;
    double trace_psync_ms = 0.0;  // part of pack: cache flush of the packed input
    auto now_ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    struct TraceOut {
      bool on; const char* phase; const Conv3x3wPlan& p; std::chrono::steady_clock::time_point t0; double& wait;
      double& pack; double& unpack; double& sync; double& psync;
      ~TraceOut() {
        if (!on) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "TRACE %s B%ld %ldx%ld cin%ld cout%ld groups%ld total %.3f wait %.3f pack %.3f unpack %.3f sync %.3f psync %.3f ms\n",
                     phase, long(p.batch), long(p.h), long(p.w), long(p.cin), long(p.cout), long(p.groups), ms, wait, pack, unpack, sync, psync);
      }
    } trace_out{trace, phase, p, trace_t0, trace_wait_ms, trace_pack_ms, trace_unpack_ms, trace_sync_ms, trace_psync_ms};
    // Stage 6: x read directly from its rows, no pack.  Else packed (lazy
    // values from their sources).
    std::optional<ConvPrologueInput> pro;
    if (p.prologue && !multi) pro = conv_prologue_input(x);
    TORCH_CHECK(bool(multi) == !p.srcs.empty(), "XDNA conv3x3w: multi-source input does not match the plan");
    // direct_in: rows snapshotted when a deferred dX was planned (x itself may
    // have been unpacked since).
    const auto direct = direct_in ? *direct_in
        : !p.in_rs ? nullptr : p.prologue ? (pro ? pro->rows : nullptr) : conv_direct_input(x);
    TORCH_CHECK(!p.in_rs || (direct && direct->row_stride == p.in_rs),
                "XDNA conv3x3w: direct input changed after planning");
    auto x_in = direct || multi ? ConvPackInput{} : conv_pack_input(x);
    if (p.stride2) x_in.segs = stride2_phases(x_in.segs, p.cin);
    if (trace && !direct && !multi) {
      trace_no_prologue(x, phase, int(p.prologue));
      // Where a pack comes from: per segment c=channels, u=upsample, a=affine,
      // r=read from rows (else NCHW), act code.
      std::string src;
      for (const auto& sg : x_in.segs)
        src += " [c" + std::to_string(sg.channels) + (sg.up > 1 ? " u" + std::to_string(sg.up) : "") +
            (sg.scale ? " a" : "") + (sg.rows ? " r" : "") + (sg.act ? " act" + std::to_string(sg.act) : "") + "]";
      std::fprintf(stderr, "TRACE packsrc %s B%ld %ldx%ld cin%ld lazy%d%s\n", phase, long(p.batch), long(p.h),
                   long(p.w), long(p.cin), int(bool(x_in.lazy)), src.c_str());
    }
    auto out = empty_memory_format(
        {c10::SymInt(p.batch), c10::SymInt(p.cout), c10::SymInt(p.h), c10::SymInt(p.w)},
        at::ScalarType::BFloat16, at::Layout::Strided, c10::Device(kXdnaType, 0),
        false, at::MemoryFormat::Contiguous);
    auto out_cpu = cpu_alias(out);
    // Statistics for a following BatchNorm, while the unpack has the rows in
    // cache.  Not with a bias: eager adds it to the unpacked bf16 values.
    const bool with_stats = !for_dx && lazy_pointwise_enabled() &&
        !(bias.has_value() && bias->defined()) && !(use.known && !use.bn_reader);
    std::shared_ptr<XdnaChannelStats> stats;
    if (with_stats) {
      stats = std::make_shared<XdnaChannelStats>();
      stats->sum.assign(p.cout, 0.0);
      stats->sumsq.assign(p.cout, 0.0);
      stats->count = double(p.batch) * double(p.h) * double(p.w);
    }
    const size_t b_bytes = static_cast<size_t>(p.k_blocks() * kKStep * kN / 8 * 9);
    // Prologue: B = each chunk's prologue object, then its 9 taps; one such B
    // per piece, since the objects carry the piece's first grid row.
    constexpr size_t kProObj = static_cast<size_t>(kKStep * kN / 8 * 9);
    // Epilogue: one more object (both halves' parameters) after the weights.
    const size_t b_copy = b_bytes + (p.prologue ? static_cast<size_t>(p.chunks) * kProObj : 0) +
        (epi ? kProObj : 0);
    const auto b_pieces = p.prologue || epi ? piece_plans(p) : std::vector<std::pair<int64_t, Conv3x3wPlan>>{};
    const size_t b_copies = std::max<size_t>(1, b_pieces.size());
    const int64_t n_blocks = ceil_div(p.cout, kN);
    const int64_t ow = p.out_width();  // channels per output row
    // Stage 4: the output stays in the NPU's rows (every block kept) and is
    // unpacked only if something reads it as NCHW; the next conv packs from
    // the rows.  Otherwise two block slots, so block nb is unpacked while
    // nb+1 runs.
    // With lookahead: a conv with a consumer that would unpack the rows anyway
    // unpacks now, in the pass that overlaps the NPU, not in a separate one.
    // A bias stays lazy: the output is then the per-channel shift of the rows
    // (bf16(conv) + bias, as the unpack path rounds it).
    const bool has_bias = bias.has_value() && bias->defined();
    const bool keep_rows = conv_rows_enabled() && !use.plain_reader;
    const int64_t slots = keep_rows ? n_blocks : std::min<int64_t>(n_blocks, 2);
    const size_t block_bytes = static_cast<size_t>(rows_alloc_groups(p.groups) * kGroupOutRows * ow * 2);
    // Stage 7: an output a prologue conv can read directly gets the direct
    // layout's margin (buffer row q = padded-grid input row q of the next
    // conv) and a window of slack after the last group.
    // A channel slice can expose one block of a multi-block output. The
    // prologue masks border rows, so one global prefix and tail suffice.
    const bool rows_direct = keep_rows && p.strips == 1 && conv_prologue_enabled();
    const int64_t out_margin = rows_direct ? p.wp + 1 : 0;
    const size_t out_off = static_cast<size_t>(out_margin * ow * 2);
    auto raw = acquire_npu_out(out_off + static_cast<size_t>(slots) * block_bytes +
                               (rows_direct ? static_cast<size_t>(kConv3x3wWinRows * ow * 2) : 0));
    auto slot_of = [&](int64_t nb) { return out_off + static_cast<size_t>(keep_rows ? nb : nb & 1) * block_bytes; };

    // The conv runs as pieces of consecutive pixel groups, each with its own
    // (smaller) stream over a window of the same buffers, so the host packs
    // piece i+1 and unpacks piece i-1 while the NPU computes piece i.
    auto pieces = piece_streams(p, s);
    const size_t in_group = static_cast<size_t>(p.chunks * kGroupRows * kKStep * 2);
    const size_t out_group = static_cast<size_t>(kGroupOutRows * ow * 2);
    const int64_t m_total = p.batch * p.strips * (p.h + 2) * p.wp;
    const std::array<int64_t, 5> xshape = {p.batch, p.cin, p.h, p.w, p.chunks};
    std::shared_ptr<Conv3x3wPacked> xin;
    bool xin_ready = false;  // packed by an earlier run (g_conv_share_input)
    if (!direct && g_conv_share_input && g_conv_shared_input && g_conv_shared_input->shape == xshape) {
      xin = g_conv_shared_input;
      xin_ready = true;
    } else if (!direct && !multi) {
      xin = acquire_packed(static_cast<size_t>(p.groups) * in_group);
      if (g_conv_share_input) g_conv_shared_input = xin;
    }
    xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
    if (xin && xin->shape != xshape) {
      if (xin->shape != std::array<int64_t, 5>{}) std::memset(xin->ptr, 0, xin->bytes);
      xin->shape = xshape;
    }
    // Direct input: buffer row q is padded input row q, so piece g0 reads from
    // row g0 * 2048 (windows of later groups overlap in place).
    size_t direct_row0 = 0;
    if (direct) {
      ScopedMappedCpu flush_phase("npu_conv3x3w.direct_flush");
      direct_row0 = static_cast<size_t>(
          direct->base - direct->margin * p.in_rs - static_cast<const uint16_t*>(direct->npu->ptr)) * 2;
      flush_for_npu_read(*direct->npu, "conv3x3w direct input");
      g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
    }
    if (multi) {
      ScopedMappedCpu flush_phase("npu_conv3x3w.direct_flush");
      for (const auto& src : multi->srcs) flush_for_npu_read(*src.rows->npu, "conv3x3w multi-source input");
      g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
      g_conv3x3w_multi_runs.fetch_add(1, std::memory_order_relaxed);
    }
    auto x_sub = [&](const Conv3x3wPiece& pc) {
      // Multi-source: the patched stream addresses every source from the
      // first one's BO.
      if (multi) return multi->srcs[0].rows->npu->bo;
      if (!direct) return xin->sub(pc.g0 * in_group, pc.ng * in_group);
      const size_t row_bytes = static_cast<size_t>(p.in_rs) * 2;
      return direct->npu->sub(direct_row0 + pc.g0 * kGroupOutRows * row_bytes,
                              (pc.ng * kGroupOutRows + kConv3x3wWinRows) * row_bytes);
    };
    // Epilogue buffers: x's direct rows from the piece's first row and the
    // block's channels (buffer row q = padded grid row q), and one output
    // object per core of sums per dispatch.
    size_t xe_row0 = 0;
    std::shared_ptr<Conv3x3wPacked> sums_buf;
    constexpr size_t kSumsBytes = static_cast<size_t>(kGroupOutRows * kN * 2);
    if (epi) {
      const auto& xr = *epi->x;
      TORCH_CHECK(xr.npu && xr.strips == 1 && xr.wp == p.wp && xr.rows == m_total,
                  "XDNA conv3x3w: epilogue input is not in direct rows of the output grid");
      xe_row0 = static_cast<size_t>(xr.base - xr.margin * xr.row_stride -
                                    static_cast<const uint16_t*>(xr.npu->ptr)) * 2;
      flush_for_npu_read(*xr.npu, "conv3x3w epilogue input");
      sums_buf = acquire_npu_out(static_cast<size_t>(n_blocks) * pieces.size() * kSumsBytes);
      epi->grad_sum.assign(size_t(p.cout), 0.0);
      epi->grad_dot.assign(size_t(p.cout), 0.0);
    }
    auto task_index = [&](const auto& t) {
      return static_cast<size_t>(t.nb) * pieces.size() + static_cast<size_t>(t.pc - pieces.data());
    };
    auto xe_sub = [&](const auto& t) {
      const size_t row_bytes = static_cast<size_t>(p.epi_rs) * 2;
      const size_t off = xe_row0 + t.pc->g0 * kGroupOutRows * row_bytes + static_cast<size_t>(t.nb * kN) * 2;
      return epi->x->npu->sub(off, (t.pc->ng * kGroupOutRows + kConv3x3wWinRows) * row_bytes -
                                       static_cast<size_t>(t.nb * kN) * 2);
    };
    auto s_sub = [&](const auto& t) { return sums_buf->sub(task_index(t) * kSumsBytes, kSumsBytes); };
    // Core (col, row) wrote its float sums {g[128], g*x[128]} as the first
    // 1 KB of its output object, which the drain laid out as rows: object
    // element e (< 512) is row (e % 64) / 8, channel (e / 64) * 8 + e % 8 of
    // the core's 64-row slab.
    auto add_sums = [&](const auto& t) {
      ShimBo* r = s_sub(t);
      TORCH_CHECK(shim_bo_sync_from_device(r) == 0, "failed to sync conv3x3w sums: ", shim_last_error());
      const auto* sb = static_cast<const uint16_t*>(sums_buf->ptr) + task_index(t) * kSumsBytes / 2;
      const int64_t c0 = t.nb * kN, n = std::min<int64_t>(kN, p.cout - c0);
      for (int64_t core = 0; core < 32; ++core) {
        const uint16_t* slab = sb + core * 64 * kN;
        float v[256];
        auto* vb = reinterpret_cast<uint16_t*>(v);
        for (int e = 0; e < 512; ++e) vb[e] = slab[((e % 64) / 8) * kN + (e / 64) * 8 + e % 8];
        for (int64_t c = 0; c < n; ++c) {
          epi->grad_sum[c0 + c] += v[c];
          epi->grad_dot[c0 + c] += v[128 + c];
        }
      }
    };
    auto pack_piece = [&](const Conv3x3wPiece& pc) {
      if (direct || multi || xin_ready) return;
      ScopedMappedCpu pack_phase("npu_conv3x3w.pack");
      struct Acc { double& d; double t; decltype(now_ms)& f; ~Acc() { d += f() - t; } } acc{trace_pack_ms, now_ms(), now_ms};
      xdna_conv3x3w_pack_segments_bf16(
          x_in.segs.data(), int(x_in.segs.size()),
          static_cast<uint16_t*>(xin->ptr) + pc.g0 * in_group / 2,
          int(p.batch), int(p.pack_channels()), int(p.h), int(p.w), int(p.strips), int(p.strip_out), 0,
          int(p.chunks), int(pc.g0), int(pc.ng));
      const double ts = now_ms();
      TORCH_CHECK(shim_bo_sync_to_device(xin->sub(pc.g0 * in_group, pc.ng * in_group)) == 0,
                  "failed to sync conv3x3w input: ", shim_last_error());
      trace_psync_ms += now_ms() - ts;
    };
    if (keep_input) *keep_input = xin;
    std::unique_lock<std::mutex> guard(mutex);
    const uint64_t call_start = s.use_clock + 1;
    std::optional<at::Tensor> w_cpu;
    auto prepare = [&](int64_t nb) -> Conv3x3wWeightSlot& {
      bool hit = false;
      auto& slot = weight_slot(s, weight, for_dx, nb, b_copy * b_copies, call_start, hit);
      // The prologue objects change every call (BatchNorm statistics).
      auto write_prologue = [&] {
        auto* b = static_cast<uint8_t*>(slot.ptr);
        for (size_t i = 0; i < b_copies; ++i) {
          const int64_t g0 = b_pieces.empty() ? 0 : b_pieces[i].first;
          for (int64_t c = 0; p.prologue && c < p.chunks; ++c) {
            const XdnaLazySegment* seg = multi ? nullptr : pro->seg;
            int64_t c0 = c * kKStep, channels = p.cin;
            if (multi) {  // chunk c's own source and pointwise
              const auto [j, k] = multi->source_of(c);
              seg = &multi->segments[multi->srcs[j].seg];
              c0 = k * kKStep;
              channels = seg->source.size(1);
            }
            write_prologue_object(b + i * b_copy + static_cast<size_t>(c) * 10 * kProObj, seg,
                                  c0, channels, p.wp, p.h, m_total, g0 * kGroupOutRows);
          }
          for (int hf = 0; epi && hf < 2; ++hf) {
            write_prologue_object(b + i * b_copy + b_copy - kProObj + hf * 4096, &epi->seg,
                                  nb * kN + hf * kKStep, p.cout, p.wp, p.h, m_total, g0 * kGroupOutRows);
          }
        }
      };
      if (hit) {
        ScopedMappedCpu hit_phase("npu_conv3x3w.weights_hit");
        if (p.prologue || epi) {
          write_prologue();
          TORCH_CHECK(shim_bo_sync_to_device(slot.bo) == 0,
                      "failed to sync conv3x3w weights: ", shim_last_error());
        }
        return slot;
      }
      ScopedMappedCpu wpack_phase("npu_conv3x3w.weights");
      if (!w_cpu) {
        ensure_host_current(weight);
        auto w = cpu_alias(weight);
        w_cpu = w.is_contiguous() ? w : w.contiguous();
      }
      if (p.k1) {
        // As a 3x3 weight with only the centre tap (the plan packer's layout);
        // the dX's is the transpose (a 1x1 conv of dY with W^T).
        auto w1 = w_cpu->reshape({w_cpu->size(0), w_cpu->size(1)});
        if (for_dx) w1 = w1.t();
        auto w3 = at::zeros({w1.size(0), w1.size(1), 3, 3}, w1.options());
        w3.select(3, 1).select(2, 1).copy_(w1);
        w_cpu = w3;
      }
      const auto* wp = static_cast<const uint16_t*>(w_cpu->const_data_ptr());
      if (p.tap_class) {
        std::vector<int> c0, tap;
        for (int64_t ch = 0; ch < p.chunks; ++ch) {
          for (const auto& [ty, tx] : kStride2Taps[p.tap_class - 1]) {
            c0.push_back(int(ch * kKStep));
            tap.push_back(ty * 3 + tx);
          }
        }
        xdna_conv3x3w_pack_weights_plan_bfp16(
            wp, static_cast<uint8_t*>(slot.ptr), int(p.cout), int(p.cin), int(c0.size()),
            c0.data(), tap.data(), int(nb));
      } else if (p.stride2) {
        // K in tap-class order: phase, its 64-channel chunks, its taps.
        std::vector<int> c0, tap;
        for (int ph = 0; ph < 4; ++ph) {
          const int a = kStride2Phases[ph][0], b = kStride2Phases[ph][1];
          for (int64_t ch = 0; ch < p.cin / kKStep; ++ch) {
            for (const auto& [ty, tx] : kStride2Taps[ph]) {
              c0.push_back(int(ch * kKStep));
              tap.push_back(kStride2Kernel[a][ty] * 3 + kStride2Kernel[b][tx]);
            }
          }
        }
        xdna_conv3x3w_pack_weights_plan_bfp16(
            wp, static_cast<uint8_t*>(slot.ptr), int(p.cout), int(p.cin), int(c0.size()),
            c0.data(), tap.data(), int(nb));
      } else if (for_dx) {
        xdna_conv3x3w_pack_weights_dx_bfp16(
            wp, static_cast<uint8_t*>(slot.ptr),
            int(p.cin), int(p.cout), int(p.chunks), int(nb));
      } else {
        xdna_conv3x3w_pack_weights_bfp16(
            wp, static_cast<uint8_t*>(slot.ptr),
            int(p.cout), int(p.cin), int(p.chunks), int(nb));
      }
      if (p.prologue) {
        // Packed as 9 taps per chunk; open a gap for each chunk's object
        // (last chunk first, as the moves go up), then copy for every piece.
        auto* b = static_cast<uint8_t*>(slot.ptr);
        for (int64_t c = p.chunks - 1; c >= 0; --c) {
          std::memmove(b + static_cast<size_t>(c * 10 + 1) * kProObj, b + static_cast<size_t>(c) * 9 * kProObj,
                       9 * kProObj);
        }
      }
      if (p.prologue || epi) {
        auto* b = static_cast<uint8_t*>(slot.ptr);
        for (size_t i = 1; i < b_copies; ++i) std::memcpy(b + i * b_copy, b, b_copy);
        write_prologue();
      }
      TORCH_CHECK(shim_bo_sync_to_device(slot.bo) == 0,
                  "failed to sync conv3x3w weights: ", shim_last_error());
      slot.valid = weight_cache_enabled() && static_cast<bool>(slot.pin);
      return slot;
    };

    // Dispatch order: every piece of block 0, then of block 1, ...
    struct Task {
      int64_t nb;
      const Conv3x3wPiece* pc;
      Conv3x3wWeightSlot* slot;
    };
    std::vector<Task> tasks;
    for (int64_t nb = 0; nb < n_blocks; ++nb)
      for (const auto& pc : pieces) tasks.push_back({nb, &pc, nullptr});
    auto start = [&](Task& t, Conv3x3wRun& run) {
      const auto& pc = *t.pc;
      ShimBo* b_bo = t.slot->bo;
      if (b_copies > 1) {
        // pieces is the planned split or, while its streams build, one piece.
        const size_t i = pieces.size() == 1 ? 0 : static_cast<size_t>(t.pc - pieces.data());
        auto& subs = t.slot->piece_bos;
        if (subs.size() < b_copies) subs.resize(b_copies, nullptr);
        if (!subs[i]) {
          subs[i] = shim_bo_subbuffer(t.slot->bo, b_copy, i * b_copy);
          TORCH_CHECK(subs[i], "failed to create conv3x3w weight sub-buffer: ", shim_last_error());
        }
        b_bo = subs[i];
      }
      ShimBo* c_bo = raw->sub(slot_of(t.nb) + pc.g0 * out_group, pc.ng * out_group);
      // Xe and S are unused without the epilogue (any buffer will do).
      ShimBo* data[5] = {x_sub(pc), b_bo, c_bo, epi ? xe_sub(t) : c_bo, epi ? s_sub(t) : c_bo};
      ShimBo* instr = multi ? patched_instr(*pc.stream, data[0], pc.g0, *multi) : pc.stream->instr;
      note_dispatch(kernel, "conv");
      run.r = shim_run_kernel_start(kernel, 3, instr, pc.stream->instr_words, data, 5);
      TORCH_CHECK(run.r, "conv3x3w dispatch failed: ", shim_last_error());
    };
    auto unpack = [&](const Task& t) {
      const auto& pc = *t.pc;
      ShimBo* r = raw->sub(slot_of(t.nb) + pc.g0 * out_group, pc.ng * out_group);
      {
        ScopedMappedCpu sync_phase("npu_conv3x3w.unpack_sync");
        const double t0 = now_ms();
        TORCH_CHECK(shim_bo_sync_from_device(r) == 0,
                    "failed to sync conv3x3w output: ", shim_last_error());
        trace_sync_ms += now_ms() - t0;
      }
      ScopedMappedCpu unpack_phase("npu_conv3x3w.unpack");
      struct Acc { double& d; double t; decltype(now_ms)& f; ~Acc() { d += f() - t; } } acc{trace_unpack_ms, now_ms(), now_ms};
      const int64_t p0 = pc.g0 * kGroupOutRows;
      const int64_t p1 = std::min(m_total, (pc.g0 + pc.ng) * kGroupOutRows);
      xdna_conv3x3w_unpack_output_strips_range_stats_bf16(
          static_cast<const uint16_t*>(raw->ptr) + slot_of(t.nb) / 2 + p0 * ow,
          keep_rows ? nullptr : static_cast<uint16_t*>(out_cpu.data_ptr()),
          int(p.batch), int(p.h), int(p.w), int(p.strips), int(p.strip_out),
          int(std::min<int64_t>(kN, p.cout - t.nb * kN)), int(p.cout), int(t.nb * kN),
          int(p0), int(p1), stats ? stats->sum.data() + t.nb * kN : nullptr,
          stats ? stats->sumsq.data() + t.nb * kN : nullptr, long(ow));
    };

    // The run phase is the host wait for the NPU, i.e. what the overlapped
    // CPU work did not hide.
    Conv3x3wRun cur;
    pack_piece(*tasks[0].pc);
    tasks[0].slot = &prepare(0);
    start(tasks[0], cur);
    for (size_t j = 0; j < tasks.size(); ++j) {
      if (j + 1 < tasks.size()) {
        auto& nt = tasks[j + 1];
        if (nt.nb == 0) pack_piece(*nt.pc);
        nt.slot = nt.nb == tasks[j].nb ? tasks[j].slot : &prepare(nt.nb);
      }
      {
        ScopedMappedCpu run_phase(phase);
        const auto w0 = std::chrono::steady_clock::now();
        cur.wait();
        trace_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
      }
      if (j + 1 < tasks.size()) start(tasks[j + 1], cur);
      unpack(tasks[j]);
      if (epi) add_sums(tasks[j]);
    }
    if (keep_rows) {
      auto rows = std::make_shared<XdnaConvRows>();
      rows->base = static_cast<const uint16_t*>(raw->ptr) + out_off / 2;
      if (rows_direct) {
        rows->npu = raw.get();
        rows->margin = out_margin;
      }
      rows->buffer = std::move(raw);
      rows->block_stride = static_cast<int64_t>(block_bytes / 2);
      rows->row_stride = ow;
      rows->strips = p.strips;
      rows->strip_out = p.strip_out;
      rows->wp = p.wp;
      rows->rows = m_total;
      auto value = std::make_shared<XdnaVirtualValue>();
      value->rows = std::move(rows);
      if (!has_bias) {
        set_virtual_value(out, std::move(value));
        if (stats) attach_channel_stats(out, std::move(stats));
        return out;
      }
      auto raw = xdna_empty_like_layout(out);
      set_virtual_value(raw, std::move(value));
      if (stats) attach_channel_stats(raw, std::move(stats));  // of the rows, before the bias
      ensure_host_current(*bias);
      const auto bias_f = cpu_alias(*bias).to(at::kFloat).contiguous();
      auto biased = std::make_shared<XdnaVirtualValue>();
      biased->segments.push_back(plain_segment(raw));
      auto& seg = biased->segments[0];
      seg.scale.assign(size_t(p.cout), 1.0f);
      seg.shift.assign(bias_f.data_ptr<float>(), bias_f.data_ptr<float>() + p.cout);
      set_virtual_value(out, std::move(biased));
      return out;
    }
    if (bias.has_value() && bias->defined()) {
      ensure_host_current(*bias);
      out_cpu.add_(cpu_alias(*bias).view({1, -1, 1, 1}));
    }
    mark_host_dirty(out);
    if (stats) attach_channel_stats(out, std::move(stats));
    return out;
  }

  std::optional<at::Tensor> try_forward(
      const at::Tensor& input,
      const at::Tensor& weight,
      const std::optional<at::Tensor>& bias,
      c10::SymIntArrayRef stride,
      c10::SymIntArrayRef padding,
      c10::SymIntArrayRef dilation,
      bool transposed,
      c10::SymIntArrayRef output_padding,
      const c10::SymInt& groups) {
    // Measured placement (see ConvMeasure), only from the forward entry.
    ConvMeasure* m = nullptr;
    const int saved_choice = g_conv_choice;
    struct Restore { int v; ~Restore() { g_conv_choice = v; } } restore{saved_choice};
    if (g_conv_measure_call && conv_measure_enabled() && g_conv_placement == 0) {
      if (auto k = conv_measure_key(input, weight, stride)) {
        m = conv_measure(*k);
        g_conv_choice = m->state == ConvMeasure::kDecided ? (m->npu ? 1 : 2)
            : m->state < ConvMeasure::kCpuFirst ? 1 : 2;
      }
    }
    auto p = plan(input, weight, false, stride, padding, dilation, transposed,
                  output_padding, groups);
    if (!p) {
      if (m && m->state >= ConvMeasure::kCpuFirst && m->state < ConvMeasure::kDecided) g_conv_cpu_sample = m;
      return std::nullopt;
    }
    if (bias.has_value() && bias->defined() &&
        (bias->dim() != 1 || bias->size(0) != p->cout)) {
      return std::nullopt;
    }
    const bool keep = at::GradMode::is_enabled() && weight.requires_grad() &&
        conv3x3w_dw_wants(p->batch, p->cin, p->cout, p->h, p->w);
    // Stage 7: no host pack when the core applies the input's pointwise.
    // When the NPU dW wants this conv's X, a materialize dispatch (P1) writes
    // act(BN(x)) as rows for it; without that stream (<= 128 channels, still
    // building) the forward packs once and the dW reuses the pack.  A dW
    // prologue on the core would transform each 66-row window for only 3
    // taps, in 3 core columns (measured 1.5 -> 3.2 ms).
    Conv3x3wStream* s = nullptr;
    std::vector<Conv3x3wPlan> mats;
    std::vector<Conv3x3wStream*> mss;
    std::optional<ConvMultiInput> multi;
    // The materialize streams of plan q, true when all are built.
    auto mat_ready = [&](const Conv3x3wPlan& q, const ConvMultiInput* mi) {
      mats = materialize_plans(q, mi);
      mss.clear();
      for (const auto& m : mats) mss.push_back(stream(m, false));
      return !mats.empty() && std::find(mss.begin(), mss.end(), nullptr) == mss.end();
    };
    // The direct variant (no host pack), when its streams are built.
    std::optional<Conv3x3wPlan> dp;
    Conv3x3wStream* ds = nullptr;
    // NPU rows without a pending pointwise are the dW's X as they are (its
    // plan reads them through conv_direct_input): nothing to materialize.
    bool plain_rows = false;
    if (conv_prologue_enabled()) {
      auto q = plan(input, weight, false, stride, padding, dilation, transposed, output_padding,
                    groups, true);
      if (q && q->prologue) {
        const auto pin = conv_prologue_input(input);
        plain_rows = pin && !pin->seg;
        if ((!keep || plain_rows || mat_ready(*q, nullptr)) && (ds = stream(*q))) dp = std::move(q);
      } else if (!p->stride2 && !p->tap_class && p->strips == 1) {
        // P2: a channel cat of rows tensors, read from each source
        // (conv3x3w.py --srcs).
        Conv3x3wPlan mq = *p;
        if ((multi = conv_multi_input(input, mq.wp, mq.batch * (mq.h + 2) * mq.wp)) &&
            multi->srcs.back().chunk0 + multi->srcs.back().chunks != mq.chunks) {
          multi.reset();
        }
        if (multi) {
          mq.prologue = true;
          mq.in_rs = 0;
          mq.srcs = conv_srcs_spec(*multi, 0, mq.chunks);
          mq.key = plan_key(mq);
          if ((!keep || mat_ready(mq, &*multi)) && (ds = stream(mq))) dp = std::move(mq);
        }
      }
    }
    // Direct or packed (ConvVariantMeasure); without a measured placement
    // (XDNA_CONV3X3W_FORCE, measuring off) direct.
    ConvVariantMeasure* vm = nullptr;
    const char* vkind = multi ? "multi-source" : "prologue";
    if (dp && m && m->state == ConvMeasure::kDecided) {
      if (auto k = conv_measure_key(input, weight, stride)) vm = conv_variant_measure(*k, multi ? 2 : 1);
    }
    if (dp && (!vm || vm->direct_now())) {
      if (multi) conv_multi_rows(*multi, dp->wp, dp->batch * (dp->h + 2) * dp->wp, dp->groups);
      p = std::move(dp);
      s = ds;
    } else {
      multi.reset();
      dp.reset();
    }
    if (!s) s = stream(*p);
    if (!s) return std::nullopt;  // not built yet: no NPU sample
    std::shared_ptr<Conv3x3wPacked> packed;
    const bool vm_timed = vm && vm->timed();
    if ((m && m->state < ConvMeasure::kCpuFirst) || vm_timed) wait_mat_inflight();
    const auto t0 = std::chrono::steady_clock::now();
    auto out = run(input, weight, false, bias, *p, *s, "npu_conv3x3w.fwd.run",
                   keep && !p->prologue ? &packed : nullptr, nullptr, nullptr,
                   multi ? &*multi : nullptr);
    if (packed) attach_packed(input, p->chunks, std::move(packed));
    std::shared_ptr<Conv3x3wMatRows> mr;
    if (keep && p->prologue && (multi || !plain_rows)) {
      mr = materialize(input, mats, mss, multi ? &*multi : nullptr);
      attach_mat_rows(input, mr);
    }
    if (vm && vm->state < ConvVariantMeasure::kDecided) {
      if (vm_timed) {
        if (mr) mr->wait();  // its NPU time is this variant's cost
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        double& best = p->prologue ? vm->direct_ms : vm->pack_ms;
        best = std::min(best, ms);
      }
      if (++vm->state == ConvVariantMeasure::kDecided) {
        vm->direct = vm->direct_ms <= vm->pack_ms;
        if (const char* e = std::getenv("XDNA_CONV3X3W_TRACE"); e && e[0] && e[0] != '0') {
          std::fprintf(stderr, "MEASURE input conv %ldx%ldx%ldx%ld cout %ld (%s): direct %.3f packed %.3f ms -> %s\n",
                       long(input.size(0)), long(input.size(1)), long(input.size(2)), long(input.size(3)),
                       long(weight.size(0)), vkind,
                       vm->direct_ms, vm->pack_ms, vm->direct ? "direct" : "packed");
        }
      }
    }
    if (m && m->state < ConvMeasure::kCpuFirst) {
      if (m->state >= 2) {
        m->npu_ms = std::min(m->npu_ms, std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - t0).count());
      }
      ++m->state;
    }
    return out;
  }

  // dX of a 3x3 / pad 1 conv is the same conv of dY with the kernel
  // flipped spatially and in/out channels swapped.
  at::Tensor input_grad(
      const at::Tensor& grad_output,
      const at::Tensor& weight,
      const Conv3x3wPlan& p,
      Conv3x3wStream& s,
      std::shared_ptr<Conv3x3wPacked>* keep_dy = nullptr,
      Conv3x3wEpilogue* epi = nullptr,
      const std::shared_ptr<XdnaConvRows>* direct_dy = nullptr) {
    return run(grad_output, weight, true, std::nullopt, p, s, "npu_conv3x3w.dx.run", keep_dy, epi,
               direct_dy);
  }
};

std::unique_ptr<XdnaConv3x3wRuntime>& conv3x3w_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaConv3x3wRuntime>();
  return *slot;
}


// conv3x3w_dw: weight gradient of the same convolutions on the NPU
// (xdna_train/_designs/conv3x3w_dw.py): bfp16 operands in 8-pixel blocks with
// fp32 sums.  X and dY use the forward family's packed input layout.  A
// dispatch covers 128 input x 128 output channels; streams per
// (groups, padded width, chunks, cochunks, pass) are built on demand.
//
// It is its own xclbin, and a hardware-context switch costs ~2.6 ms, so dW is
// never interleaved with the dX chain: backward returns the gradient as
// pending host work, and the first reader (normally the optimizer) runs it.
// All deferred dWs of a step then run back to back in one context.

// A deferred NPU dW: the packed X and dY (or their rows, stage 6), held until
// the gradient's first reader runs it.  No tensors: the operands are
// snapshotted when backward runs.
struct Conv3x3wDwJob {
  std::shared_ptr<Conv3x3wPacked> x_buf, d_buf;
  std::shared_ptr<XdnaConvRows> x_rows, d_rows;
  std::shared_ptr<Conv3x3wMatRows> x_mat;  // x_rows came from it: wait before reading
};

struct Conv3x3wDwPlan {
  int64_t batch = 0, cin = 0, cout = 0, h = 0, w = 0;
  int64_t strips = 1, strip_out = 0, grid_w = 0;
  int64_t groups = 0, wp = 0, chunks = 0, cochunks = 0;
  int64_t x_rs = 0, d_rs = 0;  // > 0: that operand is read directly from rows
  // Stride 2: the dW of the stride-1 conv the forward ran (X = the input's four
  // 2x2 phases, cin = 4 real_cin, h and w the output size).  Only the taps each
  // phase meets are real weights; compute() picks them out.  A pass covers one
  // real chunk in all phases, only the (phase, dy) windows they meet
  // (conv3x3w_dw --s2, kDwStride2Cols); the dx columns a phase does not meet
  // are computed and dropped.
  bool stride2 = false;
  int64_t real_cin = 0;
  std::string buf_key;
  std::vector<std::pair<std::string, std::string>> passes;  // key, build args
};

// conv3x3w_dw.S2_COLS: dW column -> (phase, kernel row on the half grid).
constexpr int kDwStride2Cols[6][2] = {{0, 1}, {1, 1}, {2, 0}, {2, 1}, {3, 0}, {3, 1}};

bool npu_adam_weight(const at::Tensor& weight);  // adam_engine: its optimizer state is on the NPU already

// Stream joining (defined with the chain executor; the dW program joins its
// passes the same way).
namespace chain_exec {
struct Target {
  ShimBo* bo;
  uint64_t off;
};
using Targets = std::map<uint32_t, std::vector<Target>>;
void patch_targets(std::vector<uint32_t>& w, const Targets& t, ShimBo* base);
void join(std::vector<uint32_t>& out, const std::vector<uint32_t>& s);
}  // namespace chain_exec

struct XdnaConv3x3wDwRuntime {
  static constexpr int64_t kKStep = 64;
  static constexpr int64_t kGroupOutRows = 2048;
  static constexpr int64_t kGroupRows = 2182;
  // Beyond 15 chunks a packed operand's fill takes one group per task
  // (conv3x3w_dw.py per_task: the shim stride limit).
  static constexpr int64_t kMaxChunks = 32;
  static constexpr int64_t kAcc = 3 * 64 * 32;
  static constexpr int64_t kCols = 6, kRows = 4;

  IronStreamBuilder builder;
  int64_t min_macs = 0;

  std::mutex mutex;
  ShimKernel* kernel = nullptr;
  std::map<std::string, std::pair<ShimBo*, size_t>> streams;  // instr, words
  ShimBo* c = nullptr;
  void* c_ptr = nullptr;

  static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

  std::optional<Conv3x3wDwPlan> plan(
      const at::Tensor& input,
      const at::Tensor& grad_output,
      const at::Tensor& weight,
      c10::SymIntArrayRef stride,
      c10::SymIntArrayRef padding,
      c10::SymIntArrayRef dilation,
      bool transposed,
      c10::SymIntArrayRef output_padding,
      const c10::SymInt& groups) const {
    if (input.scalar_type() != at::ScalarType::BFloat16 ||
        grad_output.scalar_type() != at::ScalarType::BFloat16 ||
        weight.scalar_type() != at::ScalarType::BFloat16 ||
        input.dim() != 4 || grad_output.dim() != 4 || weight.dim() != 4 ||
        weight.size(2) != 3 || weight.size(3) != 3 ||
        stride.size() != 2 || stride[0] != stride[1] || (stride[0] != 1 && stride[0] != 2) ||
        padding.size() != 2 || padding[0] != 1 || padding[1] != 1 ||
        dilation.size() != 2 || dilation[0] != 1 || dilation[1] != 1 ||
        transposed || output_padding.size() != 2 ||
        output_padding[0] != 0 || output_padding[1] != 0 || groups != 1) {
      return std::nullopt;
    }
    Conv3x3wDwPlan p;
    p.batch = input.size(0);
    p.cin = p.real_cin = input.size(1);
    p.h = input.size(2);
    p.w = input.size(3);
    p.cout = grad_output.size(1);
    p.stride2 = stride[0] == 2;
    if (p.stride2) {
      // As the stride-2 forward plan: whole chunks per phase, even sizes.
      if (p.cin % kKStep != 0 || p.h % 2 != 0 || p.w % 2 != 0) return std::nullopt;
      p.h /= 2;
      p.w /= 2;
      p.cin *= 4;
    }
    if (weight.size(0) != p.cout || weight.size(1) != p.real_cin ||
        grad_output.size(0) != p.batch || grad_output.size(2) != p.h ||
        grad_output.size(3) != p.w || p.batch < 1 || p.h < 1 ||
        p.w < 1) {
      return std::nullopt;
    }
    // No floor for a weight the optimizer engine steps: its dW on the CPU
    // would cross the host twice (the gradient into G), the floor's overlap
    // with the NPU dX chain does not pay that.
    if (p.batch * p.h * p.w * p.real_cin * p.cout * 9 < min_macs && !g_conv_dw_npu && !npu_adam_weight(weight))
      return std::nullopt;
    const auto tiles = conv3x3w_strips(p.w);
    p.strips = tiles.s; p.strip_out = tiles.so; p.grid_w = tiles.wg;
    p.wp = p.grid_w + 2;
    p.groups = ceil_div(p.batch * p.strips * (p.h + 2) * p.wp, kGroupOutRows);
    p.chunks = ceil_div(p.cin, kKStep);
    p.cochunks = ceil_div(p.cout, kKStep);
    if (p.chunks > kMaxChunks || p.cochunks > kMaxChunks || p.groups > 1024) {
      return std::nullopt;
    }
    const std::string base = "g" + std::to_string(p.groups) + "_w" + std::to_string(p.wp) +
        "_c" + std::to_string(p.chunks) + "_d" + std::to_string(p.cochunks);
    p.buf_key = base;
    // Stage 6: operands still in directly readable rows are read there (the
    // forward or dX conv read them the same way and packed nothing).
    if (auto r = p.stride2 ? nullptr : conv_direct_input(input)) {
      p.x_rs = r->row_stride;
    } else if (auto m = p.stride2 ? nullptr : mat_rows_of(input, false)) {
      p.x_rs = m->rows->row_stride;  // P1: the forward's materialized rows
    }
    if (auto r = conv_direct_input(grad_output)) p.d_rs = r->row_stride;
    const std::string direct_key = (p.x_rs ? "_xr" + std::to_string(p.x_rs) : "") +
        (p.d_rs ? "_dr" + std::to_string(p.d_rs) : "");
    const std::string direct_args = (p.x_rs ? " --x-rs " + std::to_string(p.x_rs) : "") +
        (p.d_rs ? " --d-rs " + std::to_string(p.d_rs) : "");
    // A stride-2 pass covers one real chunk (all phases), else two chunks.
    const int64_t ci_passes = p.stride2 ? p.chunks / 4 : ceil_div(p.chunks, 2);
    for (int64_t ci = 0; ci < ci_passes; ++ci) {
      for (int64_t co = 0; co < ceil_div(p.cochunks, 2); ++co) {
        p.passes.emplace_back(
            base + "_p" + std::to_string(ci) + "_q" + std::to_string(co) + direct_key +
                (p.stride2 ? "_s" : ""),
            "--groups " + std::to_string(p.groups) + " --wp " + std::to_string(p.wp) +
                " --chunks " + std::to_string(p.chunks) + " --cochunks " +
                std::to_string(p.cochunks) + " --ci-pass " + std::to_string(ci) +
                " --co-pass " + std::to_string(co) + direct_args + (p.stride2 ? " --s2 1" : ""));
      }
    }
    return p;
  }

  // True once every pass stream exists (missing ones are queued for build).
  bool ready(const Conv3x3wDwPlan& p) {
    bool all = true;
    for (const auto& [key, args] : p.passes) all &= builder.ready(key, args);
    return all;
  }

  ShimBo* alloc(size_t bytes, void** ptr) {
    auto* bo = shim_bo_alloc(xdna_device(), kernel, bytes, 2, 0);
    TORCH_CHECK(bo, "failed to allocate conv3x3w_dw buffer: ", shim_last_error());
    *ptr = shim_bo_map(bo);
    TORCH_CHECK(*ptr, "failed to map conv3x3w_dw buffer: ", shim_last_error());
    // Flush the zeros: dirty lines left in the CPU cache can be written back
    // after the NPU has written this buffer, overwriting its result.
    std::memset(*ptr, 0, bytes);
    TORCH_CHECK(shim_bo_sync_to_device(bo) == 0, "failed to sync conv3x3w_dw buffer: ",
                shim_last_error());
    return bo;
  }

  void load_kernel() {
    if (kernel) return;
    kernel = load_program_kernel(std::filesystem::path(builder.dir) / builder.xclbin);
    TORCH_CHECK(kernel != nullptr, "failed to load conv3x3w_dw xclbin: ", shim_last_error());
    c = alloc(static_cast<size_t>(kCols * kRows * kAcc * 4), &c_ptr);
  }

  // X and dY packed for the kernel, snapshots taken while backward runs: the
  // deferred dW then reads neither tensor, so later writes to them (in-place
  // ops, dY reuse) cannot change the gradient.  x_buf / d_buf are the copies
  // the forward and dX runs already packed, else null and packed here.
  void pack_operands(const at::Tensor& input, const at::Tensor& grad_output,
                     const Conv3x3wDwPlan& p, Conv3x3wDwJob& job) {
    auto& x_buf = job.x_buf;
    auto& d_buf = job.d_buf;
    // Rows read directly are immutable snapshots already (host rows are never
    // written after their kernel ran).
    if (p.x_rs) job.x_rows = conv_direct_input(input);
    if (p.x_rs && !job.x_rows && (job.x_mat = mat_rows_of(input, true))) job.x_rows = job.x_mat->rows;
    const bool x_phases = p.stride2;
    if (p.d_rs) job.d_rows = conv_direct_input(grad_output);
    TORCH_CHECK(bool(job.x_rows) == bool(p.x_rs) && bool(job.d_rows) == bool(p.d_rs),
                "XDNA conv3x3w_dw: direct operands changed after planning");
    xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
    // Tiled dY needs zero halo columns, which the dX run's packed copy (real
    // neighbours) does not have: repack it.
    if (p.strips > 1) d_buf.reset();
    auto pack = [&](std::shared_ptr<Conv3x3wPacked>& buf, const at::Tensor& t, int64_t chunks,
                    bool halo_zero, bool phases) {
      if (buf) return;
      ScopedMappedCpu pack_phase("npu_conv3x3w.dw.pack");
      // A lazy X is packed from its sources, as the forward pack does.
      auto t_in = conv_pack_input(t);
      std::vector<int64_t> sizes(t.sizes().begin(), t.sizes().end());
      if (phases) {
        t_in.segs = stride2_phases(t_in.segs, p.real_cin);
        sizes = {p.batch, p.cin, p.h, p.w};
      }
      buf = acquire_packed(static_cast<size_t>(p.groups * chunks * kGroupRows * kKStep * 2));
      pack_conv3x3w_input(*buf, t_in, sizes, chunks, halo_zero);
    };
    if (!p.x_rs) pack(x_buf, input, p.chunks, false, x_phases);
    if (!p.d_rs) pack(d_buf, grad_output, p.cochunks, true, false);
  }

  // The device buffer of an operand: packed, or rows from padded row 0
  // (flushed: the host wrote them).
  ShimBo* operand_bo(const Conv3x3wDwPlan& p, const std::shared_ptr<Conv3x3wPacked>& buf,
                     const std::shared_ptr<XdnaConvRows>& rows) {
    if (!rows) return buf->bo;
    flush_for_npu_read(*rows->npu, "conv3x3w_dw rows");
    const auto rs = rows->row_stride;
    const size_t row0 = static_cast<size_t>(
        rows->base - rows->margin * rs - static_cast<const uint16_t*>(rows->npu->ptr)) * 2;
    return rows->npu->sub(row0, static_cast<size_t>((p.groups * kGroupOutRows + kConv3x3wWinRows) * rs * 2));
  }

  // gw [cout][cin][3][3] bf16 (host memory) = dW of the conv, from the packed
  // operands of pack_operands().
  void compute(uint16_t* gw, const Conv3x3wDwPlan& p, const Conv3x3wDwJob& job) {
    {
      std::lock_guard<std::mutex> guard(mutex);
      load_kernel();
    }
    xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
    std::lock_guard<std::mutex> guard(mutex);
    if (job.x_mat) job.x_mat->wait();
    ShimBo* x_bo = operand_bo(p, job.x_buf, job.x_rows);
    ShimBo* d_bo = operand_bo(p, job.d_buf, job.d_rows);
    // Stride 2: dW' of the phase conv first, then its real taps.
    std::vector<uint16_t> phase_dw(p.stride2 ? size_t(p.cout * p.cin * 9) : 0);
    uint16_t* const gw_out = gw;
    if (p.stride2) gw = phase_dw.data();
    const int64_t co_passes = ceil_div(p.cochunks, 2);
    for (size_t i = 0; i < p.passes.size(); ++i) {
      const auto& key = p.passes[i].first;
      auto it = streams.find(key);
      if (it == streams.end()) {
        auto blob = XdnaGemmRuntime::read_file(builder.path(key).string());
        auto* instr = alloc_instr_bo(kernel, blob.size());
        TORCH_CHECK(instr && shim_bo_write(instr, blob.data(), blob.size(), 0) == 0 &&
                        shim_bo_sync_to_device(instr) == 0,
                    "failed to upload conv3x3w_dw stream: ", shim_last_error());
        it = streams.emplace(key, std::make_pair(instr, blob.size() / 4)).first;
      }
      {
        ScopedMappedCpu run_phase("npu_conv3x3w.dw.run");
        const auto t0 = std::chrono::steady_clock::now();
        ShimBo* data[3] = {x_bo, d_bo, c};
        note_dispatch(kernel, "dW");
        TORCH_CHECK(shim_run_kernel(kernel, 3, it->second.first, it->second.second, data, 3) == 0,
                    "conv3x3w_dw dispatch failed: ", shim_last_error());
        TORCH_CHECK(shim_bo_sync_from_device(c) == 0,
                    "failed to sync conv3x3w_dw output: ", shim_last_error());
        static const bool trace = [] {
          const char* e = std::getenv("XDNA_CONV3X3W_TRACE");
          return e != nullptr && e[0] != 0 && e[0] != '0';
        }();
        if (trace)
          std::fprintf(stderr, "TRACE dw %s run+sync %.3f ms\n", key.c_str(),
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      // C [6 col][4 row][3 dx][8 ci blk][4 co blk][8 ci][8 co] fp32; column =
      // 3 * local input chunk + dy, row = 32-channel slice of the 128 outputs.
      ScopedMappedCpu unpack_phase("npu_conv3x3w.dw.unpack");
      const float* cf = static_cast<const float*>(c_ptr);
      const int64_t ci_pass = static_cast<int64_t>(i) / co_passes;
      const int64_t co_pass = static_cast<int64_t>(i) % co_passes;
      for (int64_t col = 0; col < kCols; ++col) {
        // Stride 2 (--s2): column col holds phase kDwStride2Cols[col][0] of
        // real chunk ci_pass at kernel row kDwStride2Cols[col][1].
        const int64_t ci0 = p.stride2
            ? (kDwStride2Cols[col][0] * (p.chunks / 4) + ci_pass) * 64
            : (2 * ci_pass + col / 3) * 64;
        const int64_t dy = p.stride2 ? kDwStride2Cols[col][1] : col % 3;
        if (ci0 >= p.cin) continue;
        for (int64_t row = 0; row < kRows; ++row) {
          const int64_t co0 = 2 * co_pass * 64 + row * 32;
          if (co0 >= p.cout) continue;
          const float* t = cf + (col * kRows + row) * kAcc;
          for (int64_t dx = 0; dx < 3; ++dx)
            for (int64_t cib = 0; cib < 8; ++cib)
              for (int64_t cob = 0; cob < 4; ++cob)
                for (int64_t a = 0; a < 8; ++a) {
                  const int64_t ci = ci0 + cib * 8 + a;
                  if (ci >= p.cin) continue;
                  const float* src = t + (((dx * 8 + cib) * 4 + cob) * 8 + a) * 8;
                  for (int64_t e = 0; e < 8; ++e) {
                    const int64_t co = co0 + cob * 8 + e;
                    if (co >= p.cout) continue;
                    gw[((co * p.cin + ci) * 3 + dy) * 3 + dx] =
                        c10::BFloat16(src[e]).x;
                  }
                }
        }
      }
    }
    if (p.stride2) stride2_taps(gw_out, gw, p);
  }

  // The passes' _g streams (conv3x3w_dw --g-state): the dW written into the
  // G slots of a parameter's optimizer state s (adam.py's order), no
  // output sync or unpack.
  bool state_ready(const Conv3x3wDwPlan& p) {
    // Stride 2 (_s_g): whole 128-channel blocks of real input chunks.
    bool ok = p.chunks % (p.stride2 ? 8 : 2) == 0 && p.cochunks % 2 == 0;
    for (const auto& [key, args] : p.passes) ok = ok && builder.ready(key + "_g", args + " --g-state 1");
    return ok;
  }
  // The dW passes into s's G, appended to `joined` with their buffer patches
  // moved onto `base` (any-BO patching, as the chains): one submission per
  // weight (compute_state), or every weight's and the optimizer step's
  // (adam_engine::run_fused).  The caller holds the mutex, the kernel loaded.
  void append_state_passes(std::vector<uint32_t>& joined, ShimBo* base, ShimBo* s, const Conv3x3wDwPlan& p,
                           const Conv3x3wDwJob& job) {
    if (job.x_mat) job.x_mat->wait();
    ShimBo* x_bo = operand_bo(p, job.x_buf, job.x_rows);
    ShimBo* d_bo = operand_bo(p, job.d_buf, job.d_rows);
    const chain_exec::Targets t{{0, {{x_bo, 0}}}, {1, {{d_bo, 0}}}, {2, {{s, 0}}}};
    for (const auto& pass : p.passes) {
      const auto key = pass.first + "_g";
      auto it = state_words.find(key);
      if (it == state_words.end()) {
        auto blob = XdnaGemmRuntime::read_file(builder.path(key).string());
        TORCH_CHECK(blob.size() % 4 == 0 && blob.size() >= 16, "conv3x3w_dw stream is not word aligned: ", key);
        std::vector<uint32_t> w(blob.size() / 4);
        std::memcpy(w.data(), blob.data(), blob.size());
        it = state_words.emplace(key, std::move(w)).first;
      }
      auto w = it->second;
      chain_exec::patch_targets(w, t, base);
      chain_exec::join(joined, w);
    }
  }
  void compute_state(ShimBo* s, const Conv3x3wDwPlan& p, const Conv3x3wDwJob& job) {
    {
      std::lock_guard<std::mutex> guard(mutex);
      load_kernel();
    }
    std::lock_guard<std::mutex> guard(mutex);
    // Every pass in one submission: one dispatch per weight, not per pass.
    std::vector<uint32_t> joined;
    ShimBo* base = s;
    append_state_passes(joined, base, s, p, job);
    const size_t bytes = joined.size() * 4;
    if (bytes > joined_bytes) {
      if (joined_bo) shim_bo_free(joined_bo);
      joined_bo = alloc_instr_bo(kernel, bytes);
      TORCH_CHECK(joined_bo, "failed to allocate the conv3x3w_dw stream: ", shim_last_error());
      joined_bytes = bytes;
    }
    TORCH_CHECK(shim_bo_write(joined_bo, joined.data(), bytes, 0) == 0 && shim_bo_sync_to_device(joined_bo) == 0,
                "failed to upload the conv3x3w_dw stream: ", shim_last_error());
    ScopedMappedCpu run_phase("npu_conv3x3w.dw.run");
    ShimBo* data[3] = {base, base, base};
    note_dispatch(kernel, "dW");
    TORCH_CHECK(shim_run_kernel(kernel, 3, joined_bo, joined.size(), data, 3) == 0, "conv3x3w_dw dispatch failed: ",
                shim_last_error());
  }
  std::map<std::string, std::vector<uint32_t>> state_words;  // the _g streams' words (guarded by mutex)
  ShimBo* joined_bo = nullptr;  // their joined submission (guarded by mutex)
  size_t joined_bytes = 0;

  // w[co][ci][dy][dx] is the phase conv's weight at the one (phase, tap)
  // that reads kernel index (dy, dx).
  static void stride2_taps(uint16_t* gw_out, const uint16_t* gw, const Conv3x3wDwPlan& p) {
    const int64_t C = p.real_cin;
    for (int ph = 0; ph < 4; ++ph) {
      const int a = kStride2Phases[ph][0], b = kStride2Phases[ph][1];
      for (const auto& [ty, tx] : kStride2Taps[ph]) {
        const int k = kStride2Kernel[a][ty] * 3 + kStride2Kernel[b][tx];
        for (int64_t co = 0; co < p.cout; ++co)
          for (int64_t ci = 0; ci < C; ++ci)
            gw_out[(co * C + ci) * 9 + k] = gw[(co * p.cin + ph * C + ci) * 9 + ty * 3 + tx];
      }
    }
  }
};

std::unique_ptr<XdnaConv3x3wDwRuntime>& conv3x3w_dw_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaConv3x3wDwRuntime>();
  return *slot;
}

// ---- Optimizer engine (plan step 5; xdna_train/_designs/adam.py) ----
// A 3x3 conv weight [cout][cin][3][3] (cin, cout multiples of 128) keeps its
// optimizer state on the NPU: S = chunks of 1024 values [G fp32 | P | M | V
// bf16] in adam.py's order, F / D its forward / dX weight objects (written by
// the engine's pack stage).  The engine runs at the optimizer's
// _fused_adam_ / _fused_adamw_ for these parameters; the others take the
// CPU fallback.
// TODO(d2-d4): the gradient is still converted into G and P, M, V back into
// the tensors on the host each step (correct, not yet cheaper): next the dW
// writes G (conv3x3w_dw --g-state), the chains read F / D, the tensors'
// host views become lazy.
struct XdnaAdamRuntime {
  IronStreamBuilder builder;
  std::mutex mutex;
  ShimKernel* kernel = nullptr;
  std::map<std::string, std::vector<uint32_t>> words;  // per stream key
  ShimBo* joined = nullptr;  // the step's joined submission
  size_t joined_bytes = 0;
};
std::unique_ptr<XdnaAdamRuntime>& adam_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaAdamRuntime>();
  return *slot;
}
std::atomic<uint64_t> g_npu_adam_params{0};  // parameters stepped on the NPU
std::atomic<uint64_t> g_npu_adam_g_state{0};  // of them with the dW's G as it lay
std::atomic<uint64_t> g_npu_adam_host_fills{0};  // parameter / moment tensors filled from S (host reads)

namespace adam_engine {
// adam.py's constants.
constexpr int64_t kChunk = 1024, kInObj = 5 * kChunk, kOutObj = 3 * kChunk, kCores = 32, kRows = 4, kCols = 8;
constexpr int64_t kSlot = 10, kObj = 9216;

int64_t state_chunks(int64_t cin, int64_t cout) {  // adam.state_chunks
  const int64_t real = cout / 128 * cin / 64 * 72;
  return (real + 1 + kCores - 1) / kCores * kCores;
}
// adam.py P: the scalars' copies + staging.  A stride-2 layout of a kind
// (f_s2, d_s2) packs per tap.
int64_t p_elems(int64_t cin, int64_t cout, bool f_s2, bool d_s2) {
  auto cd = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
  // adam.pack_steps: per kind the cheaper of the pair and tap schemes.
  auto steps = [&](int64_t pairs, bool s2) {
    const int64_t taps = 2 * cd(3 * pairs, kCols);
    return s2 ? taps : std::min(18 * cd(cd(pairs, kRows), kCols), taps);
  };
  const int64_t per_col = std::max(steps(cout / 128 * (cin / 64), f_s2), steps(cin / 128 * (cout / 64), d_s2));
  return kRows * kInObj + kCols * per_col * kRows * kOutObj;
}
// adam.py s2_fwd_slots: the objects a stride-2 forward B uses per output
// block (per phase its chunks, each [prologue,] its class taps; mode bit 1:
// prologue objects, bit 2: a bias chunk after phase (0, 0)'s).
int64_t s2_fwd_objects(int64_t nch, int64_t mode) {
  const int64_t pro = (mode >> 1) & 1, nb = (mode >> 2) & 1;
  int64_t n = 0;
  for (int ph = 0; ph < 4; ++ph) n += (nch + (ph == 0 ? nb : 0)) * (pro + int64_t(kStride2Taps[ph].size()));
  return n;
}
// adam.py s2_dx_slots: phase ph's first object in a dX block (FromDx2's
// phase convs: per dY chunk [prologue, its class taps], d_s2 - 1 extra
// objects after phase (0, 0)'s); ph 4: the objects used.
int64_t s2_dx_base(int64_t ncho, int64_t d_s2, int ph) {
  int64_t n = 0;
  for (int p = 0; p < ph; ++p) n += ncho * (1 + int64_t(kStride2Taps[p].size())) + (p == 0 ? d_s2 - 1 : 0);
  return n;
}

struct Param {
  // The parameter's storage: the maps are keyed by its address, which a new
  // tensor can reuse once it dies (its state must not be taken over).
  c10::weak_intrusive_ptr<c10::StorageImpl> owner{c10::intrusive_ptr<c10::StorageImpl>()};
  int64_t cin = 0, cout = 0, chunks = 0, f_obs = 0, d_obs = 0;
  int64_t d_slot = kSlot;  // D's objects per dY chunk: 10 (prologue slot + taps) or 9 (taps only)
  // A stride-2 conv's layouts (adam.py --f-s2 / --d-s2; 0: the plain ones).
  int64_t f_s2 = 0, d_s2 = 0;
  std::shared_ptr<Conv3x3wPacked> s, p, f, d;
  std::string key, args;
  // The step's dW, written into G by the dW program (g_job), and the
  // gradient tensor's pending host write filling it from G (g_read).  The
  // engine takes G as it lies if the optimizer's gradient is that tensor
  // unchanged since (g_grad, g_epoch); else (gradient accumulation, a
  // host-modified gradient) it repacks G from the tensor.  The tensor is
  // known by its allocation: the lazy graph adopts a node's result into the
  // storage the caller holds, the allocation moves with it.
  std::shared_ptr<DeferredHostJob> g_job, g_read;
  // g_job's work, for the weight-update submission to run inside its stream.
  XdnaConv3x3wDwRuntime* g_rt = nullptr;
  Conv3x3wDwPlan g_plan;
  std::shared_ptr<Conv3x3wDwJob> g_dw;
  const XdnaAllocation* g_grad = nullptr;
  uint64_t g_epoch = 0;
  // F holds the weight's forward objects while the weight is what the engine
  // last wrote (its write epoch then; 0 = never stepped).  f_views: per
  // output block a buffer over F's slice, bound by the chain stages as
  // their B (they write only the prologue / bias / stats objects).
  uint64_t f_epoch = 0;
  // D: per dX (input channel) block; d_s2: per block and phase.
  std::vector<std::shared_ptr<Conv3x3wPacked>> f_views, d_views;
  // P, M, V of S are the parameter's and its moments' values while those
  // tensors are the allocations and write epochs the last step left (their
  // host bytes are then pending host writes filled from S if read).
  std::array<const XdnaAllocation*, 3> pmv_alloc{};
  std::array<uint64_t, 3> pmv_epoch{};
};

std::unordered_map<const c10::StorageImpl*, Param>& params() {
  static auto* m = new std::unordered_map<const c10::StorageImpl*, Param>();  // process lifetime
  return *m;
}

// The state of a live parameter, or null.  Drops a dead one's state (the
// address reused by another tensor).
Param* find_param(const at::Tensor& p) {
  auto& m = params();
  auto it = m.find(p.storage().unsafeGetStorageImpl());
  if (it == m.end()) return nullptr;
  if (it->second.owner.expired()) {
    m.erase(it);
    return nullptr;
  }
  return &it->second;
}

// A buffer the parameter owns (not the replay arena's: it lives across steps).
// Zeroed and flushed: dirty host lines left by the memset would later be
// written back over what the NPU writes (the dW's G).
std::shared_ptr<Conv3x3wPacked> own_buffer(size_t bytes) {
  auto b = acquire_packed_fresh(bytes);
  std::memset(b->ptr, 0, b->bytes);
  TORCH_CHECK(shim_bo_sync_to_device(b->bo) == 0, "failed to sync an adam buffer: ", shim_last_error());
  return b;
}

// State element offsets (uint16 units) of value (co, ci, t): chunk ((ob nch
// + ch) 9 + t) 8 + 2 rowc + half, inside [cib][cob][a][e].
template <class F>
void for_each_value(const Param& q, F f) {
  const int64_t nch = q.cin / 64, real = q.cout / 128 * nch * 72;
#pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < real; ++c) {
    const int64_t half = c % 2, rowc = c / 2 % 4, t = c / 8 % 9, pair = c / 72;
    const int64_t ch = pair % nch, ob = pair / nch;
    for (int64_t j = 0; j < kChunk; ++j) {
      const int64_t cib = j / 256, cob = j / 64 % 4, a = j / 8 % 8, e = j % 8;
      const int64_t co = 128 * ob + 32 * rowc + 8 * cob + e, ci = 64 * ch + 32 * half + 8 * cib + a;
      f(c * kInObj, j, (co * q.cin + ci) * 9 + t);
    }
  }
}

bool eligible(const at::Tensor& p, const at::Tensor& g, const at::Tensor& m, const at::Tensor& v) {
  auto ok = [&](const at::Tensor& t) {
    return t.defined() && t.device().type() == kXdnaType && t.scalar_type() == at::ScalarType::BFloat16 &&
           t.is_contiguous() && t.sizes() == p.sizes() && t.storage_offset() == 0;
  };
  return ok(p) && ok(g) && ok(m) && ok(v) && p.dim() == 4 && p.size(2) == 3 && p.size(3) == 3 &&
         p.size(0) % 128 == 0 && p.size(1) % 128 == 0 && !p.is_neg() && !g.is_neg();
}

// F's and D's layouts (q.f_s2, q.d_slot, q.d_s2) and the stream packing
// them.  F: per output block its objects, then 2 spare (bias, stats); D:
// per input block its objects, then 6 spare (identity taps, the epilogue
// object).  Buffers are re-made only when their size changes (a view a
// replayed stage still holds keeps its sub-buffer).
void set_layout(Param& q) {
  const int64_t f_obs = (q.f_s2 ? s2_fwd_objects(q.cin / 64, q.f_s2) : kSlot * q.cin / 64) + 2;
  const int64_t d_obs = (q.d_s2 ? s2_dx_base(q.cout / 64, q.d_s2, 4) : q.d_slot * q.cout / 64) + 6;
  if (!q.f || f_obs != q.f_obs) q.f = own_buffer(static_cast<size_t>(q.cout / 128 * f_obs * kObj));
  if (!q.d || d_obs != q.d_obs) q.d = own_buffer(static_cast<size_t>(q.cin / 128 * d_obs * kObj));
  q.f_obs = f_obs;
  q.d_obs = d_obs;
  q.f_views.clear();
  q.d_views.clear();
  const size_t pb = static_cast<size_t>(p_elems(q.cin, q.cout, q.f_s2, q.d_s2) * 2);
  if (!q.p || q.p->bytes < pb) q.p = own_buffer(pb);
  const auto n = [](int64_t v) { return std::to_string(v); };
  q.key = "n" + n(q.chunks) + "_i" + n(q.cin) + "_o" + n(q.cout) + "_f" + n(q.f_obs) + "_d" + n(q.d_obs) +
          (q.d_slot == kSlot ? "" : "_s" + n(q.d_slot)) + (q.f_s2 ? "_fs" + n(q.f_s2) : "") +
          (q.d_s2 ? "_ds" + n(q.d_s2) : "");
  q.args = "--chunks " + n(q.chunks) + " --cin " + n(q.cin) + " --cout " + n(q.cout) + " --f-obs " + n(q.f_obs) +
           " --d-obs " + n(q.d_obs) + " --d-slot " + n(q.d_slot) + " --f-s2 " + n(q.f_s2) + " --d-s2 " + n(q.d_s2);
}

Param& state_of(const at::Tensor& p) {
  if (auto* q = find_param(p)) return *q;
  auto& m = params();
  for (auto it = m.begin(); it != m.end();) it = it->second.owner.expired() ? m.erase(it) : std::next(it);
  auto& q = m[p.storage().unsafeGetStorageImpl()];
  q.owner = p.storage().getWeakStorageImpl();
  q.cout = p.size(0);
  q.cin = p.size(1);
  q.chunks = state_chunks(q.cin, q.cout);
  q.s = own_buffer(static_cast<size_t>(q.chunks * kInObj * 2));
  set_layout(q);  // plain until a chain stage reads another (note_fwd_layout, note_dx_layout)
  return q;
}

// The backward chain reads this weight's dX B with d_slot objects per dY
// chunk (d_s2 > 0: FromDx2's phase layout): D follows from the next optimizer
// step (the engine rewrites all of F and D each step; they are stale until
// then: f_epoch reset).
void note_dx_layout(const at::Tensor& weight, int64_t d_slot, int64_t d_s2 = 0) {
  auto* q = find_param(weight);
  if (!q || (q->d_slot == d_slot && q->d_s2 == d_s2)) return;
  q->d_slot = d_slot;
  q->d_s2 = d_s2;
  set_layout(*q);
  q->f_epoch = 0;
}
// The forward chain reads this weight's B in the stride-2 layout f_s2 (0:
// plain).
void note_fwd_layout(const at::Tensor& weight, int64_t f_s2) {
  auto* q = find_param(weight);
  if (!q || q->f_s2 == f_s2) return;
  q->f_s2 = f_s2;
  set_layout(*q);
  q->f_epoch = 0;
}

// The parameter's stream words once it and the program exist, else null
// (queues a missing build; until it exists the parameter takes the CPU
// fallback).
const std::vector<uint32_t>* stream(XdnaAdamRuntime& rt, const Param& q) {
  if (!rt.builder.ready(q.key, q.args)) return nullptr;
  std::lock_guard<std::mutex> lock(rt.mutex);
  if (!rt.kernel) {
    const auto xclbin = std::filesystem::path(rt.builder.dir) / rt.builder.xclbin;
    rt.kernel = load_program_kernel(xclbin);
    TORCH_CHECK(rt.kernel, "failed to load ", xclbin.string(), ": ", shim_last_error());
  }
  auto it = rt.words.find(q.key);
  if (it == rt.words.end()) {
    auto blob = XdnaGemmRuntime::read_file(rt.builder.path(q.key).string());
    TORCH_CHECK(blob.size() % 4 == 0 && blob.size() >= 16, "adam stream is not word aligned: ", q.key);
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    it = rt.words.emplace(q.key, std::move(w)).first;
  }
  return &it->second;
}

// The parameters' streams (each patched to its own S, P, F, D) as one
// submission on the Adam program.
// `joined` may already hold streams patched onto the first run's S (the
// planned dW passes): the steps follow their drains in the same submission.
void run_joined(XdnaAdamRuntime& rt, const std::vector<std::pair<Param*, const std::vector<uint32_t>*>>& runs,
                std::vector<uint32_t> joined = {}) {
  if (runs.empty()) return;
  ScopedMappedCpu run("npu_adam.run");
  std::lock_guard<std::mutex> lock(rt.mutex);
  ShimBo* base = runs[0].first->s->bo;
  for (const auto& [q, w0] : runs) {
    auto w = *w0;
    chain_exec::patch_targets(
        w, {{0, {{q->s->bo, 0}}}, {1, {{q->p->bo, 0}}}, {2, {{q->s->bo, 0}}}, {3, {{q->f->bo, 0}}}, {4, {{q->d->bo, 0}}}},
        base);
    chain_exec::join(joined, w);
  }
  const size_t bytes = joined.size() * 4;
  if (bytes > rt.joined_bytes) {
    if (rt.joined) shim_bo_free(rt.joined);
    rt.joined = alloc_instr_bo(rt.kernel, bytes);
    TORCH_CHECK(rt.joined, "failed to allocate the adam stream: ", shim_last_error());
    rt.joined_bytes = bytes;
  }
  TORCH_CHECK(shim_bo_write(rt.joined, joined.data(), bytes, 0) == 0 && shim_bo_sync_to_device(rt.joined) == 0,
              "failed to upload the adam stream: ", shim_last_error());
  ShimBo* data[5] = {base, base, base, base, base};
  note_dispatch(rt.kernel, "adam");
  TORCH_CHECK(shim_run_kernel(rt.kernel, 3, rt.joined, joined.size(), data, 5) == 0, "adam dispatch failed: ",
              shim_last_error());
  // Instruction buffers come from one limited pool the chain programs' cached
  // streams also use: keeping this one (2.9 MB for resnet18's weight update,
  // rebuilt every step anyway) made a later chain stream allocation fail
  // (CREATE_BO EAGAIN).  TODO: the partition (plan B5) counts instruction
  // memory as a resource; revisit with its measured pool size.
  shim_bo_free(rt.joined);
  rt.joined = nullptr;
  rt.joined_bytes = 0;
}

// The gradient tensor [cout][cin][3][3] bf16 from G (round to nearest even,
// as the dW program's host unpack).
void unpack_g(Param& q, uint16_t* gw) {
  ScopedMappedCpu phase("npu_adam.grad_read");
  TORCH_CHECK(shim_bo_sync_from_device(q.s->bo) == 0, "failed to sync the adam state: ", shim_last_error());
  const auto* st = static_cast<const uint16_t*>(q.s->ptr);
  for_each_value(q, [&](int64_t base, int64_t j, int64_t w) {
    float f;
    const uint32_t u = uint32_t(st[base + 2 * j]) | uint32_t(st[base + 2 * j + 1]) << 16;
    std::memcpy(&f, &u, sizeof f);
    gw[w] = c10::BFloat16(f).x;
  });
}

}  // namespace adam_engine

// Only a weight the engine has stepped (its state exists): an eligible shape
// alone says nothing about the optimizer (none, SGD, a CPU one).
std::atomic<uint64_t> g_npu_adam_f_reads{0};  // chain B buffers bound to F (no weight pack)

std::atomic<uint64_t> g_npu_adam_d_reads{0};  // backward chain B buffers bound to D

// The layout a stage reads is the weight's: forward (dx false) the stride-2
// mode s2 (0: plain), dX `slot` objects per dY chunk or FromDx2's s2.
bool npu_adam_layout(const adam_engine::Param& q, bool dx, int64_t slot, int64_t s2) {
  return dx ? q.d_s2 == s2 && (s2 || slot == q.d_slot) : q.f_s2 == s2;
}

// Block ob's B buffer over the weight's packed weights (a dX of the layout
// s2: phase ph's), or null when they are not the weight's current value or
// not in the layout the stage reads.  Forward (F): per output block, per
// input chunk the prologue slot + 9 taps (s2: adam.py s2_fwd_slots), then 2
// spare objects (bias, stats).  dX (D, `slot` objects per dY chunk; s2:
// s2_dx_slots): per input-channel block, then 6 spare objects (identity
// taps, epilogue).
std::shared_ptr<Conv3x3wPacked> npu_adam_b(const at::Tensor& weight, bool dx, int64_t ob, size_t bytes, int64_t slot,
                                           int64_t s2 = 0, int ph = 0) {
  if (!adam_runtime_slot() || !adam_engine::eligible(weight, weight, weight, weight)) return nullptr;
  auto* qp = adam_engine::find_param(weight);
  if (!qp) return nullptr;
  auto& q = *qp;
  if (!q.f_epoch || write_epoch_of(weight) != q.f_epoch || !npu_adam_layout(q, dx, slot, s2)) return nullptr;
  const auto& buf = dx ? q.d : q.f;
  const int64_t nb = dx ? q.cin / 128 : q.cout / 128, parts = dx && s2 ? 4 : 1;
  const size_t block = static_cast<size_t>(dx ? q.d_obs : q.f_obs) * adam_engine::kObj;
  const size_t at = dx && s2 ? static_cast<size_t>(adam_engine::s2_dx_base(q.cout / 64, s2, ph)) * adam_engine::kObj : 0;
  if (bytes > block - at || ob >= nb) return nullptr;
  auto& views = dx ? q.d_views : q.f_views;
  if (views.empty()) {
    for (int64_t b = 0; b < nb; ++b)
      for (int p = 0; p < parts; ++p) {
        const size_t off = parts == 1 ? 0 : static_cast<size_t>(adam_engine::s2_dx_base(q.cout / 64, s2, p)) * adam_engine::kObj;
        auto v = std::make_shared<Conv3x3wPacked>();  // a view: not pooled, the buffer outlives it
        v->bo = buf->sub(size_t(b) * block + off, block - off);
        v->ptr = static_cast<uint8_t*>(buf->ptr) + size_t(b) * block + off;
        v->bytes = block - off;
        v->host_dirty = false;
        views.push_back(std::move(v));
      }
  }
  (dx ? g_npu_adam_d_reads : g_npu_adam_f_reads).fetch_add(1, std::memory_order_relaxed);
  return views[size_t(ob * parts + ph)];
}

// True when npu_adam_b will give every block of this weight (the chain need
// not read the weight on the host: it is a pending fill from S).
bool npu_adam_current(const at::Tensor& weight, bool dx, int64_t slot, int64_t s2 = 0) {
  if (!adam_runtime_slot() || !adam_engine::eligible(weight, weight, weight, weight)) return false;
  auto* q = adam_engine::find_param(weight);
  return q && q->f_epoch && write_epoch_of(weight) == q->f_epoch && npu_adam_layout(*q, dx, slot, s2);
}

bool npu_adam_weight(const at::Tensor& weight) {
  if (!adam_runtime_slot() || g_npu_mode.load(std::memory_order_relaxed) < 2 ||
      !adam_engine::eligible(weight, weight, weight, weight))
    return false;
  return adam_engine::find_param(weight) != nullptr;
}

namespace adam_engine {
// The state a deferred dW of `weight` writes its G into, or null (the
// optimizer engine is off, the weight or plan not eligible, or the _g
// streams not built yet: queued).
Param* dw_target(const at::Tensor& weight, const Conv3x3wDwPlan& plan, XdnaConv3x3wDwRuntime& rt) {
  if (!adam_runtime_slot() || g_npu_mode.load(std::memory_order_relaxed) < 2) return nullptr;
  if (!npu_adam_weight(weight) || !rt.state_ready(plan)) return nullptr;
  auto& q = state_of(weight);
  // The last step's gradient may still be unread: fill it before G is
  // overwritten (its tensor alive: gradient accumulation, a later read).
  if (q.g_read) q.g_read->run_or_wait();
  return &q;
}

// One step of parameter i on the NPU (torch's fused Adam semantics, adam.py).

// A step of parameter q before the joined run (torch's fused Adam semantics,
// adam.py): its state in S current, its scalars in P, both flushed.
void step_prepare(Param& q, const at::Tensor& param, const at::Tensor& grad, const at::Tensor& m, const at::Tensor& v,
                  double lr, double b1, double b2, double wd, double eps, double t, bool adamw, bool g_in_state) {
  ScopedMappedCpu phase("npu_adam.prepare");
  auto host = [](const at::Tensor& x) {
    ensure_host_current(x);
    return static_cast<uint16_t*>(cpu_alias(x).data_ptr());
  };
  // P, M, V current in S (the last step's values, nobody wrote the tensors
  // since): their unread fills are dropped (new ones follow the run); else
  // packed from the host (the first step, a state_dict load, a manual edit).
  const std::array<const at::Tensor*, 3> pmv{&param, &m, &v};
  std::array<uint16_t*, 3> hp{};
  for (size_t i = 0; i < 3; ++i) {
    auto* a = allocation_from_tensor(*pmv[i]);
    if (q.pmv_alloc[i] == a && q.pmv_epoch[i] && write_epoch_of(*pmv[i]) == q.pmv_epoch[i])
      release_pending_host_write(a);
    else
      hp[i] = host(*pmv[i]);
  }
  uint16_t* gp = g_in_state ? nullptr : host(grad);
  auto* st = static_cast<uint16_t*>(q.s->ptr);
  if (gp || hp[0] || hp[1] || hp[2]) {
    ScopedMappedCpu pack("npu_adam.host_pack");
    for_each_value(q, [&](int64_t base, int64_t j, int64_t w) {
      if (gp) {
        st[base + 2 * j] = 0;  // G fp32 = the bf16 gradient, exact
        st[base + 2 * j + 1] = gp[w];
      }
      for (size_t i = 0; i < 3; ++i)
        if (hp[i]) st[base + (2 + int64_t(i)) * kChunk + j] = hp[i][w];
    });
  }
  q.g_job = nullptr;  // G consumed
  const float prm[8] = {float(-lr / (1 - std::pow(b1, t))), float(1 / std::sqrt(1 - std::pow(b2, t))), float(eps),
                        float(1 - b1), float(b2), float(1 - b2), float(adamw ? 0.0 : wd), float(adamw ? 1 - lr * wd : 1.0)};
  for (int64_t r = 0; r < kRows; ++r) std::memcpy(static_cast<uint16_t*>(q.p->ptr) + r * kInObj, prm, sizeof prm);
  // Flush the host-written P, M, V (and G when packed here); G the NPU wrote
  // has no dirty lines on the host (it is only read after an invalidate).
  {
    ScopedMappedCpu sync_in("npu_adam.sync_in");
    TORCH_CHECK(shim_bo_sync_to_device(q.s->bo) == 0 && shim_bo_sync_to_device(q.p->sub(0, kRows * kInObj * 2)) == 0,
                "failed to sync the adam state: ", shim_last_error());
  }
}

// After the joined run: the tensors' host bytes are filled from S only if
// read (S's P / M / V lines are clean on the host after the invalidate
// below, and the NPU rewrites them only at the next step, which drops
// unread fills first).
// TODO: a conv whose dX runs per op (dY from outside the chains: the
// planner's "Dx of an outside dY") packs its weight from the host, so its
// fill runs every step; the per-op runtime reading D removes it.
void step_finish(Param& q, const at::Tensor& param, const at::Tensor& m, const at::Tensor& v) {
  {
    ScopedMappedCpu sync_out("npu_adam.sync_out");
    TORCH_CHECK(shim_bo_sync_from_device(q.s->bo) == 0, "failed to sync the adam state: ", shim_last_error());
  }
  const std::array<const at::Tensor*, 3> pmv{&param, &m, &v};
  for (size_t i = 0; i < 3; ++i) {
    Param geo;
    geo.cin = q.cin;
    geo.cout = q.cout;
    auto* dst = static_cast<uint16_t*>(cpu_alias(*pmv[i]).data_ptr());
    release_pending_host_write(allocation_from_tensor(*pmv[i]));  // a finished job keeps the slot
    set_pending_host_write(*pmv[i], std::make_shared<DeferredHostJob>([geo, s = q.s, dst, i]() {
      ScopedMappedCpu fill("npu_adam.host_fill");
      const auto* st = static_cast<const uint16_t*>(s->ptr);
      for_each_value(geo, [&](int64_t base, int64_t j, int64_t w) { dst[w] = st[base + (2 + int64_t(i)) * kChunk + j]; });
      g_npu_adam_host_fills.fetch_add(1, std::memory_order_relaxed);
    }));
    q.pmv_alloc[i] = allocation_from_tensor(*pmv[i]);
    q.pmv_epoch[i] = write_epoch_of(*pmv[i]);
  }
  q.f_epoch = q.pmv_epoch[0];
  g_npu_adam_params.fetch_add(1, std::memory_order_relaxed);
}

// _fused_adam_ / _fused_adamw_ (float lr): the eligible parameters on the NPU,
// removed from the stack's lists; true when none is left for the fallback
// (the stack then holds no arguments).
bool run_fused(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  const auto& name = op.schema().name();
  const bool adamw = name == "aten::_fused_adamw_";
  if ((name != "aten::_fused_adam_" && !adamw) || !op.schema().overload_name().empty()) return false;
  auto& slot = adam_runtime_slot();
  if (!slot || g_npu_mode.load(std::memory_order_relaxed) < 2) return false;
  const size_t n_args = op.schema().arguments().size(), base = stack->size() - n_args;
  auto arg = [&](size_t i) -> c10::IValue& { return (*stack)[base + i]; };
  // self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr,
  // beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf
  if (arg(11).toBool() || arg(12).toBool() || !arg(13).isNone() || !arg(14).isNone()) return false;
  const double lr = arg(6).toDouble(), b1 = arg(7).toDouble(), b2 = arg(8).toDouble(), wd = arg(9).toDouble(),
               eps = arg(10).toDouble();
  auto ps = arg(0).toTensorVector(), gs = arg(1).toTensorVector(), ms = arg(2).toTensorVector(),
       vs = arg(3).toTensorVector(), ss = arg(5).toTensorVector();
  std::vector<bool> done(ps.size(), false);
  std::vector<std::pair<Param*, const std::vector<uint32_t>*>> npu(ps.size(), {nullptr, nullptr});
  size_t left = 0;
  for (size_t i = 0; i < ps.size(); ++i) {
    if (eligible(ps[i], gs[i], ms[i], vs[i])) {
      auto& q = state_of(ps[i]);
      if (const auto* words = stream(*slot, q)) {
        npu[i] = {&q, words};
        done[i] = true;
        continue;
      }
    }
    ++left;
  }
  // The step plan's weight-update submission: every planned dW (a weight's
  // passes into its G, from this step's conv backward) and then every NPU
  // step, joined into one dispatch on the weight_update program.  A dW
  // something else already started (a reader of its gradient) is awaited;
  // a gradient the step packs from the tensor is read here (the host
  // fallback's too: it would read them after the NPU step, a switch back).
  std::vector<bool> g_in_state(ps.size(), false);
  // The claimed dW jobs, held here: step_prepare drops q.g_job ("G consumed")
  // before the joined run does their work.
  struct Planned {
    Param* q;
    std::shared_ptr<DeferredHostJob> job;
    std::shared_ptr<Conv3x3wDwJob> dw;
  };
  std::vector<Planned> planned;
  {
    ScopedMappedCpu grads("npu_adam.gradients");
    for (size_t i = 0; i < ps.size(); ++i) {
      auto* q = npu[i].first;
      if (q && q->g_job && allocation_from_tensor(gs[i]) == q->g_grad && write_epoch_of(gs[i]) == q->g_epoch) {
        // The engine consumes the dW (as its first reader would: the async
        // dW epoch ends).
        if (!q->g_read->consumed.exchange(true) && q->g_read->ends_dw_epoch) async_dw_epoch_end();
        if (q->g_rt && q->g_dw && q->g_job->claim()) planned.push_back({q, q->g_job, std::exchange(q->g_dw, nullptr)});
        else q->g_job->run_or_wait();
        g_npu_adam_g_state.fetch_add(1, std::memory_order_relaxed);
        g_in_state[i] = true;
      } else {
        ensure_host_current(gs[i]);
      }
    }
  }
  std::vector<std::pair<Param*, const std::vector<uint32_t>*>> runs;
  std::vector<uint32_t> joined;
  std::exception_ptr failure;
  try {
    for (size_t i = 0; i < ps.size(); ++i) {
      if (!npu[i].first) continue;
      ensure_host_current(ss[i]);
      const double t = cpu_alias(ss[i]).item<double>();
      step_prepare(*npu[i].first, ps[i], gs[i], ms[i], vs[i], lr, b1, b2, wd, eps, t, adamw, g_in_state[i]);
      runs.push_back(npu[i]);
    }
    ShimBo* base = runs.empty() ? nullptr : runs[0].first->s->bo;
    for (const auto& pl : planned) {
      auto* dw = pl.q->g_rt;
      std::unique_lock<std::mutex> guard(dw->mutex);
      dw->load_kernel();
      if (dw->kernel == slot->kernel) {
        dw->append_state_passes(joined, base, pl.q->s->bo, pl.q->g_plan, *pl.dw);
      } else {  // not one program (another cache): its own dispatch first
        guard.unlock();
        dw->compute_state(pl.q->s->bo, pl.q->g_plan, *pl.dw);
      }
    }
    if (lazy_debug()) std::fprintf(stderr, "weight update: %zu dW, %zu steps, %zu bytes\n", planned.size(), runs.size(), joined.size() * 4);
    run_joined(*slot, runs, std::move(joined));
  } catch (...) {
    failure = std::current_exception();
  }
  for (auto& pl : planned) {
    *pl.dw = Conv3x3wDwJob();  // drops the packed operands
    pl.job->complete_claimed(failure);
  }
  if (failure) std::rethrow_exception(failure);
  for (size_t i = 0; i < ps.size(); ++i)
    if (npu[i].first) step_finish(*npu[i].first, ps[i], ms[i], vs[i]);
  if (left == ps.size()) return false;
  if (!left) {
    torch::jit::drop(*stack, n_args);
    return true;
  }
  for (size_t a : {0, 1, 2, 3, 5}) {
    auto all = arg(a).toTensorVector();
    std::vector<at::Tensor> rest;
    for (size_t i = 0; i < all.size(); ++i)
      if (!done[i]) rest.push_back(all[i]);
    arg(a) = c10::IValue(rest);
  }
  return false;
}
}  // namespace adam_engine


bool conv3x3w_dw_wants(int64_t batch, int64_t cin, int64_t cout, int64_t h, int64_t w) {
  auto& rt = conv3x3w_dw_runtime_slot();
  return rt && g_npu_mode.load(std::memory_order_relaxed) > 1 &&
      XdnaConv3x3wDwRuntime::ceil_div(cin, 64) <= XdnaConv3x3wDwRuntime::kMaxChunks &&
      XdnaConv3x3wDwRuntime::ceil_div(cout, 64) <= XdnaConv3x3wDwRuntime::kMaxChunks &&
      batch * h * w * cin * cout * 9 >= rt->min_macs;
}

struct XdnaFullFrameConvStream {
  std::string name;
  int64_t cin = 0;
  int64_t h = 0;
  int64_t w = 0;
  int64_t w_sched = 0;
  int64_t m_sched = 0;
  int64_t k_gemm = 0;
  int64_t n_phys = 128;
  ShimBo* instr = nullptr;
  ShimBo* a = nullptr;
  ShimBo* b = nullptr;
  ShimBo* tmp = nullptr;
  ShimBo* trace = nullptr;
  void* a_ptr = nullptr;
  void* b_ptr = nullptr;
  size_t instr_words = 0;
};

struct XdnaFullFrameConvRuntime {
  static constexpr int64_t kBatch = 4;
  static constexpr int64_t kCout = 128;
  static constexpr int64_t kCBlock = 32;

  ShimKernel* kernel = nullptr;
  std::array<XdnaFullFrameConvStream, 3> forward_streams;
  std::array<XdnaFullFrameConvStream, 3> dx_streams;
  std::mutex mutex;

  ~XdnaFullFrameConvRuntime() {
    for (auto& stream : forward_streams) {
      for (auto* bo : {stream.instr, stream.a, stream.b, stream.tmp, stream.trace}) {
        if (bo) shim_bo_free(bo);
      }
    }
    for (auto& stream : dx_streams) {
      for (auto* bo : {stream.instr, stream.a, stream.b, stream.tmp, stream.trace}) {
        if (bo) shim_bo_free(bo);
      }
    }
    if (kernel) shim_kernel_close(kernel);
  }

  static std::vector<char> read_file(const std::string& path) {
    return XdnaGemmRuntime::read_file(path);
  }

  static size_t a_elems(
      int64_t cin, int64_t h, int64_t w_sched) {
    return static_cast<size_t>(
        (h + 2) * (w_sched + 2) * (cin / kCBlock) * kBatch * kCBlock);
  }

  void open_stream(
      XdnaFullFrameConvStream& stream,
      const std::string& name,
      const std::string& path,
      int64_t cin,
      int64_t h,
      int64_t w,
      int64_t w_sched,
      int64_t m_sched,
      int64_t k_gemm,
      int64_t n_phys = kCout) {
    auto blob = read_file(path);
    TORCH_CHECK(blob.size() % 4 == 0, "full-frame Conv stream is not word aligned: ", path);
    stream.name = name;
    stream.cin = cin;
    stream.h = h;
    stream.w = w;
    stream.w_sched = w_sched;
    stream.m_sched = m_sched;
    stream.k_gemm = k_gemm;
    stream.n_phys = n_phys;

    const int gid_instr = shim_kernel_group_id(kernel, 1);
    const int gid_tmp = shim_kernel_group_id(kernel, 6);
    const int gid_trace = shim_kernel_group_id(kernel, 7);
    stream.instr = shim_bo_alloc(
        xdna_device(), kernel, blob.size(), 1, gid_instr);
    stream.a = shim_bo_alloc(
        xdna_device(), kernel, a_elems(cin, h, w_sched) * 2, 2, 0);
    stream.b = shim_bo_alloc(
        xdna_device(), kernel, static_cast<size_t>(k_gemm * n_phys * 2), 2, 0);
    stream.tmp = shim_bo_alloc(xdna_device(), kernel, 1, 2, gid_tmp);
    stream.trace = shim_bo_alloc(xdna_device(), kernel, 4, 2, gid_trace);
    TORCH_CHECK(
        stream.instr && stream.a && stream.b && stream.tmp && stream.trace,
        "failed to allocate full-frame XDNA Conv buffers: ",
        shim_last_error());
    TORCH_CHECK(
        shim_bo_write(stream.instr, blob.data(), blob.size(), 0) == 0 &&
            shim_bo_sync_to_device(stream.instr) == 0,
        "failed to initialize full-frame Conv instructions: ",
        shim_last_error());
    stream.a_ptr = shim_bo_map(stream.a);
    stream.b_ptr = shim_bo_map(stream.b);
    TORCH_CHECK(
        stream.a_ptr && stream.b_ptr,
        "failed to map full-frame XDNA Conv staging buffers: ",
        shim_last_error());
    std::memset(stream.a_ptr, 0, a_elems(cin, h, w_sched) * 2);
    std::memset(
        stream.b_ptr, 0, static_cast<size_t>(k_gemm * n_phys * 2));
    stream.instr_words = blob.size() / 4;
  }

  // Loads the program and sets the pack/unpack width (XDNA_CONV_PACK_THREADS).
  // `tile_m` is the M tile the streams were built with (artifact manifest); the
  // schedule is padded to whole tiles of tile_m / kBatch columns.
  int64_t load_kernel(
      const std::string& xclbin, const char* what, int64_t tile_m) {
    kernel = shim_kernel_load(
        xdna_device(), xclbin.c_str(), nullptr, QOS_PRIORITY_NONE);
    TORCH_CHECK(
        kernel != nullptr,
        "failed to load ", what, ": ", shim_last_error());
    int pack_threads = 12;
    if (const char* raw = std::getenv("XDNA_CONV_PACK_THREADS")) {
      const int parsed = std::atoi(raw);
      if (parsed > 0) pack_threads = parsed;
    }
    xdna_conv_set_threads(pack_threads);
    TORCH_CHECK(
        tile_m > 0 && tile_m % kBatch == 0,
        what, ": tile M must be a positive multiple of ", kBatch, ", got ", tile_m);
    return tile_m / kBatch;
  }

  // Any stream may be empty (not loaded): the fwd292/fwd584 program of the
  // strix_b4 artifact and the res146/dX program of the q4 resident artifact
  // are separate xclbins.
  void open(
      const std::string& xclbin,
      const std::string& res146,
      const std::string& fwd292,
      const std::string& fwd584,
      const std::string& dx292,
      const std::string& dx584,
      int64_t tile_m) {
    const int64_t x_per_tile = load_kernel(
        xclbin, "full-frame XDNA Conv family", tile_m);
    const auto sched_width = [x_per_tile](int64_t w) {
      return ((w + x_per_tile - 1) / x_per_tile) * x_per_tile;
    };
    const auto sched_m = [&sched_width](int64_t h, int64_t w) {
      return kBatch * h * sched_width(w);
    };

    if (!res146.empty()) {
      open_stream(
          forward_streams[0], "res146", res146,
          128, 146, 141, sched_width(141), sched_m(146, 141), 1152);
    }
    if (!fwd292.empty()) {
      open_stream(
          forward_streams[1], "fwd292", fwd292,
          256, 292, 282, sched_width(282), sched_m(292, 282), 2304);
    }
    if (!fwd584.empty()) {
      open_stream(
          forward_streams[2], "fwd584", fwd584,
          256, 584, 564, sched_width(564), sched_m(584, 564), 2304);
    }
    if (!dx292.empty()) {
      open_stream(
          dx_streams[0], "dx292", dx292,
          128, 292, 282, sched_width(282), sched_m(292, 282), 1152);
    }
    if (!dx584.empty()) {
      constexpr int64_t kDx584StripeH = 73;
      open_stream(
          dx_streams[1], "dx584s73", dx584,
          128, kDx584StripeH, 564, sched_width(564),
          sched_m(kDx584StripeH, 564), 1152);
    }
  }

  void open_conv11_only(
      const std::string& xclbin,
      const std::string& insts,
      int64_t n_phys,
      int64_t tile_m) {
    const int64_t x_per_tile = load_kernel(
        xclbin, "fast conv11 XDNA program", tile_m);
    TORCH_CHECK(
        n_phys == 128 || n_phys == 256,
        "conv11 dX physical N must be 128 or 256");
    const int64_t w_sched = ((564 + x_per_tile - 1) / x_per_tile) * x_per_tile;
    const int64_t m_sched = kBatch * 584 * w_sched;
    open_stream(
        dx_streams[2], n_phys == 256 ? "dx584c64n256" : "dx584c64", insts,
        64, 584, 564, w_sched, m_sched, 576, n_phys);
  }

  static bool common_args(
      const at::Tensor& input,
      const at::Tensor& weight,
      c10::SymIntArrayRef stride,
      c10::SymIntArrayRef padding,
      c10::SymIntArrayRef dilation,
      bool transposed,
      c10::SymIntArrayRef output_padding,
      c10::SymInt groups,
      const std::optional<at::Tensor>& bias) {
    return !(bias.has_value() && bias->defined()) &&
        input.scalar_type() == at::ScalarType::BFloat16 &&
        weight.scalar_type() == at::ScalarType::BFloat16 &&
        (input.is_contiguous() ||
         input.is_contiguous(at::MemoryFormat::ChannelsLast)) &&
        weight.is_contiguous() &&
        input.dim() == 4 && weight.dim() == 4 &&
        input.size(0) == kBatch &&
        weight.size(0) == kCout &&
        weight.size(2) == 3 && weight.size(3) == 3 &&
        stride.size() == 2 && stride[0] == 1 && stride[1] == 1 &&
        padding.size() == 2 && padding[0] == 1 && padding[1] == 1 &&
        dilation.size() == 2 && dilation[0] == 1 && dilation[1] == 1 &&
        !transposed &&
        output_padding.size() == 2 &&
        output_padding[0] == 0 && output_padding[1] == 0 &&
        groups == 1;
  }

  XdnaFullFrameConvStream* find_forward(
      const at::Tensor& input,
      const at::Tensor& weight,
      c10::SymIntArrayRef stride,
      c10::SymIntArrayRef padding,
      c10::SymIntArrayRef dilation,
      bool transposed,
      c10::SymIntArrayRef output_padding,
      c10::SymInt groups,
      const std::optional<at::Tensor>& bias) {
    if (!common_args(
            input, weight, stride, padding, dilation, transposed,
            output_padding, groups, bias)) {
      return nullptr;
    }
    for (auto& stream : forward_streams) {
      if (input.size(1) == stream.cin &&
          weight.size(1) == stream.cin &&
          input.size(2) == stream.h &&
          input.size(3) == stream.w) {
        return &stream;
      }
    }
    return nullptr;
  }

  XdnaFullFrameConvStream* find_dx(
      const at::Tensor& grad_output,
      const at::Tensor& weight,
      c10::SymIntArrayRef stride,
      c10::SymIntArrayRef padding,
      c10::SymIntArrayRef dilation,
      bool transposed,
      c10::SymIntArrayRef output_padding,
      c10::SymInt groups) {
    if (grad_output.scalar_type() != at::ScalarType::BFloat16 ||
        weight.scalar_type() != at::ScalarType::BFloat16 ||
        grad_output.dim() != 4 || weight.dim() != 4 ||
        grad_output.size(0) != kBatch ||
        grad_output.size(1) != weight.size(0) ||
        (weight.size(1) != 128 && weight.size(1) != 195 &&
         weight.size(1) != 256) ||
        weight.size(2) != 3 || weight.size(3) != 3 ||
        !weight.is_contiguous() ||
        stride.size() != 2 || stride[0] != 1 || stride[1] != 1 ||
        padding.size() != 2 || padding[0] != 1 || padding[1] != 1 ||
        dilation.size() != 2 || dilation[0] != 1 || dilation[1] != 1 ||
        transposed ||
        output_padding.size() != 2 ||
        output_padding[0] != 0 || output_padding[1] != 0 ||
        groups != 1) {
      return nullptr;
    }
    // 128->128 residual dX has exactly the same M/K/N geometry as the
    // resident res146 forward stream; only the weight packing differs. Reuse
    // that physical program instead of introducing another shape-specific
    // instruction stream.
    if (weight.size(1) == 128 &&
        grad_output.size(2) == 146 && grad_output.size(3) == 141 &&
        forward_streams[0].instr) {
      return &forward_streams[0];
    }
    for (auto& stream : dx_streams) {
      if (!stream.instr ||
          stream.cin != grad_output.size(1) ||
          grad_output.size(3) != stream.w)
        continue;
      if (grad_output.size(2) == stream.h)
        return &stream;
      if (grad_output.size(2) % stream.h == 0)
        return &stream;
    }
    return nullptr;
  }

  at::Tensor dispatch_raw(
      XdnaFullFrameConvStream& stream,
      at::ScalarType dtype) {
    auto raw = empty_memory_format(
        {c10::SymInt(stream.m_sched), c10::SymInt(stream.n_phys)},
        dtype,
        at::Layout::Strided,
        c10::Device(kXdnaType, 0),
        false,
        at::MemoryFormat::Contiguous);
    note_dispatch(kernel, "gemm");
    prepare_npu_output(raw);
    auto* out = allocation_from_tensor(raw);
    TORCH_CHECK(
        shim_run_matmul8(
            kernel, 3, stream.instr, stream.instr_words,
            stream.a, stream.b, out->bo, stream.tmp, stream.trace) == 0,
        "full-frame XDNA Conv dispatch failed: ",
        shim_last_error());
    mark_device_dirty(raw);
    return raw;
  }

  at::Tensor logical_alias(
      const at::Tensor& raw,
      const XdnaFullFrameConvStream& stream,
      int64_t channels) {
    std::vector<c10::SymInt> sizes = {
        c10::SymInt(kBatch), c10::SymInt(channels),
        c10::SymInt(stream.h), c10::SymInt(stream.w)};
    std::vector<c10::SymInt> strides = {
        c10::SymInt(stream.n_phys),
        c10::SymInt(1),
        c10::SymInt(stream.w_sched * kBatch * stream.n_phys),
        c10::SymInt(kBatch * stream.n_phys)};
    return make_alias(raw, sizes, strides, c10::SymInt(0));
  }

  at::Tensor forward(
      const at::Tensor& input,
      const at::Tensor& weight,
      XdnaFullFrameConvStream& stream) {
    ensure_host_current(input);
    ensure_host_current(weight);

    at::Tensor raw;
    {
      std::lock_guard<std::mutex> guard(mutex);
      if (input.is_contiguous(at::MemoryFormat::ChannelsLast)) {
        xdna_pack_conv3x3_halo_padded_channels_last_bf16(
            static_cast<const uint16_t*>(input.const_data_ptr()),
            static_cast<uint16_t*>(stream.a_ptr),
            static_cast<int>(kBatch),
            static_cast<int>(stream.cin),
            static_cast<int>(stream.h),
            static_cast<int>(stream.w),
            static_cast<int>(stream.w_sched));
      } else {
        xdna_pack_conv3x3_halo_padded_bf16(
            static_cast<const uint16_t*>(input.const_data_ptr()),
            static_cast<uint16_t*>(stream.a_ptr),
            static_cast<int>(kBatch),
            static_cast<int>(stream.cin),
            static_cast<int>(stream.h),
            static_cast<int>(stream.w),
            static_cast<int>(stream.w_sched));
      }
      xdna_pack_conv3x3_weight_fwd_bf16(
          static_cast<const uint16_t*>(weight.const_data_ptr()),
          static_cast<uint16_t*>(stream.b_ptr),
          static_cast<int>(kCout),
          static_cast<int>(stream.cin));
      TORCH_CHECK(
          shim_bo_sync_to_device(stream.a) == 0 &&
              shim_bo_sync_to_device(stream.b) == 0,
          "failed to sync full-frame Conv operands: ",
          shim_last_error());
      raw = dispatch_raw(stream, at::ScalarType::BFloat16);
    }

    // The array naturally produces [Y,X_sched,B,C]. PyTorch BatchNorm is
    // extremely slow on that logical-stride view, especially backward. Pay one
    // explicit compact reorder here and keep the region in channels-last
    // storage thereafter.
    ensure_host_current(raw);
    auto out = empty_memory_format(
        {
            c10::SymInt(kBatch),
            c10::SymInt(kCout),
            c10::SymInt(stream.h),
            c10::SymInt(stream.w),
        },
        at::ScalarType::BFloat16,
        at::Layout::Strided,
        c10::Device(kXdnaType, 0),
        false,
        at::MemoryFormat::ChannelsLast);
    xdna_yxbc_to_channels_last_bf16(
        static_cast<const uint16_t*>(raw.const_data_ptr()),
        static_cast<uint16_t*>(out.mutable_data_ptr()),
        static_cast<int>(kBatch),
        static_cast<int>(kCout),
        static_cast<int>(stream.h),
        static_cast<int>(stream.w),
        static_cast<int>(stream.w_sched));
    mark_host_dirty(out);
    return out;
  }

  at::Tensor input_grad(
      const at::Tensor& grad_output,
      const at::Tensor& weight,
      XdnaFullFrameConvStream& stream) {
    ensure_host_current(grad_output);
    ensure_host_current(weight);
    auto weight_cpu = cpu_alias(weight);
    TORCH_CHECK(
        weight_cpu.is_contiguous(),
        "full-frame decoder dX weight must be contiguous");

    const int64_t full_h = grad_output.size(2);
    const int64_t full_w = grad_output.size(3);
    TORCH_CHECK(
        full_w == stream.w && full_h % stream.h == 0,
        "full-frame dX stripe does not tile logical gradient: full=",
        full_h, "x", full_w, " stripe=", stream.h, "x", stream.w);

    const int64_t cin = weight.size(1);
    const int64_t grad_c = weight.size(0);
    TORCH_CHECK(
        stream.cin == grad_c,
        "full-frame dX stream input channels mismatch: stream=",
        stream.cin, " grad=", grad_c);
    const int nslices =
        static_cast<int>((cin + stream.n_phys - 1) / stream.n_phys);

    auto out = empty_memory_format(
        {c10::SymInt(kBatch), c10::SymInt(cin),
         c10::SymInt(full_h), c10::SymInt(full_w)},
        at::ScalarType::BFloat16,
        at::Layout::Strided,
        c10::Device(kXdnaType, 0),
        false,
        at::MemoryFormat::ChannelsLast);

    at::Tensor go_cl;
    const uint16_t* go_ptr = nullptr;
    if (grad_output.is_contiguous(at::MemoryFormat::ChannelsLast)) {
      go_ptr = static_cast<const uint16_t*>(grad_output.const_data_ptr());
    } else {
      auto go_cpu = cpu_alias(grad_output);
      go_cl = go_cpu.contiguous(at::MemoryFormat::ChannelsLast);
      go_ptr = static_cast<const uint16_t*>(go_cl.const_data_ptr());
    }

    std::lock_guard<std::mutex> guard(mutex);
    for (int64_t y0 = 0; y0 < full_h; y0 += stream.h) {
      xdna_pack_conv3x3_halo_padded_channels_last_stripe_bf16(
          go_ptr,
          static_cast<uint16_t*>(stream.a_ptr),
          static_cast<int>(kBatch),
          static_cast<int>(stream.cin),
          static_cast<int>(full_h),
          static_cast<int>(full_w),
          static_cast<int>(y0),
          static_cast<int>(stream.h),
          static_cast<int>(stream.w_sched));
      TORCH_CHECK(
          shim_bo_sync_to_device(stream.a) == 0,
          "failed to sync full-frame decoder dX stripe: ",
          shim_last_error());

      for (int slice = 0; slice < nslices; ++slice) {
        const int start_channel = slice * static_cast<int>(stream.n_phys);
        const int copy_channels = static_cast<int>(
            std::min<int64_t>(stream.n_phys, cin - start_channel));
        if (copy_channels == stream.n_phys) {
          xdna_pack_conv3x3_weight_dx_slice_bf16(
              static_cast<const uint16_t*>(weight_cpu.const_data_ptr()),
              static_cast<uint16_t*>(stream.b_ptr),
              static_cast<int>(grad_c),
              static_cast<int>(cin),
              start_channel,
              static_cast<int>(stream.n_phys));
        } else {
          xdna_pack_conv3x3_weight_dx_slice_padded_bf16(
              static_cast<const uint16_t*>(weight_cpu.const_data_ptr()),
              static_cast<uint16_t*>(stream.b_ptr),
              static_cast<int>(grad_c),
              static_cast<int>(cin),
              start_channel,
              copy_channels,
              static_cast<int>(stream.n_phys));
        }
        TORCH_CHECK(
            shim_bo_sync_to_device(stream.b) == 0,
            "failed to sync full-frame decoder dX weight slice: ",
            shim_last_error());

        auto raw = dispatch_raw(stream, at::ScalarType::BFloat16);
        ensure_host_current(raw);
        if (copy_channels == stream.n_phys) {
          xdna_yxbc_slice_stripe_to_channels_last_bf16(
              static_cast<const uint16_t*>(raw.const_data_ptr()),
              static_cast<uint16_t*>(out.mutable_data_ptr()),
              static_cast<int>(kBatch),
              static_cast<int>(cin),
              static_cast<int>(stream.n_phys),
              start_channel,
              static_cast<int>(full_h),
              static_cast<int>(y0),
              static_cast<int>(stream.h),
              static_cast<int>(full_w),
              static_cast<int>(stream.w_sched));
        } else {
          xdna_yxbc_slice_stripe_to_channels_last_partial_bf16(
              static_cast<const uint16_t*>(raw.const_data_ptr()),
              static_cast<uint16_t*>(out.mutable_data_ptr()),
              static_cast<int>(kBatch),
              static_cast<int>(cin),
              static_cast<int>(stream.n_phys),
              copy_channels,
              start_channel,
              static_cast<int>(full_h),
              static_cast<int>(y0),
              static_cast<int>(stream.h),
              static_cast<int>(full_w),
              static_cast<int>(stream.w_sched));
        }
      }
    }
    mark_host_dirty(out);
    return out;
  }

};

std::unique_ptr<XdnaFullFrameConvRuntime>& fullframe_conv_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaFullFrameConvRuntime>();
  return *slot;
}

std::unique_ptr<XdnaFullFrameConvRuntime>& fast_dx584_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaFullFrameConvRuntime>();
  return *slot;
}

std::unique_ptr<XdnaFullFrameConvRuntime>& fast_conv11_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaFullFrameConvRuntime>();
  return *slot;
}


at::Tensor xdna_from_cpu(const at::Tensor& cpu);
at::Tensor adopt_or_copy(const at::Tensor& cpu);

at::Tensor xdna_empty_like_shape(
    c10::SymIntArrayRef sizes,
    at::ScalarType dtype) {
  return empty_memory_format(
      sizes,
      dtype,
      at::Layout::Strided,
      c10::Device(kXdnaType, 0),
      false,
      at::MemoryFormat::Contiguous);
}

at::Tensor xdna_empty_like_layout(const at::Tensor& reference) {
  const auto format =
      reference.dim() == 4 &&
          reference.is_contiguous(at::MemoryFormat::ChannelsLast)
      ? at::MemoryFormat::ChannelsLast
      : at::MemoryFormat::Contiguous;
  return empty_memory_format(
      reference.sym_sizes(),
      reference.scalar_type(),
      at::Layout::Strided,
      c10::Device(kXdnaType, 0),
      false,
      format);
}


// Contiguous 4-D bf16: the tensors lazy values are made of and made for.
bool lazy_layout_ok(const at::Tensor& t) {
  return t.scalar_type() == at::ScalarType::BFloat16 && t.dim() == 4 && t.is_contiguous() &&
      t.numel() > 0;
}

// A tensor that is, or is a per-channel pointwise of, a tensor kept in conv
// rows (stage 4): the rows kernels read it there.  seg (null: the rows
// themselves) carries the pointwise; keep holds both alive.
struct RowsOperand {
  std::shared_ptr<XdnaConvRows> rows;
  const XdnaLazySegment* seg = nullptr;
  std::shared_ptr<XdnaVirtualValue> keep;
};

// A channel slice t = x[:, c0:c0+n] of a tensor x kept in rows (the cat
// backward's narrow), as rows of its own: the same buffer from channel c0.
// In NPU blocks only when the slice stays within one block or starts at one;
// in NHWC rows (block_stride 128) any slice.
std::shared_ptr<XdnaConvRows> sliced_rows(const at::Tensor& t, const XdnaVirtualValue& value) {
  if (!value.rows || t.dim() != 4 || value.sizes.size() != 4 ||
      t.strides() != c10::IntArrayRef(value.strides) || t.size(0) != value.sizes[0] ||
      t.size(2) != value.sizes[2] || t.size(3) != value.sizes[3]) {
    return nullptr;
  }
  const int64_t plane = t.size(2) * t.size(3);
  const int64_t delta = t.storage_offset() - value.storage_offset;
  if (delta < 0 || delta % plane != 0) return nullptr;
  const int64_t c0 = delta / plane, n = t.size(1);
  if (c0 + n > value.sizes[1] ||
      (value.rows->block_stride != 128 && c0 % 128 != 0 && c0 % 128 + n > 128)) {
    return nullptr;
  }
  auto rows = std::make_shared<XdnaConvRows>(*value.rows);
  rows->base += (c0 / 128) * rows->block_stride + c0 % 128;
  return rows;
}

std::optional<RowsOperand> composite_piece_operand(const at::Tensor& t,
                                                   const std::shared_ptr<XdnaVirtualValue>& value);

std::optional<RowsOperand> rows_operand(const at::Tensor& t, bool allow_slice = true) {
  if (t.scalar_type() != at::ScalarType::BFloat16 || t.dim() != 4 || t.numel() == 0) {
    return std::nullopt;
  }
  if (allow_slice) {
    auto value = virtual_value_of(t);
    if (value && value->composite != XdnaVirtualValue::Composite::None) return composite_piece_operand(t, value);
    if (value && value->rows) {
      if (auto rows = sliced_rows(t, *value)) return RowsOperand{std::move(rows), nullptr, value};
    }
  }
  if (!t.is_contiguous()) return std::nullopt;
  auto value = consumable_value_of(t);
  if (!value) return std::nullopt;
  if (value->rows) return RowsOperand{value->rows, nullptr, value};
  const auto* seg = single_segment(value.get());
  if (!seg || seg->source.sizes() != t.sizes()) return std::nullopt;
  auto rows = rows_of(seg->source);
  if (!rows) return std::nullopt;
  return RowsOperand{std::move(rows), seg, value};
}

std::shared_ptr<XdnaConvRows> conv_direct_input(const at::Tensor& x) {
  if (!conv_direct_input_enabled() || !conv_rows_enabled()) return nullptr;
  auto op = rows_operand(x);
  if (!op || op->seg || !op->rows->npu || op->rows->block_stride != 128) return nullptr;
  const auto& r = *op->rows;
  // Whole 64-channel chunks only: a chunk's bfp16 blocks would mix in the
  // channels after a partial one.  The DMA needs 4-byte aligned rows, and the
  // dW pattern a group stride of 2048 rows below 2^20 words.
  const auto row0 = r.base - r.margin * r.row_stride - static_cast<const uint16_t*>(r.npu->ptr);
  if (x.size(1) % 64 != 0 || r.row_stride % 2 != 0 || r.row_stride >= 1024 || row0 % 2 != 0) {
    return nullptr;
  }
  return op->rows;
}

void trace_no_prologue(const at::Tensor& x, const char* phase, int plan_prologue) {
  auto op = rows_operand(x);
  if (!op) return;
  const auto& r = *op->rows;
  std::fprintf(stderr, "TRACE nopro %s cin%ld npu%d strips%ld row_stride%ld seg%d up%d act%d plan_pro%d\n", phase,
               long(x.size(1)), int(r.npu != nullptr), long(r.strips), long(r.row_stride), int(op->seg != nullptr),
               op->seg ? int(op->seg->up) : 0, op->seg ? int(op->seg->act) : -1, plan_prologue);
}

std::optional<ConvPrologueInput> conv_prologue_input(const at::Tensor& x) {
  if (!conv_prologue_enabled() || !conv_rows_enabled()) return std::nullopt;
  auto op = rows_operand(x);
  if (!op || !op->rows->npu || op->rows->strips != 1) return std::nullopt;
  // The core computes max(y, slope * y): LeakyReLU for slope <= 1, ReLU (0),
  // identity (1).  No upsample.
  if (op->seg && (op->seg->up != 1 || (op->seg->act == XdnaAct::Leaky && op->seg->slope > 1.f))) {
    return std::nullopt;
  }
  const auto& r = *op->rows;
  // Every input channel in one row (an NPU-written output: one 128-channel
  // block), whole 64-channel chunks, and the DMA rules of conv_direct_input.
  const auto row0 = r.base - r.margin * r.row_stride - static_cast<const uint16_t*>(r.npu->ptr);
  if (x.size(1) % 64 != 0 || x.size(1) > r.row_stride || r.row_stride % 2 != 0 ||
      r.row_stride >= 1024 || row0 % 2 != 0) {
    return std::nullopt;
  }
  return ConvPrologueInput{op->rows, op->seg, op->keep};
}

// Direct rows (whole 64-channel chunks, buffer row q = padded grid row q,
// padding zero) of a plain NCHW tensor, read as is.  The buffer keeps its
// zeros between calls of the same shape: only real pixels are rewritten.
// rs: the row stride (0: whole 64-channel chunks; chains pass Grid::pad).
std::shared_ptr<XdnaConvRows> host_rows(const at::Tensor& t, int64_t wp, int64_t m_total,
                                        int64_t groups, int64_t rs = 0) {
  ScopedMappedCpu phase("npu_conv3x3w.src_rows");
  const int64_t B = t.size(0), C = t.size(1), H = t.size(2), W = t.size(3);
  const int64_t kRs = rs ? rs : (C + 63) / 64 * 64;
  const size_t bytes = static_cast<size_t>(groups * 2048 + conv_win_span(wp)) * kRs * 2;
  auto buf = acquire_packed(bytes);
  const std::array<int64_t, 5> tag = {B, C, H, W, -kRs};  // never a pack shape (chunks > 0)
  if (buf->shape != tag) {
    std::memset(buf->ptr, 0, buf->bytes);
    buf->shape = tag;
  }
  // A segment source is never lazy and is contiguous NCHW: only read it.
  // (ensure_host_current, also inside cpu_alias, would first compute every
  // lazy value reading this storage on the host, lab04's act(BN(x0)) of this
  // very cat: 15 ms.)
  sync_host(allocation_from_tensor(t));
  const auto src = cpu_alias_unchecked(t);
  TORCH_CHECK(src.is_contiguous(), "XDNA conv3x3w: a segment source must be contiguous");
  const auto* sp = static_cast<const uint16_t*>(src.const_data_ptr());
  auto* d = static_cast<uint16_t*>(buf->ptr);
  TORCH_CHECK(wp == W + 2, "XDNA conv3x3w: host rows need an untiled grid");
  xdna_nchw_to_rows_bf16(sp, d, int(B), int(C), int(H), int(W), int(kRs));
  buf->host_dirty = true;
  auto rows = std::make_shared<XdnaConvRows>();
  rows->margin = wp + 1;
  rows->base = d + rows->margin * kRs;
  rows->npu = buf.get();
  rows->row_stride = kRs;
  rows->block_stride = m_total * kRs;
  rows->wp = wp;
  rows->rows = m_total;
  rows->buffer = std::move(buf);
  return rows;
}

std::optional<ConvMultiInput> conv_multi_input(const at::Tensor& x, int64_t wp, int64_t m_total) {
  if (!conv_prologue_enabled() || !conv_rows_enabled()) return std::nullopt;
  // Checks before consumable_value_of: it syncs the sources to the host.
  auto value = virtual_value_of(x);
  if (!value || value->rows || value->segments.size() < 2 || value->segments.size() > 4) return std::nullopt;
  ConvMultiInput in;
  in.segments = value->segments;
  int64_t chunk = 0;
  for (int i = 0; i < int(in.segments.size()); ++i) {
    const auto& seg = in.segments[i];
    const int64_t c = seg.source.size(1);
    // The core computes max(y, slope * y), no upsample or pixel shift.
    if (seg.up != 1 || seg.dy || seg.dx || (seg.act == XdnaAct::Leaky && seg.slope > 1.f)) return std::nullopt;
    ConvMultiSource src;
    src.seg = i;
    src.chunk0 = chunk;
    src.chunks = (c + 63) / 64;
    if (auto r = rows_of(seg.source)) {
      // Whole chunks of one NPU-readable rows block on this grid, with the
      // DMA rules of conv_direct_input.
      const auto row0 = r->npu ? r->base - r->margin * r->row_stride - static_cast<const uint16_t*>(r->npu->ptr) : 1;
      if (c % 64 || !r->npu || r->strips != 1 || r->wp != wp || r->rows != m_total || c > r->row_stride ||
          r->row_stride % 2 || r->row_stride >= 1024 || row0 % 2) {
        return std::nullopt;
      }
      src.rs = r->row_stride;
      src.rows = std::move(r);
    } else {
      // A partial chunk only last: the core reads whole chunks in order.
      if (c % 64 && i + 1 != int(in.segments.size())) return std::nullopt;
      src.rs = src.chunks * 64;
    }
    chunk += src.chunks;
    in.srcs.push_back(std::move(src));
  }
  if (!(in.value = consumable_value_of(x))) return std::nullopt;
  return in;
}

void conv_multi_rows(ConvMultiInput& mi, int64_t wp, int64_t m_total, int64_t groups) {
  for (auto& src : mi.srcs)
    if (!src.rows) src.rows = host_rows(mi.segments[src.seg].source, wp, m_total, groups);
}

std::string conv_srcs_spec(const ConvMultiInput& mi, int64_t c0, int64_t n) {
  std::string spec;
  int prev = -1;
  int64_t count = 0;
  auto flush = [&] {
    if (prev < 0) return;
    spec += (spec.empty() ? "" : ",") + std::to_string(count) + ":" +
        std::to_string(mi.srcs[prev].rs);
  };
  for (int64_t c = c0; c < c0 + n; ++c) {
    const int j = mi.source_of(c).first;
    if (j != prev) {
      flush();
      prev = j;
      count = 0;
    }
    ++count;
  }
  flush();
  return spec;
}

// One 64-channel chunk's prologue parameters as the B object the conv3x3w
// core reads (conv3x3w_host.prologue_object is the spec): bf16 scale and fp32
// shift per 8-channel block, each block's 8 values repeated for 8 rows (one
// 64-lane vector; the core has no scalar float unit), then int32 {wp,
// (H+2)*wp, m_total, slope as bf16 bits << 16, 1, row0}.  Channels past
// `channels` get 0, 0 and stay 0.
void write_prologue_object(uint8_t* o, const XdnaLazySegment* seg, int64_t c0, int64_t channels,
                           int64_t wp, int64_t h, int64_t m_total, int64_t row0) {
  auto* sc = reinterpret_cast<uint16_t*>(o);
  auto* sh = reinterpret_cast<float*>(o + 1024);
  for (int j = 0; j < 64; ++j) {
    const int64_t c = c0 + j;
    float a = 0.f, b = 0.f;
    if (c < channels) {
      a = seg && !seg->scale.empty() ? seg->scale[c] : 1.f;
      b = seg && !seg->shift.empty() ? seg->shift[c] : 0.f;
    }
    const uint16_t abits = c10::BFloat16(a).x;
    for (int r = 0; r < 8; ++r) {
      sc[(j / 8) * 64 + r * 8 + j % 8] = abits;
      sh[(j / 8) * 64 + r * 8 + j % 8] = b;
    }
  }
  const XdnaAct act = seg ? seg->act : XdnaAct::None;
  const float slope = act == XdnaAct::Leaky ? seg->slope : act == XdnaAct::Relu ? 0.f : 1.f;
  const int32_t hdr[8] = {int32_t(wp), int32_t((h + 2) * wp), int32_t(m_total),
                          int32_t(uint32_t(c10::BFloat16(slope).x) << 16), 1, int32_t(row0), 0, 0};
  std::memcpy(o + 3072, hdr, sizeof hdr);
}

// Rows of one grid differ only in their strides, which the rows kernels take
// per operand.
bool same_grid(const XdnaConvRows& a, const XdnaConvRows& b) {
  return a.strips == b.strips && a.strip_out == b.strip_out && a.wp == b.wp &&
      a.rows == b.rows;
}

XdnaRowsGeom rows_geom(const at::Tensor& t, const XdnaConvRows& r) {
  return {int(t.size(0)), int(t.size(1)), int(t.size(2)), int(t.size(3)), int(r.strips),
          int(r.strip_out), int(r.wp)};
}

// The kernels' view of rows; inputs are only read through it.
XdnaRowsRef rows_ref(const XdnaConvRows& r) {
  return {const_cast<uint16_t*>(r.base), long(r.block_stride), long(r.row_stride)};
}

// --- Composite values (perceptual-loss chains) ---------------------------
// lab04's perceptual loss flattens VGG feature maps (conv outputs kept in
// rows), concatenates them, subtracts the target's, squares and averages.
// Eager, cat, sub, pow and mean's fp32 copy each write an 84 MB tensor (about
// 50 ms per step).  Here they stay composite values; a sum / mean or a
// materialize runs the whole chain in one pass that reads the rows
// (xdna_ew_eval_bf16).  Elementwise results are bit-equal to eager; the
// fused sum adds in another order (about 1 bf16 ulp).

using Composite = XdnaVirtualValue::Composite;
const float* opt_data(const std::vector<float>& v);
at::Tensor new_rows_tensor(at::IntArrayRef sizes, const XdnaConvRows& grid, uint16_t** base);

std::shared_ptr<XdnaVirtualValue> composite_value(const at::Tensor& t, Composite kind) {
  auto v = virtual_value_of(t);
  return v && v->composite == kind ? v : nullptr;
}

XdnaLazySegment operand_of(const at::Tensor& t) {
  XdnaLazySegment seg;
  seg.source = t;
  return seg;
}

struct EwProgram {
  std::vector<XdnaEwInstr> code;
  std::vector<at::Tensor> leaves;
};

void emit_ew(const at::Tensor& t, EwProgram& prog);

void emit_ew_value(const XdnaVirtualValue& v, EwProgram& prog) {
  for (const auto& op : v.operands) emit_ew(op.source, prog);
  prog.code.push_back({v.ew_code, 0, v.ew_alpha});
}

void emit_ew(const at::Tensor& t, EwProgram& prog) {
  if (auto v = composite_value(t, Composite::Elementwise)) {
    emit_ew_value(*v, prog);
  } else {
    prog.code.push_back({kEwLeaf, int(prog.leaves.size()), 0.f});
    prog.leaves.push_back(t);
  }
}

bool same_pieces(const XdnaVirtualValue& a, const XdnaVirtualValue& b) {
  if (a.operands.size() != b.operands.size()) return false;
  for (size_t i = 0; i < a.operands.size(); ++i)
    if (a.operands[i].source.sizes() != b.operands[i].source.sizes()) return false;
  return true;
}

// The program of `root` (an Elementwise value; null: t itself is the only
// leaf) over the [B, N] elements of a tensor, split into pieces: the pieces
// of its FlatCat leaves (all the same), else rows of plain elements.  FlatCat
// leaves are read piece by piece from their sources (rows directly), other
// leaves as written tensors.
struct EwPlan {
  EwProgram prog;
  std::vector<std::shared_ptr<XdnaVirtualValue>> flat, fill;
  int64_t B = 0, N = 0;
  std::vector<std::array<int64_t, 3>> pieces;  // C, H, W
  std::vector<int64_t> offsets;                // of each piece in a row
};

EwPlan plan_ew(const at::Tensor& t, const XdnaVirtualValue* root, int64_t B, int64_t N) {
  EwPlan plan;
  if (root) emit_ew_value(*root, plan.prog);
  else emit_ew(t, plan.prog);
  const size_t n = plan.prog.leaves.size();
  plan.flat.resize(n);
  plan.fill.resize(n);
  std::shared_ptr<XdnaVirtualValue> layout;
  for (size_t i = 0; i < n; ++i) {
    plan.flat[i] = composite_value(plan.prog.leaves[i], Composite::FlatCat);
    plan.fill[i] = composite_value(plan.prog.leaves[i], Composite::Fill);
    if (plan.flat[i] && !layout) layout = plan.flat[i];
  }
  for (size_t i = 0; i < n; ++i) {
    if (plan.flat[i] && !same_pieces(*plan.flat[i], *layout)) plan.flat[i] = nullptr;
    if (plan.flat[i]) sync_value_sources(*plan.flat[i]);
    else if (!plan.fill[i]) make_source_readable(plan.prog.leaves[i]);
  }
  if (layout) {
    for (const auto& op : layout->operands)
      plan.pieces.push_back({op.source.size(1), op.source.size(2), op.source.size(3)});
  } else {
    // Plain leaves only: any split of the contiguous elements works.  Rows of
    // up to 4096 elements, so the kernel has rows to share between threads.
    // TODO: a numel with no divisor near 4096 gets short rows (slow, correct).
    int64_t w = std::min<int64_t>(4096, B * N);
    while ((B * N) % w != 0) --w;
    B = B * N / w;
    N = w;
    plan.pieces.push_back({1, 1, N});
  }
  plan.B = B;
  plan.N = N;
  int64_t off = 0;
  for (const auto& [C, H, W] : plan.pieces) {
    plan.offsets.push_back(off);
    off += C * H * W;
  }
  return plan;
}

// The kernel's leaves for piece p; `alive` holds the rows they read.
std::vector<XdnaEwLeaf> ew_piece_leaves(const EwPlan& plan, size_t p, std::vector<RowsOperand>& alive) {
  const auto [C, H, W] = plan.pieces[p];
  const size_t n = plan.prog.leaves.size();
  std::vector<XdnaEwLeaf> leaves(n);
  for (size_t i = 0; i < n; ++i) {
    XdnaEwLeaf& L = leaves[i];
    L = XdnaEwLeaf{};
    if (plan.fill[i]) {
      L.value = plan.fill[i]->ew_alpha;
      continue;
    }
    if (!plan.flat[i]) {
      L.nchw = static_cast<const uint16_t*>(plan.prog.leaves[i].const_data_ptr()) + plan.offsets[p];
      L.sample_stride = long(plan.N);
      continue;
    }
    const auto& P = plan.flat[i]->operands[p].source;
    if (auto op = rows_operand(P)) {
      const auto& r = *op->rows;
      L.rows = rows_ref(r);
      L.S = int(r.strips);
      L.So = int(r.strip_out);
      L.wp = int(r.wp);
      if (op->seg) {
        L.scale = opt_data(op->seg->scale);
        L.shift = opt_data(op->seg->shift);
        L.act = int(op->seg->act);
        L.slope = op->seg->slope;
      }
      alive.push_back(std::move(*op));
    } else {
      make_source_readable(P);
      L.nchw = static_cast<const uint16_t*>(P.const_data_ptr());
      L.sample_stride = long(C * H * W);
    }
  }
  return leaves;
}

// The [B, N] elements of t (B = size 0) as root's program (see plan_ew):
// written to dst (contiguous) or summed.
double run_ew(const at::Tensor& t, const XdnaVirtualValue* root, uint16_t* dst) {
  const auto plan = plan_ew(t, root, t.size(0), t.numel() / t.size(0));
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  double sum = 0.0;
  for (size_t p = 0; p < plan.pieces.size(); ++p) {
    const auto [C, H, W] = plan.pieces[p];
    std::vector<RowsOperand> alive;
    const auto leaves = ew_piece_leaves(plan, p, alive);
    sum += xdna_ew_eval_bf16(plan.prog.code.data(), int(plan.prog.code.size()), leaves.data(), int(plan.B),
                             int(C), int(H), int(W), dst ? dst + plan.offsets[p] : nullptr, long(plan.N),
                             nullptr);
  }
  g_lazy_consumed.fetch_add(plan.prog.leaves.size(), std::memory_order_relaxed);
  return sum;
}

// A 4-D view of one piece of a [B, N] composite (a cat's backward narrows
// the gradient into them) as rows: a FlatCat piece is its source; an
// Elementwise piece runs its program into new rows on the grid of its rows
// leaves, once per value (XdnaVirtualValue::piece_rows).  So the backward of
// a perceptual loss reaches the rows kernels and the convs (direct dY) with
// no NCHW gradient.
std::optional<RowsOperand> composite_piece_operand(const at::Tensor& t,
                                                   const std::shared_ptr<XdnaVirtualValue>& value) {
  if (t.dim() != 4 || value->sizes.size() != 2 || t.size(0) != value->sizes[0] ||
      (value->composite != Composite::FlatCat && value->composite != Composite::Elementwise)) {
    return std::nullopt;
  }
  const int64_t B = value->sizes[0], N = value->sizes[1], hw = t.size(2) * t.size(3);
  const int64_t delta = t.storage_offset() - value->storage_offset;
  if (value->strides != std::vector<int64_t>{N, 1} ||
      t.strides() != c10::IntArrayRef({N, hw, t.size(3), 1}) || delta < 0) {
    return std::nullopt;
  }
  auto same = [&](int64_t C, int64_t H, int64_t W) { return t.size(1) == C && t.size(2) == H && t.size(3) == W; };
  if (value->composite == Composite::FlatCat) {
    int64_t off = 0;
    for (const auto& op : value->operands) {
      const auto& P = op.source;
      if (off == delta && same(P.size(1), P.size(2), P.size(3))) return rows_operand(P);
      off += P.numel() / B;
    }
    return std::nullopt;
  }
  const auto plan = plan_ew(t, value.get(), B, N);
  size_t p = 0;
  while (p < plan.pieces.size() && !(plan.offsets[p] == delta && same(plan.pieces[p][0], plan.pieces[p][1], plan.pieces[p][2])))
    ++p;
  if (p == plan.pieces.size() || plan.B != B) return std::nullopt;
  auto& cache = value->piece_rows;
  std::lock_guard<std::mutex> guard(cache->mutex);
  if (cache->rows.size() <= p) cache->rows.resize(plan.pieces.size());
  if (!cache->rows[p].defined()) {
    std::vector<RowsOperand> alive;
    const auto leaves = ew_piece_leaves(plan, p, alive);
    if (alive.empty()) return std::nullopt;
    uint16_t* base = nullptr;
    auto out = new_rows_tensor(t.sizes(), *alive.front().rows, &base);
    const auto& r = *rows_of(out);
    XdnaEwLeaf o{};
    o.rows = rows_ref(r);
    o.S = int(r.strips);
    o.So = int(r.strip_out);
    o.wp = int(r.wp);
    xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
    xdna_ew_eval_bf16(plan.prog.code.data(), int(plan.prog.code.size()), leaves.data(), int(B), int(t.size(1)),
                      int(t.size(2)), int(t.size(3)), nullptr, 0, &o);
    g_lazy_consumed.fetch_add(plan.prog.leaves.size(), std::memory_order_relaxed);
    cache->rows[p] = std::move(out);
  }
  return RowsOperand{rows_of(cache->rows[p]), nullptr, value};
}

void write_composite_into(const XdnaVirtualValue& value, const at::Tensor& out) {
  auto* dst = static_cast<uint16_t*>(out.mutable_data_ptr());
  if (value.composite == Composite::Elementwise) {
    run_ew(out, &value, dst);
    return;
  }
  if (value.composite == Composite::Fill) {
    std::fill_n(dst, out.numel(), c10::BFloat16(value.ew_alpha).x);
    return;
  }
  // FlatCat: each piece into its slice, a lazy piece straight from its
  // sources.  The slice must start, and the row span, whole H x W planes of
  // the piece (the planes write_virtual_into writes).
  const int64_t B = out.size(0), N = out.size(1);
  int64_t off = 0;
  for (const auto& op : value.operands) {
    const auto& P = op.source;
    const int64_t n = P.numel() / B, hw = P.size(2) * P.size(3);
    auto pv = consumable_value_of(P);
    if (pv && pv->composite == Composite::None && N % hw == 0 && off % hw == 0) {
      write_virtual_into(*pv, dst, P.sizes(), N / hw, off / hw);
    } else {
      make_source_readable(P);
      const auto* src = static_cast<const uint16_t*>(P.const_data_ptr());
      for (int64_t b = 0; b < B; ++b)
        std::memcpy(dst + b * N + off, src + b * n, size_t(n) * sizeof(uint16_t));
    }
    off += n;
  }
}

// out := a lazy value (a write: values reading out are written first).
void set_lazy_out(at::Tensor& out, std::shared_ptr<XdnaVirtualValue> value) {
  auto* allocation = allocation_from_tensor(out);
  materialize_dependents(allocation);
  ++allocation->write_epoch;
  set_virtual_value(out, std::move(value));
}

// out = self / other as a Fill value when self is one element expanded (every
// stride 0: a mean's gradient, grad.expand(shape) / numel) and other a Python
// number: the value is ATen's own division of that element.  Plain tensors
// only, contiguous bf16 out of self's shape.
bool lazy_fill_div(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  if (!lazy_pointwise_enabled() || self.device().type() != kXdnaType ||
      self.scalar_type() != at::ScalarType::BFloat16 || self.dim() < 1 || self.dim() == 4 || self.numel() < 2 ||
      out.scalar_type() != at::ScalarType::BFloat16 || other.dim() != 0 || !other.device().is_cpu() ||
      self.storage().is_alias_of(out.storage())) {
    return false;
  }
  for (int64_t d = 0; d < self.dim(); ++d)
    if (self.stride(d) != 0) return false;
  auto one = cpu_alias(self.as_strided({1}, {1}, self.storage_offset())).clone();
  const float v = static_cast<float>(at::div(one, other).item<c10::BFloat16>());
  if (!out.sizes().equals(self.sizes())) at::native::resize_output(out, self.sizes());
  if (!out.is_contiguous()) return false;
  auto value = std::make_shared<XdnaVirtualValue>();
  value->composite = Composite::Fill;
  value->ew_alpha = v;
  set_lazy_out(out, std::move(value));
  return true;
}

// out = a op b (b undefined: unary) as an Elementwise value when an operand is
// a composite, so the chain stays lazy, and every operand is a contiguous
// bf16 tensor of one shape.  False: the eager op.
bool lazy_elementwise(int code, float alpha, const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  // Long chains are evaluated per tile from scratch on every read.
  constexpr size_t kMaxProgram = 16;
  if (!lazy_pointwise_enabled() || a.dim() < 1 || a.dim() == 4 || a.numel() == 0 || out.device().type() != kXdnaType ||
      out.scalar_type() != at::ScalarType::BFloat16) {
    return false;
  }
  bool any = false;
  for (const at::Tensor* t : {&a, &b}) {
    if (!t->defined()) continue;
    if (t->device().type() != kXdnaType || t->scalar_type() != at::ScalarType::BFloat16 ||
        !t->is_contiguous() || t->sizes() != a.sizes() || t->storage().is_alias_of(out.storage())) {
      return false;
    }
    auto v = consumable_value_of(*t);
    if (!v && virtual_value_of(*t)) return false;
    any = any || (v && v->composite != Composite::None);
  }
  if (!any) return false;
  auto value = std::make_shared<XdnaVirtualValue>();
  value->composite = Composite::Elementwise;
  value->piece_rows = std::make_shared<XdnaVirtualValue::PieceRows>();
  value->ew_code = code;
  value->ew_alpha = alpha;
  value->operands.push_back(operand_of(a));
  if (b.defined()) value->operands.push_back(operand_of(b));
  EwProgram prog;
  emit_ew_value(*value, prog);
  if (prog.code.size() > kMaxProgram) return false;
  if (!out.sizes().equals(a.sizes())) at::native::resize_output(out, a.sizes());
  if (!out.is_contiguous()) return false;
  set_lazy_out(out, std::move(value));
  return true;
}

// sum() / mean() of a whole bf16 tensor in one pass: a composite runs its
// program (nothing written), a plain tensor is read once (no fp32 copy).
std::optional<at::Tensor> fused_full_reduction(const at::Tensor& self, std::optional<at::ScalarType> dtype,
                                               bool mean) {
  // Small tensors keep ATen's summation order.
  constexpr int64_t kMinPlain = int64_t(1) << 16;
  if (!lazy_pointwise_enabled() || self.device().type() != kXdnaType ||
      self.scalar_type() != at::ScalarType::BFloat16 || (dtype && *dtype != self.scalar_type()) ||
      self.dim() < 1 || self.numel() == 0 || !self.is_contiguous()) {
    return std::nullopt;
  }
  auto v = consumable_value_of(self);
  if (!v && (virtual_value_of(self) || self.numel() < kMinPlain)) return std::nullopt;
  if (v && v->composite == Composite::None) return std::nullopt;
  ScopedMappedCpu mapped_phase(mean ? "aten::mean.fused" : "aten::sum.fused");
  double total = v && v->composite == Composite::Elementwise ? run_ew(self, v.get(), nullptr)
                                                              : run_ew(self, nullptr, nullptr);
  if (mean) total /= double(self.numel());
  auto out = at::empty({}, self.options());
  static_cast<uint16_t*>(out.mutable_data_ptr())[0] = c10::BFloat16(float(total)).x;
  mark_host_dirty(out);
  return out;
}

// The grid conv3x3w uses for B x . x H x W tensors (as its run computes it):
// geometry only, no buffer.
XdnaConvRows grid_for(int64_t batch, int64_t h, int64_t w) {
  const auto t = conv3x3w_strips(w);
  XdnaConvRows g;
  g.strips = t.s;
  g.strip_out = t.so;
  g.wp = t.wg + 2;
  g.rows = batch * t.s * (h + 2) * g.wp;
  return g;
}

// A new contiguous tensor of `sizes`, kept in host-written NHWC rows (row
// stride C) on the grid of `grid`; *base is where to write them.  On a
// one-strip grid the rows go to an NPU buffer laid out for a direct conv read
// (XdnaConvRows::npu); the NPU never writes it.  The rows kernels write only
// valid rows, so a pool buffer reused for the same geometry keeps its zeros.
at::Tensor new_rows_tensor(at::IntArrayRef sizes, const XdnaConvRows& grid, uint16_t** base) {
  const int64_t C = sizes[1];
  auto rows = std::make_shared<XdnaConvRows>(grid);
  rows->block_stride = 128;
  rows->row_stride = C;
  if (grid.strips == 1 && conv_direct_input_enabled() && xdna_device() != nullptr) {
    const int64_t groups = rows_alloc_groups((grid.rows + 2047) / 2048);
    rows->margin = grid.wp + 1;
    const size_t bytes = static_cast<size_t>((rows->margin + groups * 2048 + kConv3x3wWinRows) * C * 2);
    auto buf = acquire_rows_buffer(bytes, {sizes[0], C, sizes[2], sizes[3], 1});
    rows->npu = buf.get();
    *base = static_cast<uint16_t*>(buf->ptr) + rows->margin * C;
    rows->buffer = std::move(buf);
  } else {
    auto storage = std::make_shared<at::Tensor>(
        at::empty({grid.rows * C}, at::TensorOptions().dtype(at::kBFloat16)));
    *base = static_cast<uint16_t*>(storage->data_ptr());
    rows->buffer = std::move(storage);
    // This storage is not the NPU buffer copied with the source geometry.
    rows->npu = nullptr;
    rows->margin = 0;
  }
  rows->base = *base;
  auto out = empty_memory_format(
      c10::fromIntArrayRefSlow(sizes), at::ScalarType::BFloat16, at::Layout::Strided,
      c10::Device(kXdnaType, 0), false, at::MemoryFormat::Contiguous);
  auto value = std::make_shared<XdnaVirtualValue>();
  value->rows = std::move(rows);
  set_virtual_value(out, std::move(value));
  return out;
}

const float* opt_data(const std::vector<float>& v) { return v.empty() ? nullptr : v.data(); }

// Stage 9 (XDNA_CONV_EPILOGUE=0 turns it off for A/B tests).
bool conv_epilogue_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("XDNA_CONV_EPILOGUE");
    return conv_rows_enabled() && conv_prologue_enabled() && !(e && e[0] == '0');
  }();
  return on;
}

// A deferred dX (XdnaVirtualValue::pending_dx): its operands and both plans.
// dy_rows is the snapshot of dY's direct rows (immutable once written); x the
// forward output the epilogue would read.
struct PendingConvDx {
  at::Tensor dy, weight;
  std::shared_ptr<XdnaConvRows> dy_rows, x;
  Conv3x3wPlan plan, epi_plan;
  Conv3x3wStream* stream = nullptr;
  Conv3x3wStream* epi_stream = nullptr;
};

// The dX of a conv whose input is act(BatchNorm(x)), x a conv output in
// direct single-block NPU rows (64 < C <= 128, one strip), as a deferred
// value: if the gradient's first reader is that activation's backward, it
// runs the dX with the epilogue (act_backward_by_epilogue), else the reader
// runs the plain dX.  An undefined tensor when the dX cannot be deferred.
// TODO: narrow (C <= 64), strips and multi-block x; dY that is packed (the
// dX pack is shared with the dW).  Revisit after lab04's 64-channel layers.
at::Tensor defer_dx_for_epilogue(const at::Tensor& dy, const at::Tensor& input, const at::Tensor& weight,
                                 const Conv3x3wPlan& p, Conv3x3wStream* s) {
  if (!conv_epilogue_enabled() || !p.in_rs || p.narrow || p.strips != 1 || p.cout > 128 ||
      p.stride2 || p.tap_class || p.prologue || !input.is_contiguous()) {
    return {};
  }
  auto op = rows_operand(input, false);
  if (!op || !op->seg || op->seg->scale.empty() ||
      (op->seg->act != XdnaAct::Leaky && op->seg->act != XdnaAct::Relu)) {
    return {};
  }
  const auto& xr = *op->rows;
  const int64_t m_total = p.batch * p.strips * (p.h + 2) * p.wp;
  if (!xr.npu || xr.strips != 1 || xr.row_stride != 128 || xr.margin != p.wp + 1 || xr.wp != p.wp ||
      xr.rows != m_total) {
    return {};
  }
  auto dy_rows = conv_direct_input(dy);
  if (!dy_rows || dy_rows->row_stride != p.in_rs) return {};
  auto& w3 = conv3x3w_runtime_slot();
  auto pend = std::make_shared<PendingConvDx>();
  pend->epi_plan = p;
  pend->epi_plan.epi_rs = xr.row_stride;
  pend->epi_plan.key = XdnaConv3x3wRuntime::plan_key(pend->epi_plan);
  pend->epi_stream = w3->stream(pend->epi_plan);  // queues its build
  if (!pend->epi_stream) return {};
  pend->dy = dy;
  pend->weight = weight;
  pend->dy_rows = std::move(dy_rows);
  pend->x = op->rows;
  pend->plan = p;
  pend->stream = s;
  auto gi = empty_memory_format(input.sym_sizes(), at::ScalarType::BFloat16, at::Layout::Strided,
                                c10::Device(kXdnaType, 0), false, at::MemoryFormat::Contiguous);
  auto value = std::make_shared<XdnaVirtualValue>();
  value->pending_dx = pend;
  set_virtual_value(gi, value);
  // The plain dX, for any other first reader; dropped unstarted when the
  // epilogue served the only reader and gi is freed.
  auto job = std::make_shared<DeferredHostJob>([pend, value]() {
    auto out = conv3x3w_runtime_slot()->input_grad(pend->dy, pend->weight, pend->plan, *pend->stream,
                                                   nullptr, nullptr, &pend->dy_rows);
    auto ov = virtual_value_peek(out);
    TORCH_CHECK(ov && ov->rows, "XDNA: deferred dX returned no rows");
    value->rows = ov->rows;
    value->pending_dx.reset();
  });
  job->ends_dw_epoch = false;
  set_pending_host_write(gi, job);
  allocation_from_tensor(gi)->pending_value.store(true, std::memory_order_release);
  return gi;
}

// The activation backward of grad = a deferred dX (defer_dx_for_epilogue)
// over self = BatchNorm(x) (LeakyReLU, mode 1) or ReLU(BatchNorm(x)) (mode
// 2): the dX runs with the epilogue, which returns g itself and its sums for
// the BatchNorm backward.  grad's own plain run stays pending.
at::Tensor act_backward_by_epilogue(const at::Tensor& grad, const at::Tensor& self, int mode,
                                    XdnaAct want, float slope) {
  auto gv = virtual_value_peek(grad);
  if (!gv || !gv->pending_dx || grad.sizes() != self.sizes() || !self.is_contiguous()) return {};
  const auto pend = gv->pending_dx;
  auto x = rows_operand(self, false);
  if (!x || !x->seg || x->seg->scale.empty() || x->seg->act != want || x->rows != pend->x) return {};
  Conv3x3wEpilogue e;
  e.x = x->rows;
  e.seg = *x->seg;
  e.seg.act = mode == 1 ? XdnaAct::Leaky : XdnaAct::Relu;
  e.seg.slope = mode == 1 ? slope : 0.f;
  auto out = conv3x3w_runtime_slot()->input_grad(pend->dy, pend->weight, pend->epi_plan, *pend->epi_stream,
                                                 nullptr, &e, &pend->dy_rows);
  auto stats = std::make_shared<XdnaChannelStats>();
  stats->grad_sum = std::move(e.grad_sum);
  stats->grad_dot = std::move(e.grad_dot);
  stats->grad_source = x->rows->base;
  stats->count = double(self.size(0)) * double(self.size(2)) * double(self.size(3));
  attach_channel_stats(out, std::move(stats));
  g_lazy_consumed.fetch_add(2, std::memory_order_relaxed);
  g_conv_epilogue_runs.fetch_add(1, std::memory_order_relaxed);
  return out;
}

// Activation backward when the gradient and the activation's input are both in
// rows of one grid: dx stays in rows (mode as xdna_rows_act_backward_bf16).
// `want` is the activation the input's record must end with (None for
// LeakyReLU's input, Relu for relu's result).
at::Tensor rows_act_backward(const at::Tensor& grad, const at::Tensor& self, int mode,
                             XdnaAct want, float slope) {
  if (!conv_rows_enabled() || grad.sizes() != self.sizes()) return {};
  if (auto out = act_backward_by_epilogue(grad, self, mode, want, slope); out.defined()) return out;
  auto g = rows_operand(grad);
  auto x = rows_operand(self);
  if (!g || g->seg || !x || !same_grid(*g->rows, *x->rows) ||
      (x->seg ? x->seg->act : XdnaAct::None) != want) {
    return {};
  }
  ScopedMappedCpu mapped_phase("aten::act_backward.rows");
  uint16_t* out_base = nullptr;
  auto out = new_rows_tensor(self.sizes(), *x->rows, &out_base);
  const auto geom = rows_geom(self, *x->rows);
  const auto rg = rows_ref(*g->rows), rx = rows_ref(*x->rows), ro = rows_ref(*rows_of(out));
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  if (x->seg && !x->seg->scale.empty()) {
    // The activation of a BatchNorm output: its backward comes next and reads
    // this gradient and the same rows; sum both here, in the same pass.
    auto stats = std::make_shared<XdnaChannelStats>();
    stats->grad_sum.assign(size_t(self.size(1)), 0.0);
    stats->grad_dot.assign(size_t(self.size(1)), 0.0);
    stats->grad_source = x->rows->base;
    stats->count = double(self.size(0)) * double(self.size(2)) * double(self.size(3));
    xdna_rows_act_backward_stats_bf16(&geom, &rg, &rx, &ro, opt_data(x->seg->scale), opt_data(x->seg->shift),
                                      mode, slope, stats->grad_sum.data(), stats->grad_dot.data());
    attach_channel_stats(out, std::move(stats));
  } else {
    xdna_rows_act_backward_bf16(&geom, &rg, &rx, &ro,
                                x->seg ? opt_data(x->seg->scale) : nullptr,
                                x->seg ? opt_data(x->seg->shift) : nullptr, mode, slope);
  }
  g_lazy_consumed.fetch_add(2, std::memory_order_relaxed);
  return out;
}

// A gradient accumulation of a tensor in rows (often a cat backward slice) and
// a plain NCHW tensor: unpacks just those rows into the NCHW sum instead of
// writing the whole tensor the slice comes from.  `into` (null: a new tensor)
// receives the sum and may be `plain` (in-place add on it).
at::Tensor mixed_rows_add(const at::Tensor& rows_t, const at::Tensor& plain,
                          const at::Scalar& alpha, const at::Tensor* into) {
  if (!conv_rows_enabled() || alpha.toDouble() != 1.0 || rows_t.sizes() != plain.sizes() ||
      !lazy_layout_ok(plain) || virtual_value_of(plain)) {
    return {};
  }
  auto r = rows_operand(rows_t);
  if (!r || r->seg) return {};
  ScopedMappedCpu mapped_phase("aten::add.rows_mixed");
  sync_host(allocation_from_tensor(plain));
  at::Tensor out = into ? *into : xdna_empty_like_layout(plain);
  TORCH_CHECK(out.is_contiguous(), "XDNA mixed rows add expects a contiguous result");
  auto* out_allocation = allocation_from_tensor(out);
  materialize_dependents(out_allocation);
  sync_host(out_allocation);
  // Unpacked into a scratch tensor when the sum lands on `plain` itself.
  at::Tensor unpacked = out.is_same(plain) ? at::empty_like(cpu_alias_unchecked(plain)) : cpu_alias_unchecked(out);
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  unpack_rows_into(*r->rows, static_cast<uint16_t*>(unpacked.data_ptr()), rows_t.sizes());
  const auto* pu = static_cast<const uint16_t*>(unpacked.const_data_ptr());
  const auto* pp = static_cast<const uint16_t*>(plain.const_data_ptr());
  xdna_add_pw_bf16(pu, nullptr, nullptr, 0, 0.f, pp, nullptr, nullptr, 0, 0.f,
                   static_cast<uint16_t*>(out.mutable_data_ptr()), int(out.size(0)),
                   int(out.size(1)), long(out.size(2) * out.size(3)));
  g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
  mark_host_dirty(out);
  return out;
}

// A residual add (or a gradient accumulation) of two tensors in rows of one
// grid, or of pointwise values of such tensors: the sum stays in rows.
at::Tensor rows_add(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha,
                    bool in_place) {
  if (!conv_rows_enabled() || alpha.toDouble() != 1.0 || self.sizes() != other.sizes() ||
      other.scalar_type() != at::ScalarType::BFloat16) {
    return {};
  }
  // In place, self must be the whole tensor its value describes.
  auto a = rows_operand(self, /*allow_slice=*/!in_place);
  auto b = a ? rows_operand(other) : std::nullopt;
  if (!a || !b || !same_grid(*a->rows, *b->rows)) return {};
  ScopedMappedCpu mapped_phase("aten::add.rows");
  uint16_t* out_base = nullptr;
  auto out = new_rows_tensor(self.sizes(), *a->rows, &out_base);
  const auto geom = rows_geom(self, *a->rows);
  auto pw = [](const RowsOperand& o) {
    return std::make_tuple(o.seg ? opt_data(o.seg->scale) : nullptr,
                           o.seg ? opt_data(o.seg->shift) : nullptr,
                           o.seg ? int(o.seg->act) : 0, o.seg ? o.seg->slope : 0.f);
  };
  const auto [as, ash, aact, aslope] = pw(*a);
  const auto [bs, bsh, bact, bslope] = pw(*b);
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  const auto ra = rows_ref(*a->rows), rb = rows_ref(*b->rows), ro = rows_ref(*rows_of(out));
  xdna_rows_add_bf16(&geom, &ra, as, ash, aact, aslope, &rb, bs, bsh, bact, bslope, &ro);
  g_lazy_consumed.fetch_add(2, std::memory_order_relaxed);
  return out;
}

// The segments of `value` with `act` added to each, or nullopt when one
// already has an activation.  An activation applies per element, so it moves
// into every segment of a concatenation or an upsample.
std::optional<std::vector<XdnaLazySegment>> with_activation(
    std::vector<XdnaLazySegment> segments, XdnaAct act, float slope) {
  for (auto& seg : segments) {
    if (seg.act != XdnaAct::None) return std::nullopt;
    seg.act = act;
    seg.slope = slope;
  }
  return segments;
}

// act(self) as a lazy value, or an undefined tensor when it must be eager.
// The next conv3x3w applies it while packing its input.  On a lazy input
// without an activation (a BatchNorm output) the two compose into one value.
at::Tensor lazy_activation(const at::Tensor& self, XdnaAct act, float slope) {
  if (!lazy_pointwise_enabled() || !lazy_layout_ok(self)) return {};
  std::vector<XdnaLazySegment> segments;
  if (virtual_value_of(self)) {
    auto base = consumable_value_of(self);
    if (!base) return {};
    auto composed = with_activation(segments_of(self, *base), act, slope);
    if (!composed) return {};
    segments = std::move(*composed);
  } else {
    segments.push_back(plain_segment(self));
    segments[0].act = act;
    segments[0].slope = slope;
  }
  auto out = xdna_empty_like_layout(self);
  if (!out.is_contiguous()) return {};
  auto value = std::make_shared<XdnaVirtualValue>();
  value->segments = std::move(segments);
  set_virtual_value(out, std::move(value));
  return out;
}

at::Tensor relu_xdna(const at::Tensor& self) {
  if (auto out = lazy_activation(self, XdnaAct::Relu, 0.f); out.defined()) return out;
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::relu>::call(self);
}

// In place on a lazy affine value (torchvision's BatchNorm -> ReLU(inplace=True)):
// the activation joins the record, so the tensor stays lazy.
at::Tensor& relu__xdna(at::Tensor& self) {
  if (lazy_pointwise_enabled()) {
    auto value = consumable_value_of(self);
    if (value && value->rows && value->composite == XdnaVirtualValue::Composite::None && lazy_layout_ok(self)) {
      // A conv / add output kept in rows: its record cannot read itself, so
      // the rows move to a new tensor and self becomes ReLU of it (a
      // conv's prologue and the backward chain's mask then read the rows).
      auto src = xdna_empty_like_layout(self);
      if (src.is_contiguous() && src.sizes().equals(self.sizes())) {
        auto rows_value = std::make_shared<XdnaVirtualValue>();
        rows_value->rows = value->rows;
        set_virtual_value(src, std::move(rows_value));
        auto next = std::make_shared<XdnaVirtualValue>(*value);
        next->rows = nullptr;
        next->segments = {plain_segment(src)};
        next->segments[0].act = XdnaAct::Relu;
        auto* allocation = allocation_from_tensor(self);
        {
          std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
          allocation->virtual_value = std::move(next);
        }
        ++allocation->write_epoch;
        return self;
      }
    }
    auto composed = value && !value->rows
        ? with_activation(value->segments, XdnaAct::Relu, 0.f) : std::nullopt;
    if (composed) {
      auto next = std::make_shared<XdnaVirtualValue>(*value);
      next->segments = std::move(*composed);
      auto* allocation = allocation_from_tensor(self);
      {
        std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
        allocation->virtual_value = std::move(next);
      }
      ++allocation->write_epoch;
      return self;
    }
  }
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::relu_>::call(self);
}

// relu's backward reads its result.  When that is a lazy ReLU value, the mask
// comes from the value's input, so the result is never written.
at::Tensor threshold_backward_xdna(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Scalar& threshold) {
  if (threshold.toDouble() == 0.0) {
    if (auto out = rows_act_backward(grad_output, self, 2, XdnaAct::Relu, 0.f); out.defined()) {
      return out;
    }
  }
  if (threshold.toDouble() == 0.0 && grad_output.is_contiguous() && self.is_contiguous() &&
      grad_output.sizes() == self.sizes() &&
      grad_output.scalar_type() == at::ScalarType::BFloat16) {
    auto value = consumable_value_of(self);
    const auto* seg = single_segment(value.get());
    if (seg && seg->act == XdnaAct::Relu) {
      ScopedMappedCpu mapped_phase("aten::threshold_backward.lazy");
      ensure_host_current(grad_output);
      auto out = xdna_empty_like_layout(self);
      TORCH_CHECK(out.is_contiguous(), "lazy threshold_backward expects a contiguous result");
      const auto& x = seg->source;
      make_source_readable(x);
      xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
      xdna_relu_backward_pw_bf16(
          static_cast<const uint16_t*>(grad_output.const_data_ptr()),
          static_cast<const uint16_t*>(x.const_data_ptr()),
          static_cast<uint16_t*>(out.mutable_data_ptr()),
          int(x.size(0)), int(x.size(1)), long(x.size(2) * x.size(3)),
          seg->scale.empty() ? nullptr : seg->scale.data(),
          seg->shift.empty() ? nullptr : seg->shift.data());
      g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
      mark_host_dirty(out);
      return out;
    }
  }
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::threshold_backward>::call(
      grad_output, self, threshold);
}

// A clone of a lazy value is another lazy value of the same source (the
// ResNet block's `x_in = x.clone()`), so neither copy is written.
at::Tensor clone_xdna(const at::Tensor& self, std::optional<at::MemoryFormat> memory_format) {
  const auto format = memory_format.value_or(at::MemoryFormat::Preserve);
  if (lazy_pointwise_enabled() && self.is_contiguous() &&
      (format == at::MemoryFormat::Preserve || format == at::MemoryFormat::Contiguous)) {
    if (auto value = consumable_value_of(self)) {
      auto out = xdna_empty_like_layout(self);
      if (out.is_contiguous()) {
        set_virtual_value(out, std::make_shared<XdnaVirtualValue>(*value));
        return out;
      }
    }
  }
  return at::native::clone(self, memory_format);
}

at::Tensor leaky_relu_xdna(
    const at::Tensor& self,
    const at::Scalar& negative_slope) {
  if (auto out = lazy_activation(self, XdnaAct::Leaky, negative_slope.to<float>());
      out.defined()) {
    return out;
  }
  ScopedMappedCpu mapped_phase("aten::leaky_relu");
  ensure_host_current(self);
  auto out = xdna_empty_like_layout(self);
  auto in_cpu = cpu_alias(self);
  auto out_cpu = cpu_alias(out);
  at::leaky_relu_out(out_cpu, in_cpu, negative_slope);
  mark_host_dirty(out);
  return out;
}

at::Tensor leaky_relu_backward_xdna(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Scalar& negative_slope,
    bool self_is_result) {
  if (!self_is_result) {
    if (auto out = rows_act_backward(grad_output, self, 1, XdnaAct::None,
                                     negative_slope.to<float>());
        out.defined()) {
      return out;
    }
  }
  if (!self_is_result && grad_output.is_contiguous() && grad_output.sizes() == self.sizes() &&
      grad_output.scalar_type() == at::ScalarType::BFloat16) {
    // self is a lazy affine value (BatchNorm output): take the mask from its
    // source, so it is never written.
    auto value = consumable_value_of(self);
    const auto* seg = single_segment(value.get());
    if (seg && seg->act == XdnaAct::None && !seg->scale.empty() && self.is_contiguous()) {
      ScopedMappedCpu mapped_phase("aten::leaky_relu_backward.lazy");
      ensure_host_current(grad_output);
      auto out = xdna_empty_like_layout(self);
      TORCH_CHECK(out.is_contiguous(), "lazy leaky_relu_backward expects a contiguous result");
      const auto& x = seg->source;
      make_source_readable(x);
      xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
      xdna_leaky_backward_pw_bf16(
          static_cast<const uint16_t*>(grad_output.const_data_ptr()),
          static_cast<const uint16_t*>(x.const_data_ptr()),
          static_cast<uint16_t*>(out.mutable_data_ptr()),
          int(x.size(0)), int(x.size(1)), long(x.size(2) * x.size(3)),
          seg->scale.data(), seg->shift.data(), negative_slope.to<float>());
      g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
      mark_host_dirty(out);
      return out;
    }
  }
  ScopedMappedCpu mapped_phase("aten::leaky_relu_backward");
  ensure_host_current(grad_output);
  ensure_host_current(self);
  auto out = xdna_empty_like_layout(self);
  auto go_cpu = cpu_alias(grad_output);
  auto self_cpu = cpu_alias(self);
  if (self.dim() == 4) {
    const bool self_cl =
        self.is_contiguous(at::MemoryFormat::ChannelsLast);
    const bool grad_cl =
        grad_output.is_contiguous(at::MemoryFormat::ChannelsLast);
    if (self_cl && !grad_cl) {
      go_cpu = go_cpu.contiguous(at::MemoryFormat::ChannelsLast);
    } else if (!self_cl && grad_cl && self.is_contiguous()) {
      go_cpu = go_cpu.contiguous(at::MemoryFormat::Contiguous);
    }
  }
  auto out_cpu = cpu_alias(out);
  at::leaky_relu_backward_out(
      out_cpu, go_cpu, self_cpu, negative_slope, self_is_result);
  mark_host_dirty(out);
  return out;
}

// avg_pool3d has no BF16/FP16 CPU kernel in PyTorch ("avg_pool3d_out_frame" is
// not implemented for 'BFloat16'), so XDNA computes it in FP32 and rounds the
// result back.  The cast is part of the op, so autograd sees one avg_pool3d.
bool low_precision_float(at::ScalarType t) {
  return t == at::ScalarType::BFloat16 || t == at::ScalarType::Half;
}

at::Tensor avg_pool3d_xdna(
    const at::Tensor& self,
    at::IntArrayRef kernel_size,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    bool ceil_mode,
    bool count_include_pad,
    std::optional<int64_t> divisor_override) {
  ScopedMappedCpu mapped_phase("aten::avg_pool3d");
  ensure_host_current(self);
  auto in = cpu_alias(self);
  const auto dtype = self.scalar_type();
  const bool low = low_precision_float(dtype);
  auto res = at::avg_pool3d(
      low ? in.to(at::kFloat) : in,
      kernel_size,
      stride,
      padding,
      ceil_mode,
      count_include_pad,
      divisor_override);
  return xdna_from_cpu(low ? res.to(dtype) : res);
}

at::Tensor avg_pool3d_backward_xdna(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    at::IntArrayRef kernel_size,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    bool ceil_mode,
    bool count_include_pad,
    std::optional<int64_t> divisor_override) {
  ScopedMappedCpu mapped_phase("aten::avg_pool3d_backward");
  ensure_host_current(grad_output);
  ensure_host_current(self);
  auto go = cpu_alias(grad_output);
  auto in = cpu_alias(self);
  const auto dtype = self.scalar_type();
  const bool low = low_precision_float(dtype);
  auto res = at::avg_pool3d_backward(
      low ? go.to(at::kFloat) : go,
      low ? in.to(at::kFloat) : in,
      kernel_size,
      stride,
      padding,
      ceil_mode,
      count_include_pad,
      divisor_override);
  return xdna_from_cpu(low ? res.to(dtype) : res);
}

// The lazy values read by a residual add, when it can compute them while
// adding (bf16 NCHW contiguous, same shape, alpha 1: ATen rounds a + b once).
// A null entry is an operand read as is.
struct LazyAddOperands {
  std::shared_ptr<XdnaVirtualValue> self, other;
};

std::optional<LazyAddOperands> lazy_add_operands(
    const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  if (!lazy_pointwise_enabled() || alpha.toDouble() != 1.0 || self.dim() != 4 ||
      self.scalar_type() != at::ScalarType::BFloat16 ||
      other.scalar_type() != at::ScalarType::BFloat16 || other.device() != self.device() ||
      self.sizes() != other.sizes() || !self.is_contiguous() || !other.is_contiguous()) {
    return std::nullopt;
  }
  LazyAddOperands v{consumable_value_of(self), consumable_value_of(other)};
  if (!v.self && !v.other) return std::nullopt;
  // A lazy operand that is not the producer's exact view, or not a single
  // segment (a concatenation, an upsample): eager materializes it.
  if ((!v.self && virtual_value_of(self)) || (!v.other && virtual_value_of(other)) ||
      (v.self && !single_segment(v.self.get())) || (v.other && !single_segment(v.other.get()))) {
    return std::nullopt;
  }
  return v;
}

// out = self + other, out contiguous with their shape (out may be self).
void add_lazy_into(
    const at::Tensor& out, const at::Tensor& self, const at::Tensor& other,
    const LazyAddOperands& v) {
  ScopedMappedCpu mapped_phase("aten::add.lazy");
  // consumable_value_of synced each source; a plain operand is only read, so
  // its own dependents may stay lazy.
  const auto* sa = single_segment(v.self.get());
  const auto* sb = single_segment(v.other.get());
  auto bytes = [](const at::Tensor& t, const XdnaLazySegment* seg) {
    if (seg) make_source_readable(seg->source);
    else sync_host(allocation_from_tensor(t));
    return static_cast<const uint16_t*>((seg ? seg->source : t).const_data_ptr());
  };
  const uint16_t* a = bytes(self, sa);
  const uint16_t* b = bytes(other, sb);
  // out is written: values that read it are written first (in-place add).
  auto* out_allocation = allocation_from_tensor(out);
  materialize_dependents(out_allocation);
  sync_host(out_allocation);
  auto params = [](const XdnaLazySegment* seg) {
    const bool affine = seg && !seg->scale.empty();
    return std::make_tuple(affine ? seg->scale.data() : nullptr,
                           affine ? seg->shift.data() : nullptr,
                           seg ? int(seg->act) : 0, seg ? seg->slope : 0.f);
  };
  const auto [as, ash, aact, aslope] = params(sa);
  const auto [bs, bsh, bact, bslope] = params(sb);
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  xdna_add_pw_bf16(
      a, as, ash, aact, aslope, b, bs, bsh, bact, bslope,
      static_cast<uint16_t*>(out.mutable_data_ptr()),
      int(self.size(0)), int(self.size(1)), long(self.size(2) * self.size(3)));
  g_lazy_consumed.fetch_add(int(bool(v.self)) + int(bool(v.other)), std::memory_order_relaxed);
  mark_host_dirty(out);
}

at::Tensor& add__xdna(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  if (auto sum = rows_add(self, other, alpha, /*in_place=*/true); sum.defined()) {
    // In place: self takes the sum's rows.  A write, so the values that read
    // self are written first and self's write epoch moves on.
    auto* allocation = allocation_from_tensor(self);
    materialize_dependents(allocation);
    ++allocation->write_epoch;
    set_virtual_value(self, std::make_shared<XdnaVirtualValue>(*virtual_value_of(sum)));
    return self;
  }
  if (mixed_rows_add(other, self, alpha, &self).defined()) return self;
  if (auto v = lazy_add_operands(self, other, alpha)) {
    add_lazy_into(self, self, other, *v);
    return self;
  }
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::add__Tensor>::call(
      self, other, alpha);
}

at::Tensor add_tensor_xdna(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha) {
  if (auto out = rows_add(self, other, alpha, /*in_place=*/false); out.defined()) return out;
  if (auto out = mixed_rows_add(self, other, alpha, nullptr); out.defined()) return out;
  if (auto out = mixed_rows_add(other, self, alpha, nullptr); out.defined()) return out;
  if (auto v = lazy_add_operands(self, other, alpha)) {
    auto out = xdna_empty_like_layout(self);
    if (out.is_contiguous()) {
      add_lazy_into(out, self, other, *v);
      return out;
    }
  }
  ScopedMappedCpu mapped_phase("aten::add.Tensor");
  ensure_host_current(self);
  ensure_host_current(other);
  auto self_cpu = cpu_alias(self);
  auto other_cpu = cpu_alias(other);

  if (self.scalar_type() != other.scalar_type()) {
    return xdna_from_cpu(at::add(self_cpu, other_cpu, alpha));
  }

  const auto shape = at::infer_size_dimvector(self.sizes(), other.sizes());
  std::vector<c10::SymInt> sym_shape;
  sym_shape.reserve(shape.size());
  for (auto v : shape) sym_shape.emplace_back(v);
  const bool preserve_channels_last =
      self.dim() == 4 && other.dim() == 4 &&
      self.sym_sizes().equals(other.sym_sizes()) &&
      (self.is_contiguous(at::MemoryFormat::ChannelsLast) ||
       other.is_contiguous(at::MemoryFormat::ChannelsLast));
  auto out = preserve_channels_last
      ? empty_memory_format(
            sym_shape,
            self.scalar_type(),
            at::Layout::Strided,
            c10::Device(kXdnaType, 0),
            false,
            at::MemoryFormat::ChannelsLast)
      : xdna_empty_like_shape(sym_shape, self.scalar_type());
  auto out_cpu = cpu_alias(out);
  at::add_out(out_cpu, self_cpu, other_cpu, alpha);
  mark_host_dirty(out);
  return out;
}


// Shared prologue of the custom out= kernels, in the order of CPU's
// TensorIterator: resize `out` itself (with the usual deprecation warning for
// a nonempty one) to the broadcast shape, then reject overlap on the ORIGINAL
// tensors, before CPU aliases hide that they share storage.  Full overlap
// (in-place, out == input) stays legal.
void prepare_out_xdna(
    at::Tensor& out,
    std::initializer_list<const at::Tensor*> inputs) {
  c10::DimVector shape((*inputs.begin())->sizes());
  for (const at::Tensor* t : inputs) {
    if (!t->sizes().equals(shape)) {
      shape = at::infer_size_dimvector(shape, t->sizes());
    }
  }
  if (!out.sizes().equals(shape)) {
    // CPU's TensorIterator treats an out that is itself an input (in-place) as
    // read-write and refuses to resize it, which would also change the input.
    for (const at::Tensor* t : inputs) {
      TORCH_CHECK(
          !out.is_same(*t),
          "output with shape ", out.sizes(),
          " doesn't match the broadcast shape ", c10::IntArrayRef(shape));
    }
    at::native::resize_output(out, shape);
  }
  at::assert_no_internal_overlap(out);
  for (const at::Tensor* t : inputs) {
    at::assert_no_partial_overlap(out, *t);
  }
}

at::Tensor& add_out_xdna(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha,
    at::Tensor& out) {
  if (alpha.equal(1) && lazy_elementwise(kEwAdd, 0.f, self, other, out)) return out;
  ScopedMappedCpu mapped_phase("aten::add.out");
  prepare_out_xdna(out, {&self, &other});
  ensure_host_current(self);
  ensure_host_current(other);
  auto self_cpu = cpu_alias(self);
  auto other_cpu = cpu_alias(other);
  auto out_cpu = cpu_alias(out);
  at::add_out(out_cpu, self_cpu, other_cpu, alpha);
  mark_host_dirty(out);
  return out;
}


at::Tensor& mul_out_xdna(
    const at::Tensor& self,
    const at::Tensor& other,
    at::Tensor& out) {
  // A Python number arrives as a 0-d CPU tensor; ATen multiplies in fp32.
  const bool scalar = other.dim() == 0 && other.device().is_cpu() && !other.is_complex() &&
      other.scalar_type() != at::ScalarType::Bool;
  if (scalar ? lazy_elementwise(kEwMulScalar, other.item<float>(), self, at::Tensor(), out)
             : self.is_same(other) ? lazy_elementwise(kEwSquare, 0.f, self, at::Tensor(), out)
                                   : lazy_elementwise(kEwMul, 0.f, self, other, out)) {
    return out;
  }
  ScopedMappedCpu mapped_phase("aten::mul.out");
  prepare_out_xdna(out, {&self, &other});
  ensure_host_current(self);
  ensure_host_current(other);
  auto self_cpu = cpu_alias(self);
  auto other_cpu = cpu_alias(other);
  auto out_cpu = cpu_alias(out);
  at::_ops::mul_out::call(self_cpu, other_cpu, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& div_out_xdna(
    const at::Tensor& self,
    const at::Tensor& other,
    at::Tensor& out) {
  if (lazy_fill_div(self, other, out)) return out;
  ScopedMappedCpu mapped_phase("aten::div.out");
  prepare_out_xdna(out, {&self, &other});
  ensure_host_current(self);
  ensure_host_current(other);
  auto self_cpu = cpu_alias(self);
  auto other_cpu = cpu_alias(other);
  auto out_cpu = cpu_alias(out);
  at::_ops::div_out::call(self_cpu, other_cpu, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& sqrt_out_xdna(
    const at::Tensor& self,
    at::Tensor& out) {
  ScopedMappedCpu mapped_phase("aten::sqrt.out");
  prepare_out_xdna(out, {&self});
  ensure_host_current(self);
  auto self_cpu = cpu_alias(self);
  auto out_cpu = cpu_alias(out);
  at::_ops::sqrt_out::call(self_cpu, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& addcmul_out_xdna(
    const at::Tensor& self,
    const at::Tensor& tensor1,
    const at::Tensor& tensor2,
    const at::Scalar& value,
    at::Tensor& out) {
  ScopedMappedCpu mapped_phase("aten::addcmul.out");
  prepare_out_xdna(out, {&self, &tensor1, &tensor2});
  ensure_host_current(self);
  ensure_host_current(tensor1);
  ensure_host_current(tensor2);
  auto self_cpu = cpu_alias(self);
  auto tensor1_cpu = cpu_alias(tensor1);
  auto tensor2_cpu = cpu_alias(tensor2);
  auto out_cpu = cpu_alias(out);
  at::_ops::addcmul_out::call(
      self_cpu, tensor1_cpu, tensor2_cpu, value, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& addcdiv_out_xdna(
    const at::Tensor& self,
    const at::Tensor& tensor1,
    const at::Tensor& tensor2,
    const at::Scalar& value,
    at::Tensor& out) {
  ScopedMappedCpu mapped_phase("aten::addcdiv.out");
  prepare_out_xdna(out, {&self, &tensor1, &tensor2});
  ensure_host_current(self);
  ensure_host_current(tensor1);
  ensure_host_current(tensor2);
  auto self_cpu = cpu_alias(self);
  auto tensor1_cpu = cpu_alias(tensor1);
  auto tensor2_cpu = cpu_alias(tensor2);
  auto out_cpu = cpu_alias(out);
  at::_ops::addcdiv_out::call(
      self_cpu, tensor1_cpu, tensor2_cpu, value, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& lerp_scalar_out_xdna(
    const at::Tensor& self,
    const at::Tensor& end,
    const at::Scalar& weight,
    at::Tensor& out) {
  ScopedMappedCpu mapped_phase("aten::lerp.Scalar_out");
  prepare_out_xdna(out, {&self, &end});
  ensure_host_current(self);
  ensure_host_current(end);
  auto self_cpu = cpu_alias(self);
  auto end_cpu = cpu_alias(end);
  auto out_cpu = cpu_alias(out);
  at::_ops::lerp_Scalar_out::call(self_cpu, end_cpu, weight, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& sigmoid_out_xdna(
    const at::Tensor& self,
    at::Tensor& out) {
  ScopedMappedCpu mapped_phase("aten::sigmoid.out");
  prepare_out_xdna(out, {&self});
  ensure_host_current(self);
  auto self_cpu = cpu_alias(self);
  auto out_cpu = cpu_alias(out);
  at::_ops::sigmoid_out::call(self_cpu, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& sub_out_xdna(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha,
    at::Tensor& out) {
  if (alpha.equal(1) && lazy_elementwise(kEwSub, 0.f, self, other, out)) return out;
  ScopedMappedCpu mapped_phase("aten::sub.out");
  prepare_out_xdna(out, {&self, &other});
  ensure_host_current(self);
  ensure_host_current(other);
  auto self_cpu = cpu_alias(self);
  auto other_cpu = cpu_alias(other);
  auto out_cpu = cpu_alias(out);
  at::_ops::sub_out::call(self_cpu, other_cpu, alpha, out_cpu);
  mark_host_dirty(out);
  return out;
}


// mse_loss / smooth_l1_loss with a reduction.  Without a functional kernel the
// dispatcher reaches the CPU kernel through its out= overload with a 0-d out
// tensor, which PyTorch resizes with a UserWarning that CPU users never get.
// These run the CPU functional op on the mapped storage instead.  reduction
// "none" keeps an elementwise result and uses the out= overload with a
// correctly shaped, XDNA-resident out (no warning, no copy).
template <typename Functional, typename OutOverload>
at::Tensor reduced_loss_xdna(
    const char* name,
    const at::Tensor& self,
    const at::Tensor& target,
    int64_t reduction,
    Functional functional,
    OutOverload with_out) {
  ScopedMappedCpu mapped_phase(name);
  ensure_host_current(self);
  ensure_host_current(target);
  auto self_cpu = cpu_alias(self);
  auto target_cpu = cpu_alias(target);
  if (reduction == at::Reduction::None) {
    const auto shape = at::infer_size(self.sizes(), target.sizes());
    std::vector<c10::SymInt> sym_shape(shape.begin(), shape.end());
    auto out = xdna_empty_like_shape(
        sym_shape, at::result_type(self, target));
    auto out_cpu = cpu_alias(out);
    with_out(out_cpu, self_cpu, target_cpu);
    mark_host_dirty(out);
    return out;
  }
  const at::Tensor value = functional(self_cpu, target_cpu);
  auto out = xdna_empty_like_shape(std::vector<c10::SymInt>{}, value.scalar_type());
  cpu_alias(out).copy_(value);
  mark_host_dirty(out);
  return out;
}

at::Tensor mse_loss_xdna(
    const at::Tensor& self, const at::Tensor& target, int64_t reduction) {
  return reduced_loss_xdna(
      "aten::mse_loss", self, target, reduction,
      [&](const at::Tensor& a, const at::Tensor& b) {
        return at::_ops::mse_loss::call(a, b, reduction);
      },
      [&](at::Tensor& out, const at::Tensor& a, const at::Tensor& b) {
        at::_ops::mse_loss_out::call(a, b, reduction, out);
      });
}

at::Tensor smooth_l1_loss_xdna(
    const at::Tensor& self, const at::Tensor& target, int64_t reduction,
    double beta) {
  return reduced_loss_xdna(
      "aten::smooth_l1_loss", self, target, reduction,
      [&](const at::Tensor& a, const at::Tensor& b) {
        return at::_ops::smooth_l1_loss::call(a, b, reduction, beta);
      },
      [&](at::Tensor& out, const at::Tensor& a, const at::Tensor& b) {
        at::_ops::smooth_l1_loss_out::call(a, b, reduction, beta, out);
      });
}

at::Tensor& addmm_out_xdna(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha,
    at::Tensor& out) {
  ScopedMappedCpu mapped_phase("aten::addmm.out");
  TORCH_CHECK(
      mat1.dim() == 2 && mat2.dim() == 2,
      "addmm: expected 2D matrices, got ", mat1.dim(), "D and ", mat2.dim(), "D");
  if (mat1.size(1) == mat2.size(0)) {
    // Resize like CPU's meta function; a shape mismatch is left to the CPU
    // kernel below, which reports it.
    at::native::resize_output(out, {mat1.size(0), mat2.size(1)});
  }
  at::assert_no_partial_overlap(out, self);  // CPU checks only the bias operand
  ensure_host_current(self);
  ensure_host_current(mat1);
  ensure_host_current(mat2);
  auto self_cpu = cpu_alias(self);
  auto mat1_cpu = cpu_alias(mat1);
  auto mat2_cpu = cpu_alias(mat2);
  auto out_cpu = cpu_alias(out);
  at::_ops::addmm_out::call(
      self_cpu, mat1_cpu, mat2_cpu, beta, alpha, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor& bmm_out_xdna(
    const at::Tensor& self,
    const at::Tensor& mat2,
    at::Tensor& out) {
  ScopedMappedCpu mapped_phase("aten::bmm.out");
  TORCH_CHECK(
      self.dim() == 3 && mat2.dim() == 3,
      "batch1 and batch2 must be 3D tensors, got ", self.dim(), "D and ",
      mat2.dim(), "D");
  if (self.size(0) == mat2.size(0) && self.size(2) == mat2.size(1)) {
    at::native::resize_output(out, {self.size(0), self.size(1), mat2.size(2)});
  }
  ensure_host_current(self);
  ensure_host_current(mat2);
  auto self_cpu = cpu_alias(self);
  auto mat2_cpu = cpu_alias(mat2);
  auto out_cpu = cpu_alias(out);
  at::_ops::bmm_out::call(self_cpu, mat2_cpu, out_cpu);
  mark_host_dirty(out);
  return out;
}

// Fast layout ops.  ATen's CPU cat / nearest-upsample kernels run far below
// memory bandwidth on this mapped memory, so the common contiguous cases are
// plain OpenMP copy loops.  Widths come from g_host_threads, never a global
// omp_set_num_threads.
int layout_threads(size_t bytes) {
  if (bytes < (1u << 20)) return 1;
  const int n = g_host_threads.load(std::memory_order_relaxed);
  return n > 0 ? n : 1;
}

// Concatenate contiguous tensors along `dim`: for each outer index every
// source contributes one contiguous block.
void cat_contiguous_blocks(
    const std::vector<const char*>& src,
    const std::vector<int64_t>& block_bytes,
    char* dst,
    int64_t outer,
    int64_t out_block_bytes) {
  const int64_t n = static_cast<int64_t>(src.size());
  std::vector<int64_t> off(static_cast<size_t>(n));
  int64_t acc = 0;
  for (int64_t i = 0; i < n; ++i) {
    off[static_cast<size_t>(i)] = acc;
    acc += block_bytes[static_cast<size_t>(i)];
  }
  const int nt = layout_threads(static_cast<size_t>(outer * out_block_bytes));
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static)
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t i = 0; i < n; ++i) {
      const size_t bi = static_cast<size_t>(i);
      std::memcpy(
          dst + o * out_block_bytes + off[bi],
          src[bi] + o * block_bytes[bi],
          static_cast<size_t>(block_bytes[bi]));
    }
  }
}

template <typename T>
void upsample2x_nchw(const T* in, T* out, int64_t planes, int64_t h, int64_t w) {
  const int nt = layout_threads(static_cast<size_t>(planes * h * w * 4 * sizeof(T)));
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static)
  for (int64_t p = 0; p < planes; ++p) {
    for (int64_t y = 0; y < h; ++y) {
      const T* src = in + (p * h + y) * w;
      T* row0 = out + (p * h + y) * 2 * (2 * w);
      for (int64_t x = 0; x < w; ++x) {
        row0[2 * x] = src[x];
        row0[2 * x + 1] = src[x];
      }
      std::memcpy(row0 + 2 * w, row0, static_cast<size_t>(2 * w) * sizeof(T));
    }
  }
}

template <typename T>
void upsample2x_nhwc(const T* in, T* out, int64_t n, int64_t c, int64_t h, int64_t w) {
  const int nt = layout_threads(static_cast<size_t>(n * c * h * w * 4 * sizeof(T)));
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static)
  for (int64_t b = 0; b < n; ++b) {
    for (int64_t y = 0; y < h; ++y) {
      for (int64_t x = 0; x < w; ++x) {
        const T* src = in + ((b * h + y) * w + x) * c;
        T* d00 = out + ((b * 2 * h + 2 * y) * 2 * w + 2 * x) * c;
        std::memcpy(d00, src, static_cast<size_t>(c) * sizeof(T));
        std::memcpy(d00 + c, src, static_cast<size_t>(c) * sizeof(T));
        std::memcpy(d00 + 2 * w * c, src, static_cast<size_t>(c) * sizeof(T));
        std::memcpy(d00 + (2 * w + 1) * c, src, static_cast<size_t>(c) * sizeof(T));
      }
    }
  }
}

// Sum of each 2x2 block in fp32, starting from 0 and in raster order like
// ATen's accumulation (bit-exact for fp32; bf16 rounds once at the end).
template <typename T>
void upsample2x_backward_nchw(const T* go, T* gi, int64_t planes, int64_t h, int64_t w) {
  const int nt = layout_threads(static_cast<size_t>(planes * h * w * 4 * sizeof(T)));
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static)
  for (int64_t p = 0; p < planes; ++p) {
    for (int64_t y = 0; y < h; ++y) {
      const T* r0 = go + (p * h + y) * 2 * (2 * w);
      const T* r1 = r0 + 2 * w;
      T* dst = gi + (p * h + y) * w;
      for (int64_t x = 0; x < w; ++x) {
        float acc = 0.f;
        acc += static_cast<float>(r0[2 * x]);
        acc += static_cast<float>(r0[2 * x + 1]);
        acc += static_cast<float>(r1[2 * x]);
        acc += static_cast<float>(r1[2 * x + 1]);
        dst[x] = static_cast<T>(acc);
      }
    }
  }
}

template <typename T>
void upsample2x_backward_nhwc(const T* go, T* gi, int64_t n, int64_t c, int64_t h, int64_t w) {
  const int nt = layout_threads(static_cast<size_t>(n * c * h * w * 4 * sizeof(T)));
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static)
  for (int64_t b = 0; b < n; ++b) {
    for (int64_t y = 0; y < h; ++y) {
      for (int64_t x = 0; x < w; ++x) {
        const T* p00 = go + ((b * 2 * h + 2 * y) * 2 * w + 2 * x) * c;
        const T* p01 = p00 + c;
        const T* p10 = p00 + 2 * w * c;
        const T* p11 = p10 + c;
        T* dst = gi + ((b * h + y) * w + x) * c;
        for (int64_t k = 0; k < c; ++k) {
          float acc = 0.f;
          acc += static_cast<float>(p00[k]);
          acc += static_cast<float>(p01[k]);
          acc += static_cast<float>(p10[k]);
          acc += static_cast<float>(p11[k]);
          dst[k] = static_cast<T>(acc);
        }
      }
    }
  }
}

// Exact-2x nearest resize of bf16/fp32 4-D tensors in NCHW or NHWC memory
// order; anything else returns false and keeps the ATen path.
bool nearest2x_scales_ok(std::optional<double> sh, std::optional<double> sw) {
  return (!sh || *sh == 2.0) && (!sw || *sw == 2.0);
}

enum class Layout2x { None, Nchw, Nhwc };

Layout2x layout_2x(const at::Tensor& a, const at::Tensor& b) {
  if (a.is_contiguous() && b.is_contiguous()) return Layout2x::Nchw;
  if (a.is_contiguous(at::MemoryFormat::ChannelsLast) &&
      b.is_contiguous(at::MemoryFormat::ChannelsLast)) {
    return Layout2x::Nhwc;
  }
  return Layout2x::None;
}

bool upsample2x_dtype_ok(at::ScalarType t) {
  return t == at::ScalarType::BFloat16 || t == at::ScalarType::Float;
}

// cat along the channels of contiguous bf16 NCHW tensors as a lazy value, or
// an undefined tensor when it must be eager.  A conv3x3w packs it straight
// from the inputs (lab04's U-Net decoder: cat -> upsample -> conv), so the
// concatenation is written only if something else reads it.
at::Tensor lazy_cat(const at::ITensorListRef& tensors, int64_t dim) {
  if (!lazy_pointwise_enabled() || tensors.size() < 2) return {};
  const auto first = *tensors.begin();
  if (first.dim() != 4 || c10::maybe_wrap_dim(dim, 4) != 1) return {};
  std::vector<XdnaLazySegment> segments;
  int64_t channels = 0;
  for (const auto& t : tensors) {
    if (t.device().type() != kXdnaType || !lazy_layout_ok(t) || t.size(0) != first.size(0) ||
        t.size(2) != first.size(2) || t.size(3) != first.size(3)) {
      return {};
    }
    if (virtual_value_of(t)) {
      auto value = consumable_value_of(t);
      if (!value) return {};
      const auto own = segments_of(t, *value);
      segments.insert(segments.end(), own.begin(), own.end());
    } else {
      segments.push_back(plain_segment(t));
    }
    channels += t.size(1);
  }
  auto out = empty_memory_format(
      {first.sym_size(0), c10::SymInt(channels), first.sym_size(2), first.sym_size(3)},
      at::ScalarType::BFloat16, at::Layout::Strided, c10::Device(kXdnaType, 0), false,
      at::MemoryFormat::Contiguous);
  auto value = std::make_shared<XdnaVirtualValue>();
  value->segments = std::move(segments);
  set_virtual_value(out, std::move(value));
  return out;
}

// pow(x, 2) / pow(x, 1) of a composite stays lazy (x * x as eager rounds it;
// x * 1 is x); anything else is ATen's CPU kernel.
at::Tensor& pow_scalar_out_xdna(const at::Tensor& self, const at::Scalar& exponent, at::Tensor& out) {
  if (!exponent.isComplex() && (exponent.equal(2) || exponent.equal(1)) &&
      lazy_elementwise(exponent.equal(2) ? kEwSquare : kEwMulScalar, 1.f, self, at::Tensor(), out)) {
    return out;
  }
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::pow_Tensor_Scalar_out>::call(
      self, exponent, out);
}

at::Tensor sum_xdna(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  if (auto out = fused_full_reduction(self, dtype, false)) return *out;
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::sum>::call(self, dtype);
}

at::Tensor mean_xdna(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  if (auto out = fused_full_reduction(self, dtype, true)) return *out;
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::mean>::call(self, dtype);
}

at::Tensor cat_xdna(
    const at::ITensorListRef& tensors,
    int64_t dim) {
  if (auto out = lazy_cat(tensors, dim); out.defined()) return out;
  ScopedMappedCpu mapped_phase("aten::cat");
  TORCH_CHECK(tensors.size() > 0, "XDNA cat expects at least one tensor");
  const auto first = *tensors.begin();
  TORCH_CHECK(
      first.device().type() == kXdnaType,
      "XDNA cat expects XDNA tensors");
  // Mixed dtypes promote like CPU torch.cat (autocast: BF16 activations next to
  // an FP32 input).  Autograd casts the gradient back to each input's dtype.
  at::ScalarType common = first.scalar_type();
  bool mixed = false;
  for (const auto& tensor : tensors) {
    if (tensor.scalar_type() != common) {
      common = at::promoteTypes(common, tensor.scalar_type());
      mixed = true;
    }
  }
  if (mixed) {
    std::vector<at::Tensor> converted;
    for (const auto& tensor : tensors) {
      converted.push_back(
          tensor.scalar_type() == common ? tensor : tensor.to(common));
    }
    return cat_xdna(at::ITensorListRef(converted), dim);
  }
  const int64_t ndim = first.dim();
  dim = c10::maybe_wrap_dim(dim, ndim);
  const auto dtype = first.scalar_type();

  std::vector<c10::SymInt> out_shape(
      first.sym_sizes().begin(), first.sym_sizes().end());
  out_shape[static_cast<size_t>(dim)] = 0;

  for (const auto& tensor : tensors) {
    TORCH_CHECK(
        tensor.device().type() == kXdnaType,
        "XDNA cat expects all tensors on xdna");
    TORCH_CHECK(
        tensor.dim() == ndim && tensor.scalar_type() == dtype,
        "XDNA cat currently requires matching rank and dtype");
    for (int64_t d = 0; d < ndim; ++d) {
      if (d != dim) {
        TORCH_CHECK(
            tensor.sym_size(d) == first.sym_size(d),
            "XDNA cat size mismatch");
      }
    }
    out_shape[static_cast<size_t>(dim)] =
        out_shape[static_cast<size_t>(dim)] + tensor.sym_size(dim);
  }

  bool preserve_channels_last = ndim == 4;
  if (preserve_channels_last) {
    preserve_channels_last = false;
    for (const auto& tensor : tensors) {
      if (tensor.is_contiguous(at::MemoryFormat::ChannelsLast)) {
        preserve_channels_last = true;
        break;
      }
    }
  }
  auto out = preserve_channels_last
      ? empty_memory_format(
            out_shape,
            dtype,
            at::Layout::Strided,
            c10::Device(kXdnaType, 0),
            false,
            at::MemoryFormat::ChannelsLast)
      : xdna_empty_like_shape(out_shape, dtype);

  bool fast_cat = out.is_contiguous();
  for (const auto& tensor : tensors) {
    fast_cat = fast_cat && tensor.is_contiguous();
  }
  // Flattened lazy NCHW values (x.clone().view(B, -1), as a perceptual loss
  // concatenates feature maps): a FlatCat value, its pieces read from their
  // sources when it is reduced or written.  A piece is lazy only when its
  // slice starts, and the output row spans, whole H x W planes of it (the
  // planes write_composite_into writes).
  if (fast_cat && ndim == 2 && dim == 1 && dtype == at::ScalarType::BFloat16) {
    const int64_t total = out.size(1);
    auto lazy_flat = [&](const at::Tensor& t, int64_t off) -> std::shared_ptr<XdnaVirtualValue> {
      auto v = virtual_value_of(t);
      if (!v || v->sizes.size() != 4 || v->sizes[0] != t.size(0) || t.storage_offset() != v->storage_offset ||
          v->strides != std::vector<int64_t>{v->sizes[1] * v->sizes[2] * v->sizes[3], v->sizes[2] * v->sizes[3],
                                             v->sizes[3], 1} ||
          v->dtype != t.dtype()) {
        return nullptr;
      }
      const int64_t hw = v->sizes[2] * v->sizes[3];
      if (v->sizes[1] * hw != t.size(1) || total % hw != 0 || off % hw != 0) return nullptr;
      return v;
    };
    bool any = false;
    int64_t off = 0;
    for (const auto& t : tensors) {
      any = any || lazy_flat(t, off) != nullptr;
      off += t.size(1);
    }
    if (any) {
      // Lazy: a reduction or elementwise chain reads the pieces (run_ew).
      auto value = std::make_shared<XdnaVirtualValue>();
      value->composite = Composite::FlatCat;
      off = 0;
      for (const auto& t : tensors) {
        auto v = lazy_flat(t, off);
        off += t.size(1);
        auto piece = v ? t.as_strided(v->sizes, v->strides, v->storage_offset)
                       : t.view({t.size(0), t.size(1), 1, 1});
        value->operands.push_back(operand_of(piece));
      }
      set_lazy_out(out, std::move(value));
      return out;
    }
  }
  if (fast_cat) {
    std::vector<const char*> src;
    std::vector<int64_t> block_bytes;
    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t d = 0; d < dim; ++d) outer *= first.size(d);
    for (int64_t d = dim + 1; d < ndim; ++d) inner *= first.size(d);
    const int64_t esz = static_cast<int64_t>(first.element_size());
    int64_t out_block_bytes = 0;
    for (const auto& tensor : tensors) {
      ensure_host_current(tensor);
      const int64_t bytes = tensor.size(dim) * inner * esz;
      if (bytes == 0) continue;
      src.push_back(static_cast<const char*>(cpu_alias(tensor).const_data_ptr()));
      block_bytes.push_back(bytes);
      out_block_bytes += bytes;
    }
    if (outer > 0 && out_block_bytes > 0) {
      cat_contiguous_blocks(
          src, block_bytes, static_cast<char*>(cpu_alias(out).data_ptr()),
          outer, out_block_bytes);
    }
    mark_host_dirty(out);
    return out;
  }

  auto out_cpu = cpu_alias(out);
  int64_t offset = 0;
  for (const auto& tensor : tensors) {
    ensure_host_current(tensor);
    auto src_cpu = cpu_alias(tensor);
    const int64_t length = tensor.size(dim);
    out_cpu.narrow(dim, offset, length).copy_(src_cpu);
    offset += length;
  }
  mark_host_dirty(out);
  return out;
}

// Nearest 2x upsample of a contiguous bf16 NCHW tensor as a lazy value, or an
// undefined tensor when it must be eager.  Every segment of a lazy input gets
// the factor; a conv3x3w packs it from the small source.
at::Tensor lazy_upsample2x(
    const at::Tensor& self, c10::SymIntArrayRef output_size, std::optional<double> scales_h,
    std::optional<double> scales_w) {
  if (!lazy_pointwise_enabled() || !lazy_layout_ok(self) || output_size.size() != 2 ||
      output_size[0] != 2 * self.size(2) || output_size[1] != 2 * self.size(3) ||
      !nearest2x_scales_ok(scales_h, scales_w)) {
    return {};
  }
  std::vector<XdnaLazySegment> segments;
  if (virtual_value_of(self)) {
    auto value = consumable_value_of(self);
    if (!value) return {};
    segments = segments_of(self, *value);
  } else {
    segments.push_back(plain_segment(self));
  }
  for (auto& seg : segments) {
    if (seg.dy || seg.dx) return {};  // the shift is in source pixels
    seg.up *= 2;
  }
  auto out = empty_memory_format(
      {self.sym_size(0), self.sym_size(1), output_size[0], output_size[1]},
      at::ScalarType::BFloat16, at::Layout::Strided, c10::Device(kXdnaType, 0), false,
      at::MemoryFormat::Contiguous);
  auto value = std::make_shared<XdnaVirtualValue>();
  value->segments = std::move(segments);
  set_virtual_value(out, std::move(value));
  return out;
}

// Stage 7b: 2x2 / stride 2 max-pool of a tensor in conv rows (a conv output,
// or a lazy pointwise of one, e.g. bias + ReLU): the pooled values go to
// host rows the next conv reads directly, no NCHW unpack of the input.  The
// indices are a deferred host job (ATen's flat indices), dropped unread when
// only the rows backward below uses the pool: it finds each window's argmax
// again from the same input.
bool maxpool2x2_args(at::IntArrayRef kernel, at::IntArrayRef stride, at::IntArrayRef padding,
                     at::IntArrayRef dilation, bool ceil_mode) {
  auto all = [](at::IntArrayRef v, int64_t want) {
    return std::all_of(v.begin(), v.end(), [&](int64_t e) { return e == want; });
  };
  return kernel.size() == 2 && all(kernel, 2) && (stride.empty() || (stride.size() == 2 && all(stride, 2))) &&
      all(padding, 0) && all(dilation, 1) && !ceil_mode;
}

std::optional<RowsOperand> maxpool_rows_input(const at::Tensor& self) {
  if (!conv_rows_enabled() || self.dim() != 4 || self.size(2) % 2 != 0 || self.size(3) % 2 != 0) {
    return std::nullopt;
  }
  auto x = rows_operand(self);
  if (!x || (x->seg && x->seg->up != 1)) return std::nullopt;
  return x;
}

std::tuple<at::Tensor, at::Tensor> max_pool2d_with_indices_xdna(
    const at::Tensor& self, at::IntArrayRef kernel_size, at::IntArrayRef stride,
    at::IntArrayRef padding, at::IntArrayRef dilation, bool ceil_mode) {
  if (maxpool2x2_args(kernel_size, stride, padding, dilation, ceil_mode)) {
    if (auto x = maxpool_rows_input(self)) {
      ScopedMappedCpu mapped_phase("aten::max_pool2d_with_indices.rows");
      const int64_t B = self.size(0), C = self.size(1), H = self.size(2), W = self.size(3);
      uint16_t* base = nullptr;
      auto out = new_rows_tensor({B, C, H / 2, W / 2}, grid_for(B, H / 2, W / 2), &base);
      const auto gi = rows_geom(self, *x->rows);
      const auto go = rows_geom(out, *rows_of(out));
      const auto rx = rows_ref(*x->rows), ry = rows_ref(*rows_of(out));
      std::vector<float> scale = x->seg ? x->seg->scale : std::vector<float>{};
      std::vector<float> shift = x->seg ? x->seg->shift : std::vector<float>{};
      const int act = x->seg ? int(x->seg->act) : 0;
      const float slope = x->seg ? x->seg->slope : 0.f;
      xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
      xdna_rows_maxpool2x2_bf16(&gi, &rx, opt_data(scale), opt_data(shift), act, slope, &go, 0, &ry,
                                nullptr, nullptr, nullptr);
      g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
      auto idx = empty_memory_format({c10::SymInt(B), c10::SymInt(C), c10::SymInt(H / 2), c10::SymInt(W / 2)},
                                     at::ScalarType::Long, at::Layout::Strided, c10::Device(kXdnaType, 0),
                                     false, at::MemoryFormat::Contiguous);
      auto* ip = static_cast<int64_t*>(cpu_alias_unchecked(idx).data_ptr());
      // The job keeps the input's rows and pointwise alive (immutable).
      auto job = std::make_shared<DeferredHostJob>(
          [keep = x->keep, rows = x->rows, gi, go, rx, scale = std::move(scale), shift = std::move(shift),
           act, slope, ip]() {
            xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
            xdna_rows_maxpool2x2_bf16(&gi, &rx, opt_data(scale), opt_data(shift), act, slope, &go, 1,
                                      nullptr, ip, nullptr, nullptr);
          });
      set_pending_host_write(idx, job);
      return std::make_tuple(out, idx);
    }
  }
  ScopedMappedCpu mapped_phase("aten::max_pool2d_with_indices");
  ensure_host_current(self);
  AdoptHostAllocations adopt;
  auto [o, i] = at::_ops::max_pool2d_with_indices::call(cpu_alias(self), kernel_size, stride, padding,
                                                        dilation, ceil_mode);
  return std::make_tuple(adopt_or_copy(o), adopt_or_copy(i));
}

at::Tensor max_pool2d_with_indices_backward_xdna(
    const at::Tensor& grad_output, const at::Tensor& self, at::IntArrayRef kernel_size,
    at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, bool ceil_mode,
    const at::Tensor& indices) {
  if (maxpool2x2_args(kernel_size, stride, padding, dilation, ceil_mode)) {
    auto x = maxpool_rows_input(self);
    auto g = x ? rows_operand(grad_output) : std::nullopt;
    if (x && g && !g->seg) {
      ScopedMappedCpu mapped_phase("aten::max_pool2d_with_indices_backward.rows");
      uint16_t* base = nullptr;
      auto gi_t = new_rows_tensor(self.sizes(), *x->rows, &base);
      const auto gi = rows_geom(self, *x->rows);
      const auto go = rows_geom(grad_output, *g->rows);
      const auto rx = rows_ref(*x->rows), rg = rows_ref(*g->rows), rd = rows_ref(*rows_of(gi_t));
      xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
      xdna_rows_maxpool2x2_bf16(&gi, &rx, x->seg ? opt_data(x->seg->scale) : nullptr,
                                x->seg ? opt_data(x->seg->shift) : nullptr,
                                x->seg ? int(x->seg->act) : 0, x->seg ? x->seg->slope : 0.f, &go, 2,
                                nullptr, nullptr, &rg, &rd);
      g_lazy_consumed.fetch_add(2, std::memory_order_relaxed);
      return gi_t;
    }
  }
  ScopedMappedCpu mapped_phase("aten::max_pool2d_with_indices_backward");
  ensure_host_current(grad_output);
  ensure_host_current(self);
  ensure_host_current(indices);
  AdoptHostAllocations adopt;
  return adopt_or_copy(at::_ops::max_pool2d_with_indices_backward::call(
      cpu_alias(grad_output), cpu_alias(self), kernel_size, stride, padding, dilation, ceil_mode,
      cpu_alias(indices)));
}

at::Tensor upsample_nearest2d_xdna(
    const at::Tensor& self,
    c10::SymIntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  if (auto out = lazy_upsample2x(self, output_size, scales_h, scales_w); out.defined()) {
    return out;
  }
  ScopedMappedCpu mapped_phase("aten::upsample_nearest2d");
  TORCH_CHECK(
      self.dim() == 4 && output_size.size() == 2,
      "XDNA upsample_nearest2d expects NCHW input and 2-D output size");
  std::vector<c10::SymInt> shape = {
      self.sym_size(0),
      self.sym_size(1),
      output_size[0],
      output_size[1],
  };
  auto out =
      self.is_contiguous(at::MemoryFormat::ChannelsLast)
      ? empty_memory_format(
            shape,
            self.scalar_type(),
            at::Layout::Strided,
            c10::Device(kXdnaType, 0),
            false,
            at::MemoryFormat::ChannelsLast)
      : xdna_empty_like_shape(shape, self.scalar_type());
  std::array<int64_t, 2> output_size_i = {
      output_size[0].guard_int(__FILE__, __LINE__),
      output_size[1].guard_int(__FILE__, __LINE__),
  };

  ensure_host_current(self);
  auto in_cpu = cpu_alias(self);
  auto out_cpu = cpu_alias(out);
  if (upsample2x_dtype_ok(self.scalar_type()) && self.numel() > 0 &&
      output_size_i[0] == 2 * self.size(2) &&
      output_size_i[1] == 2 * self.size(3) &&
      nearest2x_scales_ok(scales_h, scales_w)) {
    const Layout2x lay = layout_2x(self, out);
    const int64_t n = self.size(0), c = self.size(1), h = self.size(2), w = self.size(3);
    if (lay != Layout2x::None) {
      const bool bf = self.scalar_type() == at::ScalarType::BFloat16;
      const void* ip = in_cpu.const_data_ptr();
      void* op = out_cpu.data_ptr();
      if (lay == Layout2x::Nchw) {
        if (bf) upsample2x_nchw(static_cast<const uint16_t*>(ip), static_cast<uint16_t*>(op), n * c, h, w);
        else upsample2x_nchw(static_cast<const uint32_t*>(ip), static_cast<uint32_t*>(op), n * c, h, w);
      } else {
        if (bf) upsample2x_nhwc(static_cast<const uint16_t*>(ip), static_cast<uint16_t*>(op), n, c, h, w);
        else upsample2x_nhwc(static_cast<const uint32_t*>(ip), static_cast<uint32_t*>(op), n, c, h, w);
      }
      mark_host_dirty(out);
      return out;
    }
  }
  at::upsample_nearest2d_out(
      out_cpu, in_cpu, output_size_i, scales_h, scales_w);
  mark_host_dirty(out);
  return out;
}

// The gradient of a nearest 2x upsample when it is still in conv rows (the
// input-gradient conv of the conv that read the upsample): the sum stays in
// rows on the half-size grid, where the next input-gradient conv packs it.
at::Tensor rows_upsample2x_backward(
    const at::Tensor& grad_output, c10::SymIntArrayRef output_size, c10::SymIntArrayRef input_size,
    std::optional<double> scales_h, std::optional<double> scales_w) {
  if (!conv_rows_enabled() || input_size.size() != 4 || output_size.size() != 2 ||
      grad_output.dim() != 4 || !nearest2x_scales_ok(scales_h, scales_w)) {
    return {};
  }
  std::array<int64_t, 4> in{};
  for (int i = 0; i < 4; ++i) in[i] = input_size[i].guard_int(__FILE__, __LINE__);
  if (output_size[0] != 2 * in[2] || output_size[1] != 2 * in[3] ||
      grad_output.sizes() != at::IntArrayRef({in[0], in[1], 2 * in[2], 2 * in[3]})) {
    return {};
  }
  auto g = rows_operand(grad_output);
  if (!g || g->seg) return {};
  const auto small = grid_for(in[0], in[2], in[3]);
  ScopedMappedCpu mapped_phase("aten::upsample_nearest2d_backward.rows");
  uint16_t* base = nullptr;
  auto out = new_rows_tensor(at::IntArrayRef(in), small, &base);
  const auto gb = rows_geom(grad_output, *g->rows);
  XdnaRowsGeom gs{int(in[0]), int(in[1]), int(in[2]), int(in[3]), int(small.strips),
                  int(small.strip_out), int(small.wp)};
  const auto rgo = rows_ref(*g->rows), rgi = rows_ref(*rows_of(out));
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  xdna_rows_upsample2x_backward_bf16(&gb, &rgo, &gs, &rgi);
  g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
  return out;
}

at::Tensor upsample_nearest2d_backward_xdna(
    const at::Tensor& grad_output,
    c10::SymIntArrayRef output_size,
    c10::SymIntArrayRef input_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  if (auto out = rows_upsample2x_backward(grad_output, output_size, input_size, scales_h, scales_w);
      out.defined()) {
    return out;
  }
  ScopedMappedCpu mapped_phase("aten::upsample_nearest2d_backward");
  TORCH_CHECK(
      input_size.size() == 4,
      "XDNA upsample_nearest2d_backward expects 4-D input size");
  ensure_host_current(grad_output);
  auto out =
      grad_output.is_contiguous(at::MemoryFormat::ChannelsLast)
      ? empty_memory_format(
            input_size,
            grad_output.scalar_type(),
            at::Layout::Strided,
            c10::Device(kXdnaType, 0),
            false,
            at::MemoryFormat::ChannelsLast)
      : xdna_empty_like_shape(input_size, grad_output.scalar_type());
  auto go_cpu = cpu_alias(grad_output);
  auto out_cpu = cpu_alias(out);
  std::array<int64_t, 2> output_size_i = {
      output_size[0].guard_int(__FILE__, __LINE__),
      output_size[1].guard_int(__FILE__, __LINE__),
  };
  std::array<int64_t, 4> input_size_i = {
      input_size[0].guard_int(__FILE__, __LINE__),
      input_size[1].guard_int(__FILE__, __LINE__),
      input_size[2].guard_int(__FILE__, __LINE__),
      input_size[3].guard_int(__FILE__, __LINE__),
  };
  if (upsample2x_dtype_ok(grad_output.scalar_type()) && grad_output.numel() > 0 &&
      grad_output.dim() == 4 &&
      output_size_i[0] == 2 * input_size_i[2] &&
      output_size_i[1] == 2 * input_size_i[3] &&
      grad_output.size(2) == output_size_i[0] &&
      grad_output.size(3) == output_size_i[1] &&
      grad_output.size(0) == input_size_i[0] &&
      grad_output.size(1) == input_size_i[1] &&
      nearest2x_scales_ok(scales_h, scales_w)) {
    const Layout2x lay = layout_2x(grad_output, out);
    const int64_t n = input_size_i[0], c = input_size_i[1];
    const int64_t h = input_size_i[2], w = input_size_i[3];
    if (lay != Layout2x::None) {
      const bool bf = grad_output.scalar_type() == at::ScalarType::BFloat16;
      const void* ip = go_cpu.const_data_ptr();
      void* op = out_cpu.data_ptr();
      using BF = c10::BFloat16;
      if (lay == Layout2x::Nchw) {
        if (bf) upsample2x_backward_nchw(static_cast<const BF*>(ip), static_cast<BF*>(op), n * c, h, w);
        else upsample2x_backward_nchw(static_cast<const float*>(ip), static_cast<float*>(op), n * c, h, w);
      } else {
        if (bf) upsample2x_backward_nhwc(static_cast<const BF*>(ip), static_cast<BF*>(op), n, c, h, w);
        else upsample2x_backward_nhwc(static_cast<const float*>(ip), static_cast<float*>(op), n, c, h, w);
      }
      mark_host_dirty(out);
      return out;
    }
  }
  at::upsample_nearest2d_backward_out(
      out_cpu, go_cpu, output_size_i, input_size_i, scales_h, scales_w);
  mark_host_dirty(out);
  return out;
}


std::optional<at::Tensor> optional_cpu_alias_xdna(
    const std::optional<at::Tensor>& tensor) {
  if (!tensor.has_value() || !tensor->defined()) {
    return std::nullopt;
  }
  ensure_host_current(*tensor);
  return cpu_alias(*tensor);
}

// PyTorch's CPU batch-norm out= kernels pick the memory format from the strides:
// a transposed (permuted) view can look channels-last without being it, and the
// kernel then reads with the wrong indexing (wrong, run-to-run varying results).
// Inputs that are neither contiguous nor channels-last contiguous are made
// contiguous first.
at::Tensor batch_norm_layout_safe(const at::Tensor& t) {
  if (t.is_contiguous()) return t;
  if (t.dim() == 4 && t.is_contiguous(at::MemoryFormat::ChannelsLast)) return t;
  return t.contiguous();
}

// Mixed-precision BatchNorm (autocast: BF16 activations, FP32 affine weights and
// running stats).  CPU keeps the saved statistics and the weight/bias gradients
// in the *parameter* dtype and only the activation in the input dtype; the out=
// kernels reject buffers of any other dtype.  Parameter dtype = weight, else the
// running statistics, else the input.
at::ScalarType batch_norm_param_dtype(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& running_mean) {
  if (weight.has_value() && weight->defined()) return weight->scalar_type();
  if (running_mean.has_value() && running_mean->defined()) {
    return running_mean->scalar_type();
  }
  return input.scalar_type();
}

// Training BatchNorm2d on contiguous NCHW bf16: the statistics now (one read
// pass, the region kernel's math), the output as a lazy affine value that the
// next LeakyReLU and conv3x3w fold in.  nullopt: not eligible, run eagerly.
std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> lazy_batch_norm_training(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_var,
    bool training,
    double momentum,
    double eps) {
  auto per_channel = [&](const std::optional<at::Tensor>& t) {
    return !t.has_value() || !t->defined() ||
        (t->device().type() == kXdnaType && t->scalar_type() == at::ScalarType::BFloat16 &&
         t->is_contiguous() && t->dim() == 1 && t->size(0) == input.size(1));
  };
  const bool has_rm = running_mean.has_value() && running_mean->defined();
  const bool has_rv = running_var.has_value() && running_var->defined();
  if (!lazy_pointwise_enabled() || !training || input.dim() != 4 ||
      input.scalar_type() != at::ScalarType::BFloat16 || !input.is_contiguous() ||
      input.numel() == 0 || input.numel() / input.size(1) <= 1 || has_rm != has_rv ||
      !per_channel(weight) || !per_channel(bias) || !per_channel(running_mean) ||
      !per_channel(running_var)) {
    return std::nullopt;
  }
  // A lazy input only when it is a conv output kept in rows with the
  // statistics its conv summed: the output then reads the rows (stage 4).
  auto stats = channel_stats_of(input);
  if (stats && stats->sum.empty()) stats = nullptr;  // a gradient's sums, not the values'
  if (virtual_value_of(input) && !(rows_of(input) && stats)) return std::nullopt;
  auto out = xdna_empty_like_layout(input);
  if (!out.is_contiguous()) return std::nullopt;
  ScopedMappedCpu mapped_phase("aten::native_batch_norm.lazy");
  const int64_t N = input.size(0), C = input.size(1), HW = input.size(2) * input.size(3);
  if (!stats) ensure_host_current(input);
  auto bf16_in = [](const std::optional<at::Tensor>& t) -> const uint16_t* {
    if (!t.has_value() || !t->defined()) return nullptr;
    ensure_host_current(*t);
    return static_cast<const uint16_t*>(t->const_data_ptr());
  };
  const uint16_t* pw = bf16_in(weight);
  const uint16_t* pb = bf16_in(bias);
  uint16_t* prm = has_rm ? const_cast<uint16_t*>(bf16_in(running_mean)) : nullptr;
  uint16_t* prv = has_rv ? const_cast<uint16_t*>(bf16_in(running_var)) : nullptr;
  std::vector<float> mean(C), invstd(C), var(C);
  if (stats) {
    // The conv that wrote the input summed it while unpacking (no read pass).
    for (int64_t c = 0; c < C; ++c) {
      const double m = stats->sum[c] / stats->count;
      mean[c] = float(m);
      var[c] = float(std::max(0.0, stats->sumsq[c] / stats->count - m * m));
    }
    g_bn_stats_reused.fetch_add(1, std::memory_order_relaxed);
  } else {
    xdna_region_bn_stats_bf16(
        static_cast<const uint16_t*>(input.const_data_ptr()), nullptr, nullptr, mean.data(),
        invstd.data(), var.data(), N, C, HW, float(eps), 0.f, 0,
        std::max(1, at::get_num_threads()));
  }
  // Match ATen's CPU kernel for bf16 parameters (checked bit for bit): it keeps
  // mean and biased variance as bf16, derives invstd from the bf16 variance,
  // transforms with these saved values, and updates the running mean in bf16
  // arithmetic.
  // TODO: the running variance can still differ from ATen by one bf16 step (its
  // rounding order is not reproduced).  It only affects eval mode.  Revisit if
  // eval results must match eager exactly.
  auto bf = [](float v) { return float(c10::BFloat16(v)); };
  const float mom = bf(float(momentum));
  const double M = double(N) * double(HW);
  for (int64_t c = 0; c < C; ++c) {
    mean[c] = bf(mean[c]);
    var[c] = bf(var[c]);
    invstd[c] = bf(1.0f / std::sqrt(var[c] + float(eps)));
    if (has_rm) {
      const float rm = float(c10::BFloat16(prm[c], c10::BFloat16::from_bits()));
      const float rv = float(c10::BFloat16(prv[c], c10::BFloat16::from_bits()));
      const float unbiased = M > 1.0 ? float(double(var[c]) * M / (M - 1.0)) : var[c];
      prm[c] = c10::BFloat16(bf(bf(mom * mean[c]) + bf(bf(1.0f - mom) * rm))).x;
      prv[c] = c10::BFloat16(bf(bf(mom * unbiased) + bf(bf(1.0f - mom) * rv))).x;
    }
  }
  if (has_rm) {
    mark_host_dirty(*running_mean);
    mark_host_dirty(*running_var);
  }
  const bool coef = stats && stats->coef_mean.size() == size_t(C) && stats->coef_invstd.size() == size_t(C);
  if (coef) {
    mean.assign(stats->coef_mean.begin(), stats->coef_mean.end());
    invstd.assign(stats->coef_invstd.begin(), stats->coef_invstd.end());
  }
  const auto stat_dtype = batch_norm_param_dtype(input, weight, running_mean);
  auto save_mean = xdna_empty_like_shape(std::vector<c10::SymInt>{c10::SymInt(C)}, stat_dtype);
  auto save_invstd = xdna_empty_like_shape(std::vector<c10::SymInt>{c10::SymInt(C)}, stat_dtype);
  cpu_alias(save_mean).copy_(at::from_blob(mean.data(), {C}, at::kFloat));
  cpu_alias(save_invstd).copy_(at::from_blob(invstd.data(), {C}, at::kFloat));
  mark_host_dirty(save_mean);
  mark_host_dirty(save_invstd);
  if (coef) {
    auto exact = std::make_shared<XdnaChannelStats>();
    exact->coef_mean = mean;
    exact->coef_invstd = invstd;
    attach_channel_stats(save_mean, std::move(exact));
  }

  // ATen's affine: alpha = invstd * weight, beta = bias - mean * alpha, in fp32.
  auto value = std::make_shared<XdnaVirtualValue>();
  value->segments.push_back(plain_segment(input));
  auto& seg = value->segments[0];
  seg.scale.resize(C);
  seg.shift.resize(C);
  for (int64_t c = 0; c < C; ++c) {
    const float w = pw ? float(c10::BFloat16(pw[c], c10::BFloat16::from_bits())) : 1.0f;
    const float b = pb ? float(c10::BFloat16(pb[c], c10::BFloat16::from_bits())) : 0.0f;
    seg.scale[c] = w * invstd[c];
    seg.shift[c] = b - mean[c] * seg.scale[c];
  }
  set_virtual_value(out, std::move(value));
  return std::make_tuple(out, save_mean, save_invstd);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_xdna(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_var,
    bool training,
    double momentum,
    double eps) {
  if (auto lazy = lazy_batch_norm_training(input, weight, bias, running_mean, running_var,
                                           training, momentum, eps)) {
    return *lazy;
  }
  ScopedMappedCpu mapped_phase("aten::native_batch_norm");
  TORCH_CHECK(input.dim() >= 2, "XDNA BatchNorm expects rank >= 2 input");
  ensure_host_current(input);
  auto input_cpu = batch_norm_layout_safe(cpu_alias(input));
  auto weight_cpu = optional_cpu_alias_xdna(weight);
  auto bias_cpu = optional_cpu_alias_xdna(bias);
  auto running_mean_cpu = optional_cpu_alias_xdna(running_mean);
  auto running_var_cpu = optional_cpu_alias_xdna(running_var);

  auto out = xdna_empty_like_layout(input);
  const int64_t channels = input.size(1);
  std::vector<c10::SymInt> stat_shape = training
      ? std::vector<c10::SymInt>{c10::SymInt(channels)}
      : std::vector<c10::SymInt>{c10::SymInt(0)};
  const auto stat_dtype = batch_norm_param_dtype(input, weight, running_mean);
  auto save_mean = xdna_empty_like_shape(stat_shape, stat_dtype);
  auto save_invstd = xdna_empty_like_shape(stat_shape, stat_dtype);

  auto out_cpu = cpu_alias(out);
  auto save_mean_cpu = cpu_alias(save_mean);
  auto save_invstd_cpu = cpu_alias(save_invstd);

  at::native_batch_norm_out(
      out_cpu,
      save_mean_cpu,
      save_invstd_cpu,
      input_cpu,
      weight_cpu,
      bias_cpu,
      running_mean_cpu,
      running_var_cpu,
      training,
      momentum,
      eps);

  mark_host_dirty(out);
  mark_host_dirty(save_mean);
  mark_host_dirty(save_invstd);
  if (running_mean.has_value() && running_mean->defined()) {
    mark_host_dirty(*running_mean);
  }
  if (running_var.has_value() && running_var->defined()) {
    mark_host_dirty(*running_var);
  }
  return {out, save_mean, save_invstd};
}

// Training BatchNorm backward when the input (a conv output) and the gradient
// (an input-gradient conv output) are both still in rows of one grid: the
// input gradient stays in rows for the conv backward that packs it next.
// Sums in double, so a value can differ from ATen's float sums by one bf16
// step.
std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> rows_batch_norm_backward(
    const at::Tensor& grad_out, const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& save_mean, const std::optional<at::Tensor>& save_invstd,
    bool train, std::array<bool, 3> output_mask) {
  auto defined = [](const std::optional<at::Tensor>& t) { return t.has_value() && t->defined(); };
  if (!conv_rows_enabled() || !train || !defined(save_mean) || !defined(save_invstd) ||
      grad_out.sizes() != input.sizes()) {
    return std::nullopt;
  }
  auto g = rows_operand(grad_out);
  auto x = g && !g->seg ? rows_operand(input) : std::nullopt;
  if (!x || x->seg || !same_grid(*g->rows, *x->rows)) return std::nullopt;
  auto gs = channel_stats_of(grad_out);
  const bool pre = gs && !gs->grad_sum.empty() && gs->grad_source == x->rows->base;
  ScopedMappedCpu mapped_phase(pre ? "aten::native_batch_norm_backward.rows_fused"
                                   : "aten::native_batch_norm_backward.rows");
  auto floats = [](const at::Tensor& t) {
    ensure_host_current(t);
    auto c = cpu_alias(t).to(at::kFloat).contiguous();
    return std::vector<float>(c.data_ptr<float>(), c.data_ptr<float>() + c.numel());
  };
  const int64_t C = input.size(1);
  const auto mean = floats(*save_mean);
  const auto invstd = floats(*save_invstd);
  const auto w = defined(weight) ? floats(*weight) : std::vector<float>();
  std::vector<float> dgamma(C), dbeta(C);
  at::Tensor gi;
  uint16_t* gi_base = nullptr;
  if (output_mask[0]) gi = new_rows_tensor(input.sizes(), *x->rows, &gi_base);
  const auto geom = rows_geom(input, *x->rows);
  const auto rg = rows_ref(*g->rows), rx = rows_ref(*x->rows);
  const XdnaRowsRef rgi = gi.defined() ? rows_ref(*rows_of(gi)) : XdnaRowsRef{nullptr, 0, 0};
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  xdna_rows_bn_backward_bf16(&geom, &rg, &rx, &rgi, mean.data(),
                             invstd.data(), opt_data(w), dgamma.data(), dbeta.data(),
                             pre ? gs->grad_sum.data() : nullptr, pre ? gs->grad_dot.data() : nullptr);
  g_lazy_consumed.fetch_add(2, std::memory_order_relaxed);
  const auto dtype = defined(weight) ? weight->scalar_type()
                                     : batch_norm_param_dtype(input, std::nullopt, save_mean);
  auto param_grad = [&](bool wanted, std::vector<float>& v) -> at::Tensor {
    if (!wanted) return {};
    auto t = xdna_empty_like_shape({c10::SymInt(C)}, dtype);
    cpu_alias(t).copy_(at::from_blob(v.data(), {C}, at::kFloat));
    mark_host_dirty(t);
    return t;
  };
  return std::make_tuple(gi, param_grad(output_mask[1], dgamma), param_grad(output_mask[2], dbeta));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
native_batch_norm_backward_xdna(
    const at::Tensor& grad_out,
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_var,
    const std::optional<at::Tensor>& save_mean,
    const std::optional<at::Tensor>& save_invstd,
    bool train,
    double eps,
    std::array<bool, 3> output_mask) {
  if (auto rows = rows_batch_norm_backward(grad_out, input, weight, save_mean, save_invstd,
                                           train, output_mask)) {
    return *rows;
  }
  ScopedMappedCpu mapped_phase("aten::native_batch_norm_backward");
  ensure_host_current(grad_out);
  ensure_host_current(input);
  auto go_cpu = batch_norm_layout_safe(cpu_alias(grad_out));
  auto input_cpu = batch_norm_layout_safe(cpu_alias(input));
  if (input.dim() == 4) {
    const bool input_cl =
        input.is_contiguous(at::MemoryFormat::ChannelsLast);
    const bool grad_cl =
        grad_out.is_contiguous(at::MemoryFormat::ChannelsLast);
    if (input_cl && !grad_cl) {
      go_cpu = go_cpu.contiguous(at::MemoryFormat::ChannelsLast);
    } else if (!input_cl && grad_cl && input.is_contiguous()) {
      go_cpu = go_cpu.contiguous(at::MemoryFormat::Contiguous);
    }
  }
  auto weight_cpu = optional_cpu_alias_xdna(weight);
  auto running_mean_cpu = optional_cpu_alias_xdna(running_mean);
  auto running_var_cpu = optional_cpu_alias_xdna(running_var);
  auto save_mean_cpu = optional_cpu_alias_xdna(save_mean);
  auto save_invstd_cpu = optional_cpu_alias_xdna(save_invstd);

  // The out= overload cannot take a partial output mask (PyTorch's generated
  // out wrapper compares every out tensor with the kernel's result, and an
  // unrequested result is undefined).  So all three gradients are always
  // computed; those autograd did not ask for go to throwaway CPU tensors.  The
  // weight and bias gradients are cheap reductions the kernel needs anyway.
  const int64_t channels = input.size(1);
  const auto grad_param_dtype = (weight.has_value() && weight->defined())
      ? weight->scalar_type()
      : batch_norm_param_dtype(input, std::nullopt, save_mean);
  at::Tensor gi;
  at::Tensor gw;
  at::Tensor gb;
  at::Tensor gi_cpu;
  at::Tensor gw_cpu;
  at::Tensor gb_cpu;

  if (output_mask[0]) {
    gi = xdna_empty_like_layout(input);
    gi_cpu = cpu_alias(gi);
  } else {
    gi_cpu = at::empty_like(input_cpu);
  }
  if (output_mask[1]) {
    gw = xdna_empty_like_shape({c10::SymInt(channels)}, grad_param_dtype);
    gw_cpu = cpu_alias(gw);
  } else {
    gw_cpu = at::empty({channels}, input_cpu.options().dtype(grad_param_dtype));
  }
  if (output_mask[2]) {
    gb = xdna_empty_like_shape({c10::SymInt(channels)}, grad_param_dtype);
    gb_cpu = cpu_alias(gb);
  } else {
    gb_cpu = at::empty({channels}, input_cpu.options().dtype(grad_param_dtype));
  }

  at::native_batch_norm_backward_out(
      gi_cpu,
      gw_cpu,
      gb_cpu,
      go_cpu,
      input_cpu,
      weight_cpu,
      running_mean_cpu,
      running_var_cpu,
      save_mean_cpu,
      save_invstd_cpu,
      train,
      eps,
      {true, true, true});

  if (gi.defined()) mark_host_dirty(gi);
  if (gw.defined()) mark_host_dirty(gw);
  if (gb.defined()) mark_host_dirty(gb);
  return {gi, gw, gb};
}

at::Tensor cpu_mm_xdna(const at::Tensor& lhs, const at::Tensor& rhs) {
  ScopedMappedCpu mapped_phase("aten::mm.cpu_mapped");
  TORCH_CHECK(
      lhs.device().type() == kXdnaType && rhs.device().type() == kXdnaType,
      "cpu_mm_xdna expects XDNA tensors");
  TORCH_CHECK(
      lhs.dim() == 2 && rhs.dim() == 2 && lhs.sym_size(1) == rhs.sym_size(0),
      "cpu_mm_xdna expects compatible 2-D matrices");

  ensure_host_current(lhs);
  ensure_host_current(rhs);
  auto lhs_cpu = cpu_alias(lhs);
  auto rhs_cpu = cpu_alias(rhs);
  std::vector<c10::SymInt> out_size = {lhs.sym_size(0), rhs.sym_size(1)};
  auto out = empty_memory_format(
      out_size,
      lhs.scalar_type(),
      at::Layout::Strided,
      c10::Device(kXdnaType, 0),
      false,
      at::MemoryFormat::Contiguous);
  auto out_cpu = cpu_alias(out);
  at::_ops::mm_out::call(lhs_cpu, rhs_cpu, out_cpu);
  mark_host_dirty(out);
  return out;
}

at::Tensor mm_xdna(
    const at::Tensor& lhs,
    const at::Tensor& rhs) {
  TORCH_CHECK(
      lhs.device().type() == kXdnaType && rhs.device().type() == kXdnaType,
      "mm_xdna expects XDNA tensors");
  TORCH_CHECK(
      lhs.dim() == 2 && rhs.dim() == 2 && lhs.sym_size(1) == rhs.sym_size(0),
      "mm_xdna expects compatible 2-D matrices");

  auto& slot = gemm_runtime_slot();
  if (slot && g_npu_mode.load(std::memory_order_relaxed) > 0 &&
      lhs.scalar_type() == at::ScalarType::BFloat16 &&
      rhs.scalar_type() == at::ScalarType::BFloat16 &&
      lhs.is_contiguous() &&
      rhs.is_contiguous() &&
      !lhs.is_neg() && !rhs.is_neg()) {
    const int64_t m = lhs.size(0);
    const int64_t k = lhs.size(1);
    const int64_t n = rhs.size(1);
    if (auto* stream = slot->find(m, k, n)) {
      // The NPU is handed the whole allocation, so an operand that starts
      // inside it (a[1:]) is copied to a fresh one first.
      return slot->run(
          lhs.storage_offset() != 0 ? lhs.clone() : lhs,
          rhs.storage_offset() != 0 ? rhs.clone() : rhs,
          *stream);
    }
  }
  return cpu_mm_xdna(lhs, rhs);
}

// torch.conj() / torch._neg_view() normally return views that only set a flag.
// PyTorch's lazy-view fallback crashes on XDNA tensors (any op on such a view
// died with a bad size array), so the flag never reaches the backend:
// these two ops return a materialised tensor instead.  The result is not a
// view of its input (writing through x.conj() does not modify x).
at::Tensor materialize_lazy_view_xdna(const at::Tensor& self, bool conj) {
  TORCH_CHECK(self.device().type() == kXdnaType, "expected an XDNA tensor");
  if (conj ? !self.is_complex() : false) {
    return self;
  }
  ensure_host_current(self);
  auto src = cpu_alias_unchecked(self);
  auto out = empty_memory_format(
      self.sym_sizes(),
      self.scalar_type(),
      at::Layout::Strided,
      c10::Device(kXdnaType, 0),
      false,
      at::MemoryFormat::Contiguous);
  auto dst = cpu_alias_unchecked(out);
  if (conj) {
    at::conj_physical_out(dst, src);
  } else {
    at::neg_out(dst, src);
  }
  mark_host_dirty(out);
  return out;
}

at::Tensor conj_xdna(const at::Tensor& self) {
  return materialize_lazy_view_xdna(self, true);
}

at::Tensor neg_view_xdna(const at::Tensor& self) {
  return materialize_lazy_view_xdna(self, false);
}

at::Tensor xdna_from_cpu(const at::Tensor& cpu) {
  if (!cpu.defined()) {
    return at::Tensor();
  }
  auto out = empty_strided(
      cpu.sym_sizes(),
      cpu.sym_strides(),
      cpu.scalar_type(),
      at::Layout::Strided,
      c10::Device(kXdnaType, 0),
      false);
  host_storage_copy(cpu, out);
  return out;
}

// XDNA tensor holding a CPU kernel's result: zero-copy when the result was
// allocated inside an AdoptHostAllocations scope, a copy otherwise.
at::Tensor adopt_or_copy(const at::Tensor& cpu) {
  if (auto adopted = adopt_host_tensor(cpu)) return *adopted;
  return xdna_from_cpu(cpu);
}

int64_t concrete(c10::SymInt x) {
  return x.guard_int(__FILE__, __LINE__);
}

std::vector<c10::SymInt> conv_output_shape(
    const at::Tensor& input,
    const at::Tensor& weight,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups) {
  TORCH_CHECK(input.dim() >= 3, "convolution input rank must be >= 3");
  const int64_t spatial = input.dim() - 2;
  TORCH_CHECK(
      stride.size() == spatial && padding.size() == spatial &&
          dilation.size() == spatial && output_padding.size() == spatial,
      "unexpected convolution parameter rank");

  std::vector<c10::SymInt> out;
  out.reserve(static_cast<size_t>(input.dim()));
  out.push_back(input.sym_size(0));
  if (!transposed) {
    out.push_back(weight.sym_size(0));
  } else {
    out.push_back(weight.sym_size(1) * groups);
  }

  for (int64_t d = 0; d < spatial; ++d) {
    auto in = input.sym_size(d + 2);
    auto kernel = weight.sym_size(d + 2);
    if (!transposed) {
      out.push_back(
          (in + padding[d] * 2 - dilation[d] * (kernel - 1) - 1) /
              stride[d] +
          1);
    } else {
      out.push_back(
          (in - 1) * stride[d] - padding[d] * 2 +
          dilation[d] * (kernel - 1) + output_padding[d] + 1);
    }
  }
  return out;
}

at::Tensor convolution_cpu_xdna(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups);

// A 3x3 conv with few input channels (an RGB stem) as a 1x1 conv of its
// im2col: 9 * cin <= 64 channels are one chunk with the centre tap, so the
// NPU computes 1 tap-chunk instead of 9 mostly-zero ones.  Channel
// tap * cin + c holds x[c] shifted by tap (dy, dx), zero outside.  Forward
// only: the backward runs as the 3x3 conv it is.  The im2col is a lazy
// value of 9 shifted segments of the input: the conv pack builds it while
// writing its rows, and it is written only if something else reads it.
// A KxK conv of few input channels (a 7x7 / 9x9 stem; a chain stage, see
// step_plan::im2col_node) as a 1x1 conv of its im2col at the output grid
// (stride folded in): channel c * K * K + ky * K + kx (at::im2col's order)
// holds x[c] at (s y + ky - p, s x + kx - p), so the weight is a plain
// reshape.  The input comes from the host (the image), so the im2col (fewer
// bytes than the 64-channel padded image rows at stride 2) replaces that pack.
// Not on the per-op path: its cost model declines small 1x1 convs, and the
// im2col would be host work for nothing.
// TODO: at::im2col then the rows pack are two host passes; one gather into
// the rows, as the 3x3 stem's lazy segments.  Its dW (a 1x1 dW: a matmul)
// still runs on the CPU, as every 1x1 dW: the dense engine of the loss / fc
// catalogue entry.
std::pair<at::Tensor, at::Tensor> im2col_operands(const at::Tensor& input, const at::Tensor& weight,
                                                  c10::SymIntArrayRef stride, c10::SymIntArrayRef padding) {
  ScopedMappedCpu phase("aten::convolution.im2col");
  ensure_host_current(input);
  ensure_host_current(weight);
  const int64_t B = input.size(0), C = input.size(1), K = weight.size(2);
  const int64_t s0 = stride[0].expect_int(), s1 = stride[1].expect_int();
  const int64_t p0 = padding[0].expect_int(), p1 = padding[1].expect_int();
  const int64_t Ho = (input.size(2) + 2 * p0 - K) / s0 + 1, Wo = (input.size(3) + 2 * p1 - K) / s1 + 1;
  // Inference tensors: the conv's weight cache keys on the tensor and is off
  // for these, so a fresh one at a reused address cannot hit a stale encoding.
  c10::InferenceMode no_cache;
  auto cols = xdna_empty_like_shape({c10::SymInt(B), c10::SymInt(C * K * K), c10::SymInt(Ho), c10::SymInt(Wo)},
                                    input.scalar_type());
  cpu_alias(cols).view({B, C * K * K, Ho * Wo}).copy_(
      at::im2col(cpu_alias(input).contiguous(), {K, K}, {1, 1}, {p0, p1}, {s0, s1}));
  mark_host_dirty(cols);
  auto w1 = xdna_empty_like_shape({c10::SymInt(weight.size(0)), c10::SymInt(C * K * K), c10::SymInt(1), c10::SymInt(1)},
                                  weight.scalar_type());
  cpu_alias(w1).copy_(cpu_alias(weight).reshape({weight.size(0), C * K * K, 1, 1}));
  mark_host_dirty(w1);
  return {cols, w1};
}

std::optional<std::pair<at::Tensor, at::Tensor>> stem_im2col(
    const at::Tensor& input, const at::Tensor& weight, c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding, c10::SymIntArrayRef dilation, bool transposed,
    const c10::SymInt& groups, bool& cpu) {
  cpu = false;
  if (input.dim() != 4 || weight.dim() != 4 || weight.size(2) != 3 || weight.size(3) != 3 ||
      input.size(1) != weight.size(1) || 9 * input.size(1) > 64 || transposed || groups != 1 ||
      input.scalar_type() != at::ScalarType::BFloat16 ||
      weight.scalar_type() != at::ScalarType::BFloat16 || stride.size() != 2 || stride[0] != 1 ||
      stride[1] != 1 || padding.size() != 2 || padding[0] != 1 || padding[1] != 1 ||
      dilation.size() != 2 || dilation[0] != 1 || dilation[1] != 1) {
    return std::nullopt;
  }
  const int64_t B = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
  // Measured on the CPU (the 1x1 conv's key): no im2col, and no dense 3x3
  // plan either.
  if (conv_measure_enabled() && g_conv_placement == 0) {
    const auto* m = conv_measure({B, 9 * C, weight.size(0), H, W, 1, 1});
    if (m->state == ConvMeasure::kDecided && !m->npu) {
      cpu = true;
      return std::nullopt;
    }
  }
  ScopedMappedCpu phase("aten::convolution.stem_im2col");
  ensure_host_current(weight);
  // The taps of an input that is itself lazy carry its pointwise (zero stays
  // zero, as in the padded im2col); a source kept in rows is made NCHW first,
  // since the shifted gather reads NCHW only.
  std::vector<XdnaLazySegment> base;
  if (auto value = virtual_value_of(input) ? consumable_value_of(input) : nullptr) {
    base = segments_of(input, *value);
  }
  if (base.size() != 1 || base[0].up != 1 || base[0].dy || base[0].dx) {
    base = {plain_segment(input.is_contiguous() ? input : input.contiguous())};
  }
  if (rows_of(base[0].source)) make_source_readable(base[0].source);
  // Not ensure_host_current: that writes the source's lazy dependents, the
  // input value itself among them.
  sync_host(allocation_from_tensor(base[0].source));
  auto im2col = std::make_shared<XdnaVirtualValue>();
  for (int t = 0; t < 9; ++t) {
    auto seg = base[0];
    seg.dy = t / 3 - 1;
    seg.dx = t % 3 - 1;
    im2col->segments.push_back(std::move(seg));
  }
  auto cols = empty_memory_format(
      {c10::SymInt(B), c10::SymInt(9 * C), c10::SymInt(H), c10::SymInt(W)}, input.scalar_type(),
      at::Layout::Strided, c10::Device(kXdnaType, 0), false, at::MemoryFormat::Contiguous);
  set_virtual_value(cols, std::move(im2col));
  // An inference tensor: the conv's weight cache keys on the tensor and is off
  // for these, so a fresh one at a reused address cannot hit a stale encoding.
  c10::InferenceMode no_cache;
  auto w1 = xdna_empty_like_shape(
      {c10::SymInt(weight.size(0)), c10::SymInt(9 * C), c10::SymInt(1), c10::SymInt(1)},
      weight.scalar_type());
  cpu_alias(w1).copy_(cpu_alias(weight).permute({0, 2, 3, 1}).reshape({weight.size(0), 9 * C, 1, 1}));
  mark_host_dirty(w1);
  return std::make_pair(cols, w1);
}

at::Tensor convolution_overrideable_xdna(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups) {
  auto npu_forward = [&]() -> std::optional<at::Tensor> {
  if (auto& w3 = conv3x3w_runtime_slot()) {
    g_conv_out_use = lazy_output_use("aten::convolution_overrideable", 0);
    g_conv_measure_call = true;
    std::optional<at::Tensor> out;
    bool stem_cpu = false;
    if (auto cols = stem_im2col(input, weight, stride, padding, dilation, transposed, groups, stem_cpu)) {
      const std::vector<c10::SymInt> one = {1, 1}, zero = {0, 0};
      out = w3->try_forward(cols->first, cols->second, bias, one, zero, one, false, zero, 1);
    } else if (!stem_cpu) {
      out = w3->try_forward(input, weight, bias, stride, padding, dilation, transposed,
                            output_padding, groups);
    }
    g_conv_measure_call = false;
    g_conv_out_use = {};  // not taken if the NPU path declined
    if (out) return *out;
  }
  auto& full_conv_slot = fullframe_conv_runtime_slot();
  auto& fast_full_slot = fast_dx584_runtime_slot();
  if (fast_full_slot) {
    if (auto* stream = fast_full_slot->find_forward(
            input,
            weight,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            bias)) {
      return fast_full_slot->forward(input, weight, *stream);
    }
  }
  if (full_conv_slot) {
    if (auto* stream = full_conv_slot->find_forward(
            input,
            weight,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            bias)) {
      return full_conv_slot->forward(input, weight, *stream);
    }
  }
  return std::nullopt;
  };
  if (g_npu_mode.load(std::memory_order_relaxed) > 0) {
    auto out = npu_forward();
    ConvMeasure* sample = std::exchange(g_conv_cpu_sample, nullptr);
    if (out) return *out;
    if (sample) {
      // Time the CPU path for the measured placement (first call: warm-up).
      const auto t0 = std::chrono::steady_clock::now();
      struct Done {
        ConvMeasure* m;
        std::chrono::steady_clock::time_point t0;
        const at::Tensor& input;
        const at::Tensor& weight;
        c10::SymIntArrayRef stride;
        ~Done() {
          if (m->state > ConvMeasure::kCpuFirst) {
            m->cpu_ms = std::min(m->cpu_ms, std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - t0).count());
          }
          if (m->state + 1 == ConvMeasure::kDecided) {
            m->npu = m->npu_ms < m->cpu_ms;
            if (const char* e = std::getenv("XDNA_CONV3X3W_TRACE"); e && e[0] && e[0] != '0') {
              std::fprintf(stderr, "MEASURE conv %ldx%ldx%ldx%ld cout %ld stride %ld: npu %.3f cpu %.3f ms -> %s\n",
                           long(input.size(0)), long(input.size(1)), long(input.size(2)),
                           long(input.size(3)), long(weight.size(0)), long(stride[0].expect_int()),
                           m->npu_ms, m->cpu_ms, m->npu ? "NPU" : "CPU");
            }
          }
          ++m->state;
        }
      } done{sample, t0, input, weight, stride};
      return convolution_cpu_xdna(input, weight, bias, stride, padding, dilation, transposed,
                                  output_padding, groups);
    }
  }
  return convolution_cpu_xdna(input, weight, bias, stride, padding, dilation, transposed,
                              output_padding, groups);
}

at::Tensor convolution_cpu_xdna(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups) {
  ScopedMappedCpu mapped_phase("aten::convolution.cpu_mapped");
  ensure_host_current(input);
  ensure_host_current(weight);
  auto input_cpu = cpu_alias(input);
  auto weight_cpu = cpu_alias(weight);
  std::optional<at::Tensor> bias_cpu = std::nullopt;
  if (bias.has_value() && bias->defined()) {
    ensure_host_current(*bias);
    bias_cpu = cpu_alias(*bias);
  }

  // convolution has no real out= kernel (convolution_out computes into a
  // temporary and copies), so run it functionally and adopt the result.
  at::Tensor out_cpu;
  {
    AdoptHostAllocations adopt;
    out_cpu = at::_ops::convolution::call(
        input_cpu,
        weight_cpu,
        bias_cpu,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups);
  }
  return adopt_or_copy(out_cpu);
}

// dX of a 3x3 / stride 2 / pad 1 conv on the NPU.  With the input split into
// its four 2x2 phases x' (space to depth), the conv is a stride-1 conv of x'
// on the half grid (the stride-2 forward plan); its dX' is then a stride-1
// conv of dY with W_dx[(ph, c)][o][2 - ty][2 - tx] = w[o][c][dy][dx] for each
// tap (ty, tx) phase ph meets (kStride2Taps).  dX is dX' put back in place
// (depth to space).
// TODO: W_dx is dense, so 3 of 4 MACs multiply zero taps.  Upgrade: per output
// block tap classes with flipped offsets (one stream per block); revisit if
// these dX runs show up in the NPU time.
// The stride-2 dX by phases: phase (a, b) of dX' only meets the taps of its
// forward tap class (1, 2, 2, 4 taps: 9 per channel instead of the dense
// W_dx's 36).  Phase ph is that class's conv of dY read at grid row
// q = p + a * wp + b: its tap (cy, cx) reads dY at p + (a + cy, b + cx), the
// dense W_dx tap (2 - ty, 2 - tx) for (ty, tx) = (2 - a - cy, 2 - b - cx).
// The 4 dispatches share one pack of dY.  nullopt (dense path) while a phase
// stream builds, without rows outputs, or for C not a multiple of 128.
std::optional<at::Tensor> stride2_input_grad_phases(
    const at::Tensor& grad_output, const at::Tensor& wc, int64_t B, int64_t C, int64_t O,
    int64_t h, int64_t w) {
  auto& w3 = conv3x3w_runtime_slot();
  // With 1-4 taps per chunk the core waits on the input stream, so a dispatch
  // costs about one pass over dY per 128-channel output block: the phases
  // make 4 * ceil(C / 128) passes, the dense W_dx ceil(4C / 128).  Equal only
  // for whole blocks (lab04 C 64: phases 12 ms vs dense 6.3 ms).
  if (!conv_rows_enabled() || C % 128 != 0) return std::nullopt;
  struct Reset {
    int choice = g_conv_choice;
    ~Reset() { g_conv_tap_class = 0; g_conv_choice = choice; g_conv_share_input = false; g_conv_shared_input.reset(); }
  } reset;
  const std::vector<c10::SymInt> one = {1, 1};
  const std::vector<c10::SymInt> zero = {0, 0};
  std::array<at::Tensor, 4> wph;
  std::array<std::optional<Conv3x3wPlan>, 4> plans;
  std::array<Conv3x3wStream*, 4> streams{};
  bool ready = true;
  // The caller planned this dX for the NPU; the phases follow (each alone is
  // smaller than the cost model's floor).
  if (g_conv_choice != 2) g_conv_choice = 1;
  for (int ph = 0; ph < 4; ++ph) {
    const int a = kStride2Phases[ph][0], b = kStride2Phases[ph][1];
    auto wt = at::zeros({C, O, 3, 3}, wc.options());
    for (const auto& [cy, cx] : kStride2Taps[ph]) {
      wt.select(2, cy).select(2, cx).copy_(
          wc.select(2, kStride2Kernel[a][2 - a - cy]).select(2, kStride2Kernel[b][2 - b - cx]).t());
    }
    wph[ph] = xdna_empty_like_shape(
        {c10::SymInt(C), c10::SymInt(O), c10::SymInt(3), c10::SymInt(3)}, wc.scalar_type());
    cpu_alias(wph[ph]).copy_(wt);
    mark_host_dirty(wph[ph]);
    g_conv_tap_class = ph + 1;
    plans[ph] = w3->plan(grad_output, wph[ph], false, one, one, one, false, zero, 1);
    if (!plans[ph]) return std::nullopt;
    streams[ph] = w3->stream(*plans[ph]);
    ready = ready && streams[ph];
  }
  g_conv_tap_class = 0;
  if (!ready) return std::nullopt;
  std::array<at::Tensor, 4> outs;
  g_conv_share_input = true;
  for (int ph = 0; ph < 4; ++ph) {
    outs[ph] = w3->run(grad_output, wph[ph], false, std::nullopt, *plans[ph], *streams[ph],
                       "npu_conv3x3w.dx.run");
    if (!rows_of(outs[ph])) return std::nullopt;  // TODO: unreachable while rows are on
  }
  ScopedMappedCpu mapped_phase("aten::convolution_backward.stride2_dx");
  auto gi = xdna_empty_like_shape(
      {c10::SymInt(B), c10::SymInt(C), c10::SymInt(2 * h), c10::SymInt(2 * w)}, wc.scalar_type());
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  for (int ph = 0; ph < 4; ++ph) {
    const auto rows = rows_of(outs[ph]);
    const auto geom = rows_geom(outs[ph], *rows);
    auto ref = rows_ref(*rows);
    ref.p += (kStride2Phases[ph][0] * rows->wp + kStride2Phases[ph][1]) * ref.row_stride;
    xdna_rows_depth_to_space_phase_bf16(&geom, &ref, ph, static_cast<uint16_t*>(cpu_alias(gi).data_ptr()));
  }
  mark_host_dirty(gi);
  return gi;
}

std::optional<at::Tensor> stride2_input_grad(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight,
    c10::SymIntArrayRef stride, c10::SymIntArrayRef padding, c10::SymIntArrayRef dilation,
    bool transposed, c10::SymIntArrayRef output_padding, const c10::SymInt& groups) {
  auto& w3 = conv3x3w_runtime_slot();
  if (!w3 || g_npu_mode.load(std::memory_order_relaxed) == 0 || transposed || groups != 1 ||
      stride.size() != 2 || stride[0] != 2 || stride[1] != 2 || padding.size() != 2 ||
      padding[0] != 1 || padding[1] != 1 || dilation.size() != 2 || dilation[0] != 1 ||
      dilation[1] != 1 || input.dim() != 4 || weight.dim() != 4 || weight.size(2) != 3 ||
      weight.size(3) != 3 || input.scalar_type() != at::ScalarType::BFloat16 ||
      weight.scalar_type() != at::ScalarType::BFloat16 || input.size(2) % 2 != 0 ||
      input.size(3) % 2 != 0) {
    return std::nullopt;
  }
  const int64_t B = input.size(0), C = input.size(1), O = weight.size(0);
  const int64_t h = input.size(2) / 2, w = input.size(3) / 2;
  ensure_host_current(weight);
  const auto wc = cpu_alias(weight).contiguous();
  if (auto gi = stride2_input_grad_phases(grad_output, wc, B, C, O, h, w)) return gi;
  auto wdx = at::zeros({4 * C, O, 3, 3}, wc.options());
  for (int ph = 0; ph < 4; ++ph) {
    const int a = kStride2Phases[ph][0], b = kStride2Phases[ph][1];
    for (const auto& [ty, tx] : kStride2Taps[ph]) {
      wdx.narrow(0, ph * C, C).select(2, 2 - ty).select(2, 2 - tx).copy_(
          wc.select(2, kStride2Kernel[a][ty]).select(2, kStride2Kernel[b][tx]).t());
    }
  }
  auto wdx_x = xdna_empty_like_shape(
      {c10::SymInt(4 * C), c10::SymInt(O), c10::SymInt(3), c10::SymInt(3)}, weight.scalar_type());
  cpu_alias(wdx_x).copy_(wdx);
  mark_host_dirty(wdx_x);
  const std::vector<c10::SymInt> one = {1, 1}, zero = {0, 0};
  auto dxp = w3->try_forward(grad_output, wdx_x, std::nullopt, one, one, one, false, zero, 1);
  if (!dxp) return std::nullopt;
  ScopedMappedCpu mapped_phase("aten::convolution_backward.stride2_dx");
  auto gi = xdna_empty_like_shape(
      {c10::SymInt(B), c10::SymInt(C), c10::SymInt(2 * h), c10::SymInt(2 * w)},
      input.scalar_type());
  auto gi_cpu = cpu_alias(gi);
  if (auto rows = rows_of(*dxp)) {
    const auto geom = rows_geom(*dxp, *rows);
    const auto ref = rows_ref(*rows);
    xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
    xdna_rows_depth_to_space_bf16(&geom, &ref, static_cast<uint16_t*>(gi_cpu.data_ptr()));
  } else {
    ensure_host_current(*dxp);
    gi_cpu.copy_(cpu_alias(*dxp).view({B, 2, 2, C, h, w}).permute({0, 3, 4, 1, 5, 2})
                     .reshape({B, C, 2 * h, 2 * w}));
  }
  mark_host_dirty(gi);
  return gi;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
convolution_backward_overrideable_xdna(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight, c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding, c10::SymIntArrayRef dilation, bool transposed, c10::SymIntArrayRef output_padding,
    c10::SymInt groups, std::array<bool, 3> output_mask);

// x's 2x2 phases as channels (B, 4 C, H / 2, W / 2): channel ph C + c is
// x[c] at (2 i + a, 2 j + b), ph = 2 a + b (a host tensor).
at::Tensor phase_channels(const at::Tensor& x) {
  ensure_host_current(x);
  const auto xc = cpu_alias(x).contiguous();
  const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  c10::InferenceMode no_cache;  // see im2col_operands
  auto out = xdna_empty_like_shape({c10::SymInt(B), c10::SymInt(4 * C), c10::SymInt(H / 2), c10::SymInt(W / 2)},
                                   x.scalar_type());
  cpu_alias(out).copy_(xc.view({B, C, H / 2, 2, W / 2, 2}).permute({0, 3, 5, 1, 2, 4}).reshape({B, 4 * C, H / 2, W / 2}));
  mark_host_dirty(out);
  return out;
}

// x's phase (0, 0) (B, C, ceil(H / 2), ceil(W / 2)): x[c] at (2 i, 2 j), all
// a 1x1 stride-2 conv reads (a host tensor).
at::Tensor phase00(const at::Tensor& x) {
  ensure_host_current(x);
  const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  c10::InferenceMode no_cache;  // see im2col_operands
  auto out = xdna_empty_like_shape({c10::SymInt(B), c10::SymInt(C), c10::SymInt((H + 1) / 2), c10::SymInt((W + 1) / 2)},
                                   x.scalar_type());
  cpu_alias(out).copy_(cpu_alias(x).slice(2, 0, H, 2).slice(3, 0, W, 2));
  mark_host_dirty(out);
  return out;
}

// The dW of a 1x1, 4x4 stride-2 (also transposed) or im2col conv on the NPU
// dW program, as the 3x3 dW of operands transformed on the host: a 1x1 its
// centre tap (stride 2: of its input's phase (0, 0), the only pixels it
// reads: the 3x3 stride-2 dW would compute 4 phases x 9 taps for it); an
// im2col conv the 1x1 dW of its im2col; a 4x4 stride 2 the 3x3 stride-1 dW of
// its input's phase channels against dY on the half grid, phase (a, b)'s tap
// (ty, tx) its kernel index (2 ty - 1 + a, 2 tx - 1 + b) (16 of the 36); a
// transposed 4x4 that of the 4x4 conv of dY_T to X_T (W_T's layout).  The
// dW program is bound by its X stream, so the unused taps cost compute the
// stream hides.  The result is a pending host write remapping the deferred
// 3x3 dW, so nothing waits on the dW program before its batch runs.
// nullopt (the caller's path) when the dW program would not take it.
// TODO: the host phase split / im2col packs X (a phase / im2col run on the
// NPU, or the dW reading the chain's rows); dB a host sum of dY.
std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> dw_by_3x3(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight, c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding, c10::SymIntArrayRef dilation, bool transposed, c10::SymIntArrayRef output_padding,
    const c10::SymInt& groups, std::array<bool, 3> output_mask) {
  auto& dw_slot = conv3x3w_dw_runtime_slot();
  if (!output_mask[1] || output_mask[0] || !dw_slot || g_npu_mode.load(std::memory_order_relaxed) < 2 || groups != 1 ||
      weight.dim() != 4 || input.dim() != 4 || grad_output.dim() != 4 || weight.size(2) != weight.size(3) ||
      weight.scalar_type() != at::ScalarType::BFloat16 || dilation.size() != 2 || dilation[0] != 1 || dilation[1] != 1 ||
      stride.size() != 2 || stride[0] != stride[1] || padding.size() != 2 || padding[0] != padding[1]) {
    return std::nullopt;
  }
  const int64_t K = weight.size(2), s = stride[0].expect_int(), pd = padding[0].expect_int();
  enum class Kind { K1, Im2col, K4, K4T, Stem } kind;
  if (!transposed && K == 1 && pd == 0 && (s == 1 || s == 2)) {
    kind = Kind::K1;
  } else if (!transposed && K == 4 && s == 2 && pd == 1) {
    kind = Kind::K4;
  } else if (transposed && K == 4 && s == 2 && pd == 1 && output_padding.size() == 2 && output_padding[0] == 0 &&
             output_padding[1] == 0) {
    kind = Kind::K4T;
  } else if (!transposed && K != 3 && input.size(1) * K * K <= 512) {
    kind = Kind::Im2col;
  } else {
    return std::nullopt;
  }
  // The 3x3 stride-1 dW's operands: x3, dy3 (its grad_output).
  at::Tensor x3, dy3;
  if (kind == Kind::K1) {
    x3 = s == 2 ? phase00(input) : input;
    dy3 = grad_output;
  } else if (kind == Kind::Im2col) {
    // The forward's stem rows when it made them (their pad ring is data: only
    // the dW's direct read, never a host pack, may take them).
    auto sr = s == stride[1].expect_int() && pd == padding[1].expect_int() ? stem_rows_of(input, K, s, pd) : nullptr;
    if (sr && conv_direct_input(sr->rows) && conv3x3w_strips(sr->rows.size(3)).s == 1) {
      kind = Kind::Stem;
      x3 = sr->rows;
    } else {
      x3 = im2col_operands(input, weight, stride, padding).first;
    }
    dy3 = grad_output;
  } else if (kind == Kind::K4) {
    if (input.size(2) % 2 || input.size(3) % 2) return std::nullopt;
    x3 = phase_channels(input);
    dy3 = grad_output;
  } else {
    if (grad_output.size(2) % 2 || grad_output.size(3) % 2) return std::nullopt;
    x3 = phase_channels(grad_output);
    dy3 = input;
  }
  const int64_t co = dy3.size(1), ci = x3.size(1);
  auto w3 = xdna_empty_like_shape({c10::SymInt(co), c10::SymInt(ci), c10::SymInt(3), c10::SymInt(3)}, weight.scalar_type());
  const std::vector<c10::SymInt> one = {1, 1}, zero = {0, 0};
  // No size floor (min_macs): these kernels have no other NPU path, and the
  // deferred dW runs in the dW program's batch after the last dX, so a small
  // one adds its run, not a program switch.
  struct DwNpu {
    bool was = g_conv_dw_npu;
    DwNpu() { g_conv_dw_npu = true; }
    ~DwNpu() { g_conv_dw_npu = was; }
  } dw_npu;
  auto plan = dw_slot->plan(x3, dy3, w3, one, one, one, false, zero, 1);
  if (!plan || !dw_slot->ready(*plan)) return std::nullopt;
  auto gw3 = std::get<1>(convolution_backward_overrideable_xdna(dy3, x3, w3, one, one, one, false, zero, 1,
                                                                 {false, true, false}));
  // The weight's dW from the 3x3 one (cpu tensors).
  const int64_t C = weight.size(1);  // a transposed conv's weight is (cin, cout, 4, 4): C = cout
  auto gw = xdna_empty_like_shape(weight.sym_sizes(), weight.scalar_type());
  auto dst = cpu_alias_unchecked(gw);
  auto job = std::make_shared<DeferredHostJob>([gw3, dst, kind, K, C, s, pd]() mutable {
    ensure_host_current(gw3);
    const auto src = cpu_alias(gw3);  // (co, ci, 3, 3)
    if (kind == Kind::Stem) {
      stem_shift_taps(K, s, pd, C, [&](int64_t ch0, int64_t ty, int64_t tx, int64_t ky, int64_t kx) {
        dst.select(3, kx).select(2, ky).copy_(src.narrow(1, ch0, C).select(3, tx).select(2, ty));
      });
    } else if (kind == Kind::K1) {
      dst.copy_(src.narrow(2, 1, 1).narrow(3, 1, 1));
    } else if (kind == Kind::Im2col) {
      dst.copy_(src.select(3, 1).select(2, 1).reshape(dst.sizes()));
    } else {
      // (co, ph C + c, ty, tx) -> (co, c, 2 ty - 1 + a, 2 tx - 1 + b), the
      // taps of R4 = {{1, 2}, {0, 1}} (conv3x3w.TAPS4).
      static constexpr int R4[2][2] = {{1, 2}, {0, 1}};
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
          const auto ph = src.narrow(1, (2 * a + b) * C, C);
          for (int ty : R4[a])
            for (int tx : R4[b]) dst.select(3, 2 * tx - 1 + b).select(2, 2 * ty - 1 + a).copy_(ph.select(3, tx).select(2, ty));
        }
    }
  });
  set_pending_host_write(gw, job);
  at::Tensor gb;
  if (output_mask[2]) {
    // The bias is over the output channels of the conv (a transposed conv's
    // too): grad_output's.
    ensure_host_current(grad_output);
    gb = xdna_empty_like_shape({c10::SymInt(grad_output.size(1))}, weight.scalar_type());
    cpu_alias(gb).copy_(cpu_alias(grad_output).sum(at::IntArrayRef{0, 2, 3}));
    mark_host_dirty(gb);
  }
  return std::make_tuple(at::Tensor(), gw, gb);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
convolution_backward_overrideable_xdna(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& weight,
    c10::SymIntArrayRef stride,
    c10::SymIntArrayRef padding,
    c10::SymIntArrayRef dilation,
    bool transposed,
    c10::SymIntArrayRef output_padding,
    c10::SymInt groups,
    std::array<bool, 3> output_mask) {
  if (auto r = dw_by_3x3(grad_output, input, weight, stride, padding, dilation, transposed, output_padding, groups,
                         output_mask)) {
    return *r;
  }
  at::Tensor gi;
  at::Tensor gw;
  at::Tensor gb;

  // Resolve accelerator candidates before executing either branch. dX and dW
  // are independent once X, W and dY exist, so a CPU dW can overlap a resident
  // NPU dX instead of serializing the heterogeneous engines.
  Conv3x3wStream* w3_dx = nullptr;
  std::optional<Conv3x3wPlan> w3_dx_plan;
  XdnaFullFrameConvStream* full_dx = nullptr;
  XdnaFullFrameConvRuntime* full_dx_owner = nullptr;
  const int npu_mode = g_npu_mode.load(std::memory_order_relaxed);
  auto& w3_slot = conv3x3w_runtime_slot();
  // The dX takes the placement measured for this conv's forward.
  const int dx_choice = conv_measured_choice(input, weight, stride);
  if (output_mask[0] && npu_mode > 0 && w3_slot) {
    struct Choice { ~Choice() { g_conv_choice = 0; } } choice_reset;
    g_conv_choice = dx_choice;
    w3_dx_plan = w3_slot->plan(
        grad_output, weight, true, stride, padding, dilation, transposed,
        output_padding, groups);
    if (w3_dx_plan) w3_dx = w3_slot->stream(*w3_dx_plan);
  }
  auto& full_conv_slot = fullframe_conv_runtime_slot();
  auto& fast_dx584_slot = fast_dx584_runtime_slot();
  auto& fast_conv11_slot = fast_conv11_runtime_slot();
  if (output_mask[0] && npu_mode > 0 && !w3_dx && fast_conv11_slot) {
    full_dx = fast_conv11_slot->find_dx(
        grad_output, weight, stride, padding, dilation,
        transposed, output_padding, groups);
    if (full_dx) full_dx_owner = fast_conv11_slot.get();
  }
  if (output_mask[0] && npu_mode > 0 && !w3_dx && !full_dx && fast_dx584_slot) {
    full_dx = fast_dx584_slot->find_dx(
        grad_output, weight, stride, padding, dilation,
        transposed, output_padding, groups);
    if (full_dx) full_dx_owner = fast_dx584_slot.get();
  }
  if (output_mask[0] && npu_mode > 0 && !w3_dx && !full_dx && full_conv_slot) {
    full_dx = full_conv_slot->find_dx(
        grad_output, weight, stride, padding, dilation,
        transposed, output_padding, groups);
    if (full_dx) full_dx_owner = full_conv_slot.get();
  }
  const bool have_npu_dx =
      w3_dx != nullptr || full_dx != nullptr;

  // Large 3x3 dWs go to the NPU, deferred (see XdnaConv3x3wDwRuntime); small
  // ones stay on the CPU, overlapped with the NPU dX below.
  std::optional<Conv3x3wDwPlan> w3_dw_plan;
  std::shared_ptr<Conv3x3wPacked> w3_dy_packed;
  std::shared_ptr<Conv3x3wDwJob> w3_dw_job;
  auto& w3_dw_slot = conv3x3w_dw_runtime_slot();
  if (output_mask[1] && npu_mode > 1 && w3_dw_slot) {
    w3_dw_plan = w3_dw_slot->plan(
        input, grad_output, weight, stride, padding, dilation, transposed,
        output_padding, groups);
    if (w3_dw_plan && !w3_dw_slot->ready(*w3_dw_plan)) w3_dw_plan.reset();
  }

  auto cpu_mask = output_mask;
  std::future<at::Tensor> overlapped_dw;
  bool has_overlapped_dw = false;
  const bool overlap_cpu_dw = []() {
    const char* raw = std::getenv("XDNA_DISABLE_CPU_DW_OVERLAP");
    return !(raw != nullptr && raw[0] != 0 && std::strcmp(raw, "0") != 0);
  }();

  // General heterogeneous scheduling path: while NPU computes the
  // dependency-critical dX, let oneDNN compute the independent dW on CPU from
  // zero-copy aliases of the same host-visible XRT BOs. The weight gradient is
  // tiny compared with activations, so copying the finished CPU dW into XDNA
  // storage after joining is negligible and keeps the implementation simple.
  if (w3_dw_plan) {
    gw = xdna_empty_like_shape(weight.sym_sizes(), weight.scalar_type());
    // The job must not hold gw itself (gw's allocation owns the dW future queued
    // below: a cycle); gw's deleter also waits on it.  d_buf is filled in by the
    // dX run.
    w3_dw_job = std::make_shared<Conv3x3wDwJob>();
    if (!w3_dw_plan->x_rs) w3_dw_job->x_buf = take_packed(input, w3_dw_plan->chunks);
    cpu_mask[1] = false;
  } else if (overlap_cpu_dw && have_npu_dx && output_mask[1]) {
    ensure_host_current(grad_output);
    ensure_host_current(weight);
    auto go_cpu = cpu_alias(grad_output);
    ensure_host_current(input);
    auto input_cpu = cpu_alias(input);
    if (input.dim() == 4) {
      const bool input_cl =
          input.is_contiguous(at::MemoryFormat::ChannelsLast);
      const bool grad_cl =
          grad_output.is_contiguous(at::MemoryFormat::ChannelsLast);
      if (input_cl && !grad_cl) {
        go_cpu = go_cpu.contiguous(at::MemoryFormat::ChannelsLast);
      } else if (!input_cl && grad_cl && input.is_contiguous()) {
        go_cpu = go_cpu.contiguous(at::MemoryFormat::Contiguous);
      }
    }

    auto input_cpu_keep = input_cpu;
    auto go_cpu_keep = go_cpu;
    auto weight_cpu_keep = cpu_alias(weight);
    std::vector<c10::SymInt> stride_v(stride.begin(), stride.end());
    std::vector<c10::SymInt> padding_v(padding.begin(), padding.end());
    std::vector<c10::SymInt> dilation_v(dilation.begin(), dilation.end());
    std::vector<c10::SymInt> output_padding_v(
        output_padding.begin(), output_padding.end());
    const c10::SymInt groups_v = groups;

    overlapped_dw = std::async(
        std::launch::async,
        [go_cpu_keep,
         input_cpu_keep,
         weight_cpu_keep,
         stride_v = std::move(stride_v),
         padding_v = std::move(padding_v),
         dilation_v = std::move(dilation_v),
         transposed,
         output_padding_v = std::move(output_padding_v),
         groups_v]() mutable {
          sync_host_threads();
          const std::array<bool, 3> dw_mask = {false, true, false};

          // The CPU and NPU share the same LPDDR/fabric while dW and dX
          // overlap. For the validated batch-4 training path, reducing dW
          // one sample at a time gives oneDNN a smaller working set and
          // lowers instantaneous memory pressure enough to improve both the
          // CPU dW and the concurrent NPU dX critical region. Keep this
          // tunable: 0 disables, positive values select a batch chunk.
          int64_t batch_chunk =
              input_cpu_keep.dim() == 4 && input_cpu_keep.size(0) == 4 ? 1 : 0;
          if (const char* raw = std::getenv("XDNA_CPU_DW_BATCH_CHUNK")) {
            const long parsed = std::strtol(raw, nullptr, 10);
            batch_chunk = parsed > 0 ? parsed : 0;
          }
          if (batch_chunk > 0 &&
              input_cpu_keep.dim() == 4 &&
              go_cpu_keep.dim() == 4 &&
              input_cpu_keep.size(0) == go_cpu_keep.size(0) &&
              input_cpu_keep.size(0) > batch_chunk) {
            auto accum = at::zeros(
                weight_cpu_keep.sizes(),
                weight_cpu_keep.options().dtype(at::ScalarType::Float));
            const int64_t batch = input_cpu_keep.size(0);
            for (int64_t b0 = 0; b0 < batch; b0 += batch_chunk) {
              const int64_t b1 = std::min<int64_t>(batch, b0 + batch_chunk);
              auto grads = at::_ops::convolution_backward::call(
                  go_cpu_keep.slice(0, b0, b1),
                  input_cpu_keep.slice(0, b0, b1),
                  weight_cpu_keep,
                  std::nullopt,
                  c10::SymIntArrayRef(stride_v),
                  c10::SymIntArrayRef(padding_v),
                  c10::SymIntArrayRef(dilation_v),
                  transposed,
                  c10::SymIntArrayRef(output_padding_v),
                  groups_v,
                  dw_mask);
              accum.add_(std::get<1>(grads).to(at::ScalarType::Float));
            }
            return accum.to(weight_cpu_keep.scalar_type());
          }

          auto grads = at::_ops::convolution_backward::call(
              go_cpu_keep,
              input_cpu_keep,
              weight_cpu_keep,
              std::nullopt,
              c10::SymIntArrayRef(stride_v),
              c10::SymIntArrayRef(padding_v),
              c10::SymIntArrayRef(dilation_v),
              transposed,
              c10::SymIntArrayRef(output_padding_v),
              groups_v,
              dw_mask);
          return std::get<1>(grads);
        });
    has_overlapped_dw = true;
    cpu_mask[1] = false;
  }

  std::optional<at::Tensor> s2;
  if (!w3_dx && !full_dx && output_mask[0] && npu_mode > 0) {
    struct Choice { ~Choice() { g_conv_choice = 0; } } choice_reset;
    g_conv_choice = dx_choice;
    s2 = stride2_input_grad(grad_output, input, weight, stride, padding, dilation, transposed,
                            output_padding, groups);
  }
  if (!w3_dx && !full_dx && output_mask[0] && npu_mode > 0) {
    if (s2) {
      gi = *s2;
      cpu_mask[0] = false;
      // A dX on the NPU like any other: the async dW batch must start after it
      // (async_dw_maybe_kick), not queue in front of it.
      async_dw_count_dx();
    }
  }
  // The CPU dW overlap above makes dY host-current, which can drop the rows
  // the dX plan reads directly: plan again (packed input), or the CPU takes it.
  if (w3_dx && w3_dx_plan->in_rs && !conv_direct_input(grad_output)) {
    struct Choice { ~Choice() { g_conv_choice = 0; } } choice_reset;
    g_conv_choice = dx_choice;
    w3_dx_plan = w3_slot->plan(grad_output, weight, true, stride, padding, dilation, transposed,
                               output_padding, groups);
    w3_dx = w3_dx_plan ? w3_slot->stream(*w3_dx_plan) : nullptr;
  }
  if (w3_dx) {
    gi = defer_dx_for_epilogue(grad_output, input, weight, *w3_dx_plan, w3_dx);
    if (!gi.defined()) {
      g_conv_out_use = lazy_output_use("aten::convolution_backward_overrideable", 0);
      gi = w3_slot->input_grad(grad_output, weight, *w3_dx_plan, *w3_dx,
                               w3_dw_job ? &w3_dy_packed : nullptr);
      g_conv_out_use = {};
    }
    // The dX packed dY exactly as dW needs it (same chunks: dX's input
    // channels are dW's output channels).
    if (w3_dw_job) w3_dw_job->d_buf = std::move(w3_dy_packed);
    async_dw_count_dx();
    cpu_mask[0] = false;
  } else if (full_dx) {
    TORCH_CHECK(full_dx_owner != nullptr, "full-frame dX runtime owner missing");
    gi = full_dx_owner->input_grad(grad_output, weight, *full_dx);
    cpu_mask[0] = false;
  }

  if (w3_dw_job) {
    // Snapshot X and dY now; only the NPU dispatch is deferred to the gradient's
    // first reader.
    w3_dw_slot->pack_operands(input, grad_output, *w3_dw_plan, *w3_dw_job);
    auto* gw_ptr = static_cast<uint16_t*>(cpu_alias(gw).data_ptr());
    auto* rt = w3_dw_slot.get();
    if (auto* q = adam_engine::dw_target(weight, *w3_dw_plan, *rt)) {
      // Plan step 5: the dW into the weight's optimizer state (G); the
      // gradient tensor is filled from there only if something reads it.
      auto into_state = std::make_shared<DeferredHostJob>([job = w3_dw_job, rt, plan = *w3_dw_plan, s = q->s]() {
        rt->compute_state(s->bo, plan, *job);
        *job = Conv3x3wDwJob();
      });
      into_state->ends_dw_epoch = false;  // its reader (g_read or the engine) ends it
      auto read = std::make_shared<DeferredHostJob>([into_state, q, gw_ptr]() {
        into_state->run_or_wait();
        adam_engine::unpack_g(*q, gw_ptr);
      });
      set_pending_host_write(gw, read);
      q->g_job = into_state;
      q->g_read = read;
      q->g_rt = rt;
      q->g_plan = *w3_dw_plan;
      q->g_dw = w3_dw_job;
      q->g_grad = allocation_from_tensor(gw);
      q->g_epoch = write_epoch_of(gw);
      // Not on the async launcher: the step plan runs it in the weight-update
      // submission (with every other weight's dW and the optimizer step).
      // TODO: start that submission's dW part asynchronously after the last
      // dX; revisit when a measured gap between the last dX and the
      // optimizer node shows NPU idle time worth it.
    } else {
      auto host_job = std::make_shared<DeferredHostJob>(
          [job = w3_dw_job, gw_ptr, rt, plan = *w3_dw_plan]() {
            rt->compute(gw_ptr, plan, *job);
            *job = Conv3x3wDwJob();
          });
      set_pending_host_write(gw, host_job);
      if (async_dw_enabled()) {
        DeferredJobLauncher::instance().add(host_job);
      }
    }
  }
  async_dw_maybe_kick();

  if (cpu_mask[0] || cpu_mask[1] || cpu_mask[2]) {
    ScopedMappedCpu mapped_phase("aten::convolution_backward.cpu_mapped");
    ensure_host_current(grad_output);
    ensure_host_current(input);
    ensure_host_current(weight);
    auto go_cpu = cpu_alias(grad_output);
    auto input_cpu = cpu_alias(input);
    if (input.dim() == 4) {
      const bool input_cl =
          input.is_contiguous(at::MemoryFormat::ChannelsLast);
      const bool grad_cl =
          grad_output.is_contiguous(at::MemoryFormat::ChannelsLast);
      if (input_cl && !grad_cl) {
        go_cpu = go_cpu.contiguous(at::MemoryFormat::ChannelsLast);
      } else if (!input_cl && grad_cl && input.is_contiguous()) {
        go_cpu = go_cpu.contiguous(at::MemoryFormat::Contiguous);
      }
    }
    auto weight_cpu = cpu_alias(weight);

    std::vector<c10::SymInt> bias_size_vec;
    at::OptionalSymIntArrayRef bias_sizes = std::nullopt;
    if (cpu_mask[2]) {
      bias_size_vec.emplace_back(
          transposed ? weight.sym_size(1) * groups : weight.sym_size(0));
      bias_sizes = c10::SymIntArrayRef(bias_size_vec);
    }

    // convolution_backward has no real out= kernel, so compute exactly the
    // requested gradients functionally and adopt them (no dBias for
    // bias-free convs, no temporary-to-output copies).
    std::tuple<at::Tensor, at::Tensor, at::Tensor> grads;
    {
      AdoptHostAllocations adopt;
      grads = at::_ops::convolution_backward::call(
          go_cpu,
          input_cpu,
          weight_cpu,
          bias_sizes,
          stride,
          padding,
          dilation,
          transposed,
          output_padding,
          groups,
          cpu_mask);
    }
    if (cpu_mask[0]) gi = adopt_or_copy(std::get<0>(grads));
    if (cpu_mask[1]) gw = adopt_or_copy(std::get<1>(grads));
    if (cpu_mask[2]) gb = adopt_or_copy(std::get<2>(grads));
  }

  if (has_overlapped_dw) {
    gw = xdna_from_cpu(overlapped_dw.get());
  }

  return {gi, gw, gb};
}


// Fused RNN cells.  ATen's LSTM/GRU send every non-CPU device
// (is_privateuseone()) to these CUDA-only fused cells, which have no CPU
// kernel to fall back to.  Same math and workspace layout as the CUDA kernels
// (activated gates for LSTM; r, z, n, hx, hn for GRU), computed in FP32.
at::Tensor xdna_host_f32(const at::Tensor& t) {
  ensure_host_current(t);
  return cpu_alias(t).to(at::kFloat);
}

at::Tensor xdna_result(const at::Tensor& f32, at::ScalarType dtype) {
  at::Tensor cpu;
  {
    AdoptHostAllocations adopt;
    cpu = f32.to(dtype).contiguous();
  }
  return adopt_or_copy(cpu);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_lstm_cell_xdna(
    const at::Tensor& input_gates,
    const at::Tensor& hidden_gates,
    const at::Tensor& cx,
    const std::optional<at::Tensor>& input_bias,
    const std::optional<at::Tensor>& hidden_bias) {
  ScopedMappedCpu mapped_phase("aten::_thnn_fused_lstm_cell");
  const auto dtype = input_gates.scalar_type();
  auto gates = xdna_host_f32(input_gates) + xdna_host_f32(hidden_gates);
  if (input_bias.has_value() && input_bias->defined()) {
    gates = gates + xdna_host_f32(*input_bias) + xdna_host_f32(*hidden_bias);
  }
  auto chunks = gates.chunk(4, 1);
  auto i = chunks[0].sigmoid();
  auto f = chunks[1].sigmoid();
  auto g = chunks[2].tanh();
  auto o = chunks[3].sigmoid();
  auto cy = f * xdna_host_f32(cx) + i * g;
  auto hy = o * cy.tanh();
  auto workspace = at::cat({i, f, g, o}, 1);
  return {xdna_result(hy, dtype), xdna_result(cy, dtype), xdna_result(workspace, dtype)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_lstm_cell_backward_xdna(
    const std::optional<at::Tensor>& grad_hy,
    const std::optional<at::Tensor>& grad_cy,
    const at::Tensor& cx,
    const at::Tensor& cy,
    const at::Tensor& workspace,
    bool has_bias) {
  ScopedMappedCpu mapped_phase("aten::_thnn_fused_lstm_cell_backward_impl");
  const auto dtype = workspace.scalar_type();
  auto ws = xdna_host_f32(workspace).chunk(4, 1);
  const auto& i = ws[0];
  const auto& f = ws[1];
  const auto& g = ws[2];
  const auto& o = ws[3];
  auto cy_f = xdna_host_f32(cy);
  auto tanh_cy = cy_f.tanh();
  const bool has_ghy = grad_hy.has_value() && grad_hy->defined();
  const bool has_gcy = grad_cy.has_value() && grad_cy->defined();
  auto ghy = has_ghy ? xdna_host_f32(*grad_hy) : at::zeros_like(cy_f);
  auto gcy = has_gcy ? xdna_host_f32(*grad_cy) : at::zeros_like(cy_f);
  auto gc = gcy + ghy * o * (1 - tanh_cy * tanh_cy);
  auto gi = gc * g * i * (1 - i);
  auto gf = gc * xdna_host_f32(cx) * f * (1 - f);
  auto gg = gc * i * (1 - g * g);
  auto go = ghy * tanh_cy * o * (1 - o);
  auto grad_gates = at::cat({gi, gf, gg, go}, 1);
  auto grad_cx = gc * f;
  at::Tensor grad_bias;
  if (has_bias) grad_bias = xdna_result(grad_gates.sum(0), dtype);
  return {xdna_result(grad_gates, dtype), xdna_result(grad_cx, dtype), grad_bias};
}

std::tuple<at::Tensor, at::Tensor> fused_gru_cell_xdna(
    const at::Tensor& input_gates,
    const at::Tensor& hidden_gates,
    const at::Tensor& hx,
    const std::optional<at::Tensor>& input_bias,
    const std::optional<at::Tensor>& hidden_bias) {
  ScopedMappedCpu mapped_phase("aten::_thnn_fused_gru_cell");
  const auto dtype = input_gates.scalar_type();
  auto ig = xdna_host_f32(input_gates);
  auto hg = xdna_host_f32(hidden_gates);
  if (input_bias.has_value() && input_bias->defined()) {
    ig = ig + xdna_host_f32(*input_bias);
    hg = hg + xdna_host_f32(*hidden_bias);
  }
  auto ic = ig.chunk(3, 1);
  auto hc = hg.chunk(3, 1);
  auto r = (ic[0] + hc[0]).sigmoid();
  auto z = (ic[1] + hc[1]).sigmoid();
  auto n = (ic[2] + r * hc[2]).tanh();
  auto hx_f = xdna_host_f32(hx);
  auto hy = n + z * (hx_f - n);
  auto workspace = at::cat({r, z, n, hx_f, hc[2]}, 1);
  return {xdna_result(hy, dtype), xdna_result(workspace, dtype)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
fused_gru_cell_backward_xdna(
    const at::Tensor& grad_hy,
    const at::Tensor& workspace,
    bool has_bias) {
  ScopedMappedCpu mapped_phase("aten::_thnn_fused_gru_cell_backward");
  const auto dtype = workspace.scalar_type();
  auto ws = xdna_host_f32(workspace).chunk(5, 1);
  const auto& r = ws[0];
  const auto& z = ws[1];
  const auto& n = ws[2];
  const auto& hx = ws[3];
  const auto& hn = ws[4];
  auto ghy = xdna_host_f32(grad_hy);
  auto gz = ghy * (hx - n) * z * (1 - z);
  auto ghx = ghy * z;
  auto gn = ghy * (1 - z) * (1 - n * n);
  auto ghn = gn * r;
  auto gr = gn * hn * r * (1 - r);
  auto grad_input_gates = at::cat({gr, gz, gn}, 1);
  auto grad_hidden_gates = at::cat({gr, gz, ghn}, 1);
  at::Tensor grad_input_bias, grad_hidden_bias;
  if (has_bias) {
    grad_input_bias = xdna_result(grad_input_gates.sum(0), dtype);
    grad_hidden_bias = xdna_result(grad_hidden_gates.sum(0), dtype);
  }
  return {xdna_result(grad_input_gates, dtype),
          xdna_result(grad_hidden_gates, dtype),
          xdna_result(ghx, dtype),
          grad_input_bias,
          grad_hidden_bias};
}

// ---------------------------------------------------------------------------
// Lazy graph (XDNA_LAZY_GRAPH=1): every eligible op on xdna is recorded, not
// run.  The base for scheduling and fusing whole chains (plan part A); on its
// own it only defers work.
//
// * A fresh output is a tensor whose storage has no buffer yet (a
//   DeferredMarker).  A write into an existing tensor (out=, in-place) is a
//   pending writer of its storage.
// * A recorded node runs, with everything it depends on, when its bytes are
//   needed: an eager op takes the storage as an argument (view arguments
//   excepted: a view shares the storage and resolves when read), or native
//   code reads it (allocation_from_tensor).
// * Ordering: a node depends on the producers of its inputs, the pending
//   writers of what it reads, and (for what it writes) the earlier readers and
//   writers.  Dependencies run in record order through the same kernels as
//   eager mode, so results are the eager results.
//
// Eligible: not a seeded random op (RNG draws keep their eager order), not a
// metadata-only in-place op, returns that are fresh tensors or the written
// arguments, at least one xdna tensor, no CPU tensor except 0-dim scalars,
// and a meta kernel (proof that output shapes do not depend on the data).
// Fresh output shapes and dtypes are learned from the first eager run with
// the same argument shapes: PyTorch's meta kernels assume CUDA rules for
// every non-CPU device (float BatchNorm statistics), the XDNA kernels follow
// CPU rules.

// On by default: the step planner, its chains, the weight-update submission
// and replay all work on the recorded graph.  XDNA_LAZY_GRAPH=0 runs every op
// at its call (to see an error where the op is called).
bool lazy_graph_enabled() {
  static const bool on = [] {
    const char* raw = std::getenv("XDNA_LAZY_GRAPH");
    return raw == nullptr || std::strcmp(raw, "0") != 0;
  }();
  return on;
}

// XDNA_LAZY_GRAPH_DEBUG=1: one stderr line per recorded, eager and run op,
// and the meta kernel errors.
bool lazy_debug() {
  static const bool on = std::getenv("XDNA_LAZY_GRAPH_DEBUG") != nullptr;
  return on;
}

std::recursive_mutex& lazy_graph_mutex() {
  static auto* m = new std::recursive_mutex();  // process lifetime
  return *m;
}

std::atomic<uint64_t> g_lg_seq{0}, g_lg_recorded{0}, g_lg_executed{0}, g_lg_dropped{0},
    g_lg_flushes{0}, g_lg_eager{0}, g_lg_moved{0}, g_lg_copied{0}, g_lg_meta_calls{0},
    g_lg_learned{0};

// Per-op counters for lazy_graph_stats(): ops that ran at once (and why), and
// eager ops that had to run recorded nodes first.
struct LazyGraphCounts {
  std::mutex m;
  std::map<std::string, uint64_t> eager, flush;
};
LazyGraphCounts& lazy_graph_counts() {
  static auto* c = new LazyGraphCounts();
  return *c;
}
void lazy_count(std::map<std::string, uint64_t> LazyGraphCounts::*map, const c10::OperatorHandle& op,
                const char* reason) {
  if (!profile_mapped_cpu()) return;
  std::string key = op.schema().name();
  if (!op.schema().overload_name().empty()) key += "." + op.schema().overload_name();
  if (reason) key += std::string(" (") + reason + ")";
  auto& c = lazy_graph_counts();
  std::lock_guard<std::mutex> guard(c.m);
  ++(c.*map)[key];
}

// One return of a recorded op: a written argument, or a fresh tensor.
struct DeferredOutMeta {
  int alias_arg = -1;
  bool defined = false;
  std::vector<int64_t> sizes, strides;
  at::ScalarType dtype = at::ScalarType::Undefined;
};

struct DeferredNode {
  explicit DeferredNode(c10::OperatorHandle h) : op(std::move(h)) {}
  ~DeferredNode() {
    if (!done) g_lg_dropped.fetch_add(1, std::memory_order_relaxed);
  }
  c10::OperatorHandle op;
  std::vector<c10::IValue> inputs;                    // dropped once the node ran
  // Output (out=) arguments, held weakly: their storage owns this node
  // (pending writer), so a strong reference would be a cycle, and a write
  // into a storage nobody holds need not run.  The view is rebuilt when it
  // runs.  In-place targets are also read and stay in `inputs`.
  struct WeakView {
    bool defined = false;
    c10::weak_intrusive_ptr<c10::StorageImpl> storage{c10::intrusive_ptr<c10::StorageImpl>()};
    std::vector<int64_t> sizes, strides;
    int64_t offset = 0;
    at::ScalarType dtype = at::ScalarType::Undefined;
  };
  struct WeakWrite {
    size_t arg = 0;
    bool list = false;
    std::vector<WeakView> views;
  };
  std::vector<WeakWrite> weak_writes;
  std::vector<std::shared_ptr<DeferredNode>> after;   // ordering dependencies
  std::vector<DeferredOutMeta> out_meta;
  std::vector<c10::weak_intrusive_ptr<c10::StorageImpl>> outputs;  // fresh returns
  uint64_t seq = 0;
  // The dispatch state the op was called with (below autograd), restored
  // when it runs.
  c10::impl::LocalDispatchKeySet keys = c10::impl::tls_local_dispatch_key_set();
  bool grad_mode = false;
  // The backend's own thread-local settings the kernels read.
  int conv_placement = g_conv_placement;
  c10::DeviceIndex device = g_current_device;
  bool done = false;  // ran, or failed (error set)
  std::exception_ptr error;
};

void deferred_marker_deleter(void* ctx) {
  delete static_cast<DeferredMarker*>(ctx);
}

DeferredMarker* marker_of(c10::StorageImpl* storage) {
  return storage != nullptr && storage->data_ptr().get_deleter() == &deferred_marker_deleter
      ? static_cast<DeferredMarker*>(storage->data_ptr().get_context())
      : nullptr;
}

LazyAccess* lazy_access_of(c10::StorageImpl* storage) {
  if (auto* marker = marker_of(storage)) return &marker->access;
  if (auto* allocation = xdna_allocation_of(storage)) return &allocation->lazy_access;
  return nullptr;
}

template <class F>
void for_each_tensor(const c10::IValue& iv, F&& f) {
  if (iv.isTensor()) {
    f(iv.toTensor());
  } else if (iv.isTensorList()) {
    for (const at::Tensor t : iv.toTensorList()) f(t);
  } else if (iv.isList()) {
    for (const auto& e : iv.toListRef()) {
      if (e.isTensor()) f(e.toTensor());
    }
  }
}

bool is_xdna(const at::Tensor& t) {
  return t.defined() && t.device().type() == kXdnaType;
}

// Drops readers that died or ran, so the lists of long-lived storages (the
// parameters) stay short.
void prune_readers(std::vector<std::weak_ptr<DeferredNode>>& readers) {
  if (readers.size() < 16) return;
  readers.erase(std::remove_if(readers.begin(), readers.end(),
                               [](const std::weak_ptr<DeferredNode>& w) {
                                 auto n = w.lock();
                                 return !n || n->done;
                               }),
                readers.end());
}

// The deferred output `so` takes the computed result `r`: its buffer (with the
// XdnaAllocation, so a local lazy value, kept rows or a pending dW move along)
// when the layout matches and nothing else holds it, else a copy.
void adopt_result(const c10::intrusive_ptr<c10::StorageImpl>& so, const DeferredOutMeta& meta,
                  at::Tensor r, const c10::OperatorHandle& op) {
  auto* marker = marker_of(so.get());
  // An undefined result keeps the marker: a later read fails with "data is
  // not allocated".
  if (marker == nullptr || !r.defined()) return;
  TORCH_CHECK(r.sizes().equals(meta.sizes) && r.scalar_type() == meta.dtype,
              "XDNA lazy graph: ", op.schema().name(), " returned ", r.sizes(), " ",
              r.scalar_type(), " where its first run with the same argument shapes returned ",
              c10::IntArrayRef(meta.sizes), " ", meta.dtype,
              " (set XDNA_LAZY_GRAPH=0 for this workload)");
  LazyAccess access = std::move(marker->access);
  at::DataPtr old;
  const bool movable = is_xdna(r) && r.storage_offset() == 0 &&
      r.strides().equals(meta.strides) && !r.is_conj() && !r.is_neg() && r.use_count() == 1 &&
      r.storage().use_count() == 1 && xdna_allocation_of(r.storage().unsafeGetStorageImpl()) &&
      r.storage().nbytes() >= so->nbytes();
  if (movable) {
    auto* sr = r.storage().unsafeGetStorageImpl();
    const size_t nbytes = sr->nbytes();
    at::DataPtr data = sr->set_data_ptr(at::DataPtr(nullptr, r.device()));
    sr->set_nbytes(0);
    old = so->set_data_ptr(std::move(data));
    so->set_nbytes(nbytes);
    // A local lazy value moved with the buffer: its sources must materialize
    // it (now through `so`) before they change.
    auto* allocation = xdna_allocation_of(so.get());
    std::shared_ptr<XdnaVirtualValue> value;
    {
      std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
      value = allocation->virtual_value;
    }
    if (value) {
      for (const auto& seg : value->segments) {
        auto* src = allocation_from_tensor(seg.source);
        std::lock_guard<std::mutex> guard(src->virtual_mutex);
        src->dependents.push_back(c10::weak_intrusive_ptr<c10::StorageImpl>(so));
      }
    }
    g_lg_moved.fetch_add(1, std::memory_order_relaxed);
  } else {
    old = so->set_data_ptr(g_xdna_allocator.allocate(so->nbytes()));
    auto impl = c10::make_intrusive<c10::TensorImpl>(
        c10::TensorImpl::VIEW, c10::Storage(so), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
        caffe2::TypeMeta::fromScalarType(meta.dtype));
    impl->set_sizes_and_strides(meta.sizes, meta.strides);
    at::Tensor(std::move(impl)).copy_(r);
    g_lg_copied.fetch_add(1, std::memory_order_relaxed);
  }
  xdna_allocation_of(so.get())->lazy_access = std::move(access);
}

// A new tensor object viewing `storage`.  Kernels read the autograd version
// (packed-copy tags), so it gets its own counter starting at `version`.
at::Tensor tensor_on_storage(c10::intrusive_ptr<c10::StorageImpl> storage, at::IntArrayRef sizes,
                             at::IntArrayRef strides, int64_t offset, at::ScalarType dtype,
                             uint32_t version = 0) {
  // The VIEW constructor adds no autograd keys; without ADInplaceOrView the
  // tensor would be an inference tensor, which has no version counter.
  const auto keys = c10::DispatchKeySet(c10::DispatchKey::PrivateUse1)
                        .add(c10::DispatchKey::ADInplaceOrView)
                        .add(c10::DispatchKey::AutogradPrivateUse1);
  auto impl = c10::make_intrusive<c10::TensorImpl>(
      c10::TensorImpl::VIEW, c10::Storage(std::move(storage)), keys,
      caffe2::TypeMeta::fromScalarType(dtype));
  impl->set_sizes_and_strides(sizes, strides);
  impl->set_storage_offset(offset);
  impl->set_version_counter(c10::VariableVersion(version));
  return at::Tensor(std::move(impl));
}

// The node's arguments with its written views rebuilt; false if nothing it
// writes or returns is alive any more (the node need not run).
bool node_arguments(const DeferredNode& n, torch::jit::Stack& stack) {
  stack.assign(n.inputs.begin(), n.inputs.end());
  bool needed = n.weak_writes.empty();
  for (const auto& w : n.outputs) needed = needed || w.use_count() > 0;
  std::vector<std::vector<at::Tensor>> rebuilt;
  for (const auto& ww : n.weak_writes) {
    std::vector<at::Tensor> views;
    for (const auto& v : ww.views) {
      if (!v.defined) {
        views.emplace_back();
      } else if (auto storage = v.storage.lock()) {
        views.push_back(tensor_on_storage(std::move(storage), v.sizes, v.strides, v.offset, v.dtype));
        needed = true;
      } else {
        // Dead target of a write that still has to run for its other effects.
        views.push_back(at::empty_strided(v.sizes, v.strides,
                                          at::TensorOptions().dtype(v.dtype).device(kXdnaType)));
      }
    }
    if (ww.list) {
      stack[ww.arg] = c10::List<at::Tensor>(views);
    } else {
      stack[ww.arg] = views.at(0);
    }
  }
  return needed;
}

// Graph capture (lazy_graph_capture_begin/end, plan step 4): every node that
// runs inside the window, described before it runs, as JSON for the planner.
// A storage is identified by a small id; a fresh output always gets a new id
// (a freed storage's address can be reused within the window).  Guarded by
// lazy_graph_mutex() (nodes run under it).
struct LazyCapture {
  bool on = false;
  std::unordered_map<const c10::StorageImpl*, int64_t> sid;
  int64_t next = 0;
  std::string json;
  size_t nodes = 0;
};
LazyCapture& lazy_capture() {
  static auto* c = new LazyCapture();  // process lifetime
  return *c;
}

int64_t capture_sid(LazyCapture& c, const c10::StorageImpl* st, bool fresh) {
  if (fresh) return c.sid[st] = c.next++;
  auto [it, added] = c.sid.emplace(st, c.next);
  if (added) ++c.next;
  return it->second;
}

void capture_ints(std::string& o, c10::IntArrayRef v) {
  o += '[';
  for (size_t i = 0; i < v.size(); ++i) o += (i ? "," : "") + std::to_string(v[i]);
  o += ']';
}

void capture_tensor(std::string& o, LazyCapture& c, const at::Tensor& t) {
  if (!t.defined()) {
    o += "null";
    return;
  }
  o += "{\"s\":" + std::to_string(capture_sid(c, t.storage().unsafeGetStorageImpl(), false)) + ",\"sh\":";
  capture_ints(o, t.sizes());
  o += ",\"st\":";
  capture_ints(o, t.strides());
  o += ",\"o\":" + std::to_string(t.storage_offset()) + ",\"dt\":\"" + c10::toString(t.scalar_type()) +
       "\",\"x\":" + (is_xdna(t) ? "1" : "0") + "}";
}

void capture_value(std::string& o, LazyCapture& c, const c10::IValue& iv) {
  if (iv.isTensor()) {
    capture_tensor(o, c, iv.toTensor());
  } else if (iv.isTensorList()) {
    o += '[';
    bool first = true;
    for (const at::Tensor t : iv.toTensorList()) {
      if (!first) o += ',';
      first = false;
      capture_tensor(o, c, t);
    }
    o += ']';
  } else if (iv.isNone()) {
    o += "null";
  } else if (iv.isBool()) {
    o += iv.toBool() ? "true" : "false";
  } else if (iv.isInt()) {
    o += std::to_string(iv.toInt());
  } else if (iv.isDouble()) {
    char b[32];
    std::snprintf(b, sizeof b, "%.9g", iv.toDouble());
    o += std::isfinite(iv.toDouble()) ? b : "null";
  } else if (iv.isIntList()) {
    capture_ints(o, iv.toIntVector());
  } else if (iv.isList()) {
    o += '[';
    bool first = true;
    for (const auto& e : iv.toListRef()) {
      if (!first) o += ',';
      first = false;
      capture_value(o, c, e);
    }
    o += ']';
  } else {
    o += "\"" + std::string(iv.tagKind()) + "\"";
  }
}

// {"op", "seq", "args": [...], "w": [indices of written args], "out": [fresh
// output or {"alias": arg}]}.
void capture_node(const DeferredNode& n) {
  auto& c = lazy_capture();
  std::string o = "{\"op\":\"" + n.op.schema().name() + "." + n.op.schema().overload_name() +
                  "\",\"seq\":" + std::to_string(n.seq) + ",\"args\":[";
  auto weak_view = [&](const DeferredNode::WeakView& v) {
    auto st = v.storage.lock();
    if (!v.defined || !st) {
      o += "null";
      return;
    }
    o += "{\"s\":" + std::to_string(capture_sid(c, st.get(), false)) + ",\"sh\":";
    capture_ints(o, v.sizes);
    o += ",\"st\":";
    capture_ints(o, v.strides);
    o += ",\"o\":" + std::to_string(v.offset) + ",\"dt\":\"" + c10::toString(v.dtype) + "\",\"x\":1}";
  };
  for (size_t i = 0; i < n.inputs.size(); ++i) {
    if (i) o += ',';
    // out= targets are held weakly (not in inputs).
    const auto ww = std::find_if(n.weak_writes.begin(), n.weak_writes.end(),
                                 [&](const auto& w) { return w.arg == i; });
    if (ww == n.weak_writes.end()) {
      capture_value(o, c, n.inputs[i]);
    } else if (ww->list) {
      o += '[';
      for (size_t k = 0; k < ww->views.size(); ++k) {
        if (k) o += ',';
        weak_view(ww->views[k]);
      }
      o += ']';
    } else {
      weak_view(ww->views.at(0));
    }
  }
  o += "],\"w\":[";
  const auto& args = n.op.schema().arguments();
  bool first = true;
  for (size_t i = 0; i < args.size(); ++i) {
    if (args[i].alias_info() && args[i].alias_info()->isWrite()) {
      o += (first ? "" : ",") + std::to_string(i);
      first = false;
    }
  }
  o += "],\"out\":[";
  for (size_t j = 0; j < n.out_meta.size(); ++j) {
    if (j) o += ',';
    const auto& m = n.out_meta[j];
    if (m.alias_arg >= 0) {
      o += "{\"alias\":" + std::to_string(m.alias_arg) + "}";
      continue;
    }
    auto so = j < n.outputs.size() ? n.outputs[j].lock() : c10::intrusive_ptr<c10::StorageImpl>();
    if (!m.defined || !so) {
      o += "null";
      continue;
    }
    o += "{\"s\":" + std::to_string(capture_sid(c, so.get(), true)) + ",\"sh\":";
    capture_ints(o, m.sizes);
    o += ",\"st\":";
    capture_ints(o, m.strides);
    o += ",\"dt\":\"" + std::string(c10::toString(m.dtype)) + "\"}";
  }
  o += "]}";
  c.json += (c.nodes++ ? ",\n" : "") + o;
}

void execute_node(DeferredNode& n) {
  if (!n.done && lazy_capture().on) capture_node(n);
  if (!n.done && lazy_debug()) std::fprintf(stderr, "lazy run #%lu %s\n", (unsigned long)n.seq, n.op.schema().name().c_str());
  if (n.done) {
    if (n.error) std::rethrow_exception(n.error);
    return;
  }
  torch::jit::Stack stack;
  if (!node_arguments(n, stack)) {
    n.done = true;  // writes only into storages that died: dropped
    n.inputs.clear();
    n.after.clear();
    g_lg_dropped.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  try {
    LazyInside inside;
    struct Running {
      const DeferredNode* prev = g_lazy_running;
      ~Running() { g_lazy_running = prev; }
    } running;
    g_lazy_running = &n;
    c10::impl::ForceDispatchKeyGuard keys(n.keys);
    c10::AutoGradMode grad(n.grad_mode);
    struct RestoreSettings {
      int placement = g_conv_placement;
      c10::DeviceIndex device = g_current_device;
      ~RestoreSettings() {
        g_conv_placement = placement;
        g_current_device = device;
      }
    } restore;
    g_conv_placement = n.conv_placement;
    g_current_device = n.device;
    n.op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
    TORCH_INTERNAL_ASSERT(stack.size() == n.out_meta.size(), "XDNA lazy graph: return count");
    for (size_t j = 0; j < stack.size(); ++j) {
      if (n.out_meta[j].alias_arg >= 0) continue;
      auto so = n.outputs[j].lock();
      if (!so || !stack[j].isTensor()) continue;
      at::Tensor r = std::move(stack[j]).toTensor();
      stack[j] = c10::IValue();
      adopt_result(so, n.out_meta[j], std::move(r), n.op);
    }
  } catch (const std::exception& e) {
    n.done = true;
    n.inputs.clear();
    n.after.clear();
    try {
      TORCH_CHECK(false, "XDNA lazy graph: the deferred ", n.op.schema().name(),
                  " failed when its result was needed (set XDNA_LAZY_GRAPH=0 to see the "
                  "error where the op is called): ", e.what());
    } catch (...) {
      n.error = std::current_exception();
    }
    std::rethrow_exception(n.error);
  }
  n.done = true;
  n.inputs.clear();
  n.after.clear();
  g_lg_executed.fetch_add(1, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Plan step 4 (c): forward chains of the conv3x3w stage engines among the
// nodes a flush runs, so a chain runs as one NPU submission.  c1 stage set:
// 3x3 stride-1 conv without bias, 128 -> 128 channels, bf16, width <= 64
// (conv3x3w.py stats / prologue streams); training BatchNorm of such a conv's
// output (coef); LeakyReLU / ReLU of another stage (the consumers'
// prologues); an add of two tensors, at least one a stage's (sum stream, a
// prologue per source).  src links point at the stage that produced an
// input; an input with no link comes from outside the chain.
struct ChainStage {
  enum Kind { Conv, Bn, Act, Add, Pool } kind;
  size_t node = 0;          // index into the flush's order
  int src = -1, src2 = -1;  // stages feeding it (-1: a tensor from outside)
  bool im2col = false;      // Conv: a 1x1 conv of its input's im2col (im2col_operands)
  bool tconv = false;       // Conv: a 4x4 stride-2 transposed conv (step_plan::tconv_node)
};
struct ForwardChain {
  std::vector<ChainStage> stages;
  std::string program;  // the xclbin it runs on (step_plan::program_for)
};

namespace chain_match {
const at::Tensor* tensor_arg(const DeferredNode& n, size_t i) {
  return i < n.inputs.size() && n.inputs[i].isTensor() ? &n.inputs[i].toTensor() : nullptr;
}
bool ints_are(const c10::IValue& v, int64_t x) {
  if (!v.isIntList()) return false;
  for (auto e : v.toIntVector())
    if (e != x) return false;
  return true;
}
// The whole fresh output of a node: offset 0, contiguous, same storage.
bool whole(const at::Tensor& t) {
  return t.defined() && t.storage_offset() == 0 && t.is_contiguous() &&
         t.scalar_type() == at::ScalarType::BFloat16 && t.dim() == 4 && is_xdna(t);
}
}  // namespace chain_match

// Debug (lazy_chain_dry_run): the chains each flush matched, not executed.
struct ChainDryRun {
  bool on = false;
  std::vector<std::string> found;
};
ChainDryRun& chain_dry_run() {
  static auto* d = new ChainDryRun();  // process lifetime
  return *d;
}


// Runs `root` and every recorded node it depends on, in record order.
// ---------------------------------------------------------------------------
// Plan step 4: the step planner (NPU_Execution_Architecture_v3 section 4).
// A pure function from the captured step graph to a plan of the WHOLE
// graph: every node is placed (an engine stage, a fragment of one, a result
// made lazy by a fusion, or the host with a reason), and the stages are
// grouped into submissions (one joined NPU stream each) on a program.
// The catalogue is what the chain executors run today: conv 3x3 s1 128 ch
// (forward with stats, dX with epilogue / identity skip), BatchNorm forward
// (coef stage + consumer prologue) and backward (coef bwd + sum), LeakyReLU /
// ReLU forward (consumer prologue), LeakyReLU backward (dX epilogue), residual
// add (sum stage, identity tap).  New engines (plan step 5) are new entries.
// Submissions: stages in record order; a stage joins the open submission of
// its program and grid when everything it reads is ready at that
// submission's start (made before it, or by an earlier submission, or by a
// stage of it that it links to) and no node in between writes it; else a new
// submission starts at the stage.  So a host node between two stages (a
// crossing) splits them.  Programs: each stage needs some optional code
// fragments (stats, coef, epilogue); a submission runs on the program of
// exactly its stages' fragments (program_for), and a stage whose fragments
// would overflow the program memory starts a new submission (design case A).
// Channels: every handoff is 64 (narrow rows) or 128 channels wide, each
// stage reading and writing its tensors' own widths.
namespace step_plan {

// Optional fragments (conv3x3w.py window_program FRAGMENTS).  A program
// keeps exactly the fragments its submission needs ("stats+coef"); "base"
// keeps the epilogue and is the per-op convs' own program (no switch), so a
// submission it covers runs there.  "" when the fragments do not fit the
// program memory or their size is unknown (never counted as zero).
enum Fragment : unsigned { kStats = 1, kCoef = 2, kEpilogue = 4, kPhase = 8, kPool = 16, kMax = 32 };
constexpr const char* kFragmentNames[] = {"stats", "coef", "epilogue", "phase", "pool", "max"};
constexpr int kFragments = 6;
constexpr int64_t kProgramBytes = 16384;
// Linked code bytes per program name (its largest core), from the build
// reports in the conv cache (set_program_code): exact for a built program.
// An unbuilt set is estimated from the probes: "none" (no fragment) plus
// each single-fragment program's increment.  Shared helpers are counted per
// fragment, so the estimate errs high; alignment can make it err low by a
// few bytes, which the program's own build check catches (case A).
// TODO: a set estimated to fit but failing its build falls back per op;
// revisit when the whole-step partition (plan B5) caches verified results.
std::map<std::string, int64_t>& program_code() {
  static auto* code = new std::map<std::string, int64_t>();  // set once at configure time
  return *code;
}
std::string program_for(unsigned needs) {
  if ((needs & ~unsigned(kEpilogue)) == 0) return "base";
  std::string name;
  for (int f = 0; f < kFragments; ++f)
    if (needs & (1u << f)) name += (name.empty() ? "" : "+") + std::string(kFragmentNames[f]);
  const auto& code = program_code();
  if (auto it = code.find(name); it != code.end()) return it->second <= kProgramBytes ? name : "";
  auto core = code.find("none");
  if (core == code.end()) return "";
  int64_t bytes = core->second;
  for (int f = 0; f < kFragments; ++f) {
    if (!(needs & (1u << f))) continue;
    auto one = code.find(kFragmentNames[f]);
    if (one == code.end()) return "";
    bytes += one->second - core->second;
  }
  return bytes <= kProgramBytes ? name : "";
}

// The engine catalogue (xdna_train/planner_catalogue.py, set by
// set_planner_catalogue): per graph op its lowering, i.e. the named check
// that accepts the node and fills its stage, the fragments the stage adds to
// its program, and for an attached epilogue the gradient producers it can
// follow, in order.  The planner core dispatches through it; an op without
// an entry runs on the host ("no engine").
struct Lowering {
  std::string name, check, executor;
  std::vector<std::string> stages, sources;
  unsigned needs = 0;
};
struct Catalogue {
  std::vector<Lowering> lowerings;
  std::unordered_map<std::string, size_t> by_op;
  std::unordered_set<std::string> in_place;  // ops whose written self is the stage's output
  const Lowering* find(const std::string& op) const {
    auto it = by_op.find(op);
    return it == by_op.end() ? nullptr : &lowerings[it->second];
  }
  // The fragments a stage of this kind adds (the lowering that makes it first).
  unsigned stage_needs(const std::string& kind) const {
    for (const auto& l : lowerings)
      if (!l.stages.empty() && l.stages[0] == kind) return l.needs;
    TORCH_CHECK(false, "XDNA planner catalogue: no lowering makes a ", kind, " stage");
  }
};
Catalogue& catalogue() {
  static auto* c = new Catalogue();  // set once at configure time
  return *c;
}
unsigned fragment_bit(const std::string& name) {
  for (int f = 0; f < kFragments; ++f)
    if (name == kFragmentNames[f]) return 1u << f;
  TORCH_CHECK(false, "XDNA planner catalogue: unknown fragment ", name);
}
// Checks and gradient sources the planner implements (the catalogue names them).
const std::unordered_set<std::string> kChecks = {"convolution", "max_pool", "batch_norm", "activation",
                                                 "activation_backward", "batch_norm_backward", "add",
                                                 "upsample_backward", "convolution_backward", "optimizer"};
const std::unordered_set<std::string> kGradientSources = {"slice", "dx", "up", "skip", "dx2", "dxt", "dx2_pair",
                                                          "pool", "add"};

struct Tensor {
  int64_t sid = -1;
  std::vector<int64_t> sizes, strides;
  int64_t offset = 0;
  std::string dtype;
  bool xdna = true;
  bool pending = false;  // a deferred output not made yet (backend graphs only)
};
struct Value {
  enum Kind { None, Tensor_, Scalar, Bool, Ints, Bools, List } kind = None;
  Tensor t;
  double num = 0;
  bool b = false;
  std::vector<int64_t> ints;
  std::vector<bool> bools;
  std::vector<Value> list;
};
struct Node {
  std::string op;  // "aten::add.Tensor": schema name "." overload
  int64_t seq = 0;
  std::vector<Value> args;
  std::vector<int> writes;          // written arguments (schema, out=)
  std::vector<std::optional<Tensor>> out;  // fresh outputs (sid, meta)
  std::vector<int> out_alias;       // per output: the argument it aliases, or -1
};
using Graph = std::vector<Node>;

// Pool: a 2x2 max pool, its output grid's stage (a pool run before the
// submission reads its input, as a stride-2 conv's phase run does).  Forward
// kinds come before Epi (forward_chain vs backward_chain).
// Dx: a conv backward's whole dX as rows (the node's result; its dW runs
// per op), when the dX is read as channel slices (a cat's backward: a
// reader per part): every slice reads its block of those rows.
// Up: likewise a nearest 2x upsample's backward read as channel slices
// (style_net: cat, then upsample): its whole result as rows (per 128-channel
// block: [the conv's dX block,] the split, the identity sum of the phases).
// Dw: a conv backward's weight gradient into its parameter's optimizer state
// (conv: that node); Opt: the optimizer step of the parameters the engine
// steps.  Both run in the weight-update submission at the optimizer node,
// after every dX of the step.
enum class Kind { Conv, Bn, Act, Add, Pool, Epi, BnB, Sum, Dx, Up, Dw, Opt };
constexpr const char* kKindNames[] = {"conv", "bn", "act", "add", "pool", "epi", "bnb", "sum", "dx", "up", "dw", "opt"};
// FromEpi: a second BatchNorm backward of an Epi stage's gradient (resnet's
// downsample: bn2 and the shortcut's BatchNorm read the same g): an identity
// conv of that g whose epilogue sums g and g z for this BatchNorm's input z.
// TODO(step 5): a second dot phase in the epilogue instead (saves a pass).
// FromPool: its gradient is a 2x2 max pool backward's (conv: that node),
// alone or added to an outside gradient (add: that add): per phase an
// identity conv of dY keeping it where the forward pool's index is that
// phase, the merge, then the identity conv with the epilogue (as FromDx2).
// FromUp: its gradient is a nearest 2x upsample's backward of a conv
// backward's dX (conv: that node, up: the upsample backward; either may be
// read as a channel slice, a cat's backward): that dX block on the full
// grid (dY from outside), the split (conv3x3w --split: its 4 phases as rows
// of 4 c channels), then an identity conv summing the phases with the
// epilogue.  c0: the first dX channel it reads (FromDx too: its gradient a
// slice of the dX), a multiple of 128.  FromUp of a Dx stage's dX
// (dx_rows) splits those rows instead.
// An add of a stage's gradient and an outside one (add: that add; in place
// too, autograd accumulating): FromPool's, FromDx2's (one stride-2 conv
// backward) and FromOutside's (both operands outside) other operand is one
// more identity source of the last conv (style_net: an encoder conv's dX
// plus its skip's slice of a decoder cat gradient).
// FromSlice: its gradient is a block-aligned channel slice of a Dx or Up
// stage's result (dz: that stage): an identity conv of that block with the
// epilogue.
// TODO: the epilogue in that stage's own last conv when no other reader
// needs the block raw (saves the identity pass).
// FromDxT: its gradient is a 4x4 stride-2 transposed conv backward's dX (a
// 4x4 stride-2 conv of dY, W_T its weight): the split of dY, the _f4 conv
// with the epilogue.
enum class Grad { FromDx, FromSkip, FromOutside, FromDx2, FromEpi, FromPool, FromUp, FromSlice, FromDxT };
struct Stage {
  Kind kind = Kind::Conv;
  int node = 0;
  int src = -1, src2 = -1;           // forward links; BnB: its Epi
  Grad grad = Grad::FromOutside;     // Epi
  int conv = -1, add = -1;           // Epi FromDx / FromSkip / FromDx2 / FromPool, Sum: the conv / pool backward, add node
  int conv2 = -1;                    // FromDx2: the second stride-2 conv backward of the add (a 1x1)
  int up = -1;                       // FromUp: the upsample backward
  int64_t c0 = 0;                    // FromDx, FromUp, FromSlice: the first dX channel of the gradient
  bool dx_rows = false;              // FromUp, Up: its dX a Dx stage's rows
  bool im2col = false;               // Conv: a KxK conv of an outside input as a 1x1 conv of its im2col
  bool tconv = false;                // Conv: a transposed conv (tconv_node)
  int dz = -1, skip = -1;            // Epi, Sum: the BnB stage of the dY, the skip's Epi stage
  int consumer = -1;                 // Epi: the BnB stage reading it
  int sub = -1;
  bool dropped = false;
};
struct Submission {
  std::string program, grid;
  std::string executor;  // the lowering's: "fwd", "bwd" (chain executors) or "weight_update"
  std::string boundary;  // why its program differs from the previous submission's ("" if it does not)
  unsigned needs = 0;  // fragments its stages use
  int start = 0;  // node: the submission runs before it
  std::vector<int> stages;
};
struct Plan {
  std::vector<Stage> stages;
  std::vector<Submission> subs;
  std::vector<std::string> placement;  // per node
  std::vector<int> dropped;            // nodes of submissions without an engine (plan_step reruns)
};

const Tensor* T(const Node& n, size_t i) {
  return i < n.args.size() && n.args[i].kind == Value::Tensor_ ? &n.args[i].t : nullptr;
}
bool ints_are(const Value& v, int64_t x) {
  if (v.kind != Value::Ints) return false;
  for (auto e : v.ints)
    if (e != x) return false;
  return true;
}
double num(const Value& v) { return v.kind == Value::Bool ? double(v.b) : v.num; }
bool contiguous(const Tensor& t) {
  int64_t st = 1;
  for (size_t d = t.sizes.size(); d-- > 0;) {
    if (t.sizes[d] != 1 && t.strides[d] != st) return false;
    st *= t.sizes[d];
  }
  return true;
}
// The whole of a 4-D bf16 NPU tensor (a stage's input or output).
bool whole(const Tensor* t) {
  return t && t->sizes.size() == 4 && t->dtype == "BFloat16" && t->xdna && t->offset == 0 && contiguous(*t);
}
// Channels a stage handoff can carry: 64 (narrow rows) or 128.
// TODO(step 5): C > 128 (several 128-channel blocks per stage), C < 64 (the
// image: a zero-padded chunk); revisit with those networks' census.
// One block of 64 / 128 channels, or C > 128 as 128-channel blocks
// (Grid::blocks; the stride-2 stages take one block only).
// Other counts are padded (Grid::pad: zero channels up to 64 / 128 / blocks).
bool single_block(int64_t c) { return c >= 1 && c <= 128; }
bool width_ok(int64_t c) { return c >= 1 && (c <= 128 || (c + 127) / 128 * 128 <= 512); }
bool per_channel(const Tensor* t, int64_t c) {
  return t && t->sizes.size() == 1 && t->sizes[0] == c && t->dtype == "BFloat16" && t->xdna;
}
// Any width: a grid wider than 64 reads its windows as 3 segments (conv_win_span).
bool grid_ok(const Tensor* t) { return whole(t) && width_ok(t->sizes[1]); }
bool same_grid(const Tensor& a, const Tensor& b) {
  return a.sizes.size() == 4 && b.sizes.size() == 4 && a.sizes[0] == b.sizes[0] && a.sizes[2] == b.sizes[2] &&
         a.sizes[3] == b.sizes[3];
}
std::string grid_of(const Tensor& t) {
  return std::to_string(t.sizes[0]) + "x" + std::to_string(t.sizes[2]) + "x" + std::to_string(t.sizes[3]);
}

// A KxK conv of few input channels (a stem): a 1x1 conv of its im2col at
// the output grid (im2col_operands), input from outside.
bool im2col_node(const Node& n) {
  const auto *x = T(n, 0), *w = T(n, 1);
  if (!x || !w || x->dtype != "BFloat16" || w->dtype != "BFloat16" || x->sizes.size() != 4 || w->sizes.size() != 4 ||
      n.args.size() < 9 || num(n.args[6]) != 0 || num(n.args[8]) != 1 || !ints_are(n.args[5], 1)) {
    return false;
  }
  const int64_t k = w->sizes[2];
  return w->sizes[3] == k && k != 1 && k != 3 && x->sizes[1] == w->sizes[1] && x->sizes[1] * k * k <= 512 &&
         n.args[3].kind == Value::Ints && n.args[3].ints.size() == 2 && n.args[4].kind == Value::Ints &&
         n.args[4].ints.size() == 2 && whole(x) && width_ok(w->sizes[0]) &&
         (n.args[2].kind == Value::None || per_channel(&n.args[2].t, w->sizes[0]));
}
// A 4x4 stride-2 pad-1 transposed conv (the autoencoder's decoder): on its
// output grid, the 4 output phases as convs of its input (class 4: the
// stride-2 dX's phase convs, W_T as their weight), then the merge.
// TODO(step 5): an input of several blocks (a phase conv source per block),
// a BatchNorm after it (stats over the merged rows).
bool tconv_node(const Node& n) {
  const auto *x = T(n, 0), *w = T(n, 1);
  return x && w && x->dtype == "BFloat16" && w->dtype == "BFloat16" && w->sizes.size() == 4 && w->sizes[2] == 4 &&
         w->sizes[3] == 4 && n.args.size() >= 9 && num(n.args[6]) != 0 && ints_are(n.args[3], 2) &&
         ints_are(n.args[4], 1) && ints_are(n.args[5], 1) && ints_are(n.args[7], 0) && num(n.args[8]) == 1 && whole(x) &&
         x->sizes[1] == w->sizes[0] && single_block(w->sizes[0]) && width_ok(w->sizes[1]) &&
         (n.args[2].kind == Value::None || per_channel(&n.args[2].t, w->sizes[1]));
}
// Its output grid.
std::string im2col_grid(const Node& n) {
  const auto &x = *T(n, 0), &w = *T(n, 1);
  const auto &s = n.args[3].ints, &pd = n.args[4].ints;
  const int64_t k = w.sizes[2];
  return std::to_string(x.sizes[0]) + "x" + std::to_string((x.sizes[2] + 2 * pd[0] - k) / s[0] + 1) + "x" +
         std::to_string((x.sizes[3] + 2 * pd[1] - k) / s[1] + 1);
}

// Why the conv3x3w stages do not take forward conv n natively, without
// the im2col ("" when they do).
std::string native_conv_reason(const Node& n) {
  const auto *x = T(n, 0), *w = T(n, 1);
  if (!x || !w || x->dtype != "BFloat16") return "conv: not bf16";
  // 3x3 (pad 1), 1x1 (pad 0: the centre tap, tap class 1), or 4x4 stride 2
  // pad 1 (conv3x3w --kernel 4: its phases' 2x2 taps).
  const bool k1 = w->sizes.size() == 4 && w->sizes[2] == 1 && w->sizes[3] == 1;
  const bool k4 = w->sizes.size() == 4 && w->sizes[2] == 4 && w->sizes[3] == 4 && ints_are(n.args[3], 2);
  if (w->sizes.size() != 4 || ((w->sizes[2] != 3 || w->sizes[3] != 3) && !k1 && !k4)) {
    return "conv: kernel " + (w->sizes.size() == 4 ? std::to_string(w->sizes[2]) + "x" + std::to_string(w->sizes[3]) : "?");
  }
  // Stride 2: its input's 2x2 phases from a phase run before the submission
  // (conv3x3w --phase), so even sizes.
  const bool s2 = ints_are(n.args[3], 2);
  if (!ints_are(n.args[3], 1) && !s2) return "conv: stride";
  if (s2 && (x->sizes.size() != 4 || x->sizes[2] % 2 || x->sizes[3] % 2)) return "conv: stride 2 with odd sizes";
  if (!ints_are(n.args[4], k1 ? 0 : 1) || !ints_are(n.args[5], 1) || num(n.args[6]) != 0 || num(n.args[8]) != 1) {
    return "conv: padding/dilation/transposed/groups";
  }
  if (n.args[2].kind != Value::None && !per_channel(&n.args[2].t, w->sizes[0])) return "conv: bias not bf16 per channel";
  // A stride-2 input of several blocks: a phase run per block.
  if (!width_ok(w->sizes[1])) return "conv: cin " + std::to_string(w->sizes[1]);
  if (!width_ok(w->sizes[0])) return "conv: cout " + std::to_string(w->sizes[0]);
  // TODO(step 5): the phase run of a wide input (its windows; conv3x3w `wide`).
  if (s2 && x->sizes[3] > 64) return "conv: stride 2 on width " + std::to_string(x->sizes[3]);
  if (!whole(x)) return "conv: input not a whole NPU tensor";
  return "";
}
// Why the stages do not take forward conv n ("" when they do: natively, or
// as the 1x1 conv of its im2col).
std::string conv_reason(const Node& n) {
  if (tconv_node(n)) return "";
  auto why = native_conv_reason(n);
  return why.empty() || im2col_node(n) ? "" : why;
}
bool stride2(const Node& n) { return n.args.size() > 3 && ints_are(n.args[3], 2); }
// A 4x4 stride-2 pad-1 transposed conv backward whose dX the chain computes
// (FromDxT), one block of dY and of dX; the split moves each phase in
// MERGE_OBJ (256) element objects.
bool tconv_bwd_ok(const Node& n) {
  if (n.op != "aten::convolution_backward_overrideable." || n.args.size() < 10) return false;
  const auto *g = T(n, 0), *x = T(n, 1), *w = T(n, 2);
  return grid_ok(g) && grid_ok(x) && x->sizes[0] == g->sizes[0] && g->sizes[2] == 2 * x->sizes[2] &&
         g->sizes[3] == 2 * x->sizes[3] && w && w->sizes.size() == 4 && w->sizes[0] == x->sizes[1] &&
         w->sizes[1] == g->sizes[1] && w->sizes[2] == 4 && w->sizes[3] == 4 && w->dtype == "BFloat16" &&
         num(n.args[6]) != 0 && ints_are(n.args[3], 2) && ints_are(n.args[4], 1) && ints_are(n.args[5], 1) &&
         ints_are(n.args[7], 0) && num(n.args[8]) == 1 && n.args[9].kind == Value::Bools && n.args[9].bools.size() == 3 &&
         n.args[9].bools[0] && single_block(g->sizes[1]) && single_block(x->sizes[1]) &&
         x->sizes[0] * x->sizes[2] * x->sizes[3] * (g->sizes[1] <= 64 ? 64 : 128) % 256 == 0;
}
// A 3x3 / 1x1 / 4x4 (pad 1) stride-2 conv backward whose dX the chain
// computes (FromDx2: 4 phase convs on dY's grid, the merge, an identity conv
// with the epilogue).  The merge moves each phase in MERGE_OBJ (256) element
// objects.
bool conv_bwd_s2_ok(const Node& n) {
  if (n.op != "aten::convolution_backward_overrideable." || n.args.size() < 10) return false;
  const auto *g = T(n, 0), *x = T(n, 1), *w = T(n, 2);
  // dY and dX may be 128-channel blocks (the phase convs read dY's blocks as
  // sources; the phase convs and the merge run per dX block).
  return grid_ok(g) && grid_ok(x) && x->sizes[0] == g->sizes[0] &&
         x->sizes[2] == 2 * g->sizes[2] && x->sizes[3] == 2 * g->sizes[3] && w && w->sizes.size() == 4 &&
         w->sizes[0] == g->sizes[1] && w->sizes[1] == x->sizes[1] && w->sizes[2] == w->sizes[3] &&
         (w->sizes[2] == 3 || w->sizes[2] == 1 || w->sizes[2] == 4) && w->dtype == "BFloat16" && ints_are(n.args[3], 2) &&
         ints_are(n.args[4], w->sizes[2] == 1 ? 0 : 1) && ints_are(n.args[5], 1) &&
         num(n.args[6]) == 0 && num(n.args[8]) == 1 && n.args[9].kind == Value::Bools && !n.args[9].bools.empty() &&
         n.args[9].bools[0] && g->sizes[0] * g->sizes[2] * g->sizes[3] * x->sizes[1] % 256 == 0;
}
// A stride-2 dX the phase convs compute alone (FromDx2): a 1x1 only as
// the shortcut beside a 3x3 (s2_dx_pair), the phase weights take its
// centre tap there.  TODO: a lone 1x1 (phase (0, 0) only, the others 0).
bool conv_bwd_s2_alone_ok(const Node& n) { return conv_bwd_s2_ok(n) && T(n, 2)->sizes[2] != 1; }
bool conv_bwd_ok(const Node& n) {
  if (n.op != "aten::convolution_backward_overrideable." || n.args.size() < 10) return false;
  const auto *g = T(n, 0), *x = T(n, 1), *w = T(n, 2);
  return grid_ok(g) && grid_ok(x) && same_grid(*x, *g) && w && w->sizes.size() == 4 && w->sizes[0] == g->sizes[1] &&
         w->sizes[1] == x->sizes[1] && w->sizes[2] == 3 && w->sizes[3] == 3 &&
         w->dtype == "BFloat16" && ints_are(n.args[3], 1) && ints_are(n.args[4], 1) && ints_are(n.args[5], 1) &&
         num(n.args[6]) == 0 && num(n.args[8]) == 1 && n.args[9].kind == Value::Bools && !n.args[9].bools.empty() &&
         n.args[9].bools[0];
}

// A max pool's window (kernel k, stride, padding), from its node's arguments.
struct PoolShape {
  int64_t k = 0, s = 0, p = 0;
};
std::optional<PoolShape> pool_shape(const std::vector<Value>& a) {
  if (a.size() < 6 || a[1].ints.size() != 2 || a[1].ints[0] != a[1].ints[1] || !ints_are(a[4], 1) || num(a[5]) != 0) {
    return std::nullopt;
  }
  PoolShape ps{a[1].ints[0], a[1].ints[0], 0};
  if (!a[2].ints.empty()) {
    if (a[2].ints.size() != 2 || a[2].ints[0] != a[2].ints[1]) return std::nullopt;
    ps.s = a[2].ints[0];
  }
  if (a[3].ints.size() != 2 || a[3].ints[0] != a[3].ints[1]) return std::nullopt;
  ps.p = a[3].ints[0];
  return ps;
}
// The max mode's pools (conv3x3w --max: a window reduce over the conv's
// taps, in the submission's program): 2x2 stride 2, 3x3 stride 2 pad 1 on
// the split's phase rows, 3x3 stride 1 pad 1 on the rows themselves.
bool max_mode_shape(const PoolShape& ps) {
  return (ps.k == 2 && ps.s == 2 && ps.p == 0) || (ps.k == 3 && ps.s == 2 && ps.p == 1) ||
         (ps.k == 3 && ps.s == 1 && ps.p == 1);
}
// Whether the split moves a stride-2 input of batch b, h x w, c channels (its
// DMA moves 256-element pieces of each phase block).
bool split_fits(int64_t b, int64_t h, int64_t w, int64_t c) {
  return b * (h / 2) * (w / 2) * std::min<int64_t>(c <= 64 ? 64 : (c + 127) / 128 * 128, 128) % 256 == 0;
}
// Why the pool stage does not take max pool node n ("" when it does); *max:
// whether it runs as the max mode (else the 2x2 pool run, conv3x3w --pool,
// on its own program).
// TODO(step 5): 4x4 / other windows (tap tables), widths past 96 (segment
// windows), C > 128 (per block: the split's --out-rs, a stream per chunk).
std::string pool_reason(const Node& n, bool* max = nullptr) {
  const auto* x = T(n, 0);
  const auto ps = pool_shape(n.args);
  if (!ps || !max_mode_shape(*ps)) return "pool: window";
  if (!whole(x) || x->sizes[2] % 2 || x->sizes[3] % 2) return "pool: input not a whole even NPU grid";
  if (x->sizes[3] > 96) return "pool: width " + std::to_string(x->sizes[3]);
  if (!single_block(x->sizes[1])) return "pool: channels " + std::to_string(x->sizes[1]);
  const bool by_max = ps->s == 1 || split_fits(x->sizes[0], x->sizes[2], x->sizes[3], x->sizes[1]);
  if (!by_max && ps->k != 2) return "pool: sizes the split cannot move";
  if (max) *max = by_max;
  return "";
}
// t as channels [c0, c0 + c) of a whole contiguous 4-D tensor of its
// storage (a cat's backward slices its gradient so): c0, or -1.
int64_t channel_slice(const Tensor* t) {
  if (!t || t->sizes.size() != 4 || t->dtype != "BFloat16" || !t->xdna) return -1;
  const int64_t hw = t->sizes[2] * t->sizes[3];
  if (hw == 0 || t->strides[3] != 1 || t->strides[2] != t->sizes[3] || t->strides[1] != hw || t->strides[0] % hw ||
      t->offset % hw) {
    return -1;
  }
  const int64_t c0 = t->offset / hw;
  return c0 + t->sizes[1] <= t->strides[0] / hw ? c0 : -1;
}
// A nearest 2x upsample's backward (scales 2 or none).
bool up_bwd_ok(const Node& n) {
  if (n.op != "aten::upsample_nearest2d_backward." || n.args.size() < 5) return false;
  const auto& o = n.args[1];
  const auto& i = n.args[2];
  auto scale_ok = [&](const Value& v) { return v.kind == Value::None || num(v) == 2.0; };
  return o.kind == Value::Ints && i.kind == Value::Ints && o.ints.size() == 2 && i.ints.size() == 4 &&
         o.ints[0] == 2 * i.ints[2] && o.ints[1] == 2 * i.ints[3] && scale_ok(n.args[3]) && scale_ok(n.args[4]);
}

// The max pool backward of the forward pool stage's indices.
bool pool_bwd_ok(const Node& n) {
  if (n.op != "aten::max_pool2d_with_indices_backward." || n.args.size() < 8) return false;
  const auto *gy = T(n, 0), *x = T(n, 1);
  return grid_ok(gy) && grid_ok(x) && single_block(x->sizes[1]) && gy->sizes[1] == x->sizes[1] &&
         x->sizes[0] == gy->sizes[0] && x->sizes[2] == 2 * gy->sizes[2] && x->sizes[3] == 2 * gy->sizes[3] &&
         x->sizes[3] <= 96 && ints_are(n.args[5], 1) && num(n.args[6]) == 0 &&
         ((ints_are(n.args[2], 2) && (n.args[3].ints.empty() || ints_are(n.args[3], 2)) && ints_are(n.args[4], 0)) ||
          (ints_are(n.args[2], 3) && ints_are(n.args[3], 2) && ints_are(n.args[4], 1)));
}

// A parameter the optimizer engine steps (adam_engine::eligible, with the
// graph's metadata): a bf16 3x3 conv weight of multiples of 128 channels,
// its gradient and moments of the same shape, all whole NPU tensors.
bool optimizer_param_ok(const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v) {
  auto ok = [&](const Tensor& t) {
    return t.xdna && t.dtype == "BFloat16" && contiguous(t) && t.offset == 0 && t.sizes == p.sizes;
  };
  return ok(p) && ok(g) && ok(m) && ok(v) && p.sizes.size() == 4 && p.sizes[2] == 3 && p.sizes[3] == 3 &&
         p.sizes[0] % 128 == 0 && p.sizes[1] % 128 == 0;
}

Plan plan_pass(const Graph& g, const std::unordered_set<int>& banned) {
  Plan p;
  const int nn = int(g.size());
  p.placement.assign(size_t(nn), "");
  // Dataflow: per node its reads (sid, producer = last writer, -1: from
  // before the graph); fresh[sid] = (node, output).
  struct Read {
    int64_t sid;
    int producer;
    bool pending;
  };
  std::vector<std::vector<Read>> reads(static_cast<size_t>(nn));
  std::vector<std::vector<int64_t>> writes(static_cast<size_t>(nn));
  std::unordered_map<int64_t, std::pair<int, int>> fresh;
  std::unordered_map<int64_t, int> last;
  auto tensors = [](const Value& v, auto&& f) {
    std::function<void(const Value&)> walk = [&](const Value& x) {
      if (x.kind == Value::Tensor_) f(x.t);
      else if (x.kind == Value::List)
        for (const auto& e : x.list) walk(e);
    };
    walk(v);
  };
  for (int i = 0; i < nn; ++i) {
    const auto& n = g[size_t(i)];
    for (const auto& a : n.args)
      tensors(a, [&](const Tensor& t) {
        auto it = last.find(t.sid);
        reads[size_t(i)].push_back({t.sid, it == last.end() ? -1 : it->second, t.pending});
      });
    std::vector<int> wargs = n.writes;
    for (int a : n.out_alias)
      if (a >= 0) wargs.push_back(a);
    for (int a : wargs)
      if (size_t(a) < n.args.size()) tensors(n.args[size_t(a)], [&](const Tensor& t) { writes[size_t(i)].push_back(t.sid); });
    for (size_t j = 0; j < n.out.size(); ++j)
      if (n.out[j]) {
        writes[size_t(i)].push_back(n.out[j]->sid);
        fresh[n.out[j]->sid] = {i, int(j)};
      }
    for (auto s : writes[size_t(i)]) last[s] = i;
  }
  // The read of tensor t by node i: its producer.
  auto producer_of = [&](int i, const Tensor* t) {
    for (const auto& r : reads[size_t(i)])
      if (t && r.sid == t->sid) return r.producer;
    return -1;
  };
  auto read_of = [&](int i, const Tensor* t) -> std::optional<Read> {
    for (const auto& r : reads[size_t(i)])
      if (t && r.sid == t->sid) return r;
    return std::nullopt;
  };
  std::vector<int> stage_of(static_cast<size_t>(nn), -1);
  // The stage whose node made t whole as its output j (default 0).
  // ... or the in-place activation stage that wrote it last.
  auto from = [&](int i, const Tensor* t, int j = 0) {
    if (!whole(t)) return -1;
    const int pr = producer_of(i, t);
    if (pr < 0) return -1;
    auto f = fresh.find(t->sid);
    if (f != fresh.end() && f->second.first == pr && f->second.second == j) return stage_of[size_t(pr)];
    const auto& pn = g[size_t(pr)];
    if (catalogue().in_place.count(pn.op) && T(pn, 0) && T(pn, 0)->sid == t->sid) {
      return stage_of[size_t(pr)];
    }
    return -1;
  };
  auto kind_of = [&](int s) { return s < 0 ? -1 : int(p.stages[size_t(s)].kind); };
  std::map<std::string, int> open;  // program + grid -> submission

  // What stage s reads from outside its links: (reader node, tensor).
  auto outside_reads = [&](const Stage& st) {
    std::vector<std::pair<int, const Tensor*>> r;
    const auto& n = g[size_t(st.node)];
    switch (st.kind) {
      case Kind::Conv:
        if (st.src < 0) r.push_back({st.node, T(n, 0)});
        r.push_back({st.node, T(n, 1)});
        break;
      case Kind::Bn:
        for (size_t a : {1, 2}) r.push_back({st.node, T(n, a)});
        break;
      case Kind::Add:
        if (st.src < 0) r.push_back({st.node, T(n, 0)});
        if (st.src2 < 0) r.push_back({st.node, T(n, 1)});
        break;
      case Kind::Act:
        break;
      case Kind::Pool:
        r.push_back({st.node, T(n, 0)});
        break;
      case Kind::Epi:
        r.push_back({st.node, T(n, 1)});
        if (st.grad == Grad::FromEpi || st.grad == Grad::FromSlice) break;
        if (st.grad == Grad::FromUp && st.dx_rows) {  // the Dx stage's rows, through the upsample backward's input
          r.push_back({st.up, T(g[size_t(st.up)], 0)});
          break;
        }
        if (st.grad == Grad::FromPool) {
          const auto& pn = g[size_t(st.conv)];
          for (size_t a : {0, 7}) r.push_back({st.conv, T(pn, a)});  // dY, indices
          if (st.add >= 0) {  // the outside gradient added to it
            const auto& an = g[size_t(st.add)];
            for (size_t u : {0, 1})
              if (T(an, u) && !(pn.out.size() && pn.out[0] && T(an, u)->sid == pn.out[0]->sid)) r.push_back({st.add, T(an, u)});
          }
          break;
        }
        if (st.add >= 0 && (st.grad == Grad::FromOutside || (st.grad == Grad::FromDx2 && st.conv2 < 0))) {
          // The add's operands, but the stride-2 dX the stage computes.
          const auto& an = g[size_t(st.add)];
          const auto* own = st.grad == Grad::FromDx2 && g[size_t(st.conv)].out[0] ? &*g[size_t(st.conv)].out[0] : nullptr;
          for (size_t u : {0, 1})
            if (T(an, u) && !(own && T(an, u)->sid == own->sid)) r.push_back({st.add, T(an, u)});
        }
        if (st.grad == Grad::FromOutside) {
          if (st.add < 0) r.push_back({st.node, T(n, 0)});
        } else {
          r.push_back({st.conv, T(g[size_t(st.conv)], 2)});
        }
        for (int cv : {st.grad == Grad::FromDx2 || st.grad == Grad::FromUp || st.grad == Grad::FromDxT ? st.conv : -1,
                       st.conv2}) {  // dY, weight: from outside
          if (cv < 0) continue;
          r.push_back({cv, T(g[size_t(cv)], 0)});
          r.push_back({cv, T(g[size_t(cv)], 2)});
        }
        break;
      case Kind::BnB:
        for (size_t a : {1, 2, 5, 6}) r.push_back({st.node, T(n, a)});
        break;
      case Kind::Sum:
        r.push_back({st.conv, T(g[size_t(st.conv)], 2)});
        break;
      case Kind::Dx:
        r.push_back({st.node, T(n, 2)});
        break;
      case Kind::Up:
        if (st.dx_rows) {
          r.push_back({st.node, T(n, 0)});
        } else {
          for (size_t a : {0, 2}) r.push_back({st.conv, T(g[size_t(st.conv)], a)});
        }
        break;
    }
    return r;
  };
  // Stage s (not yet in p.stages) joins submission k, or opens one.  Links
  // that must be local (in the same submission) are given in must_local.
  // family: "fwd" or "bwd" (the chain executor that runs it); needs: the
  // fragments the stage adds to its submission.
  auto place = [&](Stage st, const std::string& family, const std::string& grid,
                   const std::vector<int>& must_local, unsigned needs = 0) -> int {
    std::string key = family + "/" + grid;
    auto it = open.find(key);
    // st with its links into other submissions dropped (they read the
    // finished tensor instead).
    auto local_to = [&](int k) {
      Stage e = st;
      for (int* l : {&e.src, &e.src2})
        if (*l >= 0 && p.stages[size_t(*l)].sub != k) *l = -1;
      return e;
    };
    // A FromDx2 / FromDxT stage replaces its conv backward node's dX: the
    // submission must run before that node (which would read and release its
    // inputs).  FromPool likewise: before its pool backward and add nodes.
    const int start = st.kind == Kind::Epi && st.grad == Grad::FromDx2
                          ? std::min({st.node, st.conv, st.conv2 < 0 ? st.conv : st.conv2})
                      : st.kind == Kind::Epi && st.grad == Grad::FromDxT ? std::min(st.node, st.conv)
                      : st.kind == Kind::Epi && st.grad == Grad::FromPool
                          ? std::min({st.node, st.conv, st.add < 0 ? st.conv : st.add})
                      : st.kind == Kind::Epi && st.grad == Grad::FromUp
                          ? std::min({st.node, st.dx_rows ? st.up : st.conv, st.up})
                      : st.kind == Kind::Up && !st.dx_rows ? std::min(st.node, st.conv)
                      : st.kind == Kind::Epi && st.grad == Grad::FromOutside && st.add >= 0 ? std::min(st.node, st.add)
                          : st.node;
    auto can_join = [&](int k) {
      const auto& sub = p.subs[size_t(k)];
      if (program_for(sub.needs | needs).empty()) return false;  // code memory: case A
      if (sub.start > start) return false;
      for (int l : must_local)
        if (l < 0 || p.stages[size_t(l)].sub != k) return false;
      const Stage e = local_to(k);
      for (auto [reader, t] : outside_reads(e)) {
        if (!t) continue;
        auto r = read_of(reader, t);
        if (!r) continue;
        if (r->producer < 0) {
          if (r->pending) return false;
          continue;
        }
        const int ps = stage_of[size_t(r->producer)];
        if (ps >= 0 && p.stages[size_t(ps)].sub == k) return false;  // an unlinked read of its own submission
        if (ps >= 0 ? p.subs[size_t(p.stages[size_t(ps)].sub)].start >= sub.start : r->producer >= sub.start) {
          return false;
        }
      }
      // No other node between the start and this stage writes what it reads.
      std::unordered_set<int64_t> rd;
      for (auto [reader, t] : outside_reads(e))
        if (t) rd.insert(t->sid);
      for (int i = sub.start; i < st.node; ++i) {
        if (stage_of[size_t(i)] >= 0) continue;
        for (auto s : writes[size_t(i)])
          if (rd.count(s)) return false;
      }
      return true;
    };
    int k = -1;
    if (it != open.end() && can_join(it->second)) {
      k = it->second;
    } else {
      // A new submission at this node; local links cannot cross into it.
      if (!must_local.empty() || program_for(needs).empty()) return -1;
      for (auto [reader, t] : outside_reads(local_to(-1))) {
        if (!t) continue;
        auto r = read_of(reader, t);
        if (r && r->producer < 0 && r->pending) return -1;
      }
      k = int(p.subs.size());
      p.subs.push_back({family, grid, family, "", 0, start, {}});
      open[key] = k;
    }
    st = local_to(k);
    st.sub = k;
    p.subs[size_t(k)].needs |= needs;
    const int s = int(p.stages.size());
    p.stages.push_back(st);
    p.subs[size_t(k)].stages.push_back(s);
    stage_of[size_t(st.node)] = s;
    return s;
  };

  // Backward helpers.  The stage that made conv backward c's dY: a
  // BatchNorm backward's dz, or a skip sum (the dY of a conv between blocks
  // without BatchNorm, e.g. a channel transition).
  auto dz_of = [&](int c) {
    if (!conv_bwd_ok(g[size_t(c)])) return -1;
    const int b = from(c, T(g[size_t(c)], 0));
    return kind_of(b) == int(Kind::BnB) || kind_of(b) == int(Kind::Sum) ? b : -1;
  };
  std::unordered_set<int> fused_adds;
  auto skip_add = [&](int a, Stage& st) {
    const auto& an = g[size_t(a)];
    if (an.op != "aten::add.Tensor" || an.args.size() < 3 || num(an.args[2]) != 1.0) return false;
    for (size_t u : {0, 1}) {
      const auto* tu = T(an, u);
      const auto* tv = T(an, 1 - u);
      if (!whole(tu) || !whole(tv)) continue;
      auto fu = fresh.find(tu->sid);
      const int e = from(a, tv);
      if (fu == fresh.end() || fu->second.second != 0 || producer_of(a, tu) != fu->second.first ||
          kind_of(e) != int(Kind::Epi)) {
        continue;
      }
      if (int b = dz_of(fu->second.first); b >= 0) {
        st.conv = fu->second.first;
        st.dz = b;
        st.skip = e;
        st.add = a;
        return true;
      }
    }
    return false;
  };
  // An add of a 3x3 and a 1x1 stride-2 conv backward's dX of one input (the
  // downsample block's input gradient): st.conv the 3x3, conv2 the 1x1.
  // Autograd sums them in place (add_ into the first dX) or not (add).
  auto s2_dx_pair = [&](int a, Stage& st) {
    if (a < 0) return false;
    const auto& an = g[size_t(a)];
    if ((an.op != "aten::add.Tensor" && an.op != "aten::add_.Tensor") || an.args.size() < 3 || num(an.args[2]) != 1.0) {
      return false;
    }
    int cv[2] = {-1, -1};
    for (size_t u : {0, 1}) {
      const auto* t = T(an, u);
      if (!whole(t)) return false;
      const int c = producer_of(a, t);  // its writer before the add
      if (c < 0 || !conv_bwd_s2_ok(g[size_t(c)]) || g[size_t(c)].out.empty() || !g[size_t(c)].out[0] ||
          g[size_t(c)].out[0]->sid != t->sid) {
        return false;
      }
      cv[u] = c;
    }
    const auto k = [&](int c) { return T(g[size_t(c)], 2)->sizes[2]; };
    if (k(cv[0]) == 1) std::swap(cv[0], cv[1]);
    if (k(cv[0]) != 3 || k(cv[1]) != 1 || !same_grid(*T(g[size_t(cv[0])], 0), *T(g[size_t(cv[1])], 0))) return false;
    st.conv = cv[0];
    st.conv2 = cv[1];
    st.add = a;
    return true;
  };
  // Whether add node a is read by a LeakyReLU backward later (that stage then
  // takes the sum as FromSkip).
  auto read_by_act_bwd = [&](int a) {
    const auto* out = g[size_t(a)].out.empty() || !g[size_t(a)].out[0] ? nullptr : &*g[size_t(a)].out[0];
    if (!out) return false;
    for (int i = a + 1; i < nn; ++i)
      if ((g[size_t(i)].op == "aten::leaky_relu_backward." || g[size_t(i)].op == "aten::threshold_backward.") &&
          producer_of(i, T(g[size_t(i)], 0)) == a &&
          T(g[size_t(i)], 0)->sid == out->sid) {
        return true;
      }
    return false;
  };

  // Whether node i's output 0 is read as a channel slice (a cat's backward).
  auto read_sliced = [&](int i) {
    const auto& o = g[size_t(i)].out;
    if (o.empty() || !o[0]) return false;
    bool sliced = false;
    for (int j = i + 1; j < nn && !sliced; ++j)
      for (const auto& a : g[size_t(j)].args)
        tensors(a, [&](const Tensor& t) {
          sliced = sliced || (t.sid == o[0]->sid && producer_of(j, &t) == i && !whole(&t) && channel_slice(&t) >= 0);
        });
    return sliced;
  };

  const auto& cat = catalogue();
  TORCH_CHECK(!cat.lowerings.empty(), "XDNA step planner: no engine catalogue (set_planner_catalogue)");
  auto no_engine = [](const Node& n) {
    auto dot = n.op.find("::");
    std::string why = "no engine (" + n.op.substr(dot == std::string::npos ? 0 : dot + 2) + ")";
    if (why[why.size() - 2] == '.') why.erase(why.size() - 2, 1);
    return why;
  };
  for (int i = 0; i < nn; ++i) {
    const auto& n = g[size_t(i)];
    Stage st;
    st.node = i;
    std::string why;
    if (banned.count(i)) {
      p.placement[size_t(i)] = "host: alone in its submission";
      continue;
    }
    const Lowering* low = cat.find(n.op);
    const std::string check = low ? low->check : "";
    if (check == "convolution") {
      why = conv_reason(n);
      if (why.empty()) {
        st.kind = Kind::Conv;
        // A stride-2 conv runs in its output grid's submission; its input is
        // read (by the phase run) from outside it.  An im2col conv reads its
        // input from the host (im2col_operands): an outside input (the image:
        // far fewer channels than the native taps read), or a kernel the
        // native taps do not have.
        st.im2col = im2col_node(n) && (from(i, T(n, 0)) < 0 || !native_conv_reason(n).empty());
        // A transposed conv runs in its output grid's submission too, its
        // input read (by the phase convs) from outside it.
        st.tconv = tconv_node(n);
        const bool s2 = stride2(n) && !st.im2col && !st.tconv;
        st.src = s2 || st.tconv ? -1 : from(i, T(n, 0));
        if (st.im2col && st.src >= 0) why = "conv: KxK of a stage's output";  // TODO: an NPU im2col (phase-run style)
        auto gs = st.im2col ? im2col_grid(n) : grid_of(*T(n, 0));
        if (st.tconv) {
          const auto& x = *T(n, 0);
          gs = std::to_string(x.sizes[0]) + "x" + std::to_string(x.sizes[2] * 2) + "x" + std::to_string(x.sizes[3] * 2);
        }
        if (s2) {
          const auto& x = *T(n, 0);
          gs = std::to_string(x.sizes[0]) + "x" + std::to_string(x.sizes[2] / 2) + "x" + std::to_string(x.sizes[3] / 2);
        }
        if (why.empty() && place(st, "fwd", gs, {}, low->needs) < 0) why = "conv: input not ready for a submission";
      }
    } else if (check == "max_pool") {
      bool by_max = false;
      why = pool_reason(n, &by_max);
      if (why.empty()) {
        st.kind = Kind::Pool;
        const auto& x = *T(n, 0);
        const int64_t f = pool_shape(n.args)->s;
        const auto gs = std::to_string(x.sizes[0]) + "x" + std::to_string(x.sizes[2] / f) + "x" + std::to_string(x.sizes[3] / f);
        if (place(st, "fwd", gs, {}, low->needs | (by_max ? fragment_bit("max") : 0u)) < 0) {
          why = "pool: input not ready for a submission";
        }
      }
    } else if (check == "batch_norm") {
      const bool train = n.args.size() >= 8 && num(n.args[5]) != 0;
      st.kind = Kind::Bn;
      st.src = from(i, T(n, 0));
      if (!train) why = "BN: eval mode";
      else if (const int64_t c = T(n, 0) ? T(n, 0)->sizes[1] : 0;
               !per_channel(T(n, 1), c) || !per_channel(T(n, 2), c) || !per_channel(T(n, 3), c) ||
               !per_channel(T(n, 4), c)) {
        why = "BN: parameters not bf16 per channel";
      } else if (kind_of(st.src) != int(Kind::Conv)) why = "BN: input not an NPU conv stage";
      else if (p.stages[size_t(st.src)].tconv) why = "BN: of a transposed conv";  // TODO: stats over the merged rows
      else if (place(st, "fwd", grid_of(*T(n, 0)), {st.src}, low->needs) < 0) why = "BN: its conv in another submission";
    } else if (check == "activation") {
      // In place too: a consumer then reads the act's input storage, last
      // written by this node (from()).
      st.kind = Kind::Act;
      st.src = from(i, T(n, 0));
      if (n.op.rfind("aten::leaky_relu", 0) == 0 && num(n.args[1]) > 1.0) why = "act: slope > 1";
      else if (st.src < 0 || kind_of(st.src) == int(Kind::Act) || kind_of(st.src) >= int(Kind::Pool)) {
        why = "act: input not an NPU conv / BN / add stage";
      } else if (place(st, "fwd", grid_of(*T(n, 0)), {st.src}, low->needs) < 0) {
        why = "act: input in another submission";
      }
    } else if (check == "activation_backward") {
      // ReLU's backward is threshold_backward(grad, result, 0).
      const auto *gt = T(n, 0), *x = T(n, 1);
      st.kind = Kind::Epi;
      const bool relu = n.op == "aten::threshold_backward.";
      if (relu ? num(n.args[2]) != 0 : num(n.args[3]) != 0 || num(n.args[2]) > 1.0) {
        why = "act backward: result form / slope / threshold";
      }
      // A channel slice (a cat's backward) of a dX or an upsample backward
      // (FromDx, FromUp only).
      const int64_t gc0 = whole(gt) ? 0 : channel_slice(gt);
      const bool sliced = gc0 > 0 || !whole(gt);
      if (why.empty() && (gc0 < 0 || (sliced ? !single_block(gt->sizes[1]) : !grid_ok(gt)) || !x ||
                          x->sizes != gt->sizes || x->dtype != "BFloat16")) {
        why = "act backward: not a 64 / 128-ch grid";
      }
      if (why.empty()) {
        std::vector<int> local;
        const int pg = producer_of(i, gt);
        auto fg = fresh.find(gt->sid);
        const bool dx_of_pg = pg >= 0 && fg != fresh.end() && fg->second == std::make_pair(pg, 0);
        // FromUp: pg the upsample backward of (a slice of) conv cv's dX.
        auto from_up = [&] {
          if (!dx_of_pg || !up_bwd_ok(g[size_t(pg)])) return false;
          const auto* u = T(g[size_t(pg)], 0);
          const int cv = producer_of(pg, u);
          auto fu = u ? fresh.find(u->sid) : fresh.end();
          const int64_t uc0 = channel_slice(u);
          if (cv < 0 || uc0 < 0 || fu == fresh.end() || fu->second != std::make_pair(cv, 0) || !conv_bwd_ok(g[size_t(cv)]) ||
              u->sizes[2] != 2 * gt->sizes[2] || u->sizes[3] != 2 * gt->sizes[3] || (gc0 + uc0) % 128) {
            return false;
          }
          st.conv = cv;
          st.up = pg;
          st.c0 = gc0 + uc0;
          st.dx_rows = kind_of(stage_of[size_t(cv)]) == int(Kind::Dx);
          return true;
        };
        const int pdx = pg >= 0 && (kind_of(stage_of[size_t(pg)]) == int(Kind::Dx) || kind_of(stage_of[size_t(pg)]) == int(Kind::Up))
                            ? stage_of[size_t(pg)] : -1;
        auto from_pool = [&] {
                     // A pool backward's result, alone or added to another
                     // gradient (unet: the skip's cat slice).
                     auto fresh_of = [&](int r, const Tensor* t) {
                       const int c = producer_of(r, t);
                       return c >= 0 && pool_bwd_ok(g[size_t(c)]) && !g[size_t(c)].out.empty() && g[size_t(c)].out[0] &&
                              g[size_t(c)].out[0]->sid == t->sid ? c : -1;
                     };
                     if (dx_of_pg && pool_bwd_ok(g[size_t(pg)])) {
                       st.conv = pg;
                       return true;
                     }
                     const auto& an = g[size_t(pg)];
                     const bool inplace = an.op == "aten::add_.Tensor";
                     if ((an.op != "aten::add.Tensor" && !inplace) || an.args.size() < 3 || num(an.args[2]) != 1.0) return false;
                     // In place (autograd accumulating into the other gradient):
                     // the chain does not write self, so nothing else may read it.
                     if (inplace && T(an, 0))
                       for (int j = pg + 1; j < nn; ++j)
                         if (j != i && read_of(j, T(an, 0))) return false;
                     for (size_t u : {0, 1}) {
                       const auto* other = T(an, 1 - u);
                       if (int c = whole(T(an, u)) ? fresh_of(pg, T(an, u)) : -1; c >= 0 && other &&
                           other->sizes == T(an, u)->sizes) {
                         st.conv = c;
                         st.add = pg;
                         return true;
                       }
                     }
                     return false;
                           };
        auto from_add = [&] {
                     // An add of an outside gradient and a stride-2 dX
                     // (FromDx2) or another outside one (FromOutside).
                     const auto& an = g[size_t(pg)];
                     const bool inplace = an.op == "aten::add_.Tensor";
                     if ((an.op != "aten::add.Tensor" && !inplace) || an.args.size() < 3 || num(an.args[2]) != 1.0 ||
                         !T(an, 0) || !T(an, 1) || T(an, 0)->sizes != T(an, 1)->sizes) {
                       return false;
                     }
                     if (inplace)  // the chain does not write self: nothing else may read it
                       for (int j = pg + 1; j < nn; ++j)
                         if (j != i && read_of(j, T(an, 0))) return false;
                     for (size_t u : {0, 1}) {
                       const auto* t = T(an, u);
                       const int c = producer_of(pg, t);
                       auto ft = fresh.find(t->sid);
                       if (c >= 0 && whole(t) && ft != fresh.end() && ft->second == std::make_pair(c, 0) &&
                           conv_bwd_s2_alone_ok(g[size_t(c)])) {
                         st.conv = c;
                         st.add = pg;
                         st.grad = Grad::FromDx2;
                         return true;
                       }
                     }
                     if (channel_slice(T(an, 0)) < 0 || channel_slice(T(an, 1)) < 0) return false;
                     st.add = pg;
                     st.grad = Grad::FromOutside;
                     return true;
                           };
        // The gradient's producer, in the catalogue's order (first match
        // wins; none: an identity pass of an outside gradient).  Only slice,
        // dx and up follow a channel slice of their gradient.
        auto match = [&](const std::string& source) -> bool {
          if (source == "slice") {
            if (!(pdx >= 0 && dx_of_pg && gc0 % 128 == 0)) return false;
            st.grad = Grad::FromSlice;
            st.dz = pdx;
            st.c0 = gc0;
            local = {pdx};
            return true;
          }
          if (source == "dx") {
            const int b = dx_of_pg && gc0 % 128 == 0 ? dz_of(pg) : -1;
            if (b < 0) return false;
            st.grad = Grad::FromDx;
            st.conv = pg;
            st.c0 = gc0;
            st.dz = b;
            local = {b};
            return true;
          }
          if (source == "up") {
            if (!from_up()) return false;
            st.grad = Grad::FromUp;
            return true;
          }
          if (sliced) return false;
          if (source == "skip") {
            if (!(pg >= 0 && skip_add(pg, st))) return false;
            st.grad = Grad::FromSkip;
            local = {st.dz, st.skip};
            return true;
          }
          if (source == "dx2") {
            if (!(dx_of_pg && conv_bwd_s2_alone_ok(g[size_t(pg)]))) return false;
            st.grad = Grad::FromDx2;
            st.conv = pg;
            return true;
          }
          if (source == "dxt") {
            if (!(dx_of_pg && tconv_bwd_ok(g[size_t(pg)]))) return false;
            st.grad = Grad::FromDxT;
            st.conv = pg;
            return true;
          }
          if (source == "dx2_pair") {
            if (!s2_dx_pair(pg, st)) return false;
            st.grad = Grad::FromDx2;  // resnet's downsample block: conv1 + the 1x1 shortcut
            return true;
          }
          if (source == "pool") {
            if (!(pg >= 0 && from_pool())) return false;
            st.grad = Grad::FromPool;
            return true;
          }
          if (source == "add") return pg >= 0 && from_add();  // sets FromDx2 or FromOutside
          TORCH_CHECK(false, "XDNA step planner: unknown gradient source ", source);
        };
        bool matched = false;
        for (const auto& source : low->sources)
          if ((matched = match(source))) break;
        if (!matched && sliced) why = "act backward: a channel slice of another gradient";
        const int s = why.empty() ? place(st, "bwd", grid_of(*gt), local, low->needs) : -1;
        if (!why.empty() || (s < 0 && sliced)) {
          // A slice is no outside gradient (an identity conv of whole rows).
          if (why.empty()) why = "act backward: gradient not ready";
        } else if (s < 0 && !local.empty()) {
          // Its dX in another submission: the gradient as an outside input.
          Stage o;
          o.kind = Kind::Epi;
          o.node = i;
          if (place(o, "bwd", grid_of(*gt), {}, low->needs) < 0) why = "act backward: gradient not ready";
        } else if (s < 0) {
          why = "act backward: gradient not ready";
        } else if (st.grad == Grad::FromSkip || st.grad == Grad::FromDx2 || st.grad == Grad::FromPool ||
                   st.grad == Grad::FromOutside) {
          if (st.add >= 0) fused_adds.insert(st.add);
        }
      }
    } else if (check == "batch_norm_backward") {
      st.kind = Kind::BnB;
      st.src = from(i, T(n, 0));
      const auto* z = T(n, 1);
      if (n.args.size() < 10 || num(n.args[7]) == 0) why = "BN backward: eval mode";
      else if (!grid_ok(z) || !per_channel(T(n, 2), z->sizes[1])) why = "BN backward: not a 64 / 128-ch bf16 grid";
      else if (kind_of(st.src) != int(Kind::Epi)) {
        why = "BN backward: gradient not from an NPU act-backward epilogue";
      } else if (p.stages[size_t(st.src)].consumer >= 0 &&
                 [&] {
                   Stage d;  // a second BatchNorm of that gradient (FromEpi)
                   d.kind = Kind::Epi;
                   d.node = i;
                   d.grad = Grad::FromEpi;
                   d.skip = st.src;
                   const int ds = place(d, "bwd", grid_of(*z), {st.src}, cat.stage_needs("epi"));
                   if (ds >= 0) st.src = ds;
                   return ds < 0;
                 }()) {
        why = "BN backward: its gradient's second reader in another submission";
      } else if (int s = place(st, "bwd", grid_of(*z), {st.src}, low->needs); s < 0) {
        why = "BN backward: its gradient in another submission";
      } else {
        p.stages[size_t(st.src)].consumer = s;
      }
    } else if (check == "add" && n.op == "aten::add_.Tensor" && !grid_ok(T(n, 0))) {
      why = no_engine(n);  // an in-place add of anything but a stage grid (BatchNorm's counter)
    } else if (check == "add") {
      // Forward residual add (in place too: torchvision's out += identity,
      // a reader of its self then links to it in from()), or a backward
      // skip sum no act backward takes.
      Stage sk;
      sk.node = i;
      if (n.op == "aten::add.Tensor" && skip_add(i, sk) && !read_by_act_bwd(i)) {
        sk.kind = Kind::Sum;
        if (place(sk, "bwd", grid_of(*T(n, 0)), {sk.dz, sk.skip}, low->needs) < 0) {
          why = "skip add: operands in another submission";
        }
      } else if (n.op == "aten::add.Tensor" && skip_add(i, sk)) {
        why = "";  // the act backward that reads it takes it (FromSkip)
      } else {
        const auto *a = T(n, 0), *b = T(n, 1);
        st.kind = Kind::Add;
        st.src = from(i, a);
        st.src2 = from(i, b);
        if (n.args.size() < 3 || num(n.args[2]) != 1.0) why = "add: alpha";
        else if (!grid_ok(a) || !grid_ok(b) || a->sizes != b->sizes) why = "add: not two 64 / 128-ch (blocks) grids";
        else if ((st.src < 0 && st.src2 < 0) || kind_of(st.src) >= int(Kind::Epi) || kind_of(st.src2) >= int(Kind::Epi)) {
          why = "add: no NPU forward input";
        } else if (place(st, "fwd", grid_of(*a), {}, low->needs) < 0) {
          why = "add: inputs not ready";
        }
      }
    } else if (check == "upsample_backward") {
      if (!(up_bwd_ok(n) && read_sliced(i) && [&] {
                 // Its input (a slice of) a conv backward's dX.
                 const auto* u = T(n, 0);
                 const int cv = producer_of(i, u);
                 auto fu = u ? fresh.find(u->sid) : fresh.end();
                 const int64_t uc0 = channel_slice(u);
                 if (cv < 0 || uc0 < 0 || uc0 % 128 || fu == fresh.end() || fu->second != std::make_pair(cv, 0) ||
                     !conv_bwd_ok(g[size_t(cv)]) || !n.out[0] || !grid_ok(&*n.out[0])) {
                   return false;
                 }
                 st.kind = Kind::Up;
                 st.conv = cv;
                 st.c0 = uc0;
                 st.dx_rows = kind_of(stage_of[size_t(cv)]) == int(Kind::Dx);
                 return place(st, "bwd", grid_of(*n.out[0]), {}, low->needs) >= 0;
               }())) {
        why = no_engine(n);
      }
    } else if (check == "convolution_backward") {
      // Fused ones get "dX in #k" below; the rest run per op (NPU or CPU).
      why = conv_bwd_ok(n) || conv_bwd_s2_ok(n) ? "conv backward: dX not part of a submission"
                                                 : "conv backward: outside the stage set";
      // TODO(step 5): a Dx of an outside dY (a cat read by the net's last
      // conv, no BatchNorm after it): its dX conv from outside rows, as
      // FromUp's; not in the benchmark set's census (their cat convs are
      // followed by a BatchNorm).
      if (int b = read_sliced(i) ? dz_of(i) : -1; b >= 0) {
        st.kind = Kind::Dx;
        st.conv = i;
        st.dz = b;
        if (place(st, "bwd", grid_of(*T(n, 1)), {b}, low->needs) >= 0) why = "";
      }
    } else if (check == "optimizer") {
      // _fused_adam_ / _fused_adamw_: self, grads, exp_avgs, exp_avg_sqs,
      // max_exp_avg_sqs, state_steps, lr, beta1, beta2, weight_decay, eps,
      // amsgrad, maximize, grad_scale, found_inf.  One weight-update
      // submission at this node: each engine parameter's dW (when a conv
      // backward of this graph made its gradient), then the optimizer step.
      // The other parameters take the host optimizer.
      const bool plain = n.args.size() >= 15 && !num(n.args[11]) && !num(n.args[12]) &&
                         n.args[13].kind == Value::None && n.args[14].kind == Value::None;
      std::vector<int> dws;
      int stepped = 0;
      for (size_t k = 0; plain && k < n.args[0].list.size(); ++k) {
        auto at = [&](size_t a) -> const Value& { return n.args[a].list[k]; };
        if (n.args[1].list.size() <= k || n.args[2].list.size() <= k || n.args[3].list.size() <= k) break;
        if (at(0).kind != Value::Tensor_ || at(1).kind != Value::Tensor_ || at(2).kind != Value::Tensor_ ||
            at(3).kind != Value::Tensor_ || !optimizer_param_ok(at(0).t, at(1).t, at(2).t, at(3).t)) {
          continue;
        }
        ++stepped;
        auto f = fresh.find(at(1).t.sid);
        const int c = producer_of(i, &at(1).t);
        if (c >= 0 && f != fresh.end() && f->second == std::make_pair(c, 1) &&
            g[size_t(c)].op == "aten::convolution_backward_overrideable.") {
          dws.push_back(c);
        }
      }
      if (!plain) why = "optimizer: amsgrad / maximize / grad scaling";
      else if (!stepped) why = "optimizer: no parameter the engine steps";
      else {
        const int k = int(p.subs.size());
        p.subs.push_back({"weight_update", "", low->executor, "", low->needs, i, {}});
        for (int c : dws) {
          Stage d;
          d.kind = Kind::Dw;
          d.node = c;
          d.conv = c;
          d.sub = k;
          p.subs.back().stages.push_back(int(p.stages.size()));
          p.stages.push_back(d);
        }
        st.kind = Kind::Opt;
        st.sub = k;
        p.subs.back().stages.push_back(int(p.stages.size()));
        stage_of[size_t(i)] = int(p.stages.size());
        p.stages.push_back(st);
      }
    } else {
      why = no_engine(n);
    }
    if (stage_of[size_t(i)] < 0 && !why.empty()) p.placement[size_t(i)] = "host: " + why;
  }

  // A submission without an engine runs nothing worth a dispatch: its nodes
  // go back to per-op execution; so does one of a single stage, which the
  // per-op path runs the same, unless that stage is a conv's dX with the act
  // backward as its epilogue (no BatchNorm to chain with, e.g. the
  // autoencoder's stride-2 layers, each on its own grid): per op that act
  // backward is a host pass, and a 4x4 dX has no per-op NPU path; nor do a
  // transposed, 4x4 or im2col conv (the autoencoder's last layer, alone
  // before the host sigmoid).
  for (size_t k = 0; k < p.subs.size(); ++k) {
    auto& sub = p.subs[k];
    if (sub.executor == "weight_update") continue;
    bool engine = false, lone_ok = false;
    for (int s : sub.stages) {
      const auto& st = p.stages[size_t(s)];
      const auto kd = st.kind;
      const bool dx = kd == Kind::Dx || kd == Kind::Up ||
                      (kd == Kind::Epi && (st.grad == Grad::FromDx || st.grad == Grad::FromSkip || st.grad == Grad::FromDx2 ||
                                           st.grad == Grad::FromPool || st.grad == Grad::FromUp || st.grad == Grad::FromDxT));
      const bool cpu_per_op = kd == Kind::Conv && (st.tconv || st.im2col || T(g[size_t(st.node)], 1)->sizes[2] == 4);
      engine = engine || kd == Kind::Conv || kd == Kind::BnB || dx;
      lone_ok = lone_ok || dx || cpu_per_op;
    }
    if (engine && (sub.stages.size() >= 2 || lone_ok)) continue;
    for (int s : sub.stages) {
      p.stages[size_t(s)].dropped = true;
      p.dropped.push_back(p.stages[size_t(s)].node);
    }
    sub.stages.clear();
  }
  // Consecutive submissions share one program while the union of their
  // fragments fits program memory: another xclbin is a program switch even
  // when it holds a subset (a pool's max fragment beside stats + coef).
  std::vector<size_t> run_order;
  for (size_t k = 0; k < p.subs.size(); ++k)
    if (!p.subs[k].stages.empty()) run_order.push_back(k);
  std::stable_sort(run_order.begin(), run_order.end(),
                   [&](size_t a, size_t b) { return p.subs[a].start < p.subs[b].start; });
  auto window = [&](size_t k) { return p.subs[k].executor != "weight_update"; };
  for (size_t i = 0; i < run_order.size();) {
    unsigned all = p.subs[run_order[i]].needs;
    size_t j = i + 1;
    while (window(run_order[i]) && j < run_order.size() && window(run_order[j]) &&
           !program_for(all | p.subs[run_order[j]].needs).empty()) {
      all |= p.subs[run_order[j++]].needs;
    }
    for (size_t q = i; q < j; ++q) p.subs[run_order[q]].needs = all;
    i = j;
  }
  for (auto& sub : p.subs)
    if (sub.executor != "weight_update") sub.program = program_for(sub.needs);
  // Why each program switch happens (plan rule: every boundary has a reason).
  // The window family runs on its static FIFO profile, the weight-update
  // program on the shared one: a data-path conflict until the window port
  // (plan A1).  Between window programs: their fragments' code overflows.
  // The wrap-around to the next step's first submission counts too.
  for (size_t q = 0; q < run_order.size(); ++q) {
    auto& cur = p.subs[run_order[q]];
    const auto& prev = p.subs[run_order[(q + run_order.size() - 1) % run_order.size()]];
    if (run_order.size() < 2 || prev.program == cur.program) continue;
    cur.boundary = window(run_order[q]) != (prev.executor != "weight_update")
                       ? "data path: window static FIFOs vs the shared weight-update profile"
                       : "code memory: " + prev.program + " + " + cur.program + " exceeds " +
                             std::to_string(kProgramBytes) + " B";
  }
  const auto& kinds = kKindNames;
  for (const auto& st : p.stages) {
    if (st.dropped) continue;
    if (st.kind == Kind::Dw) {
      auto& at = p.placement[size_t(st.node)];
      if (auto per_op = at.find(" (dW per op)"); per_op != std::string::npos) at.erase(per_op);
      at += std::string(at.empty() ? "" : "; ") + "dW in weight_update #" + std::to_string(st.sub);
      continue;
    }
    p.placement[size_t(st.node)] = p.subs[size_t(st.sub)].program + " #" + std::to_string(st.sub) +
                                   " " + kinds[int(st.kind)];
    if (st.kind == Kind::Up && !st.dx_rows) p.placement[size_t(st.conv)] = "dX in #" + std::to_string(st.sub) + " (dW per op)";
    if (st.kind == Kind::Sum || (st.kind == Kind::Epi && st.grad != Grad::FromOutside && st.grad != Grad::FromEpi)) {
      if (st.up >= 0) p.placement[size_t(st.up)] = "upsample backward in #" + std::to_string(st.sub) + " (lazy)";
      for (int cv : {st.dx_rows ? -1 : st.conv, st.conv2})
        if (cv >= 0) {
          p.placement[size_t(cv)] = st.grad == Grad::FromPool && st.kind == Kind::Epi
                                        ? "pool backward in #" + std::to_string(st.sub) + " (lazy)"
                                        : "dX in #" + std::to_string(st.sub) + " (dW per op)";
        }
    }
    if (st.kind == Kind::Epi && st.add >= 0 &&
        (st.grad == Grad::FromSkip || st.grad == Grad::FromDx2 || st.grad == Grad::FromPool || st.grad == Grad::FromOutside)) {
      p.placement[size_t(st.add)] = "skip sum in #" + std::to_string(st.sub) + " (lazy)";
    }
  }
  for (int i = 0; i < nn; ++i)
    if (p.placement[size_t(i)].empty()) p.placement[size_t(i)] = "host: per op";
  return p;
}

// Placements of later stages may rely on a stage that turns out alone in its
// submission (its node then runs per op, later than the submission start
// they assumed): plan again without those nodes until nothing is dropped.
Plan plan_step(const Graph& g) {
  std::unordered_set<int> banned;
  for (;;) {
    Plan p = plan_pass(g, banned);
    if (p.dropped.empty()) return p;
    banned.insert(p.dropped.begin(), p.dropped.end());
  }
}
}  // namespace step_plan

namespace step_plan {
// A graph's structure (everything plan_step reads: ops, argument values,
// tensor ids and metadata, writes, outputs; not the record's seq), the
// replay key.
std::string structure_key(const Graph& g) {
  std::string k;
  std::function<void(const Value&)> val = [&](const Value& v) {
    k += char('A' + int(v.kind));
    switch (v.kind) {
      case Value::Tensor_: {
        const auto& t = v.t;
        k += std::to_string(t.sid) + ":" + t.dtype + (t.xdna ? "x" : "c") + (t.pending ? "p" : "") + "@" +
             std::to_string(t.offset);
        for (auto e : t.sizes) k += "," + std::to_string(e);
        k += "/";
        for (auto e : t.strides) k += "," + std::to_string(e);
        break;
      }
      case Value::Scalar: {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.17g", v.num);
        k += buf;
        break;
      }
      case Value::Bool: k += v.b ? "1" : "0"; break;
      case Value::Ints:
        for (auto e : v.ints) k += "," + std::to_string(e);
        break;
      case Value::Bools:
        for (bool e : v.bools) k += e ? "1" : "0";
        break;
      case Value::List:
        for (const auto& e : v.list) val(e);
        k += ")";
        break;
      case Value::None: break;
    }
    k += ";";
  };
  for (const auto& n : g) {
    k += n.op + "(";
    for (const auto& a : n.args) val(a);
    k += "w";
    for (int w : n.writes) k += std::to_string(w) + ",";
    k += "o";
    for (size_t i = 0; i < n.out.size(); ++i) {
      if (n.out[i]) {
        Value v;
        v.kind = Value::Tensor_;
        v.t = *n.out[i];
        val(v);
      }
      k += std::to_string(i < n.out_alias.size() ? n.out_alias[i] : -1) + ",";
    }
    k += ")\n";
  }
  return k;
}
}  // namespace step_plan

namespace step_plan {
// The planner's graph of a flush's nodes (as capture_node records them:
// storage ids, a fresh output always a new id).
Graph graph_of(const std::vector<std::shared_ptr<DeferredNode>>& order) {
  std::unordered_map<const c10::StorageImpl*, int64_t> ids;
  int64_t next = 0;
  auto id = [&](const c10::StorageImpl* st, bool fresh) {
    if (fresh) return ids[st] = next++;
    auto [it, added] = ids.emplace(st, next);
    if (added) ++next;
    return it->second;
  };
  auto tensor = [&](const c10::StorageImpl* st, c10::IntArrayRef sizes, c10::IntArrayRef strides, int64_t offset,
                    at::ScalarType dtype, bool xdna) {
    Value v;
    v.kind = Value::Tensor_;
    v.t.sid = id(st, false);
    v.t.sizes.assign(sizes.begin(), sizes.end());
    v.t.strides.assign(strides.begin(), strides.end());
    v.t.offset = offset;
    v.t.dtype = c10::toString(dtype);
    v.t.xdna = xdna;
    v.t.pending = marker_of(const_cast<c10::StorageImpl*>(st)) != nullptr;
    return v;
  };
  std::function<Value(const c10::IValue&)> value = [&](const c10::IValue& iv) {
    Value v;
    if (iv.isTensor()) {
      const auto& t = iv.toTensor();
      if (t.defined()) {
        v = tensor(t.storage().unsafeGetStorageImpl(), t.sizes(), t.strides(), t.storage_offset(), t.scalar_type(),
                   is_xdna(t));
      }
    } else if (iv.isIntList()) {
      v.kind = Value::Ints;
      v.ints = iv.toIntVector();
    } else if (iv.isBoolList()) {
      v.kind = Value::Bools;
      for (bool b : iv.toBoolList()) v.bools.push_back(b);
    } else if (iv.isTensorList()) {
      v.kind = Value::List;
      for (const at::Tensor t : iv.toTensorList()) v.list.push_back(value(c10::IValue(t)));
    } else if (iv.isList()) {
      v.kind = Value::List;
      for (const auto& e : iv.toListRef()) v.list.push_back(value(e));
    } else if (iv.isBool()) {
      v.kind = Value::Bool;
      v.b = iv.toBool();
    } else if (iv.isInt() || iv.isDouble() || iv.isScalar()) {
      v.kind = Value::Scalar;
      v.num = iv.isInt() ? double(iv.toInt()) : iv.isDouble() ? iv.toDouble() : iv.toScalar().toDouble();
    }
    return v;
  };
  auto weak = [&](const DeferredNode::WeakView& w) {
    auto st = w.storage.lock();
    return w.defined && st ? tensor(st.get(), w.sizes, w.strides, w.offset, w.dtype, true) : Value();
  };
  Graph g;
  g.reserve(order.size());
  for (const auto& np : order) {
    const auto& n = *np;
    Node pn;
    pn.op = n.op.schema().name() + "." + n.op.schema().overload_name();
    pn.seq = int64_t(n.seq);
    for (size_t i = 0; i < n.inputs.size(); ++i) {
      auto ww = std::find_if(n.weak_writes.begin(), n.weak_writes.end(), [&](const auto& w) { return w.arg == i; });
      if (ww == n.weak_writes.end()) {
        pn.args.push_back(value(n.inputs[i]));
      } else if (ww->list) {
        Value l;
        l.kind = Value::List;
        for (const auto& w : ww->views) l.list.push_back(weak(w));
        pn.args.push_back(std::move(l));
      } else {
        pn.args.push_back(weak(ww->views.at(0)));
      }
    }
    const auto& args = n.op.schema().arguments();
    for (size_t i = 0; i < args.size(); ++i)
      if (args[i].alias_info() && args[i].alias_info()->isWrite()) pn.writes.push_back(int(i));
    for (size_t j = 0; j < n.out_meta.size(); ++j) {
      const auto& m = n.out_meta[j];
      pn.out_alias.push_back(m.alias_arg);
      auto so = m.alias_arg < 0 && j < n.outputs.size() ? n.outputs[j].lock() : c10::intrusive_ptr<c10::StorageImpl>();
      if (!m.defined || !so) {
        pn.out.emplace_back();
        continue;
      }
      Tensor t;
      t.sid = id(so.get(), true);
      t.sizes = m.sizes;
      t.strides = m.strides;
      t.dtype = c10::toString(m.dtype);
      pn.out.emplace_back(std::move(t));
    }
    g.push_back(std::move(pn));
  }
  return g;
}

// The planner's graph of captured nodes (xdna_train.lazy_graph_capture JSON,
// as Python objects): tests plan captured steps without the NPU.
Graph graph_of(const pybind11::list& nodes) {
  namespace py = pybind11;
  std::function<Value(py::handle)> value = [&](py::handle h) {
    Value v;
    if (h.is_none()) return v;
    if (py::isinstance<py::bool_>(h)) {
      v.kind = Value::Bool;
      v.b = h.cast<bool>();
    } else if (py::isinstance<py::int_>(h) || py::isinstance<py::float_>(h)) {
      v.kind = Value::Scalar;
      v.num = h.cast<double>();
    } else if (py::isinstance<py::dict>(h)) {
      auto d = h.cast<py::dict>();
      if (!d.contains("s")) return v;
      v.kind = Value::Tensor_;
      v.t.sid = d["s"].cast<int64_t>();
      v.t.sizes = d["sh"].cast<std::vector<int64_t>>();
      v.t.strides = d["st"].cast<std::vector<int64_t>>();
      v.t.offset = d.contains("o") ? d["o"].cast<int64_t>() : 0;
      v.t.dtype = d["dt"].cast<std::string>();
      v.t.xdna = !d.contains("x") || d["x"].cast<int>() != 0;
    } else if (py::isinstance<py::list>(h)) {
      auto l = h.cast<py::list>();
      bool ints = true, bools = true;
      for (auto e : l) {
        ints = ints && py::isinstance<py::int_>(e) && !py::isinstance<py::bool_>(e);
        bools = bools && py::isinstance<py::bool_>(e);
      }
      if (l.size() && bools) {
        v.kind = Value::Bools;
        for (auto e : l) v.bools.push_back(e.cast<bool>());
      } else if (l.size() && ints) {
        v.kind = Value::Ints;
        for (auto e : l) v.ints.push_back(e.cast<int64_t>());
      } else {
        v.kind = Value::List;
        for (auto e : l) v.list.push_back(value(e));
      }
    }
    return v;
  };
  Graph g;
  for (auto h : nodes) {
    auto d = h.cast<py::dict>();
    Node n;
    n.op = d["op"].cast<std::string>();
    n.seq = d["seq"].cast<int64_t>();
    for (auto a : d["args"].cast<py::list>()) n.args.push_back(value(a));
    n.writes = d["w"].cast<std::vector<int>>();
    for (auto o : d["out"].cast<py::list>()) {
      if (o.is_none()) {
        n.out.emplace_back();
        n.out_alias.push_back(-1);
        continue;
      }
      auto od = o.cast<py::dict>();
      if (od.contains("alias")) {
        n.out.emplace_back();
        n.out_alias.push_back(od["alias"].cast<int>());
        continue;
      }
      Tensor t;
      t.sid = od["s"].cast<int64_t>();
      t.sizes = od["sh"].cast<std::vector<int64_t>>();
      t.strides = od["st"].cast<std::vector<int64_t>>();
      t.dtype = od["dt"].cast<std::string>();
      n.out.emplace_back(std::move(t));
      n.out_alias.push_back(-1);
    }
    g.push_back(std::move(n));
  }
  return g;
}

// The plan as Python objects: per node its placement; per submission its
// program, grid, start (record seq) and stages ("kind#seq").
pybind11::dict describe(const Graph& g, const Plan& p) {
  namespace py = pybind11;
  const auto& kinds = kKindNames;
  static const char* grads[] = {"dx", "skip", "out", "dx2", "epi", "pool", "up", "slice", "dxt"};
  py::list placement, subs;
  for (size_t i = 0; i < g.size(); ++i) placement.append(py::make_tuple(g[i].seq, g[i].op, p.placement[i]));
  for (const auto& s : p.subs) {
    if (s.stages.empty()) continue;
    py::list st;
    for (int k : s.stages) {
      const auto& x = p.stages[size_t(k)];
      std::string d = std::string(kinds[int(x.kind)]) + "#" + std::to_string(g[size_t(x.node)].seq);
      if (x.kind == Kind::Epi) d += std::string("/") + grads[int(x.grad)];
      st.append(d);
    }
    py::dict o;
    o["program"] = s.program;
    o["grid"] = s.grid;
    o["start"] = g[size_t(s.start)].seq;
    o["stages"] = st;
    o["boundary"] = s.boundary;
    subs.append(o);
  }
  // Every field the executors read, for planner equivalence checks.
  py::list stages;
  auto seq = [&](int node) { return node < 0 ? int64_t(-1) : g[size_t(node)].seq; };
  for (const auto& x : p.stages) {
    if (x.dropped) continue;
    py::dict d;
    d["kind"] = kinds[int(x.kind)];
    d["node"] = seq(x.node);
    d["grad"] = x.kind == Kind::Epi ? grads[int(x.grad)] : "";
    for (auto [name, v] : {std::pair{"conv", x.conv}, {"add", x.add}, {"conv2", x.conv2}, {"up", x.up}}) d[name] = seq(v);
    for (auto [name, v] : {std::pair{"src", x.src}, {"src2", x.src2}, {"dz", x.dz}, {"skip", x.skip},
                           {"consumer", x.consumer}, {"sub", x.sub}}) {
      d[name] = v;
    }
    d["c0"] = x.c0;
    d["dx_rows"] = x.dx_rows;
    d["im2col"] = x.im2col;
    d["tconv"] = x.tconv;
    stages.append(d);
  }
  py::dict out;
  out["placement"] = placement;
  out["submissions"] = subs;
  out["stages"] = stages;
  return out;
}
}  // namespace step_plan

// --- Plan step 4 (c): the plan's submissions as ONE NPU run each ----------
// Each stage's stream gets every DDR_PATCH moved to argument 0 with an
// offset into the stage's own buffers (any-BO patching; a multi-source
// argument addresses one buffer per 256 MB region), and the streams are
// joined into one (header op counts and sizes summed), as
// tests/run_conv3x3w_res_chain_hw.py does.  It runs on the xclbin of the
// fragments its stages need (step_plan::program_for, conv3x3w.py
// program_keeps).
// Chain nodes get their results in the representation the per-op path
// gives them (NPU rows, lazy segments, channel sums), so host readers and
// the per-op ops around a chain keep working.
// TODO(d): weights are packed and streams joined at every run; cache them per
// structure key when the replay lands.
std::atomic<uint64_t> g_chain_runs{0}, g_chain_stages{0}, g_chain_bwd_runs{0};
std::atomic<uint64_t> g_chain_replays{0};  // submissions run from their cached stream (ReplayArena)
bool& chain_exec_enabled() {
  static bool on = true;  // lazy_chain_exec (tests compare the graph bit for bit with it off)
  return on;
}

struct ChainProgram {
  std::string name;              // step_plan::program_for's
  ShimKernel* kernel = nullptr;  // conv3x3w-<program>.xclbin
  std::map<std::string, std::vector<uint32_t>> words;
  ShimBo* instr = nullptr;
  size_t instr_bytes = 0;
  bool xclbin_requested = false;
};

namespace chain_exec {
using R = XdnaConv3x3wRuntime;
constexpr size_t kObj = static_cast<size_t>(R::kKStep * R::kN / 8 * 9);  // one B object
constexpr int64_t kSumGroupRows = 4096;  // a sum stream's group (RTP_PSTEP)
constexpr uint64_t kRegion = uint64_t(1) << 28;  // conv3x3w.SRC_REGION elements * 2
// Stats / epilogue sum partials (32 cores x 64 rows) plus one core region
// the coef stage's gather reads past them.
constexpr size_t kSumBytes = static_cast<size_t>(R::kGroupOutRows + 64) * R::kN * 2;
constexpr size_t kScratchBytes = 4 * 64 * 128 * 2 * 2;

using StreamList = std::vector<std::pair<std::string, std::string>>;  // key, build args

// DDR_PATCH (12 words): opcode 0x81, size 48, argument at +8, 64-bit byte
// offset at +10.  Patches of the arguments in t move to argument 0 (base):
// old offset o in region j -> t[arg][j] + o - j * kRegion.
void patch_targets(std::vector<uint32_t>& w, const Targets& t, ShimBo* base) {
  const uint64_t b = shim_bo_address(base);
  for (size_t i = 4; i + 11 < w.size();) {
    if ((w[i] & 0xFF) != 0x81 || w[i + 1] != 48) {
      ++i;
      continue;
    }
    auto it = t.find(w[i + 8]);
    if (it != t.end()) {
      const uint64_t old = uint64_t(w[i + 10]) | (uint64_t(w[i + 11]) << 32);
      const size_t j = static_cast<size_t>(old / kRegion);
      TORCH_CHECK(j < it->second.size(), "XDNA chain: address patch outside the stage's buffers");
      const uint64_t v = shim_bo_address(it->second[j].bo) + it->second[j].off + (old - j * kRegion) - b;
      w[i + 8] = 0;
      w[i + 10] = static_cast<uint32_t>(v);
      w[i + 11] = static_cast<uint32_t>(v >> 32);
    }
    i += 12;
  }
}

// Appends stream s: its ops after out's (header words 2, 3: op count, bytes
// including the 16-byte header).
void join(std::vector<uint32_t>& out, const std::vector<uint32_t>& s) {
  if (out.empty()) {
    out = s;
    return;
  }
  out[2] += s[2];
  out[3] += s[3] - 16;
  out.insert(out.end(), s.begin() + 4, s.end());
}

XdnaLazySegment act_segment(float slope) {
  XdnaLazySegment seg;
  seg.act = slope == 0.f ? XdnaAct::Relu : XdnaAct::Leaky;
  seg.slope = slope;
  return seg;
}

// The program's kernel and its streams' words once every stream and the
// xclbin exist (queues the missing builds), else null with *why set.
ChainProgram* ready_program(R* rt, const std::string& program, StreamList& stream, const char** why) {
  static auto* programs = new std::map<std::string, ChainProgram>();  // process lifetime
  auto& prog = (*programs)[program];
  prog.name = program;
  bool ready = true;
  for (auto& [key, args] : stream) {
    if (key.empty()) continue;
    args += " --program " + program;
    ready = rt->builder.ready(key, args) && ready;  // queue every missing one
  }
  if (!ready) {
    *why = "streams building";
    return nullptr;
  }
  if (!prog.kernel && program == "base") {
    // The per-op convs' program: their hardware context, so running it after
    // them is no program switch.
    std::lock_guard<std::mutex> lock(rt->mutex);
    rt->load_kernel_locked();
    prog.kernel = rt->kernel;
  }
  if (!prog.kernel) {
    const auto xclbin = std::filesystem::path(rt->builder.dir) / ("conv3x3w-" + program + ".xclbin");
    if (!std::filesystem::exists(xclbin) && !prog.xclbin_requested && !rt->builder.cmd.empty()) {
      // Every stream exists, built for another program: one more build of
      // any of them writes this program's xclbin.
      prog.xclbin_requested = true;
      for (const auto& [key, args] : stream)
        if (!key.empty()) {
          auto* b = &rt->builder;
          if (b->sync) b->build(key, args);
          else std::thread([b, key = key, args = args] { b->build(key, args); }).detach();
          break;
        }
    }
    if (!std::filesystem::exists(xclbin)) {
      *why = "program building";
      return nullptr;
    }
    prog.kernel = shim_kernel_load(xdna_device(), xclbin.c_str(), nullptr, QOS_PRIORITY_NONE);
    TORCH_CHECK(prog.kernel, "failed to load conv3x3w-", program, ".xclbin: ", shim_last_error());
  }
  for (const auto& [key, args] : stream) {
    if (key.empty() || prog.words.count(key)) continue;
    auto blob = XdnaGemmRuntime::read_file(rt->builder.path(key).string());
    TORCH_CHECK(blob.size() % 4 == 0 && blob.size() >= 16, "conv3x3w stream is not word aligned: ", key);
    auto& w = prog.words[key];
    w.resize(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
  }
  return &prog;
}

// Patches and joins the stages' streams (stream[k], targets[k]; empty key:
// no stream) and runs them as one submission.
void submit(ChainProgram& prog, const StreamList& stream, const std::vector<Targets>& targets, ShimBo* base,
            const char* phase) {
  // Replay: the same keys and target addresses as this submission had last
  // time => its uploaded stream as it is (no join, patch or upload).
  ReplayArena::Instr* cached = nullptr;
  std::vector<uint64_t> sig;
  if (g_replay) {
    const size_t i = g_replay->next_instr++;
    if (i >= g_replay->instr.size()) g_replay->instr.resize(i + 1);
    cached = &g_replay->instr[i];
    sig.push_back(shim_bo_address(base));
    for (size_t k = 0; k < stream.size(); ++k) {
      sig.push_back(std::hash<std::string>{}(stream[k].first));
      for (const auto& [arg, ts] : targets[k]) {
        sig.push_back(arg);
        for (const auto& t : ts) sig.push_back(shim_bo_address(t.bo) + t.off);
      }
    }
    if (cached->bo && cached->program == prog.name && cached->sig == sig) {
      ScopedMappedCpu run_phase(phase);
      ShimBo* data[5] = {base, base, base, base, base};
      Conv3x3wRun run;
      note_dispatch(prog.kernel, prog.name);
      run.r = shim_run_kernel_start(prog.kernel, 3, cached->bo, cached->words, data, 5);
      TORCH_CHECK(run.r, "conv chain dispatch failed: ", shim_last_error());
      run.wait();
      g_chain_replays.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  std::vector<uint32_t> joined;
  {
    ScopedMappedCpu prep_phase("npu_chain.join_upload");
    for (size_t k = 0; k < stream.size(); ++k) {
      if (stream[k].first.empty()) continue;
      auto w = prog.words.at(stream[k].first);
      patch_targets(w, targets[k], base);
      join(joined, w);
  }
    const size_t bytes = joined.size() * 4;
    // A replayed flush keeps a stream per submission (its own BO), else the
    // program's one.
    ShimBo** bo = cached ? &cached->bo : &prog.instr;
    size_t* have = cached ? &cached->bytes : &prog.instr_bytes;
    if (cached && cached->program != prog.name) *have = 0;  // another program's kernel group
    if (bytes > *have) {
      if (*bo) shim_bo_free(*bo);
      *bo = alloc_instr_bo(prog.kernel, bytes);
      TORCH_CHECK(*bo, "failed to allocate the conv chain stream: ", shim_last_error());
      *have = bytes;
    }
    TORCH_CHECK(shim_bo_write(*bo, joined.data(), bytes, 0) == 0 && shim_bo_sync_to_device(*bo) == 0,
                "failed to upload the conv chain stream: ", shim_last_error());
    if (cached) {
      cached->program = prog.name;
      cached->sig = std::move(sig);
      cached->words = joined.size();
    }
  }
  ScopedMappedCpu run_phase(phase);  // dispatch and NPU wait
  ShimBo* data[5] = {base, base, base, base, base};
  Conv3x3wRun run;
  note_dispatch(prog.kernel, prog.name);
  run.r = shim_run_kernel_start(prog.kernel, 3, cached ? cached->bo : prog.instr, joined.size(), data, 5);
  TORCH_CHECK(run.r, "conv chain dispatch failed: ", shim_last_error());
  run.wait();
}

// conv3x3w.py phase_plan: units per row phase U (64 half-grid positions
// each, a multiple of 32) and the input rows the phase run reads (every
// unit's base + its windows).
struct PhasePlan {
  int64_t units = 0, read_rows = 0;
};
PhasePlan phase_plan(int64_t batch, int64_t height, int64_t wp) {
  const int64_t hh = height / 2, wph = (wp - 2) / 2 + 2, ip = (height + 2) * wp, per = (hh + 2) * wph;
  PhasePlan p;
  p.units = R::ceil_div(R::ceil_div(batch * per, 64), 32) * 32;
  int64_t span = 0, max_base = 0;
  for (int64_t a = 0; a < 2; ++a)
    for (int64_t j = 0; j < p.units; ++j) {
      const int64_t q0 = j * 64, b0 = q0 / per, yh0 = (q0 - b0 * per) / wph;
      const int64_t base = b0 < batch ? b0 * ip + std::max<int64_t>(0, 2 * yh0 - 1 + a) * wp : 0;
      max_base = std::max(max_base, base);
      for (int64_t m = 0; m < 64; ++m) {
        const int64_t q = q0 + m, b = q / per, yh = (q - b * per) / wph, xh = q - b * per - yh * wph;
        if (b < batch && yh > 0 && yh < hh + 1 && xh > 0 && xh < wph - 1) {
          span = std::max(span, b * ip + (2 * (yh - 1) + a + 1) * wp + 2 * (xh - 1) + 2 - base + 1);
        }
      }
    }
  p.read_rows = max_base + R::ceil_div(span, kConv3x3wWinRows) * kConv3x3wWinRows;
  return p;
}

// conv3x3w.py pool_plan: units (64 half-grid positions each, a multiple of
// 32) and the input rows the pool run reads (the last window start + one
// window; a window a unit does not need re-reads its base).
struct PoolPlan {
  int64_t units = 0, read_rows = 0;
};
PoolPlan pool_plan(int64_t batch, int64_t height, int64_t wp) {
  const int64_t hh = height / 2, wph = (wp - 2) / 2 + 2, ip = (height + 2) * wp, per = (hh + 2) * wph;
  const int64_t S = 2 * wp * std::max<int64_t>(1, kConv3x3wWinRows / (2 * wp));
  PoolPlan p;
  p.units = R::ceil_div(R::ceil_div(batch * per, 64), 32) * 32;
  int64_t nwin = 1, last_start = 0;
  std::vector<std::pair<int64_t, int64_t>> span(static_cast<size_t>(p.units), {-1, -1});
  for (int64_t j = 0; j < p.units; ++j)
    for (int64_t m = 0; m < 64; ++m) {
      const int64_t q = j * 64 + m, b = q / per, yh = (q - b * per) / wph, xh = q - b * per - yh * wph;
      if (b < batch && yh > 0 && yh < hh + 1 && xh > 0 && xh < wph - 1) {
        auto& [first, last] = span[size_t(j)];
        if (first < 0) first = b * ip + (2 * yh - 1) * wp;
        last = b * ip + (2 * yh - 1) * wp + 2 * xh - 1;
      }
    }
  for (const auto& [first, last] : span)
    if (first >= 0) nwin = std::max(nwin, R::ceil_div(last - first + 1, S));
  for (const auto& [first, last] : span)
    for (int64_t w = 0; w < nwin && first >= 0; ++w)
      if (first + w * S <= last) last_start = std::max(last_start, first + w * S);
  p.read_rows = last_start + kConv3x3wWinRows;
  return p;
}

// One chain's grid and its rows buffers: every buffer holds what a conv
// (groups * 2048 rows, even for a narrow one) and a sum (gs * 4096) read
// from padded grid row 0, plus the window, after the margin (buffer row q =
// padded grid row q).  A handoff of c channels is rows c wide: 128, or 64
// (a narrow conv's rows, conv3x3w --narrow, whose groups run in pairs).
struct Grid {
  int64_t B = 0, H = 0, W = 0, wp = 0, m_total = 0, groups = 0, gs = 0, read_rows = 0;
  Grid(int64_t b, int64_t h, int64_t w) : B(b), H(h), W(w), wp(w + 2) {
    m_total = B * (H + 2) * wp;
    groups = R::ceil_div(m_total, R::kGroupOutRows);
    gs = R::ceil_div(m_total, kSumGroupRows);
    read_rows = std::max(rows_alloc_groups(groups) * R::kGroupOutRows, gs * kSumGroupRows) + conv_win_span(wp);
    // ... and what a phase run reads (a stride-2 consumer of an output).
    if (H % 2 == 0 && W % 2 == 0) read_rows = std::max(read_rows, phase_plan(B, H, wp).read_rows);
    if (H % 2 == 0 && W % 2 == 0 && 2 * wp <= kConv3x3wWinRows) read_rows = std::max(read_rows, pool_plan(B, H, wp).read_rows);
  }
  static bool narrow(int64_t c) { return c <= 64; }
  // A c-channel tensor's rows: one block of 64 or 128 channels, or
  // ceil(c / 128) blocks of 128 (the per-op multi-block layout: block b at b *
  // block_stride); channels past c are zero (host_rows pads the same way).
  static int64_t pad(int64_t c) { return c <= 64 ? 64 : c <= 128 ? 128 : (c + 127) / 128 * 128; }
  static int64_t blocks(int64_t c) { return pad(c) > 128 ? pad(c) / 128 : 1; }
  static int64_t bw(int64_t c) { return std::min<int64_t>(pad(c), 128); }
  // Groups of a conv stream writing c channels.
  int64_t conv_groups(int64_t c) const { return narrow(c) ? rows_alloc_groups(groups) : groups; }
  // Per block.
  size_t margin(int64_t c) const { return static_cast<size_t>(wp + 1) * static_cast<size_t>(bw(c)) * 2; }
  size_t dbytes(int64_t c) const { return static_cast<size_t>(read_rows) * static_cast<size_t>(bw(c)) * 2 + margin(c); }
  std::string tag(int64_t c) const { return "g" + std::to_string(conv_groups(c)) + "_w" + std::to_string(wp); }
  std::string geo(int64_t c) const {
    return "--groups " + std::to_string(conv_groups(c)) + " --wp " + std::to_string(wp);
  }
  // The sum stage of two c-channel sources, a prologue each.
  // Sources of rows rs0 / rs1 channels wide (0: c; a pool's rows are 2 c:
  // max, index).
  std::string sum_key(int64_t c, int64_t rs0 = 0, int64_t rs1 = 0) const {
    const auto n = std::to_string(c / 64), w0 = std::to_string(rs0 ? rs0 : c), w1 = std::to_string(rs1 ? rs1 : c);
    return "g" + std::to_string(gs) + "_w" + std::to_string(wp) + "_c" + n + "_s" + n + "x" + w0 + "-" + n + "x" + w1 +
           "_p_a2";
  }
  std::string sum_args(int64_t c, int64_t rs0 = 0, int64_t rs1 = 0) const {
    const auto n = std::to_string(c / 64), w0 = std::to_string(rs0 ? rs0 : c), w1 = std::to_string(rs1 ? rs1 : c);
    return "--groups " + std::to_string(gs) + " --wp " + std::to_string(wp) + " --chunks " + n + " --srcs " + n +
           ":" + w0 + "," + n + ":" + w1 + " --prologue 1 --add 2";
  }
  // An output buffer of c-channel rows a stage writes `rows` rows of after
  // the margin; zero what it leaves (a pooled buffer holds another layout's
  // rows there, and NaN * 0 would poison sums).
  std::shared_ptr<Conv3x3wPacked> out(int64_t rows, int64_t c) const {
    const size_t bytes = dbytes(c), m = margin(c);
    auto o = acquire_npu_out(bytes * static_cast<size_t>(blocks(c)));
    const size_t written = m + static_cast<size_t>(rows) * static_cast<size_t>(bw(c)) * 2;
    for (int64_t b = 0; b < blocks(c); ++b) {
      const size_t at = static_cast<size_t>(b) * bytes;
      std::memset(static_cast<uint8_t*>(o->ptr) + at, 0, m);
      std::memset(static_cast<uint8_t*>(o->ptr) + at + written, 0, bytes - written);
      TORCH_CHECK(shim_bo_sync_to_device(o->sub(at, m)) == 0 &&
                      shim_bo_sync_to_device(o->sub(at + written, bytes - written)) == 0,
                  "failed to sync conv chain margins: ", shim_last_error());
    }
    return o;
  }
  // Block b of a stage's output buffer.
  Target block(const std::shared_ptr<Conv3x3wPacked>& o, int64_t c, int64_t b, bool with_margin = false) const {
    return {o->bo, static_cast<uint64_t>(b) * dbytes(c) + (with_margin ? margin(c) : 0)};
  }
  // The NPU rows of an outside c-channel tensor the stages can read directly
  // (padded grid row 0 at the returned offset), or nullopt.
  // rows: how many it reads (0: read_rows).  blk: block blk of 128-channel
  // block rows (row stride 128 < c).
  // Rows wider than c (a channel slice of wider rows, or padded ones): one
  // buffer of r.row_stride-channel rows.
  std::optional<Target> npu_rows(const XdnaConvRows& r, int64_t c, int64_t rows = 0, int64_t blk = 0) const {
    const bool blocked = r.row_stride < c;
    if (!r.npu || r.strips != 1 || (blocked && (r.row_stride != 128 || c % 128 || r.block_stride <= 0)) ||
        r.wp != wp || r.rows != m_total) {
      return std::nullopt;
    }
    const size_t row0 = static_cast<size_t>(r.base - r.margin * r.row_stride - static_cast<const uint16_t*>(r.npu->ptr) +
                                            blk * r.block_stride) * 2;
    if (r.npu->bytes < row0 + static_cast<size_t>(rows ? rows : read_rows) * static_cast<size_t>(r.row_stride) * 2) {
      return std::nullopt;
    }
    flush_for_npu_read(*r.npu, "conv chain input");
    return Target{r.npu->bo, row0};
  }
  // A stage's output buffer (c-channel rows) as the rows of a new tensor.
  // rs: rows of rs channels from padded grid row 0 at offset 0 instead (a
  // pool's: max, then index).
  at::Tensor rows_tensor(const std::shared_ptr<Conv3x3wPacked>& o, int64_t c, int64_t rs = 0) const {
    TORCH_CHECK(shim_bo_sync_from_device(o->bo) == 0, "failed to sync conv chain output: ", shim_last_error());
    o->host_dirty = false;
    auto rows = std::make_shared<XdnaConvRows>();
    rows->base = static_cast<const uint16_t*>(o->ptr) + (rs ? (wp + 1) * rs : int64_t(margin(c) / 2));
    rows->npu = o.get();
    rows->margin = wp + 1;
    rows->block_stride = static_cast<int64_t>(dbytes(c) / 2);
    rows->row_stride = rs ? rs : bw(c);  // c: the tensor's channels (the layout pads them)
    rows->wp = wp;
    rows->rows = m_total;
    rows->buffer = o;
    auto value = std::make_shared<XdnaVirtualValue>();
    value->rows = std::move(rows);
    auto r = empty_memory_format({c10::SymInt(B), c10::SymInt(c), c10::SymInt(H), c10::SymInt(W)},
                                 at::ScalarType::BFloat16, at::Layout::Strided, c10::Device(kXdnaType, 0), false,
                                 at::MemoryFormat::Contiguous);
    set_virtual_value(r, std::move(value));
    return r;
  }
};

// The 32 cores' float sums of c channels from a stats or epilogue S buffer
// (as Conv3x3wRuntime::run add_sums): core c's {a[128], b[128]} are the
// first 1 KB of its 64-row slab, element e at row (e % 64) / 8, channel
// (e / 64) * 8 + e % 8 (a narrow stream sums into channels 0-63).
void read_sums(Conv3x3wPacked& s, int64_t c, std::vector<double>& a, std::vector<double>& b) {
  TORCH_CHECK(shim_bo_sync_from_device(s.bo) == 0, "failed to sync conv chain sums: ", shim_last_error());
  a.assign(size_t(c), 0.0);
  b.assign(size_t(c), 0.0);
  const auto* sb = static_cast<const uint16_t*>(s.ptr);
  for (int64_t core = 0; core < 32; ++core) {
    const uint16_t* slab = sb + core * 64 * R::kN;
    float v[256];
    auto* vb = reinterpret_cast<uint16_t*>(v);
    for (int e = 0; e < 512; ++e) vb[e] = slab[((e % 64) / 8) * R::kN + (e / 64) * 8 + e % 8];
    for (int64_t ch = 0; ch < c; ++ch) {
      a[size_t(ch)] += v[ch];
      b[size_t(ch)] += v[128 + ch];
    }
  }
}

// A small host-computed result (BatchNorm parameter gradients) of meta's
// dtype.
at::Tensor host_result(const DeferredOutMeta& meta, const float* v) {
  std::vector<c10::SymInt> sizes(meta.sizes.begin(), meta.sizes.end());
  auto t = xdna_empty_like_shape(sizes, meta.dtype);
  cpu_alias(t).copy_(at::from_blob(const_cast<float*>(v), c10::IntArrayRef(meta.sizes), at::kFloat));
  mark_host_dirty(t);
  return t;
}

// Gives node n its results (results[j] for output j; undefined: none) and
// marks it run.  The results must be the only references to them, so the
// buffers (and their rows, sums) move into the outputs (adopt_result).
void finish_node(DeferredNode& n, std::vector<at::Tensor> results) {
  TORCH_INTERNAL_ASSERT(!n.done, "XDNA chain: a chain node ran during the chain's preparation");
  if (lazy_capture().on) capture_node(n);
  for (size_t j = 0; j < results.size() && j < n.outputs.size(); ++j) {
    if (!results[j].defined() || n.out_meta[j].alias_arg >= 0) continue;
    if (auto so = n.outputs[j].lock()) adopt_result(so, n.out_meta[j], std::move(results[j]), n.op);
  }
  n.done = true;
  n.inputs.clear();
  n.after.clear();
  g_lg_executed.fetch_add(1, std::memory_order_relaxed);
}

// Host rows of plain tensor t for the stages (one pack per tensor and chain).
struct HostInputs {
  std::unordered_map<const c10::StorageImpl*, Target> at;
  std::vector<std::shared_ptr<void>> keep;
  Target rows(const at::Tensor& t, const Grid& g) {
    auto& a = at[t.storage().unsafeGetStorageImpl()];
    if (!a.bo) {
      auto r = host_rows(t, g.wp, g.m_total, R::ceil_div(g.read_rows, R::kGroupOutRows), Grid::pad(t.size(1)));
      flush_for_npu_read(*r->npu, "conv chain input");
      a = {r->npu->bo, 0};
      keep.push_back(r);
    }
    return a;
  }
  // A plain tensor of more than 128 channels as 128-channel blocks (Grid::out's
  // layout: block b at b * dbytes(128)), what a sum stage reads.
  // TODO: one CPU copy per block (the channel slice made contiguous); a
  // strided converter would read t once (revisit if src_rows shows it).
  std::vector<Target> blocks(const at::Tensor& t, const Grid& g) {
    const int64_t nb = Grid::blocks(t.size(1));
    const size_t per = g.dbytes(128);
    auto buf = acquire_packed(per * static_cast<size_t>(nb));
    {
      ScopedMappedCpu phase("npu_conv3x3w.src_rows");
      std::memset(buf->ptr, 0, buf->bytes);
      ensure_host_current(t);
      const auto src = cpu_alias_unchecked(t);
      for (int64_t b = 0; b < nb; ++b) {
        const auto part = src.narrow(1, 128 * b, std::min<int64_t>(128, t.size(1) - 128 * b)).contiguous();
        xdna_nchw_to_rows_bf16(static_cast<const uint16_t*>(part.const_data_ptr()),
                               reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(buf->ptr) + b * per), int(g.B),
                               int(part.size(1)), int(g.H), int(g.W), 128);
      }
      TORCH_CHECK(shim_bo_sync_to_device(buf->bo) == 0, "failed to sync conv chain input: ", shim_last_error());
    }
    std::vector<Target> at;
    for (int64_t b = 0; b < nb; ++b) at.push_back({buf->bo, static_cast<uint64_t>(b) * per});
    keep.push_back(buf);
    return at;
  }
};

// The rows a stage reads for outside tensor t (c channels, grid g) and the
// prologue that reads them: NPU rows with their lazy BatchNorm / activation,
// or host rows of a plain tensor or of one segment of it (the per-op conv
// packs that input the same way).  rows: how many rows it reads (0: the
// grid's read_rows).
// Its rows are one buffer of c-channel rows (rs = c) or c / 128 blocks of
// 128-channel rows (rs = 128), at[b] each.
struct OutsideSource {
  std::vector<Target> at;
  int64_t rs = 0;
  std::optional<XdnaLazySegment> seg;
};
std::optional<OutsideSource> outside_source(const at::Tensor& t, const Grid& g, int64_t c, HostInputs& host,
                                            std::vector<std::shared_ptr<void>>& keep, int64_t rows = 0) {
  OutsideSource s;
  auto pro = conv_prologue_input(t);
  if (!pro) {
    // Padded rows (Grid::pad: a chain's or the per-op multi-block output, or
    // channels short of a 64-chunk): conv_prologue_input takes only rows
    // with whole chunks and every channel in one row.
    auto op = rows_operand(t);
    if (op && op->rows->npu && op->rows->strips == 1 && op->rows->row_stride == Grid::bw(t.size(1)) &&
        (!op->seg || (op->seg->up == 1 && !(op->seg->act == XdnaAct::Leaky && op->seg->slope > 1.f)))) {
      pro = ConvPrologueInput{op->rows, op->seg, op->keep};
    }
  }
  bool host_pass = false;
  if (pro) {
    s.rs = pro->rows->row_stride;
    for (int64_t b = 0; b < (c <= s.rs ? 1 : c / 128) && !host_pass; ++b) {
      auto at = g.npu_rows(*pro->rows, c, rows, b);
      if (!at && !pro->seg) {
        // Plain rows of another layout (the per-op path's strips, W > 64):
        // through the host.  TODO: one host pack per use; gone once its
        // producer is a chain stage (revisit if the census shows it).
        host_pass = true;
        s.at.clear();
        break;
      }
      if (!at) {
        if (lazy_debug()) std::fprintf(stderr, "lazy chain input: rows of another grid or too short\n");
        return std::nullopt;  // TODO: copy into a large enough buffer
      }
      s.at.push_back(*at);
    }
    if (!host_pass) {
      if (pro->seg) s.seg = *pro->seg;
      keep.push_back(pro->rows);
      keep.push_back(pro->keep);
      return s;
    }
    ensure_host_current(t);
  }
  const at::Tensor* plain = &t;
  if (auto v = host_pass ? nullptr : virtual_value_of(t)) {
    const XdnaLazySegment* sg = v->rows || v->composite != XdnaVirtualValue::Composite::None ||
            v->segments.size() != 1 ? nullptr : &v->segments[0];
    if (!sg || sg->up != 1 || sg->dy || sg->dx || virtual_value_of(sg->source) ||
        sg->source.sizes() != t.sizes() || !sg->source.is_contiguous()) {
      if (lazy_debug()) std::fprintf(stderr, "lazy chain input: a lazy value the prologue cannot apply\n");
      return std::nullopt;  // TODO: other lazy inputs
    }
    s.seg = *sg;
    plain = &sg->source;
    keep.push_back(v);
  }
  s.rs = Grid::pad(t.size(1));  // host_rows
  if (!rows) {
    s.at = {host.rows(*plain, g)};
  } else {
    auto hr = host_rows(*plain, g.wp, g.m_total, R::ceil_div(rows, R::kGroupOutRows), Grid::pad(plain->size(1)));
    flush_for_npu_read(*hr->npu, "conv chain input");
    s.at = {{hr->npu->bo, 0}};
    keep.push_back(hr);
  }
  return s;
}

// Rows of 64 channels, channel 0 one and the rest zero, covering everything
// a stage of grid g reads: the bias chunk's source (its centre tap times the
// bias weights adds the bias).  One per size, never written after.
Conv3x3wPacked* ones_rows(const Grid& g) {
  static std::mutex mutex;
  static auto* by_bytes = new std::map<size_t, std::shared_ptr<Conv3x3wPacked>>();  // process lifetime
  const size_t bytes = g.dbytes(64);
  std::lock_guard<std::mutex> lock(mutex);
  auto& o = (*by_bytes)[bytes];
  if (!o) {
    o = acquire_npu_out(bytes);
    auto* p = static_cast<uint16_t*>(o->ptr);
    std::memset(p, 0, bytes);
    for (size_t row = 0; row < bytes / 128; ++row) p[row * 64] = c10::BFloat16(1.f).x;
    TORCH_CHECK(shim_bo_sync_to_device(o->bo) == 0, "failed to sync conv chain ones: ", shim_last_error());
  }
  return o.get();
}

// The epilogue object (last B object of an --epilogue stream) of c
// channels: per 64-channel half, at 4096 h, the prologue layout of the
// activation's mask parameters (a narrow stream reads half 0 only).
// c0: the first channel of the stream's block (C > 128: Grid::blocks).
void write_epilogue_object(uint8_t* o, const XdnaLazySegment& seg, const Grid& g, int64_t c, int64_t c0 = 0) {
  std::memset(o, 0, kObj);
  for (int64_t hf = 0; hf < Grid::bw(c) / 64; ++hf)
    write_prologue_object(o + hf * 4096, &seg, c0 + hf * R::kKStep, c, g.wp, g.H, g.m_total, 0);
}

// The c-channel identity weights' centre-tap objects (a 1-tap class chunk
// each): a skip gradient added inside the dX matmul.
const std::vector<uint8_t>& identity_objects(int64_t c) {
  static std::mutex mutex;
  static auto* by_width = new std::map<int64_t, std::vector<uint8_t>>();  // process lifetime
  std::lock_guard<std::mutex> lock(mutex);
  auto& o = (*by_width)[c];
  if (o.empty()) {
    const int64_t n = c / 64;
    std::vector<uint16_t> w(size_t(c * c * 9), 0);
    for (int64_t i = 0; i < c; ++i) w[size_t((i * c + i) * 9 + 4)] = c10::BFloat16(1.f).x;
    std::vector<uint8_t> packed(size_t(n) * 9 * kObj);
    xdna_conv3x3w_pack_weights_bfp16(w.data(), packed.data(), int(c), int(c), int(n), 0);
    o.resize(size_t(n) * kObj);
    for (int64_t ch = 0; ch < n; ++ch)
      std::memcpy(o.data() + ch * kObj, packed.data() + (ch * 9 + 4) * kObj, kObj);
  }
  return o;
}
// A KxK stride-s pad-p conv of an outside input of few channels (a stem) as
// a 3x3 stride-1 conv at its output grid g: input row s (i + d) + a meets
// kernel row s d + a + p, d in [dmin, dmax] (dmin = floor(-p / s)); the 3x3
// taps cover d in groups of 3 (group gy's tap ty: d = ty - 1 + shift, shift
// = dmin + 3 gy + 1), so channel ((gy G + gx) s^2 + a s + b) C + c of padded
// output pixel (i', j') holds x[c] at (s (i' - 1 + shift_y) + a, s (j' - 1 +
// shift_x) + b), zero outside the image.  The pad ring holds those values
// too (a tap reads it), so the rows are written here (padded pixel 0 on),
// one host pass from the NCHW input: the boundary pack the image needs
// anyway, replacing at::im2col and the pack of its K K C channels.  The
// weight is W3[co][channel][ty][tx] = W[co][c][s d + a + p][s d' + b + p] (0
// past the kernel; stem_shift_taps).  The NPU runs 9 taps of one chunk
// instead of the im2col's 1 tap of ceil(K K C / 64).  The rows are attached
// to the input: its dW reads them (dw_by_3x3).  nullopt: more than 64
// channels.  TODO: more channels (chunks).
std::optional<std::pair<at::Tensor, at::Tensor>> stem_shift_operands(const at::Tensor& input, const at::Tensor& weight,
                                                                    int64_t s, int64_t p, const Grid& g) {
  const int64_t B = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3), K = weight.size(2);
  auto fdiv = [](int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  const int64_t dmin = fdiv(-p, s), dmax = fdiv(K - 1 - p, s), G = (dmax - dmin + 3) / 3;
  const int64_t n = G * G * s * s * C;
  if (n > 64 || weight.size(3) != K || g.B != B || !is_xdna(input)) return std::nullopt;
  ScopedMappedCpu phase("npu_chain.stem_pack");
  // The last step's rows (a pending dW holds its own reference): released
  // before the acquire, so a replayed flush gets the same buffer back.
  attach_stem_rows(input, nullptr);
  ensure_host_current(input);
  ensure_host_current(weight);
  const auto x = cpu_alias(input).contiguous();
  const auto* xp = static_cast<const uint16_t*>(x.const_data_ptr());
  auto o = g.out(g.conv_groups(64) * R::kGroupOutRows, 64);
  auto* rows = static_cast<uint16_t*>(o->ptr);
  const int64_t per = (g.H + 2) * g.wp;
  at::parallel_for(0, B * (g.H + 2), 1, [&](int64_t lo, int64_t hi) {
    for (int64_t r = lo; r < hi; ++r) {
      const int64_t b = r / (g.H + 2), i = r % (g.H + 2);
      for (int64_t j = 0; j < g.wp; ++j) {
        uint16_t* q = rows + ((b * per + i * g.wp + j) * 64);
        std::memset(q, 0, 64 * 2);
        for (int64_t gy = 0; gy < G; ++gy)
          for (int64_t gx = 0; gx < G; ++gx)
            for (int64_t a = 0; a < s; ++a)
              for (int64_t bb = 0; bb < s; ++bb) {
                const int64_t y = s * (i - 1 + dmin + 3 * gy + 1) + a, xx = s * (j - 1 + dmin + 3 * gx + 1) + bb;
                if (y < 0 || y >= H || xx < 0 || xx >= W) continue;
                const int64_t ch0 = (((gy * G + gx) * s + a) * s + bb) * C;
                for (int64_t c = 0; c < C; ++c) q[ch0 + c] = xp[((b * C + c) * H + y) * W + xx];
              }
      }
    }
  });
  TORCH_CHECK(shim_bo_sync_to_device(o->sub(0, static_cast<size_t>(B * per * 64 * 2))) == 0,
              "failed to sync stem rows: ", shim_last_error());
  // 64 channels (the rest zero): whole chunks, so the dW reads the rows
  // directly (conv_direct_input) instead of packing a host copy without the ring.
  const auto w = cpu_alias(weight).contiguous();
  auto w3c = at::zeros({weight.size(0), 64, 3, 3}, w.options());
  stem_shift_taps(K, s, p, C, [&](int64_t ch0, int64_t ty, int64_t tx, int64_t ky, int64_t kx) {
    w3c.narrow(1, ch0, C).select(3, tx).select(2, ty).copy_(w.select(3, kx).select(2, ky));
  });
  c10::InferenceMode no_cache;  // see im2col_operands
  auto w3 = xdna_empty_like_shape({c10::SymInt(weight.size(0)), c10::SymInt(64), c10::SymInt(3), c10::SymInt(3)},
                                  weight.scalar_type());
  cpu_alias(w3).copy_(w3c);
  mark_host_dirty(w3);
  auto rt = g.rows_tensor(o, 64);
  virtual_value_of(rt)->rows->block_stride = 128;  // one block: the per-op rows' value (conv_direct_input)
  auto sr = std::make_shared<XdnaStemRows>();
  sr->rows = rt;
  sr->k = K;
  sr->s = s;
  sr->p = p;
  attach_stem_rows(input, std::move(sr));
  return std::make_pair(rt, w3);
}

}  // namespace chain_exec

// Runs chain c of order as one submission on the forward program, and gives
// its conv and add nodes their results (NPU rows; a conv's with the channel
// sums its stats stage made).  The BatchNorm and activation nodes then run
// per op on those rows: BatchNorm from those sums (host math on 128 values).
// Numerics: inside the submission the coef stage's fp32 coefficients feed
// the consumers' prologues, while the per-op BatchNorm output rounds mean and
// variance to bf16 as ATen does: results match eager within bf16 tolerance,
// not bit for bit.  False (nothing changed) when the chain needs something
// this executor does not do yet, or its streams are still building.
bool run_forward_chain(const ForwardChain& c, const std::vector<std::shared_ptr<DeferredNode>>& order) {
  using namespace chain_match;
  using namespace chain_exec;
  auto* rt = conv3x3w_runtime_slot().get();
  if (!rt || g_npu_mode.load(std::memory_order_relaxed) == 0 || !conv_prologue_enabled() ||
      !lazy_pointwise_enabled()) {
    return false;
  }
  auto skip = [&](const char* why) {
    if (lazy_debug()) std::fprintf(stderr, "lazy chain of %zu stages not run: %s\n", c.stages.size(), why);
    return false;
  };
  ScopedMappedCpu prep_phase("npu_chain.fwd_prepare");  // includes the submission
  const auto& S = c.stages;
  const size_t n_st = S.size();
  auto node = [&](size_t k) -> DeferredNode& { return *order[S[k].node]; };
  auto act_slope = [&](size_t k) {
    const auto& n = node(k);
    const auto& name = n.op.schema().name();
    return name == "aten::relu" || name == "aten::relu_" ? 0.f : float(n.inputs[1].toScalar().toDouble());
  };
  // An im2col conv (a KxK stem): a 1x1 conv of these host operands.
  std::vector<std::optional<std::pair<at::Tensor, at::Tensor>>> ic(n_st);
  std::vector<bool> stem_shift(n_st, false);  // ic: stem_shift_operands' rows (their pad ring is data)
  for (size_t k = 0; k < n_st; ++k) {
    if (!S[k].im2col) continue;
    const auto& n = node(k);
    const auto st = n.inputs[3].toIntVector(), pd = n.inputs[4].toIntVector();
    const std::vector<c10::SymInt> sv(st.begin(), st.end()), pv(pd.begin(), pd.end());
    const auto& x = *tensor_arg(n, 0);
    const auto& w = *tensor_arg(n, 1);
    const int64_t Ho = (x.size(2) + 2 * pd[0] - w.size(2)) / st[0] + 1, Wo = (x.size(3) + 2 * pd[1] - w.size(3)) / st[1] + 1;
    if (st[0] == st[1] && pd[0] == pd[1]) ic[k] = stem_shift_operands(x, w, st[0], pd[0], Grid(x.size(0), Ho, Wo));
    stem_shift[k] = ic[k].has_value();
    if (!ic[k]) ic[k] = im2col_operands(x, w, sv, pv);
  }
  auto conv_x = [&](size_t k) { return ic[k] ? &ic[k]->first : tensor_arg(node(k), 0); };
  auto conv_w = [&](size_t k) { return ic[k] ? &ic[k]->second : tensor_arg(node(k), 1); };
  const at::Tensor* x0 = nullptr;
  for (size_t k = 0; k < n_st && !x0; ++k)
    if (S[k].kind == ChainStage::Conv) x0 = conv_x(k);
  // One grid for every stage (stride-1 convs, element-wise rest); per stage
  // its input and output channels (a conv's from its weight).
  // A stride-2 conv's grid is its output's (its input is read through a
  // phase run).
  // cin / cout: the padded widths the streams and buffers use (Grid::pad);
  // cin_r / cout_r: the tensors' channels (weights, parameters, results).
  std::vector<int64_t> cin(n_st), cout(n_st), cin_r(n_st), cout_r(n_st);
  std::vector<const at::Tensor*> bias(n_st, nullptr);
  // k1: a 1x1 conv (the centre tap: tap class 1, one tap per chunk; with
  // stride 2 it reads phase (0, 0) of the phase run's rows).
  // pool: a 2x2 max pool, its input (the full grid) read by a pool run.
  // k4: a 4x4 stride-2 conv (s2 too; conv3x3w --kernel 4, TAPS4).
  // tc: a 4x4 stride-2 transposed conv (its input on the half grid; phase
  // convs and the merge, TConvRuns).
  std::vector<bool> s2(n_st, false), k1(n_st, false), k4(n_st, false), pool(n_st, false), tc(n_st, false);
  for (size_t k = 0; k < n_st; ++k) {
    pool[k] = S[k].kind == ChainStage::Pool;
    tc[k] = S[k].kind == ChainStage::Conv && S[k].tconv;
    k4[k] = S[k].kind == ChainStage::Conv && !ic[k] && !tc[k] && conv_w(k)->size(2) == 4;
    s2[k] = S[k].kind == ChainStage::Conv && !ic[k] && !tc[k] && ints_are(node(k).inputs[3], 2);
    k1[k] = S[k].kind == ChainStage::Conv && conv_w(k)->size(2) == 1;
  }
  // A pool's window; mx: it runs as the max mode (conv3x3w --max, as the
  // planner's pool_reason chose), else as the 2x2 pool run.
  std::vector<step_plan::PoolShape> psh(n_st);
  std::vector<bool> mx(n_st, false);
  for (size_t k = 0; k < n_st; ++k) {
    if (!pool[k]) continue;
    const auto& in = node(k).inputs;
    const auto kk = in[1].toIntVector(), st = in[2].toIntVector(), pd = in[3].toIntVector();
    psh[k] = {kk[0], st.empty() ? kk[0] : st[0], pd[0]};
    const auto& x = *tensor_arg(node(k), 0);
    mx[k] = psh[k].s == 1 || step_plan::split_fits(x.size(0), x.size(2), x.size(3), x.size(1));
  }
  size_t k0 = 0;  // the first conv (its input is x0)
  while (k0 < n_st && S[k0].kind != ChainStage::Conv) ++k0;
  const int64_t f0 = k0 < n_st && s2[k0] ? 2 : 1;
  const bool up0 = k0 < n_st && tc[k0];
  const int64_t gh = x0 ? (up0 ? 2 * x0->size(2) : x0->size(2) / f0) : 0, gw = x0 ? (up0 ? 2 * x0->size(3) : x0->size(3) / f0) : 0;
  for (size_t k = 0; k < n_st; ++k) {
    const auto* t = S[k].kind == ChainStage::Conv ? conv_x(k) : tensor_arg(node(k), 0);
    const int64_t f = s2[k] || (pool[k] && psh[k].s == 2) ? 2 : 1;
    if (!t || t->dim() != 4 || t->size(0) != x0->size(0) ||
        (tc[k] ? 2 * t->size(2) != gh || 2 * t->size(3) != gw : t->size(2) != gh * f || t->size(3) != gw * f)) {
      return skip("not one grid");
    }
    if (S[k].kind == ChainStage::Conv && node(k).conv_placement == 2) return skip("a conv placed on the CPU");
    cin_r[k] = t->size(1);
    // A transposed conv's weight is (cin, cout, 4, 4).
    cout_r[k] = S[k].kind == ChainStage::Conv ? tensor_arg(node(k), 1)->size(tc[k] ? 1 : 0) : cin_r[k];
    cin[k] = Grid::pad(cin_r[k]);
    cout[k] = Grid::pad(cout_r[k]);
    if (S[k].kind == ChainStage::Conv && node(k).inputs[2].isTensor() && node(k).inputs[2].toTensor().defined()) {
      bias[k] = &node(k).inputs[2].toTensor();
    }
  }
  const Grid g(x0->size(0), gh, gw);
  if (g.groups > R::kMaxGroups) return skip("grid too large");

  // Readers inside the chain, and for each BatchNorm the one conv / add
  // source its coef stage writes the prologue of (directly or through an
  // activation, whose slope the coefficients then carry).
  std::vector<std::vector<int>> users(n_st);
  for (size_t k = 0; k < n_st; ++k)
    for (int s : {S[k].src, S[k].src2})
      if (s >= 0) users[size_t(s)].push_back(int(k));
  struct CoefTarget {
    int stage = -1, slot = 0;
    float slope = 1.f;
  };
  std::vector<CoefTarget> coef(n_st);
  std::vector<bool> stats(n_st, false);
  for (size_t b = 0; b < n_st; ++b) {
    if (S[b].kind != ChainStage::Bn) continue;
    stats[size_t(S[b].src)] = true;
    std::vector<std::pair<int, float>> via{{int(b), 1.f}};
    for (int a : users[b])
      if (S[a].kind == ChainStage::Act) via.emplace_back(a, act_slope(size_t(a)));
    int n = 0;
    for (auto [v, slope] : via)
      for (int u : users[size_t(v)]) {
        if (S[u].kind != ChainStage::Conv && S[u].kind != ChainStage::Add) continue;
        coef[b] = {u, S[u].src == v ? 0 : 1, slope};
        ++n;
      }
    // TODO: a coef stage per consumer when a BatchNorm feeds several.
    if (n > 1) return skip("a BatchNorm with several consumers");
  }

  // C > 128: a stage runs per 128-channel block (Grid::blocks): a conv one
  // stream per output block (all input chunks each), a sum one per block, a
  // BatchNorm one coef run per (its block, consumer block).
  // TODO(step 5): one coef run per BatchNorm for all blocks and consumer
  // blocks (design: coef over several S regions + a DMA copy of the prologue
  // objects); now a BatchNorm of C feeding a conv of cout costs
  // blocks(C) * blocks(cout) coef runs (~0.35 ms each).  Revisit when the
  // NPU-resident profile shows them.
  HostInputs host;
  std::vector<std::shared_ptr<void>> keep;  // alive until the submission ends
  std::optional<ScopedMappedCpu> phase(std::in_place, "npu_chain.fwd_buffers");
  std::vector<std::shared_ptr<Conv3x3wPacked>> out(n_st);
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> stat(n_st), bbuf(n_st), param(n_st), saved(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind == ChainStage::Conv) out[k] = g.out(g.conv_groups(cout[k]) * R::kGroupOutRows, cout[k]);
    if (S[k].kind == ChainStage::Add) out[k] = g.out(g.gs * kSumGroupRows, cout[k]);
    if (pool[k]) {
      // Rows of 2 c channels (max, index) from padded grid row 0, what every
      // reader reads; past what the pool writes zero (the max mode writes
      // conv output rows: from padded pixel wp + 1, its groups' rows; the
      // rows before them zero too).
      const int64_t rs = 2 * cout[k];
      const size_t lead = mx[k] ? static_cast<size_t>((g.wp + 1) * rs * 2) : 0;
      const size_t written = mx[k] ? lead + static_cast<size_t>(g.groups * R::kGroupOutRows * rs * 2)
                                   : static_cast<size_t>(pool_plan(g.B, 2 * g.H, 2 * g.W + 2).units * 64 * rs * 2);
      const size_t bytes = std::max(written, static_cast<size_t>(g.read_rows * rs * 2));
      out[k] = acquire_npu_out(bytes);
      if (lead) {
        std::memset(out[k]->ptr, 0, lead);
        TORCH_CHECK(shim_bo_sync_to_device(out[k]->sub(0, lead)) == 0, "failed to sync pool rows: ", shim_last_error());
      }
      if (bytes > written) {
        std::memset(static_cast<uint8_t*>(out[k]->ptr) + written, 0, bytes - written);
        TORCH_CHECK(shim_bo_sync_to_device(out[k]->sub(written, bytes - written)) == 0, "failed to sync pool rows: ",
                    shim_last_error());
      }
    }
    if (stats[k])
      for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) stat[k].push_back(acquire_npu_out(kSumBytes));
  }

  // Source i of stage k: its rows (one buffer of rs-channel rows, or blocks
  // of 128) and the prologue that reads them (host-written object, or the
  // coef stage's).
  struct Src {
    std::vector<Target> at;
    int64_t rs = 0;
    std::optional<XdnaLazySegment> seg;
    bool coef = false;
    bool raw = false;  // no prologue at all: its pad rows are data (stem_shift_operands)
  };
  auto chain_rows = [&](Src& s, size_t l) {
    if (pool[l]) {  // the max at channels 0..c of rows of 2 c
      s.at = {{out[l]->bo, 0}};
      s.rs = 2 * cout[l];
      return;
    }
    for (int64_t b = 0; b < Grid::blocks(cout[l]); ++b) s.at.push_back(g.block(out[l], cout[l], b));
    s.rs = Grid::bw(cout[l]);
  };
  auto source = [&](size_t k, int i) -> std::optional<Src> {
    const int l = i == 0 ? S[k].src : S[k].src2;
    Src s;
    if (l < 0) {
      const auto& t = i == 0 && ic[k] ? ic[k]->first : *tensor_arg(node(k), size_t(i));
      auto o = outside_source(t, g, cin[k], host, keep);
      if (!o) return std::nullopt;
      s.at = o->at;
      s.rs = o->rs;
      s.seg = o->seg;
      // A sum stream reads 128-channel blocks: wider rows of a plain tensor
      // become those (resnet's first block of a stage after a host op).
      if (S[k].kind == ChainStage::Add && Grid::blocks(cin[k]) > 1 && s.rs != 128 && !s.seg && !virtual_value_of(t)) {
        s.at = host.blocks(t, g);
        s.rs = 128;
      }
      return s;
    }
    const auto& ls = S[size_t(l)];
    if (ls.kind == ChainStage::Conv || ls.kind == ChainStage::Add || ls.kind == ChainStage::Pool) {
      chain_rows(s, size_t(l));
    } else if (ls.kind == ChainStage::Bn) {
      chain_rows(s, size_t(ls.src));
      s.coef = true;
    } else {  // Act
      const auto& in = S[size_t(ls.src)];
      if (in.kind == ChainStage::Bn) {
        chain_rows(s, size_t(in.src));
        s.coef = true;
      } else {
        chain_rows(s, size_t(ls.src));
        s.seg = act_segment(act_slope(size_t(l)));
      }
    }
    return s;
  };
  phase.emplace("npu_chain.fwd_inputs");
  // A conv input that is a channel concatenation and / or a nearest 2x
  // upsample (lazy segments: lazy_cat, lazy_upsample2x): a source part per
  // segment, read with that segment's affine / activation as its prologue;
  // an upsampled part first becomes full-grid rows by a merge run in this
  // submission (conv3x3w --merge, its 4 phase regions on the half-grid
  // source rows: phase (a, b) reads pixel (y, x)).  The parts' chunks follow
  // each other, each part padded to whole chunks (zero weights there).
  // The merge leaves the padding rows as the pooled buffer held them: the
  // prologue zeroes them.
  struct Part {
    Src src;                   // full-grid rows (upsampled: the merge's output)
    int64_t c = 0, ch0 = 0;    // its channels, its first chunk
    std::vector<Target> half;  // upsampled: the source's rows (per block)
    std::shared_ptr<Conv3x3wPacked> merged;
    int64_t cm = 0;            // the merged rows' width (Grid::out)
  };
  std::vector<std::vector<Part>> parts(n_st);
  std::vector<int64_t> part_chunks(n_st, 0);
  const Grid ghalf(g.B, g.H / 2, g.W / 2);
  auto cat_parts = [&](size_t k) -> bool {
    auto v = consumable_value_of(*tensor_arg(node(k), 0));
    if (!v || v->rows || v->composite != XdnaVirtualValue::Composite::None) return true;  // not a cat / upsample
    bool cat = v->segments.size() > 1;
    for (const auto& sg : v->segments) cat = cat || sg.up != 1;
    if (!cat) return true;
    // TODO(step 5): a 1x1 or stride-2 conv of a cat / upsample (not in the
    // benchmark set's census).
    if (k1[k] || s2[k] || tc[k]) return false;
    keep.push_back(v);
    for (const auto& sg : v->segments) {
      if (sg.dy || sg.dx || (sg.up != 1 && sg.up != 2) || (sg.up == 2 && (g.H % 2 || g.W % 2))) return false;
      Part pt;
      pt.c = sg.source.size(1);
      pt.ch0 = part_chunks[k];
      auto o = outside_source(sg.source, sg.up == 2 ? ghalf : g, Grid::pad(pt.c), host, keep);
      if (!o || o->seg) return false;
      if (!sg.scale.empty() || sg.act != XdnaAct::None) pt.src.seg = sg;
      pt.src.rs = o->rs;
      if (sg.up == 1) {
        pt.src.at = o->at;
      } else {
        if ((o->rs != 64 && o->rs != 128) || g.B * ghalf.H * ghalf.W * o->rs % 256) return false;  // conv3x3w MERGE_OBJ
        pt.half = o->at;
        pt.cm = o->at.size() > 1 ? Grid::pad(pt.c) : o->rs;
        pt.merged = g.out(g.m_total, pt.cm);
        for (size_t b = 0; b < o->at.size(); ++b) pt.src.at.push_back(g.block(pt.merged, pt.cm, int64_t(b)));
      }
      part_chunks[k] += Grid::pad(pt.c) / 64;
      parts[k].push_back(std::move(pt));
    }
    return true;
  };
  std::vector<std::array<Src, 2>> src(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind == ChainStage::Conv && S[k].src < 0) {
      if (!cat_parts(k)) return skip("a cat / upsample input the parts cannot read");
      if (!parts[k].empty()) continue;
    }
    const int n_src = s2[k] || tc[k] ? 0 : S[k].kind == ChainStage::Conv ? 1 : S[k].kind == ChainStage::Add ? 2 : 0;
    for (int i = 0; i < n_src; ++i) {
      auto s = source(k, i);
      if (!s) return skip("an outside input the stages cannot read");
      src[k][size_t(i)] = std::move(*s);
    }
    if (stem_shift[k]) src[k][0].raw = true;
    // A sum stream reads block b of each source with the block's row stride.
    if (S[k].kind == ChainStage::Add && Grid::blocks(cin[k]) > 1)
      for (const auto& sr : src[k])
        if (sr.rs != 128) return skip("an add of wide host rows");  // TODO: a sum source of rs-channel rows
  }

  // Transposed convs: output phase (a, b) is a conv of the input (half-grid
  // rows, with its producer's prologue) in class 4, read from p + (a, b) by
  // the merge (as the stride-2 dX's phase convs, W_T their weight: kernel
  // index 3 - a - 2 cy); its bias a class-0 chunk of ones (the _f4 centre
  // tap; the ones its own source, first).  Per output block 4 phase convs
  // and the merge into the stage's rows.
  struct TConvRuns {
    std::optional<OutsideSource> x;
    size_t s0 = 0, out_block = 0;
    std::array<std::shared_ptr<Conv3x3wPacked>, 4> out;
    std::vector<std::array<std::shared_ptr<Conv3x3wPacked>, 4>> b;  // per output block
  };
  std::vector<TConvRuns> tcr(n_st);
  const Grid gup(g.B, g.H / 2, g.W / 2);  // a transposed conv's input grid
  for (size_t k = 0; k < n_st; ++k) {
    if (!tc[k]) continue;
    tcr[k].x = outside_source(*tensor_arg(node(k), 0), gup, cin[k], host, keep);
    if (!tcr[k].x || tcr[k].x->at.size() != 1) return skip("a transposed conv input the phase convs cannot read");
  }
  // A stride-2 conv's input phases: the split (conv3x3w --split: DMA only,
  // in every program) as stages of this submission, the conv applying the
  // producer's BatchNorm / activation as its prologue (which also zeroes the
  // pads the split leaves unwritten).  The phase run (its own program: a
  // switch there and one back per stride-2 layer) only where the split's
  // sizes do not fit (its DMA moves MERGE_OBJ = 256-element pieces).
  // split_of[k]: the stage whose split rows k reads (two stride-2 convs of
  // one input share them: resnet's downsample), split_src its input.
  std::vector<int> split_of(n_st, -1);
  std::vector<std::optional<OutsideSource>> split_src(n_st);
  const Grid gfull(g.B, 2 * g.H, 2 * g.W);  // a stride-2 conv's input grid
  // A stride-2 max pool reads the split's rows too (one split per input);
  // a stride-1 one its input's rows (mx_src).
  std::vector<std::optional<OutsideSource>> mx_src(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (!(pool[k] && mx[k] && psh[k].s == 1)) continue;
    auto o = outside_source(*tensor_arg(node(k), 0), g, cin[k], host, keep);
    if (!o || o->at.size() != 1 || o->rs != Grid::bw(cin[k])) return skip("a pool input the max mode cannot read");
    mx_src[k] = std::move(o);
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (!(s2[k] || (pool[k] && mx[k] && psh[k].s == 2)) || (g.B * g.H * g.W * Grid::bw(cin[k])) % 256) continue;
    const auto& x = *tensor_arg(node(k), 0);
    for (size_t j = 0; j < k && split_of[k] < 0; ++j)
      if (split_of[j] == int(j) && tensor_arg(node(j), 0)->is_same(x)) split_of[k] = int(j);
    if (split_of[k] >= 0) {
      src[k][0].seg = split_src[size_t(split_of[k])]->seg;
      continue;
    }
    // The split reads from conv output row 0 (padded pixel wp + 1).
    auto o = outside_source(x, gfull, cin[k], host, keep, gfull.m_total + gfull.wp + 1);
    if (!o || o->at.size() != size_t(Grid::blocks(cin[k])) || o->rs != Grid::bw(cin[k])) {
      return skip("a stride-2 input the split cannot read");
    }
    split_of[k] = int(k);
    src[k][0].seg = o->seg;
    split_src[k] = std::move(o);
  }

  // Streams: per stage its block streams (sk[k]); a BatchNorm's coef runs.
  struct CoefRun {
    size_t bn;
    int64_t blk, cblk;  // its block, the consumer's block
  };
  std::vector<CoefRun> coef_runs;
  // An upsampled part's merge run (block b of its rows), its stream index.
  struct MergeRun {
    const Part* part;
    size_t b, stream;
  };
  std::vector<MergeRun> merge_runs;
  StreamList stream;
  std::vector<std::vector<size_t>> sk(n_st);
  std::vector<size_t> split_st(n_st, 0);  // a split_of[k] == k stage's first split stream
  std::vector<size_t> mx_st(n_st, 0);     // a max-mode pool's first stream (one per 64-channel chunk)
  std::vector<size_t> coef_stream;
  // Stage k's split runs (split_of[k] == k), one per input block: rows of 4
  // cin channels, block b at channel b * 128 of each phase.
  auto emit_split = [&](size_t k) {
    if (split_of[k] != int(k)) return;
    const auto& sx = *tensor_arg(node(k), 0);
    const auto sc = std::to_string(Grid::bw(cin[k]) / 64), srs = std::to_string(split_src[k]->rs);
    const std::string o4 = Grid::blocks(cin[k]) > 1 ? std::to_string(4 * cin[k]) : "";
    const auto sb = std::to_string(sx.size(0)), sw = std::to_string(gfull.wp), sh = std::to_string(sx.size(2));
    split_st[k] = stream.size();
    for (int64_t b = 0; b < Grid::blocks(cin[k]); ++b)
      stream.emplace_back("g" + sb + "_w" + sw + "_c" + sc + "_i" + srs + (o4.empty() ? "" : "_o" + o4) + "_u" + sh,
                          "--groups " + sb + " --wp " + sw + " --chunks " + sc + " --in-cin " + srs +
                              (o4.empty() ? "" : " --out-rs " + o4) + " --split " + sh);
  };
  for (size_t k = 0; k < n_st; ++k) {
    const auto ch = std::to_string(cin[k] / 64), ci = std::to_string(cin[k]);
    const bool nr = Grid::narrow(cout[k]);
    if (tc[k]) {
      const auto rs = std::to_string(tcr[k].x->rs), nb = std::to_string(bias[k] ? 1 : 0);
      const auto c = std::to_string(cin[k] / 64 + (bias[k] ? 1 : 0));
      const std::string in = bias[k] ? "_s1x64-" + ch + "x" + rs : "_i" + rs;
      const std::string in_args = bias[k] ? " --srcs 1:64," + ch + ":" + rs : " --in-cin " + rs;
      const std::string f4 = bias[k] ? "_f4" : "", f4_args = bias[k] ? " --kernel 4" : "";
      const auto mc = std::to_string(Grid::bw(cout[k]) / 64);
      tcr[k].s0 = stream.size();
      for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
        for (int ph = 0; ph < 4; ++ph) {
          stream.emplace_back(gup.tag(cout[k]) + "_c" + c + in + "_t" + nb + "-0-0-0-" + ch + "_p16" + (nr ? "_n" : "") + f4,
                              gup.geo(cout[k]) + " --chunks " + c + in_args + " --classes " + nb + ",0,0,0," + ch +
                                  " --prologue 16" + (nr ? " --narrow 1" : "") + f4_args);
        }
        stream.emplace_back("g" + std::to_string(g.B) + "_w" + std::to_string(g.wp) + "_c" + mc + "_y" + std::to_string(g.H),
                            "--groups " + std::to_string(g.B) + " --wp " + std::to_string(g.wp) + " --chunks " + mc +
                                " --merge " + std::to_string(g.H));
      }
    } else if (s2[k]) {
      // The 4 phases of the input as one direct-rows input of 4 cin channels,
      // phase p's chunks in tap class p + 1 (conv3x3w.TAPS; a 4x4 TAPS4).
      // A 1x1 reads only phase (0, 0): the first cin / 64 chunks, class 1.
      // A bias: one more class-1 chunk (phase (0, 0) holds the centre tap)
      // reading ones (ones_rows), so the input is 2-3 sources: phase (0, 0)'s
      // chunks, the ones, the other phases' chunks (s2_targets).
      const int64_t n = cin[k] / 64, nb = bias[k] ? 1 : 0;
      const auto c4 = std::to_string((k1[k] ? n : 4 * n) + nb), i4 = std::to_string(4 * cin[k]), nn = std::to_string(n);
      const std::string rest = k1[k] ? ",0,0,0" : "," + ch + "," + ch + "," + ch;
      const std::string cls = "0," + std::to_string(n + nb) + rest;
      std::string key_cls = cls;
      for (auto& x : key_cls) x = x == ',' ? '-' : x;
      // Its split runs (one per input block, rows of 4 cin channels: block b
      // at channel b * 128 of each phase), then every phase chunk with the
      // input's prologue (a 1x1: phase (0, 0), class 1).
      const std::string pm = split_of[k] < 0 ? "" : k1[k] ? "2" : "30";
      emit_split(k);
      std::string in = "_c" + c4 + "_i" + i4, in_args = " --chunks " + c4 + " --in-cin " + i4;
      if (bias[k]) {
        in = "_c" + c4 + "_s" + nn + "x" + i4 + "-1x64" + (k1[k] ? "" : "-" + std::to_string(3 * n) + "x" + i4);
        in_args = " --chunks " + c4 + " --srcs " + nn + ":" + i4 + ",1:64" + (k1[k] ? "" : "," + std::to_string(3 * n) + ":" + i4);
      }
      for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
        sk[k].push_back(stream.size());
        stream.emplace_back(
            g.tag(cout[k]) + in + "_t" + key_cls + (pm.empty() ? "" : "_p" + pm) + (nr ? "_n" : "") + (stats[k] ? "_b" : "") +
                (k4[k] ? "_f4" : ""),
            g.geo(cout[k]) + in_args + " --classes " + cls + (pm.empty() ? "" : " --prologue " + pm) +
                (nr ? " --narrow 1" : "") + (stats[k] ? " --stats 1" : "") + (k4[k] ? " --kernel 4" : ""));
      }
    } else if (pool[k] && mx[k]) {
      // Max mode: [its split,] per 64-channel chunk a window reduce over the
      // taps (stride 2: the phase classes of the split's rows, sources at
      // phase p's chunk; stride 1: class 0 of the input's rows), into rows
      // of 2 cin (max, index).
      emit_split(k);
      const auto o2 = cin[k] > 64 ? std::to_string(2 * cin[k]) : "";
      const std::string tail = (o2.empty() ? "" : "_o" + o2) + (psh[k].s == 2 && psh[k].k == 2 ? "_f2" : "") + "_r";
      const std::string targs = (o2.empty() ? "" : " --out-rs " + o2) +
                                (psh[k].s == 2 && psh[k].k == 2 ? " --kernel 2" : "") + " --max 1";
      const auto G = "g" + std::to_string(g.groups) + "_w" + std::to_string(g.wp);
      const auto Ga = "--groups " + std::to_string(g.groups) + " --wp " + std::to_string(g.wp);
      mx_st[k] = stream.size();
      for (int64_t ch = 0; ch < cin[k] / 64; ++ch) {
        if (psh[k].s == 2) {
          const auto r4 = std::to_string(4 * cin[k]);
          stream.emplace_back(G + "_c4_s1x" + r4 + "-1x" + r4 + "-1x" + r4 + "-1x" + r4 + "_t0-1-1-1-1_p30" + tail,
                              Ga + " --chunks 4 --srcs 1:" + r4 + ",1:" + r4 + ",1:" + r4 + ",1:" + r4 +
                                  " --classes 0,1,1,1,1 --prologue 30" + targs);
        } else {
          const auto rs = std::to_string(mx_src[k]->rs);
          stream.emplace_back(G + "_c1_i" + rs + "_p" + tail, Ga + " --chunks 1 --in-cin " + rs + " --prologue 1" + targs);
        }
      }
    } else if (S[k].kind == ChainStage::Conv && !parts[k].empty()) {
      // A cat / upsample input: its merges, then the conv over every part's
      // buffers (and the bias chunk).
      std::string ks, as;
      for (auto& pt : parts[k]) {
        const int64_t per = Grid::pad(pt.c) / 64 / int64_t(pt.src.at.size());
        for (size_t b = 0; b < pt.src.at.size(); ++b) {
          ks += (ks.empty() ? "" : "-") + std::to_string(per) + "x" + std::to_string(pt.src.rs);
          as += (as.empty() ? "" : ",") + std::to_string(per) + ":" + std::to_string(pt.src.rs);
          if (!pt.merged) continue;
          merge_runs.push_back({&pt, b, stream.size()});
          const auto mc = std::to_string(pt.src.rs / 64);
          stream.emplace_back("g" + std::to_string(g.B) + "_w" + std::to_string(g.wp) + "_c" + mc + "_y" + std::to_string(g.H),
                              "--groups " + std::to_string(g.B) + " --wp " + std::to_string(g.wp) + " --chunks " + mc +
                                  " --merge " + std::to_string(g.H));
        }
      }
      const auto n = std::to_string(part_chunks[k]), nall = std::to_string(part_chunks[k] + (bias[k] ? 1 : 0));
      const std::string in = "_c" + nall + "_s" + ks + (bias[k] ? "-1x64_t" + n + "-1-0-0-0" : "");
      const std::string in_args = " --chunks " + nall + " --srcs " + as + (bias[k] ? ",1:64 --classes " + n + ",1,0,0,0" : "");
      for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
        sk[k].push_back(stream.size());
        stream.emplace_back(g.tag(cout[k]) + in + "_p" + (nr ? "_n" : "") + (stats[k] ? "_b" : ""),
                            g.geo(cout[k]) + in_args + " --prologue 1" + (nr ? " --narrow 1" : "") +
                                (stats[k] ? " --stats 1" : ""));
      }
    } else if (S[k].kind == ChainStage::Conv) {
      // Input: one direct-rows source, or a source per buffer (blocks); a
      // bias is one more input chunk in the 1-tap class: a source of ones
      // (channel 0) times the bias, added inside the matmul.
      const auto& sr = src[k][0];
      const int64_t per = cin[k] / int64_t(sr.at.size());
      std::string in, in_args;
      const auto nall = std::to_string(cin[k] / 64 + (bias[k] ? 1 : 0));
      // 1x1: every chunk (the bias one too) in class 1, each with its prologue.
      const std::string k1_cls = "_t0-" + nall + "-0-0-0", k1_args = " --classes 0," + nall + ",0,0,0";
      if (sr.at.size() == 1 && !bias[k]) {
        in = "_c" + ch + "_i" + std::to_string(sr.rs) + (k1[k] ? k1_cls : "");
        in_args = " --chunks " + ch + " --in-cin " + std::to_string(sr.rs) + (k1[k] ? k1_args : "");
      } else if (k1[k]) {
        std::string ks, as;
        for (size_t j = 0; j < sr.at.size(); ++j) {
          ks += (j ? "-" : "") + std::to_string(per / 64) + "x" + std::to_string(sr.rs);
          as += (j ? "," : "") + std::to_string(per / 64) + ":" + std::to_string(sr.rs);
        }
        in = "_c" + nall + "_s" + ks + (bias[k] ? "-1x64" : "") + k1_cls;
        in_args = " --chunks " + nall + " --srcs " + as + (bias[k] ? ",1:64" : "") + k1_args;
      } else {
        std::string ks, as;
        for (size_t j = 0; j < sr.at.size(); ++j) {
          ks += (j ? "-" : "") + std::to_string(per / 64) + "x" + std::to_string(sr.rs);
          as += (j ? "," : "") + std::to_string(per / 64) + ":" + std::to_string(sr.rs);
        }
        const auto n = std::to_string(cin[k] / 64 + (bias[k] ? 1 : 0));
        in = "_c" + n + "_s" + ks + (bias[k] ? "-1x64_t" + ch + "-1-0-0-0" : "");
        in_args = " --chunks " + n + " --srcs " + as + (bias[k] ? ",1:64 --classes " + ch + ",1,0,0,0" : "");
      }
      for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
        sk[k].push_back(stream.size());
        stream.emplace_back(g.tag(cout[k]) + in + (k1[k] ? "_p2" : "_p") + (nr ? "_n" : "") + (stats[k] ? "_b" : ""),
                            g.geo(cout[k]) + in_args + (k1[k] ? " --prologue 2" : " --prologue 1") +
                                (nr ? " --narrow 1" : "") + (stats[k] ? " --stats 1" : ""));
      }
    } else if (S[k].kind == ChainStage::Bn && coef[k].stage >= 0) {
      const size_t u = size_t(coef[k].stage);
      const bool sum = S[u].kind == ChainStage::Add;
      // A sum's or 1x1 conv's chunk slots are 2 objects apart (a conv's 10).
      const bool slot2 = sum || k1[u];
      const auto cb = std::to_string(Grid::bw(cin[k]) / 64);
      for (int64_t i = 0; i < Grid::blocks(cin[k]); ++i)
        for (int64_t o = 0; o < (sum ? 1 : Grid::blocks(cout[u])); ++o) {
          // Geometry-free: the consumer's geometry is in the parameter object.
          coef_runs.push_back({k, i, sum ? i : o});
          coef_stream.push_back(stream.size());
          stream.emplace_back("g1_w18_c" + cb + "_k" + cb + (slot2 ? "s2" : ""),
                              "--groups 1 --wp 18 --chunks " + cb + " --coef " + cb + (slot2 ? " --coef-slot 2" : ""));
        }
    } else if (S[k].kind == ChainStage::Add) {
      for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
        sk[k].push_back(stream.size());
        const int64_t bw = Grid::bw(cin[k]);
        stream.emplace_back(g.sum_key(bw, src[k][0].rs, src[k][1].rs), g.sum_args(bw, src[k][0].rs, src[k][1].rs));
      }
    }
  }
  const char* why = nullptr;
  auto* prog = ready_program(rt, c.program, stream, &why);
  if (!prog) return skip(why);
  // Stride-2 convs without the split (split_of < 0): one phase run per input
  // tensor (conv3x3w --phase), on its own program before the submission
  // (stats, coef and phase overflow one program: design case A).
  StreamList pstream;
  std::vector<int> pidx(n_st, -1);
  for (size_t k = 0; k < n_st; ++k) {
    if (!s2[k] || split_of[k] >= 0) continue;
    // Several blocks: a run per block into rows of 4 cin channels (--out-rs,
    // block b at channel b * 128 of each phase).
    const auto& x = *tensor_arg(node(k), 0);
    const int64_t bw = Grid::bw(cin[k]);
    const auto n = std::to_string(bw / 64), ci = std::to_string(bw);
    const std::string o4 = Grid::blocks(cin[k]) > 1 ? std::to_string(4 * cin[k]) : "";
    const std::string key = "g" + std::to_string(x.size(0)) + "_w" + std::to_string(x.size(3) + 2) + "_c" + n + "_i" + ci +
                            (o4.empty() ? "" : "_o" + o4) + "_x" + std::to_string(x.size(2));
    for (size_t q = 0; q < pstream.size() && pidx[k] < 0; ++q)
      if (pstream[q].first == key) pidx[k] = int(q);
    if (pidx[k] < 0) {
      pidx[k] = int(pstream.size());
      pstream.emplace_back(key, "--groups " + std::to_string(x.size(0)) + " --wp " + std::to_string(x.size(3) + 2) +
                                    " --chunks " + n + " --in-cin " + ci + (o4.empty() ? "" : " --out-rs " + o4) +
                                    " --phase " + std::to_string(x.size(2)));
    }
  }
  // Pool runs (conv3x3w --pool): input rows of bw channels, one block.
  for (size_t k = 0; k < n_st; ++k) {
    if (!pool[k] || mx[k]) continue;
    const auto& x = *tensor_arg(node(k), 0);
    const int64_t bw = Grid::bw(cin[k]);
    const auto n = std::to_string(bw / 64), ci = std::to_string(bw);
    const std::string key = "g" + std::to_string(x.size(0)) + "_w" + std::to_string(x.size(3) + 2) + "_c" + n + "_i" + ci +
                            "_v" + std::to_string(x.size(2));
    for (size_t q = 0; q < pstream.size() && pidx[k] < 0; ++q)
      if (pstream[q].first == key) pidx[k] = int(q);
    if (pidx[k] < 0) {
      pidx[k] = int(pstream.size());
      pstream.emplace_back(key, "--groups " + std::to_string(x.size(0)) + " --wp " + std::to_string(x.size(3) + 2) +
                                    " --chunks " + n + " --in-cin " + ci + " --pool " + std::to_string(x.size(2)));
    }
  }
  ChainProgram* pprog = nullptr;
  if (!pstream.empty()) {
    pprog = ready_program(rt, "phase+pool", pstream, &why);
    if (!pprog) return skip(why);
  }
  auto scratch = acquire_npu_out(kScratchBytes);

  // The phase runs: input rows (with their prologue: the producer's
  // BatchNorm / activation) -> rows of 4 cin channels on this grid, all
  // positions written (pads 0), zeros after them.
  // Keyed by the input tensor: two stride-2 convs of one input (resnet's
  // downsample block) share its phase rows.
  std::vector<std::shared_ptr<Conv3x3wPacked>> phased(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (split_of[k] >= 0) {  // the split's rows (from padded half-grid row 0)
      const size_t j = size_t(split_of[k]);
      phased[k] = j == k ? acquire_npu_out(static_cast<size_t>(g.read_rows * 4 * cin[k] * 2)) : phased[j];
      continue;
    }
    if (!s2[k]) continue;
    const auto& x = *tensor_arg(node(k), 0);
    bool shared = false;
    for (size_t j = 0; j < k && !shared; ++j) {
      if (s2[j] && split_of[j] < 0 && phased[j] && tensor_arg(node(j), 0)->is_same(x)) {
        phased[k] = phased[j];
        shared = true;
      }
    }
    if (shared) continue;
    const Grid gin(x.size(0), x.size(2), x.size(3));
    const auto pp = phase_plan(x.size(0), x.size(2), gin.wp);
    auto o = outside_source(x, gin, cin[k], host, keep, pp.read_rows);
    if (!o || o->at.size() != size_t(Grid::blocks(cin[k]))) return skip("a stride-2 input the phase run cannot read");
    const int64_t c4 = 4 * cin[k];
    const size_t written = static_cast<size_t>(pp.units * 64 * c4 * 2);
    const size_t bytes = std::max(written, static_cast<size_t>(g.read_rows * c4 * 2));
    auto po = acquire_npu_out(bytes);
    if (bytes > written) {
      std::memset(static_cast<uint8_t*>(po->ptr) + written, 0, bytes - written);
      TORCH_CHECK(shim_bo_sync_to_device(po->sub(written, bytes - written)) == 0, "failed to sync phase rows: ",
                  shim_last_error());
    }
    // Per block b: its chunks' prologue objects (the segment's channels from
    // b * bw), C at channel b * bw of each phase; one submission for all.
    const int64_t bw = Grid::bw(cin[k]), nb = Grid::blocks(cin[k]);
    auto pb = acquire_packed(static_cast<size_t>(cin[k] / 64) * kObj);
    for (int64_t ch = 0; ch < cin[k] / 64; ++ch) {
      write_prologue_object(static_cast<uint8_t*>(pb->ptr) + static_cast<size_t>(ch) * kObj, o->seg ? &*o->seg : nullptr,
                            ch * R::kKStep, cin_r[k], gin.wp, gin.H, gin.m_total, 0);
    }
    TORCH_CHECK(shim_bo_sync_to_device(pb->bo) == 0, "failed to sync phase parameters: ", shim_last_error());
    std::vector<Targets> pt(static_cast<size_t>(nb));
    StreamList runs;
    for (int64_t b = 0; b < nb; ++b) {
      pt[size_t(b)][0] = {o->at[size_t(b)]};
      pt[size_t(b)][1] = {{pb->bo, static_cast<uint64_t>(b * (bw / 64)) * kObj}};
      pt[size_t(b)][2] = {{po->bo, static_cast<uint64_t>(b * bw * 2)}};
      runs.push_back(pstream[size_t(pidx[k])]);
    }
    submit(*pprog, runs, pt, po->bo, "npu_chain.phase");
    keep.push_back(pb);
    phased[k] = po;
  }
  for (size_t k = 0; k < n_st; ++k)
    if (s2[k]) src[k][0].at = {{phased[k]->bo, 0}};
  // The pool runs (not the max mode): input rows (with their prologue: the producer's
  // BatchNorm / activation, before the max) -> out[k], max and index.
  for (size_t k = 0; k < n_st; ++k) {
    if (!pool[k] || mx[k]) continue;
    const auto& x = *tensor_arg(node(k), 0);
    const Grid gin(x.size(0), x.size(2), x.size(3));
    auto o = outside_source(x, gin, cin[k], host, keep, pool_plan(gin.B, gin.H, gin.wp).read_rows);
    if (!o || o->at.size() != 1 || o->rs != Grid::bw(cin[k])) return skip("a pool input the pool run cannot read");
    auto pb = acquire_packed(static_cast<size_t>(cin[k] / 64) * kObj);
    for (int64_t ch = 0; ch < cin[k] / 64; ++ch) {
      write_prologue_object(static_cast<uint8_t*>(pb->ptr) + static_cast<size_t>(ch) * kObj, o->seg ? &*o->seg : nullptr,
                            ch * R::kKStep, cin_r[k], gin.wp, gin.H, gin.m_total, 0);
    }
    TORCH_CHECK(shim_bo_sync_to_device(pb->bo) == 0, "failed to sync pool parameters: ", shim_last_error());
    std::vector<Targets> pt(1);
    pt[0][0] = {o->at[0]};
    pt[0][1] = {{pb->bo, 0}};
    pt[0][2] = {{out[k]->bo, 0}};
    submit(*pprog, {pstream[size_t(pidx[k])]}, pt, out[k]->bo, "npu_chain.pool");
    keep.push_back(pb);
  }

  // The prologue object of chunk `chunk` of a c-channel source.
  auto object = [&](uint8_t* o, const Src& s, int64_t chunk, int64_t c) {
    if (s.coef || s.raw) std::memset(o, 0, kObj);  // the coef stage writes it; raw: enable 0, the core skips it
    else write_prologue_object(o, s.seg ? &*s.seg : nullptr, chunk * R::kKStep, c, g.wp, g.H, g.m_total, 0);
  };
  phase.emplace("npu_chain.fwd_weights");
  std::vector<uint8_t> wpk;
  auto sync = [](const std::shared_ptr<Conv3x3wPacked>& bb) {
    TORCH_CHECK(shim_bo_sync_to_device(bb->bo) == 0, "failed to sync conv chain parameters: ", shim_last_error());
  };
  for (size_t k = 0; k < n_st; ++k) {
    auto& n = node(k);
    const int64_t chunks = parts[k].empty() ? cin[k] / 64 : part_chunks[k];
    // Chunk ch's prologue object: of the input, or of its part.
    auto chunk_object = [&](uint8_t* o, int64_t ch) {
      for (const auto& pt : parts[k])
        if (ch < pt.ch0 + Grid::pad(pt.c) / 64) return object(o, pt.src, ch - pt.ch0, pt.c);
      object(o, src[k][0], ch, cin_r[k]);
    };
    if (tc[k]) {
      const auto& o = *tcr[k].x;
      const auto& weight = *conv_w(k);
      ensure_host_current(weight);
      const auto w = cpu_alias(weight).contiguous();
      const int64_t n = cin[k] / 64, nob = Grid::blocks(cout[k]), nb = bias[k] ? 1 : 0;
      const auto& taps = kStride2Taps[3];
      tcr[k].out_block = static_cast<size_t>(gup.conv_groups(cout[k]) * R::kGroupOutRows * Grid::bw(cout[k]) * 2);
      tcr[k].b.resize(size_t(nob));
      std::vector<uint8_t> bpk;
      if (bias[k]) {  // bias[o] at input channel 0, centre tap (object 4 of its 9)
        ensure_host_current(*bias[k]);
        const auto bv = cpu_alias(*bias[k]).contiguous();
        const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
        std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
        for (int64_t q = 0; q < cout_r[k]; ++q) wb[static_cast<size_t>(q * 64 * 9 + 4)] = bp[q];
        bpk.resize(size_t(nob) * 9 * kObj);
        for (int64_t ob = 0; ob < nob; ++ob)
          xdna_conv3x3w_pack_weights_bfp16(wb.data(), bpk.data() + size_t(ob) * 9 * kObj, int(cout_r[k]), 64, 1, int(ob));
      }
      for (int ph = 0; ph < 4; ++ph) {
        const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
        auto wt = at::zeros({cout_r[k], cin_r[k], 3, 3}, w.options());
        for (const auto& [cy, cx] : taps) wt.select(2, cy).select(2, cx).copy_(w.select(2, 3 - a - 2 * cy).select(2, 3 - bq - 2 * cx).t());
        std::vector<int> c0, tap;
        for (int64_t ch = 0; ch < n; ++ch)
          for (const auto& [cy, cx] : taps) {
            c0.push_back(int(ch * R::kKStep));
            tap.push_back(cy * 3 + cx);
          }
        const size_t nt = taps.size();
        for (int64_t ob = 0; ob < nob; ++ob) {
          std::vector<uint8_t> wpk(c0.size() * kObj);
          xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wt.const_data_ptr()), wpk.data(), int(cout_r[k]),
                                                int(cin_r[k]), int(c0.size()), c0.data(), tap.data(), int(ob));
          // B: [the bias chunk's tap,] per chunk its prologue object, its taps.
          auto bb = acquire_packed((size_t(nb) + size_t(n) * (nt + 1)) * kObj);
          auto* pb = static_cast<uint8_t*>(bb->ptr);
          if (nb) std::memcpy(pb, bpk.data() + (size_t(ob) * 9 + 4) * kObj, kObj);
          for (int64_t ch = 0; ch < n; ++ch) {
            auto* q = pb + (size_t(nb) + size_t(ch) * (nt + 1)) * kObj;
            write_prologue_object(q, o.seg ? &*o.seg : nullptr, ch * R::kKStep, cin_r[k], gup.wp, gup.H, gup.m_total, 0);
            std::memcpy(q + kObj, wpk.data() + size_t(ch) * nt * kObj, nt * kObj);
          }
          sync(bb);
          tcr[k].b[size_t(ob)][size_t(ph)] = std::move(bb);
        }
        // Rows from offset 0 (row r = input grid pixel r + wp + 1): only the merge reads them.
        tcr[k].out[size_t(ph)] = acquire_npu_out(tcr[k].out_block * size_t(nob));
      }
      continue;
    }
    if (S[k].kind == ChainStage::Conv) {
      const auto& weight = *conv_w(k);
      // Every block's taps from F (plain and stride-2 branches below): no
      // host weight.  A stride-2 3x3 reads F in tap class order, with a
      // prologue object per chunk after the split, a bias chunk (adam.py
      // --f-s2); the next optimizer step writes the layout noted here.
      const bool whole = parts[k].empty() && !k1[k] && !k4[k] && chunks == weight.size(1) / 64;
      const int64_t f_s2 = s2[k] ? 1 | (split_of[k] >= 0 ? 2 : 0) | (bias[k] ? 4 : 0) : 0;
      if (whole) adam_engine::note_fwd_layout(weight, f_s2);
      const bool w_on_npu = whole && npu_adam_current(weight, false, 10, f_s2);
      at::Tensor w;
      if (!w_on_npu) {
        ensure_host_current(weight);
        w = cpu_alias(weight).contiguous();
      }
      int64_t wcin = cin_r[k];
      if (!parts[k].empty()) {
        // Part p's channels at chunk ch0 * 64 (zero channels to the next chunk).
        auto wc = at::zeros({w.size(0), chunks * 64, w.size(2), w.size(3)}, w.options());
        int64_t c0 = 0;
        for (const auto& pt : parts[k]) {
          wc.narrow(1, pt.ch0 * 64, pt.c).copy_(w.narrow(1, c0, pt.c));
          c0 += pt.c;
        }
        w = wc;
        wcin = chunks * 64;
      }
      if (k1[k]) {  // as a 3x3 with only the centre tap
        auto w3 = at::zeros({w.size(0), w.size(1), 3, 3}, w.options());
        w3.select(3, 1).select(2, 1).copy_(w.select(3, 0).select(2, 0));
        w = w3;
      }
      const auto* wptr = w_on_npu ? nullptr : static_cast<const uint16_t*>(w.const_data_ptr());
      for (int64_t ob = 0; ob < Grid::blocks(cout[k]); ++ob) {
        if (k1[k]) {
          // B: per chunk [its prologue object (stride 1),] its centre tap; the
          // bias chunk's [identity prologue,] tap; the stats geometry object.
          const bool pro = !s2[k] || split_of[k] >= 0;
          std::vector<int> c0, tap;
          for (int64_t ch = 0; ch < chunks; ++ch) {
            c0.push_back(int(ch * R::kKStep));
            tap.push_back(4);
          }
          std::vector<uint8_t> taps(c0.size() * kObj);
          xdna_conv3x3w_pack_weights_plan_bfp16(wptr, taps.data(), int(cout_r[k]), int(cin_r[k]), int(c0.size()), c0.data(),
                                                tap.data(), int(ob));
          const size_t per = pro ? 2 : 1, nb = bias[k] ? 1 : 0;
          auto bb = acquire_packed(((size_t(chunks) + nb) * per + (stats[k] ? 1 : 0)) * kObj);
          auto* b = static_cast<uint8_t*>(bb->ptr);
          for (int64_t ch = 0; ch < chunks; ++ch) {
            if (pro) object(b + size_t(ch) * per * kObj, src[k][0], ch, cin_r[k]);
            std::memcpy(b + (size_t(ch) * per + per - 1) * kObj, taps.data() + size_t(ch) * kObj, kObj);
          }
          if (bias[k]) {
            ensure_host_current(*bias[k]);
            const auto bv = cpu_alias(*bias[k]).contiguous();
            const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
            std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
            for (int64_t o = 0; o < cout_r[k]; ++o) wb[static_cast<size_t>(o * 64 * 9 + 4)] = bp[o];
            std::vector<uint8_t> packed(9 * kObj);
            xdna_conv3x3w_pack_weights_bfp16(wb.data(), packed.data(), int(cout_r[k]), 64, 1, int(ob));
            auto* o = b + size_t(chunks) * per * kObj;
            if (pro) write_prologue_object(o, nullptr, 0, 64, g.wp, g.H, g.m_total, 0);
            std::memcpy(o + (per - 1) * kObj, packed.data() + 4 * kObj, kObj);
          }
          if (stats[k]) object(b + (size_t(chunks) + nb) * per * kObj, Src{}, 0, cin[k]);
          bbuf[k].push_back(bb);
          sync(bb);
          continue;
        }
        if (s2[k]) {
          // B: K in tap-class order (phase, its chunks, its taps; as the
          // per-op stride-2 conv packs it), then the stats geometry object.
          // A 4x4 packs from its phase weight wq (3x3 taps of 4 phase blocks
          // of cin channels: phase (a, b)'s tap (ty, tx) is kernel index
          // (2 ty - 1 + a, 2 tx - 1 + b), conv3x3w.TAPS4).  A bias chunk
          // after phase (0, 0)'s chunks: the bias at the centre tap, zero at
          // the class's other taps.
          const auto& taps = k4[k] ? kStride2Taps4 : kStride2Taps;
          at::Tensor wq;
          if (k4[k]) {
            wq = at::zeros({w.size(0), 4 * cin[k], 3, 3}, w.options());
            for (int ph = 0; ph < 4; ++ph) {
              const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
              for (const auto& [ty, tx] : taps[ph])
                wq.narrow(1, ph * cin[k], cin_r[k]).select(3, tx).select(2, ty).copy_(w.select(3, 2 * tx - 1 + bq).select(2, 2 * ty - 1 + a));
            }
          }
          std::vector<int> c0, tap;
          for (int ph = 0; ph < 4; ++ph) {
            const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
            for (int64_t ch = 0; ch < chunks; ++ch)
              for (const auto& [ty, tx] : taps[ph]) {
                c0.push_back(int(k4[k] ? ph * cin[k] + ch * R::kKStep : ch * R::kKStep));
                tap.push_back(k4[k] ? ty * 3 + tx : kStride2Kernel[a][ty] * 3 + kStride2Kernel[bq][tx]);
              }
          }
          std::vector<uint8_t> wk(w_on_npu ? 0 : c0.size() * kObj);
          if (!w_on_npu)
            xdna_conv3x3w_pack_weights_plan_bfp16(k4[k] ? static_cast<const uint16_t*>(wq.const_data_ptr()) : wptr, wk.data(),
                                                  int(cout_r[k]), int(k4[k] ? 4 * cin[k] : cin_r[k]), int(c0.size()),
                                                  c0.data(), tap.data(), int(ob));
          // With the split: each chunk's prologue object before its taps (the
          // bias chunk's an identity: it zeroes pads of the ones only).
          const bool pro = split_of[k] >= 0;
          const size_t nbias = bias[k] ? taps[0].size() : 0;
          const size_t b_bytes =
              (c0.size() + nbias + (stats[k] ? 1 : 0) + (pro ? size_t(4 * chunks) + (bias[k] ? 1 : 0) : 0)) * kObj;
          // F's taps in the same places (adam.py s2_fwd_slots): only the
          // other objects written.
          auto bb = w_on_npu ? npu_adam_b(weight, false, ob, b_bytes, 10, f_s2) : acquire_packed(b_bytes);
          TORCH_CHECK(bb, "conv chain: the optimizer engine's F does not fit the stride-2 stage");
          auto* b = static_cast<uint8_t*>(bb->ptr);
          size_t done = 0;  // objects of wk written
          auto put_phase = [&](int ph) {
            for (int64_t ch = 0; ch < chunks; ++ch) {
              if (pro) {
                object(b, src[k][0], ch, cin_r[k]);
                b += kObj;
              }
              const size_t nt = taps[size_t(ph)].size();
              if (!w_on_npu) std::memcpy(b, wk.data() + done * kObj, nt * kObj);
              b += nt * kObj;
              done += nt;
            }
          };
          put_phase(0);
          if (bias[k]) {
            ensure_host_current(*bias[k]);
            const auto bv = cpu_alias(*bias[k]).contiguous();
            const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
            std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
            for (int64_t o = 0; o < cout_r[k]; ++o) wb[static_cast<size_t>(o * 64 * 9 + 4)] = bp[o];
            std::vector<uint8_t> packed(9 * kObj);
            xdna_conv3x3w_pack_weights_bfp16(wb.data(), packed.data(), int(cout_r[k]), 64, 1, int(ob));
            if (pro) {
              write_prologue_object(b, nullptr, 0, 64, g.wp, g.H, g.m_total, 0);
              b += kObj;
            }
            for (size_t j = 0; j < nbias; ++j) {
              const bool centre = taps[0][j] == std::pair<int, int>{1, 1};
              std::memcpy(b, packed.data() + (centre ? 4 : 0) * kObj, kObj);
              b += kObj;
            }
          }
          for (int ph = 1; ph < 4; ++ph) put_phase(ph);
          if (stats[k]) object(b, Src{}, 0, cin[k]);
          bbuf[k].push_back(bb);
          sync(bb);
          continue;
        }
        // B: per chunk the prologue object, then its 9 taps (output block
        // ob's); the bias chunk's tap; with stats one more object whose
        // header gives the stats engine the geometry.
        const int64_t nb = bias[k] ? 1 : 0;
        const size_t b_bytes = static_cast<size_t>(10 * chunks + nb + (stats[k] ? 1 : 0)) * kObj;
        // Plan step 5: the optimizer engine's packed weights (F) when it
        // stepped this weight last; only the non-weight objects written.
        auto bb = parts[k].empty() && chunks == weight.size(1) / 64 ? npu_adam_b(weight, false, ob, b_bytes, 10) : nullptr;
        const bool taps_ready = bb != nullptr;
        TORCH_CHECK(taps_ready || !w_on_npu, "conv chain: the optimizer engine's F does not fit the stage");
        if (!bb) bb = acquire_packed(b_bytes);
        auto* b = static_cast<uint8_t*>(bb->ptr);
        if (!taps_ready) {
          wpk.resize(static_cast<size_t>(chunks) * 9 * kObj);
          xdna_conv3x3w_pack_weights_bfp16(wptr, wpk.data(), int(cout_r[k]), int(wcin), int(chunks), int(ob));
        }
        for (int64_t ch = 0; ch < chunks; ++ch) {
          chunk_object(b + static_cast<size_t>(ch * 10) * kObj, ch);
          if (!taps_ready)
            std::memcpy(b + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj,
                        9 * kObj);
        }
        if (bias[k]) {
          // Weights [cout][64][3][3]: bias[o] at input channel 0, centre tap.
          ensure_host_current(*bias[k]);
          const auto bv = cpu_alias(*bias[k]).contiguous();
          const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
          std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
          for (int64_t o = 0; o < cout_r[k]; ++o) wb[static_cast<size_t>(o * 64 * 9 + 4)] = bp[o];
          std::vector<uint8_t> packed(9 * kObj);
          xdna_conv3x3w_pack_weights_bfp16(wb.data(), packed.data(), int(cout_r[k]), 64, 1, int(ob));
          std::memcpy(b + static_cast<size_t>(10 * chunks) * kObj, packed.data() + 4 * kObj, kObj);
        }
        if (stats[k]) object(b + static_cast<size_t>(10 * chunks + nb) * kObj, Src{}, 0, cin[k]);
        bbuf[k].push_back(bb);
        sync(bb);
      }
    } else if (S[k].kind == ChainStage::Add) {
      // Per block: chunk c's object of source j at object 2 c + j.
      const int64_t cb = Grid::bw(cin[k]) / 64;
      for (int64_t ob = 0; ob < Grid::blocks(cin[k]); ++ob) {
        auto bb = acquire_packed(static_cast<size_t>(2 * cb) * kObj);
        auto* b = static_cast<uint8_t*>(bb->ptr);
        for (int64_t ch = 0; ch < cb; ++ch)
          for (size_t j = 0; j < 2; ++j) object(b + static_cast<size_t>(ch * 2 + j) * kObj, src[k][j], ob * cb + ch, cin_r[k]);
        bbuf[k].push_back(bb);
        sync(bb);
      }
    } else if (S[k].kind == ChainStage::Bn && coef[k].stage >= 0) {
      // Per block the coef parameter object (conv3x3w.py --coef): float gamma
      // at 0, beta at 1024, {1/count, eps} at 2048, backward = 0 at 2056, the
      // consumer's prologue header at 3072.
      const int64_t cbw = Grid::bw(cin[k]);
      std::array<at::Tensor, 2> f;
      for (int i : {1, 2}) {
        const auto& t = *tensor_arg(n, size_t(i));
        ensure_host_current(t);
        f[size_t(i - 1)] = cpu_alias(t).to(at::kFloat).contiguous();
      }
      for (int64_t ib = 0; ib < Grid::blocks(cin[k]); ++ib) {
        auto pp = acquire_packed(kObj);
        auto* p = static_cast<uint8_t*>(pp->ptr);
        std::memset(p, 0, kObj);
        for (size_t i = 0; i < 2; ++i)
          std::memcpy(p + (i == 0 ? 0 : 1024), f[i].const_data_ptr<float>() + ib * cbw,
                      static_cast<size_t>(std::clamp<int64_t>(cin_r[k] - ib * cbw, 0, cbw)) * sizeof(float));
        const float hdr_f[2] = {float(1.0 / double(g.B * g.H * g.W)), float(n.inputs[7].toDouble())};
        std::memcpy(p + 2048, hdr_f, sizeof hdr_f);
        std::vector<uint8_t> o(kObj);
        Src geo;
        if (coef[k].slope != 1.f) geo.seg = act_segment(coef[k].slope);
        object(o.data(), geo, 0, cin[k]);
        std::memcpy(p + 3072, o.data() + 3072, 32);
        param[k].push_back(pp);
        sync(pp);
        saved[k].push_back(acquire_npu_out(kObj));  // the backward parameter object it saves mean, invstd into
      }
    }
  }

  std::vector<Targets> targets(stream.size());
  for (size_t k = 0; k < n_st; ++k) {
    for (size_t ob = 0; ob < sk[k].size(); ++ob) {
      auto& t = targets[sk[k][ob]];
      if (S[k].kind == ChainStage::Conv && s2[k] && bias[k]) {
        // The stream key's sources: phase (0, 0)'s chunks, the ones, the rest.
        const auto& ph = src[k][0].at[0];
        t[0] = {ph, {ones_rows(g)->bo, 0}};
        if (!k1[k]) t[0].push_back({ph.bo, ph.off + static_cast<uint64_t>(cin[k] * 2)});
        t[1] = {{bbuf[k][ob]->bo, 0}};
        t[2] = {g.block(out[k], cout[k], int64_t(ob), true)};
        if (stats[k]) t[4] = {{stat[k][ob]->bo, 0}};
      } else if (S[k].kind == ChainStage::Conv) {
        t[0] = src[k][0].at;
        for (const auto& pt : parts[k]) t[0].insert(t[0].end(), pt.src.at.begin(), pt.src.at.end());
        if (bias[k]) t[0].push_back({ones_rows(g)->bo, 0});
        t[1] = {{bbuf[k][ob]->bo, 0}};
        t[2] = {g.block(out[k], cout[k], int64_t(ob), true)};
        if (stats[k]) t[4] = {{stat[k][ob]->bo, 0}};
      } else if (S[k].kind == ChainStage::Add) {
        t[0] = {src[k][0].at[ob], src[k][1].at[ob]};
        t[1] = {{bbuf[k][ob]->bo, 0}};
        t[2] = {g.block(out[k], cout[k], int64_t(ob), true)};
      }
    }
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (split_of[k] != int(k)) continue;
    // Input from conv output row 0; output from padded half-grid row 0
    // (the split writes row r = padded pixel r + wp + 1), block b at its
    // channels of each phase.
    const auto& o = *split_src[k];
    for (int64_t b = 0; b < Grid::blocks(cin[k]); ++b) {
      auto& t = targets[split_st[k] + size_t(b)];
      const auto& in = o.at[size_t(b)];
      t[0] = {{in.bo, in.off + static_cast<uint64_t>((gfull.wp + 1) * o.rs * 2)}};
      t[2] = {{phased[k]->bo, static_cast<uint64_t>(b * Grid::bw(cin[k]) * 2 + (g.wp + 1) * 4 * cin[k] * 2)}};
    }
  }
  // Max-mode pools.  B per chunk stream: per class chunk the input's
  // prologue object (pad -inf: a pad never wins the max), then per tap
  // {int32 first tap of the group, bf16[64] window index at byte 64}
  // (conv3x3w_kernel.cc max_window).  Stride 2: phase (a, b)'s half-grid tap
  // (ty, tx) is window (2 ty - 1 + a, 2 tx - 1 + b) of a 3x3 (kStride2Kernel),
  // (a, b) of a 2x2; stride 1: class 0's taps (dy, dx).
  for (size_t k = 0; k < n_st; ++k) {
    if (!(pool[k] && mx[k])) continue;
    const auto& in = psh[k].s == 2 ? *split_src[size_t(split_of[k])] : *mx_src[k];
    const XdnaLazySegment* seg = in.seg ? &*in.seg : nullptr;
    const int64_t K = psh[k].k, n = cin[k] / 64;
    std::vector<std::pair<int, int>> taps;  // (class chunk, window index) in stream order
    if (psh[k].s == 2) {
      for (int ph = 0; ph < 4; ++ph) {
        const int a = kStride2Phases[ph][0], b = kStride2Phases[ph][1];
        if (K == 2) taps.push_back({ph, 2 * a + b});
        else
          for (const auto& [ty, tx] : kStride2Taps[ph]) taps.push_back({ph, kStride2Kernel[a][ty] * 3 + kStride2Kernel[b][tx]});
      }
    } else {
      for (int t = 0; t < 9; ++t) taps.push_back({0, t});
    }
    const int nchunks = psh[k].s == 2 ? 4 : 1;
    const uint16_t neg_inf = 0xFF80;
    for (int64_t ch = 0; ch < n; ++ch) {
      auto bb = acquire_packed((size_t(nchunks) + taps.size()) * kObj);
      auto* b = static_cast<uint8_t*>(bb->ptr);
      std::memset(b, 0, bb->bytes);
      int cur = -1;
      for (size_t j = 0; j < taps.size(); ++j) {
        if (taps[j].first != cur) {  // the class chunk's prologue object
          cur = taps[j].first;
          write_prologue_object(b, seg, ch * R::kKStep, cin_r[k], g.wp, g.H, g.m_total, 0);
          const int32_t pad = neg_inf;
          std::memcpy(b + 3072 + 6 * sizeof(int32_t), &pad, sizeof pad);
          b += kObj;
        }
        const int32_t first = j == 0 ? 1 : 0;
        std::memcpy(b, &first, sizeof first);
        const uint16_t t = c10::BFloat16(float(taps[j].second)).x;
        for (int l = 0; l < 64; ++l) std::memcpy(b + 64 + 2 * l, &t, 2);
        b += kObj;
      }
      TORCH_CHECK(shim_bo_sync_to_device(bb->bo) == 0, "failed to sync pool parameters: ", shim_last_error());
      auto& t = targets[mx_st[k] + size_t(ch)];
      if (psh[k].s == 2) {
        for (int64_t ph = 0; ph < 4; ++ph)
          t[0].push_back({phased[k]->bo, static_cast<uint64_t>((ph * cin[k] + ch * 64) * 2)});
      } else {
        t[0] = {{in.at[0].bo, in.at[0].off + static_cast<uint64_t>(ch * 64 * 2)}};
      }
      t[1] = {{bb->bo, 0}};
      t[2] = {{out[k]->bo, static_cast<uint64_t>(((g.wp + 1) * 2 * cin[k] + ch * 64) * 2)}};
      keep.push_back(bb);
    }
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (!tc[k]) continue;
    const auto& o = *tcr[k].x;
    for (int64_t ob = 0; ob < Grid::blocks(cout[k]); ++ob) {
      const size_t s0 = tcr[k].s0 + size_t(ob) * 5, at = size_t(ob) * tcr[k].out_block;
      for (size_t ph = 0; ph < 4; ++ph) {
        auto& t = targets[s0 + ph];
        t[0] = {o.at[0]};
        if (bias[k]) t[0].insert(t[0].begin(), Target{ones_rows(gup)->bo, 0});
        t[1] = {{tcr[k].b[size_t(ob)][ph]->bo, 0}};
        t[2] = {{tcr[k].out[ph]->bo, at}};
        targets[s0 + 4][0].push_back({tcr[k].out[ph]->bo, at});
      }
      targets[s0 + 4][2] = {g.block(out[k], cout[k], ob, true)};
    }
  }
  for (const auto& m : merge_runs) {
    // Phase (a, b)'s region: where the merge reads pixel (y, x) of the
    // half-grid rows from a (W/2 + 2) + b (conv3x3w --merge).
    auto& t = targets[m.stream];
    const auto& h = m.part->half[m.b];
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        t[0].push_back({h.bo, h.off + static_cast<uint64_t>(((1 - a) * ghalf.wp + 1 - b) * m.part->src.rs * 2)});
    t[2] = {g.block(m.part->merged, m.part->cm, int64_t(m.b), true)};
  }
  for (size_t q = 0; q < coef_runs.size(); ++q) {
    const auto& run = coef_runs[q];
    const size_t k = run.bn, u = size_t(coef[k].stage);
    auto& t = targets[coef_stream[q]];
    // Chunk c of this block at the consumer's chunk ib * (bw / 64) + c.
    const uint64_t first = static_cast<uint64_t>(run.blk * (Grid::bw(cin[k]) / 64));
    const Target dest = S[u].kind == ChainStage::Conv ? Target{bbuf[u][size_t(run.cblk)]->bo, first * (k1[u] ? 2 : 10) * kObj}
                                                       : Target{bbuf[u][size_t(run.cblk)]->bo,
                                                                static_cast<uint64_t>(coef[k].slot) * kObj};
    t[0] = {{stat[size_t(S[k].src)][size_t(run.blk)]->bo, 0}};
    t[1] = {{param[k][size_t(run.blk)]->bo, 0}};
    // Region 1: the dX epilogue's copy of the object (unused: the backward
    // chain writes its own).
    t[2] = {dest, {scratch->bo, 0}};
    t[3] = {{scratch->bo, 0}};
    t[4] = {run.cblk == (S[u].kind == ChainStage::Conv ? 0 : run.blk) ? Target{saved[k][size_t(run.blk)]->bo, 0}
                                                                     : Target{scratch->bo, 0}};
  }
  phase.reset();
  submit(*prog, stream, targets, scratch->bo, "npu_chain.fwd");

  phase.emplace("npu_chain.fwd_results");
  for (size_t k = 0; k < n_st; ++k) {
    if (!out[k]) continue;
    if (pool[k]) {
      // The max as rows of 2 c (the per-op path reads them through the
      // host: row stride != its width); the indices as a pending host write
      // converting the index rows (torch's flat input index), and the rows
      // attached for the backward's select.
      const int64_t c = cout[k], cr = cout_r[k];
      auto y = g.rows_tensor(out[k], cr, 2 * c);
      const auto& x = *tensor_arg(node(k), 0);
      auto gi = empty_memory_format({c10::SymInt(g.B), c10::SymInt(cr), c10::SymInt(g.H), c10::SymInt(g.W)}, at::kLong,
                                    at::Layout::Strided, c10::Device(kXdnaType, 0), false, at::MemoryFormat::Contiguous);
      auto dst = cpu_alias_unchecked(gi);
      const auto buf = out[k];
      const int64_t B = g.B, H = g.H, W = g.W, wph = g.wp, W2 = x.size(3);
      const int64_t K = psh[k].k, ps = psh[k].s, pp = psh[k].p;
      auto job = std::make_shared<DeferredHostJob>([dst, buf, B, H, W, wph, W2, c, cr, K, ps, pp]() mutable {
        TORCH_CHECK(shim_bo_sync_from_device(buf->bo) == 0, "failed to sync pool index rows: ", shim_last_error());
        const auto* rows = static_cast<const uint16_t*>(buf->ptr);
        auto* o = dst.data_ptr<int64_t>();
        for (int64_t b = 0; b < B; ++b)
          for (int64_t yy = 0; yy < H; ++yy)
            for (int64_t xx = 0; xx < W; ++xx) {
              const uint16_t* r = rows + ((b * (H + 2) + yy + 1) * wph + xx + 1) * 2 * c + c;
              for (int64_t ch = 0; ch < cr; ++ch) {
                // The window index ky K + kx (the 2x2 pool run's phase 2 a + b is one).
                const int t = int(float(c10::BFloat16(r[ch], c10::BFloat16::from_bits())));
                o[((b * cr + ch) * H + yy) * W + xx] = (ps * yy - pp + t / K) * W2 + ps * xx - pp + t % K;
              }
            }
      });
      set_pending_host_write(gi, job);
      auto index = std::make_shared<XdnaPoolIndex>();
      index->rows = out[k];
      index->rs = 2 * c;
      index->c0 = c;
      attach_pool_index(gi, std::move(index));
      std::vector<at::Tensor> res;
      res.push_back(std::move(y));
      res.push_back(std::move(gi));
      finish_node(node(k), std::move(res));
      continue;
    }
    auto r = g.rows_tensor(out[k], cout_r[k]);
    std::shared_ptr<XdnaChannelStats> st;
    if (!stat[k].empty()) {
      st = std::make_shared<XdnaChannelStats>();
      const int64_t cbw = Grid::bw(cout[k]);
      for (size_t ob = 0; ob < stat[k].size(); ++ob) {
        std::vector<double> a, b2;
        read_sums(*stat[k][ob], cbw, a, b2);
        st->sum.insert(st->sum.end(), a.begin(), a.end());
        st->sumsq.insert(st->sumsq.end(), b2.begin(), b2.end());
      }
      st->sum.resize(size_t(cout_r[k]));
      st->sumsq.resize(size_t(cout_r[k]));
      st->count = double(g.B * g.H * g.W);
      // The coef stage's mean[64], invstd[64] of chunk c at 1024 + 512 c of
      // the parameter object it saved (per block).
      for (size_t bn = 0; bn < n_st; ++bn) {
        if (S[bn].kind != ChainStage::Bn || size_t(S[bn].src) != k || saved[bn].empty()) continue;
        st->coef_mean.resize(size_t(cout[k]));
        st->coef_invstd.resize(size_t(cout[k]));
        for (size_t ib = 0; ib < saved[bn].size(); ++ib) {
          TORCH_CHECK(shim_bo_sync_from_device(saved[bn][ib]->bo) == 0, "failed to sync conv chain stats: ",
                      shim_last_error());
          const auto* sp = static_cast<const uint8_t*>(saved[bn][ib]->ptr);
          for (int64_t ch = 0; ch < cbw / 64; ++ch) {
            const size_t at = static_cast<size_t>(int64_t(ib) * cbw + ch * 64);
            std::memcpy(st->coef_mean.data() + at, sp + 1024 + 512 * ch, 64 * sizeof(float));
            std::memcpy(st->coef_invstd.data() + at, sp + 1024 + 512 * ch + 256, 64 * sizeof(float));
          }
        }
        st->coef_mean.resize(size_t(cout_r[k]));
        st->coef_invstd.resize(size_t(cout_r[k]));
      }
    }
    if (!node(k).out_meta.empty() && node(k).out_meta[0].alias_arg == 0) {
      // In place (add_): self becomes the rows, as the eager rows add does.
      auto* allocation = allocation_from_tensor(*tensor_arg(node(k), 0));
      {
        std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
        allocation->virtual_value = virtual_value_of(r);
      }
      ++allocation->write_epoch;
      finish_node(node(k), {});
      continue;
    }
    if (st) attach_channel_stats(r, std::move(st));
    std::vector<at::Tensor> res;
    res.push_back(std::move(r));  // not an initializer list: it would copy (adopt_result moves only sole refs)
    finish_node(node(k), std::move(res));
  }
  g_chain_runs.fetch_add(1, std::memory_order_relaxed);
  g_chain_stages.fetch_add(n_st, std::memory_order_relaxed);
  return true;
}

// ---------------------------------------------------------------------------
// Plan step 4 (c4): backward chains.  Each LeakyReLU backward of a chain
// runs as the epilogue of one NPU stage (mask from the activation's input,
// sums for the BatchNorm backward that reads its result, the dot phase when
// that BatchNorm's input is another tensor):
//   FromDx:      its gradient is a conv backward's dX of a chain BatchNorm
//                backward's dz: the stage is that dX;
//   FromSkip:    an add of such a dX and a chain activation backward's
//                result (a residual skip): the dX with the skip added by an
//                identity centre tap;
//   FromOutside: any other gradient (the loss): an identity conv.
//   FromDx2:     its gradient is a stride-2 conv backward's dX, its dY from
//                outside (dY's grid is half this one): 4 phase convs on dY's
//                grid (tap classes 1-4, the identity prologue zeroes dY's
//                padding rows), the merge (conv3x3w --merge, DMA depth to
//                space), then the identity conv with the epilogue (its own
//                identity prologue: the merge leaves the padding rows as the
//                pooled buffer held them).
//   FromPool:    its gradient is a 2x2 max pool backward's (plus, through
//                an add, an outside gradient), dY from outside: as FromDx2,
//                but each phase conv is an identity conv of dY whose
//                epilogue (eq mode, conv3x3w_kernel.cc) keeps it where the
//                forward pool's index rows hold that phase; the outside
//                gradient is a second identity source of the last conv.
//   FromUp:      its gradient is a nearest 2x upsample's backward of a conv
//                backward's dX on the full grid (each maybe read as a
//                channel slice: a cat's backward), dY from outside: that dX
//                block (identity prologue on dY), the split (conv3x3w
//                --split, its 4 phases as half-grid rows of 4 c), then the
//                identity conv summing them ([I I I I], class 1, identity
//                prologue: the split leaves the padding rows) with the
//                epilogue.  Of a Dx stage's dX (dx_rows): the split of
//                those rows (the conv's result) only.
//   FromSlice:   its gradient is a channel slice of a Dx stage's dX: an
//                identity conv of that block (identity prologue: the dX
//                rows hold border outputs) with the epilogue.
// A Dx stage: a conv backward's whole dX (dense dY chunks, no epilogue) as
// the node's result rows when the dX is read as channel slices (a cat's
// backward); the node then runs per op for its dW only.  An Up stage: an
// upsample backward read as channel slices, its whole result as rows (per
// 128-channel block: [the conv's dX block,] the split, the identity sum).
// A skip add of such a dX and a chain result that no activation backward
// reads (the input block's, its sum goes to the stem's dW): the dX with the
// identity tap and no epilogue (Sum stage, the add node's result).
// Each BatchNorm backward of such a result: coef bwd + sum stage.  The conv
// backward nodes still run per op for their dW; their dX and the skip adds'
// sums, which nothing in the chain reads, become lazy results computed only
// if something else reads them (run_lazy_result).
// TODO: ReLU (threshold_backward reads the activation's result).
struct BackwardStage {
  // Dx, Up: step_plan::Kind::Dx / Up (node: the conv / upsample backward;
  // conv: that conv backward).
  enum Kind { Epi, Bn, Sum, Dx, Up } kind = Epi;
  // FromEpi (step_plan::Grad::FromEpi): node is its BatchNorm backward, skip
  // the Epi stage whose gradient it sums against that BatchNorm's input.
  enum Grad { FromDx, FromSkip, FromOutside, FromDx2, FromEpi, FromPool, FromUp, FromSlice, FromDxT } grad = FromOutside;
  size_t node = 0;           // the activation / BatchNorm backward node, the Sum's add node
  size_t conv = 0;           // FromDx, FromSkip, FromDx2: the conv backward node; FromPool: the pool backward
  int padd = -1;             // FromPool, FromDx2, FromOutside: the add of its gradient and an outside one
  int conv2 = -1;            // FromDx2: the 1x1 stride-2 conv backward added to it (add: that add)
  int up = -1;               // FromUp: the upsample backward
  int64_t c0 = 0;            // FromDx, FromUp, FromSlice: the first dX channel its gradient reads (step_plan::Stage::c0)
  bool dx_rows = false;      // FromUp, Up: its dX a Dx stage's rows (the conv's result)
  size_t add = 0;            // FromSkip: the add node
  int dz = -1, skip = -1;    // Epi, Sum: the Bn stage of the conv's dY, the skip's Epi stage
  int src = -1;              // Bn: the Epi stage of its gradient
  int consumer = -1;         // Epi: the Bn stage reading its result
};
struct BackwardChain {
  std::vector<BackwardStage> stages;
  std::string program;
};

// Runs backward chain c as one submission on the backward program, and gives
// its activation backward nodes (NPU rows with the epilogue's channel sums)
// and BatchNorm backward nodes (dz rows, dgamma, dbeta) their results.  The
// BatchNorm backward reads mean and invstd as the forward saved them.
// PoolDx: a max pool backward (its result has its input's shape); Op: any
// node of one result (the shape it recorded); DwOnly: a conv backward whose
// dX a Dx stage gave (its dW / dB still to run).
enum class LazyResult { ConvDx, Add, PoolDx, Op, DwOnly };
bool run_backward_chain(const BackwardChain& c, const std::vector<std::shared_ptr<DeferredNode>>& order,
                        std::unordered_map<size_t, LazyResult>& lazy) {
  using namespace chain_match;
  using namespace chain_exec;
  auto* rt = conv3x3w_runtime_slot().get();
  if (!rt || g_npu_mode.load(std::memory_order_relaxed) == 0 || !conv_epilogue_enabled() ||
      !lazy_pointwise_enabled()) {
    return false;
  }
  auto skip = [&](const char* why) {
    if (lazy_debug()) std::fprintf(stderr, "lazy backward chain of %zu stages not run: %s\n", c.stages.size(), why);
    return false;
  };
  ScopedMappedCpu prep_phase("npu_chain.bwd_prepare");  // includes the submission
  const auto& S = c.stages;
  const size_t n_st = S.size();
  auto node = [&](size_t k) -> DeferredNode& { return *order[S[k].node]; };
  // A stage's tensor on this grid: its node's input 1 (an act backward's /
  // BatchNorm backward's x, a conv backward's input), an Up stage's result.
  auto dims = [&](size_t k) -> std::vector<int64_t> {
    if (S[k].kind == BackwardStage::Up) return node(k).out_meta[0].sizes;
    const auto* t = tensor_arg(node(k), 1);
    return t ? t->sizes().vec() : std::vector<int64_t>{};
  };
  const auto x0 = dims(0);
  // Per stage the channels it writes (its tensors') and a dX stage's dY
  // channels (the conv backward's grad_output).
  // cw / cdy: the padded widths the streams and buffers use (Grid::pad);
  // cw_r / cdy_r: the tensors' channels (weights, parameters, results).
  // cdx_r: a dX stage's dX channels (the conv input's; more than cw_r when
  // its gradient is a channel slice, from channel c0).
  std::vector<int64_t> cw(n_st), cdy(n_st, 0), cw_r(n_st), cdy_r(n_st, 0), cdx_r(n_st, 0);
  if (x0.size() != 4) return skip("not one grid");
  for (size_t k = 0; k < n_st; ++k) {
    const auto t = dims(k);
    if (t.size() != 4 || t[0] != x0[0] || t[2] != x0[2] || t[3] != x0[3]) return skip("not one grid");
    cw_r[k] = t[1];
    cw[k] = Grid::pad(cw_r[k]);
    // dx_rows: the conv node may have run already (its dW; inputs cleared).
    const bool dx = !S[k].dx_rows &&
                    (S[k].kind == BackwardStage::Sum || S[k].kind == BackwardStage::Dx || S[k].kind == BackwardStage::Up ||
                     (S[k].kind == BackwardStage::Epi && S[k].grad != BackwardStage::FromOutside &&
                      S[k].grad != BackwardStage::FromEpi && S[k].grad != BackwardStage::FromSlice));
    if (dx) cdy_r[k] = tensor_arg(*order[S[k].conv], 0)->size(1);
    if (dx) cdx_r[k] = tensor_arg(*order[S[k].conv], 1)->size(1);
    cdy[k] = cdy_r[k] ? Grid::pad(cdy_r[k]) : 0;
  }
  const Grid g(x0[0], x0[2], x0[3]);
  if (g.groups > R::kMaxGroups) return skip("grid too large");

  // Each Epi stage's mask (the activation input's rows and BatchNorm affine)
  // and the rows its dot phase reads (its consumer's input, if another).
  HostInputs host;
  std::vector<std::shared_ptr<XdnaConvRows>> mask(n_st), dot(n_st);
  std::vector<XdnaLazySegment> epi(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi) continue;
    // LeakyReLU's backward reads the activation's input, ReLU's its result
    // (threshold_backward): its record ends with the ReLU, and result > 0
    // exactly where input > 0, so the mask is the same.
    const bool relu = node(k).op.schema().name() == "aten::threshold_backward";
    const auto& xt = *tensor_arg(node(k), 1);
    const auto m = rows_operand(xt, false);
    const XdnaAct want = relu ? XdnaAct::Relu : XdnaAct::None;
    // Rows of another layout without a pending pointwise (the per-op path's
    // strips, W > 64): through host rows.  TODO: one host pack, gone once
    // their producer is a chain stage.
    const bool other = m && !m->seg && !relu && !g.npu_rows(*m->rows, cw[k]);
    if (other) ensure_host_current(xt);
    if (m && !other) {
      if (!g.npu_rows(*m->rows, cw[k]) || (relu && !m->seg) || (m->seg && (m->seg->up != 1 || m->seg->act != want))) {
        return skip("an activation input not in NPU rows");
      }
      mask[k] = m->rows;
    } else if (other || (!virtual_value_of(xt) && xt.is_contiguous())) {
      // Written out already (a host reader, e.g. the loss read the net's
      // output): its sign is the mask, read from host rows of it.
      mask[k] = host_rows(xt, g.wp, g.m_total, R::ceil_div(g.read_rows, R::kGroupOutRows), Grid::pad(xt.size(1)));
      flush_for_npu_read(*mask[k]->npu, "conv chain mask");
      host.keep.push_back(mask[k]);
    } else {
      return skip("an activation input in another lazy form");
    }
    epi[k] = m && m->seg && !other ? *m->seg : XdnaLazySegment();
    epi[k].act = relu ? XdnaAct::Relu : XdnaAct::Leaky;
    // FromEpi: no activation (slope 1), the mask input is the BatchNorm's z.
    epi[k].slope = S[k].grad == BackwardStage::FromEpi ? 1.f : relu ? 0.f : float(node(k).inputs[2].toScalar().toDouble());
    if (S[k].consumer >= 0) {
      auto z = rows_of(*tensor_arg(node(size_t(S[k].consumer)), 1));
      if (!z || !g.npu_rows(*z, cw[k])) return skip("a BatchNorm input not in NPU rows");
      if (z->base != mask[k]->base) dot[k] = z;
    }
  }

  // C > 128: per 128-channel block (Grid::blocks).  A dX stage runs one
  // stream per output block (all dY chunks, that block's identity chunks,
  // mask, dot and sums); a BatchNorm backward one coef bwd + sum per block.
  // Block b of c-channel rows r: 128-channel block rows, or c-wide rows (host
  // rows) at channel offset 128 b; with their row stride.
  struct Rows {
    Target at{nullptr, 0};
    int64_t rs = 0;
  };
  auto rows_block = [&](const XdnaConvRows& r, int64_t c, int64_t b) -> std::optional<Rows> {
    const bool wide = r.row_stride >= c;
    auto t = g.npu_rows(r, c, 0, wide ? 0 : b);
    if (!t) return std::nullopt;
    if (wide) t->off += static_cast<uint64_t>(b) * 128 * 2;
    return Rows{*t, wide ? r.row_stride : 128};
  };
  // A stage's output block b.
  auto out_block = [&](const std::vector<std::shared_ptr<Conv3x3wPacked>>& out, size_t l, int64_t b) {
    return Rows{g.block(out[l], cw[l], b), Grid::bw(cw[l])};
  };
  for (size_t k = 0; k < n_st; ++k) {
  }

  // An outside gradient's rows: NPU rows of this grid (a channel slice of
  // them too: a cat's backward), else host rows of it.
  // TODO: one host pack per tensor (plain, a lazy pointwise, rows of another
  // layout: the per-op path's strips, W > 64); gone once its producer is a
  // chain stage.
  auto grad_rows = [&](const at::Tensor& t, int64_t c) {
    auto op = rows_operand(t);
    std::shared_ptr<XdnaConvRows> r;
    if (op && !op->seg && g.npu_rows(*op->rows, c)) {
      r = op->rows;
    } else {
      const at::Tensor src = t.contiguous();
      ensure_host_current(src);
      r = host_rows(src, g.wp, g.m_total, R::ceil_div(g.read_rows, R::kGroupOutRows), Grid::pad(t.size(1)));
      flush_for_npu_read(*r->npu, "conv chain input");
    }
    host.keep.push_back(r);
    return r;
  };
  // Its row stride as a stage reads it (rows_block).
  auto rows_rs = [](const XdnaConvRows& r, int64_t c) { return r.row_stride >= c ? r.row_stride : int64_t(128); };
  // An add's operand that node `own` does not write (its marker), or null.
  auto other_operand = [&](const DeferredNode& an, const DeferredNode* own) -> const at::Tensor* {
    const at::Tensor* ot = nullptr;
    for (size_t u : {0, 1}) {
      const auto* tu = tensor_arg(an, u);
      auto* m = tu ? marker_of(tu->storage().unsafeGetStorageImpl()) : nullptr;
      if (tu && !(own && m && m->node.get() == own)) ot = tu;
    }
    return ot;
  };
  // Outside gradients (FromOutside of an add: its first operand, the second
  // one is the extra source below).
  std::vector<std::shared_ptr<XdnaConvRows>> outside_rows(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromOutside) continue;
    const auto* gt = S[k].padd >= 0 ? tensor_arg(*order[size_t(S[k].padd)], 0) : tensor_arg(node(k), 0);
    if (!gt) return skip("an outside gradient the stages cannot read");
    outside_rows[k] = grad_rows(*gt, cw[k]);
  }

  // Per (stage, block) its streams' first index; a Bn block has two (coef
  // bwd, sum).
  StreamList stream;
  std::vector<std::vector<size_t>> sk(n_st);
  // A dX stage's input chunks: a = dY chunks (dense, its weights, from the
  // dz stage's blocks), the block's c-channel skip / outside gradient chunks
  // (1-tap identity class).  A dY from a Sum stage (a dX stream itself) holds
  // the border outputs in its padding rows, where the taps must read zeros:
  // an identity prologue zeroes them (a BatchNorm backward's sum stream
  // zeroes its own).
  // A stage whose conv reads the dz stage's blocks as dense dY chunks.
  auto dense_of = [&](size_t k) {
    return S[k].kind == BackwardStage::Sum || S[k].kind == BackwardStage::Dx ||
           (S[k].kind == BackwardStage::Epi && (S[k].grad == BackwardStage::FromDx || S[k].grad == BackwardStage::FromSkip));
  };
  std::vector<bool> pro(n_st, false);
  for (size_t k = 0; k < n_st; ++k)
    pro[k] = ((S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromDx) || S[k].kind == BackwardStage::Dx) &&
             S[size_t(S[k].dz)].kind == BackwardStage::Sum;
  std::vector<std::shared_ptr<Conv3x3wPacked>> out(n_st);
  for (size_t k = 0; k < n_st; ++k)
    out[k] = S[k].kind == BackwardStage::Bn ? g.out(g.gs * kSumGroupRows, cw[k])
                                            : g.out(g.conv_groups(cw[k]) * R::kGroupOutRows, cw[k]);
  // Block ob of stage k's identity chunks' source (FromSkip, Sum: the skip
  // stage's output; FromOutside: the outside gradient; FromDx2: the merge's).
  std::vector<std::shared_ptr<Conv3x3wPacked>> merged(n_st), up_rows(n_st);  // up_rows: FromUp's split output
  std::vector<std::shared_ptr<Conv3x3wPacked>> dxt_rows(n_st);  // FromDxT: the split's rows (below)
  auto idn_src = [&](size_t k, int64_t ob) -> std::optional<Rows> {
    if (S[k].kind == BackwardStage::Dx) return std::nullopt;
    if (S[k].grad == BackwardStage::FromSlice) return out_block(out, size_t(S[k].dz), S[k].c0 / 128 + ob);
    if (S[k].kind == BackwardStage::Sum || S[k].grad == BackwardStage::FromSkip || S[k].grad == BackwardStage::FromEpi) {
      return out_block(out, size_t(S[k].skip), ob);
    }
    if (S[k].grad == BackwardStage::FromOutside) return rows_block(*outside_rows[k], cw[k], ob);
    if (S[k].grad == BackwardStage::FromDx2 || S[k].grad == BackwardStage::FromPool) {
      return Rows{{g.block(merged[k], cw[k], ob)}, Grid::bw(cw[k])};
    }
    if (S[k].grad == BackwardStage::FromUp) return Rows{{up_rows[k]->bo, 0}, 4 * Grid::bw(cw[k])};
    if (S[k].grad == BackwardStage::FromDxT) return Rows{{dxt_rows[k]->bo, 0}, 4 * Grid::bw(cdy[k])};
    return std::nullopt;
  };
  // Epi stage k block ob's mask / dot rows.
  std::vector<std::vector<Rows>> mrows(n_st), drows(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi) continue;
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
      auto m = rows_block(*mask[k], cw[k], ob);
      if (!m) return skip("an activation input not in NPU rows");
      mrows[k].push_back(*m);
      if (dot[k]) {
        auto d = rows_block(*dot[k], cw[k], ob);
        if (!d) return skip("a BatchNorm input not in NPU rows");
        drows[k].push_back(*d);
      }
    }
  }
  // FromDx2: dY's grid and the first of its 5 streams (4 phases, the merge);
  // dY (and the 1x1 shortcut's dY2) as sources (one buffer or blocks), with
  // their lazy BatchNorm / activation, if any, in the phase convs' prologue.
  const Grid gh(g.B, g.H / 2, g.W / 2);
  std::vector<size_t> pre_stream(n_st);
  // FromDx2 of a 4x4 conv (its phases all of class 4).
  auto dx_k4 = [&](size_t k) {
    return S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromDx2 &&
           tensor_arg(*order[S[k].conv], 2)->size(2) == 4;
  };
  // b[ph][ob]: phase ph's weights for dX block ob; out[ph]: its output rows,
  // block ob at ob * out_block bytes.
  struct PhaseDx {
    OutsideSource dy, dy2;
    std::array<std::vector<std::shared_ptr<Conv3x3wPacked>>, 4> b;
    std::array<std::shared_ptr<Conv3x3wPacked>, 4> out;
    size_t out_block = 0;
  };
  std::vector<PhaseDx> pdx(n_st);
  // FromUp: dY on the full grid, the dX block's B and rows (full grid,
  // width xbw), the split's rows (this grid, 4 cw channels).
  const Grid gf(g.B, 2 * g.H, 2 * g.W);
  std::vector<OutsideSource> up_dy(n_st);
  std::vector<int64_t> xbw(n_st, 0);
  std::vector<std::shared_ptr<Conv3x3wPacked>> up_dxb(n_st), up_dx(n_st);
  // dx_rows: the split's input (conv output rows of the Dx stage's dX, from
  // channel c0) and their row stride.
  std::vector<Target> up_x(n_st, Target{nullptr, 0});
  std::vector<int64_t> up_xrs(n_st, 0);
  // Up stages: per block b the split's input (up_xb[k][b]); without a Dx
  // stage the dX conv's B and rows of that block.
  std::vector<std::vector<Target>> up_xb(n_st);
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> upb_dxb(n_st), upb_dx(n_st), upb_rows(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    const bool from_up = S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromUp;
    if (!from_up && S[k].kind != BackwardStage::Up) continue;
    if (g.B * g.H * g.W * Grid::bw(cw[k]) % 256) return skip("an upsample's phase size");  // conv3x3w MERGE_OBJ
    if (gf.groups > R::kMaxGroups) return skip("grid too large");
    if (S[k].dx_rows) {
      // The upsample backward's input: the Dx stage's rows (from channel c0).
      const auto& u = *tensor_arg(*order[from_up ? size_t(S[k].up) : S[k].node], 0);
      auto op = rows_operand(u);
      if (!op || op->seg || !op->rows->npu || op->rows->strips != 1 || op->rows->wp != gf.wp || op->rows->rows != gf.m_total ||
          (op->rows->row_stride < cw[k] && op->rows->row_stride != 128) || op->rows->row_stride > 128) {
        return skip("an upsample's dX not in NPU rows");
      }
      const auto& r = *op->rows;
      flush_for_npu_read(*r.npu, "conv chain input");
      host.keep.push_back(op->rows);
      up_xrs[k] = r.row_stride;
      const uint64_t base = static_cast<uint64_t>((r.base - static_cast<const uint16_t*>(r.npu->ptr)) * 2);
      up_x[k] = {r.npu->bo, base};
      for (int64_t b = 0; b < Grid::blocks(cw[k]); ++b)
        up_xb[k].push_back({r.npu->bo, base + static_cast<uint64_t>(b * (r.row_stride >= cw[k] ? 128 : r.block_stride)) * 2});
      continue;
    }
    const auto& t = *tensor_arg(*order[S[k].conv], 0);
    auto o = outside_source(t, gf, cdy[k], host, host.keep);
    if (!o) return skip("an upsample's dY the dX conv cannot read");
    up_dy[k] = std::move(*o);
    xbw[k] = Grid::bw(Grid::pad(cdx_r[k]));
    up_xrs[k] = xbw[k];
  }
  // FromDxT: dY's rows on its (2x) grid, read by the split from conv output
  // row 0 (row r = padded pixel r + wp + 1); the split's output, rows of 4
  // cy channels from padded half-grid row 0 (the _f4 conv's direct input).
  std::vector<Target> dxt_x(n_st, Target{nullptr, 0});
  std::vector<int64_t> dxt_rs(n_st, 0);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromDxT) continue;
    if (gf.groups > R::kMaxGroups) return skip("grid too large");
    const auto& t = *tensor_arg(*order[S[k].conv], 0);
    const int64_t cyb = Grid::bw(cdy[k]);
    auto op = rows_operand(t);
    std::shared_ptr<XdnaConvRows> r;
    if (op && !op->seg && op->rows->npu && op->rows->strips == 1 && op->rows->wp == gf.wp && op->rows->rows == gf.m_total &&
        op->rows->row_stride == cyb) {
      r = op->rows;
      flush_for_npu_read(*r->npu, "conv chain input");
    } else {
      // TODO: one host pack (the host's gradient, e.g. the sigmoid's backward);
      // gone once its producer is a chain stage.
      const at::Tensor src = t.contiguous();
      ensure_host_current(src);
      r = host_rows(src, gf.wp, gf.m_total, R::ceil_div(gf.read_rows, R::kGroupOutRows), cdy[k]);
      flush_for_npu_read(*r->npu, "conv chain input");
    }
    host.keep.push_back(r);
    dxt_rs[k] = r->row_stride;
    if (dxt_rs[k] != cyb) return skip("a transposed conv's dY of other rows");
    dxt_x[k] = {r->npu->bo, static_cast<uint64_t>((r->base - static_cast<const uint16_t*>(r->npu->ptr)) * 2)};
    dxt_rows[k] = acquire_npu_out(static_cast<size_t>(g.read_rows * 4 * cyb * 2));
  }
  // FromPool of a 3x3 stride-2 pad-1 pool (pool3): output (i, j) covers rows
  // 2 i - 1 + ky, so dX phase (a, b) at (y, x) sums M_t (dY where the index
  // is t = 3 ky + kx) at (y + dy, x + dx) over its terms: rows a = 0 {ky 1,
  // dy 0}, a = 1 {ky 2, dy 0; ky 0, dy 1}, columns alike.
  struct Pool3Term {
    int t, dy, dx;
  };
  auto pool3_terms = [](int a, int b) {
    std::vector<std::pair<int, int>> ra = a ? std::vector<std::pair<int, int>>{{2, 0}, {0, 1}} : std::vector<std::pair<int, int>>{{1, 0}};
    std::vector<std::pair<int, int>> rb = b ? std::vector<std::pair<int, int>>{{2, 0}, {0, 1}} : std::vector<std::pair<int, int>>{{1, 0}};
    std::vector<Pool3Term> v;
    for (auto [ky, dy] : ra)
      for (auto [kx, dx] : rb) v.push_back({3 * ky + kx, dy, dx});
    return v;
  };
  std::vector<bool> pool3(n_st, false);
  for (size_t k = 0; k < n_st; ++k)
    pool3[k] = S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromPool &&
               ints_are(order[S[k].conv]->inputs[2], 3);
  // FromPool: the forward pool's index rows (rows of rs channels, the
  // index at channel c0), the outside gradient added to the pool's.
  std::vector<std::optional<Rows>> pidx_rows(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromPool) continue;
    auto& pn = *order[S[k].conv];
    const auto& t = *tensor_arg(pn, 0);
    auto o = outside_source(t, gh, t.size(1), host, host.keep);
    if (!o || o->at.size() != 1) return skip("a pool dY the select convs cannot read");
    pdx[k].dy = std::move(*o);
    auto ix = pool_index_of(*tensor_arg(pn, 7));
    auto buf = ix ? ix->rows.lock() : nullptr;
    if (!buf) return skip("pool indices not from a chain pool");
    host.keep.push_back(buf);
    pidx_rows[k] = Rows{{buf->bo, static_cast<uint64_t>(ix->c0) * 2}, ix->rs};
  }
  // The extra identity source of an Epi stage whose gradient is an add with
  // an outside gradient (padd): the operand its own computation (the pool or
  // stride-2 conv backward; FromOutside: the first operand) does not give.
  std::vector<std::shared_ptr<XdnaConvRows>> extra(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].padd < 0) continue;
    const auto& an = *order[size_t(S[k].padd)];
    const at::Tensor* ot = S[k].grad == BackwardStage::FromOutside ? tensor_arg(an, 1) : other_operand(an, order[S[k].conv].get());
    if (!ot) return skip("a gradient add without an outside operand");
    extra[k] = grad_rows(*ot, cw[k]);
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromDx2) continue;
    for (int cv : {int(S[k].conv), S[k].conv2}) {
      if (cv < 0) continue;
      const auto& t = *tensor_arg(*order[size_t(cv)], 0);
      auto o = outside_source(t, gh, t.size(1), host, host.keep);
      if (!o) return skip("a stride-2 dY the phase convs cannot read");
      (cv == int(S[k].conv) ? pdx[k].dy : pdx[k].dy2) = std::move(*o);
    }
  }
  // A phase conv's input: dY's buffers (+ dY2's for phase 0) as (chunks, rs).
  auto dy_srcs = [&](size_t k, bool with2) {
    std::vector<std::pair<int64_t, int64_t>> v;
    for (const OutsideSource* o : {&pdx[k].dy, with2 ? &pdx[k].dy2 : nullptr}) {
      if (!o || o->at.empty()) continue;
      const int64_t c = o == &pdx[k].dy ? cdy[k] : Grid::pad(tensor_arg(*order[size_t(S[k].conv2)], 0)->size(1));
      for (size_t j = 0; j < o->at.size(); ++j) v.emplace_back(c / int64_t(o->at.size()) / 64, o->rs);
    }
    return v;
  };
  // dY's buffers as (chunks, row stride) input args and key.
  auto src_spec = [](const OutsideSource& o, int64_t c, std::string& key, std::string& args) {
    if (o.at.size() == 1) {
      key += "_i" + std::to_string(o.rs);
      args += " --in-cin " + std::to_string(o.rs);
      return;
    }
    std::string ks, as;
    for (size_t j = 0; j < o.at.size(); ++j) {
      const auto n = std::to_string(c / int64_t(o.at.size()) / 64), rs = std::to_string(o.rs);
      ks += (j ? "-" : "") + n + "x" + rs;
      as += (j ? "," : "") + n + ":" + rs;
    }
    key += "_s" + ks;
    args += " --srcs " + as;
  };
  // Up: per block [the dX conv,] the split, the identity sum (sk[k][b]);
  // up_pre[k][b] its block's first stream.
  std::vector<std::vector<size_t>> up_pre(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    const int64_t c = cw[k], cb = Grid::bw(c);
    if (S[k].kind == BackwardStage::Up) {
      const auto n4 = std::to_string(4 * cb / 64), r4 = std::to_string(4 * cb);
      for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
        up_pre[k].push_back(stream.size());
        if (!S[k].dx_rows) {
          const int64_t xb = xbw[k];
          const auto ay = std::to_string(cdy[k] / 64);
          std::string key = gf.tag(xb) + "_c" + ay, args = gf.geo(xb) + " --chunks " + ay;
          src_spec(up_dy[k], cdy[k], key, args);
          stream.emplace_back(key + "_p" + (Grid::narrow(xb) ? "_n" : ""),
                              args + " --prologue 1" + (Grid::narrow(xb) ? " --narrow 1" : ""));
        }
        const auto xrs = std::to_string(up_xrs[k]);
        stream.emplace_back("g" + std::to_string(g.B) + "_w" + std::to_string(gf.wp) + "_c" + std::to_string(cb / 64) + "_i" +
                                xrs + "_u" + std::to_string(gf.H),
                            "--groups " + std::to_string(g.B) + " --wp " + std::to_string(gf.wp) + " --chunks " +
                                std::to_string(cb / 64) + " --in-cin " + xrs + " --split " + std::to_string(gf.H));
        sk[k].push_back(stream.size());
        stream.emplace_back(g.tag(c) + "_c" + n4 + "_s" + n4 + "x" + r4 + "_t0-" + n4 + "-0-0-0_p2" + (Grid::narrow(c) ? "_n" : ""),
                            g.geo(c) + " --chunks " + n4 + " --srcs " + n4 + ":" + r4 + " --classes 0," + n4 +
                                ",0,0,0 --prologue 2" + (Grid::narrow(c) ? " --narrow 1" : ""));
      }
      continue;
    }
    if (S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromUp) {
      // The dX block on the full grid (identity or dY's prologue on its
      // chunks), then the split of its first c channels.
      pre_stream[k] = stream.size();
      if (!S[k].dx_rows) {
        const int64_t xb = xbw[k];
        const auto ay = std::to_string(cdy[k] / 64);
        std::string key = gf.tag(xb) + "_c" + ay, args = gf.geo(xb) + " --chunks " + ay;
        src_spec(up_dy[k], cdy[k], key, args);
        stream.emplace_back(key + "_p" + (Grid::narrow(xb) ? "_n" : ""),
                            args + " --prologue 1" + (Grid::narrow(xb) ? " --narrow 1" : ""));
      }
      const auto xrs = std::to_string(up_xrs[k]);
      stream.emplace_back("g" + std::to_string(g.B) + "_w" + std::to_string(gf.wp) + "_c" + std::to_string(cb / 64) + "_i" +
                              xrs + "_u" + std::to_string(gf.H),
                          "--groups " + std::to_string(g.B) + " --wp " + std::to_string(gf.wp) + " --chunks " +
                              std::to_string(cb / 64) + " --in-cin " + xrs + " --split " + std::to_string(gf.H));
    }
    if (S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromPool) {
      // Per phase the select (identity conv of dY, identity prologue on its
      // class-1 chunks, eq epilogue on the index rows), then the merge.
      pre_stream[k] = stream.size();
      const auto ay = std::to_string(cb / 64), ri = std::to_string(pidx_rows[k]->rs);
      // pool3: a select per window index t (9), then the sums of phases 1-3.
      for (int ph = 0; ph < (pool3[k] ? 9 : 4); ++ph) {
        stream.emplace_back(gh.tag(c) + "_c" + ay + "_i" + std::to_string(pdx[k].dy.rs) + "_t0-" + ay + "-0-0-0_p2" +
                                (Grid::narrow(c) ? "_n" : "") + "_e" + ri,
                            gh.geo(c) + " --chunks " + ay + " --in-cin " + std::to_string(pdx[k].dy.rs) + " --classes 0," +
                                ay + ",0,0,0 --prologue 2" + (Grid::narrow(c) ? " --narrow 1" : "") + " --epilogue " + ri);
      }
      for (int ph = 1; ph < 4 && pool3[k]; ++ph) {
        const auto terms = pool3_terms(kStride2Phases[ph][0], kStride2Phases[ph][1]);
        const auto n = std::to_string(terms.size() * size_t(cb / 64)), w = std::to_string(cb);
        std::string ks, as;
        for (size_t i = 0; i < terms.size(); ++i) {
          ks += (i ? "-" : "") + ay + "x" + w;
          as += (i ? "," : "") + ay + ":" + w;
        }
        stream.emplace_back(gh.tag(c) + "_c" + n + "_s" + ks + "_t0-" + n + "-0-0-0_p2" + (Grid::narrow(c) ? "_n" : ""),
                            gh.geo(c) + " --chunks " + n + " --srcs " + as + " --classes 0," + n + ",0,0,0 --prologue 2" +
                                (Grid::narrow(c) ? " --narrow 1" : ""));
      }
      stream.emplace_back("g" + std::to_string(g.B) + "_w" + std::to_string(g.wp) + "_c" + ay + "_y" + std::to_string(g.H),
                          "--groups " + std::to_string(g.B) + " --wp " + std::to_string(g.wp) + " --chunks " + ay +
                              " --merge " + std::to_string(g.H));
    }
    if (S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromDxT) {
      const auto cyb = std::to_string(Grid::bw(cdy[k]) / 64);
      pre_stream[k] = stream.size();
      stream.emplace_back("g" + std::to_string(gf.B) + "_w" + std::to_string(gf.wp) + "_c" + cyb + "_i" +
                              std::to_string(dxt_rs[k]) + "_u" + std::to_string(gf.H),
                          "--groups " + std::to_string(gf.B) + " --wp " + std::to_string(gf.wp) + " --chunks " + cyb +
                              " --in-cin " + std::to_string(dxt_rs[k]) + " --split " + std::to_string(gf.H));
    }
    if (S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromDx2) {
      // With a 1x1 shortcut (conv2): its dX lands on phase (0, 0) only, as
      // more class-1 chunks of phase 0's conv (dY2, the transposed 1x1).
      // Per dX block: the 4 phase convs, the merge of that block.
      const int64_t cy2 = S[k].conv2 >= 0 ? Grid::pad(tensor_arg(*order[size_t(S[k].conv2)], 0)->size(1)) : 0;
      pre_stream[k] = stream.size();
      for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
      for (int ph = 0; ph < 4; ++ph) {
        const int64_t n = cdy[k] / 64 + (ph == 0 ? cy2 / 64 : 0);
        const auto ay = std::to_string(n);
        // A 4x4: every phase the 2x2 taps of class 4 (dx_phase_taps).
        const int cls = dx_k4(k) ? 4 : ph + 1;
        std::string key_cls, arg_cls;
        for (int cl = 0; cl < 5; ++cl) {
          key_cls += (cl ? "-" : "") + (cl == cls ? ay : std::string("0"));
          arg_cls += (cl ? "," : "") + (cl == cls ? ay : std::string("0"));
        }
        const auto pm = std::to_string(1 << cls);
        const auto srcs = dy_srcs(k, ph == 0);
        std::string in, in_args;
        if (srcs.size() == 1) {
          in = "_i" + std::to_string(srcs[0].second);
          in_args = " --in-cin " + std::to_string(srcs[0].second);
        } else {
          std::string ks, as;
          for (size_t j = 0; j < srcs.size(); ++j) {
            ks += (j ? "-" : "") + std::to_string(srcs[j].first) + "x" + std::to_string(srcs[j].second);
            as += (j ? "," : "") + std::to_string(srcs[j].first) + ":" + std::to_string(srcs[j].second);
          }
          in = "_s" + ks;
          in_args = " --srcs " + as;
        }
        stream.emplace_back(gh.tag(c) + "_c" + ay + in + "_t" + key_cls + "_p" + pm + (Grid::narrow(c) ? "_n" : ""),
                            gh.geo(c) + " --chunks " + ay + in_args + " --classes " + arg_cls + " --prologue " + pm +
                                (Grid::narrow(c) ? " --narrow 1" : ""));
      }
      stream.emplace_back("g" + std::to_string(g.B) + "_w" + std::to_string(g.wp) + "_c" + std::to_string(cb / 64) + "_y" +
                              std::to_string(g.H),
                          "--groups " + std::to_string(g.B) + " --wp " + std::to_string(g.wp) + " --chunks " +
                              std::to_string(cb / 64) + " --merge " + std::to_string(g.H));
      }
    }
    for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
      sk[k].push_back(stream.size());
      if (S[k].kind == BackwardStage::Bn) {
        const auto sn = std::to_string(cb / 64);
        stream.emplace_back("g1_w18_c" + sn + "_kb" + sn, "--groups 1 --wp 18 --chunks " + sn + " --coef " + sn + " --coef-bwd 1");
        stream.emplace_back(g.sum_key(cb), g.sum_args(cb));
        continue;
      }
      if (S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromDxT) {
        // The split's 4 phases of dY in classes 1-4 (conv3x3w TAPS4), each
        // chunk with an identity prologue (zeroes the split's unwritten
        // pads), then the epilogue.
        const int64_t cyb = Grid::bw(cdy[k]);
        const auto n = std::to_string(cyb / 64), c4 = std::to_string(4 * cyb / 64), i4 = std::to_string(4 * cyb);
        const auto me = std::to_string(mrows[k][size_t(ob)].rs);
        const auto de = dot[k] ? std::to_string(drows[k][size_t(ob)].rs) : std::string();
        const std::string nr = Grid::narrow(c) ? "_n" : "", nr_args = Grid::narrow(c) ? " --narrow 1" : "";
        stream.emplace_back(g.tag(c) + "_c" + c4 + "_i" + i4 + "_t0-" + n + "-" + n + "-" + n + "-" + n + "_p30" + nr + "_e" + me +
                                (dot[k] ? "_d" + de : "") + "_f4",
                            g.geo(c) + " --chunks " + c4 + " --in-cin " + i4 + " --classes 0," + n + "," + n + "," + n + "," + n +
                                " --prologue 30" + nr_args + " --epilogue " + me + (dot[k] ? " --epi-dot " + de : "") +
                                " --kernel 4");
        continue;
      }
      // Sources: the dz stage's blocks (dense), the identity source.
      const bool dense = dense_of(k);
      std::vector<std::pair<int64_t, int64_t>> srcs;  // (chunks, row stride)
      int64_t a = 0, b = 0;
      if (dense) {
        const int64_t cy = cdy[k], nby = Grid::blocks(cy);
        for (int64_t i = 0; i < nby; ++i) srcs.emplace_back(Grid::bw(cy) / 64, Grid::bw(cy));
        a = cy / 64;
      }
      if (S[k].kind == BackwardStage::Sum || (S[k].kind == BackwardStage::Epi && S[k].grad != BackwardStage::FromDx)) {
        // identity chunks (idn_src)
        const int64_t rs = S[k].grad == BackwardStage::FromDx2 ? cb  // the merge's block rows
                         : S[k].grad == BackwardStage::FromSlice ? Grid::bw(cw[size_t(S[k].dz)])  // the Dx stage's block rows
                         : S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromOutside
                             ? rows_rs(*outside_rows[k], c)
                             : cb;
        // FromUp: the split's 4 phases, c channels each.
        const int64_t nph = S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromUp ? 4 : 1;
        srcs.emplace_back(nph * cb / 64, nph * rs);
        b = nph * cb / 64;
        if (extra[k]) {  // the outside gradient added to it: more identity chunks
          srcs.emplace_back(cb / 64, rows_rs(*extra[k], c));
          b += cb / 64;
        }
      }
      std::string key = g.tag(c) + "_c" + std::to_string(a + b), args = g.geo(c) + " --chunks " + std::to_string(a + b);
      if (srcs.size() == 1 && b == 0) {
        key += "_i" + std::to_string(srcs[0].second);
        args += " --in-cin " + std::to_string(srcs[0].second);
      } else {
        std::string ks, as;
        for (size_t j = 0; j < srcs.size(); ++j) {
          ks += (j ? "-" : "") + std::to_string(srcs[j].first) + "x" + std::to_string(srcs[j].second);
          as += (j ? "," : "") + std::to_string(srcs[j].first) + ":" + std::to_string(srcs[j].second);
        }
        key += "_s" + ks + (b ? "_t" + std::to_string(a) + "-" + std::to_string(b) + "-0-0-0" : "");
        args += " --srcs " + as + (b ? " --classes " + std::to_string(a) + "," + std::to_string(b) + ",0,0,0" : "");
      }
      if (pro[k]) {
        key += "_p";
        args += " --prologue 1";
      } else if (S[k].kind == BackwardStage::Epi &&
                 (S[k].grad == BackwardStage::FromDx2 || S[k].grad == BackwardStage::FromPool ||
                  S[k].grad == BackwardStage::FromUp || S[k].grad == BackwardStage::FromSlice)) {  // the identity chunks (class 1)
        key += "_p2";
        args += " --prologue 2";
      }
      if (Grid::narrow(c)) {
        key += "_n";
        args += " --narrow 1";
      }
      if (S[k].kind == BackwardStage::Epi) {
        const auto me = std::to_string(mrows[k][size_t(ob)].rs);
        const auto de = dot[k] ? std::to_string(drows[k][size_t(ob)].rs) : std::string();
        key += "_e" + me + (dot[k] ? "_d" + de : "");
        args += " --epilogue " + me + (dot[k] ? " --epi-dot " + de : "");
      }
      stream.emplace_back(key, args);
    }
  }
  const char* why = nullptr;
  auto* prog = ready_program(rt, c.program, stream, &why);
  if (!prog) return skip(why);

  std::optional<ScopedMappedCpu> phase(std::in_place, "npu_chain.bwd_buffers_weights");
  auto scratch = acquire_npu_out(kScratchBytes);
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> sums(n_st), bbuf(n_st), param(n_st);
  auto sync = [](const std::shared_ptr<Conv3x3wPacked>& bb) {
    TORCH_CHECK(shim_bo_sync_to_device(bb->bo) == 0, "failed to sync conv chain parameters: ", shim_last_error());
  };
  for (size_t k = 0; k < n_st; ++k) {
    auto& n = node(k);
    const int64_t c = cw[k], cb = Grid::bw(c), nc = cb / 64;
    if (S[k].kind == BackwardStage::Up) {
      // Per block: the identity sum's B (per phase chunk its identity
      // prologue and identity tap); [the dX conv's B (output block c0 / 128
      // + ob) and rows,] the split's rows.
      at::Tensor w;
      if (!S[k].dx_rows) {
        const auto& weight = *tensor_arg(*order[S[k].conv], 2);
        ensure_host_current(weight);
        w = cpu_alias(weight).contiguous();
      }
      const int64_t ay = cdy[k] / 64;
      for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
        auto bb = acquire_packed(static_cast<size_t>(8 * nc) * kObj);
        auto* b = static_cast<uint8_t*>(bb->ptr);
        for (int64_t j = 0; j < 4 * nc; ++j) {
          write_prologue_object(b + static_cast<size_t>(2 * j) * kObj, nullptr, (j % nc) * R::kKStep, cb, g.wp, g.H, g.m_total, 0);
          std::memcpy(b + static_cast<size_t>(2 * j + 1) * kObj, identity_objects(cb).data() + static_cast<size_t>(j % nc) * kObj,
                      kObj);
        }
        sync(bb);
        bbuf[k].push_back(std::move(bb));
        upb_rows[k].push_back(acquire_npu_out(static_cast<size_t>(g.read_rows * 4 * cb * 2)));
        if (S[k].dx_rows) continue;
        std::vector<uint8_t> wpk(static_cast<size_t>(9 * ay) * kObj);
        xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                            int(cdx_r[k]), int(ay), int(S[k].c0 / 128 + ob));
        auto db = acquire_packed(static_cast<size_t>(10 * ay) * kObj);
        auto* pb = static_cast<uint8_t*>(db->ptr);
        const auto* sg = up_dy[k].seg ? &*up_dy[k].seg : nullptr;
        for (int64_t ch = 0; ch < ay; ++ch) {
          write_prologue_object(pb + static_cast<size_t>(ch * 10) * kObj, sg, ch * R::kKStep, cdy_r[k], gf.wp, gf.H, gf.m_total, 0);
          std::memcpy(pb + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj, 9 * kObj);
        }
        sync(db);
        upb_dxb[k].push_back(std::move(db));
        upb_dx[k].push_back(gf.out(gf.conv_groups(xbw[k]) * R::kGroupOutRows, xbw[k]));
        up_xb[k].push_back(gf.block(upb_dx[k].back(), xbw[k], 0, true));
      }
    } else if (S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromDxT) {
      // dX = the 4x4 stride-2 conv of dY with W_T (cin, cout, 4, 4) as its
      // weight (out cin): phase (a, b)'s tap (ty, tx) is kernel index
      // (2 ty - 1 + a, 2 tx - 1 + b) (kStride2Taps4), from its phase weight
      // (4 phase blocks of cy channels).  B: per phase chunk the identity
      // prologue and its 4 taps, then the epilogue object.
      const auto& weight = *tensor_arg(*order[S[k].conv], 2);
      ensure_host_current(weight);
      const auto w = cpu_alias(weight).contiguous();
      const int64_t cyb = Grid::bw(cdy[k]), ay = cyb / 64;
      auto wq = at::zeros({cw_r[k], 4 * cyb, 3, 3}, w.options());
      std::vector<int> c0, tap;
      for (int ph = 0; ph < 4; ++ph) {
        const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
        for (const auto& [ty, tx] : kStride2Taps4[ph])
          wq.narrow(1, ph * cyb, cdy_r[k]).select(3, tx).select(2, ty).copy_(w.select(3, 2 * tx - 1 + bq).select(2, 2 * ty - 1 + a));
        for (int64_t ch = 0; ch < ay; ++ch)
          for (const auto& [ty, tx] : kStride2Taps4[ph]) {
            c0.push_back(int(ph * cyb + ch * R::kKStep));
            tap.push_back(ty * 3 + tx);
          }
      }
      std::vector<uint8_t> wpk(c0.size() * kObj);
      xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wq.const_data_ptr()), wpk.data(), int(cw_r[k]),
                                            int(4 * cyb), int(c0.size()), c0.data(), tap.data(), 0);
      const size_t nt = 4, nchunks = static_cast<size_t>(4 * ay);
      sums[k].push_back(acquire_npu_out(kSumBytes));
      auto bb = acquire_packed((nchunks * (nt + 1) + 1) * kObj);
      auto* b = static_cast<uint8_t*>(bb->ptr);
      for (size_t j = 0; j < nchunks; ++j) {
        write_prologue_object(b + j * (nt + 1) * kObj, nullptr, int64_t(j % size_t(ay)) * R::kKStep, cdy_r[k], g.wp, g.H,
                              g.m_total, 0);
        std::memcpy(b + (j * (nt + 1) + 1) * kObj, wpk.data() + j * nt * kObj, nt * kObj);
      }
      write_epilogue_object(b + nchunks * (nt + 1) * kObj, epi[k], g, cw_r[k], 0);
      bbuf[k].push_back(bb);
      sync(bb);
    } else if (S[k].kind != BackwardStage::Bn) {
      const bool epilogue = S[k].kind == BackwardStage::Epi;
      const int64_t ay = cdy[k] / 64;
      const bool idn_only = S[k].grad == BackwardStage::FromOutside || S[k].grad == BackwardStage::FromDx2 ||
                            S[k].grad == BackwardStage::FromEpi || S[k].grad == BackwardStage::FromPool ||
                            S[k].grad == BackwardStage::FromUp || S[k].grad == BackwardStage::FromSlice;
      const size_t dense = epilogue && idn_only ? 0
                         : static_cast<size_t>((pro[k] ? 10 : 9) * ay);  // + a prologue object per chunk
      // FromDx2, FromPool: per identity chunk its prologue object first
      // (FromPool's outside gradient: as many chunks again).
      // FromUp: the 4 phases' chunks.
      const size_t idn_pro = S[k].grad == BackwardStage::FromDx2 || S[k].grad == BackwardStage::FromPool
                                 ? static_cast<size_t>(nc * (extra[k] ? 2 : 1))
                             : S[k].grad == BackwardStage::FromUp && S[k].kind == BackwardStage::Epi ? static_cast<size_t>(4 * nc)
                             : S[k].grad == BackwardStage::FromSlice && S[k].kind == BackwardStage::Epi ? static_cast<size_t>(nc)
                                                                                                       : 0;
      // (FromOutside of an add: both operands' chunks.)
      const size_t idn = S[k].kind == BackwardStage::Sum || (epilogue && S[k].grad != BackwardStage::FromDx)
                             ? static_cast<size_t>(nc * (extra[k] ? 2 : 1)) : 0;
      std::vector<uint8_t> wpk;
      at::Tensor w;
      const at::Tensor* dx_weight = dense ? &*tensor_arg(*order[S[k].conv], 2) : nullptr;
      if (dense) adam_engine::note_dx_layout(*dx_weight, pro[k] ? 10 : 9);
      // Every block's taps from D: no host weight.
      const bool w_on_npu = dense && ay == dx_weight->size(0) / 64 && npu_adam_current(*dx_weight, true, pro[k] ? 10 : 9);
      if (dense && !w_on_npu) {
        ensure_host_current(*dx_weight);
        w = cpu_alias(*dx_weight).contiguous();
        wpk.resize(static_cast<size_t>(9 * ay) * kObj);
      }
      for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
        if (epilogue) sums[k].push_back(acquire_npu_out(kSumBytes));
        // B: the dX weights of output block ob (dense chunks), the identity
        // centre taps (skip / outside gradient chunks), the epilogue object.
        // Identity objects: idn taps, or with prologues idn_pro (prologue, tap) pairs.
        const size_t idn_objs = idn_pro ? 2 * idn_pro : idn;
        const size_t b_bytes = (dense + idn_objs + (epilogue ? 1 : 0)) * kObj;
        // Plan step 5: the optimizer engine's packed dX weights (D) when it
        // stepped this weight last and packed them in this stage's layout.
        auto bb = dense && ay == dx_weight->size(0) / 64
                      ? npu_adam_b(*dx_weight, true, S[k].c0 / 128 + ob, b_bytes, pro[k] ? 10 : 9)
                      : nullptr;
        const bool taps_ready = bb != nullptr;
        TORCH_CHECK(taps_ready || !w_on_npu, "conv chain: the optimizer engine's D does not fit the stage");
        if (!bb) bb = acquire_packed(b_bytes);
        auto* b = static_cast<uint8_t*>(bb->ptr);
        if (dense) {
          // A slice's gradient (c0): dX block c0 / 128 + ob of the conv's input channels.
          if (!taps_ready)
            xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                                int(cdx_r[k]), int(ay), int(S[k].c0 / 128 + ob));
          if (!pro[k]) {
            if (!taps_ready) std::memcpy(b, wpk.data(), dense * kObj);
          } else {
            // Per chunk: the identity prologue object, then its 9 taps.
            for (int64_t ch = 0; ch < ay; ++ch) {
              write_prologue_object(b + static_cast<size_t>(ch * 10) * kObj, nullptr, ch * R::kKStep, cdy_r[k], g.wp, g.H,
                                    g.m_total, 0);
              if (!taps_ready)
                std::memcpy(b + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj,
                            9 * kObj);
            }
          }
        }
        if (idn_pro) {
          for (int64_t j = 0; j < int64_t(idn_pro); ++j) {
            const int64_t ch = j % nc;
            write_prologue_object(b + static_cast<size_t>(2 * j) * kObj, nullptr, ch * R::kKStep, cw_r[k], g.wp, g.H,
                                  g.m_total, 0);
            std::memcpy(b + static_cast<size_t>(2 * j + 1) * kObj,
                        identity_objects(cb).data() + static_cast<size_t>(ch) * kObj, kObj);
          }
        } else {
          for (size_t j = 0; j < idn; ++j)
            std::memcpy(b + (dense + j) * kObj, identity_objects(cb).data() + (j % size_t(nc)) * kObj, kObj);
        }
        if (epilogue) write_epilogue_object(b + (dense + idn_objs) * kObj, epi[k], g, cw_r[k], ob * 128);
        bbuf[k].push_back(bb);
        sync(bb);
      }
    } else {
      // Per block the coef parameter object, backward: float gamma at 0,
      // chunk c's saved mean[64], invstd[64] at 1024 + 512 c, {1/count, eps}
      // at 2048, backward = 1 at 2056, the sum's prologue header at 3072.
      auto host_f = [&](size_t i) {
        const auto& t = *tensor_arg(n, i);
        ensure_host_current(t);
        return cpu_alias(t).to(at::kFloat).contiguous();
      };
      const auto gamma_t = host_f(2), mean_t = host_f(5), invstd_t = host_f(6);
      const float* mean_r = mean_t.const_data_ptr<float>();
      const float* invstd_r = invstd_t.const_data_ptr<float>();
      // The forward chain's exact values, if its BatchNorm left them.
      if (auto ex = channel_stats_of(*tensor_arg(n, 5)); ex && ex->coef_mean.size() == size_t(cw_r[k])) {
        mean_r = ex->coef_mean.data();
        invstd_r = ex->coef_invstd.data();
      }
      // Padded to c channels (zero past the tensor's).
      std::vector<float> gamma(size_t(c), 0.f), mean(size_t(c), 0.f), invstd(size_t(c), 0.f);
      std::copy_n(gamma_t.const_data_ptr<float>(), cw_r[k], gamma.begin());
      std::copy_n(mean_r, cw_r[k], mean.begin());
      std::copy_n(invstd_r, cw_r[k], invstd.begin());
      for (int64_t ib = 0; ib < Grid::blocks(c); ++ib) {
        auto pp = acquire_packed(kObj);
        auto* p = static_cast<uint8_t*>(pp->ptr);
        std::memset(p, 0, kObj);
        const int64_t c0 = ib * cb;
        std::memcpy(p, gamma.data() + c0, static_cast<size_t>(cb) * sizeof(float));
        for (int64_t ch = 0; ch < nc; ++ch) {
          std::memcpy(p + 1024 + 512 * ch, mean.data() + c0 + ch * 64, 64 * sizeof(float));
          std::memcpy(p + 1024 + 512 * ch + 256, invstd.data() + c0 + ch * 64, 64 * sizeof(float));
        }
        const float hdr_f[2] = {float(1.0 / double(g.B * g.H * g.W)), float(n.inputs[8].toDouble())};
        std::memcpy(p + 2048, hdr_f, sizeof hdr_f);
        const int32_t backward = 1;
        std::memcpy(p + 2056, &backward, sizeof backward);
        std::vector<uint8_t> o(kObj);
        write_prologue_object(o.data(), nullptr, 0, cb, g.wp, g.H, g.m_total, 0);
        std::memcpy(p + 3072, o.data() + 3072, 32);
        param[k].push_back(pp);
        sync(pp);
        // The sum's B: chunk c's objects of g and of z at 2 c, 2 c + 1 (the
        // coef writes them, and dgamma, dbeta in the second's tail).
        bbuf[k].push_back(acquire_npu_out(static_cast<size_t>(2 * nc) * kObj));
      }
    }
  }

  // FromPool: per phase the select's B (per dY chunk its prologue object and
  // identity tap, then the eq epilogue object: index - ph == 0) and output
  // rows, the merge's output; the selects' sums (unused) in one buffer.
  std::vector<std::shared_ptr<Conv3x3wPacked>> pool_sums(n_st);
  std::vector<std::array<std::shared_ptr<Conv3x3wPacked>, 9>> p3sel(n_st), p3m(n_st);
  std::vector<std::array<std::shared_ptr<Conv3x3wPacked>, 3>> p3sum(n_st);
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromPool) continue;
    const int64_t c = cw[k], nc = Grid::bw(c) / 64;
    const auto* dy = &pdx[k].dy;
    // pool3: selects of every window index t, into M_t (t = 4: phase 0's
    // rows directly); then per phase 1-3 its sum's B (per term chunk the
    // identity prologue, zeroing M_t's pads, and identity tap).
    for (int ph = 0; ph < (pool3[k] ? 9 : 4); ++ph) {
      auto bo = acquire_packed(static_cast<size_t>(2 * nc + 1) * kObj);
      auto* pb = static_cast<uint8_t*>(bo->ptr);
      for (int64_t ch = 0; ch < nc; ++ch) {
        write_prologue_object(pb + static_cast<size_t>(2 * ch) * kObj, dy->seg ? &*dy->seg : nullptr, ch * R::kKStep,
                              cdy_r[k], gh.wp, gh.H, gh.m_total, 0);
        std::memcpy(pb + static_cast<size_t>(2 * ch + 1) * kObj, identity_objects(Grid::bw(c)).data() + size_t(ch) * kObj,
                    kObj);
      }
      XdnaLazySegment sel;
      sel.scale.assign(size_t(c), 1.f);
      sel.shift.assign(size_t(c), -float(ph));
      sel.act = XdnaAct::Relu;  // slope 0: off the mask g = 0
      auto* eo = pb + static_cast<size_t>(2 * nc) * kObj;
      std::memset(eo, 0, kObj);
      for (int64_t hf = 0; hf < nc; ++hf) {
        write_prologue_object(eo + hf * 4096, &sel, hf * R::kKStep, cw_r[k], gh.wp, gh.H, gh.m_total, 0);
        const int32_t eq = 1;
        std::memcpy(eo + hf * 4096 + 3072 + 24, &eq, sizeof eq);
      }
      sync(bo);
      // The merge reads phase (a, b) from row a (W/2 + 2) + b (where a phase
      // dX conv writes it): the select writes there (pool_shift), so the
      // block holds those rows more.
      pdx[k].out_block = static_cast<size_t>((gh.conv_groups(c) * R::kGroupOutRows + gh.wp + 1) * Grid::bw(c) * 2);
      if (!pool3[k]) {
        pdx[k].b[ph].push_back(std::move(bo));
        pdx[k].out[ph] = acquire_npu_out(pdx[k].out_block);
        continue;
      }
      p3sel[k][size_t(ph)] = std::move(bo);
      if (ph == 4) {
        pdx[k].out[0] = acquire_npu_out(pdx[k].out_block);
      } else {  // M_t from padded pixel 0, room for the sums' shifted reads
        p3m[k][size_t(ph)] = acquire_npu_out(static_cast<size_t>((gh.read_rows + 2 * gh.wp + 2) * Grid::bw(c) * 2));
      }
    }
    for (int ph = 1; ph < 4 && pool3[k]; ++ph) {
      const auto terms = pool3_terms(kStride2Phases[ph][0], kStride2Phases[ph][1]);
      auto bo = acquire_packed(terms.size() * static_cast<size_t>(2 * nc) * kObj);
      auto* pb = static_cast<uint8_t*>(bo->ptr);
      for (size_t i = 0; i < terms.size(); ++i)
        for (int64_t ch = 0; ch < nc; ++ch) {
          auto* o = pb + (i * size_t(nc) + size_t(ch)) * 2 * kObj;
          write_prologue_object(o, nullptr, ch * R::kKStep, cw_r[k], gh.wp, gh.H, gh.m_total, 0);
          std::memcpy(o + kObj, identity_objects(Grid::bw(c)).data() + size_t(ch) * kObj, kObj);
        }
      sync(bo);
      p3sum[k][size_t(ph - 1)] = std::move(bo);
      pdx[k].out[ph] = acquire_npu_out(pdx[k].out_block);
    }
    pool_sums[k] = acquire_npu_out(kSumBytes);
    merged[k] = g.out(g.conv_groups(c) * R::kGroupOutRows, c);
  }
  // FromDx2: per phase the weights and output rows, the merge's output (the
  // identity conv's input).
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromDx2) continue;
    const int64_t c = cw[k], O = cdy[k], ay = O / 64;
    const auto* dy = &pdx[k].dy;
    const auto& weight = *tensor_arg(*order[S[k].conv], 2);
    // The optimizer engine's D in FromDx2's phase layout (adam.py --d-s2:
    // phase (0, 0)'s B has the 1x1 shortcut's 2 objects per chunk after it),
    // written by the next step once noted here.
    const int64_t d_s2 =
        1 + (S[k].conv2 >= 0 ? 2 * (Grid::pad(tensor_arg(*order[size_t(S[k].conv2)], 0)->size(1)) / 64) : 0);
    const bool whole = !dx_k4(k) && ay * 64 == weight.size(0) && c == weight.size(1);
    if (whole) adam_engine::note_dx_layout(weight, adam_engine::kSlot, d_s2);
    const bool w_on_npu = whole && npu_adam_current(weight, true, adam_engine::kSlot, d_s2);
    at::Tensor w;
    if (!w_on_npu) {
      ensure_host_current(weight);
      w = cpu_alias(weight).contiguous();
    }
    // The 1x1 shortcut: its dY and, as phase (0, 0)'s extra chunks, the
    // centre-tap objects of its transposed weight (a forward conv of dY2).
    const auto* dy2 = &pdx[k].dy2;
    const int64_t nob = Grid::blocks(c);
    std::vector<std::vector<uint8_t>> w2pk(static_cast<size_t>(nob));
    int64_t ay2 = 0;
    if (S[k].conv2 >= 0) {
      auto& cn = *order[size_t(S[k].conv2)];
      const int64_t O2 = tensor_arg(cn, 0)->size(1);
      ay2 = Grid::pad(O2) / 64;
      const auto& w2t = *tensor_arg(cn, 2);
      ensure_host_current(w2t);
      const auto w2 = cpu_alias(w2t).contiguous();
      auto wt2 = at::zeros({cw_r[k], O2, 3, 3}, w2.options());
      wt2.select(2, 1).select(2, 1).copy_(w2.select(3, 0).select(2, 0).t());
      std::vector<int> c0(static_cast<size_t>(ay2)), tap(static_cast<size_t>(ay2), 4);
      for (int64_t ch = 0; ch < ay2; ++ch) c0[size_t(ch)] = int(ch * R::kKStep);
      for (int64_t ob = 0; ob < nob; ++ob) {
        w2pk[size_t(ob)].resize(size_t(ay2) * kObj);
        xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wt2.const_data_ptr()), w2pk[size_t(ob)].data(),
                                              int(cw_r[k]), int(O2), int(ay2), c0.data(), tap.data(), int(ob));
      }
    }
    pdx[k].out_block = static_cast<size_t>(gh.conv_groups(c) * R::kGroupOutRows * Grid::bw(c) * 2);
    for (int ph = 0; ph < 4; ++ph) {
      // Phase (a, b) reads dY at p + (a + cy, b + cx) for its taps (cy, cx):
      // the forward tap (kStride2Kernel[a][2 - a - cy], kStride2Kernel[b][2 - b - cx])
      // (stride2_input_grad_phases), as a forward conv of dY.  A 4x4: every
      // phase's taps are class 4's (cy, cx in {0, 1}), dY offset a + cy - 1,
      // so kernel row 3 - a - 2 cy (2 o - 1 + ky = 2 i + a).
      const int a = kStride2Phases[ph][0], bb = kStride2Phases[ph][1];
      const bool f4 = dx_k4(k);
      const auto& taps = kStride2Taps[f4 ? 3 : ph];
      std::vector<int> c0, tap;
      for (int64_t ch = 0; ch < ay; ++ch)
        for (const auto& [cy, cx] : taps) {
          c0.push_back(int(ch * R::kKStep));
          tap.push_back(cy * 3 + cx);
        }
      at::Tensor wt;
      if (!w_on_npu) {
        wt = at::zeros({cw_r[k], cdy_r[k], 3, 3}, w.options());
        for (const auto& [cy, cx] : taps) {
          wt.select(2, cy).select(2, cx).copy_(
              f4 ? w.select(2, 3 - a - 2 * cy).select(2, 3 - bb - 2 * cx).t()
                 : w.select(2, kStride2Kernel[a][2 - a - cy]).select(2, kStride2Kernel[bb][2 - bb - cx]).t());
        }
      }
      const size_t nt = taps.size();
      const int64_t extra = ph == 0 ? ay2 : 0;
      for (int64_t ob = 0; ob < nob; ++ob) {
        std::vector<uint8_t> wpk(w_on_npu ? 0 : c0.size() * kObj);
        if (!w_on_npu)
          xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wt.const_data_ptr()), wpk.data(),
                                                int(cw_r[k]), int(cdy_r[k]), int(c0.size()), c0.data(), tap.data(),
                                                int(ob));
        // B: per chunk its prologue object, then its taps (phase 0: then the
        // shortcut's chunks, one tap each); D's taps in the same places.
        const size_t b_bytes = (static_cast<size_t>(ay) * (nt + 1) + size_t(extra) * 2) * kObj;
        auto bo = w_on_npu ? npu_adam_b(weight, true, ob, b_bytes, adam_engine::kSlot, d_s2, ph) : acquire_packed(b_bytes);
        TORCH_CHECK(bo, "conv chain: the optimizer engine's D does not fit the FromDx2 stage");
        auto* pb = static_cast<uint8_t*>(bo->ptr);
        for (int64_t ch = 0; ch < ay; ++ch) {
          auto* o = pb + static_cast<size_t>(ch) * (nt + 1) * kObj;
          write_prologue_object(o, dy->seg ? &*dy->seg : nullptr, ch * R::kKStep, cdy_r[k], gh.wp, gh.H, gh.m_total, 0);
          if (!w_on_npu) std::memcpy(o + kObj, wpk.data() + static_cast<size_t>(ch) * nt * kObj, nt * kObj);
        }
        for (int64_t ch = 0; ch < extra; ++ch) {
          auto* o = pb + (static_cast<size_t>(ay) * (nt + 1) + size_t(ch) * 2) * kObj;
          write_prologue_object(o, dy2->seg ? &*dy2->seg : nullptr, ch * R::kKStep,
                                tensor_arg(*order[size_t(S[k].conv2)], 0)->size(1), gh.wp, gh.H, gh.m_total, 0);
          std::memcpy(o + kObj, w2pk[size_t(ob)].data() + size_t(ch) * kObj, kObj);
        }
        sync(bo);
        pdx[k].b[ph].push_back(std::move(bo));
      }
      // Output rows from offset 0 (row r = dY grid pixel r + wp + 1): only the
      // merge reads them.
      pdx[k].out[ph] = acquire_npu_out(pdx[k].out_block * size_t(nob));
    }
    merged[k] = g.out(g.conv_groups(c) * R::kGroupOutRows, c);
  }
  // FromUp: the dX block's B (per dY chunk its prologue object, then its 9
  // taps), its rows, the split's rows (read from padded row 0: the identity
  // conv's whole read).
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromUp) continue;
    up_rows[k] = acquire_npu_out(static_cast<size_t>(g.read_rows * 4 * Grid::bw(cw[k]) * 2));
    if (S[k].dx_rows) continue;
    const int64_t ay = cdy[k] / 64, xb = xbw[k];
    const auto& weight = *tensor_arg(*order[S[k].conv], 2);
    ensure_host_current(weight);
    const auto w = cpu_alias(weight).contiguous();
    std::vector<uint8_t> wpk(static_cast<size_t>(9 * ay) * kObj);
    xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                        int(cdx_r[k]), int(ay), int(S[k].c0 / 128));
    auto bo = acquire_packed(static_cast<size_t>(10 * ay) * kObj);
    auto* pb = static_cast<uint8_t*>(bo->ptr);
    const auto* sg = up_dy[k].seg ? &*up_dy[k].seg : nullptr;
    for (int64_t ch = 0; ch < ay; ++ch) {
      write_prologue_object(pb + static_cast<size_t>(ch * 10) * kObj, sg, ch * R::kKStep, cdy_r[k], gf.wp, gf.H, gf.m_total, 0);
      std::memcpy(pb + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj, 9 * kObj);
    }
    sync(bo);
    up_dxb[k] = std::move(bo);
    up_dx[k] = gf.out(gf.conv_groups(xb) * R::kGroupOutRows, xb);
    up_x[k] = gf.block(up_dx[k], xb, 0, true);  // conv output rows: row r = padded pixel r + wp + 1
  }

  std::vector<Targets> targets(stream.size());
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Up) continue;
    for (size_t ob = 0; ob < up_pre[k].size(); ++ob) {
      size_t s0 = up_pre[k][ob];
      if (!S[k].dx_rows) {
        targets[s0][0] = up_dy[k].at;
        targets[s0][1] = {{upb_dxb[k][ob]->bo, 0}};
        targets[s0][2] = {up_xb[k][ob]};
        ++s0;
      }
      targets[s0][0] = {up_xb[k][ob]};
      targets[s0][2] = {{upb_rows[k][ob]->bo, static_cast<uint64_t>((g.wp + 1) * 4 * Grid::bw(cw[k]) * 2)}};
      auto& t = targets[sk[k][ob]];
      t[0] = {{upb_rows[k][ob]->bo, 0}};
      t[1] = {{bbuf[k][ob]->bo, 0}};
      t[2] = {g.block(out[k], cw[k], int64_t(ob), true)};
    }
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (!up_rows[k]) continue;  // FromUp: [the dX conv,] the split
    size_t s0 = pre_stream[k];
    if (up_dx[k]) {
      targets[s0][0] = up_dy[k].at;
      targets[s0][1] = {{up_dxb[k]->bo, 0}};
      targets[s0][2] = {up_x[k]};
      ++s0;
    }
    targets[s0][0] = {up_x[k]};
    targets[s0][2] = {{up_rows[k]->bo, static_cast<uint64_t>((g.wp + 1) * 4 * Grid::bw(cw[k]) * 2)}};
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (!pool3[k]) continue;
    // Selects (t = 4 into phase 0's rows at the merge's offset 0, the rest
    // into M_t from padded pixel 0), the phase sums (M_t shifted by its
    // term's (dy, dx)), the merge.  One block (pool_bwd_ok).
    const size_t s0 = pre_stream[k], bw = size_t(Grid::bw(cw[k]));
    for (int t = 0; t < 9; ++t) {
      auto& tt = targets[s0 + size_t(t)];
      tt[0] = pdx[k].dy.at;
      tt[1] = {{p3sel[k][size_t(t)]->bo, 0}};
      tt[2] = {t == 4 ? Target{pdx[k].out[0]->bo, 0} : Target{p3m[k][size_t(t)]->bo, (size_t(gh.wp) + 1) * bw * 2}};
      tt[3] = {pidx_rows[k]->at};
      tt[4] = {{pool_sums[k]->bo, 0}};
    }
    for (int ph = 1; ph < 4; ++ph) {
      auto& tt = targets[s0 + 8 + size_t(ph)];
      for (const auto& tm : pool3_terms(kStride2Phases[ph][0], kStride2Phases[ph][1]))
        tt[0].push_back({p3m[k][size_t(tm.t)]->bo, (size_t(tm.dy) * size_t(gh.wp) + size_t(tm.dx)) * bw * 2});
      tt[1] = {{p3sum[k][size_t(ph - 1)]->bo, 0}};
      const size_t pool_shift = static_cast<size_t>(kStride2Phases[ph][0] * gh.wp + kStride2Phases[ph][1]) * bw * 2;
      tt[2] = {{pdx[k].out[size_t(ph)]->bo, pool_shift}};
    }
    for (int ph = 0; ph < 4; ++ph) targets[s0 + 12][0].push_back({pdx[k].out[size_t(ph)]->bo, 0});
    targets[s0 + 12][2] = {g.block(merged[k], cw[k], 0, true)};
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (!merged[k] || pool3[k]) continue;  // FromDx2, FromPool 2x2
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
      const size_t s0 = pre_stream[k] + size_t(ob) * 5, at = size_t(ob) * pdx[k].out_block;
      for (int ph = 0; ph < 4; ++ph) {
        targets[s0 + ph][0] = pdx[k].dy.at;
        if (ph == 0) targets[s0][0].insert(targets[s0][0].end(), pdx[k].dy2.at.begin(), pdx[k].dy2.at.end());
        targets[s0 + ph][1] = {{pdx[k].b[ph][size_t(ob)]->bo, 0}};
        targets[s0 + ph][2] = {{pdx[k].out[ph]->bo, at}};
        if (pool_sums[k]) {  // FromPool: the output at the merge's phase offset, the index rows, the sums
          const size_t pool_shift =
              static_cast<size_t>(kStride2Phases[ph][0] * gh.wp + kStride2Phases[ph][1]) * size_t(Grid::bw(cw[k])) * 2;
          targets[s0 + ph][2] = {{pdx[k].out[ph]->bo, at + pool_shift}};
          targets[s0 + ph][3] = {pidx_rows[k]->at};
          targets[s0 + ph][4] = {{pool_sums[k]->bo, 0}};
        }
      }
      for (int ph = 0; ph < 4; ++ph) targets[s0 + 4][0].push_back({pdx[k].out[ph]->bo, at});
      targets[s0 + 4][2] = {g.block(merged[k], cw[k], ob, true)};
    }
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind != BackwardStage::Epi || S[k].grad != BackwardStage::FromDxT) continue;
    targets[pre_stream[k]][0] = {dxt_x[k]};
    targets[pre_stream[k]][2] = {{dxt_rows[k]->bo, static_cast<uint64_t>((g.wp + 1) * 4 * Grid::bw(cdy[k]) * 2)}};
  }
  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind == BackwardStage::Up) continue;  // above
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
      const size_t s = sk[k][size_t(ob)];
      if (S[k].kind == BackwardStage::Bn) {
        const size_t e = size_t(S[k].src);
        const auto z = rows_block(*rows_of(*tensor_arg(node(k), 1)), cw[k], ob);
        if (!z || z->rs != Grid::bw(cw[k])) return skip("a BatchNorm input of wide rows");  // TODO: a sum source of rs rows
        targets[s][0] = {{sums[e][size_t(ob)]->bo, 0}};
        targets[s][1] = {{param[k][size_t(ob)]->bo, 0}};
        targets[s][2] = {{bbuf[k][size_t(ob)]->bo, 0}};
        targets[s][3] = {{scratch->bo, 0}};
        targets[s + 1][0] = {out_block(out, e, ob).at, z->at};
        targets[s + 1][1] = {{bbuf[k][size_t(ob)]->bo, 0}};
        targets[s + 1][2] = {g.block(out[k], cw[k], ob, true)};
        continue;
      }
      auto& t = targets[s];
      const bool dense = dense_of(k);
      if (dense)
        for (int64_t i = 0; i < Grid::blocks(cdy[k]); ++i) t[0].push_back(out_block(out, size_t(S[k].dz), i).at);
      if (auto is = idn_src(k, ob)) t[0].push_back(is->at);
      if (extra[k]) {
        auto r = rows_block(*extra[k], cw[k], ob);
        if (!r) return skip("an added gradient not in NPU rows");
        t[0].push_back(r->at);
      }
      t[1] = {{bbuf[k][size_t(ob)]->bo, 0}};
      t[2] = {g.block(out[k], cw[k], ob, true)};
      if (S[k].kind == BackwardStage::Sum || S[k].kind == BackwardStage::Dx) continue;
      t[3] = {mrows[k][size_t(ob)].at};
      if (dot[k]) t[3].push_back(drows[k][size_t(ob)].at);
      t[4] = {{sums[k][size_t(ob)]->bo, 0}};
    }
  }
  phase.reset();
  submit(*prog, stream, targets, scratch->bo, "npu_chain.bwd");
  g_chain_bwd_runs.fetch_add(1, std::memory_order_relaxed);
  phase.emplace("npu_chain.bwd_results");
  for (const auto& st : S) {
    if (st.kind == BackwardStage::Epi && st.padd >= 0 && st.grad != BackwardStage::FromPool) lazy[size_t(st.padd)] = LazyResult::Add;
    if (st.kind == BackwardStage::Bn ||
        (st.kind == BackwardStage::Epi && (st.grad == BackwardStage::FromOutside || st.grad == BackwardStage::FromEpi))) {
      continue;
    }
    if (st.kind == BackwardStage::Dx) {
      lazy[st.node] = LazyResult::DwOnly;
      continue;
    }
    if ((st.kind == BackwardStage::Epi && st.grad == BackwardStage::FromSlice) || (st.kind == BackwardStage::Up && st.dx_rows)) {
      continue;
    }
    if (st.kind == BackwardStage::Epi && st.grad == BackwardStage::FromUp && st.dx_rows) {
      lazy[size_t(st.up)] = LazyResult::Op;
      continue;
    }
    if (st.kind == BackwardStage::Epi && st.grad == BackwardStage::FromPool) {
      lazy[st.conv] = LazyResult::PoolDx;
      if (st.padd >= 0) lazy[size_t(st.padd)] = LazyResult::Add;
      continue;
    }
    lazy[st.conv] = LazyResult::ConvDx;
    if (st.conv2 >= 0) lazy[size_t(st.conv2)] = LazyResult::ConvDx;
    if (st.up >= 0) lazy[size_t(st.up)] = LazyResult::Op;
    if (st.kind == BackwardStage::Epi && (st.grad == BackwardStage::FromSkip || st.conv2 >= 0)) lazy[st.add] = LazyResult::Add;
  }

  for (size_t k = 0; k < n_st; ++k) {
    if (S[k].kind == BackwardStage::Epi && S[k].grad == BackwardStage::FromEpi) continue;  // no node of its own
    auto& n = node(k);
    auto r = g.rows_tensor(out[k], cw_r[k]);
    if (S[k].kind == BackwardStage::Dx) {
      // The dX now (its slices' readers may run before the node, which then
      // runs for its dW only: LazyResult::DwOnly).
      if (auto so = n.outputs[0].lock()) adopt_result(so, n.out_meta[0], std::move(r), n.op);
      continue;
    }
    if (S[k].kind == BackwardStage::Sum || S[k].kind == BackwardStage::Up) {
      std::vector<at::Tensor> res;
      res.push_back(std::move(r));
      finish_node(n, std::move(res));
      continue;
    }
    if (S[k].kind == BackwardStage::Epi) {
      // Sums of g and of g times the BatchNorm input, for a per-op
      // BatchNorm backward (as act_backward_by_epilogue gives them).
      auto st = std::make_shared<XdnaChannelStats>();
      for (const auto& sb : sums[k]) {
        std::vector<double> a, b2;
        read_sums(*sb, Grid::bw(cw[k]), a, b2);
        st->grad_sum.insert(st->grad_sum.end(), a.begin(), a.end());
        st->grad_dot.insert(st->grad_dot.end(), b2.begin(), b2.end());
      }
      st->grad_sum.resize(size_t(cw_r[k]));
      st->grad_dot.resize(size_t(cw_r[k]));
      st->grad_source = (dot[k] ? dot[k] : mask[k])->base;
      st->count = double(g.B * g.H * g.W);
      attach_channel_stats(r, std::move(st));
      std::vector<at::Tensor> res;
      res.push_back(std::move(r));
      finish_node(n, std::move(res));
      continue;
    }
    // dgamma[64], dbeta[64] of chunk c at 4096, 4352 of object 2 c + 1 of
    // each block's sum B.
    std::vector<float> dg(size_t(cw[k])), db(size_t(cw[k]));
    for (size_t ib = 0; ib < bbuf[k].size(); ++ib) {
      TORCH_CHECK(shim_bo_sync_from_device(bbuf[k][ib]->bo) == 0, "failed to sync conv chain sums: ", shim_last_error());
      const auto* bs = static_cast<const uint8_t*>(bbuf[k][ib]->ptr);
      for (size_t ch = 0; ch < size_t(Grid::bw(cw[k]) / 64); ++ch) {
        const size_t at = ib * size_t(Grid::bw(cw[k])) + 64 * ch;
        std::memcpy(dg.data() + at, bs + (2 * ch + 1) * kObj + 4096, 64 * sizeof(float));
        std::memcpy(db.data() + at, bs + (2 * ch + 1) * kObj + 4352, 64 * sizeof(float));
      }
    }
    dg.resize(size_t(cw_r[k]));
    db.resize(size_t(cw_r[k]));
    std::vector<at::Tensor> res(3);
    res[0] = std::move(r);
    const auto mask_out = n.inputs[9].toBoolList();
    if (mask_out.get(1) && n.outputs.size() > 1) res[1] = host_result(n.out_meta[1], dg.data());
    if (mask_out.get(2) && n.outputs.size() > 2) res[2] = host_result(n.out_meta[2], db.data());
    finish_node(n, std::move(res));
  }
  g_chain_runs.fetch_add(1, std::memory_order_relaxed);
  g_chain_stages.fetch_add(n_st, std::memory_order_relaxed);
  return true;
}

namespace step_plan {
// A submission as the chain executors' stage lists (links local to it).
int local_index(const Submission& sub, int s) {
  if (s < 0) return -1;
  auto it = std::find(sub.stages.begin(), sub.stages.end(), s);
  return it == sub.stages.end() ? -1 : int(it - sub.stages.begin());
}
ForwardChain forward_chain(const Plan& p, const Submission& sub) {
  ForwardChain c;
  c.program = sub.program;
  for (int k : sub.stages) {
    const auto& st = p.stages[size_t(k)];
    ChainStage cs;
    cs.kind = st.kind == Kind::Conv ? ChainStage::Conv : st.kind == Kind::Bn ? ChainStage::Bn
            : st.kind == Kind::Act ? ChainStage::Act : st.kind == Kind::Pool ? ChainStage::Pool : ChainStage::Add;
    cs.node = size_t(st.node);
    cs.src = local_index(sub, st.src);
    cs.src2 = local_index(sub, st.src2);
    cs.im2col = st.im2col;
    cs.tconv = st.tconv;
    c.stages.push_back(cs);
  }
  return c;
}
BackwardChain backward_chain(const Plan& p, const Submission& sub) {
  BackwardChain c;
  c.program = sub.program;
  for (int k : sub.stages) {
    const auto& st = p.stages[size_t(k)];
    BackwardStage bs;
    bs.kind = st.kind == Kind::Epi ? BackwardStage::Epi : st.kind == Kind::BnB ? BackwardStage::Bn
            : st.kind == Kind::Dx ? BackwardStage::Dx : st.kind == Kind::Up ? BackwardStage::Up : BackwardStage::Sum;
    bs.grad = st.grad == Grad::FromDx ? BackwardStage::FromDx : st.grad == Grad::FromSkip ? BackwardStage::FromSkip
            : st.grad == Grad::FromDx2 ? BackwardStage::FromDx2 : st.grad == Grad::FromPool ? BackwardStage::FromPool
            : st.grad == Grad::FromUp ? BackwardStage::FromUp : st.grad == Grad::FromSlice ? BackwardStage::FromSlice
            : st.grad == Grad::FromEpi ? BackwardStage::FromEpi : st.grad == Grad::FromDxT ? BackwardStage::FromDxT
                                       : BackwardStage::FromOutside;
    bs.conv2 = st.conv2;
    if (st.add >= 0 && (st.grad == Grad::FromPool || st.grad == Grad::FromOutside || (st.grad == Grad::FromDx2 && st.conv2 < 0))) {
      bs.padd = st.add;
    }
    bs.up = st.up;
    bs.c0 = st.c0;
    bs.dx_rows = st.dx_rows;
    bs.node = size_t(st.node);
    if (st.conv >= 0) bs.conv = size_t(st.conv);
    if (st.add >= 0) bs.add = size_t(st.add);
    bs.dz = local_index(sub, st.dz);
    bs.skip = local_index(sub, st.skip);
    bs.src = local_index(sub, st.kind == Kind::BnB ? st.src : -1);
    bs.consumer = local_index(sub, st.consumer);
    c.stages.push_back(bs);
  }
  return c;
}
// "kind#seq ..." (lazy_chain_dry_run).
std::string describe_submission(const Graph& g, const Plan& p, const Submission& sub) {
  const auto& kinds = kKindNames;
  std::string o;
  for (int k : sub.stages) {
    const auto& st = p.stages[size_t(k)];
    o += (o.empty() ? "" : " ") + std::string(kinds[int(st.kind)]) + "#" + std::to_string(g[size_t(st.node)].seq);
  }
  return o;
}
}  // namespace step_plan

// A node a backward chain made unnecessary: its result (a conv backward's dX,
// a skip add's sum) is computed by the node's op only if something reads it
// (a pending host write, dropped unstarted when the tensor dies unread).  A
// conv backward still runs now for its dW / dB.
void run_lazy_result(DeferredNode& n, LazyResult kind) {
  if (kind == LazyResult::DwOnly) {
    const auto mask = n.inputs[9].toBoolList();
    if (!mask.get(1) && !mask.get(2)) return chain_exec::finish_node(n, {});
    n.inputs[9] = c10::IValue(c10::List<bool>({false, mask.get(1), mask.get(2)}));
    struct DwNpu {
      DwNpu() { g_conv_dw_npu = true; }
      ~DwNpu() { g_conv_dw_npu = false; }
    } dw_npu;
    execute_node(n);
    return;
  }
  const auto op = n.op;
  std::vector<c10::IValue> args = n.inputs;
  at::Tensor ref = n.inputs[0].toTensor();
  if (kind == LazyResult::ConvDx) {
    const auto mask = n.inputs[9].toBoolList();
    if (mask.get(1) || mask.get(2)) {
      n.inputs[9] = c10::IValue(c10::List<bool>({false, mask.get(1), mask.get(2)}));
      struct DwNpu {
        DwNpu() { g_conv_dw_npu = true; }
        ~DwNpu() { g_conv_dw_npu = false; }
      } dw_npu;
      execute_node(n);
    }
    args[9] = c10::IValue(c10::List<bool>({true, false, false}));
    ref = args[1].toTensor();  // dX has the input's shape
  }
  if (kind == LazyResult::PoolDx) ref = args[1].toTensor();
  std::vector<c10::SymInt> sizes(ref.sym_sizes().begin(), ref.sym_sizes().end());
  auto dtype = ref.scalar_type();
  if (kind == LazyResult::Op) {
    sizes.assign(n.out_meta[0].sizes.begin(), n.out_meta[0].sizes.end());
    dtype = n.out_meta[0].dtype;
  }
  auto gi = empty_memory_format(sizes, dtype, at::Layout::Strided, c10::Device(kXdnaType, 0), false,
                                at::MemoryFormat::Contiguous);
  auto dst = cpu_alias_unchecked(gi);
  auto job = std::make_shared<DeferredHostJob>([op, args, dst]() mutable {
    torch::jit::Stack stack(args.begin(), args.end());
    op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
    dst.copy_(cpu_alias(stack[0].toTensor()), false);
  });
  set_pending_host_write(gi, job);
  if (kind == LazyResult::ConvDx && n.done) {
    // execute_node gave the dW / dB; output 0 kept its marker.
    if (auto so = n.outputs[0].lock()) adopt_result(so, n.out_meta[0], std::move(gi), n.op);
    return;
  }
  std::vector<at::Tensor> res;
  res.push_back(std::move(gi));
  chain_exec::finish_node(n, std::move(res));
}

// Several roots at once (a full flush): one order, so chains across them match.
void run_deferred_all(const std::vector<std::shared_ptr<DeferredNode>>& roots) {
  std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
  std::vector<std::shared_ptr<DeferredNode>> order, todo;
  std::unordered_set<DeferredNode*> seen;
  for (const auto& r : roots) {
    if (r->done) {
      if (r->error) std::rethrow_exception(r->error);
      continue;
    }
    if (seen.insert(r.get()).second) todo.push_back(r);
  }
  while (!todo.empty()) {
    auto n = std::move(todo.back());
    todo.pop_back();
    auto need = [&](const std::shared_ptr<DeferredNode>& d) {
      if (d && !d->done && seen.insert(d.get()).second) todo.push_back(d);
    };
    for (const auto& d : n->after) need(d);
    for (const auto& iv : n->inputs) {
      for_each_tensor(iv, [&](const at::Tensor& t) {
        if (!is_xdna(t)) return;
        if (auto* marker = marker_of(t.storage().unsafeGetStorageImpl())) need(marker->node);
      });
    }
    for (const auto& ww : n->weak_writes) {
      for (const auto& v : ww.views) {
        if (auto storage = v.storage.lock()) {
          if (auto* marker = marker_of(storage.get())) need(marker->node);
        }
      }
    }
    order.push_back(std::move(n));
  }
  std::sort(order.begin(), order.end(),
            [](const auto& a, const auto& b) { return a->seq < b->seq; });
  if (order.empty()) return;
  g_lg_flushes.fetch_add(1, std::memory_order_relaxed);
  // The step plan's submissions, each run at its start node (its first
  // stage's, or a FromDx2 stage's conv backward before it; the planner put
  // everything it reads before that); their conv and add nodes are then done.
  std::unordered_map<size_t, ForwardChain> chains;
  std::unordered_map<size_t, BackwardChain> bchains;
  // Replay: per graph structure its plan and buffers (ReplayArena).
  struct ReplayEntry {
    step_plan::Plan plan;
    std::unique_ptr<ReplayArena> arena;  // from its second flush
    uint64_t flushes = 0, last = 0;
  };
  constexpr size_t kReplayPlans = 64, kReplayArenas = 4;
  static auto* replays = new std::unordered_map<std::string, ReplayEntry>();  // process lifetime
  static uint64_t clock = 0;
  // Under instruction-memory pressure: the streams of the least recently used
  // other graph's arena (its buffers stay; its submissions re-upload).
  static const bool evictor = [] {
    instr_evictors().push_back([] {
      ReplayEntry* lru = nullptr;
      for (auto& [key, e] : *replays) {
        if (!e.arena || e.arena.get() == g_replay) continue;
        const bool has = std::any_of(e.arena->instr.begin(), e.arena->instr.end(), [](const auto& in) { return in.bo; });
        if (has && (!lru || e.last < lru->last)) lru = &e;
      }
      if (!lru) return false;
      for (auto& in : lru->arena->instr)
        if (in.bo) {
          shim_bo_free(in.bo);
          in.bo = nullptr;
          in.bytes = 0;
        }
      return true;
    });
    return true;
  }();
  (void)evictor;
  ReplayArena* arena = nullptr;
  if (chain_dry_run().on || chain_exec_enabled()) {
    ScopedMappedCpu plan_phase("npu_chain.plan");
    const auto g = step_plan::graph_of(order);
    auto key = step_plan::structure_key(g);
    auto it = replays->find(key);
    if (it == replays->end()) {
      if (replays->size() >= kReplayPlans) {  // the least recently used one out
        auto lru = replays->begin();
        for (auto j = replays->begin(); j != replays->end(); ++j)
          if (j->second.last < lru->second.last) lru = j;
        replays->erase(lru);
      }
      it = replays->emplace(std::move(key), ReplayEntry{step_plan::plan_step(g), nullptr, 0, 0}).first;
    }
    auto& entry = it->second;
    entry.last = ++clock;
    // Only a flush with submissions needs an arena (the small flushes of host
    // reads would push the step's out).
    const bool runs = std::any_of(entry.plan.subs.begin(), entry.plan.subs.end(),
                                  [](const step_plan::Submission& sub) { return !sub.stages.empty(); });
    if (chain_exec_enabled() && runs && ++entry.flushes >= 2) {
      if (!entry.arena) {
        size_t n = 0;
        auto lru = replays->end();
        for (auto j = replays->begin(); j != replays->end(); ++j) {
          if (!j->second.arena) continue;
          ++n;
          if (lru == replays->end() || j->second.last < lru->second.last) lru = j;
        }
        if (n >= kReplayArenas) lru->second.arena.reset();
        entry.arena = std::make_unique<ReplayArena>();
      }
      arena = entry.arena.get();
    }
    const auto& plan = entry.plan;
    for (const auto& sub : plan.subs) {
      if (sub.stages.empty()) continue;
      if (chain_dry_run().on) chain_dry_run().found.push_back(step_plan::describe_submission(g, plan, sub));
      if (lazy_debug()) {
        std::fprintf(stderr, "lazy plan: %s %s\n", sub.program.c_str(), step_plan::describe_submission(g, plan, sub).c_str());
      }
      // The weight-update submission runs inside its optimizer node
      // (adam_engine::run_fused: every planned dW, then the step).
      if (sub.executor == "weight_update") continue;
      if (sub.executor == "fwd") {
        auto c = step_plan::forward_chain(plan, sub);
        chains.emplace(size_t(sub.start), std::move(c));
      } else {
        auto c = step_plan::backward_chain(plan, sub);
        bchains.emplace(size_t(sub.start), std::move(c));
      }
    }
  }
  // This flush's acquires and submissions in the arena (a nested flush has
  // its own; the outer one's resumes after it).
  struct Arena {
    ReplayArena* was = g_replay;
    explicit Arena(ReplayArena* a) {
      if (a) a->next = a->next_instr = 0;
      g_replay = a;
    }
    ~Arena() { g_replay = was; }
  } arena_scope(arena);
  // A flush inside a chain's preparation (a read of a pending input the
  // planner missed) runs its nodes per op, never a chain again.
  thread_local bool in_chain = false;
  std::unordered_map<size_t, LazyResult> lazy;
  for (size_t i = 0; i < order.size(); ++i) {
    if (chain_exec_enabled() && !in_chain) {
      in_chain = true;
      struct Reset {
        ~Reset() { in_chain = false; }
      } reset;
      // As a node's execution: a host read of a chain input then runs only
      // its producer if pending (the planner put those before the chain),
      // never writers recorded later (the optimizer's update of a weight).
      LazyInside inside;
      if (auto it = chains.find(i); it != chains.end()) run_forward_chain(it->second, order);
      if (auto it = bchains.find(i); it != bchains.end()) run_backward_chain(it->second, order, lazy);
    }
    if (auto it = lazy.find(i); it != lazy.end() && !order[i]->done) {
      run_lazy_result(*order[i], it->second);
      continue;
    }
    execute_node(*order[i]);
  }
}

void run_deferred(const std::shared_ptr<DeferredNode>& root) { run_deferred_all({root}); }

// Every recorded node not yet run, in record order.  A node that writes in
// place into a tensor only it still holds would otherwise never run (the
// storage and the node hold each other).
std::vector<std::weak_ptr<DeferredNode>>& lazy_pending() {
  static auto* v = new std::vector<std::weak_ptr<DeferredNode>>();  // under lazy_graph_mutex
  return *v;
}

// Runs every pending node: at .item() and torch.xdna.synchronize(), where
// eager mode would have run them already.
void lazy_flush_all() {
  if (!lazy_graph_enabled() || g_lazy_inside) return;
  std::vector<std::shared_ptr<DeferredNode>> nodes;
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    for (auto& w : lazy_pending()) {
      if (auto n = w.lock(); n && !n->done) nodes.push_back(std::move(n));
    }
    lazy_pending().clear();
  }
  run_deferred_all(nodes);
}

// A program with no sync point (.item(), synchronize()) would keep every
// recorded op and its inputs forever: past this many pending ops all run.
size_t lazy_max_pending() {
  static const size_t limit = [] {
    const char* raw = std::getenv("XDNA_LAZY_GRAPH_MAX_PENDING");
    return raw && *raw ? size_t(std::max(1L, std::atol(raw))) : size_t(8192);
  }();
  return limit;
}

void resolve_deferred_storage(c10::StorageImpl* storage) {
  std::vector<std::shared_ptr<DeferredNode>> need;
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    if (auto* marker = marker_of(storage)) need.push_back(marker->node);
    // Inside an execution the dependency order decides: a pending writer
    // recorded after the running node must not run first.
    if (!g_lazy_inside) {
      if (auto* access = lazy_access_of(storage)) {
        for (const auto& w : access->writers) {
          if (!w->done) need.push_back(w);
        }
      }
    }
  }
  for (const auto& n : need) run_deferred(n);
}

LazyOutputUse lazy_output_use(const char* op, size_t output) {
  LazyOutputUse use;
  const DeferredNode* n = g_lazy_running;
  if (n == nullptr || n->op.schema().name() != op || output >= n->outputs.size()) return use;
  auto storage = n->outputs[output].lock();
  if (!storage) return use;
  // Ops whose XDNA kernels read a conv output kept in rows without unpacking
  // it (stage 4); any other reader unpacks it first.
  static const std::unordered_set<std::string> rows_readers = {
      "aten::native_batch_norm", "aten::native_batch_norm_backward", "aten::leaky_relu",
      "aten::leaky_relu_backward", "aten::relu", "aten::threshold_backward", "aten::add",
      "aten::cat", "aten::clone", "aten::upsample_nearest2d", "aten::upsample_nearest2d_backward",
      "aten::max_pool2d_with_indices", "aten::max_pool2d_with_indices_backward",
      "aten::convolution_overrideable", "aten::convolution_backward_overrideable"};
  std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
  auto* marker = marker_of(storage.get());
  if (marker == nullptr) return use;
  // A conv reads rows only on the NPU 3x3 path; the CPU convs unpack.
  auto npu_conv = [](const DeferredNode& d, size_t weight_arg) {
    if (d.inputs.size() <= weight_arg || !d.inputs[weight_arg].isTensor()) return false;
    const auto& w = d.inputs[weight_arg].toTensor();
    return w.defined() && w.dim() == 4 && w.size(2) == w.size(3) && (w.size(2) == 3 || w.size(2) == 1) &&
        w.size(1) % 64 == 0;
  };
  for (const auto& w : marker->access.readers) {
    auto d = w.lock();
    if (!d || d->done) continue;
    const auto& name = d->op.schema().name();
    use.known = true;
    bool rows = rows_readers.count(name) > 0;
    if (name == "aten::convolution_overrideable") rows = npu_conv(*d, 1);
    if (name == "aten::convolution_backward_overrideable") rows = npu_conv(*d, 2);
    use.plain_reader = use.plain_reader || !rows;
    use.bn_reader = use.bn_reader || name == "aten::native_batch_norm";
  }
  if (!marker->access.writers.empty()) use.known = true;
  if (lazy_debug()) {
    std::string names;
    for (const auto& w : marker->access.readers)
      if (auto d = w.lock(); d && !d->done) names += " " + d->op.schema().name();
    std::fprintf(stderr, "lazy use %s out%zu: known=%d plain=%d bn=%d writers=%zu readers:%s\n", op, output,
                 use.known, use.plain_reader, use.bn_reader, marker->access.writers.size(), names.c_str());
  }
  return use;
}

// Before an eager op reads (or, `write`, writes) `t`: its producer and the
// pending writers of its storage run; for a write also its recorded readers,
// which must see the old bytes.
void resolve_storage_for_access(c10::StorageImpl* storage, bool write,
                                const c10::OperatorHandle& op) {
  bool ran = false;
  for (;;) {
    std::vector<std::shared_ptr<DeferredNode>> need;
    {
      std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
      if (auto* marker = marker_of(storage)) {
        if (!marker->node->done) need.push_back(marker->node);
      }
      if (auto* access = lazy_access_of(storage)) {
        auto& writers = access->writers;
        writers.erase(std::remove_if(writers.begin(), writers.end(),
                                     [](const auto& w) { return w->done && !w->error; }),
                      writers.end());
        need.insert(need.end(), writers.begin(), writers.end());
        if (write) {
          for (const auto& w : access->readers) {
            if (auto n = w.lock(); n && !n->done) need.push_back(std::move(n));
          }
          if (need.empty()) access->readers.clear();
        }
      }
    }
    if (need.empty()) break;
    for (const auto& n : need) run_deferred(n);
    ran = true;
  }
  if (ran) lazy_count(&LazyGraphCounts::flush, op, nullptr);
}

void resolve_for_access(const at::Tensor& t, bool write, const c10::OperatorHandle& op) {
  if (is_xdna(t)) resolve_storage_for_access(t.storage().unsafeGetStorageImpl(), write, op);
}

// Schema facts the interceptor needs, computed once per op.
struct LazyOpInfo {
  const char* ineligible = nullptr;  // why the op never defers (nullptr: it may)
  std::vector<uint8_t> arg_write;    // written in place (`a!`, or known hidden writes)
  std::vector<uint8_t> arg_out;      // written without being read (out=)
  std::vector<uint8_t> arg_view;     // `a`: aliased by a view return, not read
  std::vector<int> ret_alias;        // per return: the written argument it is, or -1
  bool fresh_returns = false;
  // Backend hooks with no meta kernel whose output shapes never depend on the
  // data: they learn from the first run without the meta check.
  bool shape_stable = false;

  // Per argument key (shapes, dtypes, integer arguments).
  struct Entry {
    enum class State { Learn, Ready, Never } state = State::Never;
    const char* why = nullptr;  // Never: the reason
    std::shared_ptr<const std::vector<DeferredOutMeta>> metas;  // Ready
  };
  struct KeyHash {
    size_t operator()(const std::vector<int64_t>& v) const {
      size_t h = v.size();
      for (int64_t x : v) h ^= std::hash<int64_t>()(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return h;
    }
  };
  std::mutex cache_mutex;
  std::unordered_map<std::vector<int64_t>, Entry, KeyHash> entries;
};

std::unique_ptr<LazyOpInfo> make_lazy_op_info(const c10::OperatorHandle& op) {
  auto info = std::make_unique<LazyOpInfo>();
  const auto& schema = op.schema();
  const auto& args = schema.arguments();
  const std::string& name = schema.name();
  info->arg_write.assign(args.size(), 0);
  info->arg_out.assign(args.size(), 0);
  info->arg_view.assign(args.size(), 0);
  for (size_t i = 0; i < args.size(); ++i) {
    if (const auto* alias = args[i].alias_info()) {
      (alias->isWrite() ? info->arg_write : info->arg_view)[i] = 1;
    }
    info->arg_out[i] = args[i].is_out();
  }
  // A view whose schema does not say so (its input is a temporary).
  if (name == "aten::_unsafe_view") info->arg_view[0] = 1;
  // Writes without an annotation: BatchNorm's running statistics, and the
  // destination of _copy_from (which it also returns).
  if (name == "aten::native_batch_norm") info->arg_write[3] = info->arg_write[4] = 1;
  const bool copy_from = name == "aten::_copy_from";
  if (copy_from) info->arg_write[1] = info->arg_out[1] = 1;
  info->shape_stable = name == "aten::convolution_overrideable" ||
      name == "aten::convolution_backward_overrideable" || copy_from;

  auto refuse = [&](const char* why) {
    if (!info->ineligible) info->ineligible = why;
  };
  if (op.hasTag(at::Tag::nondeterministic_seeded)) refuse("random");
  if (op.hasTag(at::Tag::inplace_view)) refuse("metadata");
  if (name == "aten::_local_scalar_dense" || name == "aten::_unsafe_view" ||
      name.find("resize") != std::string::npos || name.rfind("aten::set_", 0) == 0) {
    refuse("special");
  }
  for (const auto& ret : schema.returns()) {
    int alias_arg = -1;
    if (ret.type()->kind() != c10::TypeKind::TensorType) {
      refuse("returns");
    } else if (copy_from) {
      alias_arg = 1;
    } else if (const auto* alias = ret.alias_info()) {
      for (size_t i = 0; i < args.size() && alias->isWrite(); ++i) {
        const auto* a = args[i].alias_info();
        if (a && a->isWrite() && a->beforeSets() == alias->beforeSets() &&
            args[i].type()->kind() == c10::TypeKind::TensorType) {
          alias_arg = int(i);
        }
      }
      if (alias_arg < 0) refuse("returns");
    } else {
      info->fresh_returns = true;
    }
    info->ret_alias.push_back(alias_arg);
  }
  for (const auto& arg : args) {
    const auto type = arg.type()->str();
    if (type.find("Generator") != std::string::npos || type.find("Storage") != std::string::npos ||
        type.find("Stream") != std::string::npos) {
      refuse("argument type");
    }
  }
  return info;
}

LazyOpInfo& lazy_op_info(const c10::OperatorHandle& op) {
  static std::mutex m;
  static auto* map = new std::unordered_map<const c10::FunctionSchema*, std::unique_ptr<LazyOpInfo>>();
  std::lock_guard<std::mutex> guard(m);
  auto& slot = (*map)[&op.schema()];
  if (!slot) slot = make_lazy_op_info(op);
  return *slot;
}

// The shape key of one argument; false if the op must run eagerly.
bool lazy_key_arg(const c10::IValue& iv, std::vector<int64_t>& key, bool& any_xdna,
                  const char*& why) {
  auto key_tensor = [&](const at::Tensor& t) {
    if (!t.defined()) {
      key.push_back(-1);
      return true;
    }
    if (t.device().type() == kXdnaType) {
      if (t.is_conj() || t.is_neg() || t.layout() != at::Layout::Strided) {
        why = "flagged view";
        return false;
      }
      any_xdna = true;
      key.push_back(1);
      key.push_back(int64_t(t.scalar_type()));
      key.push_back(t.dim());
      key.insert(key.end(), t.sizes().begin(), t.sizes().end());
      key.insert(key.end(), t.strides().begin(), t.strides().end());
      return true;
    }
    if (t.device().type() == c10::DeviceType::CPU && t.dim() == 0) {
      key.push_back(2);
      key.push_back(int64_t(t.scalar_type()));
      key.push_back(t.unsafeGetTensorImpl()->is_wrapped_number());
      return true;
    }
    why = "cpu tensor";
    return false;
  };
  if (iv.isTensor()) return key_tensor(iv.toTensor());
  if (iv.isNone()) {
    key.push_back(4);
    return true;
  }
  if (iv.isDevice()) {
    if (iv.toDevice().type() != kXdnaType) {
      why = "device";
      return false;
    }
    key.push_back(3);
    return true;
  }
  // Shapes may depend on integers and flags, never on float values.
  if (iv.isInt()) {
    key.push_back(5);
    key.push_back(iv.toInt());
    return true;
  }
  if (iv.isSymInt()) {
    auto v = iv.toSymInt().maybe_as_int();
    if (!v) {
      why = "symbolic";
      return false;
    }
    key.push_back(5);
    key.push_back(*v);
    return true;
  }
  if (iv.isBool()) {
    key.push_back(6);
    key.push_back(iv.toBool());
    return true;
  }
  if (iv.isDouble()) {
    key.push_back(7);
    return true;
  }
  if (iv.isComplexDouble()) {
    key.push_back(8);
    return true;
  }
  if (iv.isString()) {
    key.push_back(10);
    key.push_back(int64_t(std::hash<std::string>()(iv.toStringRef())));
    return true;
  }
  if (iv.isList()) {
    const auto list = iv.toListRef();
    key.push_back(9);
    key.push_back(int64_t(list.size()));
    for (const auto& e : list) {
      if (!lazy_key_arg(e, key, any_xdna, why)) return false;
    }
    return true;
  }
  why = "argument";
  return false;
}

// An argument as the meta kernel takes it: tensors become meta tensors of the
// same layout, an xdna device becomes the meta device.
c10::IValue lazy_meta_arg(const c10::IValue& iv) {
  auto meta_tensor = [](const at::Tensor& t) -> at::Tensor {
    if (!t.defined()) return t;
    // CPU 0-dim scalars stay as they are: they mix with any device, and Python
    // meta kernels turn wrapped numbers back into Python scalars (CPU only).
    if (t.device().type() != kXdnaType) return t;
    auto opts = at::TensorOptions().dtype(t.scalar_type()).device(c10::kMeta);
    return at::empty_strided(t.sizes(), t.strides(), opts);
  };
  if (iv.isTensor()) return meta_tensor(iv.toTensor());
  if (iv.isDevice()) return c10::IValue(c10::Device(c10::kMeta));
  if (iv.isTensorList()) {
    c10::List<at::Tensor> out;
    for (const at::Tensor t : iv.toTensorList()) out.push_back(meta_tensor(t));
    return out;
  }
  if (iv.isList()) {
    auto list = iv.toList();
    bool has_tensor = false;
    for (const auto& e : list) has_tensor = has_tensor || static_cast<c10::IValue>(e).isTensor();
    if (!has_tensor) return iv;
    c10::impl::GenericList out(list.elementType());
    for (const auto& e : list) out.push_back(lazy_meta_arg(e));
    return out;
  }
  return iv;
}

// First sight of an argument key: the meta kernel must accept it (shapes do
// not depend on the data) and must not resize a written argument.
LazyOpInfo::Entry lazy_meta_check(const c10::OperatorHandle& op, const LazyOpInfo& info,
                                  const torch::jit::Stack& stack, size_t base) {
  using State = LazyOpInfo::Entry::State;
  LazyOpInfo::Entry entry;
  if (info.shape_stable) {
    entry.state = State::Learn;
    return entry;
  }
  g_lg_meta_calls.fetch_add(1, std::memory_order_relaxed);
  try {
    LazyInside inside;
    torch::jit::Stack ms;
    for (size_t i = base; i < stack.size(); ++i) ms.push_back(lazy_meta_arg(stack[i]));
    const std::vector<c10::IValue> meta_args(ms.begin(), ms.end());
    op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::Meta), &ms);
    for (size_t i = 0; i < meta_args.size(); ++i) {
      if (!info.arg_write[i]) continue;
      bool same = true;
      auto before = stack[base + i];
      auto after = meta_args[i];
      if (before.isTensor() && after.isTensor() && before.toTensor().defined()) {
        same = before.toTensor().sizes().equals(after.toTensor().sizes());
      }
      if (!same) {
        entry.why = "resizes";
        return entry;
      }
    }
    entry.state = State::Learn;
  } catch (const std::exception& e) {
    if (lazy_debug()) std::fprintf(stderr, "lazy meta %s: %.300s\n", op.schema().name().c_str(), e.what());
    entry.why = "no meta shape";  // no meta kernel, or one that needs the data
  }
  return entry;
}

// The decision for one call: deferred, or eager (then `learn` asks the caller
// to report the returns, which fixes the output shapes for this key).
struct LazyDecision {
  bool deferred = false;
  LazyOpInfo* info = nullptr;
  std::optional<std::vector<int64_t>> learn;
  // Write epochs of the arguments the schema says are only read, taken before
  // the learning run (lazy_learn_begin).
  std::vector<std::pair<c10::intrusive_ptr<c10::StorageImpl>, uint64_t>> read_epochs;
};

// An argument as it is at the call: a recorded op must not see later changes
// of the caller's tensor object (`param.data = ...`, set_, in-place metadata
// ops), only of its storage contents, which the ordering edges cover.  XDNA
// tensors become a new view of the same storage; CPU scalars are copied.
c10::IValue lazy_snapshot(const c10::IValue& iv) {
  auto snap = [](const at::Tensor& t) -> at::Tensor {
    if (!t.defined()) return t;
    if (t.device().type() != kXdnaType) {
      LazyInside inside;
      auto c = t.clone();
      c.unsafeGetTensorImpl()->set_wrapped_number(t.unsafeGetTensorImpl()->is_wrapped_number());
      return c;
    }
    auto v = tensor_on_storage(
        c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(t.storage().unsafeGetStorageImpl()),
        t.sizes(), t.strides(), t.storage_offset(), t.scalar_type(),
        t.is_inference() ? 0 : t._version());
    // Kernels read it: the conv forward keeps a packed input for the NPU dW
    // only when the weight requires grad.
    if (t.requires_grad()) v.set_requires_grad(true);
    return v;
  };
  if (iv.isTensor()) return snap(iv.toTensor());
  if (iv.isTensorList()) {
    c10::List<at::Tensor> out;
    for (const at::Tensor t : iv.toTensorList()) out.push_back(snap(t));
    return out;
  }
  if (iv.isList()) {
    auto list = iv.toList();
    bool has_tensor = false;
    for (const auto& e : list) has_tensor = has_tensor || static_cast<c10::IValue>(e).isTensor();
    if (!has_tensor) return iv;
    c10::impl::GenericList out(list.elementType());
    for (const auto& e : list) out.push_back(lazy_snapshot(e));
    return out;
  }
  return iv;
}

// Records op(stack args) and replaces the arguments with its returns.
// Returns deferred == false, with the stack untouched, if the op must run now.
LazyDecision lazy_try_defer(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  using State = LazyOpInfo::Entry::State;
  LazyDecision decision;
  auto& info = lazy_op_info(op);
  decision.info = &info;
  const char* why = info.ineligible;
  const size_t n = op.schema().arguments().size();
  const size_t base = stack->size() - n;
  std::vector<int64_t> key;
  if (why == nullptr) {
    key.reserve(32);
    bool any_xdna = false;
    for (size_t i = base; i < stack->size() && why == nullptr; ++i) {
      if (!lazy_key_arg((*stack)[i], key, any_xdna, why) && why == nullptr) why = "argument";
      // Only xdna storages track pending writes (a CPU scalar is read only).
      if (why == nullptr && info.arg_write[i - base]) {
        for_each_tensor((*stack)[i], [&](const at::Tensor& t) {
          if (t.defined() && !is_xdna(t)) why = "writes a cpu tensor";
        });
      }
    }
    if (why == nullptr && !any_xdna) why = "no xdna tensor";
  }
  std::shared_ptr<const std::vector<DeferredOutMeta>> metas;
  if (why == nullptr) {
    LazyOpInfo::Entry entry;
    bool known = false;
    {
      std::lock_guard<std::mutex> guard(info.cache_mutex);
      auto it = info.entries.find(key);
      if (it != info.entries.end()) {
        entry = it->second;
        known = true;
      }
    }
    if (!known) {
      entry = lazy_meta_check(op, info, *stack, base);
      std::lock_guard<std::mutex> guard(info.cache_mutex);
      info.entries.emplace(key, entry);
    }
    if (entry.state == State::Never) {
      why = entry.why;
    } else if (entry.state == State::Learn) {
      why = "learning shapes";
      decision.learn = std::move(key);
    } else {
      metas = entry.metas;
    }
  }
  if (why != nullptr) {
    if (lazy_debug()) std::fprintf(stderr, "lazy eager %s.%s (%s)\n", op.schema().name().c_str(), op.schema().overload_name().c_str(), why);
    g_lg_eager.fetch_add(1, std::memory_order_relaxed);
    lazy_count(&LazyGraphCounts::eager, op, why);
    return decision;
  }

  bool flush_now = false;
  auto node = std::make_shared<DeferredNode>(op);
  const std::vector<c10::IValue> args(stack->begin() + base, stack->end());
  node->inputs.reserve(n);
  for (const auto& iv : args) node->inputs.push_back(lazy_snapshot(iv));
  node->out_meta = *metas;
  node->grad_mode = c10::GradMode::is_enabled();
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    node->seq = ++g_lg_seq;
    auto& pending = lazy_pending();
    if (pending.size() >= 4096 && (pending.size() & 1023) == 0) {
      pending.erase(std::remove_if(pending.begin(), pending.end(),
                                   [](const auto& w) {
                                     auto p = w.lock();
                                     return !p || p->done;
                                   }),
                    pending.end());
    }
    pending.push_back(node);
    flush_now = pending.size() > lazy_max_pending();
    auto add_after = [&](const std::shared_ptr<DeferredNode>& d) {
      if (d && d != node && !d->done) node->after.push_back(d);
    };
    // Reads first: they wait for the pending writers.
    for (size_t i = 0; i < n; ++i) {
      if (info.arg_write[i] || info.arg_view[i]) continue;
      for_each_tensor(node->inputs[i], [&](const at::Tensor& t) {
        if (!is_xdna(t)) return;
        if (auto* access = lazy_access_of(t.storage().unsafeGetStorageImpl())) {
          for (const auto& w : access->writers) add_after(w);
          access->readers.push_back(node);
          prune_readers(access->readers);
        }
      });
    }
    // Writes wait for every earlier reader and writer, then are the pending
    // writer of that storage.
    for (size_t i = 0; i < n; ++i) {
      if (!info.arg_write[i]) continue;
      for_each_tensor(node->inputs[i], [&](const at::Tensor& t) {
        if (!is_xdna(t)) return;
        if (auto* access = lazy_access_of(t.storage().unsafeGetStorageImpl())) {
          for (const auto& w : access->readers) add_after(w.lock());
          for (const auto& w : access->writers) add_after(w);
          access->readers.clear();
          access->writers.assign(1, node);
        }
      });
    }
  }
  stack->resize(base);
  for (const auto& m : node->out_meta) {
    if (m.alias_arg >= 0) {
      // The caller's own tensor (`x.add_(1) is x`).
      node->outputs.emplace_back(c10::intrusive_ptr<c10::StorageImpl>());
      stack->push_back(args[m.alias_arg]);
      continue;
    }
    if (!m.defined) {
      node->outputs.emplace_back(c10::intrusive_ptr<c10::StorageImpl>());
      stack->emplace_back(at::Tensor());
      continue;
    }
    const auto item = c10::elementSize(m.dtype);
    const size_t nbytes = at::detail::computeStorageNbytes(m.sizes, m.strides, item);
    auto* marker = new DeferredMarker();
    marker->node = node;
    auto storage = c10::make_intrusive<c10::StorageImpl>(
        c10::StorageImpl::use_byte_size_t(), nbytes,
        at::DataPtr(nullptr, marker, &deferred_marker_deleter, c10::Device(kXdnaType, 0)),
        &g_xdna_allocator, /*resizable=*/true);
    node->outputs.emplace_back(storage);
    auto impl = c10::make_intrusive<c10::TensorImpl>(
        c10::Storage(std::move(storage)), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
        caffe2::TypeMeta::fromScalarType(m.dtype));
    impl->set_sizes_and_strides(m.sizes, m.strides);
    stack->emplace_back(at::Tensor(std::move(impl)));
  }
  // Outputs (out=) are held weakly; in-place targets are also read, so the
  // node keeps them (the full flush in lazy_flush_all bounds that cycle).
  for (size_t i = 0; i < n; ++i) {
    if (!info.arg_out[i] || node->inputs[i].isNone()) continue;
    DeferredNode::WeakWrite ww;
    ww.arg = i;
    ww.list = !node->inputs[i].isTensor();
    for_each_tensor(node->inputs[i], [&](const at::Tensor& t) {
      DeferredNode::WeakView v;
      if (t.defined()) {
        v.defined = true;
        v.storage = t.storage().getWeakStorageImpl();
        v.sizes = t.sizes().vec();
        v.strides = t.strides().vec();
        v.offset = t.storage_offset();
        v.dtype = t.scalar_type();
      }
      ww.views.push_back(std::move(v));
    });
    node->weak_writes.push_back(std::move(ww));
    node->inputs[i] = c10::IValue();
  }
  if (lazy_debug()) std::fprintf(stderr, "lazy record #%lu %s.%s after=%zu\n", (unsigned long)node->seq, op.schema().name().c_str(), op.schema().overload_name().c_str(), node->after.size());
  g_lg_recorded.fetch_add(1, std::memory_order_relaxed);
  decision.deferred = true;
  if (flush_now) lazy_flush_all();
  return decision;
}

// Before the learning run (arguments resolved): the write epochs of the
// storages the op should only read.
void lazy_learn_begin(LazyDecision& decision, const c10::OperatorHandle& op,
                      const torch::jit::Stack& stack) {
  if (!decision.learn) return;
  const auto& info = *decision.info;
  const size_t n = op.schema().arguments().size();
  const size_t base = stack.size() - n;
  std::unordered_set<c10::StorageImpl*> written;
  for (size_t i = 0; i < n; ++i) {
    if (!info.arg_write[i]) continue;
    for_each_tensor(stack[base + i], [&](const at::Tensor& t) {
      if (is_xdna(t)) written.insert(t.storage().unsafeGetStorageImpl());
    });
  }
  for (size_t i = 0; i < n; ++i) {
    if (info.arg_write[i]) continue;
    for_each_tensor(stack[base + i], [&](const at::Tensor& t) {
      if (!is_xdna(t)) return;
      auto* storage = t.storage().unsafeGetStorageImpl();
      auto* allocation = xdna_allocation_of(storage);
      if (allocation == nullptr || written.count(storage)) return;
      decision.read_epochs.emplace_back(
          c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(storage), allocation->write_epoch.load());
    });
  }
}

// After an eager run that `decision` asked to learn from: the returns' shapes
// become the recorded shapes for this argument key.  An argument the schema
// calls read-only but the run wrote (a hidden write) keeps the op eager.
void lazy_learn(const LazyDecision& decision, const std::vector<at::Tensor>& returns) {
  if (!decision.learn) return;
  auto& info = *decision.info;
  LazyOpInfo::Entry entry;
  auto metas = std::make_shared<std::vector<DeferredOutMeta>>();
  entry.state = LazyOpInfo::Entry::State::Ready;
  if (returns.size() != info.ret_alias.size()) {
    entry.state = LazyOpInfo::Entry::State::Never;
    entry.why = "returns";
  }
  for (const auto& [storage, epoch] : decision.read_epochs) {
    auto* allocation = xdna_allocation_of(storage.get());
    if (allocation == nullptr || allocation->write_epoch.load() != epoch) {
      entry.state = LazyOpInfo::Entry::State::Never;
      entry.why = "hidden write";
    }
  }
  for (size_t j = 0; j < returns.size() && entry.why == nullptr; ++j) {
    DeferredOutMeta m;
    m.alias_arg = info.ret_alias[j];
    const auto& r = returns[j];
    if (m.alias_arg < 0 && r.defined()) {
      if (!is_xdna(r) || r.is_conj() || r.is_neg()) {
        entry.state = LazyOpInfo::Entry::State::Never;
        entry.why = "result off device";
        break;
      }
      m.defined = true;
      m.sizes = r.sizes().vec();
      m.strides = r.strides().vec();
      m.dtype = r.scalar_type();
    }
    metas->push_back(std::move(m));
  }
  if (entry.state == LazyOpInfo::Entry::State::Ready) entry.metas = std::move(metas);
  g_lg_learned.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> guard(info.cache_mutex);
  info.entries[*decision.learn] = std::move(entry);
}

// Eager path: the arguments' recorded producers and pending writers run
// first, and for written arguments also their recorded readers.  View sources
// are left alone.
void lazy_prepare_eager(const c10::OperatorHandle& op, const torch::jit::Stack& stack) {
  auto& info = lazy_op_info(op);
  if (op.schema().name() == "aten::_local_scalar_dense") lazy_flush_all();
  const size_t n = op.schema().arguments().size();
  const size_t base = stack.size() - n;
  for (size_t i = 0; i < n; ++i) {
    if (info.arg_view[i]) continue;
    const auto& iv = stack[base + i];
    // A storage argument (set_) may be grown or rebound: written.
    if (iv.isStorage()) {
      const auto& storage = iv.toStorage();
      if (storage.device_type() == kXdnaType)
        resolve_storage_for_access(storage.unsafeGetStorageImpl(), true, op);
      continue;
    }
    for_each_tensor(iv, [&](const at::Tensor& t) {
      resolve_for_access(t, info.arg_write[i] != 0, op);
    });
  }
}

c10::OperatorHandle lazy_find_op(const char* qualified) {
  std::string s(qualified);
  const auto dot = s.find('.');
  const std::string name = "aten::" + s.substr(0, dot);
  const std::string overload = dot == std::string::npos ? "" : s.substr(dot + 1);
  return c10::Dispatcher::singleton().findSchemaOrThrow(name.c_str(), overload.c_str());
}

template <size_t N>
struct OpLiteral {
  char s[N];
  constexpr OpLiteral(const char (&v)[N]) {
    for (size_t i = 0; i < N; ++i) s[i] = v[i];
  }
};

// The returns of an unboxed kernel, for lazy_learn.
template <class R>
std::vector<at::Tensor> lazy_returns_of(const R& r) {
  if constexpr (std::is_same_v<std::decay_t<R>, at::Tensor>) {
    return {r};
  } else if constexpr (c10::guts::is_instantiation_of<std::tuple, std::decay_t<R>>::value) {
    std::vector<at::Tensor> out;
    std::apply([&](const auto&... t) { (out.push_back(t), ...); }, r);
    return out;
  } else {
    return {};
  }
}

// The argument a deferred in-place or out= kernel returns by reference.
template <class Ret, class... Args>
Ret lazy_alias_return(int index, Args&... args) {
  using Ptr = std::add_pointer_t<std::remove_reference_t<Ret>>;
  Ptr out = nullptr;
  int i = 0;
  auto pick = [&](auto& a) {
    if constexpr (std::is_convertible_v<decltype(&a), Ptr>) {
      if (i == index) out = &a;
    }
    ++i;
  };
  (pick(args), ...);
  TORCH_INTERNAL_ASSERT(out != nullptr, "XDNA lazy graph: aliased return not found");
  return *out;
}

// An XDNA kernel behind the lazy graph interceptor.  With the graph off it is
// the kernel itself plus one branch.
template <OpLiteral Name, auto Fn>
struct LazyKernel;

template <OpLiteral Name, class Ret, class... Args, Ret (*Fn)(Args...)>
struct LazyKernel<Name, Fn> {
  static Ret call(Args... args) {
    if (!lazy_graph_enabled() || g_lazy_inside) return Fn(args...);
    static const c10::OperatorHandle op = lazy_find_op(Name.s);
    auto stack = c10::impl::boxArgs<Args...>(args...);
    auto decision = lazy_try_defer(op, &stack);
    if (decision.deferred) {
      if constexpr (std::is_reference_v<Ret>) {
        return lazy_alias_return<Ret>(decision.info->ret_alias.at(0), args...);
      } else {
        return c10::impl::PopResult<Ret>::call(stack);
      }
    }
    lazy_prepare_eager(op, stack);
    lazy_learn_begin(decision, op, stack);
    LazyInside inside;
    if constexpr (std::is_reference_v<Ret>) {
      decltype(auto) r = Fn(args...);
      lazy_learn(decision, std::vector<at::Tensor>(decision.info->ret_alias.size()));
      return r;
    } else {
      Ret r = Fn(args...);
      lazy_learn(decision, lazy_returns_of(r));
      return r;
    }
  }
};

} // namespace

REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_xdna_allocator)
C10_REGISTER_GUARD_IMPL(PrivateUse1, XdnaGuardImpl)

// Kernels behind the lazy graph interceptor (factories and pure view kernels
// stay direct: they never read or write data).
#define XDNA_LAZY_FN(name, fn) TORCH_FN((LazyKernel<name, &fn>::call))

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", TORCH_FN(empty_memory_format));
  m.impl("empty_strided", TORCH_FN(empty_strided));
  m.impl("as_strided", TORCH_FN(as_strided_xdna));
  m.impl("_reshape_alias", TORCH_FN(reshape_alias_xdna));
  m.impl("view", TORCH_FN(view_xdna));
  m.impl("unfold", TORCH_FN(at::native::unfold));
  // Real views of complex storage (and back): the CPU fallback would hand back a
  // copy, and in-place updates through it (Adam on complex parameters) were lost.
  m.impl("view_as_real", TORCH_FN(at::native::view_as_real));
  m.impl("view_as_complex", TORCH_FN(at::native::view_as_complex));
  m.impl("resize_", XDNA_LAZY_FN("resize_", resize_xdna_));
  m.impl("set_.source_Storage", XDNA_LAZY_FN("set_.source_Storage", set_source_storage_xdna_));
  m.impl("set_.source_Storage_storage_offset", XDNA_LAZY_FN("set_.source_Storage_storage_offset", set_storage_xdna_));
  m.impl("set_.source_Tensor", XDNA_LAZY_FN("set_.source_Tensor", set_source_tensor_xdna_));
  m.impl("set_", XDNA_LAZY_FN("set_", set_empty_xdna_));
  m.impl("mm", XDNA_LAZY_FN("mm", mm_xdna));
  m.impl("avg_pool3d", XDNA_LAZY_FN("avg_pool3d", avg_pool3d_xdna));
  m.impl("avg_pool3d_backward", XDNA_LAZY_FN("avg_pool3d_backward", avg_pool3d_backward_xdna));
  m.impl("_conj", TORCH_FN(conj_xdna));
  m.impl("_neg_view", TORCH_FN(neg_view_xdna));
  m.impl("leaky_relu", XDNA_LAZY_FN("leaky_relu", leaky_relu_xdna));
  m.impl("leaky_relu_backward", XDNA_LAZY_FN("leaky_relu_backward", leaky_relu_backward_xdna));
  m.impl("add.Tensor", XDNA_LAZY_FN("add.Tensor", add_tensor_xdna));
  m.impl("add_.Tensor", XDNA_LAZY_FN("add_.Tensor", add__xdna));
  m.impl("relu", XDNA_LAZY_FN("relu", relu_xdna));
  m.impl("relu_", XDNA_LAZY_FN("relu_", relu__xdna));
  m.impl("threshold_backward", XDNA_LAZY_FN("threshold_backward", threshold_backward_xdna));
  m.impl("clone", XDNA_LAZY_FN("clone", clone_xdna));
  m.impl("add.out", XDNA_LAZY_FN("add.out", add_out_xdna));
  m.impl("mul.out", XDNA_LAZY_FN("mul.out", mul_out_xdna));
  m.impl("div.out", XDNA_LAZY_FN("div.out", div_out_xdna));
  m.impl("sqrt.out", XDNA_LAZY_FN("sqrt.out", sqrt_out_xdna));
  m.impl("addcmul.out", XDNA_LAZY_FN("addcmul.out", addcmul_out_xdna));
  m.impl("addcdiv.out", XDNA_LAZY_FN("addcdiv.out", addcdiv_out_xdna));
  m.impl("lerp.Scalar_out", XDNA_LAZY_FN("lerp.Scalar_out", lerp_scalar_out_xdna));
  m.impl("sigmoid.out", XDNA_LAZY_FN("sigmoid.out", sigmoid_out_xdna));
  m.impl("sub.out", XDNA_LAZY_FN("sub.out", sub_out_xdna));
  m.impl("mse_loss", XDNA_LAZY_FN("mse_loss", mse_loss_xdna));
  m.impl("smooth_l1_loss", XDNA_LAZY_FN("smooth_l1_loss", smooth_l1_loss_xdna));
  m.impl("addmm.out", XDNA_LAZY_FN("addmm.out", addmm_out_xdna));
  m.impl("bmm.out", XDNA_LAZY_FN("bmm.out", bmm_out_xdna));
  m.impl("cat", XDNA_LAZY_FN("cat", cat_xdna));
  m.impl("pow.Tensor_Scalar_out", XDNA_LAZY_FN("pow.Tensor_Scalar_out", pow_scalar_out_xdna));
  m.impl("sum", XDNA_LAZY_FN("sum", sum_xdna));
  m.impl("mean", XDNA_LAZY_FN("mean", mean_xdna));
  m.impl("upsample_nearest2d", XDNA_LAZY_FN("upsample_nearest2d", upsample_nearest2d_xdna));
  m.impl("max_pool2d_with_indices", XDNA_LAZY_FN("max_pool2d_with_indices", max_pool2d_with_indices_xdna));
  m.impl("max_pool2d_with_indices_backward",
         XDNA_LAZY_FN("max_pool2d_with_indices_backward", max_pool2d_with_indices_backward_xdna));
  m.impl("native_batch_norm", XDNA_LAZY_FN("native_batch_norm", native_batch_norm_xdna));
  m.impl("native_batch_norm_backward", XDNA_LAZY_FN("native_batch_norm_backward", native_batch_norm_backward_xdna));
  m.impl("upsample_nearest2d_backward", XDNA_LAZY_FN("upsample_nearest2d_backward", upsample_nearest2d_backward_xdna));
  m.impl("_copy_from", XDNA_LAZY_FN("_copy_from", copy_from));
  m.impl("_copy_from_and_resize", XDNA_LAZY_FN("_copy_from_and_resize", copy_from_and_resize));
  m.impl("convolution_overrideable", XDNA_LAZY_FN("convolution_overrideable", convolution_overrideable_xdna));
  m.impl("convolution_backward_overrideable", XDNA_LAZY_FN("convolution_backward_overrideable", convolution_backward_overrideable_xdna));
  m.impl("_thnn_fused_lstm_cell", XDNA_LAZY_FN("_thnn_fused_lstm_cell", fused_lstm_cell_xdna));
  m.impl("_thnn_fused_lstm_cell_backward_impl", XDNA_LAZY_FN("_thnn_fused_lstm_cell_backward_impl", fused_lstm_cell_backward_xdna));
  m.impl("_thnn_fused_gru_cell", XDNA_LAZY_FN("_thnn_fused_gru_cell", fused_gru_cell_xdna));
  m.impl("_thnn_fused_gru_cell_backward", XDNA_LAZY_FN("_thnn_fused_gru_cell_backward", fused_gru_cell_backward_xdna));
}

struct FallbackStat {
  uint64_t calls = 0;
  uint64_t total_ns = 0;
};

std::mutex& fallback_stats_mutex() {
  static auto* value = new std::mutex();
  return *value;
}

std::unordered_map<std::string, FallbackStat>& fallback_stats_map() {
  static auto* value =
      new std::unordered_map<std::string, FallbackStat>();
  return *value;
}

bool profile_fallbacks() {
  static const bool enabled = []() {
    const char* raw = std::getenv("XDNA_PROFILE_FALLBACK");
    return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
  }();
  return enabled;
}

bool schema_type_has_tensor(const c10::TypePtr& type) {
  if (type->kind() == c10::TypeKind::TensorType) return true;
  for (const auto& contained : type->containedTypes()) {
    if (schema_type_has_tensor(contained)) return true;
  }
  return false;
}

// XDNA storage is host-mapped XRT memory, so an operator without an XDNA
// kernel can run its CPU kernel directly on CPU aliases of the XDNA
// arguments.  at::native::cpu_fallback instead copies every input to CPU and
// every output back (about half of the VGG-loss time in style
// transfer).  Returns false, with the stack untouched, for anything this
// cannot express: view returns, device/factory arguments, non-Tensor
// containers of tensors.
bool zero_copy_cpu_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  const auto& schema = op.schema();
  const auto& args = schema.arguments();
  const auto& rets = schema.returns();
  for (const auto& ret : rets) {
    if (ret.alias_info() && !ret.alias_info()->isWrite()) return false;
    if (schema_type_has_tensor(ret.type()) &&
        ret.type()->kind() != c10::TypeKind::TensorType) {
      return false;
    }
  }

  const size_t n = args.size();
  TORCH_INTERNAL_ASSERT(stack->size() >= n);
  const size_t base = stack->size() - n;
  bool any_xdna = false;
  for (size_t i = 0; i < n; ++i) {
    const auto& iv = (*stack)[base + i];
    if (iv.isDevice()) return false;
    if (iv.isTensor()) {
      const auto& t = iv.toTensor();
      if (!t.defined() || t.device().type() != kXdnaType) continue;
      any_xdna = true;
      const auto* alias = args[i].alias_info();
      // A CPU kernel cannot resize a non-owning alias; let the copying
      // fallback handle out= tensors that still need their real shape.
      if (alias && alias->isWrite() && t.numel() == 0) return false;
    } else if (iv.isTensorList()) {
      for (const at::Tensor t : iv.toTensorList()) {
        if (t.defined() && t.device().type() == kXdnaType) any_xdna = true;
      }
    } else if (iv.isList()) {
      for (const auto& e : iv.toListRef()) {
        if (e.isTensor()) return false;
      }
    }
  }
  if (!any_xdna) return false;

  // Keep the original arguments: they own the XRT storage behind the
  // non-owning aliases, and they are restored if the CPU kernel throws.
  std::vector<c10::IValue> originals(stack->begin() + base, stack->end());
  std::vector<std::pair<at::Tensor, at::Tensor>> written;  // {cpu, xdna}
  for (size_t i = 0; i < n; ++i) {
    auto& iv = (*stack)[base + i];
    const auto* alias = args[i].alias_info();
    const bool is_write = alias && alias->isWrite();
    if (iv.isTensor()) {
      const auto t = iv.toTensor();
      if (!t.defined() || t.device().type() != kXdnaType) continue;
      auto cpu = cpu_alias(t);
      if (is_write) written.emplace_back(cpu, t);
      iv = c10::IValue(cpu);
    } else if (iv.isTensorList()) {
      auto list = iv.toTensorList();
      c10::List<at::Tensor> cpu_list;
      cpu_list.reserve(list.size());
      for (const at::Tensor t : list) {
        if (t.defined() && t.device().type() == kXdnaType) {
          auto cpu = cpu_alias(t);
          if (is_write) written.emplace_back(cpu, t);
          cpu_list.push_back(cpu);
        } else {
          cpu_list.push_back(t);
        }
      }
      iv = c10::IValue(cpu_list);
    }
  }

  try {
    AdoptHostAllocations adopt;
    op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::CPU), stack);
  } catch (const c10::Error& e) {
    stack->resize(base);
    stack->insert(stack->end(), originals.begin(), originals.end());
    // The copying fallback retries only the out= resize of a non-owning
    // alias, which fails before the kernel writes anything.  Any other error
    // is final: retrying would run the op twice (RNG draws, partial writes).
    if (std::strstr(e.what(), "not resizable") == nullptr) throw;
    return false;
  }

  for (const auto& [cpu, xdna] : written) {
    // The kernel saw a non-owning alias, so metadata changes landed there.
    // Shape changes inside the same bytes (out= shrinking) belong to the
    // XDNA tensor; moving to other storage or offset cannot be mirrored.
    TORCH_CHECK(
        cpu.const_data_ptr() == xdna.const_data_ptr(),
        "XDNA CPU fallback: an in-place operation changed the storage or "
        "storage offset of a tensor, which is not supported");
    if (!cpu.sizes().equals(xdna.sizes()) ||
        !cpu.strides().equals(xdna.strides())) {
      xdna.unsafeGetTensorImpl()->set_sizes_and_strides(
          cpu.sizes(), cpu.strides());
    }
    mark_host_dirty(xdna);
  }

  const size_t r = rets.size();
  TORCH_INTERNAL_ASSERT(stack->size() >= r);
  for (size_t j = 0; j < r; ++j) {
    auto& iv = (*stack)[stack->size() - r + j];
    if (!iv.isTensor()) continue;
    const auto t = iv.toTensor();
    if (!t.defined() || t.device().type() != c10::DeviceType::CPU) continue;
    bool mapped = false;
    for (const auto& [cpu, xdna] : written) {
      if (t.is_same(cpu)) {
        iv = c10::IValue(xdna);
        mapped = true;
        break;
      }
    }
    if (mapped) continue;
    if (auto adopted = adopt_host_tensor(t)) {
      iv = c10::IValue(*adopted);
      continue;
    }
    const bool dense = t.is_non_overlapping_and_dense();
    auto out = empty_strided(
        t.sym_sizes(),
        dense ? t.sym_strides()
              : c10::SymIntArrayRef(c10::fromIntArrayRefSlow(
                    c10::contiguous_strides(t.sizes()))),
        t.scalar_type(),
        at::Layout::Strided,
        c10::Device(kXdnaType, 0),
        false);
    cpu_alias_unchecked(out).copy_(t);
    mark_host_dirty(out);
    iv = c10::IValue(out);
  }
  return true;
}

void run_cpu_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  static const bool zero_copy = []() {
    const char* raw = std::getenv("XDNA_ZERO_COPY_FALLBACK");
    return raw == nullptr || std::strcmp(raw, "0") != 0;
  }();
  if (zero_copy && zero_copy_cpu_fallback(op, stack)) return;
  at::native::cpu_fallback(op, stack, false, c10::DispatchKey::CPU);
}

void xdna_cpu_fallback_run(const c10::OperatorHandle& op, torch::jit::Stack* stack);

void xdna_cpu_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  std::optional<LazyDecision> lazy;
  if (lazy_graph_enabled() && !g_lazy_inside) {
    lazy = lazy_try_defer(op, stack);
    if (lazy->deferred) return;
    lazy_prepare_eager(op, *stack);
    lazy_learn_begin(*lazy, op, *stack);
  }
  LazyInside inside;
  struct LearnReturns {
    const std::optional<LazyDecision>& lazy;
    const c10::OperatorHandle& op;
    torch::jit::Stack* stack;
    void report() const {
      if (!lazy || !lazy->learn) return;
      const size_t r = op.schema().returns().size();
      std::vector<at::Tensor> returns;
      for (size_t j = stack->size() - r; j < stack->size(); ++j) {
        returns.push_back((*stack)[j].isTensor() ? (*stack)[j].toTensor() : at::Tensor());
      }
      lazy_learn(*lazy, returns);
    }
  } learn{lazy, op, stack};
  xdna_cpu_fallback_run(op, stack);
  learn.report();
}

void xdna_cpu_fallback_run(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  sync_host_threads();
  if (adam_engine::run_fused(op, stack)) return;
  // Name the op for record_lazy_write while it runs.
  std::string phase_name;
  const char* prev_phase = g_mapped_phase;
  if (profile_mapped_cpu()) {
    phase_name = op.schema().name();
    g_mapped_phase = phase_name.c_str();
  }
  struct RestorePhase {
    const char* prev;
    ~RestorePhase() { g_mapped_phase = prev; }
  } restore_phase{prev_phase};
  if (!profile_fallbacks()) {
    run_cpu_fallback(op, stack);
    return;
  }
  std::string name = op.schema().name();
  if (!op.schema().overload_name().empty()) {
    name += ".";
    name += op.schema().overload_name();
  }
  const auto t0 = std::chrono::steady_clock::now();
  run_cpu_fallback(op, stack);
  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  std::lock_guard<std::mutex> guard(fallback_stats_mutex());
  auto& stat = fallback_stats_map()[name];
  ++stat.calls;
  stat.total_ns += ns;
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(
      torch::CppFunction::makeFromBoxedFunction<&xdna_cpu_fallback>());
}

// ---------------------------------------------------------------------------
// Automatic mixed precision (torch.autocast("xdna", dtype=torch.bfloat16)).
//
// Every op not listed below falls through to the normal XDNA/CPU-fallback
// path. The listed ops reuse PyTorch's own per-op precision policy lists (the
// ones CPU/CUDA/XPU autocast use), so numerically sensitive reductions, losses
// and normalizations stay FP32 and matmul/convolution family ops run in the
// autocast dtype. Inputs are cast with ordinary differentiable copies, so
// gradients flow back in each parameter's original dtype; the cast cache is
// cleared by torch.autocast on exit of the outermost context.
// ---------------------------------------------------------------------------
namespace xdna_autocast {
// PyTorch's autocast op-list macros spell these types unqualified.
using at::IntArrayRef;
using at::Scalar;
using at::ScalarType;
using at::Tensor;

TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFallthrough());
}

#define XDNA_AUTOCAST_LOWER_PRECISION(...) \
  KERNEL_PRIVATEUSEONE(__VA_ARGS__, lower_precision_fp)
#define XDNA_AUTOCAST_FP32(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32)
#define XDNA_AUTOCAST_FP32_SET_OPT_DTYPE(...) \
  KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32_set_opt_dtype)
#define XDNA_AUTOCAST_PROMOTE(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, promote)

TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
  AT_FORALL_LOWER_PRECISION_FP(XDNA_AUTOCAST_LOWER_PRECISION)
  AT_FORALL_FP32(XDNA_AUTOCAST_FP32)
  AT_FORALL_FP32_SET_OPT_DTYPE(XDNA_AUTOCAST_FP32_SET_OPT_DTYPE)
  AT_FORALL_DIFFERENT_REDISPATCH_SIGNATURE(
      KERNEL_DIFFERENT_REDISPATCH_SIGNATURE_PRIVATEUSEONE)
  AT_FORALL_PROMOTE(XDNA_AUTOCAST_PROMOTE)
}

#undef XDNA_AUTOCAST_LOWER_PRECISION
#undef XDNA_AUTOCAST_FP32
#undef XDNA_AUTOCAST_FP32_SET_OPT_DTYPE
#undef XDNA_AUTOCAST_PROMOTE
}  // namespace xdna_autocast

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  init_host_threads();
  if (const char* raw = std::getenv("XDNA_ADOPT_HOST_OUTPUTS");
      raw == nullptr || std::strcmp(raw, "0") != 0) {
    install_host_allocator();
  }
  c10::SetStorageImplCreate(
      c10::DeviceType::PrivateUse1, &make_xdna_storage_impl);
  if (!at::isPrivateUse1HooksRegistered()) {
    at::RegisterPrivateUse1HooksInterface(&g_xdna_hooks);
  }
  m.def("device_count", []() { return 1; });
  m.def("current_device", []() { return static_cast<int>(g_current_device); });
  m.def("set_device", [](int index) {
    TORCH_CHECK(index == 0, "only xdna:0 is currently supported");
    g_current_device = 0;
  });
  m.def("synchronize", []() { lazy_flush_all(); });
  m.def("is_available", []() { return true; });
  m.def("alignment", []() { return kPageAlignment; });
  m.def("cpu_mm", &cpu_mm_xdna);
  m.def(
      "configure_gemm_family",
      [](const std::string& xclbin,
         const std::string& fwd,
         const std::string& dx,
         const std::string& dw) {
        auto runtime = std::make_unique<XdnaGemmRuntime>();
        runtime->open(xclbin, {fwd, dx, dw});
        gemm_runtime_slot() = std::move(runtime);
      });
  m.def("gemm_family_configured", []() {
    return static_cast<bool>(gemm_runtime_slot());
  });
  m.def(
      "configure_conv3x3w",
      [](const std::string& dir,
         const std::string& build_cmd,
         int64_t min_macs,
         bool sync_build) {
        auto runtime = std::make_unique<XdnaConv3x3wRuntime>();
        runtime->builder.dir = dir;
        runtime->builder.cmd = build_cmd;
        runtime->builder.xclbin = "conv3x3w.xclbin";
        runtime->builder.sync = sync_build;
        runtime->min_macs = min_macs;
        conv3x3w_runtime_slot() = std::move(runtime);
      },
      py::arg("dir"), py::arg("build_cmd"), py::arg("min_macs") = 0,
      py::arg("sync_build") = false);
  m.def(
      "configure_adam",
      [](const std::string& dir, const std::string& build_cmd, int64_t, bool sync_build,
         const std::string& program, const std::string& prefix) {
        auto runtime = std::make_unique<XdnaAdamRuntime>();
        runtime->builder.dir = dir;
        runtime->builder.cmd = build_cmd;
        runtime->builder.xclbin = program.empty() ? "adam.xclbin" : program;
        runtime->builder.prefix = prefix;
        runtime->builder.sync = sync_build;
        adam_runtime_slot() = std::move(runtime);
      },
      py::arg("dir"), py::arg("build_cmd"), py::arg("min_macs") = 0, py::arg("sync_build") = false,
      py::arg("program") = "", py::arg("prefix") = "");
  m.def(
      "configure_conv3x3w_dw",
      [](const std::string& dir,
         const std::string& build_cmd,
         int64_t min_macs,
         bool sync_build,
         const std::string& program,
         const std::string& prefix) {
        auto runtime = std::make_unique<XdnaConv3x3wDwRuntime>();
        runtime->builder.dir = dir;
        runtime->builder.cmd = build_cmd;
        runtime->builder.xclbin = program.empty() ? "conv3x3w_dw.xclbin" : program;
        runtime->builder.prefix = prefix;
        runtime->builder.sync = sync_build;
        runtime->min_macs = min_macs;
        conv3x3w_dw_runtime_slot() = std::move(runtime);
      },
      py::arg("dir"), py::arg("build_cmd"), py::arg("min_macs") = 0,
      py::arg("sync_build") = false, py::arg("program") = "", py::arg("prefix") = "");
  // CPU islands (cpu_islands.py): a CPU view of an XDNA tensor (non-owning:
  // the caller keeps the XDNA tensor alive) and an XDNA tensor holding a
  // CPU result.
  m.def("cpu_alias", [](const at::Tensor& t) { return cpu_alias(t); });
  m.def("from_cpu", [](const at::Tensor& t) { return adopt_or_copy(t); });

  // Fused host kernels of xdna_train/regions.py.  Tensors are contiguous bf16
  // XDNA tensors; outputs are marked host-dirty so the NPU side re-syncs them.
  {
    auto bf16_host = [](const at::Tensor& t, const char* what) {
      TORCH_CHECK(t.device().type() == kXdnaType && t.scalar_type() == at::kBFloat16 &&
                      t.is_contiguous(),
                  what, " must be a contiguous bf16 XDNA tensor");
      ensure_host_current(t);
      return reinterpret_cast<const uint16_t*>(t.const_data_ptr());
    };
    auto bf16_out = [](const at::Tensor& t, const char* what) {
      TORCH_CHECK(t.device().type() == kXdnaType && t.scalar_type() == at::kBFloat16 &&
                      t.is_contiguous(),
                  what, " must be a contiguous bf16 XDNA tensor");
      ensure_host_current(t);
      return reinterpret_cast<uint16_t*>(t.mutable_data_ptr());
    };
    auto nthreads = []() { sync_host_threads(); return at::get_num_threads(); };
    m.def("region_sqdiff_sum", [=](const at::Tensor& a, const at::Tensor& b) {
      TORCH_CHECK(a.numel() == b.numel(), "region_sqdiff_sum: size mismatch");
      const auto* pa = bf16_host(a, "a");
      const auto* pb = bf16_host(b, "b");
      const int t = nthreads();
      py::gil_scoped_release release;
      return xdna_region_sqdiff_sum_bf16(pa, pb, a.numel(), t);
    });
    m.def("region_relu", [=](const at::Tensor& a, const at::Tensor& r) {
      TORCH_CHECK(a.numel() == r.numel(), "region_relu: size mismatch");
      const auto* pa = bf16_host(a, "a");
      auto* pr = bf16_out(r, "r");
      const int t = nthreads();
      {
        py::gil_scoped_release release;
        xdna_region_relu_bf16(pa, pr, a.numel(), t);
      }
      mark_host_dirty(r);
    });
    m.def("region_relu_maxpool2", [=](const at::Tensor& a, const at::Tensor& r, const at::Tensor& p) {
      TORCH_CHECK(a.dim() == 4 && a.sizes().equals(r.sizes()) && p.dim() == 4 &&
                      p.size(2) == a.size(2) / 2 && p.size(3) == a.size(3) / 2 &&
                      p.size(0) == a.size(0) && p.size(1) == a.size(1),
                  "region_relu_maxpool2: shape mismatch");
      const auto* pa = bf16_host(a, "a");
      auto* pr = bf16_out(r, "r");
      auto* pp = bf16_out(p, "p");
      const int t = nthreads();
      {
        py::gil_scoped_release release;
        xdna_region_relu_maxpool2_bf16(pa, pr, pp, a.size(0) * a.size(1), a.size(2), a.size(3), t);
      }
      mark_host_dirty(r);
      mark_host_dirty(p);
    });
    // out = base + scale * (a - b); base may be None.
    m.def("region_addtap", [=](const std::optional<at::Tensor>& base, const at::Tensor& a,
                               const at::Tensor& b, const at::Tensor& out, double scale) {
      TORCH_CHECK(a.numel() == b.numel() && a.numel() == out.numel(), "region_addtap: size mismatch");
      const uint16_t* pbase = base ? bf16_host(*base, "base") : nullptr;
      TORCH_CHECK(!base || base->numel() == a.numel(), "region_addtap: base size mismatch");
      const auto* pa = bf16_host(a, "a");
      const auto* pb = bf16_host(b, "b");
      auto* po = bf16_out(out, "out");
      const int t = nthreads();
      {
        py::gil_scoped_release release;
        xdna_region_addtap_bf16(pbase, pa, pb, po, a.numel(), float(scale), t);
      }
      mark_host_dirty(out);
    });
    // out = (r <= 0) ? 0 : base + scale * (a - b); base, a, b optional (a and b together).
    m.def("region_relu_bwd", [=](const at::Tensor& r, const std::optional<at::Tensor>& base,
                                 const std::optional<at::Tensor>& a, const std::optional<at::Tensor>& b,
                                 const at::Tensor& out, double scale) {
      TORCH_CHECK(a.has_value() == b.has_value(), "region_relu_bwd: a and b go together");
      TORCH_CHECK(r.numel() == out.numel(), "region_relu_bwd: size mismatch");
      const auto* pr = bf16_host(r, "r");
      const uint16_t* pbase = base ? bf16_host(*base, "base") : nullptr;
      const uint16_t* pa = a ? bf16_host(*a, "a") : nullptr;
      const uint16_t* pb = b ? bf16_host(*b, "b") : nullptr;
      TORCH_CHECK((!base || base->numel() == r.numel()) && (!a || (a->numel() == r.numel() && b->numel() == r.numel())),
                  "region_relu_bwd: operand size mismatch");
      auto* po = bf16_out(out, "out");
      const int t = nthreads();
      {
        py::gil_scoped_release release;
        xdna_region_relu_bwd_bf16(pr, pbase, pa, pb, po, r.numel(), float(scale), t);
      }
      mark_host_dirty(out);
    });

    auto f32_host = [](const at::Tensor& t, const char* what) {
      TORCH_CHECK(t.device().type() == kXdnaType && t.scalar_type() == at::kFloat && t.is_contiguous(),
                  what, " must be a contiguous fp32 XDNA tensor");
      ensure_host_current(t);
      return reinterpret_cast<const float*>(t.const_data_ptr());
    };
    auto f32_out = [](const at::Tensor& t, const char* what) {
      TORCH_CHECK(t.device().type() == kXdnaType && t.scalar_type() == at::kFloat && t.is_contiguous(),
                  what, " must be a contiguous fp32 XDNA tensor");
      ensure_host_current(t);
      return reinterpret_cast<float*>(t.mutable_data_ptr());
    };
    // Training BatchNorm2d + LeakyReLU forward on NCHW bf16 (see region_kernels.cpp).
    m.def("region_bn_fwd", [=](const at::Tensor& x, const std::optional<at::Tensor>& w,
                               const std::optional<at::Tensor>& b, const at::Tensor& rm,
                               const at::Tensor& rv, const at::Tensor& y, const at::Tensor& mean,
                               const at::Tensor& invstd, double eps, double slope, double factor,
                               bool update) {
      TORCH_CHECK(x.dim() == 4 && y.sizes().equals(x.sizes()), "region_bn_fwd: shape mismatch");
      const int64_t N = x.size(0), C = x.size(1), HW = x.size(2) * x.size(3);
      TORCH_CHECK(mean.numel() == C && invstd.numel() == C && rm.numel() == C && rv.numel() == C,
                  "region_bn_fwd: per-channel size mismatch");
      const auto* px = bf16_host(x, "x");
      const uint16_t* pw = w ? bf16_host(*w, "weight") : nullptr;
      const uint16_t* pb = b ? bf16_host(*b, "bias") : nullptr;
      auto* prm = bf16_out(rm, "running_mean");
      auto* prv = bf16_out(rv, "running_var");
      auto* py = bf16_out(y, "y");
      auto* pmean = f32_out(mean, "mean");
      auto* pinv = f32_out(invstd, "invstd");
      const int t = nthreads();
      {
        py::gil_scoped_release release;
        xdna_region_bn_fwd_bf16(px, pw, pb, prm, prv, py, pmean, pinv, N, C, HW, float(eps),
                                float(slope), float(factor), update ? 1 : 0, t);
      }
      mark_host_dirty(y);
      mark_host_dirty(mean);
      mark_host_dirty(invstd);
      if (update) {
        mark_host_dirty(rm);
        mark_host_dirty(rv);
      }
    });
    m.def("region_bn_bwd", [=](const at::Tensor& dy, const at::Tensor& y, const at::Tensor& x,
                               const std::optional<at::Tensor>& w, const at::Tensor& mean,
                               const at::Tensor& invstd, const std::optional<at::Tensor>& dx,
                               const std::optional<at::Tensor>& dw, const std::optional<at::Tensor>& db,
                               double slope, bool relu) {
      TORCH_CHECK(x.dim() == 4 && dy.sizes().equals(x.sizes()) && y.sizes().equals(x.sizes()),
                  "region_bn_bwd: shape mismatch");
      const int64_t N = x.size(0), C = x.size(1), HW = x.size(2) * x.size(3);
      const auto* pdy = bf16_host(dy, "dy");
      const auto* py = bf16_host(y, "y");
      const auto* px = bf16_host(x, "x");
      const uint16_t* pw = w ? bf16_host(*w, "weight") : nullptr;
      const auto* pmean = f32_host(mean, "mean");
      const auto* pinv = f32_host(invstd, "invstd");
      uint16_t* pdx = dx ? bf16_out(*dx, "dx") : nullptr;
      uint16_t* pdw = dw ? bf16_out(*dw, "dweight") : nullptr;
      uint16_t* pdb = db ? bf16_out(*db, "dbias") : nullptr;
      const int t = nthreads();
      {
        py::gil_scoped_release release;
        xdna_region_bn_bwd_bf16(pdy, py, px, pw, pmean, pinv, pdx, pdw, pdb, N, C, HW,
                                float(slope), relu ? 1 : 0, t);
      }
      if (dx) mark_host_dirty(*dx);
      if (dw) mark_host_dirty(*dw);
      if (db) mark_host_dirty(*db);
    });
    m.def("region_maxpool2_bwd", [=](const at::Tensor& x, const at::Tensor& g, const at::Tensor& out) {
      TORCH_CHECK(x.dim() == 4 && out.sizes().equals(x.sizes()) && g.dim() == 4 &&
                      g.size(2) == x.size(2) / 2 && g.size(3) == x.size(3) / 2 &&
                      g.size(0) == x.size(0) && g.size(1) == x.size(1),
                  "region_maxpool2_bwd: shape mismatch");
      const auto* px = bf16_host(x, "x");
      const auto* pg = bf16_host(g, "g");
      auto* po = bf16_out(out, "out");
      const int t = nthreads();
      {
        py::gil_scoped_release release;
        xdna_region_maxpool2_bwd_bf16(px, pg, po, x.size(0) * x.size(1), x.size(2), x.size(3), t);
      }
      mark_host_dirty(out);
    });
  }
  m.def("set_npu_mode", [](int mode) { g_npu_mode.store(mode); });
  m.def("set_conv_placement", [](int mode) {
    const int prev = g_conv_placement;
    g_conv_placement = mode;
    return prev;
  });
  // Decided conv placements, for the step autotuner: the per-call timing
  // cannot see what a CPU result costs its NPU consumers (pack, unpack), so
  // the tuner re-judges the CPU choices on whole-step time.
  m.def("conv_placements", []() {
    std::lock_guard<std::mutex> lock(conv_measure_mutex());
    pybind11::list out;
    for (const auto& [k, v] : conv_measure_table()) {
      if (v.state != ConvMeasure::kDecided) continue;
      pybind11::dict d;
      d["key"] = pybind11::make_tuple(k[0], k[1], k[2], k[3], k[4], k[5], k[6]);
      d["npu"] = v.npu;
      d["npu_ms"] = v.npu_ms;
      d["cpu_ms"] = v.cpu_ms;
      out.append(d);
    }
    return out;
  });
  m.def("set_conv_placement_of", [](std::array<int64_t, 7> key, bool npu) {
    std::lock_guard<std::mutex> lock(conv_measure_mutex());
    auto it = conv_measure_table().find(key);
    TORCH_CHECK(it != conv_measure_table().end() && it->second.state == ConvMeasure::kDecided,
                "XDNA: no decided conv placement for this shape");
    it->second.npu = npu;
  });
  m.def("conv3x3w_npu_runs", []() { return g_conv3x3w_npu_runs.load(); });
  m.def("iron_builds_pending", []() {
    int n = 0;
    if (auto& rt = conv3x3w_runtime_slot()) n += rt->builder.outstanding.load();
    if (auto& rt = conv3x3w_dw_runtime_slot()) n += rt->builder.outstanding.load();
    return n;
  });
  // Print the "compiling N programs" line now if builds are pending (Python
  // calls it right before it waits).
  m.def("iron_builds_announce", []() { iron_build_report().announce(); });
  // Block (GIL released) until no build is pending or `timeout_s` passes;
  // returns the number still pending.  Callers loop with a short timeout so
  // Ctrl-C works.
  m.def("iron_wait_builds", [](double timeout_s) {
    py::gil_scoped_release release;
    return iron_build_report().wait(timeout_s);
  });
  m.def("npu_mode", []() { return g_npu_mode.load(); });
  m.def("conv3x3w_configured", []() {
    return static_cast<bool>(conv3x3w_runtime_slot());
  });
  m.def(
      "configure_fullframe_conv_family",
      [](const std::string& xclbin,
         const std::string& fwd292,
         const std::string& fwd584,
         int64_t tile_m) {
        auto runtime = std::make_unique<XdnaFullFrameConvRuntime>();
        runtime->open(xclbin, "", fwd292, fwd584, "", "", tile_m);
        fullframe_conv_runtime_slot() = std::move(runtime);
      });
  m.def("fullframe_conv_family_configured", []() {
    return static_cast<bool>(fullframe_conv_runtime_slot());
  });
  m.def(
      "configure_fast_conv11_dx",
      [](const std::string& xclbin,
         const std::string& insts,
         int64_t n_phys,
         int64_t tile_m) {
        auto runtime = std::make_unique<XdnaFullFrameConvRuntime>();
        runtime->open_conv11_only(xclbin, insts, n_phys, tile_m);
        fast_conv11_runtime_slot() = std::move(runtime);
      });
  m.def("fast_conv11_dx_configured", []() {
    return static_cast<bool>(fast_conv11_runtime_slot());
  });
  m.def(
      "configure_fast_fullframe_family",
      [](const std::string& xclbin,
         const std::string& res146,
         const std::string& dx292,
         const std::string& dx584,
         int64_t tile_m) {
        auto runtime = std::make_unique<XdnaFullFrameConvRuntime>();
        runtime->open(xclbin, res146, "", "", dx292, dx584, tile_m);
        fast_dx584_runtime_slot() = std::move(runtime);
      });
  m.def("fast_dx584_configured", []() {
    return static_cast<bool>(fast_dx584_runtime_slot());
  });
  m.def("reset_mapped_cpu_stats", []() {
    std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
    mapped_cpu_stats_map().clear();
     auto& c = lazy_graph_counts();
    std::lock_guard<std::mutex> lazy_guard(c.m);
    c.eager.clear();
    c.flush.clear();
  });
  m.def("async_dw_stats", []() {
    py::dict out;
    auto& launcher = DeferredJobLauncher::instance();
    auto& policy = async_dw_policy();
    out["enabled"] = py::bool_(async_dw_enabled());
    out["kicks"] = py::int_(launcher.kicks());
    out["started_by_helper"] = py::int_(launcher.started_by_thread());
    out["dx_per_step"] = py::int_(policy.stable.load());
    return out;
  });
  // XDNA_PROFILE_MAPPED_CPU=2: the scopes recorded since the last call, as
  // (thread hash, name, start ns, end ns) on the steady clock (= Python
  // time.monotonic_ns), then cleared.
  m.def("mapped_cpu_timeline", []() {
    std::vector<MappedCpuSpan> spans;
    {
      std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
      spans.swap(mapped_cpu_timeline_spans());
    }
    pybind11::list out;
    for (const auto& sp : spans) out.append(pybind11::make_tuple(sp.tid, sp.name, sp.t0, sp.t1));
    return out;
  });
  m.def("mapped_cpu_stats", []() {
    std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
    py::dict out;
    for (const auto& [name, stat] : mapped_cpu_stats_map()) {
      py::dict item;
      item["calls"] = py::int_(stat.calls);
      item["total_ms"] = py::float_(double(stat.total_ns) / 1.0e6);
      item["avg_ms"] = py::float_(
          stat.calls ? double(stat.total_ns) / 1.0e6 / stat.calls : 0.0);
      out[py::str(name)] = std::move(item);
    }
    return out;
  });

  m.def("reset_fallback_stats", []() {
    std::lock_guard<std::mutex> guard(fallback_stats_mutex());
    fallback_stats_map().clear();
  });
  m.def("fallback_stats", []() {
    std::lock_guard<std::mutex> guard(fallback_stats_mutex());
    pybind11::dict out;
    for (const auto& [name, stat] : fallback_stats_map()) {
      pybind11::dict item;
      item["calls"] = pybind11::int_(stat.calls);
      item["total_ns"] = pybind11::int_(stat.total_ns);
      item["total_ms"] = pybind11::float_(
          static_cast<double>(stat.total_ns) / 1.0e6);
      out[pybind11::str(name)] = item;
    }
    return out;
  });
  m.def("empty_cache", []() { bo_cache().empty(); });
  m.def("allocator_stats", []() {
    auto& cache = bo_cache();
    std::lock_guard<std::mutex> guard(cache.mutex);
    pybind11::dict out;
    out["cached_bytes"] = pybind11::int_(cache.cached_bytes);
    out["max_cached_bytes"] = pybind11::int_(cache.max_cached_bytes);
    out["fresh_allocations"] = pybind11::int_(cache.fresh_allocations);
    out["reuses"] = pybind11::int_(cache.reuses);
    // Lazy pointwise values: created, applied by a consumer without writing
    // them, and written because something else read them.
    out["lazy_created"] = pybind11::int_(g_lazy_created.load());
    out["lazy_consumed"] = pybind11::int_(g_lazy_consumed.load());
    out["conv3x3w_prologue_runs"] = pybind11::int_(g_conv3x3w_prologue_runs.load());
    out["conv3x3w_materialize_runs"] = pybind11::int_(g_conv3x3w_materialize_runs.load());
    out["conv3x3w_multi_runs"] = pybind11::int_(g_conv3x3w_multi_runs.load());
    out["conv_epilogue_runs"] = pybind11::int_(g_conv_epilogue_runs.load());
    out["lazy_materialized"] = pybind11::int_(g_lazy_materialized.load());
    out["bn_stats_reused"] = pybind11::int_(g_bn_stats_reused.load());
    // Lazy graph (XDNA_LAZY_GRAPH=1): ops recorded, run, never needed; runs
    // forced by eager ops; results that kept their buffer vs were copied.
    out["lazy_graph_recorded"] = pybind11::int_(g_lg_recorded.load());
    out["lazy_graph_executed"] = pybind11::int_(g_lg_executed.load());
    out["lazy_graph_chains"] = pybind11::int_(g_chain_runs.load());
    out["lazy_graph_chain_stages"] = pybind11::int_(g_chain_stages.load());
    out["lazy_graph_backward_chains"] = pybind11::int_(g_chain_bwd_runs.load());
    out["lazy_graph_chain_replays"] = pybind11::int_(g_chain_replays.load());
    out["npu_adam_params"] = pybind11::int_(g_npu_adam_params.load());
    out["npu_adam_g_state"] = pybind11::int_(g_npu_adam_g_state.load());
    out["npu_adam_f_reads"] = pybind11::int_(g_npu_adam_f_reads.load());
    out["npu_adam_d_reads"] = pybind11::int_(g_npu_adam_d_reads.load());
    out["npu_adam_host_fills"] = pybind11::int_(g_npu_adam_host_fills.load());
    {
      std::lock_guard<std::mutex> lock(g_switch_mutex);
      for (const auto& [k, n] : g_switches) out[pybind11::str("npu_switch:" + k)] = pybind11::int_(n);
    }
    out["lazy_graph_dropped"] = pybind11::int_(g_lg_dropped.load());
    out["lazy_graph_flushes"] = pybind11::int_(g_lg_flushes.load());
    out["lazy_graph_eager"] = pybind11::int_(g_lg_eager.load());
    out["lazy_graph_moved"] = pybind11::int_(g_lg_moved.load());
    out["lazy_graph_copied"] = pybind11::int_(g_lg_copied.load());
    out["lazy_graph_meta_calls"] = pybind11::int_(g_lg_meta_calls.load());
    return out;
  });
  // Per op (with XDNA_PROFILE_MAPPED_CPU=1): "eager" counts ops that ran at
  // once and why, "flush" counts eager ops that had to run recorded nodes.
  // Plan step 4: the nodes that run between begin and end, as a JSON list.
  m.def("lazy_graph_capture_begin", []() {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    auto& c = lazy_capture();
    c = LazyCapture();
    c.on = true;
  });
  m.def("lazy_graph_capture_end", []() {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    auto& c = lazy_capture();
    std::string out = "[" + c.json + "]";
    c = LazyCapture();
    return out;
  });
  // Plan step 4: the step planner over captured nodes (tests, no NPU needed).
  m.def("set_planner_catalogue", [](const pybind11::dict& d) {
    namespace py = pybind11;
    TORCH_CHECK(d["schema"].cast<int>() == 1, "XDNA planner catalogue: unknown schema");
    step_plan::Catalogue c;
    for (const auto& e : d["lowerings"]) {
      step_plan::Lowering l;
      l.name = e["name"].cast<std::string>();
      l.check = e["check"].cast<std::string>();
      l.executor = e["executor"].cast<std::string>();
      TORCH_CHECK(step_plan::kChecks.count(l.check), "XDNA planner catalogue: ", l.name, ": unknown check ", l.check);
      TORCH_CHECK(l.executor == "fwd" || l.executor == "bwd" || l.executor == "weight_update",
                  "XDNA planner catalogue: ", l.name, ": executor");
      for (const auto& s : e["stages"]) l.stages.push_back(s.cast<std::string>());
      for (const auto& f : e["needs"]) l.needs |= step_plan::fragment_bit(f.cast<std::string>());
      if (e.contains("gradient_sources")) {
        for (const auto& s : e["gradient_sources"]) {
          l.sources.push_back(s.cast<std::string>());
          TORCH_CHECK(step_plan::kGradientSources.count(l.sources.back()), "XDNA planner catalogue: ", l.name,
                      ": unknown gradient source ", l.sources.back());
        }
      }
      const size_t k = c.lowerings.size();
      for (const auto& op : e["ops"]) {
        TORCH_CHECK(c.by_op.emplace(op.cast<std::string>(), k).second, "XDNA planner catalogue: two lowerings of ",
                    op.cast<std::string>());
      }
      c.lowerings.push_back(std::move(l));
    }
    for (const auto& op : d["in_place_outputs"]) c.in_place.insert(op.cast<std::string>());
    step_plan::catalogue() = std::move(c);
  }, "The step planner's engine catalogue (xdna_train.planner_catalogue)");
  m.def("set_program_code", [](const std::map<std::string, int64_t>& code) { step_plan::program_code() = code; },
        "Linked code bytes per conv-family program (build resource reports), for the step planner");
  m.def("plan_step_graph", [](const pybind11::list& nodes) {
    auto g = step_plan::graph_of(nodes);
    return step_plan::describe(g, step_plan::plan_step(g));
  });
  // Plan step 4 (c) debug: the forward chains flushes match, without running them.
  m.def("lazy_chain_dry_run", [](bool on) {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    chain_dry_run().on = on;
    auto found = std::move(chain_dry_run().found);
    chain_dry_run().found.clear();
    return found;
  });
  // Plan step 4 (c): chain execution on (default) / off; returns the old setting.
  m.def("lazy_chain_exec", [](bool on) {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    return std::exchange(chain_exec_enabled(), on);
  });
  m.def("lazy_graph_stats", []() {
    auto& c = lazy_graph_counts();
    std::lock_guard<std::mutex> guard(c.m);
    pybind11::dict out, eager, flush;
    for (const auto& [k, v] : c.eager) eager[pybind11::str(k)] = pybind11::int_(v);
    for (const auto& [k, v] : c.flush) flush[pybind11::str(k)] = pybind11::int_(v);
    out["eager"] = eager;
    out["flush"] = flush;
    return out;
  });
  m.def("is_xrt_backed", [](const at::Tensor& tensor) {
    if (!tensor.defined() || tensor.device().type() != kXdnaType) {
      return false;
    }
    auto* ctx = tensor.storage().data_ptr().get_context();
    auto* allocation = static_cast<XdnaAllocation*>(ctx);
    return allocation != nullptr &&
        allocation->magic == kXdnaAllocationMagic &&
        allocation->bo != nullptr;
  });
  m.def("bo_handle", [](const at::Tensor& tensor) {
    auto* allocation = allocation_from_tensor(tensor);
    return reinterpret_cast<uintptr_t>(allocation->bo);
  });
  m.def("bo_size", [](const at::Tensor& tensor) {
    auto* allocation = allocation_from_tensor(tensor);
    return static_cast<uint64_t>(shim_bo_size(allocation->bo));
  });
  m.def("sync_to_device", [](const at::Tensor& tensor) {
    auto* allocation = allocation_from_tensor(tensor);
    TORCH_CHECK(
        shim_bo_sync_to_device(allocation->bo) == 0,
        "XDNA sync-to-device failed: ",
        shim_last_error());
    allocation->coherency = XdnaCoherency::Clean;
  });
  m.def("sync_from_device", [](const at::Tensor& tensor) {
    auto* allocation = allocation_from_tensor(tensor);
    TORCH_CHECK(
        shim_bo_sync_from_device(allocation->bo) == 0,
        "XDNA sync-from-device failed: ",
        shim_last_error());
    allocation->coherency = XdnaCoherency::Clean;
  });
  m.def("prepare_device_read", [](const at::Tensor& tensor) {
    ensure_device_current(tensor);
  });
  m.def("prepare_host_read", [](const at::Tensor& tensor) {
    ensure_host_current(tensor);
  });
  m.def("mark_device_dirty", [](const at::Tensor& tensor) {
    mark_device_dirty(tensor);
  });
  m.def("mark_host_dirty", [](const at::Tensor& tensor) {
    mark_host_dirty(tensor);
  });
  m.def("coherency_state", [](const at::Tensor& tensor) {
    return static_cast<int>(allocation_from_tensor(tensor)->coherency);
  });
}
