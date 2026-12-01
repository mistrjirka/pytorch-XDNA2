#include <ATen/ATen.h>
#include <dlfcn.h>
#include <drm/amdxdna_accel.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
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
#include <ATen/ops/abs_ops.h>
#include <ATen/ops/abs_native.h>
#include <ATen/ops/sub_ops.h>
#include <ATen/ops/mse_loss_ops.h>
#include <ATen/ops/mse_loss_backward_ops.h>
#include <ATen/ops/_to_copy_native.h>
#include <ATen/ops/_log_softmax_ops.h>
#include <ATen/ops/_log_softmax_backward_data_ops.h>
#include <ATen/ops/nll_loss_forward_ops.h>
#include <ATen/ops/nll_loss_backward_ops.h>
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
#include <immintrin.h>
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
#include "instruction_cache.h"
#include "instruction_templates.h"
#include "instruction_binding.h"
#include "packed_buffer.h"
#include "program_kernel.h"
#include "program_partition.h"
#include "program_stream.h"
#include "window_stream.h"
#include "window_inputs.h"
#include "spatial_window.h"
#include "grouped_spatial.h"
#include "output_storage.h"
#include "row_padding.h"
#include "execution_pipeline.h"
#include "selected_program.h"
#include "step_schedule.h"
#include "conv_input_geometry.h"
#include "dw_operand_geometry.h"
#include "dw_stream.h"
#include "dw_logical_publication.h"
#include "pixel_linear.h"
#include "image_linear.h"
#include "dw_output_layout.h"
#include "dw_execution.h"
#include "forward_row_values.h"
#include "coefficient_layout.h"
#include "gradient_sources.h"
#include "backward_stage.h"
#include "step_graph.h"
#include "channel_writes.h"
#include "row_initialization.h"
#include "row_input_projection.h"
#include "row_scalar_read.h"
#include "prepared_results.h"
#include "stage_reads.h"
#include "value_views.h"
#include "flat_composite.h"
#include "row_copy.h"
#include "cat_gather_owner.h"
#include "adaptive_pool.h"
#include "float_loss_plan.h"
#include "dense_state_ingress.h"
#include "dense_sample_stream.h"
#include "bf16_mse_plan.h"
#include "fp32_fold.h"
#include "bn_tracked_plan.h"
#include "scalar_fold_plan.h"
#include "float_ce_plan.h"
#include "float_device_layout.h"
#include "float_scalar_literal.h"
#include <ATen/ops/_adaptive_avg_pool2d.h>
#include <ATen/ops/_adaptive_avg_pool2d_backward.h>
#include "row_declarations.h"
#include "scheduled_values.h"
#include "deferred_batches.h"
#include "deferred_jobs.h"
#include "adam_layout.h"
#include "allocation_version.h"
#include "optimizer_execution.h"
#include "parameter_layout.h"
#include "state_rows.h"
#include "row_gradient_layout.h"
#include "raw_gradient_layout.h"
#include "field_gradient_layout.h"
#include "state_field_reads.h"
#include "program_outcome.h"
#include "program_coordination.h"
#include "program_compiler.h"
#include "program_coordination_bindings.h"
#include "window_exports.h"
#include "unary_fusion.h"
#include "exact_division.h"

#include <algorithm>
#include <atomic>
#include <execinfo.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <mutex>
#include <unordered_map>
#include <span>
#include <string_view>
#include <unordered_set>
#include <vector>
#include <array>
#include <filesystem>
#include <spawn.h>
#include <sys/wait.h>
#include <fstream>
#include <map>
#include <set>
#include <condition_variable>
#include <deque>
#include <list>
#include <functional>
#include <thread>
#include <memory>
#include <string>
#include <type_traits>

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

void record_host_placement(std::string reason);
void record_cpu_fallback(const std::string& name, bool non_scalar, uint64_t ns);
void record_conv_cpu_compute(const std::string& name, std::chrono::steady_clock::time_point start) {
  record_cpu_fallback(name, true, std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start).count());
}

// Timeline-only probes neither change host thread settings nor emit log I/O.
bool profile_timeline();
void record_native_span(const char*, std::chrono::steady_clock::time_point,
                        std::chrono::steady_clock::time_point);
class ScopedNativeSpan {
 public:
  explicit ScopedNativeSpan(const char* name) : name_(name) {
    if (profile_timeline()) start_ = std::chrono::steady_clock::now();
  }
  ~ScopedNativeSpan() { finish(); }
  void finish() {
    if (start_ == std::chrono::steady_clock::time_point{}) return;
    record_native_span(name_, start_, std::chrono::steady_clock::now());
    start_ = {};
  }
  ScopedNativeSpan(const ScopedNativeSpan&) = delete;
  ScopedNativeSpan& operator=(const ScopedNativeSpan&) = delete;
 private:
  const char* name_;
  std::chrono::steady_clock::time_point start_{};
};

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
// Deferred dW and other executor workers use queue threads. Fresh threads take their
// OpenMP width from ATen's process-wide value, which other code lowers:
// DataLoader(pin_memory=True) calls torch.set_num_threads(1) in its pin
// thread.  Every XDNA backward op then ran single-threaded (4x slower style-transfer
// step).  Follow the width the user sets on the thread that loaded the
// backend (the Python main thread) and apply it to every other thread
// before host compute.  XDNA_HOST_THREADS=N pins the width instead.
// Every conv an NPU engine supports runs there: placement is never chosen by
// timing (plan C2: a CPU path that times faster while the step is mixed CPU /
// NPU measures the unfinished design, not the engine).
at::Tensor xdna_empty_like_layout(const at::Tensor& reference);
// Program switches: consecutive dispatches on different hardware contexts
// (one per xclbin) make the firmware swap the array's configuration (~3 ms
// each, measured in plan step 4).  Counted per "from->to" for the stats.
std::mutex g_switch_mutex;
const void* g_last_kernel = nullptr;
std::string g_last_label;
std::map<std::string, uint64_t> g_switches;
bool note_dispatch(const void* kernel, const std::string& label) {
  std::lock_guard<std::mutex> lock(g_switch_mutex);
  if (kernel == g_last_kernel) return false;
  const bool switched = g_last_kernel != nullptr;
  if (switched) ++g_switches[g_last_label + "->" + label];
  g_last_kernel = kernel;
  g_last_label = label;
  return switched;
}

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
bool evict_one_idle_instruction();

program_kernel::Cache& program_contexts() {
  static auto* cache = new program_kernel::Cache([](const program_kernel::Identity& identity) {
    TORCH_CHECK(!shim_dispatch_poisoned(), "NPU context load refused after an incomplete timeout; restart the process");
    auto* kernel = shim_kernel_load(xdna_device(), identity.image.c_str(), nullptr, QOS_PRIORITY_NONE);
    if (!kernel && std::getenv("XDNA_LAZY_GRAPH_DEBUG")) {
      size_t count = 0, bytes = 0;
      shim_instruction_bo_stats(&count, &bytes);
      std::fprintf(stderr, "program context load stage=%s instruction_bos=%zu instruction_bytes=%zu image=%s\n",
                   shim_kernel_load_stage(), count, bytes, identity.image.c_str());
    }
    if (!kernel && program_kernel::instruction_pressure(shim_kernel_load_stage(), shim_last_error()))
      throw program_kernel::InstructionPressure("failed to load " + identity.image + ": " + shim_last_error());
    TORCH_CHECK(kernel, "failed to load ", identity.image, ": ", shim_last_error());
    return program_kernel::Lease(kernel, shim_kernel_close);
  }, evict_one_idle_instruction);
  return *cache;
}

// Instruction buffers come from one limited driver pool shared by every
// program's streams (CREATE_BO fails with EAGAIN when it is full: two zoo
// models in one process).  A failed allocation first releases cached
// streams (instr_evictors: completed replay submissions, inactive graphs
// first, then least recently used records) and retries. In-flight records
// keep their BOs until dispatch completes, even under heap pressure.
// The per-op conv and dW runtimes register their stream caches too.
// TODO: the partition (plan B5) should count instruction memory as a resource.
std::vector<std::function<bool()>>& instr_evictors() {
  static auto* v = new std::vector<std::function<bool()>>();  // process lifetime
  return *v;
}
bool evict_one_idle_instruction() {
  if (shim_dispatch_poisoned()) return false;
  for (auto& evict : instr_evictors())
    if (evict()) return true;
  return false;
}
ShimBo* alloc_instr_bo(ShimKernel* kernel, size_t bytes) {
  ScopedNativeSpan span("bo.instruction_alloc");
  for (;;) {
    if (auto* bo = shim_bo_alloc(xdna_device(), kernel, bytes, 1, shim_kernel_group_id(kernel, 1))) return bo;
    if (!evict_one_idle_instruction()) return nullptr;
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

    ScopedNativeSpan span("bo.tensor_alloc");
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
std::atomic<uint64_t> g_deferred_job_ids{0};
struct DeferredHostJob {
  enum class State { Pending, Running, Done, Dropped };

  explicit DeferredHostJob(std::function<void()> work, deferred_jobs::Inputs inputs = deferred_jobs::Opaque{})
      : id(g_deferred_job_ids.fetch_add(1, std::memory_order_relaxed)), inputs(std::move(inputs)), fn(std::move(work)) {}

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
      if (failure || !value || !value->retain_after_host_read()) value.reset();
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
      value.reset();
      err = failure;
      state = State::Done;
    }
    cv.notify_all();
  }

  template<class T, class Valid>
  std::shared_ptr<const T> borrow_device_value(Valid&& valid) {
    std::lock_guard<std::mutex> lock(m);
    if (err || (state!=State::Pending && state!=State::Done)) return {};
    auto attached=std::dynamic_pointer_cast<const T>(value);
    return attached && valid(*attached) ? attached : nullptr;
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
      value.reset();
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
  const uint64_t id;
  deferred_jobs::Inputs inputs;  // finalized before publication, no resource owners
  std::shared_ptr<const deferred_jobs::DeviceValue> value;  // explicit result, never inherited with Inputs
  std::function<void()> fn;
  std::atomic<bool> consumed{false};  // a reader has asked for it (epoch bookkeeping)
  bool ends_dw_epoch = true;  // a dW: its first reader ends the async dW epoch
};

std::atomic<uint64_t> g_pool_index_host_decodes{0};

// Observer-only jobs belong to the destination allocation, never to the
// asynchronous training launcher. Device backward reads the stamped BO.
std::shared_ptr<DeferredHostJob> pool_index_host_observer(std::function<void()> decode) {
  auto job=std::make_shared<DeferredHostJob>([decode=std::move(decode)] {
    g_pool_index_host_decodes.fetch_add(1,std::memory_order_relaxed);
    decode();
  },deferred_jobs::Known{});
  job->ends_dw_epoch=false;
  return job;
}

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

  // Planned kicks select prerequisite producers; direct kicks retain the
  // per-op compatibility path. Destination allocations own unstarted jobs.
  void kick(const deferred_batches::Demand* demand = nullptr) {
    {
      std::lock_guard<std::mutex> lock(m_);
      const size_t before = ready_.size();
      for (auto entry = queue_.begin(); entry != queue_.end();) {
        auto job = entry->lock();
        if (!job) { entry = queue_.erase(entry); continue; }
        if (demand && !deferred_jobs::matches_producers(job->inputs, [&](uint64_t producer) {
              return demand->classify(producer) == deferred_batches::Disposition::Planned;
            })) {
          ++entry;
          continue;
        }
        ready_.push_back(std::move(job));
        entry = queue_.erase(entry);
      }
      if (ready_.size() == before) return;
      if (!thread_started_) {
        thread_started_ = true;
        std::thread([this] { loop(); }).detach();
      }
      ++kicks_;
    }
    cv_.notify_one();
  }

  // Epoch cleanup drops pending metadata, not destination-owned work.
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
  std::deque<std::weak_ptr<DeferredHostJob>> queue_;
  std::deque<std::shared_ptr<DeferredHostJob>> ready_;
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

// Plan B4: inside a planned flush the plan says when the step's dWs start
// (run_deferred_all), not the learned dX count.  TODO(E1): the learned K
// remains only for the per-op path (XDNA_LAZY_GRAPH=0, debugging); remove it
// with that path.
thread_local bool g_dw_start_by_plan = false;

void async_dw_maybe_kick() {
  if (!async_dw_enabled() || g_dw_start_by_plan) return;
  auto& policy = async_dw_policy();
  const int k = policy.stable.load();
  // >=: a dW created after the learned point (a conv without dX) starts at once too.
  if (k > 0 && policy.epoch_dx.load() >= k) DeferredJobLauncher::instance().kick();
}

// Engine runtimes supply the effects. The planner chooses their timing.
void start_planned_dw_batch(const deferred_batches::Demand& demand);
const std::map<std::string, std::function<void(const deferred_batches::Demand&)>>& deferred_batch_starters() {
  static const auto* handlers = new std::map<std::string, std::function<void(const deferred_batches::Demand&)>>{
      {"dw", [](const deferred_batches::Demand& demand) { if (async_dw_enabled()) start_planned_dw_batch(demand); }}};
  return *handlers;
}

// Codes shared with the kernels in conv_pack.cpp (kAct*).
enum class XdnaAct : int { None = 0, Leaky = 1, Relu = 2 };

// Backward activation epilogue objects (write_epilogue_object) that the
// forward BatchNorm's coef stage writes on the NPU (conv3x3w.py --coef region
// 1: the forward's own scale and shift under the epilogue's header), so a
// backward mask does not fold the parameters on the host each step. A
// backward stage registers the B buffers that hold its object; the next
// forward of that BatchNorm writes them (registry functions after
// adam_engine::own_buffer). Content tokens tell the backward whether the
// bytes are its own forward's: another forward of the same BatchNorm (a
// recomputation) may have written them since.
namespace bn_epilogue {
struct Block {
  std::shared_ptr<Conv3x3wPacked> own;   // the stage's persistent B buffer
  std::weak_ptr<Conv3x3wPacked> buffer;  // own, or the optimizer's D view
  uint64_t offset = 0;                   // the object's byte offset in it
  uint64_t content = 0;                  // token of the forward that wrote it, 0: the host
};
struct Destination {
  std::array<uint8_t, 32> header{};  // the epilogue object's prologue header
  int64_t halves = 0;                // 64-channel halves per object
  size_t bytes = 0;                  // the B buffer's size
  bool view = false;                 // blocks are optimizer D views (not own buffers)
  std::vector<Block> blocks;         // per BatchNorm channel block
  uint64_t used_after = 0;           // the BatchNorm forward a backward last used it after
  uint64_t claimed = 0;              // the backward run that holds it
};
// A forward's write of `block` of `destination` (XdnaAffine, XdnaChannelStats).
struct Write {
  std::weak_ptr<Destination> destination;
  size_t block = 0;
  uint64_t token = 0;
};
}  // namespace bn_epilogue

// A lazy value's per-channel affine x * scale + shift. A training BatchNorm
// keeps its weight and bias unread and folds them only when a host reader
// needs the values (values()): the NPU chain folds them itself (the coef
// stage reads the optimizer-written fields), so the parameters do not cross
// to the host each step. A write to a parameter folds its live readers first
// (materialize_dependents, affine_readers), so a fold sees the recorded version.
struct XdnaAffine {
  struct Values {
    std::vector<float> scale, shift;
  };
  struct BatchNorm {
    at::Tensor weight, bias;  // undefined: 1, 0
    std::optional<allocation_version::Stamp> weight_version, bias_version;
    std::vector<float> mean, invstd;
  };
  // A BatchNorm's parameters (kept after the fold) and the backward epilogue
  // objects its forward's coef stage wrote (bn_epilogue).
  struct BatchNormSource {
    at::Tensor weight, bias;
    std::vector<bn_epilogue::Write> epilogues;
  };
  struct Device {
    std::vector<std::shared_ptr<Conv3x3wPacked>> blocks;
    size_t channels, width;
  };
  explicit XdnaAffine(Values v) : state_(std::move(v)) {}
  XdnaAffine(BatchNorm b, std::vector<bn_epilogue::Write> epilogues)
      : batch_norm(BatchNormSource{b.weight, b.bias, std::move(epilogues)}), state_(std::move(b)) {}
  XdnaAffine(Device d, BatchNormSource source) : batch_norm(std::move(source)), state_(std::move(d)) {}
  const Values& values();  // resolves a BatchNorm once, only for a host reader
  std::optional<Device> device_coefficients() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto* device=std::get_if<Device>(&state_)) return *device;
    return std::nullopt;
  }
  const std::optional<BatchNormSource> batch_norm;
 private:
  std::mutex mutex_;
  std::variant<BatchNorm, Device, Values> state_;
};

// Channels of a lazy value: act(up(source) * scale + shift) per channel, with
// up() a nearest upsample by an integer factor (XdnaPackSegment).
struct XdnaLazySegment {
  at::Tensor source;            // contiguous NCHW bf16, never lazy itself
  uint64_t source_epoch = 0;    // write_epoch of source when recorded
  int64_t up = 1;
  std::shared_ptr<XdnaAffine> affine;  // null: no affine (affine_data)
  XdnaAct act = XdnaAct::None;
  float slope = 0.f;            // Leaky only
  // An im2col tap (stem_im2col): pixel (y, x) reads source (y + dy, x + dx),
  // zero outside.  up == 1 and an NCHW source only.
  int dy = 0, dx = 0;
};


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
  // Exact C3 live-pixel envelope owned and initialized by the row producer.
  bool initialized_c3_word = false;
  std::shared_ptr<void> buffer;  // keeps the memory alive
  const uint16_t* base = nullptr;
  int64_t block_stride = 0, row_stride = 128;  // elements
  int64_t strips = 1, strip_out = 0, wp = 0, rows = 0;
  Conv3x3wPacked* npu = nullptr;  // owned by `buffer`
  int64_t margin = 0;
  // Every padding position, margin and tail row reads zero (an activation
  // copy stage's rows): a reader without a prologue (the dW) may read them.
  bool zero_padding = false;
  // The channels past the tensor's, up to the row's chunk end, read zero (an
  // input copy whose last part is host rows): a dW may read a channel count
  // that ends inside a bfp16 group (195 = 128 + 64 + 3), since zeros do not
  // move the group's shared exponent.
  bool zero_channels = false;
};

// A lazy value (XDNA_LAZY_POINTWISE): its segments concatenated along the
// channels, not written yet.  Or, with `rows` set instead of segments, the
// output of a conv that is still in the NPU's layout.  A consumer that reads every element anyway (the
// conv3x3w pack) computes it while reading the sources; any other access
// writes the bytes first (materialize_virtual).  Only for contiguous NCHW bf16.
struct XdnaVirtualValue {
  std::vector<XdnaLazySegment> segments;
  std::shared_ptr<XdnaConvRows> rows;
  // A composite of whole tensors, `operands` (producer views; their epochs are
  // checked like segment sources): a 2-D cat along dim 1 of flattened 4-D
  // tensors (FlatCat, a perceptual loss's feature vector), an elementwise op
  // of equally shaped tensors (Elementwise: ew_code, a kEw* code of
  // conv_pack.h, on operands a[, b]), or every element ew_alpha (Fill, a bf16
  // value: a mean's gradient).  No segments, no rows: only the composite
  // readers (run_ew) and materialize_virtual read it.  Never 4-D, so the
  // 4-D readers of segment / rows values (conv pack, rows kernels) never see
  // one.
  enum class Composite { None, FlatCat, Elementwise, Fill, ScalarBroadcast } composite = Composite::None;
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
std::atomic<uint64_t> g_bn_device_parameter_gradients{0};
std::atomic<uint64_t> g_bn_device_saved_pairs{0}, g_bn_device_exact_handoffs{0}, g_bn_device_running_updates{0};
// Mean / sum stages whose NPU channel sums gave the node its result (tests).
std::atomic<uint64_t> g_mean_stages{0};
// Rank-zero scalar additions / divisions computed in device frames (tests).
std::atomic<uint64_t> g_scalar_folds{0};
// Stride-2 inputs whose phase run rows were attached for their dW (XdnaPhaseRows).
std::atomic<uint64_t> g_phase_rows_attached{0};
// Conv inputs (cat / upsample parts) copied into zero-padded rows for their dW (Stage::copy_input).
std::atomic<uint64_t> g_input_copies{0};
std::atomic<uint64_t> g_isolated_scalar_reads{0};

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
  // Device saves belong to one original BN event. Once it consumes them,
  // backward needs only the exact FP32 object and the two output versions.
  std::optional<uint64_t> coef_owner;
  std::array<std::optional<allocation_version::Stamp>, 2> running_read_stamps;
  std::optional<uint64_t> running_published_owner;
  std::array<std::optional<allocation_version::Stamp>, 2> running_published_stamps;
  std::array<at::Tensor, 2> coef_saves;
  std::shared_ptr<Conv3x3wPacked> exact_coef;
  std::optional<allocation_version::Stamp> coef_invstd_stamp;
  std::vector<std::shared_ptr<Conv3x3wPacked>> deferred_sums;
  // The backward epilogue objects that coef stage wrote (bn_epilogue).
  std::vector<bn_epilogue::Write> coef_epilogues;
  // Immutable copy of this forward's rounded affine, for delayed host readers.
  std::vector<std::shared_ptr<Conv3x3wPacked>> coef_affine;
  size_t coef_width = 0;
  double count = 0;
  uint64_t epoch = 0;
  std::vector<int64_t> sizes;
  int64_t storage_offset = 0;
};

// Lazy graph (XDNA_LAZY_GRAPH, defined further down): a recorded op whose
// outputs are not computed yet.
struct DeferredNode;
const dw_operand_geometry::Choices* planned_dw_operands(const dw_operand_geometry::Request& request);
std::atomic<uint64_t> g_planned_dw_operand_uses{0};
const dw_stream::Plan* planned_dw_geometry(const dw_operand_geometry::Request& request);
std::atomic<uint64_t> g_planned_dw_geometry_uses{0};
std::atomic<uint64_t> g_planned_transformed_dw_geometry_uses{0};
std::atomic<uint64_t> g_planned_optimizer_state_requests{0}, g_planned_optimizer_packing_requests{0}, g_boundary_optimizer_packing_requests{0};
std::atomic<uint64_t> g_planned_optimizer_executions{0}, g_single_optimizer_executions{0};
std::optional<uint64_t> planned_deferred_producer(const char* engine);
std::shared_ptr<const program_selection::Program> planned_dw_program();
std::atomic<uint64_t> g_planned_dw_job_origins{0};
std::atomic<uint64_t> g_planned_dw_claims{0};
std::atomic<uint64_t> g_dw_drain_reissues{0};
std::atomic<uint64_t> g_declared_forward_windows{0};
std::atomic<uint64_t> g_declared_forward_boundary_windows{0};
std::atomic<uint64_t> g_published_row_bindings{0};
std::atomic<uint64_t> g_declared_backward_inputs{0};
std::atomic<uint64_t> g_declared_backward_windows{0};
std::atomic<uint64_t> g_declared_epilogue_windows{0};

// Recorded nodes that touch one storage, guarded by lazy_graph_mutex().
// Readers run before the next write to it; writers (pending, in record order)
// run before any later access.
struct LazyAccess {
  std::vector<std::weak_ptr<DeferredNode>> readers;
  std::vector<std::shared_ptr<DeferredNode>> writers;
};

struct HostRowsCopy {
  std::weak_ptr<const XdnaVirtualValue> value;
  uint64_t epoch;
  bool matches(const std::shared_ptr<XdnaVirtualValue>& current, uint64_t version) const {
    return current && epoch == version && value.lock() == current;
  }
};

// A dW batch pins just the BO, never the tensor's StorageImpl. Dropping a
// StorageImpl pin could enter its pending-write fence from inside that very
// write. This owner has no fence or back-reference to the allocation.
struct DwBiasBo {
  CachedBo buffer;
  ~DwBiasBo() { if (buffer.bo) bo_cache().release(buffer); }
};

namespace adam_engine { struct PackedParameter; }

struct XdnaAllocation {
  uint64_t magic = kXdnaAllocationMagic;
  ShimBo* bo = nullptr;
  std::shared_ptr<DwBiasBo> dw_bias_bo;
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
  std::optional<allocation_version::Stamp> canonical_pack_stamp;
  std::vector<std::shared_ptr<adam_engine::PackedParameter>> canonical_packs;
  // A read-only canonical NCHW import already paid for by a forward reader.
  // It is never the logical owner or a source for an incompatible grid.
  std::optional<allocation_version::Stamp> imported_raster_stamp;
  std::vector<int64_t> imported_raster_shape;
  std::shared_ptr<XdnaConvRows> imported_raster;
  // One compact-to-tiled P-only result per allocation; never optimizer ownership.
  std::optional<dense_linear::WeightLayout> dense_p_order;
  std::optional<allocation_version::Stamp> dense_p_stamp;
  std::shared_ptr<Conv3x3wPacked> dense_p;
  std::shared_ptr<Conv3x3wPacked> dense_cold_f, dense_cold_d;
  std::optional<allocation_version::Stamp> dense_first_stamp;
  bool dense_cold_bias=false;
  std::optional<allocation_version::Stamp> dense_vote_stamp;
  std::array<uint64_t,2> dense_votes{};

  // This storage's own lazy value, and the storages whose lazy values read
  // this one.  Any access to this storage materializes those dependents first:
  // a write would change their input.  Both guarded by virtual_mutex.
  std::mutex virtual_mutex;
  // Lazy metadata token, not a BO owner. Epochs can restart when storage
  // replaces its allocation, even while the StorageImpl remains alive.
  std::shared_ptr<const allocation_version::Identity> identity;
  std::shared_ptr<XdnaVirtualValue> virtual_value;
  // A canonical CPU copy is separate from the still-valid device rows.
  std::optional<HostRowsCopy> host_rows_copy;
  std::shared_ptr<XdnaChannelStats> channel_stats;
  // A chain pool's indices: its index rows (struct XdnaPoolIndex).
  std::shared_ptr<struct XdnaPoolIndex> pool_index;
  // A stem conv's input rows (struct XdnaStemRows), for its dW.
  std::shared_ptr<struct XdnaStemRows> stem_rows;
  // A stride-2 conv's input phases (struct XdnaPhaseRows), for its dW.
  std::shared_ptr<struct XdnaPhaseRows> phase_rows;
  // Failed preservation must restore unfinished reads without allocating.
  std::list<c10::weak_intrusive_ptr<c10::StorageImpl>> dependents;
  // Unfolded BatchNorm affines that read this storage (XdnaAffine).
  std::list<std::weak_ptr<XdnaAffine>> affine_readers;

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
void copy_receipt(const DeferredNode*, const char* route, const char* detail);
void copy_route(const char* route, const char* detail);
void account_clone_host_copy();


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
  // Python scalar promotion depends on this flag, not only rank and dtype.
  if (t.unsafeGetTensorImpl()->is_wrapped_number()) alias.unsafeGetTensorImpl()->set_wrapped_number(true);
  return alias;
}

void wait_pending_host_write(XdnaAllocation* allocation) {
  std::shared_ptr<DeferredHostJob> pending;
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    pending = allocation->pending_host_write;
  }
  if (pending) {
    ScopedNativeSpan span("deferred.host_wait");
    if (!pending->consumed.exchange(true) && pending->ends_dw_epoch) async_dw_epoch_end();
    pending->run_or_wait();
  }
}

// A host write to a previously observed root retires its device value but
// can leave the completed host job in the allocation. A completed job with
// no value cannot hide a newer deferred coefficient buffer.
bool has_unresolved_host_value(XdnaAllocation& allocation) {
  std::shared_ptr<DeferredHostJob> pending;
  {
    std::lock_guard<std::mutex> guard(allocation.pending_mutex);
    pending=allocation.pending_host_write;
  }
  if(!pending)return false;
  std::lock_guard<std::mutex> guard(pending->m);
  return pending->state!=DeferredHostJob::State::Done || pending->err || pending->value;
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
  // A new logical writer cannot inherit rows retained by an earlier host read.
  {
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    allocation->virtual_value.reset();
    allocation->host_rows_copy.reset();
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
    ScopedNativeSpan span("bo.tensor_readback");
    TORCH_CHECK(
        shim_bo_sync_from_device(allocation->bo) == 0,
        "XDNA sync-from-device failed: ",
        shim_last_error());
    allocation->coherency = XdnaCoherency::Clean;
  }
}

bool allocation_matches(const std::optional<allocation_version::Stamp>& stamp, XdnaAllocation& allocation);
void materialize_virtual(c10::StorageImpl* storage, XdnaAllocation* allocation, bool retain_rows = false);
at::Tensor cpu_alias(const at::Tensor& tensor);
std::atomic<uint64_t> g_bn_affine_folds{0};  // BatchNorm affines folded on the host (tests)

const XdnaAffine::Values& XdnaAffine::values() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (auto* device = std::get_if<Device>(&state_)) {
    TORCH_CHECK((device->width == 64 || device->width == 128) &&
                    device->blocks.size() == (device->channels + device->width - 1) / device->width,
                "XDNA BatchNorm affine has invalid device blocks");
    Values v;
    v.scale.resize(device->channels);
    v.shift.resize(device->channels);
    for (size_t block = 0; block < device->blocks.size(); ++block) {
      const auto& buffer = device->blocks[block];
      TORCH_CHECK(shim_bo_sync_from_device(buffer->bo) == 0,
                  "failed to sync BatchNorm affine: ", shim_last_error());
      const auto* bytes = static_cast<const uint8_t*>(buffer->ptr);
      for (size_t ch = 0; ch < device->width && block * device->width + ch < device->channels; ++ch) {
        const size_t half = ch / 64, lane = ch % 64;
        const size_t tile = (lane / 8) * 64 + lane % 8;
        uint16_t scale;
        float shift;
        std::memcpy(&scale, bytes + half * 4096 + tile * 2, sizeof scale);
        std::memcpy(&shift, bytes + half * 4096 + 1024 + tile * 4, sizeof shift);
        v.scale[block * device->width + ch] = float(c10::BFloat16(scale, c10::BFloat16::from_bits()));
        v.shift[block * device->width + ch] = shift;
      }
    }
    state_ = std::move(v);
  }
  if (auto* bn = std::get_if<BatchNorm>(&state_)) {
    // A read of the parameter alone: its own dependents need no write barrier.
    const auto read = [](const at::Tensor& t, const std::optional<allocation_version::Stamp>& version) {
      if (!t.defined()) return at::Tensor();
      auto* allocation = allocation_from_tensor(t);
      TORCH_CHECK(allocation_matches(version, *allocation),
                  "XDNA BatchNorm parameter changed before its affine was folded");
      materialize_virtual(t.storage().unsafeGetStorageImpl(), allocation);
      sync_host(allocation);
      // cpu_alias() also preserves readers, including this affine. The
      // explicit materialize/sync above already completed this read's bytes.
      return cpu_alias_unchecked(t).to(at::kFloat).contiguous();
    };
    const auto w = read(bn->weight, bn->weight_version), b = read(bn->bias, bn->bias_version);
    const size_t C = bn->mean.size();
    Values v;
    v.scale.resize(C);
    v.shift.resize(C);
    // ATen's affine: alpha = invstd * weight, beta = bias - mean * alpha, in fp32.
    for (size_t c = 0; c < C; ++c) {
      const float wc = w.defined() ? w.const_data_ptr<float>()[c] : 1.0f;
      const float bc = b.defined() ? b.const_data_ptr<float>()[c] : 0.0f;
      v.scale[c] = wc * bn->invstd[c];
      v.shift[c] = bc - bn->mean[c] * v.scale[c];
    }
    state_ = std::move(v);
    g_bn_affine_folds.fetch_add(1, std::memory_order_relaxed);
  }
  return std::get<Values>(state_);
}

// The segment's affine as kernel arguments (nullptr, nullptr: none).
std::pair<const float*, const float*> affine_data(const XdnaLazySegment& seg) {
  if (!seg.affine) return {nullptr, nullptr};
  const auto& v = seg.affine->values();
  return {v.scale.data(), v.shift.data()};
}

XdnaAllocation* xdna_allocation_of(const c10::StorageImpl* storage);
allocation_version::Stamp allocation_stamp(XdnaAllocation& allocation);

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

// This legacy tensor lookup uses allocation_from_tensor's graph safety net.
// Metadata-only callers must use a raw allocation, not this tensor wrapper.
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

void materialize_virtual(c10::StorageImpl* storage, XdnaAllocation* allocation, bool retain_rows);

// Device-to-device row binding uses the existing guard without calling
// this helper. Only host consumers pay the readback after the output fence.
const uint16_t* host_rows_base(const XdnaConvRows& rows) {
  if(rows.npu && rows.npu->host_readback_pending.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> guard(rows.npu->subs_mutex);
    if(rows.npu->host_readback_pending.load(std::memory_order_relaxed)) {
      TORCH_CHECK(shim_bo_sync_from_device(rows.npu->bo)==0,"row observer readback failed: ",shim_last_error());
      rows.npu->host_readback_pending=false;
    }
  }
  return rows.base;
}

// dst (contiguous NCHW of `sizes`) = the tensor kept in `rows`.
void unpack_rows_into(const XdnaConvRows& rows, uint16_t* dst, at::IntArrayRef sizes) {
  const int64_t C = sizes[1];
  for (int64_t nb = 0; nb * 128 < C; ++nb) {
    xdna_conv3x3w_unpack_output_strips_range_stats_bf16(
        host_rows_base(rows) + nb * rows.block_stride, dst, int(sizes[0]), int(sizes[2]), int(sizes[3]),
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

at::Tensor contiguous_segment_source(const at::Tensor& source) {
  // Host C kernels require NCHW. Only a real host reader normalizes a view,
  // and its caller must own this result until the last pointer read.
  // Do not enter ensure_host_current here: a dependent can already hold its
  // own value mutex while it reads this source.
  make_source_readable(source);
  return source.is_contiguous() ? source : cpu_alias_unchecked(source).contiguous();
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

// A BF16 source read. Its tensor retains the exact logical view.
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
// Normalized copies and row buffers outlive their borrowed descriptors.
struct PackedSegments {
  std::vector<XdnaPackSegment> values;
  std::vector<at::Tensor> sources;
  std::vector<std::shared_ptr<XdnaConvRows>> rows;
};
PackedSegments pack_segments(const std::vector<XdnaLazySegment>& segments) {
  PackedSegments out;
  int c0 = 0;
  for (const auto& seg : segments) {
    const int channels = int(seg.source.size(1));
    const auto [scale, shift] = affine_data(seg);
    at::Tensor normalized;
    if (!seg.source.is_contiguous()) normalized=contiguous_segment_source(seg.source);
    const auto& source=normalized.defined() ? normalized : seg.source;
    XdnaPackSegment ps{static_cast<const uint16_t*>(source.const_data_ptr()), c0, channels,
                       int(seg.up), 1, 0, 0, scale, shift, int(seg.act), seg.slope,
                       nullptr, 0, 0, 0, 0, 0, seg.dy, seg.dx};
    if (normalized.defined()) out.sources.push_back(std::move(normalized));
    else if (auto rows = rows_of(seg.source)) {
      ps.rows = host_rows_base(*rows);
      ps.block_stride = long(rows->block_stride);
      ps.row_stride = long(rows->row_stride);
      ps.rows_s = int(rows->strips);
      ps.rows_so = int(rows->strip_out);
      ps.rows_wp = int(rows->wp);
      out.rows.push_back(std::move(rows));
    }
    out.values.push_back(ps);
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
    deps.remove_if([](const auto& w) { return w.expired(); });
    deps.push_back(tensor.storage().getWeakStorageImpl());
  }
  // Keep the coherency state: a recycled buffer may hold CPU-dirty lines, and
  // if this value is dropped unread the buffer must return to the cache dirty.
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->virtual_value = std::move(value);
  g_lazy_created.fetch_add(1, std::memory_order_relaxed);
}

at::Tensor snapshot_ready_rows(const at::Tensor& reference, const std::shared_ptr<XdnaConvRows>& rows) {
  auto snapshot = xdna_empty_like_layout(reference);
  if (!snapshot.is_contiguous() || !snapshot.sizes().equals(reference.sizes())) return {};
  auto value = std::make_shared<XdnaVirtualValue>();
  value->rows = rows;
  set_virtual_value(snapshot, std::move(value));
  return snapshot;
}

bool ready_row_value(const XdnaVirtualValue& value) {
  return value.rows && value.rows->buffer && value.rows->base && value.rows->npu &&
      value.segments.empty() && value.operands.empty() && value.composite == XdnaVirtualValue::Composite::None;
}

void clear_virtual_value(XdnaAllocation* allocation) {
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->virtual_value.reset();
  allocation->host_rows_copy.reset();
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
          host_rows_base(*rows) + nb * rows->block_stride, dst, int(B), int(sizes[2]), int(sizes[3]), int(rows->strips),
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
    auto rows = seg.up == 1 && seg.source.is_contiguous() ? rows_of(seg.source) : nullptr;
    if (rows) {
      for (int64_t nb = 0; nb * 128 < n; ++nb) {
        xdna_conv3x3w_unpack_output_strips_range_stats_bf16(
            host_rows_base(*rows) + nb * rows->block_stride, dst, int(B), int(sizes[2]), int(sizes[3]),
            int(rows->strips), int(rows->strip_out), int(std::min<int64_t>(128, n - nb * 128)), int(C_total),
            int(c0 + nb * 128), 0, int(rows->rows), nullptr, nullptr, long(rows->row_stride));
      }
      if (seg.affine || seg.act != XdnaAct::None) {
        const auto [scale, shift] = affine_data(seg);
        xdna_pointwise_planes_bf16(dst, int(B), int(C_total), int(c0), int(n), long(hw),
                                   scale, shift, int(seg.act), seg.slope);
      }
    } else {
      if (rows_of(seg.source)) make_source_readable(seg.source);
    }
    c0 += n;
  }
  // The other segments, at the offsets pack_segments assigns in order.
  auto input = pack_segments(value.segments);
  std::vector<XdnaPackSegment> keep;
  for (auto sg : input.values) {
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

void materialize_virtual(c10::StorageImpl* storage, XdnaAllocation* allocation, bool retain_rows) {
  run_pending_value(allocation);
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  auto value = allocation->virtual_value;
  if (!value) return;
  const auto epoch = allocation->write_epoch.load();
  const bool raw_rows = ready_row_value(*value);
  if (raw_rows && allocation->host_rows_copy && allocation->host_rows_copy->matches(value, epoch)) {
    if (!retain_rows) {
      // Mutable/unknown aliases must invalidate the device representation
      // before a CPU kernel can partially write or throw.
      allocation->virtual_value.reset();
      allocation->host_rows_copy.reset();
    }
    return;
  }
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
  if (retain_rows && raw_rows) {
    allocation->host_rows_copy = HostRowsCopy{value, epoch};
  } else {
    allocation->virtual_value.reset();
    allocation->host_rows_copy.reset();
  }
  allocation->coherency = XdnaCoherency::HostDirty;
  g_lazy_materialized.fetch_add(1, std::memory_order_relaxed);
  if (lazy_debug()) {
    std::fprintf(stderr, "lazy materialize %s rows=%d composite=%d\n", c10::str(out.sizes()).c_str(),
                 int(bool(value->rows)), int(value->composite));
    void* frames[24];
    backtrace_symbols_fd(frames, backtrace(frames, 24), 2);
  }
  record_lazy_write(value->rows ? "rows" : "values", t0);
}

struct SavedFieldRoot {at::Tensor tensor;int64_t values;};
using SavedSnapshot = std::variant<at::Tensor,SavedFieldRoot>;
using SavedValueFactory = std::function<SavedSnapshot(const at::Tensor&)>;
enum class ReadPreservation { AllReaders, DeviceOnly };

const at::Tensor& saved_snapshot_root(const SavedSnapshot& snapshot) {
  const auto* field=std::get_if<SavedFieldRoot>(&snapshot);
  return field ? field->tensor : std::get<at::Tensor>(snapshot);
}
at::Tensor saved_snapshot_view(const SavedSnapshot& snapshot,const at::Tensor& reference) {
  const auto& root=saved_snapshot_root(snapshot);
  if (!root.defined() || !root.is_contiguous() || root.storage_offset()!=0 || root.dtype()!=reference.dtype()) return {};
  const auto* field=std::get_if<SavedFieldRoot>(&snapshot);
  if (!field) return root.sizes().equals(reference.sizes()) ? root : at::Tensor{};
  if (root.scalar_type()!=at::kBFloat16 || field->values<=0 || field->values!=root.numel() || reference.is_neg() || reference.is_conj()) return {};
  if (reference.is_contiguous() && reference.storage_offset()==0 && reference.numel()==field->values)
    return root.as_strided(reference.sizes(),reference.strides(),0);
  try {
    const state_field_view::View view(field->values,reference.storage_offset(),
        reference.sizes().vec(),reference.strides().vec());
    return root.as_strided(reference.sizes(),reference.strides(),view.offset);
  } catch (const std::invalid_argument&) {return {};}
    catch (const std::overflow_error&) {return {};}
}
struct SavedValueVersion {
  allocation_version::Stamp stamp;
  std::shared_ptr<XdnaVirtualValue> original;
  SavedSnapshot snapshot;
};

bool preserve_saved_reader(XdnaAllocation* source, c10::StorageImpl* storage,
                               std::optional<SavedValueVersion>& saved, const SavedValueFactory& field_snapshot = {}) {
  auto* target = xdna_allocation_of(storage);
  if (!target || target == source) return false;
  const auto stamp = allocation_stamp(*source);
  std::shared_ptr<XdnaVirtualValue> original, reader;
  uint64_t reader_epoch;
  {
    std::scoped_lock lock(source->virtual_mutex, target->virtual_mutex);
    original = source->virtual_value;
    reader = target->virtual_value;
    reader_epoch = target->write_epoch.load();
    if ((!original || !ready_row_value(*original)) && !field_snapshot) return false;
    if (!reader || source->pending_value.load() || target->pending_value.load() ||
        !stamp.matches(source->identity, source->write_epoch.load())) return false;
  }
  const bool plain_rows = original && ready_row_value(*original);
  const at::Tensor* reference = nullptr;
  for (const auto* parts : {&reader->segments, &reader->operands}) for (const auto& part : *parts) {
    if (!part.source.defined() || xdna_allocation_of(part.source.storage().unsafeGetStorageImpl()) != source) continue;
    if (part.source_epoch != stamp.epoch || part.source.is_neg() || part.source.is_conj()) return false;
    if (plain_rows) {
      if (part.source.sizes() != c10::IntArrayRef(original->sizes) ||
          part.source.strides() != c10::IntArrayRef(original->strides) ||
          part.source.storage_offset() != original->storage_offset || part.source.dtype() != original->dtype) return false;
    } else if (!field_snapshot) return false;
    reference = &part.source;
  }
  if (!reference) return false;
  if (saved && (saved->original != original ||
                !saved->stamp.matches(source->identity, source->write_epoch.load()))) return false;
  if (!saved) {
    SavedSnapshot snapshot=plain_rows ? SavedSnapshot{snapshot_ready_rows(*reference,original->rows)} : field_snapshot(*reference);
    if (!saved_snapshot_view(snapshot,*reference).defined()) return false;
    auto* private_allocation=xdna_allocation_of(saved_snapshot_root(snapshot).storage().unsafeGetStorageImpl());
    if (!private_allocation || private_allocation==source) return false;
    saved.emplace(SavedValueVersion{stamp,original,std::move(snapshot)});
  }
  auto next = std::make_shared<XdnaVirtualValue>(*reader);
  const auto* private_allocation=xdna_allocation_of(saved_snapshot_root(saved->snapshot).storage().unsafeGetStorageImpl());
  const auto snapshot_epoch=private_allocation->write_epoch.load();
  for (auto* parts : {&next->segments, &next->operands}) for (auto& part : *parts) {
    if (part.source.defined() && xdna_allocation_of(part.source.storage().unsafeGetStorageImpl()) == source) {
      auto view=saved_snapshot_view(saved->snapshot,part.source);
      if (!view.defined()) return false;
      part.source=std::move(view);
      part.source_epoch = snapshot_epoch;
    }
  }
  // The snapshot has real independent storage. A provider must complete
  // its device copy before returning, never advertise a future value here.
  std::scoped_lock lock(source->virtual_mutex, target->virtual_mutex);
  if (source->virtual_value != original || saved->original != original || target->virtual_value != reader ||
      target->write_epoch.load() != reader_epoch || !stamp.matches(source->identity, source->write_epoch.load()) ||
      !saved->stamp.matches(source->identity, source->write_epoch.load())) return false;
  target->virtual_value = std::move(next);
  target->host_rows_copy.reset();
  return true;
}

// Before any access to `allocation`: materialize the lazy values that read it.
void materialize_dependents(XdnaAllocation* allocation, const SavedValueFactory& field_snapshot = {},
                            ReadPreservation mode = ReadPreservation::AllReaders) {
  std::list<c10::weak_intrusive_ptr<c10::StorageImpl>> deps, remaining;
  std::list<std::weak_ptr<XdnaAffine>> affines;
  {
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    if (allocation->dependents.empty() && allocation->affine_readers.empty()) return;
    deps.swap(allocation->dependents);
    if (mode == ReadPreservation::AllReaders) affines.swap(allocation->affine_readers);
  }
  // Affine folds read this storage only (no further dependents), so they
  // cannot re-enter this list.
  try {
    while (!affines.empty()) {
      if (auto affine = affines.front().lock()) (void)affine->values();
      affines.pop_front();
    }
  } catch (...) {
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    allocation->affine_readers.splice(allocation->affine_readers.begin(), affines);
    allocation->dependents.splice(allocation->dependents.begin(), deps);
    throw;
  }
  std::optional<SavedValueVersion> saved_value;
  try {
    while (!deps.empty()) {
      auto storage = deps.front().lock();
      if (storage)
        if (auto* dep = xdna_allocation_of(storage.get()))
          if (!preserve_saved_reader(allocation, storage.get(), saved_value, field_snapshot)) {
            if (mode == ReadPreservation::DeviceOnly) {
              remaining.splice(remaining.end(), deps, deps.begin());
              continue;
            }
            materialize_virtual(storage.get(), dep);
          }
      deps.pop_front();
    }
  } catch (...) {
    // Keep the failed read and its tail ahead of readers registered during
    // preservation. A retry must not permit the write to bypass them.
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    remaining.splice(remaining.end(), deps);
    allocation->dependents.splice(allocation->dependents.begin(), remaining);
    throw;
  }
  if (!remaining.empty()) {
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    allocation->dependents.splice(allocation->dependents.begin(), remaining);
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
    ScopedNativeSpan span("bo.tensor_sync_to_device");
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

void retire_observed_device_value(XdnaAllocation* allocation) {
  std::shared_ptr<DeferredHostJob> reader;
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    reader = allocation->pending_host_write;
  }
  if (!reader) return;
  std::lock_guard<std::mutex> guard(reader->m);
  if (reader->state == DeferredHostJob::State::Done) reader->value.reset();
}

void mark_host_dirty(const at::Tensor& tensor) {
  if (tensor.defined() && tensor.device().type() == kXdnaType) {
    auto* allocation = allocation_from_tensor(tensor);
    clear_virtual_value(allocation);
    allocation->coherency = XdnaCoherency::HostDirty;
    ++allocation->write_epoch;
    retire_observed_device_value(allocation);
  }
}

void mark_device_dirty(const at::Tensor& tensor) {
  if (tensor.defined() && tensor.device().type() == kXdnaType) {
    auto* allocation = allocation_from_tensor(tensor);
    clear_virtual_value(allocation);
    allocation->coherency = XdnaCoherency::DeviceDirty;
    ++allocation->write_epoch;
    retire_observed_device_value(allocation);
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
// (chain_exec::stem_shift_input), attached to the input it was made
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

// A tensor's phases as a phase run wrote them (half-grid rows of 4 C
// channels, phase 2a + b at channel (2a + b) C, the producer's prologue
// applied, every padding position 0), attached to the tensor they were made
// from: a stride-2 conv's input (forward) or a transposed conv's gradient (its
// dX stage, TransposedSplit::phases).  The dW reads them in place: the 3x3
// stride-2 and 4x4 dWs all of them (`phases`, [B, 4 C, H/2, W/2]), a 1x1
// stride-2 dW phase (0, 0) (`phase00`, [B, C, H/2, W/2], the same rows; forward
// only, else undefined), instead of a host phase split and pack.
struct XdnaPhaseRows {
  at::Tensor phases, phase00;
  // The dual split publishes the primary, unexpanded dW operand. It is not
  // a CPU-readable tensor and never selects the padded-phase dW recipe.
  std::shared_ptr<XdnaConvRows> dw_compact;
  // The view they were made from: another view of the storage is other data.
  std::vector<int64_t> sizes, strides;
  int64_t offset = 0;
  uint64_t epoch = 0;
};
void attach_phase_rows(const at::Tensor& t, std::shared_ptr<XdnaPhaseRows> pr) {  // null: detach
  auto* allocation = allocation_from_tensor(t);
  if (pr) {
    pr->epoch = allocation->write_epoch.load();
    pr->sizes = t.sizes().vec();
    pr->strides = t.strides().vec();
    pr->offset = t.storage_offset();
  }
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  allocation->phase_rows = std::move(pr);
}
std::shared_ptr<XdnaPhaseRows> phase_rows_of(const at::Tensor& t) {
  if (!is_xdna(t)) return nullptr;
  auto* allocation = allocation_from_tensor(t);
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  auto pr = allocation->phase_rows;
  if (!pr || pr->epoch != allocation->write_epoch.load() || pr->offset != t.storage_offset() ||
      pr->sizes != t.sizes().vec() || pr->strides != t.strides().vec())
    return nullptr;
  return pr;
}
// stem_shift_input' tap geometry: kernel row s d + a + p meets input row
// s (i + d) + a; 3x3 tap ty of shift group gy has d = ty - 1 + shift(gy),
// shift(gy) = dmin + 3 gy + 1; groups per axis G.  Calls f(channel of (gy,
// gx, a, b) at c = 0, ty, tx, ky, kx) for every pair inside the kernel.
template <typename F>
void stem_shift_taps(int64_t K, int64_t s, int64_t p, int64_t C, F&& f) {
  const auto geometry = conv_input_geometry::stem_shift(K, s, p, C);
  const int64_t dmin = geometry.first, G = geometry.groups;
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
      const bool host_dirty = allocation->coherency == XdnaCoherency::HostDirty;
      if (allocation->dw_bias_bo) {
        // Batch pins only read buffer.bo. Cache recycling waits for the
        // last pin and observes the allocation's final host-dirty flag.
        allocation->dw_bias_bo->buffer.host_dirty = host_dirty;
      } else {
        bo_cache().release(CachedBo{allocation->bo, allocation->mapped, allocation->bytes, host_dirty});
      }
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

XdnaAllocation* xdna_allocation_of(const c10::StorageImpl* storage) {
  if (storage == nullptr || storage->data_ptr().get_deleter() != &XdnaAllocator::deleter)
    return nullptr;
  auto* a = static_cast<XdnaAllocation*>(storage->data_ptr().get_context());
  return a != nullptr && a->magic == kXdnaAllocationMagic ? a : nullptr;
}

// Identity creation is lazy for tracked values, not every tensor allocation.
// Neither a stamp nor its empty identity token owns the allocation or BO.
std::shared_ptr<const allocation_version::Identity> allocation_identity(XdnaAllocation& allocation, bool create) {
  std::lock_guard<std::mutex> lock(allocation.virtual_mutex);
  if (create && !allocation.identity) allocation.identity = std::make_shared<const allocation_version::Identity>();
  return allocation.identity;
}
allocation_version::Stamp allocation_stamp(XdnaAllocation& allocation) {
  const auto identity = allocation_identity(allocation, true);
  return {identity, allocation.write_epoch.load(std::memory_order_acquire)};
}
bool allocation_matches(const std::optional<allocation_version::Stamp>& stamp, XdnaAllocation& allocation) {
  if (!stamp) return false;
  const auto epoch = allocation.write_epoch.load(std::memory_order_acquire);
  return allocation_version::matches(stamp, allocation_identity(allocation, false), epoch) &&
         allocation.write_epoch.load(std::memory_order_acquire) == epoch;
}

bool tensor_view_matches(const at::Tensor& tensor, const step_graph::Tensor& view) {
  return tensor.defined() && tensor.device().type() == kXdnaType && view.xdna &&
         tensor.sizes() == c10::IntArrayRef(view.sizes) && tensor.strides() == c10::IntArrayRef(view.strides) &&
         tensor.storage_offset() == view.offset && c10::toString(tensor.scalar_type()) == view.dtype;
}

bool completed_gradient_rows(const at::Tensor& tensor);

// Prerequisite inspection must not execute pending graph or tensor work.
deferred_jobs::Inputs pending_dw_inputs(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.device().type() != kXdnaType) return deferred_jobs::Known{};
  auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if (!allocation) return deferred_jobs::Opaque{};
  std::shared_ptr<DeferredHostJob> job;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    job = allocation->pending_host_write;
  }
  if (job) {
    std::lock_guard<std::mutex> lock(job->m);
    if (job->state == DeferredHostJob::State::Done && !job->err) return deferred_jobs::Known{};
    return job->inputs;
  }
  if (allocation->pending_value.load(std::memory_order_acquire)) return deferred_jobs::Opaque{};
  if(completed_gradient_rows(tensor)) return deferred_jobs::Known{};
  std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
  return allocation->virtual_value ? deferred_jobs::Inputs{deferred_jobs::Opaque{}}
                                   : deferred_jobs::Inputs{deferred_jobs::Known{}};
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

std::optional<at::Tensor> try_read_row_scalar(const at::Tensor& tensor);
at::Tensor cpu_readonly(const at::Tensor& tensor) {
  if (auto scalar=try_read_row_scalar(tensor)) return std::move(*scalar);
  if (is_xdna(tensor)) {
    auto* allocation = allocation_from_tensor(tensor);
    bool rows = false;
    {
      std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
      rows = allocation->virtual_value && ready_row_value(*allocation->virtual_value);
    }
    if (rows) {
      materialize_virtual(tensor.storage().unsafeGetStorageImpl(), allocation, true);
      sync_host(allocation);
      return cpu_alias_unchecked(tensor);
    }
  }
  // TODO(B3/C1): other scalar formats still materialize their full parent.
  // Replace that compatibility path when their semantic point recipes exist.
  return cpu_alias(tensor);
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
  job->inputs = src_job->inputs;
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
    account_clone_host_copy();
    return;
  }
  if (auto scalar=try_read_row_scalar(src)) {
    account_clone_host_copy();
    cpu_alias(dst).copy_(*scalar, false);
    mark_host_dirty(dst);
    return;
  }
  auto src_cpu = cpu_readonly(src);
  if (src.numel() == 0) {
    return;
  }
  account_clone_host_copy();
  if (src.scalar_type() == dst.scalar_type() &&
      src.is_contiguous() && dst.is_contiguous() &&
      !src.is_conj() && !src.is_neg() && !dst.is_conj() && !dst.is_neg()) {
    std::memcpy(
        dst.mutable_data_ptr(),
        src_cpu.const_data_ptr(),
        static_cast<size_t>(src.numel()) * src.element_size());
    mark_host_dirty(dst);
    return;
  }

  // XDNA canonical storage is page-aligned host/SVM memory. Re-expose the
  // same bytes as non-owning CPU tensors so ATen handles dtype conversion and
  // arbitrary strides without staging allocations.
  auto dst_cpu = cpu_alias(dst);
  dst_cpu.copy_(src_cpu, false);
  mark_host_dirty(dst);
}

bool try_halfword_device_copy(const at::Tensor& src, const at::Tensor& dst);

at::Tensor copy_from_and_resize(
    const at::Tensor& src,
    const at::Tensor& dst) {
  if (dst.device().type() == kXdnaType) {
    resize_xdna_(dst, src.sym_sizes(), std::nullopt);
  } else {
    dst.resize_(src.sizes());
  }
  if (!try_halfword_device_copy(src,dst)) {
    copy_route("mapped_cpu","device copy declined (resize)");
    host_storage_copy(src,dst);
  }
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
  if (!try_halfword_device_copy(src,dst)) {
    copy_route("mapped_cpu","device copy declined");
    host_storage_copy(src,dst);
  }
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

void record_native_span(const char* name, std::chrono::steady_clock::time_point start,
                        std::chrono::steady_clock::time_point end) {
  const uint64_t tid = std::hash<std::thread::id>()(std::this_thread::get_id());
  std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
  mapped_cpu_timeline_spans().push_back({tid, name, start.time_since_epoch().count(), end.time_since_epoch().count()});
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
    if (profile_timeline()) record_native_span(name_, start_, end);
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
  int pending = 0, done = 0, conflicts = 0, failed = 0, total = 0;  // current batch
  int running = 0;                                    // builds in flight
  int jobs = 0;
  bool announced = false;
  bool thread_started = false;
  std::chrono::steady_clock::time_point t0{}, last_print{};

  // Independent compiler jobs can use every logical CPU. The shared slot
  // limit applies across engine families, not once per worker pool.
  int max_jobs() {
    if (jobs == 0) {
      int n = 0;
      if (const char* raw = std::getenv("XDNA_BUILD_JOBS")) n = std::atoi(raw);
      if (n <= 0) {
        const int cpus = static_cast<int>(std::thread::hardware_concurrency());
        n = std::max(1, cpus);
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
          if (std::getenv("XDNA_LAZY_GRAPH_DEBUG")) {
            const auto rss = execution_pipeline::parent_rss();
            std::fprintf(stderr, "torch-xdna2: NPU kernel programs: %d/%d checked, %s elapsed, RssAnon=%lld kB RssShmem=%lld kB\n",
                         done, total, duration(elapsed()).c_str(), rss.anon_kb, rss.shmem_kb);
          } else {
            std::fprintf(stderr, "torch-xdna2: NPU kernel programs: %d/%d checked, %s elapsed\n",
                         done, total, duration(elapsed()).c_str());
          }
          std::fflush(stderr);
        }
        cv.wait_for(lock, seconds(1));
      }
    }
  }

  void add() {
    std::lock_guard<std::mutex> lock(m);
    if (pending == 0) {
      done = conflicts = failed = total = 0;
      announced = false;
      t0 = std::chrono::steady_clock::now();
    }
    if (!thread_started) {
      std::thread([this] { progress_loop(); }).detach();
      thread_started = true;
    }
    ++pending;
    ++total;
    cv.notify_all();
  }

  void finish(program_build::Completion outcome) {
    std::lock_guard<std::mutex> lock(m);
    TORCH_CHECK(pending > 0, "NPU build completed without queued work");
    ++done;
    conflicts += outcome == program_build::Completion::Conflict;
    failed += outcome == program_build::Completion::Failed;
    if (--pending == 0 && announced) {
      std::fprintf(stderr,
          "torch-xdna2: NPU kernel programs: %d ready, %d verified resource conflicts, %d failed in %s\n",
          done - conflicts - failed, conflicts, failed, duration(elapsed()).c_str());
      std::fflush(stderr);
    }
    cv.notify_all();
  }
  void finish(bool ok) {
    finish(ok ? program_build::Completion::Ready : program_build::Completion::Failed);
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

std::mutex& program_compiler_mutex() {
  static auto* value = new std::mutex();
  return *value;
}
std::shared_ptr<program_build::Service>& program_compiler_slot() {
  static auto* value = new std::shared_ptr<program_build::Service>();
  return *value;
}
std::shared_ptr<program_build::Service> program_compiler_service() {
  std::lock_guard<std::mutex> lock(program_compiler_mutex());
  return program_compiler_slot();
}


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

// Keep the coherency classes separate but charge their idle BOs to
// one byte budget. Live owners (including replay and published views) never
// enter this pool and cannot be evicted.
enum class PackedPoolKind : size_t { Input, Output, Rows, SplitRaster };
void destroy_pooled_packed(Conv3x3wPacked* p) noexcept {
  auto* bo = p->bo;
  delete p; // release sub-BO handles before the parent handle
  if (bo) shim_bo_free(bo);
}
using UnpooledPacked = std::unique_ptr<Conv3x3wPacked, decltype(&destroy_pooled_packed)>;
class PackedPool {
 public:
  static constexpr size_t default_limit = size_t(512) << 20;
  explicit PackedPool(size_t limit = default_limit, bool one_per_size = false)
      : limit_(limit), one_per_size_(one_per_size) {}
  size_t limit() const { return limit_; }
  UnpooledPacked take(PackedPoolKind kind, size_t bytes, const std::array<int64_t, 5>* tag = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& pool = bins_[size_t(kind)];
    auto [first, end] = pool.equal_range(bytes);
    if (first == end) return {nullptr, destroy_pooled_packed};
    if (tag) {
      const auto matching = std::find_if(first, end, [&](const auto& entry) { return entry.second->shape == *tag; });
      if (matching != end) first = matching;
      else if (kind == PackedPoolKind::SplitRaster) return {nullptr, destroy_pooled_packed};
    }
    UnpooledPacked result(first->second, destroy_pooled_packed);
    pool.erase(first);
    bytes_ -= bytes;
    return result;
  }
  void release(PackedPoolKind kind, Conv3x3wPacked* p) noexcept {
    if (shim_dispatch_poisoned()) return; // an in-flight device may still use it
    UnpooledPacked owned(p, destroy_pooled_packed);
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      auto& bin = bins_[size_t(kind)];
      if (p->bytes > limit_ - bytes_ || (one_per_size_ && bin.contains(p->bytes))) return;
      bin.emplace(p->bytes, p);
      bytes_ += p->bytes;
      owned.release();
    } catch (...) { // allocation pressure must not escape a shared_ptr deleter
    }
  }
  size_t bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return bytes_;
  }
 private:
  const size_t limit_;
  const bool one_per_size_;
  mutable std::mutex mutex_;
  std::array<std::multimap<size_t, Conv3x3wPacked*>, 4> bins_;
  size_t bytes_ = 0;
};
PackedPool& packed_buffers() {
  static auto* pool = new PackedPool;
  return *pool;
}
std::shared_ptr<Conv3x3wPacked> share_pooled_packed(UnpooledPacked owner, PackedPoolKind kind,
                                                  PackedPool& pool = packed_buffers()) {
  return {owner.release(), [kind, &pool](Conv3x3wPacked* p) { pool.release(kind, p); }};
}

PackedPool& dense_update_buffers() {
  // Dense P/M/V generations can exceed the general 512 MiB pool by
  // themselves. Keep just one idle BO per exact size, with a hard cap;
  // live saved fields still prevent recycling their owning generation.
  static auto* pool = new PackedPool(size_t(2) << 30, true);
  return *pool;
}

// Replay (step 4, increment 4): a flush of a graph seen before takes its
// buffers in the same order as last time, so the k-th buffer it acquires is
// the one its k-th acquire got then (same addresses: its submissions'
// patched streams repeat, ReplayArena::Instr).  A buffer is reused only if
// nothing else holds it any more (a result tensor kept from last step gets a
// fresh one; its submission is then patched again).
// A graph records from its first qualifying flush. At most
// StepPlanCache::kArenas are kept (least recently used freed first).
// Instruction bytes per dispatch.  One large instruction buffer cannot be
// placed in the driver's instruction pool even when smaller ones can (resnet18:
// a 5.4 MB weight update failed with CREATE_BO EAGAIN after every evictor ran,
// 2.9 MB worked), so a submission's streams go out in dispatches of at most
// this many bytes, in order, on the same program (no switch).
// TODO: the partition (plan B5) counts instruction memory; revisit the bound
// with the pool's measured size and fragmentation.
constexpr size_t kMaxDispatchInstrBytes = size_t(2) << 20;

// One uploaded dispatch of a submission's joined stream.
using InstrPiece = instruction_cache::Piece;

struct ReplayArena {
  struct Buf {
    bool out = false;  // acquire_npu_out (else acquire_packed)
    std::shared_ptr<Conv3x3wPacked> p;
  };
  std::vector<Buf> bufs;
  size_t next = 0, retained_bytes = 0;
  static constexpr size_t max_retained_bytes = size_t(128) << 20;
  // Per submission of the flush (in order): its program, the signature of
  // its stream keys and target addresses, its uploaded stream.
  using Instr = instruction_cache::Record;
  // Stable records let the helper evict completed submissions while another
  // submission extends or runs the same flush's arena.
  std::mutex instr_mutex;
  std::vector<std::shared_ptr<Instr>> instr;
  size_t next_instr = 0;
  // Flushes running on it (any thread): the instruction evictor skips it.
  std::atomic<int> active{0};

  void clear() {
    instr.clear();
    bufs.clear();
    retained_bytes = 0;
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
    if (i < bufs.size() && bufs[i].p) {
      retained_bytes -= bufs[i].p->bytes;
      bufs[i] = {};
    }
    // Replay is an address cache, not a requirement to retain every
    // transient BO. A fresh address invalidates the instruction signature.
    if (bytes <= max_retained_bytes - retained_bytes) {
      if (i >= bufs.size()) bufs.resize(i + 1);
      bufs[i] = {out, p};
      retained_bytes += bytes;
    }
    return p;
  }
};
thread_local ReplayArena* g_replay = nullptr;
thread_local ReplayArena::Instr* g_replay_instr = nullptr;
std::atomic<uint64_t> g_replay_instr_clock{0};
instruction_cache::ResidentBudget& replay_instruction_budget() {
  static auto* budget = new instruction_cache::ResidentBudget(size_t(64) << 20);
  return *budget;
}

std::shared_ptr<Conv3x3wPacked> acquire_packed_fresh(size_t bytes);
std::shared_ptr<Conv3x3wPacked> acquire_npu_out_fresh(size_t bytes, PackedPool& pool = packed_buffers());
std::shared_ptr<Conv3x3wPacked> acquire_packed(size_t bytes) {
  if (g_replay) return g_replay->take(false, bytes, [&] { return acquire_packed_fresh(bytes); });
  return acquire_packed_fresh(bytes);
}
std::shared_ptr<Conv3x3wPacked> acquire_npu_out(size_t bytes) {
  auto out=g_replay ? g_replay->take(true,bytes,[&]{return acquire_npu_out_fresh(bytes);}) : acquire_npu_out_fresh(bytes);
  out->host_readback_pending=false; // new ownership, before a new producer publishes it
  return out;
}

std::shared_ptr<Conv3x3wPacked> acquire_packed_fresh(size_t bytes) {
  auto buf = packed_buffers().take(PackedPoolKind::Input, bytes);
  if (!buf) {
    buf.reset(new Conv3x3wPacked());
    buf->bo = shim_bo_alloc(xdna_device(), nullptr, bytes, 2, 0);
    TORCH_CHECK(buf->bo, "failed to allocate conv3x3w input: ", shim_last_error());
    buf->ptr = shim_bo_map(buf->bo);
    TORCH_CHECK(buf->ptr, "failed to map conv3x3w input: ", shim_last_error());
    buf->bytes = bytes;
    std::memset(buf->ptr, 0, bytes);
  }
  return share_pooled_packed(std::move(buf), PackedPoolKind::Input);
}

// An NPU output buffer the CPU only ever reads.  Host memory is not coherent
// with NPU writes: a dirty cache line the CPU left in an output buffer (e.g. a
// recycled tensor) can be written back after the NPU wrote it, silently
// replacing its result.  So outputs never come from the tensor allocator, and
// a new buffer is flushed once.
std::shared_ptr<Conv3x3wPacked> acquire_npu_out_fresh(size_t bytes, PackedPool& pool) {
  auto buf = pool.take(PackedPoolKind::Output, bytes);
  if (!buf) {
    buf.reset(new Conv3x3wPacked());
    buf->bo = shim_bo_alloc(xdna_device(), nullptr, bytes, 2, 0);
    TORCH_CHECK(buf->bo, "failed to allocate conv3x3w output: ", shim_last_error());
    buf->ptr = shim_bo_map(buf->bo);
    TORCH_CHECK(buf->ptr, "failed to map conv3x3w output: ", shim_last_error());
    buf->bytes = bytes;
    TORCH_CHECK(shim_bo_sync_to_device(buf->bo) == 0,
                "failed to sync conv3x3w output: ", shim_last_error());
  }
  buf->host_dirty = false;  // the CPU only reads it
  return share_pooled_packed(std::move(buf), PackedPoolKind::Output, pool);
}

// The dual split writes just the aligned prefixes of live pixels. Every
// other word must remain zero across exact-grid reuse. Neither host-written
// rows nor general NPU outputs can supply that guarantee.
std::shared_ptr<Conv3x3wPacked> acquire_split_raster(size_t bytes, const std::array<int64_t,5>& grid) {
  constexpr auto kind = PackedPoolKind::SplitRaster;
  auto buffer = packed_buffers().take(kind, bytes, &grid);
  if (!buffer) {
    ScopedNativeSpan cold("dw.compact_split_zero_halo");
    buffer.reset(new Conv3x3wPacked());
    buffer->bo = shim_bo_alloc(xdna_device(), nullptr, bytes, 2, 0);
    TORCH_CHECK(buffer->bo, "compact split: cannot allocate its zero-halo raster: ", shim_last_error());
    buffer->ptr = shim_bo_map(buffer->bo);
    TORCH_CHECK(buffer->ptr, "compact split: cannot map its zero-halo raster: ", shim_last_error());
    buffer->bytes = bytes;
    buffer->shape = grid;
    std::memset(buffer->ptr, 0, bytes);
    TORCH_CHECK(shim_bo_sync_to_device(buffer->bo) == 0, "compact split: cannot initialize its zero halo: ", shim_last_error());
  }
  buffer->host_dirty = false;
  return share_pooled_packed(std::move(buffer), kind);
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
  auto buf = packed_buffers().take(PackedPoolKind::Rows, bytes, &tag);
  if (!buf) {
    buf.reset(new Conv3x3wPacked());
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
  return share_pooled_packed(std::move(buf), PackedPoolKind::Rows);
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
  PackedSegments packed;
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
  in.packed = pack_segments(in.segments);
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
      x.packed.values.data(), int(x.packed.values.size()), static_cast<uint16_t*>(buf.ptr),
      int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3]), int(g.s), int(g.so),
      halo_zero ? 1 : 0, int(chunks), 0, int(groups));
  TORCH_CHECK(shim_bo_sync_to_device(buf.bo) == 0,
              "failed to sync conv3x3w input: ", shim_last_error());
}

std::array<int64_t, 12> packed_tag_of(const at::Tensor& t, int64_t chunks) {
  const auto& version = t.unsafeGetTensorImpl()->version_counter();
  return {reinterpret_cast<int64_t>(t.const_data_ptr()),
          version.enabled() ? static_cast<int64_t>(version.current_version()) : int64_t(-1),
          static_cast<int64_t>(write_epoch_of(t)),
          t.size(0), t.size(1), t.size(2), t.size(3),
          t.stride(0), t.stride(1), t.stride(2), t.stride(3), chunks};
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
// partial_chunks: a dW operand (dw_operand_rows), whose padded channels only
// reach discarded gradient rows or columns.
std::shared_ptr<XdnaConvRows> conv_direct_input(const at::Tensor& x, bool partial_chunks = false);

// Stage 7: x as rows in an NPU buffer plus the per-channel pointwise the
// conv prologue applies to them (seg null: the rows as they are), when a conv
// with the prologue can read it.  keep holds both alive.
struct ConvPrologueInput {
  std::shared_ptr<XdnaConvRows> rows;
  const XdnaLazySegment* seg = nullptr;
  std::shared_ptr<XdnaVirtualValue> keep;
};
std::optional<ConvPrologueInput> conv_prologue_input(const at::Tensor& x);
// Defined with conv_prologue_input: one chunk's prologue B object.
void write_prologue_object(uint8_t* o, const XdnaLazySegment* seg, int64_t c0, int64_t channels,
                           int64_t wp, int64_t h, int64_t m_total, int64_t row0);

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

// A build-declared scratch handoff in the existing 256 MiB region ABI.
// Completion markers must not extend a saved tensor or its sub-buffer.
struct StreamScratchBinding {
  uint32_t argument = 0;
  uint64_t region_bytes = 0;
  size_t bytes = 0;

  static std::optional<StreamScratchBinding> parse(const std::map<std::string, int64_t>& value) {
    if (value.empty()) return std::nullopt;
    TORCH_CHECK(value.size() == 3 && value.count("argument") && value.count("region_bytes") && value.count("bytes"),
                "XDNA stream scratch: expected argument, region_bytes and bytes");
    const auto arg = value.at("argument"), region = value.at("region_bytes"), size = value.at("bytes");
    constexpr int64_t kRegion = int64_t(1) << 28;
    TORCH_CHECK(arg >= 0 && arg < 5 && region >= kRegion && region % kRegion == 0 && size >= 16 &&
                    size <= kRegion && size % 16 == 0,
                "XDNA stream scratch: invalid argument, address region or size");
    return StreamScratchBinding{static_cast<uint32_t>(arg), static_cast<uint64_t>(region), static_cast<size_t>(size)};
  }

  void patch(std::vector<uint32_t>& words, ShimBo* base, ShimBo* scratch) const {
    for (size_t i = 4; i + 11 < words.size();) {
      if ((words[i] & 0xFF) != 0x81 || words[i + 1] != 48) {
        ++i;
        continue;
      }
      const uint64_t old = uint64_t(words[i + 10]) | (uint64_t(words[i + 11]) << 32);
      if (words[i + 8] == argument && old >= region_bytes) {
        TORCH_CHECK(old - region_bytes <= bytes - 16, "XDNA stream scratch: address patch outside the binding");
        const uint64_t address = shim_bo_address(scratch) + old - region_bytes - shim_bo_address(base);
        words[i + 8] = 0;
        words[i + 10] = static_cast<uint32_t>(address);
        words[i + 11] = static_cast<uint32_t>(address >> 32);
      }
      i += 12;
    }
  }
};

// The window conv engines' geometry (conv3x3w.py): output channels per
// block, input channels per K step, output rows per group.
struct XdnaConv3x3wRuntime {
  static constexpr int64_t kN = 128;
  static constexpr int64_t kKStep = 64;
  static constexpr int64_t kGroupOutRows = 2048;
  static constexpr int64_t kGroupRows = 2182;
  static constexpr int64_t kMaxGroups = 1024;
  static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }
};
// XDNA_CONV3X3W=0 keeps every conv chain on the host (set at registration).
std::atomic<bool> g_conv_engines{false};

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
struct Conv3x3wDwInputs {
  std::shared_ptr<XdnaConvRows> input, gradient;
};
struct CapturedDwRows {
  std::shared_ptr<XdnaConvRows> rows;
  explicit CapturedDwRows(std::shared_ptr<XdnaConvRows> value):rows(std::move(value)) {
    TORCH_CHECK(rows,"captured dW operand has no rows");
  }
};
using DwOperand=std::variant<at::Tensor,CapturedDwRows>;
struct DwOperands {DwOperand input,gradient;};
DwOperand dw_operand(const at::Tensor& tensor,const std::shared_ptr<XdnaConvRows>& rows) {
  return rows ? DwOperand{CapturedDwRows{rows}} : DwOperand{tensor};
}
struct OrderedDwBias {
  program_stream::Stream stream;
  at::Tensor original;
  std::optional<allocation_version::Stamp> stamp;
  std::optional<XdnaConvRows> rows;
  std::shared_ptr<Conv3x3wPacked> partials;
  uint64_t offset;
};

struct Conv3x3wDwJob {
  // A scalar invocation identity, not a retained node. Clearing completed
  // operands also clears this origin; missing origin never means no work.
  std::optional<uint64_t> producer;
  std::shared_ptr<const program_selection::Program> program;  // whole-step choice; none means compatibility image
  std::shared_ptr<const deferred_batches::Bound> batch;  // metadata only, bound before a pending job is claimed
  std::shared_ptr<Conv3x3wPacked> x_buf, d_buf;
  std::shared_ptr<XdnaConvRows> x_rows, d_rows;
  std::weak_ptr<DwBiasBo> bias_target;
  std::optional<OrderedDwBias> ordered_bias;
};

using Conv3x3wDwPlan = dw_stream::Plan;

at::Tensor xdna_empty_like_shape(c10::SymIntArrayRef sizes, at::ScalarType dtype);

at::Tensor attach_dw_bias(Conv3x3wDwJob& job, int64_t channels) {
  const dw_stream::BiasSum layout(channels);
  auto padded = xdna_empty_like_shape({c10::SymInt(layout.output_bytes() / 2)}, at::kBFloat16);
  prepare_npu_output(padded);
  auto* allocation = allocation_from_tensor(padded);
  auto owner = std::make_shared<DwBiasBo>();
  owner->buffer = CachedBo{allocation->bo, allocation->mapped, allocation->bytes, false};
  allocation->dw_bias_bo = owner;
  job.bias_target = owner;
  // Adopt a unique logical root, not an AD view of the padded allocation.
  padded.unsafeGetTensorImpl()->set_sizes_contiguous({channels});
  return padded;
}

struct DwBiasDeviceValue final : deferred_jobs::DeviceValue {
  std::shared_ptr<DeferredHostJob> computation;
  std::shared_ptr<DwBiasBo> owner;
  allocation_version::Stamp stamp;
  int64_t channels;
  DwBiasDeviceValue(std::shared_ptr<DeferredHostJob> job, std::shared_ptr<DwBiasBo> buffer,
                    allocation_version::Stamp version, int64_t count)
      : computation(std::move(job)), owner(std::move(buffer)), stamp(std::move(version)), channels(count) {}
};

void bind_dw_bias(const at::Tensor& bias, const std::shared_ptr<DeferredHostJob>& computation) {
  if (!bias.defined()) return;
  auto reader = std::make_shared<DeferredHostJob>([computation] { computation->run_or_wait(); });
  reader->inputs = computation->inputs;
  set_pending_host_write(bias, reader);
  mark_device_dirty(bias);
  auto* allocation=allocation_from_tensor(bias);
  std::lock_guard<std::mutex> lock(reader->m);
  reader->value=std::make_shared<const DwBiasDeviceValue>(computation,allocation->dw_bias_bo,
      allocation_stamp(*allocation),bias.size(0));
}
std::shared_ptr<Conv3x3wDwJob> make_dw_job(const Conv3x3wDwPlan& plan,const DwOperands& operands,Conv3x3wDwInputs rows) {
  auto job=std::make_shared<Conv3x3wDwJob>();
  job->x_rows=std::move(rows.input);job->d_rows=std::move(rows.gradient);
  job->producer=planned_deferred_producer("dw");job->program=planned_dw_program();
  if (job->producer) g_planned_dw_job_origins.fetch_add(1,std::memory_order_relaxed);
  if (!plan.x_rs)
    if (const auto* input=std::get_if<at::Tensor>(&operands.input)) job->x_buf=take_packed(*input,plan.chunks);
  return job;
}
struct DwInputPreparation;
Conv3x3wDwInputs prepare_dw_field_inputs(const Conv3x3wDwPlan& geometry,Conv3x3wDwInputs published={});

// conv3x3w_dw.S2_COLS: dW column -> (phase, kernel row on the half grid).
constexpr int kDwStride2Cols[6][2] = {{0, 1}, {1, 1}, {2, 0}, {2, 1}, {3, 0}, {3, 1}};

bool npu_adam_weight(const at::Tensor& weight);  // adam_engine: its optimizer state is on the NPU already

// A loaded program (xclbin) and the words of the streams its submissions
// join, keyed by stream name: a window program (a fragment set's
// name, conv3x3w-<program>.xclbin) or the weight-update program (dW and Adam
// streams, "dw:" / "adam:" keys).
struct ChainProgram {
  std::string name;
  std::optional<program_kernel::Identity> program;
  // Guards dispatch state: the weight-update program is also submitted
  // from the async dW helper thread (run_dw_batch).
  std::mutex mutex;
  std::filesystem::path directory;  // verified source-bound stream binaries
  std::vector<InstrPiece> instr;  // the last submission's dispatches (outside a replay arena)
  bool stream_uploads = false;
  bool xclbin_requested = false;
  std::optional<StreamScratchBinding> scratch_binding;
  std::shared_ptr<Conv3x3wPacked> scratch;
};

// The program this thread is submitting (submit holds its mutex while it
// allocates the stream; locking it again would be undefined).
thread_local ChainProgram* g_submitting = nullptr;

// Every ChainProgram (process lifetime): under instruction-memory pressure
// the kept stream of one not submitting now is freed (re-uploaded on its next
// submission).
void register_chain_program(ChainProgram* prog) {
  static std::mutex mutex;
  static auto* programs = new std::vector<ChainProgram*>();
  static const bool evictor = [] {
    instr_evictors().push_back([] {
      std::lock_guard<std::mutex> lock(mutex);
      for (auto* p : *programs) {
        if (p == g_submitting) continue;
        std::unique_lock<std::mutex> busy(p->mutex, std::try_to_lock);
        if (!busy || std::none_of(p->instr.begin(), p->instr.end(), [](const auto& pc) { return pc.bo; })) continue;
        for (auto& pc : p->instr)
          if (pc.bo) shim_bo_free(pc.bo);
        p->instr.clear();
        return true;
      }
      return false;
    });
    return true;
  }();
  (void)evictor;
  std::lock_guard<std::mutex> lock(mutex);
  if (std::find(programs->begin(), programs->end(), prog) == programs->end()) programs->push_back(prog);
}

#include "determinism_fixture.h"

// Stream joining and submission (defined with the chain executor; every
// engine family's submissions go through submit()).
namespace chain_exec {
struct Target {
  ShimBo* bo;
  uint64_t off;
};
using Targets = std::map<uint32_t, std::vector<Target>>;
void patch_targets(std::vector<uint32_t>& w, const Targets& t, ShimBo* base);
void join(std::vector<uint32_t>& out, const std::vector<uint32_t>& s);
using StreamList = program_stream::StreamList;
void submit(ChainProgram& prog, std::span<const program_stream::Stream> stream, std::vector<Targets>& targets, ShimBo* base,
            const char* phase);
}  // namespace chain_exec

class DeferredDwRows;
struct XdnaConv3x3wDwRuntime {
  static constexpr int64_t kKStep = dw_stream::kKStep;
  static constexpr int64_t kGroupOutRows = dw_stream::kGroupOutRows;
  static constexpr int64_t kGroupRows = 2182;
  // Beyond 15 chunks a packed operand's fill takes one group per task
  // (conv3x3w_dw.py per_task: the shim stride limit).
  static constexpr int64_t kMaxChunks = dw_stream::kMaxChunks;
  static constexpr int64_t kAcc = dw_output_layout::core_values;
  static constexpr int64_t kCols = dw_output_layout::columns, kRows = dw_output_layout::rows;

  std::mutex mutex;

  static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

  static std::optional<Conv3x3wDwPlan> geometry(
      const at::Tensor& input,
      const at::Tensor& grad_output,
      const at::Tensor& weight,
      c10::SymIntArrayRef stride,
      c10::SymIntArrayRef padding,
      c10::SymIntArrayRef dilation,
      bool transposed,
      c10::SymIntArrayRef output_padding,
      const c10::SymInt& groups) {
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
    const dw_operand_geometry::Request request{
        {input.size(0), input.size(1), input.size(2), input.size(3)},
        {grad_output.size(0), grad_output.size(1), grad_output.size(2), grad_output.size(3)},
        {weight.size(0), weight.size(1), weight.size(2), weight.size(3)}, stride[0] == 2 ? 2 : 1, 1, false};
    if (const auto* retained = planned_dw_geometry(request)) return *retained;
    return dw_stream::geometry(request.input, request.gradient, request.weight, request.stride == 2, conv3x3w_strips);
  }

  // The tensor whose rows the dW reads as X in place: the input, or for
  // stride 2 the phase run's rows attached to it (its four phases as channels,
  // the layout stride2_phases packs); undefined: X is packed on the host.
  static at::Tensor direct_x(const Conv3x3wDwPlan& p, const at::Tensor& input) {
    if (!p.stride2) return input;
    auto pr = phase_rows_of(input);
    return pr ? pr->phases : at::Tensor();
  }

  static std::optional<dw_stream::DirectRows> describe_row_input(
      const Conv3x3wDwPlan& p,const XdnaConvRows& rows,int64_t channels) {
    if (!rows.npu || !rows.npu->ptr || !rows.base || rows.row_stride<=0 || rows.margin<0 ||
        channels<=0 || channels>dw_stream::kMaxDirectInputChunks*kKStep) return std::nullopt;
    const auto base=reinterpret_cast<uintptr_t>(rows.base),buffer=reinterpret_cast<uintptr_t>(rows.npu->ptr);
    if (base<buffer || (base-buffer)%sizeof(uint16_t)) return std::nullopt;
    try {
      const auto margin=adam_layout::layout_product(rows.margin,rows.row_stride);
      const auto start=(base-buffer)/sizeof(uint16_t);
      if (uint64_t(margin)>start) return std::nullopt;
      const auto span=adam_layout::layout_product(
          adam_layout::layout_sum(adam_layout::layout_product(p.groups,kGroupOutRows),dw_stream::direct_tail(p.wp)),rows.row_stride);
      const int64_t stride=channels>rows.row_stride ? rows.block_stride : 0;
      if (stride && stride<span) return std::nullopt;
      const auto last=adam_layout::layout_product(((channels+63)/64-1)*64/rows.row_stride,stride);
      const auto extent=adam_layout::layout_sum(last,span);
      const auto first=start-uint64_t(margin),capacity=rows.npu->bytes/sizeof(uint16_t);
      if (rows.strips!=p.strips || rows.wp!=p.wp || first>capacity || uint64_t(extent)>capacity-first) return std::nullopt;
      return dw_stream::DirectRows{rows.row_stride,stride};
    } catch (const std::invalid_argument&) {return std::nullopt;}
      catch (const std::overflow_error&) {return std::nullopt;}
  }

  // Actual published rows can run pending materialization. This is execution
  // preparation, never a shape/layout query during whole-step lowering.
  static Conv3x3wDwInputs prepare_row_inputs(Conv3x3wDwPlan& p,const DwOperands& operands) {
    // Stage 6: operands still in directly readable rows are read there (the
    // forward or dX conv read them the same way and packed nothing).  Only
    // rows on this plan's grid (wp, strips). A stride-1 grid wider than one
    // packed window is one wide strip (dw_stream::geometry), the forward's
    // wide-grid rows: the kernel's windows sit at dy * wp, any wp.
    // The dW reads its groups' rows and a window tail from the first margin
    // row (operand_bo): all inside the buffer.
    // Rows of more channels than one row hold are 128-channel blocks: the
    // stream steps block_stride elements per block (conv_direct_input).
    const auto capture=[&](const DwOperand& operand,bool input,int64_t channels) {
      std::shared_ptr<XdnaConvRows> rows;
      if (const auto* captured=std::get_if<CapturedDwRows>(&operand)) rows=captured->rows;
      else {
        const auto& tensor=std::get<at::Tensor>(operand);
        const auto source=input ? direct_x(p,tensor) : tensor;
        if (source.defined()) {
          rows=conv_direct_input(source,true);
          if(!rows && (!input || !p.stride2) && is_xdna(tensor) && tensor.is_contiguous() &&
             !tensor.storage_offset() && !tensor.is_neg() && !tensor.is_conj()) {
            if(auto* allocation=allocation_from_tensor(tensor)) {
              std::lock_guard<std::mutex> lock(allocation->packed_mutex);
              if(allocation->imported_raster && tensor.sizes().equals(allocation->imported_raster_shape) &&
                 allocation_matches(allocation->imported_raster_stamp,*allocation))
                rows=allocation->imported_raster;
            }
          }
        }
      }
      const auto layout=rows ? describe_row_input(p,*rows,channels) : std::nullopt;
      TORCH_CHECK(layout || !std::holds_alternative<CapturedDwRows>(operand),
                  "captured dW rows differ from their declared grid");
      if (!layout) rows.reset();
      else if (input) {p.x_rs=layout->stride;p.x_bs=layout->block_stride;}
      else {p.d_rs=layout->stride;p.d_bs=layout->block_stride;}
      return rows;
    };
    Conv3x3wDwInputs result{capture(operands.input,true,p.cin),capture(operands.gradient,false,p.cout)};
    // Wider stride-two is a resident-only route: never replace these
    // exact published phase/dY rows with CPU phase packing.
    if(p.stride2 && p.wp>dw_stream::kMaxPackedWp)
      TORCH_CHECK(result.input && result.gradient,"XDNA missing coverage: wide stride-two dW needs resident phase and dY raster bands");
    // Wide grids and extended input-channel passes have no packed X format.
    // Missing boundary rows use the existing host-written direct format.
    if ((p.wp > dw_stream::kMaxPackedWp || p.chunks > dw_stream::kMaxChunks) && !p.x_rs) {
      p.x_rs = p.chunks * kKStep; p.x_host = true;
    }
    if (p.wp > dw_stream::kMaxPackedWp) {
      if (!p.d_rs) { p.d_rs = p.cochunks * kKStep; p.d_host = true; }
    }
    return result;
  }

  static Conv3x3wDwInputs prepare_row_inputs(Conv3x3wDwPlan& p,const at::Tensor& input,const at::Tensor& gradient,
                                            const Conv3x3wDwInputs& prepared={}) {
    return prepare_row_inputs(p,{dw_operand(input,prepared.input),dw_operand(gradient,prepared.gradient)});
  }

  static void describe_passes(Conv3x3wDwPlan& p) {
    const auto recipe = dw_stream::recipe(p);
    p.passes = dw_stream::describe(recipe, {dw_stream::input_rows(p.x_rs, p.x_bs), dw_stream::input_rows(p.d_rs, p.d_bs)});
  }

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
    auto p = geometry(input, grad_output, weight, stride, padding, dilation, transposed, output_padding, groups);
    if (!p) return std::nullopt;
    prepare_row_inputs(*p, input, grad_output);
    describe_passes(*p);
    return p;
  }

  ShimBo* alloc(size_t bytes, void** ptr) {
    auto* bo = shim_bo_alloc(xdna_device(), nullptr, bytes, 2, 0);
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

  // X and dY packed for the kernel, snapshots taken while backward runs: the
  // deferred dW then reads neither tensor, so later writes to them (in-place
  // ops, dY reuse) cannot change the gradient.  x_buf / d_buf are the copies
  // the forward and dX runs already packed, else null and packed here.
  void pack_operands(const DwOperands& operands,const Conv3x3wDwPlan& p,Conv3x3wDwJob& job) {
    auto& x_buf = job.x_buf;
    auto& d_buf = job.d_buf;
    // Row capture already selected and retained these exact immutable operands.
    const bool x_phases = p.stride2;
    TORCH_CHECK(bool(job.x_rows) == (p.x_rs && !p.x_host) && bool(job.d_rows) == (p.d_rs && !p.d_host),
                "XDNA conv3x3w_dw: direct operands changed after planning");
    xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
    // Tiled dY needs zero halo columns, which the dX run's packed copy (real
    // neighbours) does not have: repack it.
    if (p.strips > 1) d_buf.reset();
    // rows_stride > 0: host-written direct rows of that stride (a wide grid).
    auto pack = [&](std::shared_ptr<Conv3x3wPacked>& buf,const DwOperand& operand,const char* role,int64_t chunks,
                    bool halo_zero, bool phases, int64_t rows_stride) {
      const auto* tensor=std::get_if<at::Tensor>(&operand);
      TORCH_CHECK(tensor,"captured dW rows cannot fall back to tensor packing");
      const auto& t=*tensor;
      if (rows_stride) buf.reset();  // a packed copy has the other format
      if (buf) return;
      ScopedMappedCpu pack_phase("npu_conv3x3w.dw.pack");
      const auto value = virtual_value_of(t);
      const bool affine_x = role[0] == 'X' && value &&
          std::any_of(value->segments.begin(), value->segments.end(),
                      [](const auto& segment) { return bool(segment.affine); });
      if (affine_x)
        record_host_placement(c10::str("dW X affine host packing ", t.sizes()));
      else
        record_host_placement(c10::str("dW ", role, " host packing"));
      if (lazy_debug()) {  // step 7 census: why a dW operand is a host pack
        const auto rows = conv_direct_input(t, true);
        std::string form = "a host tensor";
        if (rows) form = "per-op rows on another grid";
        else if (value && value->composite != XdnaVirtualValue::Composite::None) form = "a composite value";
        else if (value && value->rows) {
          const auto& r = *value->rows;
          form = "value rows (npu " + std::to_string(bool(r.npu)) + ", block stride " + std::to_string(r.block_stride) +
                 ", row stride " + std::to_string(r.row_stride) + ", zero padding " + std::to_string(r.zero_padding) + ", consumable " + std::to_string(bool(consumable_value_of(t))) + ")";
        } else if (value) {
          form = std::to_string(value->segments.size()) + " segment(s)";
          for (const auto& sg : value->segments)
            form += std::string(" [") + (sg.affine ? "affine " : "") + (sg.act == XdnaAct::None ? "" : "act ") +
                    (sg.up != 1 ? "up " : "") + (virtual_value_of(sg.source) && virtual_value_of(sg.source)->rows ? "of rows" : "of a tensor") + "]";
        }
        const char* why = form.c_str();
        std::fprintf(stderr, "lazy dW packs %s %s on the host: %s (dW grid wp %lld strips %lld; rows wp %lld strips %lld)\n",
                     role, c10::str(t.sizes()).c_str(), why, (long long)p.wp, (long long)p.strips,
                     (long long)(rows ? rows->wp : 0), (long long)(rows ? rows->strips : 0));
      }
      // A lazy X is packed from its sources, as the forward pack does: never
      // through the tensor's host bytes, whose materialization would drop
      // rows that later stages still read (they would then repack them).
      auto t_in = conv_pack_input(t);
      if (rows_stride) {
        // Zero-padded rows on the dW's grid: padding positions and channels
        // past the tensor's stay zero (both operands need that).
        const size_t bytes = static_cast<size_t>((p.groups * kGroupOutRows + dw_stream::direct_tail(p.wp)) * rows_stride * 2);
        buf = acquire_packed(bytes);
        std::memset(buf->ptr, 0, bytes);
        // Not a packed copy: a later pack of this pooled buffer must zero it.
        buf->shape = {-1, 0, 0, 0, 0};
        xdna_rows_pack_segments_bf16(t_in.packed.values.data(), int(t_in.packed.values.size()), static_cast<uint16_t*>(buf->ptr),
                                     int(t.size(0)), int(t.size(1)), int(p.h), int(p.w), int(p.wp), int(rows_stride));
        TORCH_CHECK(shim_bo_sync_to_device(buf->bo) == 0, "failed to sync conv3x3w_dw rows: ", shim_last_error());
        return;
      }
      std::vector<int64_t> sizes(t.sizes().begin(), t.sizes().end());
      if (phases) {
        t_in.packed.values = stride2_phases(t_in.packed.values, p.real_cin);
        sizes = {p.batch, p.cin, p.h, p.w};
      }
      buf = acquire_packed(static_cast<size_t>(p.groups * chunks * kGroupRows * kKStep * 2));
      pack_conv3x3w_input(*buf, t_in, sizes, chunks, halo_zero);
    };
    if (!p.x_rs || p.x_host) pack(x_buf, operands.input,"X",p.chunks, false, x_phases, p.x_host ? p.x_rs : 0);
    if (!p.d_rs || p.d_host) pack(d_buf, operands.gradient,"dY",p.cochunks, true, false, p.d_host ? p.d_rs : 0);
  }

  // The device buffer of an operand: packed, or rows from padded row 0
  // (flushed: the host wrote them).
  ShimBo* operand_bo(const Conv3x3wDwPlan& p, const std::shared_ptr<Conv3x3wPacked>& buf,
                     const std::shared_ptr<XdnaConvRows>& rows, int64_t chunks, int64_t block_stride) {
    if (!rows) return buf->bo;
    flush_for_npu_read(*rows->npu, "conv3x3w_dw rows");
    const auto rs = rows->row_stride;
    const size_t row0 = static_cast<size_t>(
        rows->base - rows->margin * rs - static_cast<const uint16_t*>(rows->npu->ptr)) * 2;
    // Blocks: the last chunk's block start plus one block's read extent.
    const int64_t last = block_stride ? (chunks - 1) * 64 / rs * block_stride : 0;
    return rows->npu->sub(row0, static_cast<size_t>((last + (p.groups * kGroupOutRows + dw_stream::direct_tail(p.wp)) * rs) * 2));
  }

  // gw [cout][cin][3][3] bf16 (host memory) = dW of the conv, from the packed
  // operands of pack_operands().
  // C [6 col][4 row][3 dx][8 ci blk][4 co blk][8 ci][8 co] fp32 of pass i
  // into gw [cout][cin][3][3] bf16 (stride 2: the phase conv's dW); column =
  // 3 * local input chunk + dy, row = 32-channel slice of the 128 outputs.
  static dw_output_layout::Pass describe_output_pass(const Conv3x3wDwPlan& p, size_t i) {
    if (p.chunks <= 0 || p.cochunks <= 0 || p.chunks > (p.stride2 ? kMaxChunks : dw_stream::kMaxDirectInputChunks) || p.cochunks > kMaxChunks ||
        (p.stride2 && p.chunks % 4)) throw std::invalid_argument("invalid dW output pass geometry");
    const int64_t input_passes = p.stride2 ? p.chunks / 4 : ceil_div(p.chunks, 2);
    const int64_t output_passes = ceil_div(p.cochunks, 2);
    if (i >= size_t(input_passes * output_passes)) throw std::out_of_range("dW output pass index");
    const int64_t ci_pass = static_cast<int64_t>(i) / output_passes;
    const int64_t co_pass = static_cast<int64_t>(i) % output_passes;
    std::array<dw_output_layout::Column, dw_output_layout::columns> columns;
    for (int64_t col = 0; col < kCols; ++col)
      columns[size_t(col)] = {
          p.stride2 ? (kDwStride2Cols[col][0] * (p.chunks / 4) + ci_pass) * 64 : (2 * ci_pass + col / 3) * 64,
          p.stride2 ? kDwStride2Cols[col][1] : col % 3};
    return {p.cin, p.cout, 2 * co_pass * 64, columns};
  }
  static void unpack_pass(uint16_t* gw, const Conv3x3wDwPlan& p, size_t i, const float* cf) {
    const auto layout = describe_output_pass(p, i);
    layout.for_each_value([&](int64_t source, int64_t destination) {
      gw[destination] = c10::BFloat16(cf[source]).x;
    });
  }
  // The passes' _g streams (conv3x3w_dw --g-state): the dW written into the
  // G slots of a parameter's optimizer state s (adam.py's order), no
  // output sync or unpack.
  bool state_ready(const Conv3x3wDwPlan& p) {
    // Stride 2 (_s_g): whole 128-channel blocks of real input chunks.
    return p.chunks % (p.stride2 ? 8 : 2) == 0 && p.cochunks % 2 == 0;
  }

  // The dW passes into s's G, appended to `joined` with their buffer patches
  // moved onto `base` (any-BO patching, as the chains): one submission per
  // weight (compute_state), or every weight's and the optimizer step's
  // (adam_engine::run_fused).  The caller holds the mutex, the kernel loaded.
  // One pass's output tile, C [6 col][4 row][3 dx][8 ci blk][4 co blk][8 ci][8 co] fp32.
  static constexpr size_t kPassBytes = static_cast<size_t>(kCols * kRows * kAcc) * 4;
  // A job's passes into C tiles, pass i at off + i * kPassBytes of c_out, as
  // entries of a weight-update submission on `prog` ("dw:" keys).
  // The selected image loads their words (selected_chain_program).
  void pass_entries(chain_exec::StreamList& stream, std::vector<chain_exec::Targets>& targets,
                    ShimBo* c_out, uint64_t off, const Conv3x3wDwPlan& p, const Conv3x3wDwJob& job,
                    ShimBo* bias_bo = nullptr) {
    ShimBo* x_bo = operand_bo(p, job.x_buf, job.x_rows, p.chunks, p.x_bs);
    ShimBo* d_bo = operand_bo(p, job.d_buf, job.d_rows, p.cochunks, p.d_bs);
    for (size_t i = 0; i < p.passes.size(); ++i) {
      const auto& key = p.passes[i].first;
      const auto name = program_stream::catalogue().submission_key("conv3x3w_dw", key);
      stream.push_back({"conv3x3w_dw", name, p.passes[i].second, {}});
      targets.push_back({{0, {{x_bo, 0}}}, {1, {{d_bo, 0}}}, {2, {{c_out, off + i * kPassBytes}}}});
      if (bias_bo && i < size_t(ceil_div(p.cochunks, 2))) {
        const dw_stream::BiasSum bias(p.cout);
        const auto with_bias = bias.attach(p.passes[i]);
        stream.back().key = program_stream::catalogue().submission_key("conv3x3w_dw", with_bias.first);
        stream.back().arguments = with_bias.second;
        targets.back()[4] = {{bias_bo, uint64_t(bias.offset_bytes(i))}};
      }
    }
  }
  // Tee the same completed producer tiles into a flat member's G. The raw
  // result is still written, so saved host readers never depend on mutable S.
  void flat_pass_entries(chain_exec::StreamList& stream, std::vector<chain_exec::Targets>& targets,
                         ShimBo* c_out, uint64_t off, const Conv3x3wDwPlan& p, const Conv3x3wDwJob& job,
                         const dw_stream::FlatGradient& flat, ShimBo* state, uint64_t state_offset, ShimBo* bias_bo = nullptr) {
    flat.validate(p);
    TORCH_CHECK(state, "flat dW output has no state buffer");
    const size_t first = stream.size();
    pass_entries(stream, targets, c_out, off, p, job, bias_bo);
    for (size_t i = first; i < stream.size(); ++i) {
      const auto output = flat.pass(p.passes[i - first]);
      const auto final = targets[i].count(4) ? dw_stream::BiasSum(p.cout).attach({output.key, output.args}) :
                                             dw_stream::Pass{output.key, output.args};
      stream[i].key = program_stream::catalogue().submission_key("conv3x3w_dw", final.first);
      stream[i].arguments = final.second;
      stream[i].shared_arguments.reset();
      targets[i][3] = {{state, state_offset}};
    }
  }

  // A weight's dW passes into its state S, as entries of a weight-update
  // submission ("dw:" keys).
  void state_pass_entries(chain_exec::StreamList& stream,
                          std::vector<chain_exec::Targets>& targets, ShimBo* s, const Conv3x3wDwPlan& p,
                          const Conv3x3wDwJob& job, ShimBo* raw = nullptr, uint64_t raw_offset = 0, ShimBo* bias_bo = nullptr) {
    ShimBo* x_bo = operand_bo(p, job.x_buf, job.x_rows, p.chunks, p.x_bs);
    ShimBo* d_bo = operand_bo(p, job.d_buf, job.d_rows, p.cochunks, p.d_bs);
    size_t i = 0;
    for (const auto& pass : p.passes) {
      const auto state = dw_stream::state_pass(pass, raw != nullptr);
      const auto name = program_stream::catalogue().submission_key("conv3x3w_dw", state.key);
      stream.push_back({"conv3x3w_dw", name, state.args, {}});
      targets.push_back({{0, {{x_bo, 0}}}, {1, {{d_bo, 0}}}, {2, {{s, 0}}}});
      if (raw) {
        targets.back().emplace(3, std::vector<chain_exec::Target>{{raw, raw_offset}});
        raw_offset += kPassBytes;
      }
      if (bias_bo && i < size_t(ceil_div(p.cochunks, 2))) {
        const dw_stream::BiasSum bias(p.cout);
        const auto with_bias = bias.attach({state.key, state.args});
        stream.back().key = program_stream::catalogue().submission_key("conv3x3w_dw", with_bias.first);
        stream.back().arguments = with_bias.second;
        targets.back()[4] = {{bias_bo, uint64_t(bias.offset_bytes(i))}};
      }
      ++i;
    }
  }
  void compute_state(std::shared_ptr<Conv3x3wPacked> s, const Conv3x3wDwPlan& p,
                     std::shared_ptr<Conv3x3wDwJob> job, std::shared_ptr<DeferredDwRows> rows);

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

instruction_cache::Templates& instruction_templates() {
  static auto* cache = new instruction_cache::Templates(size_t(256) << 20);
  return *cache;
}
struct InstructionAsset {std::string path, key;};
InstructionAsset instruction_asset(const ChainProgram& program, const program_stream::Stream& entry) {
  auto path = (program.directory / (program_stream::catalogue().compiler_key(entry) + ".bin")).string();
  const auto& abi = std::get<program_kernel::Compiled>(program.program->contract).abi;
  auto key = abi + '\n' + path;
  return {std::move(path), std::move(key)};
}
instruction_cache::Templates::Lease load_instruction_template(const InstructionAsset& asset) {
  auto& cache = instruction_templates();
  if (auto words = cache.find(asset.key)) return words;
  const auto& path = asset.path;
  auto blob = XdnaGemmRuntime::read_file(path);
  TORCH_CHECK(blob.size() % 4 == 0 && blob.size() >= 16, "selected stream is not word aligned: ", path);
  auto words = std::make_shared<instruction_cache::Templates::Words>(blob.size() / 4);
  std::memcpy(words->data(), blob.data(), blob.size());
  return cache.remember(asset.key, std::move(words));
}

// Compatibility dW/Adam grouping remains until the plan supplies each
// stream's selected image. Physical context addresses are not identities.
// Streams lower at the selected image's final ABI, and a chosen image is never
// replaced by a per-submission choice.
ChainProgram* selected_chain_program(const program_selection::Program& selected,
                                    std::span<const program_stream::Stream> stream) try {
  static std::mutex mutex;  // main thread and the async dW helper
  static auto* programs = new std::map<program_kernel::Identity, ChainProgram>();  // process lifetime
  ChainProgram* prog;
  {
    std::lock_guard<std::mutex> lock(mutex);
    prog = &(*programs)[selected.identity];
    if (!prog->program) {
      prog->directory = selected.image.directory;
      prog->name = "selected:" + selected.identity.image;
      prog->program = selected.identity;
      prog->scratch_binding = StreamScratchBinding::parse(program_stream::catalogue().completion);
      register_chain_program(prog);
    }
  }
  std::vector<std::pair<std::string, program_stream::Stream>> missing;
  std::unordered_map<std::string_view, const program_stream::Stream*> unique;
  for (const auto& entry : stream) {
    if (entry.key.empty()) continue;
    const auto [seen, first] = unique.try_emplace(entry.key, &entry);
    if (first) {
      if (!instruction_templates().find(instruction_asset(*prog, entry).key))
        missing.emplace_back(selected.canonical, entry);
    } else {
      const auto& prior = *seen->second;
      TORCH_CHECK(prior.family == entry.family && prior.selectors == entry.selectors &&
                      (&prior.compiler_arguments() == &entry.compiler_arguments() ||
                       prior.compiler_arguments() == entry.compiler_arguments()),
                  "conflicting recipes for selected stream ", entry.key);
    }
  }
  if (missing.empty()) return prog;
  const auto service = program_compiler_service();
  TORCH_CHECK(service, "XDNA program compiler is not configured");
  const auto& catalogue = program_stream::catalogue();
  service->lower_selected(missing, catalogue, {{selected.canonical, selected.image}});
  for (const auto& [canonical, entry] : missing)
    (void)load_instruction_template(instruction_asset(*prog, entry));
  return prog;
} catch (const std::exception& error) {
  TORCH_CHECK(false, "XDNA selected-stream build/validation failed; image=", selected.identity.image,
              " first=", stream.empty() ? "<none>" : stream.front().key,
              " last=", stream.empty() ? "<none>" : stream.back().key, ": ", error.what());
}

// Same-dtype compact copies retain the destination StorageImpl. The old
// destination BO is an exact read dependency for the first/last partial word.
// This advances only the device write epoch; the existing ATen wrapper owns
// the tensor's version counter, including inference-mode behavior.
bool try_halfword_device_copy(const at::Tensor& src,const at::Tensor& dst) {
  const auto decline=[](const char* why){copy_route("decline",why);return false;};
  if(!is_xdna(src) || !is_xdna(dst))return decline("copy endpoint is not XDNA");
  if(src.scalar_type()!=at::kBFloat16 || dst.scalar_type()!=at::kBFloat16)return decline("halfword copy requires BF16 endpoints");
  if(src.is_neg() || dst.is_neg() || src.is_conj() || dst.is_conj() || !src.sizes().equals(dst.sizes()) ||
     src.numel()<=0 || src.numel()>(int64_t(1)<<27))return decline("copy shape, view flags or 256 MiB window inadmissible");
  const bool compact=src.is_contiguous() && dst.is_contiguous();
  const bool same_physical_order=src.is_non_overlapping_and_dense() && dst.is_non_overlapping_and_dense() &&
      src.strides().equals(dst.strides());
  int64_t width=src.numel(), rows=1, ss=0, ts=0;
  std::optional<std::string> permutation, separated_pairs;
  if(!compact && !same_physical_order) {
    // Collapse the shared affine order using both stride vectors. A real
    // transpose that separates the two halves of a word does not belong to
    // this recipe; neither does a destination with intersecting words.
    struct Axis { int64_t size, source, target; };
    std::vector<Axis> axes;
    for(int64_t d=0;d<src.dim();++d) if(src.size(d)>1)
      axes.push_back({src.size(d),src.stride(d),dst.stride(d)});
    std::sort(axes.begin(),axes.end(),[](const Axis& a,const Axis& b) {return a.target<b.target;});
    std::vector<Axis> reduced;
    for(const auto axis:axes) {
      if(axis.source<=0 || axis.target<=0)return false;
      if(!reduced.empty() && axis.source%reduced.back().source==0 && axis.target%reduced.back().target==0 &&
         axis.source/reduced.back().source==reduced.back().size && axis.target/reduced.back().target==reduced.back().size)
        reduced.back().size*=axis.size;
      else reduced.push_back(axis);
    }
    if(reduced.size()==2 && reduced[0].source==1 && reduced[0].target==1) {
      width=reduced[0].size; rows=reduced[1].size; ss=reduced[1].source; ts=reduced[1].target;
    } else if(reduced.size()==1) {
      width=1; rows=reduced[0].size; ss=reduced[0].source; ts=reduced[0].target;
    } else if(reduced.size()==2 && reduced[0].target==1 && !(reduced[0].size%2) &&
              !(dst.storage_offset()%2) && reduced[1].target>=reduced[0].size && !(reduced[1].target%2) &&
              std::max({reduced[0].source,reduced[1].source,reduced[1].target})<(int64_t(1)<<20)) {
      const auto a=src.storage_offset(), b=dst.storage_offset();
      const auto& x=reduced[0]; const auto& y=reduced[1];
      constexpr int64_t limit=int64_t(1)<<27;
      if(a<0 || b<0 || a>=limit || b>=limit)return false;
      const auto ae=a+(x.size-1)*x.source+(y.size-1)*y.source;
      const auto be=b+x.size+(y.size-1)*y.target;
      if(ae>=limit || be>limit || src.storage().nbytes()<uint64_t(ae+1)*2 ||
         dst.storage().nbytes()<uint64_t(be)*2)return false;
      separated_pairs="p";
      for(const auto v:{a,b,y.size,x.size/2,x.source,y.source,int64_t(2),y.target,(ae/2+1)*4,be*2})
        *separated_pairs+=","+std::to_string(v);
      width=1;
    } else if(!reduced.empty() && reduced.size()<=4 && reduced[0].source==1 && reduced[0].target==1 &&
              !(reduced[0].size%2) && !(src.storage_offset()%2) && !(dst.storage_offset()%2) &&
              std::all_of(reduced.begin()+1,reduced.end(),[](const Axis& x) { return !((x.source|x.target)&1); })) {
      // ND DMA visits the same logical indices in destination order. A
      // full BF16 pair stays adjacent in both operands; no worker required.
      uint64_t source_end=uint64_t(src.storage_offset()), target_end=uint64_t(dst.storage_offset());
      constexpr uint64_t limit=(uint64_t(1)<<27);
      if(source_end>=limit || target_end>=limit)return false;
      std::string axes=std::to_string(reduced[0].size/2)+",4,4";
      for(size_t i=0;i<reduced.size();++i) {
        const auto axis=reduced[i];
        if(uint64_t(axis.size-1)>(limit-source_end-1)/uint64_t(axis.source) ||
           uint64_t(axis.size-1)>(limit-target_end-1)/uint64_t(axis.target))return false;
        source_end+=uint64_t(axis.size-1)*axis.source;
        target_end+=uint64_t(axis.size-1)*axis.target;
        if(i) {
          if((axis.source|axis.target)&1)return false;
          axes+=","+std::to_string(axis.size)+","+std::to_string(axis.source*2)+","+std::to_string(axis.target*2);
        }
      }
      if(src.storage().nbytes()<2*(source_end+1) || dst.storage().nbytes()<2*(target_end+1) ||
         at::has_internal_overlap(dst)==at::MemOverlap::Yes || !dst.is_non_overlapping_and_dense())return false;
      permutation=std::to_string(2*(source_end+1))+","+std::to_string(2*(target_end+1))+"xp"+
          std::to_string(src.storage_offset()*2)+","+std::to_string(dst.storage_offset()*2)+","+axes;
      width=1;  // The ND envelope above already proved the logical extent.
    } else if (!reduced.empty() && reduced[0].target==1 &&
               !(reduced[0].size%2) && !(dst.storage_offset()%2) && dst.is_non_overlapping_and_dense()) {
      const auto ao=src.storage_offset(), bo=dst.storage_offset();
      constexpr uint64_t limit=uint64_t(1)<<27;
      if (uint64_t(ao)>=limit || uint64_t(bo)>=limit) return false;
      uint64_t ae=ao,be=bo;
      for(const auto x:reduced) {
        if (uint64_t(x.size-1)>(limit-1-ae)/uint64_t(x.source) ||
            uint64_t(x.size-1)>(limit-1-be)/uint64_t(x.target)) return false;
        ae+=uint64_t(x.size-1)*x.source;
        be+=uint64_t(x.size-1)*x.target;
      }
      if(src.storage().nbytes()<2*(ae+1) || dst.storage().nbytes()<2*(be+1))return false;
      separated_pairs="a";
      const auto append=[&](uint64_t v){*separated_pairs+=","+std::to_string(v);};
      for(uint64_t v:{ae/2+1,ae/2+1,be/2+1,uint64_t(ao),uint64_t(ao+reduced[0].source),uint64_t(bo)/2})append(v);
      for(size_t i=reduced.size();i-->0;) {
        const auto x=reduced[i];
        append(i?x.size:x.size/2);
        append(i?x.source:x.source*2);
        append(i?x.source:x.source*2);
        append(i?x.target/2:1);
      }
      width=1;
    } else return decline("copy has no supported rectangular or destination-word affine layout");
  }
  auto* a=allocation_from_tensor(src);
  auto* b=allocation_from_tensor(dst);
  if(!a || !b || !a->bo || !b->bo || a==b || a->bo==b->bo || virtual_value_of(dst) ||
     a->pending_value.load(std::memory_order_acquire) || b->pending_value.load(std::memory_order_acquire))return false;
  const auto source_virtual=virtual_value_of(src);
  {
    std::scoped_lock lock(a->pending_mutex,b->pending_mutex);
    if(a->pending_host_write || b->pending_host_write)return false;
  }
  int64_t sa=src.storage_offset();
  const int64_t da=dst.storage_offset();
  auto* source_bo=a->bo;
  size_t source_logical=src.storage().nbytes(), source_physical=a->bytes;
  if(source_virtual) {
    const auto& v=*source_virtual;
    if(permutation || separated_pairs || !compact || v.composite!=XdnaVirtualValue::Composite::None || !v.segments.empty() || !v.rows ||
       !v.dtype.Match<c10::BFloat16>() || v.storage_offset!=0 || sa!=0 || v.sizes.size()!=4 ||
       v.sizes[0]<=0 || v.sizes[1]<=0 || v.sizes[2]!=1 || v.sizes[3]!=1 ||
       v.strides!=std::vector<int64_t>{v.sizes[1],1,1,1} || src.numel()/v.sizes[0]!=v.sizes[1] ||
       src.numel()%v.sizes[0])return decline("virtual copy source is not a whole finished singleton-spatial raster");
    // A whole [B,C,1,1] raster and its zero-offset compact reshapes have
    // one contiguous channel vector per sample. Bind the actual physical
    // row BO, not the unmaterialized canonical allocation.
    const auto& r=*v.rows;
    if(!r.buffer || !r.npu || !r.npu->bo || r.npu->bo==b->bo || !r.npu->ptr || !r.base ||
       r.strips!=1 || r.wp!=3 || r.rows!=v.sizes[0]*9 ||
       (r.row_stride!=64 && r.row_stride!=128) || v.sizes[1]>r.row_stride)return false;
    const auto base=reinterpret_cast<uintptr_t>(r.base), start=reinterpret_cast<uintptr_t>(r.npu->ptr);
    if(base<start || (base-start)%4 || (base-start)/2>uint64_t(1)<<27)return false;
    sa=int64_t((base-start)/2);
    width=v.sizes[1]; rows=v.sizes[0]; ss=9*r.row_stride; ts=width;
    source_bo=r.npu->bo;
    source_logical=source_physical=r.npu->bytes;
  }
  if(rows>1 && ((ss|ts)&1 || ss<width || da<0 || ts<2*((da%2+width+1)/2) || std::max(ss,ts)>=1<<21))return false;
  const auto extent=[width,rows](int64_t at,int64_t step,size_t logical,size_t physical)->std::optional<uint64_t> {
    constexpr uint64_t limit=uint64_t(1)<<28;
    if(at<0 || uint64_t(at)>limit/2 || (rows-1)*step>int64_t(limit/2))return std::nullopt;
    const auto end=uint64_t(at+(rows-1)*step+width);
    if(end>logical/2)return std::nullopt;
    const uint64_t bytes=(end+1)/2*4;
    if(bytes>physical || bytes>limit)return std::nullopt;
    return bytes;
  };
  const auto src_bytes=extent(sa,ss,source_logical,source_physical);
  const auto dst_bytes=extent(da,ts,dst.storage().nbytes(),b->bytes);
  if(!src_bytes || !dst_bytes)return false;
  const auto source_stamp=allocation_stamp(*a), destination_stamp=allocation_stamp(*b);
  const auto service=program_compiler_service();
  if(!service)return false;
  const auto& catalogue=program_stream::catalogue();
  const auto recipe=[&](char separator) {
    std::string text=std::to_string(sa);
    for(const uint64_t v:{uint64_t(da),uint64_t(width),*src_bytes,*dst_bytes}) text+=separator+std::to_string(v);
    if(rows>1)for(const auto v:{rows,ss,ts}) text+=separator+std::to_string(v);
    return text;
  };
  const std::string family=permutation?"copy":"halfword_copy";
  auto geometry=separated_pairs?*separated_pairs:recipe(',');
  auto halfword_key=geometry;
  std::replace(halfword_key.begin(),halfword_key.end(),',','_');
  const auto key=catalogue.submission_key(family,permutation?"rowcopy_"+parameter_matrix::compact_key(*permutation)
                                                         :halfword_key);
  const chain_exec::StreamList stream{{family,key,permutation?"--row-copy "+*permutation:"--halfword-copy "+geometry,{}}};
  const auto plan=service->prepare_images({catalogue.select(stream.front()).needs},catalogue);
  const auto* ready=std::get_if<program_partition::Ready>(&plan.choice.result);
  if(!ready || ready->programs.size()!=1)return false;
  const auto& canonical=plan.choice.candidates.at(ready->programs.front()).identity;
  const auto& image=plan.cached.at(canonical);
  const auto& built=std::get<program_outcome::Image>(image.outcome.result);
  const program_selection::Program selected{canonical,image,
      program_kernel::Identity::compiled((image.directory/"program.xclbin").string(),image.outcome.source_identity,
                                         image.outcome.request_identity,built.static_identity)};
  auto* program=selected_chain_program(selected,stream);
  // Keep the tensor aliases and any observed old reader alive until after
  // dispatch. These calls flush dirty compact bytes and protect clone readers.
  if(!source_virtual) ensure_device_current(src);
  ensure_device_current(dst);
  TORCH_CHECK(allocation_from_tensor(src)==a && allocation_from_tensor(dst)==b &&
              allocation_matches(source_stamp,*a) && allocation_matches(destination_stamp,*b) &&
              virtual_value_of(src)==source_virtual && !virtual_value_of(dst),
              "BF16 copy's source or predecessor destination changed before dispatch");
  auto scratch=acquire_npu_out_fresh(4096);
  const bool affine=separated_pairs && separated_pairs->starts_with("a,");
  std::vector<chain_exec::Targets> targets{{{0,{{source_bo,0}}},{1,{{affine?source_bo:b->bo,0}}},{2,{{b->bo,0}}}}};
  chain_exec::submit(*program,stream,targets,scratch->bo,"npu_halfword_copy");
  copy_route("npu",permutation ? "copy affine permutation" : "halfword_copy");
  mark_device_dirty(dst);
  return true;
}

// Streams of one weight-update submission, each with the image its schedule
// position chose. An image change splits it: every stream ends with a full
// worker barrier, and each submission completes before the next starts.
using WeightUpdateOwners = std::vector<std::shared_ptr<const program_selection::Program>>;
std::atomic<uint64_t> g_selected_weight_updates{0};
void submit_weight_update(const chain_exec::StreamList& stream,
                          std::vector<chain_exec::Targets>& targets, const WeightUpdateOwners& owners, ShimBo* base,
                          const char* label) {
  TORCH_CHECK(owners.size() == stream.size(), "weight update stream has no image choice");
  for (size_t first = 0; first < stream.size();) {
    size_t last = first + 1;
    while (last < stream.size() && owners[last] == owners[first]) ++last;
    const auto part = std::span(stream).subspan(first, last - first);
    std::vector<chain_exec::Targets> bound(targets.begin() + first, targets.begin() + last);
    // Every stream has a choice: a dW or step without one ran on the CPU.
    TORCH_CHECK(owners[first], "weight update stream has no selected image");
    auto* prog = selected_chain_program(*owners[first], part);
    g_selected_weight_updates.fetch_add(part.size(), std::memory_order_relaxed);
    chain_exec::submit(*prog, part, bound, base, label);
    first = last;
  }
}

// Plan B4: the step's dW of weights without optimizer-engine state (64-channel,
// 1x1, stem, 4x4 and transposed convs, a weight before its state exists) are
// not started one by one.  They register here; the first one needed (the
// weight-update submission, or a reader of one gradient) runs every pending
// one as ONE submission after the last dX, each pass into its own C tile.
// A computation publishes immutable FP32 rows before completing its job.
// The separate host reader owns these rows, never the destination tensor or
// parameter. Waiting on computation completion supplies the publication fence.
class DeferredDwRows {
 public:
  struct Value {
    std::shared_ptr<Conv3x3wPacked> buffer;
    uint64_t offset;
    size_t passes;
  };

  void validate(const std::shared_ptr<Conv3x3wPacked>& buffer, uint64_t offset, size_t passes) const {
    TORCH_CHECK(!value_ && buffer && buffer->bo && buffer->ptr && passes && offset % alignof(float) == 0 &&
                    offset <= buffer->bytes && passes <= (buffer->bytes - offset) / XdnaConv3x3wDwRuntime::kPassBytes,
                "invalid or repeated raw dW publication");
  }
  void publish(const std::shared_ptr<Conv3x3wPacked>& buffer, uint64_t offset, size_t passes) {
    validate(buffer, offset, passes);
    value_.emplace(Value{buffer, offset, passes});
  }
  const Value& rows() const {
    TORCH_CHECK(value_, "raw dW rows requested before computation completion");
    return *value_;
  }

 private:
  std::optional<Value> value_;
};

void read_dw_output(uint16_t* destination, const Conv3x3wDwPlan& plan, const DeferredDwRows& source) {
  using R = XdnaConv3x3wDwRuntime;
  const auto& rows = source.rows();
  TORCH_CHECK(destination && rows.passes == plan.passes.size(), "raw dW readback geometry changed");
  ScopedMappedCpu unpack_phase("npu_conv3x3w.dw.unpack");
  const auto* cf = static_cast<const uint8_t*>(rows.buffer->ptr) + rows.offset;
  // Stride two first produces the effective phase gradient, then its real taps.
  std::vector<uint16_t> phase_dw(plan.stride2 ? size_t(plan.cout * plan.cin * 9) : 0);
  uint16_t* gw = plan.stride2 ? phase_dw.data() : destination;
  for (size_t i = 0; i < plan.passes.size(); ++i)
    R::unpack_pass(gw, plan, i, reinterpret_cast<const float*>(cf + i * R::kPassBytes));
  if (plan.stride2) R::stride2_taps(destination, gw, plan);
}

struct RawDwDeviceValue final : deferred_jobs::DeviceValue {
  std::shared_ptr<DeferredHostJob> computation;
  std::shared_ptr<DeferredDwRows> rows;
  std::shared_ptr<const Conv3x3wDwPlan> plan;
  dw_stream::FlatGradient gradient;

  RawDwDeviceValue(std::shared_ptr<DeferredHostJob> computation, std::shared_ptr<DeferredDwRows> rows,
                   std::shared_ptr<const Conv3x3wDwPlan> plan, dw_stream::FlatGradient gradient)
      : computation(std::move(computation)), rows(std::move(rows)), plan(std::move(plan)), gradient(std::move(gradient)) {
    TORCH_CHECK(this->computation && this->rows && this->plan, "raw dW value has no owned source");
    this->gradient.validate(*this->plan);
  }
};

std::shared_ptr<DeferredHostJob> raw_dw_reader(std::shared_ptr<DeferredHostJob> computation,
                                             std::shared_ptr<DeferredDwRows> rows,
                                             Conv3x3wDwPlan plan, uint16_t* destination) {
  auto owned_plan = std::make_shared<const Conv3x3wDwPlan>(std::move(plan));
  const auto projection = owned_plan->stride2 ? dw_stream::FlatProjection{dw_stream::PhaseFlat{}}
                                             : dw_stream::FlatProjection{dw_stream::NativeFlat{}};
  auto value = std::make_shared<const RawDwDeviceValue>(computation, std::move(rows), owned_plan,
      dw_stream::FlatGradient(owned_plan->real_cin, owned_plan->cout, projection));
  auto reader = std::make_shared<DeferredHostJob>([value, destination]() {
    value->computation->run_or_wait();
    read_dw_output(destination, *value->plan, *value->rows);
  });
  reader->inputs = computation->inputs;
  reader->value = std::move(value);
  return reader;
}

struct DwFlatTarget {
  std::shared_ptr<Conv3x3wPacked> state;
  uint64_t offset;
  dw_stream::FlatGradient gradient;

  DwFlatTarget(std::shared_ptr<Conv3x3wPacked> state, uint64_t offset, dw_stream::FlatGradient gradient)
      : state(std::move(state)), offset(offset), gradient(gradient) {
    const uint64_t chunks = uint64_t((gradient.values() + adam_layout::kChunk - 1) / adam_layout::kChunk);
    const uint64_t bytes = chunks * adam_layout::kInObj * 2;
    TORCH_CHECK(this->state && offset % (adam_layout::kInObj * 2) == 0 && offset <= this->state->bytes &&
                    bytes <= this->state->bytes - offset, "flat dW target exceeds its state storage");
  }
};
struct RawDwOutput {
  std::shared_ptr<DeferredDwRows> rows;
  std::optional<DwFlatTarget> flat;
};
struct StateDwOutput {
  std::shared_ptr<Conv3x3wPacked> buffer;
  std::shared_ptr<DeferredDwRows> rows;
};
using DwOutput = std::variant<RawDwOutput, StateDwOutput>;

const std::shared_ptr<DeferredDwRows>& saved_dw_rows(const DwOutput& output) {
  return std::visit([](const auto& target) -> const std::shared_ptr<DeferredDwRows>& { return target.rows; }, output);
}

struct PendingDw {
  std::weak_ptr<DeferredHostJob> job;
  XdnaConv3x3wDwRuntime* rt = nullptr;
  Conv3x3wDwPlan plan;
  std::shared_ptr<Conv3x3wDwJob> dw;
  DwOutput output;
  std::optional<uint64_t> producer;  // immutable even when completed operands clear
};
struct PendingDws {
  std::mutex m;
  std::vector<PendingDw> v;
};
PendingDws& pending_dws() {
  static auto* p = new PendingDws();  // process lifetime
  return *p;
}
void register_pending_dw(PendingDw e) {
  e.producer = e.dw->producer;
  auto& p = pending_dws();
  std::lock_guard<std::mutex> lock(p.m);
  std::erase_if(p.v, [](const PendingDw& x) { return x.job.expired(); });
  p.v.push_back(std::move(e));
}

// Register a conversion only where its real reader is constructed. Inherited
// job prerequisites alone cannot authorize a transpose, clone or opaque value.
void register_flat_dw_read(const at::Tensor& source, const std::shared_ptr<DeferredHostJob>& reader,
                          dw_stream::FlatGradient gradient) {
  auto* allocation = xdna_allocation_of(source.storage().unsafeGetStorageImpl());
  if (!allocation) return;
  std::shared_ptr<DeferredHostJob> original;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    original = allocation->pending_host_write;
  }
  if (!original) return;
  std::shared_ptr<const RawDwDeviceValue> value;
  {
    std::lock_guard<std::mutex> lock(original->m);
    value = std::dynamic_pointer_cast<const RawDwDeviceValue>(original->value);
  }
  if (!value) return;
  reader->value = std::make_shared<const RawDwDeviceValue>(
      value->computation, value->rows, value->plan, std::move(gradient));
}

void bind_pending_dw_inputs(const std::shared_ptr<const deferred_batches::Bound>& demand) {
  auto& pending = pending_dws();
  std::lock_guard<std::mutex> lock(pending.m);
  for (auto& entry : pending.v) {
    auto job = entry.job.lock();
    if (!job) continue;
    const auto disposition = demand->classify(entry.producer, job->id);
    if (disposition != deferred_batches::Disposition::Planned && disposition != deferred_batches::Disposition::External) continue;
    std::lock_guard<std::mutex> job_lock(job->m);
    if (job->state == DeferredHostJob::State::Pending) entry.dw->batch = demand;
  }
}

void start_planned_dw_batch(const deferred_batches::Demand& demand) {
  auto bound = std::make_shared<const deferred_batches::Bound>(demand, std::vector<uint64_t>{});
  bind_pending_dw_inputs(bound);
  DeferredJobLauncher::instance().kick(&demand);
}

// Owned dW work: host outputs use C tiles, state outputs retain their G buffer.
struct DwBatch {
  struct Item {
    std::shared_ptr<DeferredHostJob> job;  // null: the caller's own (already running) job
    PendingDw e;
    uint64_t off = 0;
    std::shared_ptr<DwBiasBo> bias_pin;
  };
  std::vector<Item> items;
  std::shared_ptr<Conv3x3wPacked> c;
};

static_assert(std::is_nothrow_move_constructible_v<DwBatch::Item>, "claimed dW items must move without throwing");

void complete_dw_batch(DwBatch& b, std::exception_ptr failure) {
  for (auto& it : b.items) {
    *it.e.dw = Conv3x3wDwJob();  // drops the packed operands
    if (it.job) it.job->complete_claimed(failure);
  }
}

// Planned consumers claim declared work. A reader always includes its own
// already-running job, but only an explicit demand authorizes other jobs.
DwBatch claim_pending_dws(XdnaConv3x3wDwRuntime* rt, const Conv3x3wDwJob* own,
                          const deferred_batches::Bound& demand) {
  DwBatch b;
  auto& p = pending_dws();
  std::unique_lock<std::mutex> lock(p.m);
  b.items.reserve(p.v.size());
  try {
    std::erase_if(p.v, [&](const PendingDw& e) {
      auto job = e.job.lock();
      if (!job) return true;
      if (e.dw.get() == own) {
        b.items.push_back({nullptr, e});
        return true;
      }
      if (e.rt != rt) return false;
      const auto disposition = demand.classify(e.producer, job->id);
      if (disposition == deferred_batches::Disposition::Later || disposition == deferred_batches::Disposition::Unrequested) {
        std::lock_guard<std::mutex> job_lock(job->m);
        return job->state == DeferredHostJob::State::Done || job->state == DeferredHostJob::State::Dropped;
      }
      DwBatch::Item item{job, e};  // all allocating copies precede the claim
      if (!job->claim()) {
        // Running: its own run_dw_batch (its claimer) still needs the entry.
        std::lock_guard<std::mutex> job_lock(job->m);
        return job->state != DeferredHostJob::State::Running;
      }
      if (disposition == deferred_batches::Disposition::Planned)
        g_planned_dw_claims.fetch_add(1, std::memory_order_relaxed);
      b.items.push_back(std::move(item));
      return true;
    });
  } catch (...) {
    lock.unlock();  // completion can release resources owned by callbacks
    complete_dw_batch(b, std::current_exception());
    throw;
  }
  return b;
}

// TODO(npu-dma): the first dW command of a process sometimes leaves the first
// 64-byte burst of its first drain unwritten while the command completes
// (vgg11_128 one-step runs, 2026-11-08/09): 0.7-1.2 % of processes, 6-8 % when
// the drains are armed before the fills. Whole-buffer sentinels over 2000
// batches found no other unwritten byte; every loss was batch 0, offset 0.
// Submitting that same batch again into the same buffer lost nothing in 200
// runs (12 losses on its first submission). Ruled out: a late write, CPU cache
// write-back (the marker is flushed before the run), address reuse, two
// hardware contexts at once, the mlir-aie load-order race of PR 3877 (no load
// time DMA), huge pages or migration (the buffers are driver PFN mappings), and
// the first write on the drain's channel (a 64-byte write on the same path
// before the drain did not help). Same class as
// https://github.com/1bit-MONSTER/engine/issues/666 (cause open there too).
// So drain starts carry a marker and a surviving marker re-runs the host
// passes once. Native snapshots also retain their original G target: replay
// rewrites G but never repeats Adam or changes P/M/V. The first dW command is
// normally a raw batch, before optimizer state exists. Cost: 6 cache lines per
// pass and a check. Revisit with an XRT, amdxdna or NPU
// firmware update: remove when 600 one-step vgg11_128 runs count no
// dw_drain_reissues.
constexpr uint32_t kDrainMarker = 0x7fa5a5a5u;  // a NaN payload no dW sum has

template <class F>
void for_each_drain_start(const DwBatch& b, F&& f) {
  using R = XdnaConv3x3wDwRuntime;
  const size_t drain = size_t(R::kRows * R::kAcc) * 4;  // one column's tiles
  for (size_t pass = 0; pass + R::kPassBytes <= b.c->bytes; pass += R::kPassBytes)
    for (int64_t col = 0; col < R::kCols; ++col) f(static_cast<uint8_t*>(b.c->ptr) + pass + col * drain);
}

// Before the submission: the marker in, and out of the CPU cache, so neither
// a cached line hides the NPU's write nor a dirty line overwrites it later.
void mark_drain_starts(const DwBatch& b) {
  for_each_drain_start(b, [](uint8_t* line) {
    auto* w = reinterpret_cast<uint32_t*>(line);
    for (int j = 0; j < 16; ++j) w[j] = kDrainMarker;
    _mm_clflush(line);
  });
  _mm_mfence();
}

// After sync_from_device: a drain start still holding the marker.
bool drain_start_lost(const DwBatch& b) {
  bool lost = false;
  for_each_drain_start(b, [&](uint8_t* line) {
    const auto* w = reinterpret_cast<const uint32_t*>(line);
    lost |= std::all_of(w, w + 16, [](uint32_t v) { return v == kDrainMarker; });
  });
  return lost;
}

// The host passes' entries into the existing C buffer.
void raw_pass_entries(DwBatch::Item& item, ShimBo* output, chain_exec::StreamList& stream,
                      std::vector<chain_exec::Targets>& targets, bool ordered_ingress = true) {
  if (!item.bias_pin) item.bias_pin = item.e.dw->bias_target.lock();
  auto* bias_bo = item.bias_pin ? item.bias_pin->buffer.bo : nullptr;
  if (bias_bo && item.e.dw->ordered_bias) {
    if (ordered_ingress) {
      const auto& leg = *item.e.dw->ordered_bias;
      auto* allocation = leg.rows ? nullptr : allocation_from_tensor(leg.original);
      TORCH_CHECK(leg.rows || (allocation && allocation_matches(leg.stamp, *allocation)),
                  "original dY changed before the ordered dW bias read");
      stream.push_back(leg.stream);
      targets.push_back({{0, {{leg.rows ? leg.rows->npu->bo : allocation->bo, leg.offset}}},
                         {2, {{bias_bo, 0}}}});
      if (leg.partials) targets.back()[3] = {{leg.partials->bo, 0}};
    }
    bias_bo = nullptr;  // the ordinary dW tap reads the swapped operand
  }
  if (const auto* state = std::get_if<StateDwOutput>(&item.e.output)) {
    item.e.rt->state_pass_entries(stream, targets, state->buffer->bo, item.e.plan, *item.e.dw, output, item.off, bias_bo);
    return;
  }
  const auto& raw = std::get<RawDwOutput>(item.e.output);
  if (raw.flat) {
    const auto& flat = *raw.flat;
    item.e.rt->flat_pass_entries(stream, targets, output, item.off, item.e.plan, *item.e.dw,
                                flat.gradient, flat.state->bo, flat.offset, bias_bo);
  } else {
    item.e.rt->pass_entries(stream, targets, output, item.off, item.e.plan, *item.e.dw, bias_bo);
  }
}

void host_pass_entries(DwBatch& b, chain_exec::StreamList& stream, std::vector<chain_exec::Targets>& targets,
                       WeightUpdateOwners& owners) {
  for (auto& it : b.items) {
    if (!saved_dw_rows(it.e.output) || it.e.plan.passes.empty()) continue;
    std::unique_lock<std::mutex> lock(it.e.rt->mutex);
    // The ordered leg already fenced its output before the raw drain check.
    raw_pass_entries(it, b.c->bo, stream, targets, /*ordered_ingress=*/false);
    owners.resize(stream.size(), it.e.dw->program);
  }
}

// The batch's passes as entries of a weight-update submission.
void add_dw_batch(DwBatch& b, chain_exec::StreamList& stream,
                  std::vector<chain_exec::Targets>& targets, WeightUpdateOwners& owners) {
  using R = XdnaConv3x3wDwRuntime;
  size_t passes = 0;
  for (const auto& it : b.items) {
    TORCH_CHECK(saved_dw_rows(it.e.output), "missing dW snapshot owner");
    TORCH_CHECK(it.e.plan.passes.size() <= (std::numeric_limits<size_t>::max() / R::kPassBytes) - passes,
                "dW snapshot allocation overflow");
    passes += it.e.plan.passes.size();
  }
  if (passes) b.c = acquire_npu_out(passes * R::kPassBytes);
  uint64_t off = 0;
  for (auto& it : b.items) {
    std::unique_lock<std::mutex> lock(it.e.rt->mutex);
    const auto& selected = it.e.dw->program;
    if (!it.e.plan.passes.empty()) {
      it.off = off;
      raw_pass_entries(it, b.c->bo, stream, targets);
      off += it.e.plan.passes.size() * R::kPassBytes;
    }
    owners.resize(stream.size(), selected);
  }
  if (b.c) mark_drain_starts(b);
}

// Validate drain completion and publish immutable raw rows. BF16 readback is
// separate work, so a device consumer does not require a host tensor pass.
std::exception_ptr finish_dw_batch(DwBatch& b, std::exception_ptr failure) {
  if (!failure) {
    try {
      if (b.c) {
        ScopedMappedCpu complete_phase("npu_conv3x3w.dw.complete");
        TORCH_CHECK(shim_bo_sync_from_device(b.c->bo) == 0, "failed to sync conv3x3w_dw output: ", shim_last_error());
        if (drain_start_lost(b)) {
          g_dw_drain_reissues.fetch_add(1, std::memory_order_relaxed);
          chain_exec::StreamList stream;
          std::vector<chain_exec::Targets> targets;
          WeightUpdateOwners owners;
          host_pass_entries(b, stream, targets, owners);
          mark_drain_starts(b);
          submit_weight_update(stream, targets, owners, b.c->bo, "npu_conv3x3w.dw.reissue");
          TORCH_CHECK(shim_bo_sync_from_device(b.c->bo) == 0, "failed to sync conv3x3w_dw output: ", shim_last_error());
          TORCH_CHECK(!drain_start_lost(b), "conv3x3w_dw: the NPU left a drain unwritten twice");
        }
      }
      // Preflight every result before publishing any. Claims and the job
      // completion fence prevent concurrent publication/read of these cells.
      for (const auto& it : b.items) {
        const auto& rows = saved_dw_rows(it.e.output);
        TORCH_CHECK(rows, "missing dW snapshot owner");
        rows->validate(b.c, it.off, it.e.plan.passes.size());
      }
      for (const auto& it : b.items)
        saved_dw_rows(it.e.output)->publish(b.c, it.off, it.e.plan.passes.size());
    } catch (...) {
      failure = std::current_exception();
    }
  }
  complete_dw_batch(b, failure);
  return failure;
}

// Once a bias feeds Adam, a repaired dW must not write that gradient or
// its flat G tee after the update. Fence both already-claimed batches once.
void fence_optimizer_dw_prefix(DwBatch& host, DwBatch& state) {
  auto failure=finish_dw_batch(host,{});
  failure=finish_dw_batch(state,failure);
  host.items.clear();
  state.items.clear();
  host.c.reset();
  state.c.reset();
  if (failure) std::rethrow_exception(failure);
}

void XdnaConv3x3wDwRuntime::compute_state(std::shared_ptr<Conv3x3wPacked> state, const Conv3x3wDwPlan& plan,
                                        std::shared_ptr<Conv3x3wDwJob> job, std::shared_ptr<DeferredDwRows> rows) {
  DwBatch batch;
  batch.items.push_back({nullptr, {{}, this, plan, std::move(job), StateDwOutput{std::move(state), std::move(rows)}}});
  std::exception_ptr failure;
  try {
    chain_exec::StreamList stream;
    std::vector<chain_exec::Targets> targets;
    WeightUpdateOwners owners;
    add_dw_batch(batch, stream, targets, owners);
    if (!stream.empty()) submit_weight_update(stream, targets, owners, batch.c->bo, "npu_conv3x3w.dw.run");
  } catch (...) {
    failure = std::current_exception();
  }
  if (auto error = finish_dw_batch(batch, failure)) std::rethrow_exception(error);
}

// A reader needs one registered dW. Join other jobs only when its producer
// received a bound batch before claiming, never from registry membership alone.
void run_dw_batch(XdnaConv3x3wDwRuntime* rt, const Conv3x3wDwJob* own) {
  DwBatch b;
  std::exception_ptr failure;
  try {
    const auto demand = own ? own->batch : nullptr;
    const deferred_batches::Bound reader_only(deferred_batches::Demand({}, {}), {});
    b = claim_pending_dws(rt, own, demand ? *demand : reader_only);
    chain_exec::StreamList stream;
    std::vector<chain_exec::Targets> targets;
    WeightUpdateOwners owners;
    add_dw_batch(b, stream, targets, owners);
    if (!stream.empty()) submit_weight_update(stream, targets, owners, b.c->bo, "npu_conv3x3w.dw.run");
  } catch (...) {
    failure = std::current_exception();
  }
  if (auto f = finish_dw_batch(b, failure)) std::rethrow_exception(f);  // the caller's own job reports it
}

// Inputs are already immutable packed buffers or private rows. Registration
// needs a real gradient destination, not synthetic effective input tensors.
void register_raw_dw(const at::Tensor& gradient,uint16_t* destination,XdnaConv3x3wDwRuntime* runtime,
                     const Conv3x3wDwPlan& plan,const std::shared_ptr<Conv3x3wDwJob>& job, const at::Tensor& bias={}) {
  auto rows=std::make_shared<DeferredDwRows>();
  auto computation=std::make_shared<DeferredHostJob>([job,runtime]() {run_dw_batch(runtime,job.get());});
  computation->inputs=deferred_jobs::Known{{{computation->id,job->producer}}};
  auto reader=raw_dw_reader(computation,rows,plan,destination);
  set_pending_host_write(gradient,reader);
  bind_dw_bias(bias, computation);
  register_pending_dw({computation,runtime,plan,job,RawDwOutput{std::move(rows)}});
  if (async_dw_enabled()) DeferredJobLauncher::instance().add(computation);
}

// ---- Optimizer engine (plan step 5; xdna_train/_designs/adam.py) ----
// A 3x3 conv weight [cout][cin][3][3] (cin, cout multiples of 128) keeps its
// optimizer state on the NPU: S = chunks of 1024 values [G fp32 | P | M | V
// bf16] in adam.py's order, F / D its forward / dX weight objects (written by
// the engine's pack stage).  The engine runs at the optimizer's
// _fused_adam_ / _fused_adamw_ for these parameters; the others take the
// CPU fallback.
// Eligible parameters already keep G/P/M/V and F/D on the device. TODO(B4):
// move initialization/layout mutations and read/accumulation/clipping hazards
// under the whole-step schedule; other parameter shapes remain coverage work.
struct XdnaAdamRuntime {
  std::mutex mutex;
};
std::unique_ptr<XdnaAdamRuntime>& adam_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaAdamRuntime>();
  return *slot;
}
std::atomic<uint64_t> g_npu_adam_params{0};  // parameters stepped on the NPU
std::atomic<uint64_t> g_npu_adam_g_state{0};  // of them with the dW's G as it lay
std::atomic<uint64_t> g_npu_adam_host_fills{0};  // parameter / moment tensors filled from S (host reads)
// BatchNorm coefficient fields the optimizer wrote (used without a host read)
// and fields the optimizer appended to its weight-update submission.
std::atomic<uint64_t> g_coefficient_fields_device{0}, g_coefficient_field_streams{0};

namespace adam_engine {
using namespace adam_layout;

std::array<int64_t, 4> stride2_tap_counts() {
  return {int64_t(kStride2Taps[0].size()), int64_t(kStride2Taps[1].size()),
          int64_t(kStride2Taps[2].size()), int64_t(kStride2Taps[3].size())};
}
int64_t s2_dx_base(int64_t ncho, int64_t d_s2, int ph) {
  return adam_layout::s2_dx_base(ncho, d_s2, ph, stride2_tap_counts());
}

struct PackedParameter {
  parameter_pack::Layout layout;
  std::shared_ptr<Conv3x3wPacked> headers, result, scratch;
  std::vector<std::shared_ptr<Conv3x3wPacked>> views;
  bool ready=false;
};

struct Param {
  // Independent optimizers can share a parameter, but not their moments.
  c10::weak_intrusive_ptr<c10::StorageImpl> m_owner{c10::intrusive_ptr<c10::StorageImpl>()};
  c10::weak_intrusive_ptr<c10::StorageImpl> v_owner{c10::intrusive_ptr<c10::StorageImpl>()};
  std::array<const c10::StorageImpl*, 2> moment_storages{};
  std::string selection_key;
  int64_t cin = 0, cout = 0, chunks = 0, f_obs = 0, d_obs = 0;
  int64_t d_slot = kSlot;  // D's objects per dY chunk: 10 (prologue slot + taps) or 9 (taps only)
  // A stride-2 conv's layouts (adam.py --f-s2 / --d-s2; 0: the plain ones).
  int64_t f_s2 = 0, d_s2 = 0;
  std::shared_ptr<Conv3x3wPacked> s, p, f, d;
  std::string key, args;
  // The step's dW, written into G by the dW program (g_job), and the
  // gradient tensor's pending host write filling it from G (g_read).  The
  // engine takes G as it lies if the optimizer's gradient is that tensor
  // unchanged since its allocation stamp; else (gradient accumulation, a
  // host-modified gradient) it repacks G from the tensor.  The tensor is
  // known by its allocation: the lazy graph adopts a node's result into the
  // storage the caller holds, the allocation moves with it.
  std::shared_ptr<DeferredHostJob> g_job, g_read;
  std::shared_ptr<DeferredDwRows> g_rows;
  // g_job's work, for the weight-update submission to run inside its stream.
  XdnaConv3x3wDwRuntime* g_rt = nullptr;
  Conv3x3wDwPlan g_plan;
  std::shared_ptr<Conv3x3wDwJob> g_dw;
  std::optional<allocation_version::Stamp> gradient;
  // F holds the weight's forward objects while the weight is what the engine
  // last wrote (its write epoch then; 0 = never stepped).  f_views: per
  // output block a buffer over F's slice, bound by the chain stages as
  // their B (they write only the prologue / bias / stats objects).
  uint64_t f_epoch = 0;
  // D: per dX (input channel) block; d_s2: per block and phase.
  std::vector<std::shared_ptr<Conv3x3wPacked>> f_views, d_views;
  std::array<std::shared_ptr<PackedParameter>,2> packed;
  // P, M, V of S are the parameter's and its moments' values while those
  // tensors are the allocations and write epochs the last step left (their
  // host bytes are then pending host writes filled from S if read).
  std::array<std::optional<allocation_version::Stamp>, 3> pmv;
};

// Selection already matched the gradient allocation/epoch. Own a complete
// execution snapshot before claiming, since step_prepare clears q.g_job.
bool claim_state_dw(DwBatch& batch, Param& q) {
  if (!q.g_rt || !q.g_dw || !q.g_job) return false;
  DwBatch::Item item{q.g_job, {q.g_job, q.g_rt, q.g_plan, q.g_dw, StateDwOutput{q.s, q.g_rows}, q.g_dw->producer}};
  batch.items.reserve(batch.items.size() + 1);
  if (!item.job->claim()) return false;
  batch.items.push_back(std::move(item));
  q.g_dw.reset();
  return true;
}

struct ParameterStates {
  // Identity is needed before physical state exists, and rejects address reuse.
  c10::weak_intrusive_ptr<c10::StorageImpl> owner{c10::intrusive_ptr<c10::StorageImpl>()};
  std::optional<parameter_layout::Boundary> packing;
  std::weak_ptr<const allocation_version::Identity> packing_allocation;
  std::vector<std::unique_ptr<Param>> states;  // stable addresses while calls hold their parameter/moments
  Param* active = nullptr;  // the last successful update owns the current F/D/G
};

std::unordered_map<const c10::StorageImpl*, ParameterStates>& params() {
  static auto* m = new std::unordered_map<const c10::StorageImpl*, ParameterStates>();  // process lifetime
  return *m;
}

void prune_states(ParameterStates& parameter) {
  std::erase_if(parameter.states, [&](const auto& state) {
    return state.get() != parameter.active && (state->m_owner.expired() || state->v_owner.expired());
  });
}

void prune_parameters() {
  auto& cache = params();
  for (auto it = cache.begin(); it != cache.end();) {
    if (it->second.owner.expired()) it = cache.erase(it);
    else { prune_states(it->second); ++it; }
  }
}
ParameterStates& parameter_states(const at::Tensor& p) {
  auto& cache = params();
  const auto* storage = p.storage().unsafeGetStorageImpl();
  auto it = cache.find(storage);
  if (it != cache.end() && !it->second.owner.expired()) return it->second;
  prune_parameters();
  auto& parameter = cache[storage];
  parameter.owner = p.storage().getWeakStorageImpl();
  return parameter;
}

// Weight readers use the latest completed state, not the next optimizer's
// uninitialized state. Weak owners also prevent storage-address takeover.
Param* find_param(const at::Tensor& p) {
  auto& m = params();
  auto it = m.find(p.storage().unsafeGetStorageImpl());
  if (it == m.end()) return nullptr;
  if (it->second.owner.expired()) {
    m.erase(it);
    return nullptr;
  }
  auto* active = it->second.active;
  return active && p.dim() == 4 && active->cin == p.size(1) && active->cout == p.size(0) ? active : nullptr;
}

void activate_param(const at::Tensor& p, Param& state) {
  auto& parameter = params().at(p.storage().unsafeGetStorageImpl());
  TORCH_CHECK(std::any_of(parameter.states.begin(), parameter.states.end(),
                         [&](const auto& item) { return item.get() == &state; }),
              "optimizer state does not belong to its parameter");
  parameter.active = &state;
  prune_states(parameter);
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

// BatchNorm coefficient objects (conv3x3w.py --coef) that live across steps,
// so the optimizer writes gamma/beta into them (parameter_pack Field) and the
// host does not read P each step. Field bytes are the optimizer's, all other
// object bytes (headers, saved statistics) the chain's. Each side writes only
// its own cache lines, and every host write is flushed before use, so a
// whole-buffer flush never writes stale host lines over an NPU field.
struct CoefficientField {
  c10::weak_intrusive_ptr<c10::StorageImpl> owner{c10::intrusive_ptr<c10::StorageImpl>()};
  const c10::StorageImpl* storage = nullptr;
  int64_t storage_offset = 0;
  parameter_pack::Field layout{};
  std::shared_ptr<Conv3x3wPacked> headers;
  // The parameter version the objects hold. Empty: rewrite before use.
  std::optional<allocation_version::Stamp> written;
  // A chain used the objects since the optimizer's last field write; idle
  // counts the optimizer steps without such a use (unused objects drop).
  bool used = false;
  int idle = 0;
};
struct CoefficientObjects {
  enum class Kind { Forward, Backward } kind;
  std::vector<CoefficientField> fields;  // forward: gamma at 0, beta at 1024; backward: gamma at 0
  int64_t host_begin = 0;                // first chain-owned byte of each object
  std::shared_ptr<Conv3x3wPacked> buffer, scratch;
  std::vector<std::shared_ptr<Conv3x3wPacked>> views;  // per (target, block) object
  std::vector<std::vector<uint8_t>> host_bytes;        // last chain region per object
  bool alive() const {
    return std::none_of(fields.begin(), fields.end(), [](const auto& f) { return f.owner.expired(); });
  }
  bool stale() const {
    return std::all_of(fields.begin(), fields.end(), [](const auto& f) { return f.idle >= 2; });
  }
};
std::mutex coefficient_objects_mutex;
std::vector<std::shared_ptr<CoefficientObjects>> coefficient_objects_registry;

// TODO(B4): consumers register here at use time and the optimizer looks the
// objects up by parameter storage. Revisit with planner-declared consumer
// layouts (parameter_layout::Demands), which do not yet cover rank-1 fields.
std::shared_ptr<CoefficientObjects> coefficient_objects(CoefficientObjects::Kind kind,
    const std::vector<const at::Tensor*>& parameters, int64_t values, int64_t width, int64_t targets) {
  std::lock_guard<std::mutex> lock(coefficient_objects_mutex);
  auto& registry = coefficient_objects_registry;
  std::erase_if(registry, [](const auto& objects) { return !objects->alive() || objects->stale(); });
  for (const auto& objects : registry) {
    if (objects->kind != kind || objects->fields.size() != parameters.size()) continue;
    bool same = true;
    for (size_t i = 0; same && i < parameters.size(); ++i) {
      const auto& f = objects->fields[i];
      same = f.storage == parameters[i]->storage().unsafeGetStorageImpl() &&
             f.storage_offset == parameters[i]->storage_offset() && f.layout.values == values &&
             f.layout.width == width && f.layout.targets == targets;
    }
    if (same) {
      for (auto& f : objects->fields) f.used = true;
      return objects;
    }
  }
  auto objects = std::make_shared<CoefficientObjects>();
  objects->kind = kind;
  objects->host_begin = kind == CoefficientObjects::Kind::Forward ? 2048 : 1024;
  for (size_t i = 0; i < parameters.size(); ++i) {
    CoefficientField f;
    f.owner = parameters[i]->storage().getWeakStorageImpl();
    f.storage = parameters[i]->storage().unsafeGetStorageImpl();
    f.storage_offset = parameters[i]->storage_offset();
    TORCH_CHECK(parameters[i]->dim() == 1 && parameters[i]->is_contiguous() && parameters[i]->numel() == values,
                "coefficient field requires an exact contiguous parameter view");
    f.layout = {values, width, targets, int64_t(i) * 1024};
    f.layout.validate();
    f.used = true;
    TORCH_CHECK(f.layout.offset + 4 * width <= objects->host_begin, "coefficient field overlaps chain bytes");
    f.headers = own_buffer(f.layout.headers_bytes());
    auto* data = static_cast<uint8_t*>(f.headers->ptr);
    for (int64_t b = 0; b < (f.layout.blocks() + 31) / 32 * 32; ++b)
      f.layout.write_control(data + size_t(b) * parameter_pack::Field::control_bytes, b);
    TORCH_CHECK(shim_bo_sync_to_device(f.headers->bo) == 0, "failed to sync coefficient field metadata: ", shim_last_error());
    objects->fields.push_back(std::move(f));
  }
  const auto& layout = objects->fields.at(0).layout;
  objects->buffer = own_buffer(layout.result_bytes());
  objects->scratch = own_buffer(parameter_pack::Field::scratch_bytes);
  for (int64_t t = 0; t < targets; ++t)
    for (int64_t b = 0; b < layout.blocks(); ++b)
      objects->views.push_back(packed_buffer::device_view(objects->buffer, layout.object_offset(t, b), size_t(kObj)));
  objects->host_bytes.resize(objects->views.size());
  registry.push_back(objects);
  return objects;
}

// Fields an optimizer step of `parameter` writes: (objects, field index) of
// the objects a chain used since the previous write (taken: the use clears).
// A field it skips keeps its old stamp, so a later use refreshes it on the host.
std::vector<std::pair<std::shared_ptr<CoefficientObjects>, size_t>> take_coefficient_fields(const at::Tensor& parameter) {
  std::lock_guard<std::mutex> lock(coefficient_objects_mutex);
  std::vector<std::pair<std::shared_ptr<CoefficientObjects>, size_t>> found;
  const auto* storage = parameter.storage().unsafeGetStorageImpl();
  for (const auto& objects : coefficient_objects_registry)
    if (objects->alive())
      for (size_t i = 0; i < objects->fields.size(); ++i) {
        auto& f = objects->fields[i];
        if (f.storage != storage || f.storage_offset != parameter.storage_offset() ||
            parameter.dim() != 1 || !parameter.is_contiguous() || parameter.numel() != f.layout.values) continue;
        if (!f.used) {
          ++f.idle;
          continue;
        }
        f.used = false;
        f.idle = 0;
        f.written.reset();  // a partially failed device write cannot retain the old stamp
        found.emplace_back(objects, i);
      }
  return found;
}
// After the optimizer published the parameter (`version`): the fields hold it.
void coefficient_fields_written(const std::vector<std::pair<std::shared_ptr<CoefficientObjects>, size_t>>& fields,
                                const std::optional<allocation_version::Stamp>& version) {
  std::lock_guard<std::mutex> lock(coefficient_objects_mutex);
  for (const auto& [objects, i] : fields) objects->fields.at(i).written = version;
}

// Host path for fields the optimizer did not write since the parameter's last
// change (first step, a host optimizer, a CPU write). Returns whether any
// host bytes changed.
thread_local const char* adam_fill_trigger = "other";
thread_local uint64_t adam_fill_trigger_seq = 0;
struct AdamFillTrigger {
  const char* previous = adam_fill_trigger;
  uint64_t previous_seq = adam_fill_trigger_seq;
  AdamFillTrigger(const char* site, uint64_t seq) { adam_fill_trigger=site; adam_fill_trigger_seq=seq; }
  ~AdamFillTrigger() { adam_fill_trigger=previous; adam_fill_trigger_seq=previous_seq; }
};
bool refresh_coefficient_fields(CoefficientObjects& objects, const std::vector<const at::Tensor*>& parameters,
                                const char* site, uint64_t seq) {
  bool dirty = false;
  for (size_t i = 0; i < objects.fields.size(); ++i) {
    auto& f = objects.fields[i];
    const auto& t = *parameters.at(i);
    auto* allocation = xdna_allocation_of(t.storage().unsafeGetStorageImpl());
    std::optional<allocation_version::Stamp> written;
    {
      std::lock_guard<std::mutex> lock(coefficient_objects_mutex);
      written = f.written;
    }
    if (allocation && allocation_matches(written, *allocation)) {
      g_coefficient_fields_device.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    ScopedMappedCpu scope("npu_chain.coef_field_host");
    if(lazy_debug()) std::fprintf(stderr,"lazy coef host site=%s #%lu field=%zu storage=%p\n",
        site,(unsigned long)seq,i,(void*)t.storage().unsafeGetStorageImpl());
    AdamFillTrigger trigger(site,seq);
    ensure_host_current(t);
    const auto values = cpu_alias(t).to(at::kFloat).contiguous();
    TORCH_CHECK(values.numel() == f.layout.values, "coefficient field parameter changed size");
    auto* base = static_cast<uint8_t*>(objects.buffer->ptr);
    for (int64_t target = 0; target < f.layout.targets; ++target)
      for (int64_t b = 0; b < f.layout.blocks(); ++b) {
        auto* p = reinterpret_cast<float*>(base + f.layout.object_offset(target, b) + size_t(f.layout.offset));
        std::fill_n(p, f.layout.width, 0.f);
        std::copy_n(values.const_data_ptr<float>() + b * f.layout.width, f.layout.block_values(b), p);
      }
    const auto stamp = allocation ? std::optional<allocation_version::Stamp>(allocation_stamp(*allocation)) : std::nullopt;
    {
      std::lock_guard<std::mutex> lock(coefficient_objects_mutex);
      f.written = stamp;
    }
    dirty = true;
  }
  return dirty;
}
// Writes the chain-owned bytes [host_begin, kObj) of object `index` if they changed.
bool write_coefficient_host_bytes(CoefficientObjects& objects, size_t index, std::vector<uint8_t> bytes) {
  TORCH_CHECK(bytes.size() == size_t(kObj - objects.host_begin), "coefficient object chain region size");
  if (objects.host_bytes.at(index) == bytes) return false;
  const auto& layout = objects.fields.at(0).layout;
  const int64_t target = int64_t(index) / layout.blocks(), block = int64_t(index) % layout.blocks();
  std::memcpy(static_cast<uint8_t*>(objects.buffer->ptr) + layout.object_offset(target, block) + size_t(objects.host_begin),
              bytes.data(), bytes.size());
  objects.host_bytes[index] = std::move(bytes);
  return true;
}

// State element offsets (uint16 units) of value (co, ci, t): chunk ((ob nch
// + ch) 9 + t) 8 + 2 rowc + half, inside [cib][cob][a][e].
template <class F>
void for_each_value(int64_t cin, int64_t cout, F f) {
  const int64_t nch = cin / 64, real = cout / 128 * nch * 72;
#pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < real; ++c) {
    const int64_t half = c % 2, rowc = c / 2 % 4, t = c / 8 % 9, pair = c / 72;
    const int64_t ch = pair % nch, ob = pair / nch;
    for (int64_t j = 0; j < kChunk; ++j) {
      const int64_t cib = j / 256, cob = j / 64 % 4, a = j / 8 % 8, e = j % 8;
      const int64_t co = 128 * ob + 32 * rowc + 8 * cob + e, ci = 64 * ch + 32 * half + 8 * cib + a;
      f(c * kInObj, j, (co * cin + ci) * 9 + t);
    }
  }
}

bool gradient_matches(const at::Tensor& p,const at::Tensor& g,bool physical) {
  return g.defined() && g.device().type()==kXdnaType && g.scalar_type()==at::kBFloat16 &&
      g.sizes()==p.sizes() && !g.is_neg() && !g.is_conj() &&
      (physical || (g.is_contiguous() && g.storage_offset()==0));
}

bool writable_state_tensor(const at::Tensor& tensor);
std::string state_selection_key(const at::Tensor& tensor);
bool eligible(const at::Tensor& p, const at::Tensor& g, const at::Tensor& m, const at::Tensor& v,
              bool physical_gradient=false) {
  auto ok = [&](const at::Tensor& t) {
    return t.defined() && t.device().type() == kXdnaType && t.scalar_type() == at::ScalarType::BFloat16 &&
           writable_state_tensor(t) && t.sizes() == p.sizes();
  };
  return ok(p) && gradient_matches(p,g,physical_gradient) && ok(m) && ok(v) && p.dim() == 4 && p.size(2) == 3 && p.size(3) == 3 &&
         adam_layout::native_state_supported(p.size(1),p.size(0)) && !p.is_neg() && !g.is_neg();
}

// F's and D's layouts (q.f_s2, q.d_slot, q.d_s2) and the stream packing
// them.  F: per output block its objects, then 2 spare (bias, stats); D:
// per input block its objects, then kDxSpare spare: a dX stage's identity
// sources (its own and up to two extra gradient terms, each chunk a
// prologue + tap pair) and the epilogue object.  A stage needing more packs
// its weights on the host (backward_exec host_stage).  Buffers are re-made only when their size changes (a view a
// replayed stage still holds keeps its sub-buffer).
void apply_layout(Param& q, const StateLayout& layout) {
  TORCH_CHECK(q.cin == layout.cin && q.cout == layout.cout && q.chunks == layout.chunks,
              "adam storage recipe does not match its parameter");
  if (!q.f || layout.f_obs != q.f_obs) q.f = own_buffer(layout.forward_bytes);
  if (!q.d || layout.d_obs != q.d_obs) q.d = own_buffer(layout.dx_bytes);
  q.f_obs = layout.f_obs;
  q.d_obs = layout.d_obs;
  q.f_views.clear();
  q.d_views.clear();
  if (!q.p || q.p->bytes < layout.parameter_bytes) q.p = own_buffer(layout.parameter_bytes);
  q.key = layout.key;
  q.args = layout.args;
}
// Layout requests belong to the shared parameter's consumers, even when
// the next update uses another optimizer's moments. Apply only at this use point.
void follow_parameter_layout(Param& q, const Param* active) {
  if (!active || active == &q || active->cin != q.cin || active->cout != q.cout ||
      (active->f_s2 == q.f_s2 && active->d_slot == q.d_slot && active->d_s2 == q.d_s2)) return;
  const auto layout = state_layout(q.cin, q.cout, active->f_s2, active->d_slot, active->d_s2, stride2_tap_counts());
  q.f_epoch = 0;
  apply_layout(q, layout);
  q.f_s2 = active->f_s2;
  q.d_slot = active->d_slot;
  q.d_s2 = active->d_s2;
}

Param& state_of(const at::Tensor& p, const at::Tensor& m, const at::Tensor& v, const StateLayout* initial = nullptr,
                const parameter_layout::Demand* demand = nullptr) {
  if (initial) {
    TORCH_CHECK(initial->cin == p.size(1) && initial->cout == p.size(0),
                "optimizer initial state request does not match its parameter");
    g_planned_optimizer_state_requests.fetch_add(1, std::memory_order_relaxed);
  }
  auto& parameter = parameter_states(p);
  const std::array<const c10::StorageImpl*, 2> moments{m.storage().unsafeGetStorageImpl(), v.storage().unsafeGetStorageImpl()};
  prune_states(parameter);
  const auto selection=state_selection_key(p)+";"+state_selection_key(m)+";"+state_selection_key(v);
  for (const auto& state : parameter.states) {
    if (state->selection_key==selection && state->moment_storages == moments && !state->m_owner.expired() && !state->v_owner.expired() &&
        state->cin == p.size(1) && state->cout == p.size(0)) {
      follow_parameter_layout(*state, parameter.active);
      return *state;
    }
  }
  prune_parameters();
  auto layout = initial ? *initial : initial_state_layout(p.size(1), p.size(0), stride2_tap_counts());
  if (const auto* active = parameter.active; active && active->cin == layout.cin && active->cout == layout.cout)
    layout = state_layout(layout.cin, layout.cout, active->f_s2, active->d_slot, active->d_s2, stride2_tap_counts());
  if (demand) layout = parameter_layout::requested_state_layout(layout, *demand, stride2_tap_counts());
  auto state = std::make_unique<Param>();
  auto& q = *state;
  q.m_owner = m.storage().getWeakStorageImpl();
  q.v_owner = v.storage().getWeakStorageImpl();
  q.moment_storages = moments;
  q.selection_key=selection;
  q.cout = layout.cout;
  q.cin = layout.cin;
  q.chunks = layout.chunks;
  q.s = own_buffer(layout.state_bytes);
  apply_layout(q, layout);
  q.f_s2 = layout.f_s2;
  q.d_slot = layout.d_slot;
  q.d_s2 = layout.d_s2;
  parameter.states.push_back(std::move(state));
  return q;
}

// Consumers declare packing in metadata, but apply it only at their old use
// point. Earlier readers can still own views of the previous packed layout.
void apply_layout_demand(Param& q, const parameter_layout::Demand& demand) {
  const auto f_s2 = demand.forward ? demand.forward->stride2 : q.f_s2;
  const auto d_slot = demand.dx ? demand.dx->slot : q.d_slot;
  const auto d_s2 = demand.dx ? demand.dx->stride2 : q.d_s2;
  if (q.f_s2 == f_s2 && q.d_slot == d_slot && q.d_s2 == d_s2) return;
  const auto layout = state_layout(q.cin, q.cout, f_s2, d_slot, d_s2, stride2_tap_counts());
  q.f_epoch = 0;
  apply_layout(q, layout);
  q.f_s2 = f_s2;
  q.d_slot = d_slot;
  q.d_s2 = d_s2;
}
void request_layout(const at::Tensor& weight, const parameter_layout::Packing& packing) {
  if (auto* q = find_param(weight)) {
    parameter_layout::Demand demand;
    demand.require(packing);
    apply_layout_demand(*q, demand);
  }
}

// Consumer boundary metadata never resolves a graph, pending value or BO.
void request_layout(const at::Tensor& weight, const parameter_layout::Request& request) {
  auto* allocation = xdna_allocation_of(weight.storage().unsafeGetStorageImpl());
  if (allocation && tensor_view_matches(weight, request.value.view)) {
    const auto epoch = allocation->write_epoch.load(std::memory_order_acquire);
    const auto identity = allocation_identity(*allocation, true);
    auto& parameter = parameter_states(weight);
    if (allocation->write_epoch.load(std::memory_order_acquire) == epoch) {
      if (parameter.packing_allocation.lock() != identity) parameter.packing.reset();
      parameter.packing_allocation = identity;
      parameter_layout::record_boundary(parameter.packing, epoch, request.value.view, request.packing);
    }
  }
  request_layout(weight, request.packing);
}
std::optional<parameter_layout::Demand> boundary_layout(const at::Tensor& parameter, const step_graph::Tensor& view) {
  if (!tensor_view_matches(parameter, view)) return std::nullopt;
  auto* storage = parameter.storage().unsafeGetStorageImpl();
  auto* allocation = xdna_allocation_of(storage);
  const auto found = params().find(storage);
  if (!allocation || found == params().end() || found->second.owner.expired()) return std::nullopt;
  const auto epoch = allocation->write_epoch.load(std::memory_order_acquire);
  const auto identity = allocation_identity(*allocation, false);
  if (!identity || found->second.packing_allocation.lock() != identity) return std::nullopt;
  const auto* demand = parameter_layout::boundary_demand(found->second.packing, epoch, view);
  if (!demand) return std::nullopt;
  const auto result = *demand;
  if (allocation->write_epoch.load(std::memory_order_acquire) != epoch) return std::nullopt;
  return result;
}

bool packed_current(const Param& state, const at::Tensor& parameter) {
  return state.f_epoch && allocation_matches(state.pmv[0], *allocation_from_tensor(parameter)) &&
         state.pmv[0]->epoch == state.f_epoch;
}


// A retained raw result is immutable, so only its computation must finish
// before S is reused. Legacy/opaque readers still need their actual read.
void preserve_state_gradient(Param& q) {
  if (!q.g_read) return;
  std::shared_ptr<const RawDwDeviceValue> value;
  {
    std::lock_guard<std::mutex> lock(q.g_read->m);
    value = std::dynamic_pointer_cast<const RawDwDeviceValue>(q.g_read->value);
  }
  if (value) value->computation->run_or_wait();
  else q.g_read->run_or_wait();
}

}  // namespace adam_engine

namespace bn_epilogue {
// Per BatchNorm (its parameters' storages) the destinations of its epilogue
// objects. A forward writes a destination only when a backward used it after
// that BatchNorm's previous forward; one it skips drops (the graph changed).
struct Entry {
  c10::weak_intrusive_ptr<c10::StorageImpl> weight{c10::intrusive_ptr<c10::StorageImpl>()},
      bias{c10::intrusive_ptr<c10::StorageImpl>()};
  const c10::StorageImpl *weight_id = nullptr, *bias_id = nullptr;
  std::array<int64_t, 4> views{};  // parameter offsets and lengths, not storage-only identity
  uint64_t forward = 0;  // token of the last forward that wrote destinations
  std::vector<std::shared_ptr<Destination>> destinations;
  bool alive() const { return (!weight_id || !weight.expired()) && (!bias_id || !bias.expired()); }
};
std::mutex registry_mutex;
std::vector<Entry> registry;
std::atomic<uint64_t> next_token{1};
std::atomic<uint64_t> g_device_objects{0};  // backward epilogue objects the forward wrote (tests)

const c10::StorageImpl* storage_id(const at::Tensor& t) {
  return t.defined() ? t.storage().unsafeGetStorageImpl() : nullptr;
}
// Locked. An undefined parameter (affine=False) keys as null.
Entry* find_entry(const at::Tensor& weight, const at::Tensor& bias, bool create) {
  std::erase_if(registry, [](const Entry& e) { return !e.alive(); });
  const std::array<int64_t, 4> views{weight.defined() ? weight.storage_offset() : 0,
                                      weight.defined() ? weight.numel() : 0,
                                      bias.defined() ? bias.storage_offset() : 0,
                                      bias.defined() ? bias.numel() : 0};
  for (auto& e : registry)
    if (e.weight_id == storage_id(weight) && e.bias_id == storage_id(bias) && e.views == views) return &e;
  if (!create || (!weight.defined() && !bias.defined())) return nullptr;
  Entry e;
  if (weight.defined()) e.weight = weight.storage().getWeakStorageImpl();
  if (bias.defined()) e.bias = bias.storage().getWeakStorageImpl();
  e.weight_id = storage_id(weight);
  e.bias_id = storage_id(bias);
  e.views = views;
  registry.push_back(std::move(e));
  return &registry.back();
}

// The destinations a forward writes, of its block geometry (`blocks` objects
// of `halves` halves). Not used since the previous forward: dropped.
std::vector<std::shared_ptr<Destination>> forward_destinations(const at::Tensor& weight, const at::Tensor& bias,
                                                               int64_t blocks, int64_t halves) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  auto* e = find_entry(weight, bias, false);
  if (!e) return {};
  std::erase_if(e->destinations, [&](const auto& d) {
    return d->used_after != e->forward || d->halves != halves || int64_t(d->blocks.size()) != blocks ||
           std::any_of(d->blocks.begin(), d->blocks.end(), [](const Block& b) { return b.buffer.expired(); });
  });
  std::vector<std::shared_ptr<Destination>> out;
  for (const auto& d : e->destinations)
    if (d->halves == halves && int64_t(d->blocks.size()) == blocks) out.push_back(d);
  return out;
}

// After the forward's run wrote these (destination, block)s: their token.
std::vector<Write> forward_written(const at::Tensor& weight, const at::Tensor& bias,
                                   const std::vector<std::pair<std::shared_ptr<Destination>, size_t>>& writes) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  auto* e = find_entry(weight, bias, false);
  if (!e || writes.empty()) return {};
  const uint64_t token = next_token.fetch_add(1, std::memory_order_relaxed);
  e->forward = token;
  std::vector<Write> out;
  for (const auto& [d, block] : writes) {
    d->blocks.at(block).content = token;
    out.push_back({d, block, token});
  }
  return out;
}

// A backward stage's destination (run: its backward run's id), matched by
// geometry and, for D views, block 0's view; created when new. Null when its
// object would alias another destination's (a D view another stage writes).
std::shared_ptr<Destination> backward_destination(const at::Tensor& weight, const at::Tensor& bias, uint64_t run,
                                                  const std::array<uint8_t, 32>& header, int64_t halves, int64_t blocks,
                                                  uint64_t offset, size_t bytes, const std::shared_ptr<Conv3x3wPacked>& view0) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  auto* e = find_entry(weight, bias, true);
  if (!e) return nullptr;
  for (const auto& d : e->destinations) {
    if (d->claimed == run || d->header != header || d->halves != halves || int64_t(d->blocks.size()) != blocks ||
        d->bytes != bytes || d->view != bool(view0) || d->blocks[0].offset != offset)
      continue;
    if (view0 && d->blocks[0].buffer.lock() != view0) continue;
    d->claimed = run;
    d->used_after = e->forward;
    return d;
  }
  if (view0)
    for (const auto& other : registry)
      for (const auto& d : other.destinations)
        if (d->view && d->blocks[0].offset == offset && d->blocks[0].buffer.lock() == view0) return nullptr;
  auto d = std::make_shared<Destination>();
  d->header = header;
  d->halves = halves;
  d->bytes = bytes;
  d->view = bool(view0);
  d->blocks.resize(size_t(blocks));
  for (auto& b : d->blocks) b.offset = offset;
  d->claimed = run;
  d->used_after = e->forward;
  e->destinations.push_back(d);
  return d;
}

// Block `block`'s B buffer: its own persistent one (allocated once), or `view`
// (an optimizer D view: a changed view's bytes are not a forward's).
std::shared_ptr<Conv3x3wPacked> block_buffer(Destination& d, size_t block, std::shared_ptr<Conv3x3wPacked> view) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  auto& b = d.blocks.at(block);
  if (view) {
    if (b.buffer.lock() != view) {
      b.buffer = view;
      b.content = 0;
    }
    return view;
  }
  if (!b.own) {
    b.own = adam_engine::own_buffer(d.bytes);
    b.buffer = b.own;
    b.content = 0;
  }
  return b.own;
}

// True when the affine's forward wrote block `block` of `d` and nothing
// overwrote it since (the backward then skips its host fold and write).
bool forward_wrote(const XdnaAffine& affine, const std::shared_ptr<Destination>& d, size_t block) {
  if (!affine.batch_norm) return false;
  std::lock_guard<std::mutex> lock(registry_mutex);
  const auto content = d->blocks.at(block).content;
  return content && std::any_of(affine.batch_norm->epilogues.begin(), affine.batch_norm->epilogues.end(),
                                [&](const Write& w) { return w.destination.lock() == d && w.block == block && w.token == content; });
}

// Weight packing can rewrite D's spare objects. Invalidate their tokens before
// an optimizer submission, including one that fails after a partial write.
void invalidate_weight_views() {
  std::lock_guard<std::mutex> lock(registry_mutex);
  for (auto& entry : registry)
    for (auto& destination : entry.destinations)
      if (destination->view)
        for (auto& block : destination->blocks) block.content = 0;
}

// Another stage may reuse the same D object without a BatchNorm affine.
void invalidate_object(const std::shared_ptr<Conv3x3wPacked>& buffer, uint64_t offset) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  for (auto& entry : registry)
    for (auto& destination : entry.destinations)
      for (auto& block : destination->blocks)
        if (block.offset == offset && block.buffer.lock() == buffer) block.content = 0;
}

// The host wrote block `block`'s object (no forward write is current).
void host_written(Destination& d, size_t block) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  d.blocks.at(block).content = 0;
}
}  // namespace bn_epilogue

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
// s2_dx_slots): per input-channel block, then adam_engine::kDxSpare spare
// objects (identity taps, epilogue).
namespace adam_engine {
bool mapped_parameter_current(const at::Tensor&, bool, int64_t, int64_t, size_t,const parameter_matrix::Projection&);
std::shared_ptr<Conv3x3wPacked> mapped_parameter_b(const at::Tensor&, bool, int64_t, size_t, int64_t, int64_t, int,const parameter_matrix::Projection&);
}

std::shared_ptr<Conv3x3wPacked> npu_adam_b(const at::Tensor& weight, bool dx, int64_t ob, size_t bytes, int64_t slot,
                                           int64_t s2 = 0, int ph = 0,const parameter_matrix::Projection& projection=parameter_matrix::Original{}) {
  if(auto packed=adam_engine::mapped_parameter_b(weight,dx,ob,bytes,slot,s2,ph,projection)) {
    (dx?g_npu_adam_d_reads:g_npu_adam_f_reads).fetch_add(1,std::memory_order_relaxed);
    return packed;
  }
  if (parameter_matrix::mapped(projection) || !adam_runtime_slot() || !adam_engine::eligible(weight, weight, weight, weight)) return nullptr;
  auto* qp = adam_engine::find_param(weight);
  if (!qp) return nullptr;
  auto& q = *qp;
  if (!adam_engine::packed_current(q, weight) || !npu_adam_layout(q, dx, slot, s2)) return nullptr;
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
        views.push_back(packed_buffer::device_view(buf, size_t(b) * block + off, block - off));
      }
  }
  (dx ? g_npu_adam_d_reads : g_npu_adam_f_reads).fetch_add(1, std::memory_order_relaxed);
  return views[size_t(ob * parts + ph)];
}

// True when npu_adam_b will give every block of this weight (the chain need
// not read the weight on the host: it is a pending fill from S); with
// bytes, also that a block's B of that size fits (plain layouts).
bool npu_adam_current(const at::Tensor& weight, bool dx, int64_t slot, int64_t s2 = 0, size_t bytes = 0,
                      const parameter_matrix::Projection& projection=parameter_matrix::Original{}) {
  if(adam_engine::mapped_parameter_current(weight,dx,slot,s2,bytes,projection)) return true;
  if (parameter_matrix::mapped(projection) || !adam_runtime_slot() || !adam_engine::eligible(weight, weight, weight, weight)) return false;
  auto* q = adam_engine::find_param(weight);
  return q && adam_engine::packed_current(*q, weight) && npu_adam_layout(*q, dx, slot, s2) &&
         bytes <= static_cast<size_t>(dx ? q->d_obs : q->f_obs) * adam_engine::kObj;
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
  auto* q = find_param(weight);
  if (!q) return nullptr;
  preserve_state_gradient(*q);
  return q;
}

// One step of parameter i on the NPU (torch's fused Adam semantics, adam.py).

const at::Tensor& tensor_argument_at(const step_graph::Argument& argument,
                                     const torch::jit::Stack& stack, size_t base) {
  TORCH_CHECK(base <= stack.size() && argument.index < stack.size() - base,
              "tensor argument is outside its stack");
  const c10::IValue* value = &stack[base + argument.index];
  for (size_t element : argument.elements) {
    TORCH_CHECK(value->isList() && element < value->toListRef().size(), "tensor argument has an invalid list path");
    value = &value->toListRef()[element];
  }
  TORCH_CHECK(value->isTensor(), "tensor argument does not name a tensor");
  return value->toTensor();
}

void preserve_optimizer_writes(const std::vector<step_graph::Argument>& writes,
                               const torch::jit::Stack& stack, size_t base, const SavedValueFactory& field_snapshot = {},
                               ReadPreservation mode = ReadPreservation::AllReaders) {
  TORCH_CHECK(base <= stack.size(), "optimizer write barrier has an invalid stack base");
  for (const auto& write : writes) {
    const auto& tensor = tensor_argument_at(write, stack, base);
    if (tensor.defined() && tensor.device().type() == kXdnaType)
      materialize_dependents(allocation_from_tensor(tensor), field_snapshot, mode);
  }
}

// Preserve an earlier G computation before manual repacking. Immutable raw
// rows keep saved readers valid without filling their CPU tensors.
// Do this before claims because an earlier computation can need a state job.
bool prepare_state_gradient(Param& q, const at::Tensor& gradient, const optimizer_execution::Gradient& request,
                            const std::shared_ptr<const RawDwDeviceValue>& device_input = {}) {
  if (q.g_job && allocation_matches(q.gradient, *allocation_from_tensor(gradient)) &&
      optimizer_execution::permits_state_gradient(request.source, q.g_job->inputs, q.g_job->id))
    return true;
  preserve_state_gradient(q);
  if (!device_input) ensure_host_current(gradient);
  return false;
}

using StateField = state_fields::Field;
using FlatStateOrder = state_fields::Flat;
using NativeStateOrder = state_fields::Native;
using DenseStateOrder = state_fields::Dense;
using StateFieldOrder = state_fields::Order;

struct StateFieldValue : deferred_jobs::DeviceValue {
  std::shared_ptr<Conv3x3wPacked> state;
  int64_t first, values;
  allocation_version::Stamp stamp;
  StateField field;
  StateFieldOrder order;
  // Completed coefficient variants belong to this stamped root version, not
  // to whichever optimizer context last selected a writable subview. Event
  // execution, like the existing optimizer pack caches, serializes mutation.
  mutable std::vector<std::shared_ptr<PackedParameter>> parameter_packs;
  mutable std::shared_ptr<Conv3x3wPacked> flat_parameter_state;
  struct DensePacks {
    std::shared_ptr<Conv3x3wPacked> forward, dx;
    bool bias;
  };
  std::optional<DensePacks> dense_packs;

  StateFieldValue(std::shared_ptr<Conv3x3wPacked> buffer, int64_t base, int64_t count,
                  allocation_version::Stamp version, StateField role, StateFieldOrder layout)
      : state(std::move(buffer)), first(base), values(count), stamp(std::move(version)), field(role), order(layout) {
    TORCH_CHECK(state && first >= 0 && values > 0 && size_t(field) < 3, "invalid state field value");
    const auto* dense = std::get_if<DenseStateOrder>(&order);
    const uint64_t chunks = dense ? uint64_t(dense->state_chunks()) : uint64_t(values / kChunk + (values % kChunk != 0));
    if (dense) TORCH_CHECK(adam_layout::layout_product(dense->k,dense->o)==values,"Dense state logical shape changed");
    const uint64_t capacity = state->bytes / (kInObj * 2);
    TORCH_CHECK(uint64_t(first) <= capacity && chunks <= capacity - uint64_t(first), "short state field value");
    if (const auto* native = std::get_if<NativeStateOrder>(&order))
      TORCH_CHECK(native->cin > 0 && native->cout > 0 && native->cin % 128 == 0 && native->cout % 128 == 0 &&
                  values % native->cin == 0 && values / native->cin % 9 == 0 && values / native->cin / 9 == native->cout,
                  "native state field geometry differs from its values");
  }
  bool retain_after_host_read() const noexcept override { return true; }
};
using StateFieldInputs = std::array<std::shared_ptr<const StateFieldValue>, 3>;
using MomentInputs = std::array<std::shared_ptr<const StateFieldValue>, 2>;
struct DenseGradientValue final : deferred_jobs::DeviceValue {
  std::shared_ptr<Conv3x3wPacked> buffer;
  DenseStateOrder order;
  allocation_version::Stamp stamp;
  DenseGradientValue(std::shared_ptr<Conv3x3wPacked> b,DenseStateOrder o,allocation_version::Stamp s)
      :buffer(std::move(b)),order(std::move(o)),stamp(std::move(s)) {}
  bool retain_after_host_read() const noexcept override { return true; }
};
std::shared_ptr<const DenseGradientValue> dense_gradient_owner(const at::Tensor& t) {
  if(!t.defined() || t.dim()!=2 || t.scalar_type()!=at::kBFloat16 || !t.is_contiguous() || t.storage_offset() ||
      t.is_neg() || t.is_conj())return {};
  auto* a=xdna_allocation_of(t.storage().unsafeGetStorageImpl());
  if(!a)return {};
  std::shared_ptr<DeferredHostJob> job;
  {std::lock_guard<std::mutex> lock(a->pending_mutex);job=a->pending_host_write;}
  if(!job)return {};
  return job->borrow_device_value<DenseGradientValue>([&](const auto& value) {
    return t.size(0)==value.order.o && t.size(1)==value.order.k && allocation_matches(value.stamp,*a);
  });
}

// This borrows root authority only. A consumer must validate its whole or
// strided logical view before it can address any field bytes.
std::shared_ptr<const StateFieldValue> state_field_owner(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.scalar_type()!=at::kBFloat16 || tensor.is_neg() || tensor.is_conj()) return {};
  auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if (!allocation) return {};
  std::shared_ptr<DeferredHostJob> reader;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    reader = allocation->pending_host_write;
  }
  if (!reader) return {};
  std::lock_guard<std::mutex> lock(reader->m);
  const auto value = std::dynamic_pointer_cast<const StateFieldValue>(reader->value);
  const bool readable = reader->state == DeferredHostJob::State::Pending ||
                        reader->state == DeferredHostJob::State::Done;
  if (!readable || reader->err || !value || !allocation_matches(value->stamp,*allocation)) return {};
  return value;
}

// A compact weight's current Dense P pack (dense_linear_execution.inc) records
// which physical order its dense consumers use. A later optimizer flush plans
// the first state in that order instead of choosing one by flush grouping.
std::optional<bool> dense_forward_bias_metadata(const c10::StorageImpl* storage) {
  auto* a=xdna_allocation_of(storage);
  if(!a)return {};
  std::lock_guard<std::mutex> lock(a->packed_mutex);
  if(!allocation_matches(a->dense_vote_stamp,*a))return {};
  return a->dense_votes[1]>=a->dense_votes[0];
}

std::vector<int64_t> dense_weight_order_metadata(const c10::StorageImpl* storage) {
  auto* allocation=xdna_allocation_of(storage);
  if(!allocation)return {};
  std::lock_guard<std::mutex> lock(allocation->packed_mutex);
  const auto& order=allocation->dense_p_order;
  if(!order || !allocation_matches(allocation->dense_p_stamp,*allocation))return {};
  return {order->k,order->o,order->fold?order->fold->channels():0,order->fold?order->fold->pixels():0};
}

std::optional<step_graph::FieldRoot> field_root_metadata(const c10::StorageImpl* storage) {
  auto* allocation=xdna_allocation_of(storage);
  if(!allocation)return {};
  std::shared_ptr<DeferredHostJob> reader;
  {std::lock_guard<std::mutex> lock(allocation->pending_mutex);reader=allocation->pending_host_write;}
  if(!reader)return {};
  std::lock_guard<std::mutex> lock(reader->m);
  const auto source=std::dynamic_pointer_cast<const StateFieldValue>(reader->value);
  if(reader->err || !source || !allocation_matches(source->stamp,*allocation) ||
      (reader->state!=DeferredHostJob::State::Pending && reader->state!=DeferredHostJob::State::Done))return {};
  const auto* native=std::get_if<NativeStateOrder>(&source->order);
  const auto* dense=std::get_if<DenseStateOrder>(&source->order);
  return step_graph::FieldRoot{source->values,size_t(source->field),native?native->cin:0,native?native->cout:0,
      dense?dense->k:0,dense?dense->o:0,dense&&dense->fold?dense->fold->channels():0,dense&&dense->fold?dense->fold->pixels():0};
}

std::string state_selection_key(const at::Tensor& tensor) {
  std::string key=std::to_string(tensor.storage_offset());
  for(auto n:tensor.sizes())key+=","+std::to_string(n);
  key+="/";
  for(auto n:tensor.strides())key+=","+std::to_string(n);
  if(const auto root=field_root_metadata(tensor.storage().unsafeGetStorageImpl()))
    key+="F"+std::to_string(root->values)+","+std::to_string(root->field)+","+std::to_string(root->cin)+","+std::to_string(root->cout)+
        ","+std::to_string(root->dense_k)+","+std::to_string(root->dense_o)+","+std::to_string(root->dense_c)+","+std::to_string(root->dense_pixels);
  return key;
}
std::shared_ptr<const StateFieldValue> writable_state_field_input(const at::Tensor& tensor) {
  const auto source=state_field_owner(tensor);
  if(!source)return {};
  try {
    (void)state_field_view::View(source->values,tensor.storage_offset(),tensor.sizes().vec(),tensor.strides().vec()).check_one_to_one();
    return source;
  } catch(const std::invalid_argument&) {return {};}
    catch(const std::overflow_error&) {return {};}
}
bool writable_state_tensor(const at::Tensor& tensor) {
  if(!tensor.defined() || tensor.is_neg() || tensor.is_conj())return false;
  if(auto source=state_field_owner(tensor))
    return !std::holds_alternative<DenseStateOrder>(source->order) && bool(writable_state_field_input(tensor));
  return tensor.is_contiguous() && tensor.storage_offset()==0;
}
bool writable_state_inputs(const at::Tensor& p,const at::Tensor& m,const at::Tensor& v) {
  if(!writable_state_tensor(p) || !writable_state_tensor(m) || !writable_state_tensor(v))return false;
  return p.storage().unsafeGetStorageImpl()!=m.storage().unsafeGetStorageImpl() &&
         p.storage().unsafeGetStorageImpl()!=v.storage().unsafeGetStorageImpl() &&
         m.storage().unsafeGetStorageImpl()!=v.storage().unsafeGetStorageImpl();
}

bool state_field_whole_view(const at::Tensor& tensor,const StateFieldValue& value) {
  if (!tensor.is_contiguous() || tensor.storage_offset()!=0 || value.values!=tensor.numel()) return false;
  if (const auto* dense=std::get_if<DenseStateOrder>(&value.order))
    return tensor.dim()==2 && tensor.size(0)==dense->o && tensor.size(1)==dense->k;
  const auto* native=std::get_if<NativeStateOrder>(&value.order);
  return !native || (tensor.dim()==4 && tensor.size(0)==native->cout && tensor.size(1)==native->cin &&
                     tensor.size(2)==3 && tensor.size(3)==3);
}
std::shared_ptr<const StateFieldValue> state_field_input(const at::Tensor& tensor) {
  auto value=state_field_owner(tensor);
  return value && state_field_whole_view(tensor,*value) ? value : nullptr;
}

// A cross-flush Dense update only reuses one stamped P/M/V arena. Three
// shape-compatible but independently published roots do not establish it.
std::optional<StateFieldInputs> dense_state_input(const std::array<const at::Tensor*,3>& tensors,
                                                  const DenseStateOrder& order) {
  StateFieldInputs result;
  for(size_t role=0;role<result.size();++role) result[role]=state_field_input(*tensors[role]);
  return state_fields::same_dense_arena(order,result) ? std::optional<StateFieldInputs>{std::move(result)} : std::nullopt;
}

// Strict whole-root predicates remain available to whole-only consumers.
// Writable aliases use writable_state_field_input plus the separate private
// capture/complete-root overlay/publication path; they never retag this root.
std::shared_ptr<const StateFieldValue> whole_state_field_input(const at::Tensor& tensor) {
  auto source=state_field_owner(tensor);
  return source && tensor.is_contiguous() && tensor.storage_offset()==0 && tensor.numel()==source->values
      ? std::move(source) : nullptr;
}
bool whole_state_inputs(const at::Tensor& p,const at::Tensor& m,const at::Tensor& v) {
  if(!p.defined() || !m.defined() || !v.defined()) return false;
  // Distinct tensor allocations may share one interleaved S (supported role
  // swaps). Multiple mutable roles on the SAME allocation need separate
  // publication semantics and must not be retagged as three whole fields.
  if(p.storage().unsafeGetStorageImpl()==m.storage().unsafeGetStorageImpl() ||
     p.storage().unsafeGetStorageImpl()==v.storage().unsafeGetStorageImpl() ||
     m.storage().unsafeGetStorageImpl()==v.storage().unsafeGetStorageImpl()) return false;
  for(const auto* tensor:{&p,&m,&v})
    if(auto source=state_field_owner(*tensor); source &&
       (!tensor->is_contiguous() || tensor->storage_offset()!=0 || tensor->numel()!=source->values)) return false;
  return true;
}
MomentInputs native_moment_inputs(const Param& target, const at::Tensor& m, const at::Tensor& v) {
  MomentInputs result{};
  const std::array<const at::Tensor*, 2> tensors{&m, &v};
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (allocation_matches(target.pmv[i + 1], *allocation_from_tensor(*tensors[i]))) continue;
    auto source=writable_state_field_input(*tensors[i]);
    if(source && tensors[i]->numel()==adam_layout::layout_product(adam_layout::layout_product(target.cin,target.cout),9))
      result[i]=std::move(source);
  }
  return result;
}

// A step of parameter q before the joined run (torch's fused Adam semantics,
// adam.py): its state in S current, its scalars in P, both flushed.
void step_prepare(Param& q, const at::Tensor& param, const at::Tensor& grad, const at::Tensor& m, const at::Tensor& v,
                  double lr, double b1, double b2, double wd, double eps, double t, bool adamw, bool g_in_state,
                  const std::shared_ptr<Conv3x3wPacked>& parameter_source = {}, const MomentInputs& moment_sources = {}) {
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
    const auto* source = i ? moment_sources[i - 1].get() : nullptr;
    if (source) TORCH_CHECK(allocation_matches(source->stamp, *a), "native moment input changed before preparation");
    if (allocation_matches(q.pmv[i], *a) || (i == 0 && parameter_source) || source)
      release_pending_host_write(a);
    else
      hp[i] = host(*pmv[i]);
  }
  uint16_t* gp = g_in_state ? nullptr : host(grad);
  auto* st = static_cast<uint16_t*>(q.s->ptr);
  if (gp || hp[0] || hp[1] || hp[2]) {
    ScopedMappedCpu pack("npu_adam.host_pack");
    for_each_value(q.cin, q.cout, [&](int64_t base, int64_t j, int64_t w) {
      if (gp) {
        st[base + 2 * j] = 0;  // G fp32 = the bf16 gradient, exact
        st[base + 2 * j + 1] = gp[w];
      }
      for (size_t i = 0; i < 3; ++i)
        if (hp[i]) st[base + (2 + int64_t(i)) * kChunk + j] = hp[i][w];
    });
  }
  q.g_job = nullptr;  // G consumed
  q.g_rows.reset();  // saved readers and the claimed batch own their raw result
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
allocation_version::Stamp finish_state_root(const at::Tensor& tensor,const StateFieldValue& output);
void step_finish(Param& q, const at::Tensor& param, const at::Tensor& m, const at::Tensor& v,
                 const StateFieldInputs& roots={}) {
  {
    ScopedMappedCpu sync_out("npu_adam.sync_out");
    TORCH_CHECK(shim_bo_sync_from_device(q.s->bo) == 0, "failed to sync the adam state: ", shim_last_error());
  }
  const std::array<const at::Tensor*, 3> pmv{&param, &m, &v};
  for (size_t i = 0; i < 3; ++i) {
    if(roots[i]) {q.pmv[i]=finish_state_root(*pmv[i],*roots[i]);continue;}
    auto* dst = static_cast<uint16_t*>(cpu_alias(*pmv[i]).data_ptr());
    release_pending_host_write(allocation_from_tensor(*pmv[i]));  // a finished job keeps the slot
    auto reader = std::make_shared<DeferredHostJob>([cin = q.cin, cout = q.cout, s = q.s, dst, i, owner=pmv[i]->storage().unsafeGetStorageImpl()]() {
      if(lazy_debug()) std::fprintf(stderr,"lazy adam fill site=step_finish owner=%p field=%zu trigger=%s #%lu\n",(void*)owner,i,adam_fill_trigger,(unsigned long)adam_fill_trigger_seq);
      ScopedMappedCpu fill("npu_adam.host_fill");
      const auto* st = static_cast<const uint16_t*>(s->ptr);
      for_each_value(cin, cout, [&](int64_t base, int64_t j, int64_t w) { dst[w] = st[base + (2 + int64_t(i)) * kChunk + j]; });
      g_npu_adam_host_fills.fetch_add(1, std::memory_order_relaxed);
    }, deferred_jobs::Known{});
    set_pending_host_write(*pmv[i], reader);
    q.pmv[i] = allocation_stamp(*allocation_from_tensor(*pmv[i]));
    auto value = std::make_shared<const StateFieldValue>(q.s, 0, pmv[i]->numel(), *q.pmv[i],
        StateField(i), NativeStateOrder{q.cin, q.cout});
    std::lock_guard<std::mutex> lock(reader->m);
    if (reader->state == DeferredHostJob::State::Pending) reader->value = std::move(value);
  }
  q.f_epoch = q.pmv[0]->epoch;
  if(!roots[0]) activate_param(param, q);
  g_npu_adam_params.fetch_add(1, std::memory_order_relaxed);
}

// Legacy direct-native P helper. Optimizer P/M/V now uses the bounded
// capture_state_inputs path below for independent roles/orders and snapshots.
// F/D readiness alone never authorizes a field input.
std::shared_ptr<Conv3x3wPacked> native_parameter_source(const Param& target, const at::Tensor& parameter) {
  auto* allocation = allocation_from_tensor(parameter);
  if (allocation_matches(target.pmv[0], *allocation)) return {};
  const auto* source = find_param(parameter);
  if (!source || source == &target || !source->s || source->s == target.s ||
      source->cin != target.cin || source->cout != target.cout || source->s->bytes != target.s->bytes ||
      target.s->bytes > (uint64_t(1) << 28) || !allocation_matches(source->pmv[0], *allocation)) return {};
  return source->s;
}

// The flat arena: every planned parameter the 3x3 state layout cannot hold
// (biases, BatchNorm parameters, 1x1 / 4x4 / narrow weights), stepped by
// one Adam stream per optimizer call and step count. Member i owns whole
// chunks from base: value w at chunk base + w / 1024, lane w % 1024, in torch
// order (no weight objects). The arena is whole rounds of the 32 cores, so a
// bias costs no dispatch of its own; tail lanes stay zero (zero G, M, V keep
// P zero). P, M, V stay in S between steps like a 3x3 state's.
std::atomic<uint64_t> g_npu_adam_flat_params{0};
std::atomic<uint64_t> g_npu_adam_flat_arena_allocations{0};
bool flat_eligible(const at::Tensor& p, const at::Tensor& g, const at::Tensor& m, const at::Tensor& v,
                   bool physical_gradient=false) {
  auto ok = [&](const at::Tensor& t) {
    return t.defined() && t.device().type() == kXdnaType && t.scalar_type() == at::ScalarType::BFloat16 &&
           writable_state_tensor(t) && t.sizes() == p.sizes() && !t.is_neg();
  };
  return p.numel() > 0 && ok(p) && gradient_matches(p,g,physical_gradient) && ok(m) && ok(v) && writable_state_inputs(p,m,v);
}
// An unfinished gradient without an explicitly bound producer output cannot
// be read by flat_prepare after this submission claims its computation.
// Keep the guard for transformed, opaque and already-running producers.
bool gradient_in_flight(const at::Tensor& g) {
  auto* allocation = allocation_from_tensor(g);
  std::shared_ptr<DeferredHostJob> pending;
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    pending = allocation->pending_host_write;
  }
  if (!pending) return false;
  std::lock_guard<std::mutex> lock(pending->m);
  return pending->state == DeferredHostJob::State::Pending || pending->state == DeferredHostJob::State::Running;
}
enum class DwInputRoute { Producer, Raw };
struct DwInput {
  std::shared_ptr<DeferredHostJob> reader;
  std::shared_ptr<const RawDwDeviceValue> value;
  std::optional<allocation_version::Stamp> stamp;
  DwInputRoute route;
};

std::optional<DwInput> pending_dw_input(const at::Tensor& parameter, const at::Tensor& gradient,
                                         const optimizer_execution::Gradient& declaration,
                                         const deferred_batches::Bound& demand) {
  // A finished graph value may change the gradient, even if it has one dW
  // prerequisite. Only a direct declared dW or an actual external value can
  // use this producer output. Other inverse transforms remain device work.
  const auto shape = parameter_pack::original_shape(parameter.dim(), [&](size_t i){return parameter.size(i);});
  if (std::holds_alternative<optimizer_execution::ValueGradient>(declaration.source) || !shape)
    return std::nullopt;
  auto* allocation = xdna_allocation_of(gradient.storage().unsafeGetStorageImpl());
  if (!allocation) return std::nullopt;
  const auto stamp = allocation_stamp(*allocation);
  std::shared_ptr<DeferredHostJob> reader;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    reader = allocation->pending_host_write;
  }
  const auto inputs = pending_dw_inputs(gradient);
  const auto* known = std::get_if<deferred_jobs::Known>(&inputs);
  if (!reader || !known || known->jobs.size() != 1) return std::nullopt;
  std::shared_ptr<const RawDwDeviceValue> value;
  {
    std::lock_guard<std::mutex> lock(reader->m);
    if (reader->state != DeferredHostJob::State::Pending) return std::nullopt;
    value = std::dynamic_pointer_cast<const RawDwDeviceValue>(reader->value);
  }
  if (!value || value->gradient.cin != shape->cin || value->gradient.cout != shape->cout ||
      value->gradient.kernel() != shape->kernel ||
      value->plan->passes.empty() || known->jobs[0].id != value->computation->id) return std::nullopt;
  const auto* original = std::get_if<deferred_jobs::Known>(&value->computation->inputs);
  if (!original || original->jobs.size() != 1 || original->jobs[0].id != value->computation->id ||
      original->jobs[0].producer != known->jobs[0].producer) return std::nullopt;
  const auto producer = original->jobs[0].producer;
  const auto disposition = demand.classify(producer, value->computation->id);
  if (disposition != deferred_batches::Disposition::Planned && disposition != deferred_batches::Disposition::External)
    return std::nullopt;
  if (const auto* source = std::get_if<optimizer_execution::DwGradient>(&declaration.source))
    if (!producer || *producer != source->producer) return std::nullopt;
  auto& registry = pending_dws();
  std::lock_guard<std::mutex> lock(registry.m);
  for (const auto& entry : registry.v) {
    if (entry.job.lock() != value->computation) continue;
    const auto* raw = std::get_if<RawDwOutput>(&entry.output);
    if (saved_dw_rows(entry.output) != value->rows || entry.producer != producer || !value->gradient.matches(entry.plan))
      return std::nullopt;
    if (!raw || raw->flat) break;
    std::lock_guard<std::mutex> job_lock(value->computation->m);
    if (value->computation->state == DeferredHostJob::State::Pending && allocation_matches(stamp, *allocation))
      return DwInput{reader, value, stamp, DwInputRoute::Producer};
  }
  std::lock_guard<std::mutex> job_lock(value->computation->m);
  if (value->computation->state == DeferredHostJob::State::Dropped || !allocation_matches(stamp, *allocation))
    return std::nullopt;
  return DwInput{reader, value, stamp, DwInputRoute::Raw};
}

// A consumer's exact registered raw result, independent of optimizer G
// eligibility. The CPU reader remains untouched; it still owns observation of
// the original tensor while a private prefix converts the immutable FP32 rows.
struct RawDwOperand {
  std::shared_ptr<DeferredHostJob> reader;
  std::shared_ptr<const RawDwDeviceValue> value;
  allocation_version::Stamp stamp;
  c10::weak_intrusive_ptr<c10::StorageImpl> storage;
};
bool raw_dw_operand_current(const RawDwOperand& source) {
  const auto storage=source.storage.lock();
  auto* allocation=storage ? xdna_allocation_of(storage.get()) : nullptr;
  if(!allocation || !allocation_matches(source.stamp,*allocation) || allocation->pending_value.load()) return false;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    if(allocation->pending_host_write!=source.reader) return false;
  }
  std::lock_guard<std::mutex> lock(source.reader->m);
  return !source.reader->err && source.reader->value==source.value &&
      (source.reader->state==DeferredHostJob::State::Pending || source.reader->state==DeferredHostJob::State::Done);
}
std::optional<RawDwOperand> bind_raw_dw_read(const at::Tensor& tensor,
    const dw_stream::FlatGradient& projection,uint64_t producer) {
  auto* allocation=is_xdna(tensor) ? xdna_allocation_of(tensor.storage().unsafeGetStorageImpl()) : nullptr;
  if(!allocation || tensor.scalar_type()!=at::kBFloat16 || tensor.is_neg() || tensor.is_conj() ||
      allocation->pending_value.load()) return std::nullopt;
  const auto stamp=allocation_stamp(*allocation);
  std::shared_ptr<DeferredHostJob> reader;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    reader=allocation->pending_host_write;
  }
  if(!reader) return std::nullopt;
  std::shared_ptr<const RawDwDeviceValue> value;
  {
    std::lock_guard<std::mutex> lock(reader->m);
    if(reader->err || (reader->state!=DeferredHostJob::State::Pending && reader->state!=DeferredHostJob::State::Done))
      return std::nullopt;
    value=std::dynamic_pointer_cast<const RawDwDeviceValue>(reader->value);
  }
  if(!value || !projection.same(value->gradient) || !projection.matches(*value->plan)) return std::nullopt;
  {
    std::lock_guard<std::mutex> lock(value->computation->m);
    const auto* identity=std::get_if<deferred_jobs::Known>(&value->computation->inputs);
    // Verify the identity of THIS value's owned computation. Prerequisites
    // never synthesize a new value or authorize an arbitrary expression.
    if(value->computation->err || value->computation->state==DeferredHostJob::State::Dropped ||
       !identity || identity->jobs.size()!=1 || identity->jobs[0].producer!=std::optional<uint64_t>{producer} ||
       identity->jobs[0].id!=value->computation->id) return std::nullopt;
  }
  {
    auto& registry=pending_dws();
    std::lock_guard<std::mutex> lock(registry.m);
    for(const auto& entry:registry.v) if(entry.job.lock()==value->computation) {
      if(saved_dw_rows(entry.output)!=value->rows || entry.producer!=std::optional<uint64_t>{producer} ||
         !projection.matches(entry.plan)) return std::nullopt;
    }
  }
  RawDwOperand result{reader,std::move(value),stamp,tensor.storage().getWeakStorageImpl()};
  return raw_dw_operand_current(result) ? std::optional<RawDwOperand>{std::move(result)} : std::nullopt;
}
const DeferredDwRows::Value& complete_raw_dw_read(const RawDwOperand& source) {
  TORCH_CHECK(raw_dw_operand_current(source),"raw dW read changed before its consumer prefix");
  source.value->computation->run_or_wait();
  TORCH_CHECK(raw_dw_operand_current(source),"raw dW read changed while completing its producer");
  const auto& rows=source.value->rows->rows();
  TORCH_CHECK(rows.passes==source.value->plan->passes.size(),"raw dW source pass geometry changed");
  return rows;
}

template <class Bind>
bool bind_dw_producer(const DwInput& input, const at::Tensor& gradient, Bind&& bind) {
  auto* allocation = xdna_allocation_of(gradient.storage().unsafeGetStorageImpl());
  TORCH_CHECK(allocation && allocation_matches(input.stamp, *allocation), "flat dW gradient changed before binding");
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    TORCH_CHECK(allocation->pending_host_write == input.reader, "flat dW gradient reader changed before binding");
  }
  {
    std::lock_guard<std::mutex> lock(input.reader->m);
    TORCH_CHECK(input.reader->value == input.value, "flat dW gradient value changed before binding");
  }
  auto& registry = pending_dws();
  std::lock_guard<std::mutex> lock(registry.m);
  for (auto& entry : registry.v) {
    if (entry.job.lock() != input.value->computation) continue;
    std::lock_guard<std::mutex> job_lock(input.value->computation->m);
    TORCH_CHECK(saved_dw_rows(entry.output) == input.value->rows && allocation_matches(input.stamp, *allocation),
                "dW producer changed before binding");
    if (input.value->computation->state != DeferredHostJob::State::Pending) return false;
    return bind(entry);
  }
  return false;  // a concurrent completion uses the immutable raw-value route
}

bool bind_flat_dw(const DwInput& input, const at::Tensor& gradient, DwFlatTarget target) {
  return bind_dw_producer(input, gradient, [&](PendingDw& entry) {
    TORCH_CHECK(target.gradient.same(input.value->gradient), "flat dW reader projection changed before binding");
    target.gradient.validate(entry.plan);
    auto* raw = std::get_if<RawDwOutput>(&entry.output);
    if (!raw || raw->flat) return false;
    raw->flat.emplace(std::move(target));
    return true;
  });
}

bool bind_native_dw(const DwInput& input, const at::Tensor& gradient, const std::shared_ptr<Conv3x3wPacked>& state) {
  return bind_dw_producer(input, gradient, [&](PendingDw& entry) {
    auto* raw = std::get_if<RawDwOutput>(&entry.output);
    if (!raw || raw->flat) return false;
    const auto& projection = input.value->gradient.projection;
    TORCH_CHECK(std::holds_alternative<dw_stream::NativeFlat>(projection) || std::holds_alternative<dw_stream::PhaseFlat>(projection),
                "native dW target needs its original3x3 projection");
    TORCH_CHECK(input.value->gradient.cin % 128 == 0 && input.value->gradient.cout % 128 == 0,
                "native dW target requires complete state blocks");
    input.value->gradient.validate(entry.plan);
    const auto bytes = adam_layout::state_chunks(input.value->gradient.cin, input.value->gradient.cout) * adam_layout::kInObj * 2;
    TORCH_CHECK(state && state->bytes >= uint64_t(bytes), "native dW state target is too short");
    entry.output = StateDwOutput{state, raw->rows};
    return true;
  });
}

void append_raw_flat_copy(const DwInput& input, const DwFlatTarget& target,
                          const std::shared_ptr<const program_selection::Program>& program,
                          chain_exec::StreamList& stream, std::vector<chain_exec::Targets>& targets,
                          WeightUpdateOwners& owners) {
  const auto& source = input.value->rows->rows();
  const auto& plan = *input.value->plan;
  target.gradient.validate(plan);
  TORCH_CHECK(source.passes == plan.passes.size() && target.gradient.same(input.value->gradient),
              "flat raw-copy source projection changed");
  const int64_t output_passes = (plan.cochunks + 1) / 2;
  for (size_t i = 0; i < plan.passes.size(); ++i) {
    const auto copy = target.gradient.raw_pass(int64_t(i) / output_passes, int64_t(i) % output_passes);
    stream.push_back({"adam", program_stream::catalogue().submission_key("adam", copy.key), copy.args, {}});
    targets.push_back({{0, {{target.state->bo, target.offset}}},
                       {2, {{source.buffer->bo, source.offset + i * XdnaConv3x3wDwRuntime::kPassBytes}}}});
    owners.push_back(program);
  }
}

struct CanonicalGradient {};
struct FieldGradient {
  std::shared_ptr<const StateFieldValue> source;
  std::optional<state_field_view::View> view;
  FieldGradient(std::shared_ptr<const StateFieldValue> value,std::optional<state_field_view::View> read={})
      :source(std::move(value)),view(std::move(read)) {
    TORCH_CHECK(source && (!view || view->root_values==source->values),"field gradient needs its actual bounded owner");
  }
  int64_t values() const { return view?view->values:source->values; }
};

std::optional<FieldGradient> gradient_field_input(const at::Tensor& tensor) {
  auto source=state_field_owner(tensor);
  if(!source)return std::nullopt;
  if(tensor.is_contiguous() && tensor.storage_offset()==0 && tensor.numel()==source->values)
    return FieldGradient{std::move(source)};
  // Storage coordinates are rank-independent; the actual field owns the
  // bound. Coefficient consumers retain their whole/native-shape contract.
  try {
    const state_field_view::View view{source->values,tensor.storage_offset(),
        tensor.sizes().vec(),tensor.strides().vec()};
    return FieldGradient{std::move(source),view};
  } catch(const std::invalid_argument&) { return std::nullopt; }
    catch(const std::overflow_error&) { return std::nullopt; }
}

struct RowGradient {
  std::shared_ptr<const XdnaConvRows> rows;
  bf16_gradient::ReadSource<row_gradient_layout::Source> source;
  allocation_version::Stamp stamp;
  RowGradient(std::shared_ptr<const XdnaConvRows> owner,bf16_gradient::ReadSource<row_gradient_layout::Source> layout,allocation_version::Stamp version)
      :rows(std::move(owner)),source(std::move(layout)),stamp(std::move(version)) {
    TORCH_CHECK(rows && rows->buffer && rows->npu && rows->base,"row gradient needs its actual completed owner");
  }
};
std::optional<RowGradient> row_gradient_input(const at::Tensor& gradient);
using FinishedGradient=std::variant<CanonicalGradient,FieldGradient,RowGradient>;
FinishedGradient finished_gradient_input(const at::Tensor& gradient) {
  if(auto field=gradient_field_input(gradient))return std::move(*field);
  if(auto rows=row_gradient_input(gradient))return std::move(*rows);
  return CanonicalGradient{};
}
struct NativeCurrentGradient {};
struct NativeProducedGradient { DwInput source; };
using NativeGradient = std::variant<CanonicalGradient, NativeCurrentGradient, NativeProducedGradient, DwInput, FieldGradient, RowGradient>;
struct CanonicalDeviceGradient {
  allocation_version::Stamp stamp;
  bf16_gradient::ReadSource<row_gradient_layout::Source> source;
  std::shared_ptr<const DwBiasDeviceValue> pending_bias;
};

std::optional<CanonicalDeviceGradient> attached_bias_gradient(const at::Tensor& gradient) {
  if (!is_xdna(gradient) || gradient.scalar_type()!=at::kBFloat16 || gradient.dim()!=1 ||
      !gradient.is_contiguous() || gradient.storage_offset() || gradient.is_neg() || gradient.is_conj()) return std::nullopt;
  auto* allocation=allocation_from_tensor(gradient);
  std::shared_ptr<DeferredHostJob> reader;
  {std::lock_guard<std::mutex> lock(allocation->pending_mutex);reader=allocation->pending_host_write;}
  if (!reader) return std::nullopt;
  std::shared_ptr<const DwBiasDeviceValue> value;
  {std::lock_guard<std::mutex> lock(reader->m);value=std::dynamic_pointer_cast<const DwBiasDeviceValue>(reader->value);}
  if (!value) return std::nullopt;
  TORCH_CHECK(value->channels==gradient.size(0) && value->owner==allocation->dw_bias_bo &&
      value->owner->buffer.bo==allocation->bo && allocation_matches(value->stamp,*allocation),
      "attached dW bias gradient view or owner changed");
  constexpr int64_t lanes=dw_stream::BiasSum::channels_per_pass;
  TORCH_CHECK(uint64_t(dw_stream::BiasSum(value->channels).output_bytes())<=value->owner->buffer.bytes,
      "attached dW bias BO is shorter than its padded gradient");
  const window_inputs::RowStorage rows{1,3,9,lanes,lanes,0,0,allocation->bytes};
  return CanonicalDeviceGradient{value->stamp,bf16_gradient::ReadSource<row_gradient_layout::Source>{
      row_gradient_layout::Source{{1,value->channels,1,1},rows}},std::move(value)};
}
using FlatGradient = std::variant<CanonicalGradient, DwInput, FieldGradient, RowGradient, CanonicalDeviceGradient>;

bool attached_bias_ordered(const DwBiasDeviceValue& bias, const DwBatch& host, const DwBatch& state) {
  const auto owns=[&](const DwBatch& batch) {
    return std::any_of(batch.items.begin(),batch.items.end(),[&](const auto& item) {
      return item.job==bias.computation && item.bias_pin==bias.owner;
    });
  };
  std::lock_guard<std::mutex> lock(bias.computation->m);
  return !bias.computation->err && (bias.computation->state==DeferredHostJob::State::Done ||
      (bias.computation->state==DeferredHostJob::State::Running && (owns(host) || owns(state))));
}
bool attached_bias_needs_prefix(const DwBiasDeviceValue& bias, const DwBatch& host, const DwBatch& state) {
  if (!attached_bias_ordered(bias,host,state))
    throw std::runtime_error("attached dW bias producer is not ordered before optimizer gather");
  return !attached_bias_ordered(bias,DwBatch{},DwBatch{});
}
using GradientTransfer = std::variant<std::monostate,std::shared_ptr<const RawDwDeviceValue>,FieldGradient,RowGradient>;
GradientTransfer native_gradient_transfer(const NativeGradient& input) {
  if(const auto* raw=std::get_if<DwInput>(&input)) return raw->value;
  if(const auto* field=std::get_if<FieldGradient>(&input)) return *field;
  if(const auto* rows=std::get_if<RowGradient>(&input)) return *rows;
  return {};
}

bool native_raw_copy_supported(const Param& target, const DwInput& source) {
  return target.s->bytes <= (uint64_t(1) << 28) &&
         source.value->plan->passes.size() <= (uint64_t(1) << 28) / XdnaConv3x3wDwRuntime::kPassBytes;
}

std::optional<DwInput> native_raw_gradient(const Param& target, const at::Tensor& parameter,
    const at::Tensor& gradient, const optimizer_execution::Gradient& declaration, const deferred_batches::Bound& demand) {
  auto source = pending_dw_input(parameter, gradient, declaration, demand);
  if (!source || (source->route != DwInputRoute::Producer && !native_raw_copy_supported(target, *source))) return std::nullopt;
  const auto& projection = source->value->gradient.projection;
  if (!std::holds_alternative<dw_stream::NativeFlat>(projection) &&
      !std::holds_alternative<dw_stream::PhaseFlat>(projection)) return std::nullopt;
  return source;
}

struct FlatParameterValue final : StateFieldValue {
  FlatParameterValue(std::shared_ptr<Conv3x3wPacked> buffer, int64_t base, int64_t count, allocation_version::Stamp version)
      : StateFieldValue(std::move(buffer), base, count, std::move(version), StateField::Parameter, FlatStateOrder{}) {}
};

std::shared_ptr<const FlatParameterValue> flat_parameter_input(const at::Tensor& parameter) {
  return std::dynamic_pointer_cast<const FlatParameterValue>(state_field_input(parameter));
}

struct FlatInput {
  size_t index;
  std::array<const at::Tensor*, 4> tensors;
  FlatGradient gradient;
  std::optional<parameter_layout::Demand> packing;
  StateFieldInputs state_sources;
  // Chains' coefficient objects (BatchNorm parameters) this step writes.
  std::vector<std::pair<std::shared_ptr<CoefficientObjects>, size_t>> fields;
};

struct FlatMember {
  std::array<c10::weak_intrusive_ptr<c10::StorageImpl>, 3> owners{
      c10::weak_intrusive_ptr<c10::StorageImpl>(c10::intrusive_ptr<c10::StorageImpl>()),
      c10::weak_intrusive_ptr<c10::StorageImpl>(c10::intrusive_ptr<c10::StorageImpl>()),
      c10::weak_intrusive_ptr<c10::StorageImpl>(c10::intrusive_ptr<c10::StorageImpl>())};
  std::array<const c10::StorageImpl*, 3> storages{};
  std::array<std::string,3> selection_keys;
  int64_t base = 0, values = 0;
  std::array<std::optional<allocation_version::Stamp>, 3> pmv;  // as Param::pmv
  std::array<std::shared_ptr<PackedParameter>,2> packed;
  std::string resident_four_key;
  std::shared_ptr<Conv3x3wPacked> resident_four_controls;
};
struct FlatArena {
  std::vector<FlatMember> members;
  StateLayout layout;  // the whole buffers
  // The streams, each over its window of S (adam_layout::kFlatMaxChunks).
  std::vector<std::pair<adam_layout::FlatWindow, StateLayout>> windows;
  std::shared_ptr<Conv3x3wPacked> s, p, f, d;
  bool alive() const {
    for (const auto& member : members)
      for (const auto& owner : member.owners)
        if (owner.expired()) return false;
    return true;
  }
};
std::atomic<uint64_t> g_conv4_adam_published_packs{0};
std::atomic<uint64_t> g_conv4_adam_legacy_packs{0};

std::optional<program_stream::Stream> resident_four_stream(const FlatInput& input) {
  if (!input.packing) return std::nullopt;
  const auto& w = *input.tensors[0];
  const auto shape = parameter_pack::original_shape(w.dim(), [&](size_t d) { return w.size(d); });
  if (!shape || !optimizer_execution::resident_four_shape(*shape)) return std::nullopt;
  const auto& [f, d] = *input.packing;
  const auto* forward = f ? std::get_if<parameter_matrix::FourForward>(&f->projection) : nullptr;
  const auto* reverse = d ? std::get_if<parameter_matrix::FourReverse>(&d->projection) : nullptr;
  const auto* stem = f ? std::get_if<parameter_matrix::Stem>(&f->projection) : nullptr;
  // A stem (im2col) k4 forward: the fused kernel writes the Stem layout its
  // 1x1 consumer reads. Forward-only; a Stem reverse demand stays legacy.
  // Any admissible k4 shape publishes; the projection (not the shape) decides.
  if (stem && !d && shape->kernel == 4) {
    if (!optimizer_execution::resident_four_shape(*shape)) return std::nullopt;
    const auto ci = std::to_string(shape->cin), co = std::to_string(shape->cout);
    const auto s = std::to_string(stem->stride), p = std::to_string(stem->padding);
    const auto family = "conv4_adam";
    return program_stream::Stream{family, program_stream::catalogue().submission_key(family,
        "i"+ci+"_o"+co+"_f0_b0_d1_s"+s+"_p"+p),
        "--cin "+ci+" --cout "+co+" --forward-mode 0 --reverse-bias 0 --directions 1 --stem-stride "+s+" --stem-padding "+p, {}};
  }
  if ((!f && !d) || (f && !forward) || (d && (!reverse || d->stride2 != 1 || d->slot != 10)))
    return std::nullopt;
  const auto ci = std::to_string(shape->cin), co = std::to_string(shape->cout);
  const auto j = std::to_string(f ? f->stride2 : 1), b = std::to_string(reverse && reverse->bias);
  const auto mask = std::to_string(unsigned(bool(f)) + 2 * unsigned(bool(d)));
  const auto family = "conv4_adam";
  return program_stream::Stream{family, program_stream::catalogue().submission_key(family,
      "i"+ci+"_o"+co+"_f"+j+"_b"+b+"_d"+mask),
      "--cin "+ci+" --cout "+co+" --forward-mode "+j+" --reverse-bias "+b+" --directions "+mask, {}};
}

void prepare_resident_four_controls(FlatMember& member, const program_stream::Stream& stream,
    const program_selection::Program& selected) {
  if (member.resident_four_controls && member.resident_four_key == stream.key) return;
  const auto* program = selected_chain_program(selected, std::span(&stream, 1));
  const auto key = program_stream::catalogue().compiler_key(stream);
  const auto path = program->directory / (key + ".controls");
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  TORCH_CHECK(in, "missing resident convolution Adam controls: ", path.string());
  const auto extent = in.tellg();
  in.seekg(0);
  uint32_t bytes = 0;
  in.read(reinterpret_cast<char*>(&bytes), sizeof(bytes));
  TORCH_CHECK(in && bytes > 0 && bytes % 64 == 0 && bytes < instruction_binding::kRegion &&
              extent == std::streamoff(sizeof(bytes) + bytes), "invalid resident convolution Adam controls: ", path.string());
  auto control = own_buffer(bytes);
  in.read(static_cast<char*>(control->ptr), bytes);
  TORCH_CHECK(in && shim_bo_sync_to_device(control->bo) == 0, "cannot load resident convolution Adam controls: ", path.string());
  member.resident_four_controls = std::move(control);
  member.resident_four_key = stream.key;
}

std::vector<std::unique_ptr<FlatArena>>& flat_arenas() {
  static auto* arenas = new std::vector<std::unique_ptr<FlatArena>>();  // process lifetime
  return *arenas;
}
void append_state_field_input(const StateFieldValue& source, int64_t destination_first, int64_t destination_values,
    StateField destination_field, const std::shared_ptr<Conv3x3wPacked>& state,
    const std::shared_ptr<const program_selection::Program>& program,
    chain_exec::StreamList& streams, std::vector<chain_exec::Targets>& targets, WeightUpdateOwners& owners) {
  TORCH_CHECK(program && state && source.values == destination_values && destination_first >= 0 &&
              size_t(destination_field) < 3, "state field input geometry changed");
  const auto* dense = std::get_if<state_fields::Dense>(&source.order);
  const int64_t chunks = dense ? dense->state_chunks() : source.values / kChunk + (source.values % kChunk != 0);
  const uint64_t capacity = state->bytes / (kInObj * 2);
  TORCH_CHECK(uint64_t(destination_first) <= capacity && uint64_t(chunks) <= capacity - uint64_t(destination_first),
              "short state field destination");
  // The existing P-field DMA is a bit copy. Shift each physical base to
  // select the real source/destination field, without changing its stride.
  // Validate the accessed field envelope, not the unused trailing G slots.
  for (int64_t first = 0; first < chunks; first += kFlatMaxChunks) {
    const auto count = std::min(kFlatMaxChunks, chunks - first);
    const uint64_t source_offset = ((uint64_t(source.first) + uint64_t(first)) * kInObj + size_t(source.field) * kChunk) * 2;
    const uint64_t destination_offset = ((uint64_t(destination_first) + uint64_t(first)) * kInObj + size_t(destination_field) * kChunk) * 2;
    const uint64_t span = (uint64_t(count - 1) * kInObj + 3 * kChunk) * 2;
    TORCH_CHECK(source_offset <= source.state->bytes && span <= source.state->bytes - source_offset &&
                destination_offset <= state->bytes && span <= state->bytes - destination_offset,
                "state field copy exceeds its physical buffers");
    streams.push_back({"adam", program_stream::catalogue().submission_key("adam", "param_n" + std::to_string(count)),
                       "--parameter-chunks " + std::to_string(count), {}});
    targets.push_back({{0, {{state->bo, destination_offset}}}, {2, {{source.state->bo, source_offset}}}});
    owners.push_back(program);
  }
}

void append_gradient_field_input(const StateFieldValue& source,const at::Tensor& gradient,
    int64_t destination_first,int64_t destination_values,const std::shared_ptr<Conv3x3wPacked>& state,
    const std::shared_ptr<const program_selection::Program>& program,
    chain_exec::StreamList& streams,std::vector<chain_exec::Targets>& targets,WeightUpdateOwners& owners,
    std::vector<std::shared_ptr<Conv3x3wPacked>>& buffers) {
  TORCH_CHECK(program && state && destination_first>=0 && source.values==destination_values,
              "gradient field destination changed");
  auto* allocation=xdna_allocation_of(gradient.storage().unsafeGetStorageImpl());
  TORCH_CHECK(allocation && allocation_matches(source.stamp,*allocation),"gradient field changed before binding");
  const uint64_t chunks=uint64_t((source.values-1)/kChunk+1),capacity=state->bytes/(kInObj*2);
  TORCH_CHECK(uint64_t(destination_first)<=capacity && chunks<=capacity-uint64_t(destination_first),
              "short gradient field destination");
  // Source and destination use the same explicit state order. The typed
  // admission owns that proof. Each bounded window touches G only, even when
  // its P/M/V source shares the destination S buffer.
  for(int64_t ordinal=0;ordinal<source.values;ordinal+=int64_t(1)<<16) {
    const parameter_pack::GradientField layout{std::min<int64_t>(int64_t(1)<<16,source.values-ordinal)};
    layout.validate();
    const auto field=layout.field();
    auto headers=own_buffer(field.headers_bytes()),staging=own_buffer(layout.staging_bytes()),scratch=own_buffer(field.scratch_bytes);
    for(int64_t block=0;block<(field.blocks()+31)/32*32;++block)
      field.write_control(static_cast<uint8_t*>(headers->ptr)+size_t(block)*field.control_bytes,block);
    TORCH_CHECK(shim_bo_sync_to_device(headers->bo)==0,"failed to sync gradient field controls: ",shim_last_error());
    const uint64_t source_base=(uint64_t(source.first+ordinal/kChunk)*kInObj+size_t(source.field)*kChunk)*2;
    const uint64_t destination_base=uint64_t(destination_first+ordinal/kChunk)*kInObj*2;
    for(int64_t first=0;first<field.blocks();first+=32) {
      const auto count=std::min<int64_t>(32,field.blocks()-first);
      const auto view=field.source_view(first,count);
      TORCH_CHECK(source_base<=source.state->bytes && view.offset<=source.state->bytes-source_base &&
                  view.bytes<=source.state->bytes-source_base-view.offset,"short gradient field source");
      // The field stream's input and output offsets are relative to this
      // window. Its source and destination BO bindings select the real chunk.
      const parameter_pack::GradientField local{std::min<int64_t>(count*128,layout.values-first*128)};
      streams.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",local.key(0,count)),
                         local.args(0,count),{}});
      targets.push_back({{0,{{source.state->bo,source_base+view.offset}}},
                         {1,{{headers->bo,uint64_t(first)*field.control_bytes}}},
                         {2,{{staging->bo,0},{state->bo,destination_base+layout.destination_offset(first)}}},{3,{{scratch->bo,0}}}});
      owners.push_back(program);
    }
    buffers.push_back(headers);buffers.push_back(staging);buffers.push_back(scratch);
  }
  buffers.push_back(source.state);buffers.push_back(state);
}

template<class Source>
void append_gradient_gather_input(const Source& source,Conv3x3wPacked& input,size_t source_base,
    const allocation_version::Stamp& stamp,const at::Tensor& gradient,state_fields::Order order,
    int64_t destination_first,int64_t destination_values,const std::shared_ptr<Conv3x3wPacked>& state,
    const std::shared_ptr<const program_selection::Program>& program,
    chain_exec::StreamList& streams,std::vector<chain_exec::Targets>& targets,WeightUpdateOwners& owners,
    std::vector<std::shared_ptr<Conv3x3wPacked>>& buffers,
    std::optional<StateField> destination_field={}) {
  TORCH_CHECK(program && state && input.bo && destination_first>=0 && source.values==destination_values &&
              source_base<=input.bytes && source.bytes()<=input.bytes-source_base,"gradient gather destination changed");
  auto* allocation=xdna_allocation_of(gradient.storage().unsafeGetStorageImpl());
  TORCH_CHECK(allocation && allocation_matches(stamp,*allocation),"gradient source changed before binding");
  const uint64_t chunks=uint64_t((destination_values-1)/kChunk+1),capacity=state->bytes/(kInObj*2);
  TORCH_CHECK(uint64_t(destination_first)<=capacity && chunks<=capacity-uint64_t(destination_first),
              "short gradient gather destination");
  const uint64_t base=uint64_t(destination_first)*kInObj*2;
  const field_gradient_layout::Source* whole_field = nullptr;
  if constexpr (std::is_same_v<Source,field_gradient_layout::Source>) whole_field=&source;
  if constexpr (std::is_same_v<Source,bf16_gradient::ReadSource<field_gradient_layout::Source>>)
    if (!source.view) whole_field=&source.root;
  if (whole_field) {
    // Equal-order complete P/M/V fields differ only in the base of each
    // chunk. One affine template replays over the chunks without staging.
    constexpr int64_t state_stride=kInObj*2,field_bytes=kChunk*2;
    if (destination_field && destination_values%kChunk==0 &&
        !std::holds_alternative<state_fields::Dense>(order) && state_fields::same_order(whole_field->order,order) &&
        whole_field->bytes()<state_rows::kRegion) {
      const size_t src_field=(2+size_t(whole_field->field))*field_bytes;
      const size_t dst_field=(2+size_t(*destination_field))*field_bytes;
      const size_t extent=size_t(chunks-1)*state_stride+field_bytes;
      const auto src_addr=shim_bo_address(input.bo)+source_base+src_field;
      const auto dst_addr=shim_bo_address(state->bo)+base+dst_field;
      if (src_addr+extent<=dst_addr || dst_addr+extent<=src_addr) {
        row_copy::Plan copy{extent,extent,{}};
        copy.add(0,0,field_bytes,chunks,state_stride,state_stride);
        const auto& catalogue=program_stream::catalogue();
        streams.push_back({"parameter_pack",catalogue.submission_key("parameter_pack",copy.copy_key()),copy.copy_args()});
        targets.push_back({{0,{{input.bo,source_base+src_field}}},{2,{{state->bo,base+dst_field}}}});
        owners.push_back(program);
        buffers.push_back(state);
        return;
      }
    }
  }
  auto staging=own_buffer(32*state_rows::kValues*4),scratch=own_buffer(33*state_rows::kInputWords*2);
  const size_t tiles=(size_t(destination_values)+state_rows::kValues-1)/state_rows::kValues;
  for(size_t first=0;first<tiles;first+=32) {
    const bf16_gradient::Window<Source> window{source,order,first,std::min<size_t>(32,tiles-first),destination_field};
    const auto destination=window.target_view();
    TORCH_CHECK(base<=state->bytes && destination.offset<=state->bytes-base &&
                destination.bytes<=state->bytes-base-destination.offset,"gradient gather exceeds state destination");
    auto headers=own_buffer(window.controls.size()*2);
    std::memcpy(headers->ptr,window.controls.data(),window.controls.size()*2);
    TORCH_CHECK(shim_bo_sync_to_device(headers->bo)==0,"failed to sync gradient gather controls: ",shim_last_error());
    for(const auto& phase:window.phases()) {
      const auto view=window.source_view(phase);
      TORCH_CHECK(view.offset<=input.bytes-source_base && view.bytes<=input.bytes-source_base-view.offset,
                  "gradient gather exceeds its physical source");
      const auto selected=window.stream(phase);
      streams.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",selected.first),
                         selected.second,{}});
      targets.push_back({{0,{{input.bo,source_base+view.offset}}},{1,{{headers->bo,0}}},
                         {2,{{staging->bo,0},{state->bo,base+destination.offset}}},{3,{{scratch->bo,0}}}});
      owners.push_back(program);
    }
    buffers.push_back(std::move(headers));
  }
  // The gradient variant retains its actual source owner through wait.
  buffers.push_back(std::move(staging));buffers.push_back(std::move(scratch));buffers.push_back(state);
}

void append_gradient_row_input(const RowGradient& source,const at::Tensor& gradient,state_fields::Order order,
    int64_t destination_first,int64_t destination_values,const std::shared_ptr<Conv3x3wPacked>& state,
    const std::shared_ptr<const program_selection::Program>& program,
    chain_exec::StreamList& streams,std::vector<chain_exec::Targets>& targets,WeightUpdateOwners& owners,
    std::vector<std::shared_ptr<Conv3x3wPacked>>& buffers) {
  append_gradient_gather_input(source.source,*source.rows->npu,0,source.stamp,gradient,order,destination_first,
                              destination_values,state,program,streams,targets,owners,buffers);
}

void append_optimizer_field_gradient(const FieldGradient& input,const at::Tensor& gradient,state_fields::Order order,
    int64_t destination_first,int64_t destination_values,const std::shared_ptr<Conv3x3wPacked>& state,
    const std::shared_ptr<const program_selection::Program>& program,
    chain_exec::StreamList& streams,std::vector<chain_exec::Targets>& targets,WeightUpdateOwners& owners,
    std::vector<std::shared_ptr<Conv3x3wPacked>>& buffers) {
  const auto& source=*input.source;
  TORCH_CHECK(!std::holds_alternative<DenseStateOrder>(source.order) && !std::holds_alternative<DenseStateOrder>(order),
      "legacy optimizer does not bind a Dense gradient field");
  const bool same=!input.view && state_fields::same_order(source.order,order);
  if(same) {
    append_gradient_field_input(source,gradient,destination_first,destination_values,state,program,streams,targets,owners,buffers);
    return;
  }
  const bf16_gradient::ReadSource<field_gradient_layout::Source> layout{
      {source.values,source.field,source.order},input.view};
  const auto base=size_t(adam_layout::layout_product(source.first,kInObj*2));
  append_gradient_gather_input(layout,*source.state,base,source.stamp,gradient,order,destination_first,
                              destination_values,state,program,streams,targets,owners,buffers);
}

struct StateInputCapture {
  const at::Tensor* tensor;
  std::shared_ptr<const StateFieldValue> source;
  StateFieldOrder order;
  std::shared_ptr<const StateFieldValue>* result;
};
// Capture every read before writing ANY destination. A direct role swap in
// one S buffer, or a cycle across contexts, must never observe an earlier copy.
void capture_state_inputs(const std::vector<StateInputCapture>& inputs,
    const std::shared_ptr<const program_selection::Program>& program) {
  if(inputs.empty()) return;
  TORCH_CHECK(program,"state inputs have no declared conversion program");
  chain_exec::StreamList streams;
  std::vector<chain_exec::Targets> targets;
  WeightUpdateOwners owners;
  std::vector<std::shared_ptr<Conv3x3wPacked>> buffers,captured;
  for(const auto& input:inputs) {
    TORCH_CHECK(writable_state_field_input(*input.tensor)==input.source,"state input reader changed before capture");
    const auto& source=*input.source;
    const state_field_view::View selection{source.values,input.tensor->storage_offset(),input.tensor->sizes().vec(),input.tensor->strides().vec()};
    selection.check_one_to_one();
    TORCH_CHECK(!std::holds_alternative<state_fields::Dense>(source.order) && !std::holds_alternative<state_fields::Dense>(input.order),
        "legacy optimizer does not capture Dense fields");
    const int64_t chunks=(selection.values-1)/kChunk+1;
    auto destination=own_buffer(size_t(chunks)*kInObj*2);
    const bf16_gradient::ReadSource<field_gradient_layout::Source> layout{
        {source.values,source.field,source.order},selection.identity()?std::nullopt:std::optional<state_field_view::View>{selection}};
    const auto base=size_t(adam_layout::layout_product(source.first,kInObj*2));
    append_gradient_gather_input(layout,*source.state,base,source.stamp,*input.tensor,input.order,0,selection.values,
                                destination,program,streams,targets,owners,buffers,StateField::Parameter);
    buffers.push_back(source.state);
    captured.push_back(std::move(destination));
  }
  submit_weight_update(streams,targets,owners,captured.front()->bo,"npu_adam.state_inputs");
  for(size_t i=0;i<inputs.size();++i) {
    const auto& input=inputs[i];
    TORCH_CHECK(writable_state_field_input(*input.tensor)==input.source,"state input reader changed during capture");
    // Publication here is private and follows the real completion fence. The
    // original tensor/reader remains unchanged until its optimizer event.
    *input.result=std::make_shared<const StateFieldValue>(captured[i],0,input.tensor->numel(),input.source->stamp,
                                                        StateField::Parameter,input.order);
  }
}

std::shared_ptr<const StateFieldValue> overlay_state_root(const at::Tensor& tensor,const StateFieldValue& old,
    const StateFieldValue& updated,const std::shared_ptr<const program_selection::Program>& program,
    const std::shared_ptr<const program_selection::Program>& copy_program) {
  const state_field_view::View selection{old.values,tensor.storage_offset(),tensor.sizes().vec(),tensor.strides().vec()};
  const field_gradient_layout::OverlaySource layout{{old.values,old.field,old.order},
      {updated.values,updated.field,updated.order},selection};
  auto merged=own_buffer(layout.bytes());
  auto output=own_buffer(layout.root.bytes());
  chain_exec::StreamList streams;
  std::vector<chain_exec::Targets> targets;
  WeightUpdateOwners owners;
  std::vector<std::shared_ptr<Conv3x3wPacked>> buffers{old.state,updated.state,merged,output};
  const auto root_chunks=(old.values-1)/kChunk+1;
  append_state_field_input(old,0,old.values,old.field,merged,copy_program,streams,targets,owners);
  append_state_field_input(updated,root_chunks,updated.values,updated.field,merged,copy_program,streams,targets,owners);
  append_gradient_gather_input(layout,*merged,0,old.stamp,tensor,old.order,0,old.values,output,
                              program,streams,targets,owners,buffers,updated.field);
  submit_weight_update(streams,targets,owners,output->bo,"npu_adam.root_overlay");
  TORCH_CHECK(allocation_matches(old.stamp,*allocation_from_tensor(tensor)),"state root changed during overlay");
  return std::make_shared<const StateFieldValue>(output,0,old.values,old.stamp,updated.field,old.order);
}

template<class F>
void for_each_flat_value(int64_t first,int64_t values,F f);

allocation_version::Stamp finish_state_root(const at::Tensor& tensor,const StateFieldValue& output) {
  // N is the explicit stamped root bound, not storage capacity or slice strides.
  auto root=tensor.as_strided({output.values},{1},0);
  auto* dst=static_cast<uint16_t*>(cpu_alias_unchecked(root).data_ptr());
  release_pending_host_write(allocation_from_tensor(root));
  auto reader=std::make_shared<DeferredHostJob>([s=output.state,first=output.first,values=output.values,field=output.field,order=output.order,dst,owner=root.storage().unsafeGetStorageImpl()] {
    if(lazy_debug()) std::fprintf(stderr,"lazy adam fill site=finish_state_root owner=%p field=%zu trigger=%s #%lu\n",(void*)owner,size_t(field),adam_fill_trigger,(unsigned long)adam_fill_trigger_seq);
    ScopedMappedCpu fill("npu_adam.host_fill");
    TORCH_CHECK(shim_bo_sync_from_device(s->bo)==0,"failed to read overlaid state root: ",shim_last_error());
    const auto* data=static_cast<const uint16_t*>(s->ptr);
    const auto copy=[&](int64_t base,int64_t lane,int64_t logical) {dst[logical]=data[first*kInObj+base+(2+size_t(field))*kChunk+lane];};
    if(const auto* native=std::get_if<NativeStateOrder>(&order))for_each_value(native->cin,native->cout,copy);
    else if(const auto* dense=std::get_if<DenseStateOrder>(&order))state_fields::for_each_dense_value(*dense,0,copy);
    else for_each_flat_value(0,values,copy);
    g_npu_adam_host_fills.fetch_add(1,std::memory_order_relaxed);
  },deferred_jobs::Known{});
  set_pending_host_write(root,reader);
  const auto stamp=allocation_stamp(*allocation_from_tensor(root));
  std::shared_ptr<const StateFieldValue> value;
  if(output.field==StateField::Parameter && std::holds_alternative<FlatStateOrder>(output.order))
    value=std::make_shared<const FlatParameterValue>(output.state,output.first,output.values,stamp);
  else {
    auto root_value=std::make_shared<StateFieldValue>(output.state,output.first,output.values,stamp,output.field,output.order);
    root_value->dense_packs=output.dense_packs;
    value=std::move(root_value);
  }
  std::lock_guard<std::mutex> lock(reader->m);
  if(reader->state==DeferredHostJob::State::Pending)reader->value=std::move(value);
  return stamp;
}

// Publish only after the caller's device update fence. No host fill runs
// until a consumer asks for the logical tensor; current Dense consumers
// borrow the stamped state. Distinct mutable tensors are mandatory.
inline void finish_dense_state(const std::array<const at::Tensor*,3>& tensors,
                               const DenseStateOrder& order, const std::shared_ptr<Conv3x3wPacked>& state,
                               int64_t first, StateFieldValue::DensePacks packs) {
  const auto values=adam_layout::layout_product(order.k,order.o);
  std::array<const c10::StorageImpl*,3> storage{};
  for(size_t role=0;role<tensors.size();++role) {
    const auto& t=*tensors[role];
    TORCH_CHECK(t.dim()==2 && t.size(0)==order.o && t.size(1)==order.k && t.scalar_type()==at::kBFloat16 &&
        t.is_contiguous() && !t.storage_offset() && !t.is_neg() && !t.is_conj() &&
        allocation_from_tensor(t),"Dense Adam completion does not match its whole logical P/M/V views");
    storage[role]=t.storage().unsafeGetStorageImpl();
    for(size_t prior=0;prior<role;++prior)
      TORCH_CHECK(storage[prior]!=storage[role],"Dense Adam cannot publish aliased mutable roles");
  }
  std::array<std::optional<StateFieldValue>,3> publications;
  for(size_t role=0;role<tensors.size();++role)
    publications[role].emplace(state,first,values,allocation_stamp(*allocation_from_tensor(*tensors[role])),StateField(role),order);
  {
    auto* parameter=allocation_from_tensor(*tensors[0]);
    std::lock_guard<std::mutex> lock(parameter->packed_mutex);
    if(!parameter->dense_first_stamp) parameter->dense_first_stamp=publications[0]->stamp;
    parameter->dense_p.reset();
    parameter->dense_cold_f.reset();
    parameter->dense_cold_d.reset();
  }
  publications[0]->dense_packs=std::move(packs);
  for(size_t role=0;role<tensors.size();++role) finish_state_root(*tensors[role],*publications[role]);
}

PackedParameter* matching_parameter_pack(const at::Tensor& weight,bool dx,int64_t slot,int64_t stride2,size_t bytes,
                             const parameter_matrix::Projection& projection) {
  if(g_npu_mode.load(std::memory_order_relaxed)<2 || !is_xdna(weight) || weight.dim()!=4 ||
     weight.scalar_type()!=at::kBFloat16 || !weight.is_contiguous() || weight.storage_offset()!=0) return nullptr;
  auto* storage=weight.storage().unsafeGetStorageImpl();
  auto* allocation=xdna_allocation_of(storage);
  if(!allocation) return nullptr;
  const auto matches=[&](const std::shared_ptr<PackedParameter>& packed) {
    if(!packed || !packed->ready) return false;
    const auto& layout=packed->layout;
    return parameter_matrix::same(layout.projection,projection) &&
           weight.size(0)==layout.shape.cout && weight.size(1)==layout.shape.cin &&
           weight.size(2)==layout.shape.kernel && weight.size(3)==layout.shape.kernel && layout.stride2==stride2 &&
           (!dx || stride2 || layout.slot==slot) && bytes<=size_t(layout.objects*kObj);
  };
  if(auto* state=find_param(weight);state && packed_current(*state,weight) && matches(state->packed[size_t(dx)]))
    return state->packed[size_t(dx)].get();
  for(const auto& arena:flat_arenas()) {
    if(!arena->alive()) continue;
    for(const auto& member:arena->members) {
      const auto& packed=member.packed[size_t(dx)];
      if(member.storages[0]==storage && allocation_matches(member.pmv[0],*allocation) && matches(packed)) return packed.get();
    }
  }
  if(const auto root=whole_state_field_input(weight))
    for(const auto& packed:root->parameter_packs)
      if(matches(packed) && packed->layout.slot==slot &&
          packed->layout.transpose==parameter_matrix::transposed(projection,dx))return packed.get();
  if(allocation_matches(allocation->canonical_pack_stamp,*allocation))
    for(const auto& packed:allocation->canonical_packs)
      if(matches(packed) && packed->layout.slot==slot &&
          packed->layout.transpose==parameter_matrix::transposed(projection,dx))return packed.get();
  return nullptr;
}
bool mapped_parameter_current(const at::Tensor& weight,bool dx,int64_t slot,int64_t stride2,size_t bytes,
                         const parameter_matrix::Projection& projection) {
  return matching_parameter_pack(weight,dx,slot,stride2,bytes,projection)!=nullptr;
}
std::shared_ptr<Conv3x3wPacked> mapped_parameter_b(const at::Tensor& weight,bool dx,int64_t ob,size_t bytes,
                                           int64_t slot,int64_t stride2,int phase,const parameter_matrix::Projection& projection) {
  auto* packed=matching_parameter_pack(weight,dx,slot,stride2,bytes,projection);
  if(!packed || ob<0 || ob>=packed->layout.blocks || phase<0 || phase>=packed->layout.phase_views()) return nullptr;
  const size_t block=size_t(packed->layout.objects*kObj);
  const size_t offset=packed->layout.phase_offset(phase,stride2_tap_counts());
  if(offset>block || bytes>block-offset) return nullptr;
  const int parts=packed->layout.phase_views();
  if(packed->views.empty())
    for(int64_t b=0;b<packed->layout.blocks;++b)
      for(int ph=0;ph<parts;++ph) {
        const size_t at=packed->layout.phase_offset(ph,stride2_tap_counts());
        packed->views.push_back(packed_buffer::device_view(packed->result,
            packed->layout.packed_offset+size_t(b)*block+at,block-at));
      }
  return packed->views[size_t(ob*parts+phase)];
}
void prepare_parameter_pack(std::shared_ptr<PackedParameter>& previous,parameter_pack::Shape shape,bool transpose,int64_t slot,int64_t stride2,
                            parameter_matrix::Projection projection=parameter_matrix::Original{},
                            parameter_matrix::StateOrder order=parameter_matrix::StateOrder::Flat) {
  if(previous && parameter_matrix::same(previous->layout.projection,projection) &&
     previous->layout.shape.cin==shape.cin && previous->layout.shape.cout==shape.cout &&
     previous->layout.shape.kernel==shape.kernel && previous->layout.slot==slot && previous->layout.stride2==stride2 &&
     previous->layout.state_order==order) {
    previous->ready=false;
    return;
  }
  const bool axis_transpose=parameter_matrix::transposed(projection,transpose);
  const auto layout=parameter_pack::layout(shape,axis_transpose,slot,stride2,stride2_tap_counts(),std::move(projection),order);
  auto result=std::make_shared<PackedParameter>();
  result->layout=layout;
  result->headers=own_buffer(layout.headers_bytes);
  result->result=own_buffer(layout.result_bytes);
  result->scratch=own_buffer(parameter_pack::Layout::scratch_bytes);
  auto* data=static_cast<uint8_t*>(result->headers->ptr);
  for(int64_t i=0;i<(layout.tiles+31)/32*32;++i)
    layout.write_control(data+size_t(i)*layout.control_bytes(),i);
  TORCH_CHECK(shim_bo_sync_to_device(result->headers->bo)==0,"failed to sync flat packing metadata: ",shim_last_error());
  previous=std::move(result);
}
void append_parameter_pack(const std::shared_ptr<Conv3x3wPacked>& state,size_t base,const PackedParameter& packed,
                      const std::shared_ptr<const program_selection::Program>& program,
                      chain_exec::StreamList& streams,std::vector<chain_exec::Targets>& targets,WeightUpdateOwners& owners) {
  const auto& layout=packed.layout;
  for(int64_t first=0;first<layout.tiles;first+=32) {
    const int64_t count=std::min<int64_t>(32,layout.tiles-first);
    const auto source=layout.source_view(first,count);
    TORCH_CHECK(state && base<=state->bytes && source.offset<=state->bytes-base &&
                source.bytes<=state->bytes-base-source.offset,"parameter source view exceeds its state");
    const auto key=layout.key(first,count);
    streams.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",key),
                       layout.args(first,count),{}});
    targets.push_back({{0,{{state->bo,uint64_t(base+source.offset)}}},
                       {1,{{packed.headers->bo,uint64_t(first*layout.control_bytes())}}},
                       {2,{{packed.result->bo,0}}},{3,{{packed.scratch->bo,0}}}});
    owners.push_back(program);
  }
}
void prepare_canonical_parameter_field(const at::Tensor& weight,const parameter_pack::Shape& shape,
    bool dx,int64_t slot,int64_t stride,const parameter_matrix::Projection& projection,
    const std::shared_ptr<const program_selection::Program>& program) {
  TORCH_CHECK(program && is_xdna(weight) && weight.scalar_type()==at::kBFloat16 && weight.is_contiguous() &&
      !weight.storage_offset() && !weight.is_neg() && !weight.is_conj() && !virtual_value_of(weight),
      "canonical parameter pack: expected a whole ordinary BF16 XDNA weight");
  auto* allocation=allocation_from_tensor(weight);
  const size_t bytes=(size_t(weight.numel())+1)/2*4;
  TORCH_CHECK(bytes < instruction_binding::kRegion && allocation && allocation->bo && allocation->bytes>=bytes &&
      weight.storage().nbytes()==size_t(weight.numel())*2 && !allocation->pending_value.load() &&
      !has_unresolved_host_value(*allocation),"canonical parameter pack: source does not own a complete ready BO");
  ensure_device_current(weight);
  const auto stamp=allocation_stamp(*allocation);
  if(!allocation_matches(allocation->canonical_pack_stamp,*allocation)) {
    allocation->canonical_packs.clear();
    allocation->canonical_pack_stamp=stamp;
  }
  std::shared_ptr<PackedParameter> packed;
  prepare_parameter_pack(packed,shape,dx,slot,stride,projection);
  const auto& layout=packed->layout;
  chain_exec::StreamList streams;
  std::vector<chain_exec::Targets> targets;
  WeightUpdateOwners owners;
  for(int64_t first=0;first<layout.tiles;first+=32) {
    const auto count=std::min<int64_t>(32,layout.tiles-first);
    streams.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",layout.key(first,count)+"_canonical"),
                       layout.args(first,count)+" --canonical-input 1",{}});
    targets.push_back({{0,{{allocation->bo,0}}},
                       {1,{{packed->headers->bo,uint64_t(first*layout.control_bytes())}}},
                       {2,{{packed->result->bo,0}}},{3,{{packed->scratch->bo,0}}}});
    owners.push_back(program);
  }
  submit_weight_update(streams,targets,owners,packed->result->bo,"npu_parameter.canonical_pack");
  TORCH_CHECK(allocation_matches(stamp,*allocation),"canonical parameter pack: weight changed while packing");
  packed->headers.reset();packed->scratch.reset();
  packed->ready=true;
  allocation->canonical_packs.push_back(std::move(packed));
}

// A selected consumer declares this optional prefix before whole-step image
// choice. Only real completed roots enter here, after their writer event.
// Publish cache readiness only after the common submission's completion fence.
void prepare_completed_parameter_field(const at::Tensor& weight,const parameter_layout::Packing& demand,
    const std::shared_ptr<const program_selection::Program>& program) {
  const auto source=whole_state_field_input(weight);
  const auto shape=parameter_pack::original_shape(weight.dim(),[&](size_t d){return weight.size(d);});
  TORCH_CHECK(shape && program,"parameter pack: unsupported shape or missing declared program");
  const bool dx=std::holds_alternative<parameter_layout::Dx>(demand);
  const auto slot=dx ? std::get<parameter_layout::Dx>(demand).slot : 10;
  const auto stride=std::visit([](const auto& value){return value.stride2;},demand);
  const auto projection=std::visit([](const auto& value){return value.projection;},demand);
  if(!source) {
    prepare_canonical_parameter_field(weight,*shape,dx,slot,stride,projection,program);
    return;
  }
  const auto transpose=parameter_matrix::transposed(projection,dx);
  for(const auto& packed:source->parameter_packs) {
    const auto& layout=packed->layout;
    if(packed->ready && layout.shape.cin==shape->cin && layout.shape.cout==shape->cout &&
        layout.shape.kernel==shape->kernel && layout.transpose==transpose && layout.slot==slot &&
        layout.stride2==stride && parameter_matrix::same(layout.projection,projection))return;
  }
  std::shared_ptr<PackedParameter> packed;
  prepare_parameter_pack(packed,*shape,dx,slot,stride,projection);
  chain_exec::StreamList streams;
  std::vector<chain_exec::Targets> targets;
  WeightUpdateOwners owners;
  std::vector<std::shared_ptr<Conv3x3wPacked>> buffers{source->state};
  auto state=source->flat_parameter_state;
  size_t base=0;
  const bool direct=source->field==StateField::Parameter && std::holds_alternative<FlatStateOrder>(source->order);
  if(direct) {
    state=source->state;
    base=size_t(adam_layout::layout_product(source->first,kInObj*2));
  } else if(!state) {
    const field_gradient_layout::Source layout{source->values,source->field,source->order};
    state=own_buffer(layout.bytes());
    const auto first=size_t(adam_layout::layout_product(source->first,kInObj*2));
    append_gradient_gather_input(layout,*source->state,first,source->stamp,weight,FlatStateOrder{},0,source->values,
                                state,program,streams,targets,owners,buffers,StateField::Parameter);
  }
  append_parameter_pack(state,base,*packed,program,streams,targets,owners);
  // Every stream is the already-declared parameter_pack engine. No private
  // compiler choice or independent scheduler is introduced by this prefix.
  submit_weight_update(streams,targets,owners,packed->result->bo,"npu_parameter.field_pack");
  TORCH_CHECK(state_field_owner(weight)==source && allocation_matches(source->stamp,*allocation_from_tensor(weight)),
              "completed parameter field changed during packing");
  if(!direct)source->flat_parameter_state=std::move(state);
  packed->ready=true;
  source->parameter_packs.push_back(std::move(packed));
}

// A coefficient field's streams (parameter_pack Field, 32 blocks each): the
// member's updated P (at `base` in S) into every target object of the chains'
// coef objects, after the Adam windows of the same submission.
void append_coefficient_field(const std::shared_ptr<Conv3x3wPacked>& state, size_t base,
                              const CoefficientObjects& objects, size_t index,
                              const std::shared_ptr<const program_selection::Program>& program,
                              chain_exec::StreamList& streams, std::vector<chain_exec::Targets>& targets,
                              WeightUpdateOwners& owners) {
  const auto& field = objects.fields.at(index);
  const auto& layout = field.layout;
  for (int64_t first = 0; first < layout.blocks(); first += 32) {
    const int64_t count = std::min<int64_t>(32, layout.blocks() - first);
    const auto source = layout.source_view(first, count);
    TORCH_CHECK(state && base <= state->bytes && source.offset <= state->bytes - base &&
                    source.bytes <= state->bytes - base - source.offset,
                "coefficient field source view exceeds its state");
    streams.push_back({"parameter_pack",
                       program_stream::catalogue().submission_key("parameter_pack", layout.key(first, count)),
                       layout.args(first, count), {}});
    targets.push_back({{0, {{state->bo, uint64_t(base + source.offset)}}},
                       {1, {{field.headers->bo, uint64_t(first) * parameter_pack::Field::control_bytes}}},
                       {2, {{objects.buffer->bo, 0}}}, {3, {{objects.scratch->bo, 0}}}});
    owners.push_back(program);
    g_coefficient_field_streams.fetch_add(1, std::memory_order_relaxed);
  }
}
// The arena of exactly these (parameter, first, second moment) tensors, in
// order; a new member set makes a new arena (its first step packs from the host).
FlatArena& flat_arena(const std::vector<std::array<const at::Tensor*, 3>>& tensors) {
  auto& arenas = flat_arenas();
  std::erase_if(arenas, [](const auto& arena) { return !arena->alive(); });
  for (auto& arena : arenas) {
    if (arena->members.size() != tensors.size()) continue;
    bool same = true;
    for (size_t i = 0; same && i < tensors.size(); ++i)
      for (size_t r = 0; same && r < 3; ++r)
        same = arena->members[i].storages[r] == tensors[i][r]->storage().unsafeGetStorageImpl() &&
               arena->members[i].values == tensors[i][0]->numel() &&
               arena->members[i].selection_keys[r]==state_selection_key(*tensors[i][r]);
    if (same) return *arena;
  }
  auto arena = std::make_unique<FlatArena>();
  int64_t chunks = 0;
  for (const auto& member : tensors) {
    FlatMember m;
    for (size_t r = 0; r < 3; ++r) {
      m.owners[r] = member[r]->storage().getWeakStorageImpl();
      m.storages[r] = member[r]->storage().unsafeGetStorageImpl();
      m.selection_keys[r]=state_selection_key(*member[r]);
    }
    m.base = chunks;
    m.values = member[0]->numel();
    chunks += (m.values + kChunk - 1) / kChunk;
    arena->members.push_back(std::move(m));
  }
  arena->layout = adam_layout::flat_layout(adam_layout::flat_chunks(chunks * kChunk));
  for (const auto& window : adam_layout::flat_windows(arena->layout.chunks))
    arena->windows.push_back({window, adam_layout::flat_layout(window.chunks)});
  arena->s = own_buffer(arena->layout.state_bytes);
  arena->p = own_buffer(arena->layout.parameter_bytes);
  arena->f = own_buffer(arena->layout.forward_bytes);
  arena->d = own_buffer(arena->layout.dx_bytes);
  arenas.push_back(std::move(arena));
  g_npu_adam_flat_arena_allocations.fetch_add(1, std::memory_order_relaxed);
  return *arenas.back();
}
// A member's values: (state offset in uint16 units of lane 0's chunk, lane, value).
template <class F>
void for_each_flat_value(int64_t first,int64_t values,F f) {
#pragma omp parallel for schedule(static)
  for (int64_t w = 0; w < values; ++w) f((first + w / kChunk) * kInObj, w % kChunk, w);
}
template <class F>
void for_each_flat_value(const FlatMember& member,F f) {
  for_each_flat_value(member.base,member.values,std::move(f));
}
// Before the joined run: G from the gradients (bf16, exact in fp32), P, M, V
// from the host unless S still holds their values, the scalars, flushed.
void flat_prepare(FlatArena& arena, const std::vector<FlatInput>& inputs, double lr, double b1,
                  double b2, double wd, double eps, double t, bool adamw) {
  ScopedMappedCpu phase("npu_adam.flat_prepare");
  auto* st = static_cast<uint16_t*>(arena.s->ptr);
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto& member = arena.members[i];
    const auto& [param, grad, m, v] = inputs[i].tensors;
    const uint16_t* gp = nullptr;
    if (std::holds_alternative<CanonicalGradient>(inputs[i].gradient)) {
      ensure_host_current(*grad);
      gp = static_cast<const uint16_t*>(cpu_alias(*grad).data_ptr());
    }
    std::array<const uint16_t*, 3> hp{};
    const std::array<const at::Tensor*, 3> pmv{param, m, v};
    for (size_t r = 0; r < 3; ++r) {
      auto* a = allocation_from_tensor(*pmv[r]);
      if (allocation_matches(member.pmv[r], *a)) {
        release_pending_host_write(a);
      } else if (inputs[i].state_sources[r]) {
        TORCH_CHECK(allocation_matches(inputs[i].state_sources[r]->stamp, *a), "flat state field input changed before preparation");
        release_pending_host_write(a);
      } else {
        ensure_host_current(*pmv[r]);
        hp[r] = static_cast<const uint16_t*>(cpu_alias(*pmv[r]).data_ptr());
      }
    }
    for_each_flat_value(member, [&](int64_t base, int64_t j, int64_t w) {
      if (gp) {
        st[base + 2 * j] = 0;  // BF16 host gradient represented exactly as FP32.
        st[base + 2 * j + 1] = gp[w];
      }
      for (size_t r = 0; r < 3; ++r)
        if (hp[r]) st[base + (2 + int64_t(r)) * kChunk + j] = hp[r][w];
    });
  }
  const float prm[8] = {float(-lr / (1 - std::pow(b1, t))), float(1 / std::sqrt(1 - std::pow(b2, t))), float(eps),
                        float(1 - b1), float(b2), float(1 - b2), float(adamw ? 0.0 : wd), float(adamw ? 1 - lr * wd : 1.0)};
  for (int64_t r = 0; r < kRows; ++r) std::memcpy(static_cast<uint16_t*>(arena.p->ptr) + r * kInObj, prm, sizeof prm);
  // A bound producer may run while a host-only gradient is resolved. G and
  // P/M/V occupy separate cache lines, and own_buffer flushed initial zeros.
  // Never dirty a produced G lane before flushing the CPU state fields.
  static_assert(kChunk * sizeof(float) % 64 == 0 && kInObj * sizeof(uint16_t) % 64 == 0);
  ScopedMappedCpu sync_in("npu_adam.sync_in");
  TORCH_CHECK(shim_bo_sync_to_device(arena.s->bo) == 0 && shim_bo_sync_to_device(arena.p->bo) == 0,
              "failed to sync the flat adam arena: ", shim_last_error());
}
// After the joined run: each member's P, M, V tensors are pending host
// writes filled from S if read (step_finish's protocol).
void flat_finish(FlatArena& arena, const std::vector<FlatInput>& inputs,
                 const std::vector<StateFieldInputs>& roots) {
  {
    ScopedMappedCpu sync_out("npu_adam.sync_out");
    TORCH_CHECK(shim_bo_sync_from_device(arena.s->bo) == 0, "failed to sync the flat adam arena: ", shim_last_error());
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto& member = arena.members[i];
    const std::array<const at::Tensor*, 3> pmv{inputs[i].tensors[0], inputs[i].tensors[2], inputs[i].tensors[3]};
    for (size_t r = 0; r < 3; ++r) {
      if(roots[inputs[i].index][r]) {
        member.pmv[r]=finish_state_root(*pmv[r],*roots[inputs[i].index][r]);
        continue;
      }
      // This is the next reader's destination, not a read of the old P/M/V.
      auto* dst = static_cast<uint16_t*>(cpu_alias_unchecked(*pmv[r]).data_ptr());
      release_pending_host_write(allocation_from_tensor(*pmv[r]));
      auto reader = std::make_shared<DeferredHostJob>([s = arena.s, first=member.base, values=member.values, dst, r, owner=pmv[r]->storage().unsafeGetStorageImpl()]() {
        if(lazy_debug()) std::fprintf(stderr,"lazy adam fill site=flat_finish owner=%p field=%zu trigger=%s #%lu\n",(void*)owner,r,adam_fill_trigger,(unsigned long)adam_fill_trigger_seq);
        ScopedMappedCpu fill("npu_adam.host_fill");
        const auto* st = static_cast<const uint16_t*>(s->ptr);
        for_each_flat_value(first,values,[&](int64_t base, int64_t j, int64_t w) { dst[w] = st[base + (2 + int64_t(r)) * kChunk + j]; });
        g_npu_adam_host_fills.fetch_add(1, std::memory_order_relaxed);
      }, deferred_jobs::Known{});
      set_pending_host_write(*pmv[r], reader);
      member.pmv[r] = allocation_stamp(*allocation_from_tensor(*pmv[r]));
      // Capture after publication, which advances the allocation's epoch.
      std::shared_ptr<const StateFieldValue> value;
      if (r == 0) value = std::make_shared<const FlatParameterValue>(arena.s, member.base, member.values, *member.pmv[r]);
      else value = std::make_shared<const StateFieldValue>(arena.s, member.base, member.values, *member.pmv[r],
                                                         StateField(r), FlatStateOrder{});
      std::lock_guard<std::mutex> lock(reader->m);
      if (reader->state == DeferredHostJob::State::Pending) reader->value = std::move(value);
    }
    // Publication may turn a canonical tensor into a stamped field root.
    // Keep the published selection, not the pre-update layout. P/M/V stamps
    // independently decide whether this arena already holds current values.
    for (size_t r = 0; r < pmv.size(); ++r)
      member.selection_keys[r] = state_selection_key(*pmv[r]);
    if(inputs[i].packing) {
      if(inputs[i].packing->forward) member.packed[0]->ready=true;
      if(inputs[i].packing->dx) member.packed[1]->ready=true;
    }
    g_npu_adam_flat_params.fetch_add(1, std::memory_order_relaxed);
  }
}

SavedSnapshot snapshot_state_field(const at::Tensor& reference,
    const std::shared_ptr<const program_selection::Program>& program) {
  if (!program || g_npu_mode.load(std::memory_order_relaxed) < 2) return {};
  const auto source = state_field_owner(reference);
  if (!source) return {};
  if (!state_field_whole_view(reference,*source)) {
    try {
      (void)state_field_view::View(source->values,reference.storage_offset(),
          reference.sizes().vec(),reference.strides().vec());
    } catch (const std::invalid_argument&) {return {};}
      catch (const std::overflow_error&) {return {};}
  }
  const auto* dense = std::get_if<state_fields::Dense>(&source->order);
  const auto chunks = dense ? dense->state_chunks() : source->values / kChunk + (source->values % kChunk != 0);
  auto buffer = own_buffer(size_t(chunks) * kInObj * 2);
  chain_exec::StreamList streams;
  std::vector<chain_exec::Targets> targets;
  WeightUpdateOwners owners;
  append_state_field_input(*source, 0, source->values, source->field, buffer, program, streams, targets, owners);
  submit_weight_update(streams, targets, owners, buffer->bo, "npu_adam.snapshot");
  TORCH_CHECK(allocation_matches(source->stamp, *allocation_from_tensor(reference)),
              "state field changed while preserving its old value");
  // Preserve one actual field root, not a parent shape guessed from a slice.
  auto snapshot=at::empty({source->values},reference.options());
  auto* dst = static_cast<uint16_t*>(cpu_alias_unchecked(snapshot).data_ptr());
  auto reader = std::make_shared<DeferredHostJob>([buffer, values=source->values, field=source->field, order=source->order, dst, owner=snapshot.storage().unsafeGetStorageImpl()] {
    if(lazy_debug()) std::fprintf(stderr,"lazy adam fill site=snapshot_state_field owner=%p field=%zu trigger=%s #%lu\n",(void*)owner,size_t(field),adam_fill_trigger,(unsigned long)adam_fill_trigger_seq);
    ScopedMappedCpu fill("npu_adam.host_fill");
    TORCH_CHECK(shim_bo_sync_from_device(buffer->bo) == 0, "failed to read preserved state field: ", shim_last_error());
    const auto* data = static_cast<const uint16_t*>(buffer->ptr);
    const auto copy = [&](int64_t base, int64_t lane, int64_t logical) {
      dst[logical] = data[base + (2 + size_t(field)) * kChunk + lane];
    };
    if (const auto* native = std::get_if<NativeStateOrder>(&order)) for_each_value(native->cin, native->cout, copy);
    else if (const auto* dense = std::get_if<DenseStateOrder>(&order)) state_fields::for_each_dense_value(*dense, 0, copy);
    else for_each_flat_value(0, values, copy);
    g_npu_adam_host_fills.fetch_add(1, std::memory_order_relaxed);
  }, deferred_jobs::Known{});
  set_pending_host_write(snapshot, reader);
  const auto stamp = allocation_stamp(*allocation_from_tensor(snapshot));
  std::shared_ptr<const StateFieldValue> value;
  if (source->field == StateField::Parameter && std::holds_alternative<FlatStateOrder>(source->order))
    value = std::make_shared<const FlatParameterValue>(buffer, 0, source->values, stamp);
  else value = std::make_shared<const StateFieldValue>(buffer, 0, source->values, stamp, source->field, source->order);
  {
    std::lock_guard<std::mutex> lock(reader->m);
    if (reader->state == DeferredHostJob::State::Pending) reader->value = std::move(value);
  }
  // This is a real immutable interleaved field, not canonical rows. Saved
  // readers share its storage but retain their own checked logical views.
  return SavedFieldRoot{std::move(snapshot),source->values};
}

// Planned effects must also run when the engine is disabled or unavailable.
// Validate every original path before resolving opaque inputs or saved readers.
optimizer_execution::BoundInvocation prepare_optimizer(const c10::OperatorHandle& op, torch::jit::Stack* stack,
                                                        const optimizer_execution::Invocation& invocation) {
  const auto& schema = op.schema();
  TORCH_CHECK((schema.name() == "aten::_fused_adam_" || schema.name() == "aten::_fused_adamw_") &&
              schema.overload_name().empty(), "optimizer handler does not match its operator");
  const size_t n_args = schema.arguments().size();
  TORCH_CHECK(n_args >= 15 && stack->size() >= n_args, "optimizer has an invalid argument stack");
  const size_t base = stack->size() - n_args;
  auto tensors = [&](size_t argument) { return (*stack)[base + argument].toTensorVector(); };
  const auto ps = tensors(0), gs = tensors(1), ms = tensors(2), vs = tensors(3), ss = tensors(5);
  TORCH_CHECK(gs.size() == ps.size() && ms.size() == ps.size() && vs.size() == ps.size() && ss.size() == ps.size(),
              "optimizer tensor lists have different sizes");
  TORCH_CHECK(invocation.gradients.size() == gs.size(), "optimizer gradient plan does not cover its arguments");
  for (size_t i = 0; i < gs.size(); ++i) {
    const auto& read = invocation.gradients[i];
    TORCH_CHECK(read.parameter == i, "optimizer gradient plan has duplicate or unordered parameters");
    TORCH_CHECK(tensor_argument_at(read.argument, *stack, base).is_same(gs[i]),
                "optimizer gradient plan does not match its argument");
  }
  for (size_t i = 0; i < invocation.parameters.size(); ++i) {
    const auto& request = invocation.parameters[i];
    const size_t index = request.index;
    TORCH_CHECK(index < ps.size() && (!i || invocation.parameters[i - 1].index < index),
                "optimizer parameter plan does not match its argument list");
    TORCH_CHECK(tensor_argument_at(request.inputs.parameter.argument, *stack, base).is_same(ps[index]) &&
                tensor_argument_at(request.inputs.first_moment.argument, *stack, base).is_same(ms[index]) &&
                tensor_argument_at(request.inputs.second_moment.argument, *stack, base).is_same(vs[index]),
                "optimizer state context does not match its parameter/moment arguments");
  }
  for (const auto& write : invocation.writes) (void)tensor_argument_at(write, *stack, base);
  // Completed fields need no gradient work. Copy them before opaque input
  // resolution can start dW; defer every unsupported callback until binding.
  if (invocation.preservation_program)
    preserve_optimizer_writes(invocation.writes, *stack, base, [&](const at::Tensor& reference) {
      return snapshot_state_field(reference, invocation.preservation_program);
    }, ReadPreservation::DeviceOnly);
  std::vector<deferred_jobs::Inputs> inputs;
  for (const auto& gradient : gs) {
    auto input = pending_dw_inputs(gradient);
    if (std::holds_alternative<deferred_jobs::Opaque>(input)) {
      // Resolving an opaque value does not authorize unrelated foreign jobs.
      // TODO(B4/C1): replace its inner callback policy with declared dependencies.
      ensure_host_current(gradient);
      input = deferred_jobs::Known{};
    }
    inputs.push_back(std::move(input));
  }
  const auto merged = deferred_jobs::merge(inputs);
  std::vector<uint64_t> jobs;
  for (const auto& job : std::get<deferred_jobs::Known>(merged).jobs) jobs.push_back(job.id);
  const auto* demand = invocation.batch("dw");
  auto bound = std::make_shared<const deferred_batches::Bound>(
      demand ? *demand : deferred_batches::Demand({}, {}), std::move(jobs));
  bind_pending_dw_inputs(bound);
  preserve_optimizer_writes(invocation.writes, *stack, base);
  return {invocation, std::move(bound)};
}

// _fused_adam_ / _fused_adamw_ (float lr): the eligible parameters on the NPU,
// removed from the stack's lists; true when none is left for the fallback
// (the stack then holds no arguments).
bool run_fused(const c10::OperatorHandle& op, torch::jit::Stack* stack,
               const optimizer_execution::BoundInvocation& bound) {
  const auto& invocation = bound.recipe;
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
  const auto step_value=[&](size_t index) {
    const auto& tensor=ss.at(index);
    if(tensor.device().is_cpu())return tensor.item<double>();
    ScopedNativeSpan span("adam.step_counter_device");
    ensure_host_current(tensor);
    return cpu_alias(tensor).item<double>();
  };
  // Shared mutable roots require one combined write transaction. Decline the
  // whole call before creating/preparing any private state: routing individual
  // aliases to CPU beside a device update would still race root publication.
  // No logical view is constructed here; selected-view admission is checked
  // below, and unsupported/unselected views remain ordinary CPU fallbacks.
  if(ms.size()!=ps.size() || vs.size()!=ps.size())return false;
  std::set<const c10::StorageImpl*> mutable_roots;
  for(size_t i=0;i<ps.size();++i) for(const auto* tensor:{&ps[i],&ms[i],&vs[i]}) {
    if(!tensor->defined() || !mutable_roots.insert(tensor->storage().unsafeGetStorageImpl()).second)return false;
  }
  std::vector<bool> done(ps.size(), false);
  // Per parameter its NPU state when its step runs there: it has a chosen
  // image (its streams lower there at first use), else the CPU steps it.
  std::vector<Param*> npu(ps.size(), nullptr);
  struct ParameterPackRun {
    std::shared_ptr<Conv3x3wPacked> state;
    std::shared_ptr<PackedParameter> packed;
  };
  std::vector<ParameterPackRun> native_packs;
  size_t left = 0;
  const auto& selected = invocation.parameters;
  TORCH_CHECK(selected.empty() || selected.back().index < ps.size(),
              "optimizer parameter plan does not match its argument list");
  const auto program_of = [&](const optimizer_execution::ParameterRequest* request) {
    const auto position = size_t(request - selected.data());
    return position < invocation.programs.size() ? invocation.programs[position] : nullptr;
  };
  // Parse finished sources once, before either family creates or prepares
  // state. Only an actual owned reader authorizes a noncanonical G view.
  std::vector<FinishedGradient> finished(ps.size());
  if(invocation.gradient_program) {
    const auto capture=[&](size_t i) {
      TORCH_CHECK(i<ps.size() && i<gs.size(),"gradient source plan exceeds its argument list");
      finished[i]=finished_gradient_input(gs[i]);
    };
    for(const auto& request:selected)capture(request.index);
    for(const auto& request:invocation.flat)capture(request.index);
  }
  const auto physical=[&](size_t i){return !std::holds_alternative<CanonicalGradient>(finished[i]);};
  for (size_t i = 0; i < ps.size(); ++i) {
    const auto dense=std::find_if(invocation.dense.begin(),invocation.dense.end(),[i](const auto& r){return r.index==i;});
    if(dense!=invocation.dense.end() && invocation.dense_ingress_program && invocation.dense_update_program) {
      const std::array<const at::Tensor*,3> pmv{&ps[i],&ms[i],&vs[i]};
      const auto& geometry=dense->update.root.state;
      const auto state=dense_state_input(pmv,geometry);
      const auto gradient=dense_gradient_owner(gs[i]);
      if(!gradient && lazy_debug()) {
        // Why the Dense update lost its gradient owner (diagnostic only).
        auto* a=gs[i].defined()?xdna_allocation_of(gs[i].storage().unsafeGetStorageImpl()):nullptr;
        std::shared_ptr<DeferredHostJob> job;
        if(a){std::lock_guard<std::mutex> lock(a->pending_mutex);job=a->pending_host_write;}
        std::string why=!a?"no allocation":!job?"no pending device value":"value rejected";
        if(job) {
          std::lock_guard<std::mutex> lock(job->m);
          const auto value=std::dynamic_pointer_cast<const DenseGradientValue>(job->value);
          why+=c10::str(" state=",int(job->state)," err=",bool(job->err)," dense=",bool(value),
                        " stamp=",value?allocation_matches(value->stamp,*a):false);
        }
        std::fprintf(stderr,"lazy dense Adam #%zu has no Dense gradient owner: %s\n",i,why.c_str());
      }
      std::array<XdnaAllocation*,3> compact{};
      if(!state && gradient) for(size_t role=0;role<pmv.size();++role) {
        const auto& t=*pmv[role];
        if(!t.is_contiguous() || t.storage_offset() || t.is_neg() || t.is_conj() || t.scalar_type()!=at::kBFloat16 ||
            t.sizes().vec()!=std::vector<int64_t>{geometry.o,geometry.k} || virtual_value_of(t))continue;
        auto* a=xdna_allocation_of(t.storage().unsafeGetStorageImpl());
        if(!a || !a->bo || a->pending_value.load())continue;
        if(has_unresolved_host_value(*a))continue;
        compact[role]=a;
      }
      const bool initialize=compact[0] && compact[1] && compact[2];
      if(lazy_debug() && !((state || initialize) && gradient && gradient->order.same_order(geometry)))
        std::fprintf(stderr,"lazy dense Adam #%zu not run: state=%d compact=%d%d%d gradient=%d order=%d\n",i,bool(state),
                     bool(compact[0]),bool(compact[1]),bool(compact[2]),bool(gradient),
                     gradient?int(gradient->order.same_order(geometry)):-1);
      if((state || initialize) && gradient && gradient->order.same_order(geometry)) {
        auto s=state?(*state)[0]->state:acquire_npu_out_fresh(geometry.state_bytes());
        const int64_t first=state?(*state)[0]->first:0;
        const auto state_offset=adam_layout::layout_product(first,kInObj*2);
        TORCH_CHECK(gradient->buffer->bo && s->bo && gradient->buffer->bo!=s->bo,
                    "dense Adam requires distinct compact gradient and P/M/V views");
        const auto handoff=optimizer_execution::bind_dense_gradient(dense->update,dense->gradient,dense->gradient.result,
            gradient->order,0,gradient->buffer->bytes,state_offset,s->bytes,true);
        dense->update.validate_packs(instruction_binding::kRegion);
        // Preserve the input P/M/V version for any retained saved fields.
        // Fused Adam reads compact BF16 G and leaves the FP32 prefix dead.
        auto& output_pool=dense_update_buffers();
        auto next=acquire_npu_out_fresh(geometry.state_bytes(),output_pool);
        auto controls=own_buffer(64);
        auto f=acquire_npu_out_fresh(dense->update.forward_bytes(),output_pool);
        auto d=acquire_npu_out_fresh(dense->update.dx_bytes(),output_pool);
        const auto t=step_value(i);
        const float prm[8]={float(-lr/(1-std::pow(b1,t))),float(1/std::sqrt(1-std::pow(b2,t))),float(eps),
                            float(1-b1),float(b2),float(1-b2),float(adamw?0:wd),float(adamw?1-lr*wd:1)};
        std::memcpy(controls->ptr,prm,sizeof(prm));
        TORCH_CHECK(shim_bo_sync_to_device(controls->bo)==0,"cannot upload Dense Adam scalars");
        chain_exec::StreamList streams;
        std::vector<chain_exec::Targets> targets;
        WeightUpdateOwners owners;
        if(initialize) {
          const dense_state_ingress::Recipe ingress{geometry,dense_state_ingress::Mode::ParameterMoments};
          std::array<std::optional<dense_state_ingress::Span>,3> spans;
          chain_exec::Targets binding{{2,{{s->bo,0}}}};
          for(size_t role=0;role<compact.size();++role) {
            ensure_device_current(*pmv[role]);
            spans[role]=dense_state_ingress::Span{compact[role]->bo,0,int64_t(compact[role]->bytes)};
            binding[dense_state_ingress::source_slots[role]].push_back({compact[role]->bo,0});
          }
          ingress.validate(spans,{s->bo,0,int64_t(s->bytes)});
          streams.push_back({"adam",program_stream::catalogue().submission_key("adam",ingress.key()),ingress.args(),{}});
          targets.push_back(std::move(binding)); owners.push_back(invocation.dense_ingress_program);
        }
        streams.push_back(dense->update.fused_stream(program_stream::catalogue()));
        targets.push_back({{0,{{s->bo,uint64_t(handoff.state)}}},
                           {1,{{controls->bo,0},{gradient->buffer->bo,uint64_t(handoff.source)}}},
                           {2,{{next->bo,0}}},{3,{{f->bo,0}}},{4,{{d->bo,0}}}});
        owners.push_back(invocation.dense_update_program);
        { std::lock_guard<std::mutex> lock(slot->mutex);
          submit_weight_update(streams,targets,owners,next->bo,"npu_adam.dense_update"); }
        finish_dense_state(pmv,geometry,next,0,{std::move(f),std::move(d),dense->update.forward_bias});
        done[i]=true;
        continue;
      }
    }
    const auto* request = optimizer_execution::parameter_request(selected, i);
    if (request && program_of(request) && writable_state_inputs(ps[i],ms[i],vs[i]) && eligible(ps[i], gs[i], ms[i], vs[i],physical(i))) {
      const auto& parameter = tensor_argument_at(request->inputs.parameter.argument, *stack, base);
      const auto& first = tensor_argument_at(request->inputs.first_moment.argument, *stack, base);
      const auto& second = tensor_argument_at(request->inputs.second_moment.argument, *stack, base);
      const auto* local = invocation.packing ? invocation.packing->find(request->inputs.parameter) : nullptr;
      const auto boundary = boundary_layout(parameter, request->inputs.parameter.view);
      const auto* demand = boundary ? &*boundary : local;
      auto& q = state_of(parameter, first, second, &request->initial.recipe, demand);
      for(auto& packed:q.packed) if(packed) packed->ready=false;
      if (demand) {
        apply_layout_demand(q, *demand);
        if(invocation.parameter_pack_program && optimizer_execution::native_pack_supported(*request)) {
          const parameter_pack::Shape shape{q.cin,q.cout,3};
          if(demand->forward && parameter_matrix::mapped(demand->forward->projection)) {
            prepare_parameter_pack(q.packed[0],shape,false,10,demand->forward->stride2,demand->forward->projection,parameter_matrix::StateOrder::Tiled);
            native_packs.push_back({q.s,q.packed[0]});
          }
          if(demand->dx && parameter_matrix::mapped(demand->dx->projection)) {
            prepare_parameter_pack(q.packed[1],shape,true,demand->dx->slot,demand->dx->stride2,demand->dx->projection,parameter_matrix::StateOrder::Tiled);
            native_packs.push_back({q.s,q.packed[1]});
          }
        }
        g_planned_optimizer_packing_requests.fetch_add(1, std::memory_order_relaxed);
        if (boundary && !local) g_boundary_optimizer_packing_requests.fetch_add(1, std::memory_order_relaxed);
      }
      npu[i] = &q;
      done[i] = true;
      continue;
    }
    ++left;
  }
  // The planned flat parameters: one arena per step count (the scalars are
  // per dispatch; torch keeps a step tensor per parameter).
  struct FlatRun {
    FlatArena* arena;
    std::vector<FlatInput> inputs;
    double t;
    std::optional<program_stream::Stream> resident_four;
  };
  std::vector<FlatRun> flat_runs;
  if (invocation.flat_program) {
    std::map<double, std::vector<FlatInput>> by_step;
    std::set<uint64_t> producers;
    for (const auto& request : invocation.flat) {
      const size_t i = request.index;
      TORCH_CHECK(i < ps.size(), "optimizer flat plan does not match its argument list");
      if (done[i] || !flat_eligible(ps[i], gs[i], ms[i], vs[i],physical(i))) continue;
      const auto* declaration = optimizer_execution::gradient_request(invocation.gradients, i);
      TORCH_CHECK(declaration, "flat parameter is missing its gradient read");
      auto producer = pending_dw_input(ps[i], gs[i], *declaration, *bound.dw);
      // Only one target needs the live tile. Further consumers use the same
      // immutable raw value, never another dW computation or a CPU gradient.
      if (producer && !producers.insert(producer->value->computation->id).second)
        producer->route = DwInputRoute::Raw;
      FlatGradient gradient=std::visit([](const auto& source)->FlatGradient{return source;},finished[i]);
      if(producer) gradient=std::move(*producer);
      if (std::holds_alternative<CanonicalGradient>(gradient))
        if (auto bias=attached_bias_gradient(gs[i])) {
          TORCH_CHECK(invocation.gradient_program,"attached dW bias requires a device optimizer gather");
          gradient=std::move(*bias);
        }
      // A host callback is not a physical gradient format. Unknown pending
      // values keep their pre-claim compatibility path until a mover exists.
      if (std::holds_alternative<CanonicalGradient>(gradient) && gradient_in_flight(gs[i])) continue;
      // Completed device-authoritative canonical BF16 (a bias vector or a
      // selected spatial dW) has one contiguous run of values. The one-pixel
      // row recipe maps that run directly into the existing flat G prefix.
      if (std::holds_alternative<CanonicalGradient>(gradient) && invocation.gradient_program &&
          (gs[i].dim()==1 || request.compact_gradient) && gs[i].is_contiguous() && gs[i].storage_offset()==0) {
        auto* allocation=allocation_from_tensor(gs[i]);
        bool canonical=!allocation->pending_value.load(std::memory_order_acquire);
        {
          std::lock_guard<std::mutex> lock(allocation->pending_mutex);
          if(allocation->pending_host_write) {
            std::lock_guard<std::mutex> job_lock(allocation->pending_host_write->m);
            canonical=canonical && allocation->pending_host_write->state==DeferredHostJob::State::Done &&
                      !allocation->pending_host_write->err;
          }
        }
        {
          std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
          canonical=canonical && !allocation->virtual_value;
        }
        if(canonical && allocation->coherency==XdnaCoherency::DeviceDirty &&
           uint64_t(gs[i].numel())<=allocation->bytes/2) {
          const window_inputs::RowStorage rows{1,3,9,128,128,0,0,allocation->bytes};
          gradient=CanonicalDeviceGradient{allocation_stamp(*allocation),
              bf16_gradient::ReadSource<row_gradient_layout::Source>{
                  row_gradient_layout::Source{{1,gs[i].numel(),1,1},rows}}};
        }
      }
      TORCH_CHECK(!request.compact_gradient || std::holds_alternative<CanonicalDeviceGradient>(gradient),
                  "spatial dW did not publish a completed canonical BF16 gradient for flat Adam");
      std::optional<parameter_layout::Demand> packing;
      if(request.packing && invocation.parameter_pack_program) {
        const auto& shape=request.packing->recipe;
        const auto live=parameter_pack::original_shape(ps[i].dim(),[&](size_t d){return ps[i].size(d);});
        TORCH_CHECK(live && live->cout==shape.cout && live->cin==shape.cin && live->kernel==shape.kernel,
                    "flat parameter shape changed after packing declaration");
        const auto* local=invocation.packing?invocation.packing->find(request.inputs.parameter):nullptr;
        const auto boundary=boundary_layout(ps[i],request.inputs.parameter.view);
        if(boundary) packing=*boundary;
        else if(local) packing=*local;
      }
      by_step[step_value(i)].push_back({i, {&ps[i], &gs[i], &ms[i], &vs[i]}, std::move(gradient),std::move(packing)});
    }
    const auto add_flat_run = [&](double t, std::vector<FlatInput> inputs,
                                  std::optional<program_stream::Stream> resident_four = {}) {
      std::vector<std::array<const at::Tensor*, 3>> members;
      for (const auto& input : inputs) members.push_back({input.tensors[0], input.tensors[2], input.tensors[3]});
      auto& arena = flat_arena(members);
      for (size_t member = 0; member < inputs.size(); ++member) {
        auto& input = inputs[member];
        const std::array<const at::Tensor*, 3> pmv{input.tensors[0], input.tensors[2], input.tensors[3]};
        for (size_t r = 0; r < pmv.size(); ++r) {
          auto* allocation = xdna_allocation_of(pmv[r]->storage().unsafeGetStorageImpl());
          if (allocation && !allocation_matches(arena.members[member].pmv[r], *allocation)) {
            input.state_sources[r]=writable_state_field_input(*pmv[r]);
          }
        }
      }
      for (const auto& input : inputs) {
        done[input.index] = true;
        --left;
      }
      flat_runs.push_back({&arena, std::move(inputs), t, std::move(resident_four)});
    };
    for (auto& [t, inputs] : by_step) {
      std::vector<FlatInput> legacy;
      std::vector<std::pair<FlatInput,program_stream::Stream>> resident;
      for (auto& input : inputs) {
        auto stream = invocation.conv4_update_program ? resident_four_stream(input) : std::nullopt;
        if (stream) resident.emplace_back(std::move(input),std::move(*stream));
        else legacy.push_back(std::move(input));
      }
      if (!legacy.empty()) add_flat_run(t,std::move(legacy));
      // Keep the unchanged flat record ABI. Isolating the fused owner lets
      // the other members still use bounded, whole-round legacy windows.
      for (auto& [input, stream] : resident) {
        std::vector<FlatInput> member;
        member.push_back(std::move(input));
        add_flat_run(t,std::move(member),std::move(stream));
      }
    }
  }
  // Retain actual old full roots independently of the selected private inputs.
  std::vector<StateFieldInputs> old_roots(ps.size()),root_outputs(ps.size());
  for(size_t i=0;i<ps.size();++i) if(done[i]) {
    const std::array<const at::Tensor*,3> tensors{&ps[i],&ms[i],&vs[i]};
    for(size_t role=0;role<3;++role) if(auto source=writable_state_field_input(*tensors[role])) {
      const state_field_view::View selection{source->values,tensors[role]->storage_offset(),tensors[role]->sizes().vec(),tensors[role]->strides().vec()};
      if(!selection.identity())old_roots[i][role]=std::move(source);
    }
  }
  std::vector<StateFieldInputs> native_state_sources(ps.size());
  std::vector<StateInputCapture> state_captures;
  for(size_t i=0;i<ps.size();++i) if(npu[i]) {
    const auto moments=native_moment_inputs(*npu[i],ms[i],vs[i]);
    auto& sources=native_state_sources[i];
    sources[1]=moments[0];sources[2]=moments[1];
    if(!allocation_matches(npu[i]->pmv[0],*allocation_from_tensor(ps[i])))
      sources[0]=writable_state_field_input(ps[i]);
    const std::array<const at::Tensor*,3> tensors{&ps[i],&ms[i],&vs[i]};
    for(size_t r=0;r<3;++r) if(sources[r])
      state_captures.push_back({tensors[r],sources[r],NativeStateOrder{npu[i]->cin,npu[i]->cout},&sources[r]});
  }
  for(auto& run:flat_runs) for(auto& input:run.inputs) {
    const std::array<const at::Tensor*,3> tensors{input.tensors[0],input.tensors[2],input.tensors[3]};
    for(size_t r=0;r<3;++r) if(input.state_sources[r])
      state_captures.push_back({tensors[r],input.state_sources[r],FlatStateOrder{},&input.state_sources[r]});
  }
  capture_state_inputs(state_captures,invocation.state_input_program);
  // Bind all producer outputs before any host-gradient read can start a
  // declared batch. Initial arena zeros are already flushed, and subsequent
  // CPU preparation leaves these cache-line-disjoint G fields untouched.
  for (auto& run : flat_runs)
    for (size_t i = 0; i < run.inputs.size(); ++i) {
      auto& input = run.inputs[i];
      if (auto* producer=std::get_if<DwInput>(&input.gradient)) {
        if (producer->route == DwInputRoute::Producer && !bind_flat_dw(*producer, *input.tensors[1],
            DwFlatTarget{run.arena->s, uint64_t(run.arena->members[i].base * kInObj * 2), producer->value->gradient}))
          producer->route = DwInputRoute::Raw;
        if (!producer->reader->consumed.exchange(true) && producer->reader->ends_dw_epoch)
          async_dw_epoch_end();
      }
    }
  // Allocate packing metadata before flat preparation can retire old host views.
  for(const auto& run:flat_runs)
    for(size_t i=0;i<run.inputs.size();++i) {
      auto& member=run.arena->members[i];
      for(auto& packed:member.packed) if(packed) packed->ready=false;
      const auto& input=run.inputs[i];
      if(!input.packing) continue;
      const auto& weight=*input.tensors[0];
      const auto shape=parameter_pack::original_shape(weight.dim(),[&](size_t d){return weight.size(d);});
      TORCH_CHECK(shape,"flat parameter has no declared coefficient geometry");
      if(input.packing->forward) prepare_parameter_pack(member.packed[0],*shape,false,10,input.packing->forward->stride2,input.packing->forward->projection);
      if(input.packing->dx) prepare_parameter_pack(member.packed[1],*shape,true,input.packing->dx->slot,input.packing->dx->stride2,input.packing->dx->projection);
      if(run.resident_four) prepare_resident_four_controls(member,*run.resident_four,*invocation.conv4_update_program);
    }
  for (const auto& run : flat_runs)
    flat_prepare(*run.arena, run.inputs, lr, b1, b2, wd, eps, run.t, adamw);
  // Resolve readiness, not the gradient's CPU view, before claiming any work.
  // All pending tee targets and their CPU state fields are already prepared.
  for (const auto& run : flat_runs)
    for (const auto& input : run.inputs)
      if (const auto* producer=std::get_if<DwInput>(&input.gradient);producer && producer->route == DwInputRoute::Raw) {
        producer->value->computation->run_or_wait();
        (void)producer->value->rows->rows();
        auto* allocation = xdna_allocation_of(input.tensors[1]->storage().unsafeGetStorageImpl());
        TORCH_CHECK(allocation && allocation_matches(producer->stamp, *allocation),
                    "flat raw gradient changed while waiting for its producer");
      }
  // The step plan's weight-update submission: every planned dW (a weight's
  // passes into its G, from this step's conv backward) and then every NPU
  // step, joined into one dispatch on the weight_update program.  A dW
  // something else already started (a reader of its gradient) is awaited;
  // a gradient the step packs from the tensor is read here (the host
  // fallback's too: it would read them after the NPU step, a switch back).
  const auto& bound_batch = bound.dw;
  std::vector<NativeGradient> gradient_inputs(ps.size());
  {
    ScopedMappedCpu grads("npu_adam.gradients");
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto* read = optimizer_execution::gradient_request(invocation.gradients, i);
      TORCH_CHECK(read, "optimizer parameter is missing its gradient read");
      if (auto* q = npu[i]) {
        if(const auto* field=std::get_if<FieldGradient>(&finished[i])) {
          preserve_state_gradient(*q);
          gradient_inputs[i]=*field;
          continue;
        }
        if(const auto* rows=std::get_if<RowGradient>(&finished[i])) {
          preserve_state_gradient(*q);
          gradient_inputs[i]=*rows;
          continue;
        }
        auto raw = native_raw_gradient(*q, ps[i], gs[i], *read, *bound_batch);
        if (prepare_state_gradient(*q, gs[i], *read, raw ? raw->value : nullptr)) {
          gradient_inputs[i] = NativeCurrentGradient{};
        } else if (raw) {
          if (!raw->reader->consumed.exchange(true) && raw->reader->ends_dw_epoch) async_dw_epoch_end();
          if (raw->route == DwInputRoute::Producer && bind_native_dw(*raw, gs[i], q->s))
            gradient_inputs[i] = NativeProducedGradient{std::move(*raw)};
          else if (native_raw_copy_supported(*q, *raw))
            gradient_inputs[i] = std::move(*raw);
          else
            ensure_host_current(gs[i]);  // TODO(D3): bounded raw input views after a lost producer binding
        }
      }
    }
    // Bind all native targets before waiting on any already-bound raw source.
    for (size_t i = 0; i < ps.size(); ++i) {
      if (const auto* raw = std::get_if<DwInput>(&gradient_inputs[i])) {
        raw->value->computation->run_or_wait();
        (void)raw->value->rows->rows();
        auto* allocation = xdna_allocation_of(gs[i].storage().unsafeGetStorageImpl());
        TORCH_CHECK(allocation && allocation_matches(raw->stamp, *allocation),
                    "native raw gradient changed while waiting for its producer");
      }
    }
  }
  // Separate ordered groups preserve host-first/state-second stream order.
  // Both own the same output/emission/completion protocol, not Param pointers.
  DwBatch host_dws, state_dws;
  state_dws.items.reserve(ps.size());
  struct NativeRun {
    size_t index;
    Param* state;
    std::shared_ptr<const program_selection::Program> program;
    StateFieldInputs state_sources;
    GradientTransfer gradient;
  };
  std::vector<NativeRun> runs;
  runs.reserve(ps.size());
  std::exception_ptr failure;
  try {
    for (size_t i = 0; i < ps.size(); ++i) {
      if (!std::holds_alternative<NativeCurrentGradient>(gradient_inputs[i])) continue;
      auto& q = *npu[i];
      // Preparation finished every replaced saved-G read before these claims.
      if (!q.g_read->consumed.exchange(true) && q.g_read->ends_dw_epoch) async_dw_epoch_end();
      if (!claim_state_dw(state_dws, q)) q.g_job->run_or_wait();
      g_npu_adam_g_state.fetch_add(1, std::memory_order_relaxed);
    }
    // Every other pending dW of the step (weights the host steps) joins this
    // submission; their gradients are read after it (no switch back).
    if (auto& dwrt = conv3x3w_dw_runtime_slot()) host_dws = claim_pending_dws(dwrt.get(), nullptr, *bound_batch);
    for (size_t i = 0; i < ps.size(); ++i) {
      if (!npu[i]) continue;
      const double t = step_value(i);
      NativeRun run{i,npu[i], program_of(optimizer_execution::parameter_request(selected, i)),
                    native_state_sources[i],native_gradient_transfer(gradient_inputs[i])};
      const std::array<const at::Tensor*,3> tensors{&ps[i],&ms[i],&vs[i]};
      for(size_t r=0;r<3;++r) if(run.state_sources[r])
        TORCH_CHECK(allocation_matches(run.state_sources[r]->stamp,*allocation_from_tensor(*tensors[r])),
                    "native state input changed after capture");
      step_prepare(*npu[i], ps[i], gs[i], ms[i], vs[i], lr, b1, b2, wd, eps, t, adamw,
                   !std::holds_alternative<CanonicalGradient>(gradient_inputs[i]),
                   run.state_sources[0] ? run.state_sources[0]->state : nullptr,
                   MomentInputs{run.state_sources[1],run.state_sources[2]});
      runs.push_back(std::move(run));
    }
    // One weight-update submission: the host-stepped weights' dW, every
    // planned dW's passes, then each parameter's step (patched to its own S,
    // P, F, D); it splits where the chosen image changes.
    chain_exec::StreamList stream;
    std::vector<chain_exec::Targets> targets;
    WeightUpdateOwners owners;
    add_dw_batch(host_dws, stream, targets, owners);
    add_dw_batch(state_dws, stream, targets, owners);
    {
      std::lock_guard<std::mutex> lock(slot->mutex);
      bool fence_bias=false;
      for (const auto& run:flat_runs) for (const auto& input:run.inputs)
        if (const auto* canonical=std::get_if<CanonicalDeviceGradient>(&input.gradient); canonical && canonical->pending_bias) {
          // A completed writer has already passed its own repair fence.
          fence_bias |= attached_bias_needs_prefix(*canonical->pending_bias,host_dws,state_dws);
        }
      if (fence_bias) {
        TORCH_INTERNAL_ASSERT(!stream.empty() && (host_dws.c || state_dws.c));
        submit_weight_update(stream,targets,owners,(host_dws.c?host_dws.c:state_dws.c)->bo,"npu_adam.run");
        fence_optimizer_dw_prefix(host_dws,state_dws);
        stream.clear(); targets.clear(); owners.clear();
      }
      std::vector<std::shared_ptr<Conv3x3wPacked>> gradient_buffers;
      for(const auto& run:runs) {
        if(const auto* field=std::get_if<FieldGradient>(&run.gradient))
          append_optimizer_field_gradient(*field,gs[run.index],NativeStateOrder{run.state->cin,run.state->cout},
                                          0,field->values(),run.state->s,invocation.gradient_program,
                                          stream,targets,owners,gradient_buffers);
        else if(const auto* rows=std::get_if<RowGradient>(&run.gradient))
          append_gradient_row_input(*rows,gs[run.index],NativeStateOrder{run.state->cin,run.state->cout},0,
                                    rows->source.values,run.state->s,invocation.gradient_program,
                                    stream,targets,owners,gradient_buffers);
      }
      for(const auto& run:flat_runs)
        for(size_t i=0;i<run.inputs.size();++i) {
          if(const auto* field=std::get_if<FieldGradient>(&run.inputs[i].gradient))
            append_optimizer_field_gradient(*field,*run.inputs[i].tensors[1],FlatStateOrder{},run.arena->members[i].base,
                                            run.arena->members[i].values,run.arena->s,invocation.gradient_program,
                                            stream,targets,owners,gradient_buffers);
          else if(const auto* rows=std::get_if<RowGradient>(&run.inputs[i].gradient))
            append_gradient_row_input(*rows,*run.inputs[i].tensors[1],FlatStateOrder{},run.arena->members[i].base,
                                      run.arena->members[i].values,run.arena->s,invocation.gradient_program,
                                      stream,targets,owners,gradient_buffers);
          else if(const auto* canonical=std::get_if<CanonicalDeviceGradient>(&run.inputs[i].gradient)) {
            if (const auto& bias=canonical->pending_bias) {
              TORCH_CHECK(attached_bias_ordered(*bias,DwBatch{},DwBatch{}),
                  "attached dW bias producer is not complete before optimizer gather");
            }
            auto* allocation=allocation_from_tensor(*run.inputs[i].tensors[1]);
            Conv3x3wPacked source;
            source.bo=allocation->bo;
            source.bytes=allocation->bytes;
            append_gradient_gather_input(canonical->source,source,0,canonical->stamp,*run.inputs[i].tensors[1],
                                        FlatStateOrder{},run.arena->members[i].base,run.arena->members[i].values,
                                        run.arena->s,invocation.gradient_program,stream,targets,owners,gradient_buffers);
          }
        }
      // All field copies precede every update. Another context can read the
      // same old M/V, so copying per update would observe an earlier write.
      for (const auto& run : runs)
        for (size_t i = 0; i < run.state_sources.size(); ++i)
          if (const auto& source = run.state_sources[i])
            append_state_field_input(*source, 0, source->values, StateField(i), run.state->s,
                                     run.program, stream, targets, owners);
      for (const auto& run : flat_runs)
        for (size_t i = 0; i < run.inputs.size(); ++i)
          for (size_t r = 0; r < run.inputs[i].state_sources.size(); ++r)
            if (const auto& source = run.inputs[i].state_sources[r])
              append_state_field_input(*source, run.arena->members[i].base, run.arena->members[i].values,
                                       StateField(r), run.arena->s, invocation.flat_program, stream, targets, owners);
      for (const auto& run : runs) {
        const auto* q = run.state;
        const auto* raw=std::get_if<std::shared_ptr<const RawDwDeviceValue>>(&run.gradient);
        const bool copy_gradient = raw!=nullptr;
        const auto gradient_mode = copy_gradient && (*raw)->plan->stride2 ? 1 : 0;
        if (invocation.conv_update_program && !q->packed[0] && !q->packed[1] &&
            q->cin<=2048 && q->cout<=2048 && q->f && q->d &&
            q->f_obs>0 && q->d_obs>0 && q->f->bytes<instruction_binding::kRegion && q->d->bytes<instruction_binding::kRegion) {
          // The native G32/P/M/V, pack destinations and version publication
          // are identical to legacy Adam; only the local updated-P handoff changes.
          const auto ci=std::to_string(q->cin),co=std::to_string(q->cout),f=std::to_string(q->f_obs),d=std::to_string(q->d_obs),
                     s=std::to_string(q->d_slot),a=std::to_string(q->f_s2),b=std::to_string(q->d_s2);
          const auto g = std::to_string(gradient_mode);
          const auto key="i"+ci+"_o"+co+"_f"+f+"_d"+d+"_s"+s+"_a"+a+"_b"+b+(copy_gradient?"_G"+g:"");
          const auto args="--cin "+ci+" --cout "+co+" --f-obs "+f+" --d-obs "+d+" --d-slot "+s+" --f-s2 "+a+" --d-s2 "+b+
              (copy_gradient ? " --copy-g 1 --g-s2 "+g : "");
          owners.push_back(invocation.conv_update_program);
          stream.push_back({"conv_adam",program_stream::catalogue().submission_key("conv_adam",key),args,{}});
          targets.push_back({{0,{{q->s->bo,0}}},{1,{{q->p->bo,0}}},{2,{{q->s->bo,0}}},{3,{{q->f->bo,0}}},{4,{{q->d->bo,0}}}});
          if (copy_gradient) {
            const auto& value = (*raw)->rows->rows();
            targets.back().at(0).push_back({value.buffer->bo,value.offset});
          }
          continue;
        }
        const auto key = q->key + (copy_gradient ? "_G" + std::to_string(gradient_mode) : "");
        const auto args = q->args + (copy_gradient ? " --copy-g 1 --g-s2 " + std::to_string(gradient_mode) : "");
        owners.push_back(run.program);
        stream.push_back({"adam", program_stream::catalogue().submission_key("adam", key), args, {}});
        targets.push_back({{0, {{q->s->bo, 0}}}, {1, {{q->p->bo, 0}}}, {2, {{q->s->bo, 0}}}, {3, {{q->f->bo, 0}}}, {4, {{q->d->bo, 0}}}});
        if (copy_gradient) {
          const auto& value = (*raw)->rows->rows();
          targets.back().at(0).push_back({value.buffer->bo, value.offset});
        }
      }
      for (const auto& run : flat_runs) {
        const auto& arena = *run.arena;
        for (size_t i = 0; i < run.inputs.size(); ++i) {
          const auto& input = run.inputs[i];
          if (const auto* producer=std::get_if<DwInput>(&input.gradient);producer && producer->route == DwInputRoute::Raw)
            append_raw_flat_copy(*producer, DwFlatTarget{arena.s, uint64_t(arena.members[i].base * kInObj * 2),
                                 producer->value->gradient}, invocation.flat_program, stream, targets, owners);
        }
        if (run.resident_four) {
          TORCH_INTERNAL_ASSERT(arena.members.size()==1);
          const auto& member=arena.members.front();
          const auto& packed=member.packed;
          const auto& demand=*run.inputs.front().packing;
          const bool f=bool(demand.forward), d=bool(demand.dx);
          stream.push_back(*run.resident_four);
          owners.push_back(invocation.conv4_update_program);
          targets.push_back({{0,{{arena.s->bo,0}}}, {1,{{arena.p->bo,0},{member.resident_four_controls->bo,0}}},
                             {2,{{arena.s->bo,0}}},
                             {3,{{f ? packed[0]->result->bo : arena.f->bo, f ? packed[0]->layout.packed_offset : 0}}},
                             {4,{{d ? packed[1]->result->bo : arena.d->bo, d ? packed[1]->layout.packed_offset : 0}}}});
          continue;
        }
        for (const auto& [window, layout] : arena.windows) {
          owners.push_back(invocation.flat_program);
          stream.push_back({"adam", program_stream::catalogue().submission_key("adam", layout.key), layout.args, {}});
          // Every window reads the one P (the scalars) and the placeholders.
          const uint64_t off = uint64_t(window.first * kInObj * 2);
          targets.push_back({{0, {{arena.s->bo, off}}}, {1, {{arena.p->bo, 0}}}, {2, {{arena.s->bo, off}}},
                             {3, {{arena.f->bo, 0}}}, {4, {{arena.d->bo, 0}}}});
        }
      }
      for(const auto& run:flat_runs)
        for(size_t i=0;i<run.inputs.size();++i) {
          const auto& input=run.inputs[i];
          const auto& member=run.arena->members[i];
          if(!input.packing || run.resident_four) continue;
          if(input.packing->forward) append_parameter_pack(run.arena->s,size_t(member.base*kInObj*2),*member.packed[0],invocation.parameter_pack_program,stream,targets,owners);
          if(input.packing->dx) append_parameter_pack(run.arena->s,size_t(member.base*kInObj*2),*member.packed[1],invocation.parameter_pack_program,stream,targets,owners);
        }
      // BatchNorm parameters the chains read as coefficient fields. Without
      // the packing image the fields stay stale (the chain refreshes them).
      if (invocation.parameter_pack_program)
        for (auto& run : flat_runs)
          for (size_t i = 0; i < run.inputs.size(); ++i) {
            auto& input = run.inputs[i];
            input.fields = take_coefficient_fields(*input.tensors[0]);
            for (const auto& [objects, f] : input.fields)
              append_coefficient_field(run.arena->s, size_t(run.arena->members[i].base * kInObj * 2), *objects, f,
                                       invocation.parameter_pack_program, stream, targets, owners);
          }
      for(const auto& packed:native_packs)
        append_parameter_pack(packed.state,0,*packed.packed,invocation.parameter_pack_program,stream,targets,owners);
      const auto completion = !runs.empty() ? runs[0].state->s->bo : !flat_runs.empty() ? flat_runs[0].arena->s->bo
                                                                                 : host_dws.c ? host_dws.c->bo : nullptr;
      if (!stream.empty()) {
        bn_epilogue::invalidate_weight_views();
        submit_weight_update(stream, targets, owners, completion, "npu_adam.run");
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  failure = finish_dw_batch(host_dws, failure);
  failure = finish_dw_batch(state_dws, failure);
  if (failure) std::rethrow_exception(failure);
  for (size_t i = 0; i < ps.size(); ++i)
    if (!done[i]) ensure_host_current(gs[i]);
  for(size_t i=0;i<ps.size();++i) if(npu[i]) {
    const std::array<const at::Tensor*,3> tensors{&ps[i],&ms[i],&vs[i]};
    for(size_t role=0;role<3;++role) if(old_roots[i][role])
      root_outputs[i][role]=overlay_state_root(*tensors[role],*old_roots[i][role],
          StateFieldValue{npu[i]->s,0,ps[i].numel(),old_roots[i][role]->stamp,StateField(role),NativeStateOrder{npu[i]->cin,npu[i]->cout}},
          invocation.state_input_program,invocation.preservation_program);
  }
  for(const auto& run:flat_runs) for(size_t member=0;member<run.inputs.size();++member) {
    const auto& input=run.inputs[member];
    const std::array<const at::Tensor*,3> tensors{input.tensors[0],input.tensors[2],input.tensors[3]};
    for(size_t role=0;role<3;++role) if(old_roots[input.index][role])
      root_outputs[input.index][role]=overlay_state_root(*tensors[role],*old_roots[input.index][role],
          StateFieldValue{run.arena->s,run.arena->members[member].base,tensors[role]->numel(),old_roots[input.index][role]->stamp,StateField(role),FlatStateOrder{}},
          invocation.state_input_program,invocation.preservation_program);
  }
  for (size_t i = 0; i < ps.size(); ++i)
    if (npu[i]) step_finish(*npu[i], ps[i], ms[i], vs[i],root_outputs[i]);
  for (const auto& run : flat_runs) {
    flat_finish(*run.arena, run.inputs,root_outputs);
    for (const auto& input : run.inputs) if (input.packing && input.tensors[0]->dim()==4 && input.tensors[0]->size(2)==4) {
      auto& count = run.resident_four ? g_conv4_adam_published_packs : g_conv4_adam_legacy_packs;
      count.fetch_add(unsigned(bool(input.packing->forward))+unsigned(bool(input.packing->dx)),std::memory_order_relaxed);
    }
    for (size_t i = 0; i < run.inputs.size(); ++i)
      if (!run.inputs[i].fields.empty()) coefficient_fields_written(run.inputs[i].fields, run.arena->members[i].pmv[0]);
  }
  for(const auto& packed:native_packs) packed.packed->ready=true;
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

struct OptimizerNodeHandler {
  optimizer_execution::BoundInvocation (*prepare)(const c10::OperatorHandle&, torch::jit::Stack*,
                                                 const optimizer_execution::Invocation&);
  bool (*run)(const c10::OperatorHandle&, torch::jit::Stack*, const optimizer_execution::BoundInvocation&);
};
const std::map<std::string, OptimizerNodeHandler>& optimizer_node_handlers() {
  static const std::map<std::string, OptimizerNodeHandler> handlers{
      {"optimizer.adam", {adam_engine::prepare_optimizer, adam_engine::run_fused}}};
  return handlers;
}

void run_profiled_cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack);

void execute_planned_optimizer(const c10::OperatorHandle& op, torch::jit::Stack* stack,
                               const optimizer_execution::Invocation& invocation) {
  sync_host_threads();
  const auto& handler = optimizer_node_handlers().at(invocation.handler);
  const auto bound = handler.prepare(op, stack, invocation);
  if (!handler.run(op, stack, bound))
    run_profiled_cpu_fallback(op, stack);  // the engine already filtered NPU-stepped parameters
  auto& executions = invocation.origin == optimizer_execution::Origin::Captured
      ? g_planned_optimizer_executions : g_single_optimizer_executions;
  executions.fetch_add(1, std::memory_order_relaxed);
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

bool lazy_source_layout_ok(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.scalar_type()!=at::kBFloat16 || tensor.dim()!=4 || tensor.numel()<=0 ||
      tensor.is_neg() || tensor.is_conj()) return false;
  const auto bytes=tensor.storage().nbytes();
  if (bytes%sizeof(uint16_t) || bytes/sizeof(uint16_t)>uint64_t(std::numeric_limits<int64_t>::max())) return false;
  try {
    const state_field_view::View view(int64_t(bytes/sizeof(uint16_t)),tensor.storage_offset(),
        {tensor.size(0),tensor.size(1),tensor.size(2),tensor.size(3)},
        {tensor.stride(0),tensor.stride(1),tensor.stride(2),tensor.stride(3)});
    return true;
  } catch (const std::invalid_argument&) {return false;}
    catch (const std::overflow_error&) {return false;}
}

// A tensor that is, or is a per-channel pointwise of, a tensor kept in conv
// rows (stage 4): the rows kernels read it there.  seg (null: the rows
// themselves) carries the pointwise; keep holds both alive.
struct CompletedCompositeRoot final : deferred_jobs::DeviceValue {
  flat_composite::Layout layout;
  std::vector<std::shared_ptr<XdnaConvRows>> pieces;
  allocation_version::Stamp stamp;
  CompletedCompositeRoot(flat_composite::Layout description,std::vector<std::shared_ptr<XdnaConvRows>> rows,
                         allocation_version::Stamp version)
      :layout(std::move(description)),pieces(std::move(rows)),stamp(std::move(version)) {
    TORCH_CHECK(pieces.size()==layout.shapes.size(),"completed composite pieces differ from their root");
    for(const auto& piece:pieces)TORCH_CHECK(piece && piece->npu && piece->buffer,"composite publication needs real completed rows");
  }
  bool retain_after_host_read() const noexcept override{return true;}
};
std::shared_ptr<const CompletedCompositeRoot> completed_composite_root(const at::Tensor& tensor) {
  if(!tensor.defined() || tensor.scalar_type()!=at::kBFloat16 || tensor.is_neg() || tensor.is_conj())return {};
  auto* allocation=xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if(!allocation)return {};
  std::shared_ptr<DeferredHostJob> reader;
  {std::lock_guard<std::mutex> lock(allocation->pending_mutex);reader=allocation->pending_host_write;}
  if(!reader)return {};
  std::lock_guard<std::mutex> lock(reader->m);
  auto value=std::dynamic_pointer_cast<const CompletedCompositeRoot>(reader->value);
  return value && !reader->err && allocation_matches(value->stamp,*allocation) &&
      (reader->state==DeferredHostJob::State::Pending || reader->state==DeferredHostJob::State::Done)?value:nullptr;
}
std::vector<int64_t> ready_row_root_shape(const c10::StorageImpl* storage) {
  auto* allocation=xdna_allocation_of(storage);
  if(!allocation || allocation->pending_value.load(std::memory_order_acquire))return {};
  std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
  const auto& value=allocation->virtual_value;
  if(!value || !value->rows || !value->rows->npu || value->rows->strips!=1 || value->sizes.size()!=4 ||
      value->storage_offset!=0 || !value->dtype.Match<c10::BFloat16>())return {};
  step_graph::Tensor root;root.sizes=value->sizes;root.strides=value->strides;
  if(!step_graph::contiguous(root))return {};
  return value->sizes;
}

// A bare ReLU preserves exactly the predicate `!(x <= 0)`, including
// NaNs. Its untransformed rows may supply a threshold mask, but not the
// logical ReLU value (in particular, never mark it as an ordinary row root).
at::Tensor threshold_relu_mask_source(const c10::StorageImpl* storage, c10::IntArrayRef sizes,
                                      c10::IntArrayRef strides, int64_t offset) {
  auto* allocation=xdna_allocation_of(storage);
  if (!allocation || offset!=0 || sizes.size()!=4 || allocation->pending_value.load(std::memory_order_acquire)) return {};
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    if (allocation->pending_host_write) return {};
  }
  std::shared_ptr<XdnaVirtualValue> value;
  {
    std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
    value=allocation->virtual_value;
  }
  if (!value || value->rows || !value->operands.empty() || value->composite!=XdnaVirtualValue::Composite::None ||
      !value->dtype.Match<c10::BFloat16>() || value->storage_offset!=0 || sizes!=c10::IntArrayRef(value->sizes) ||
      !output_storage::same_element_offsets(sizes,strides,value->strides)) return {};
  const auto* seg=single_segment(value.get());
  if (!seg || seg->act!=XdnaAct::Relu || seg->affine || seg->dy || seg->dx) return {};
  const auto& source=seg->source;
  if (!source.defined() || !is_xdna(source) || source.is_neg() || source.is_conj() ||
      source.scalar_type()!=at::kBFloat16 || source.storage_offset()!=0 || source.sizes()!=sizes || !source.is_contiguous()) return {};
  auto* root=source.storage().unsafeGetStorageImpl();
  if (root==storage || ready_row_root_shape(root)!=value->sizes || write_epoch_of(source)!=seg->source_epoch) return {};
  return source;
}

struct StateRowsOperand {
  std::shared_ptr<const adam_engine::StateFieldValue> field;
  c10::weak_intrusive_ptr<c10::StorageImpl> source;
  std::optional<XdnaLazySegment> transform;
  std::shared_ptr<XdnaVirtualValue> expression;
  std::optional<state_field_view::View> view;
};

std::optional<StateRowsOperand> state_rows_field_operand(const at::Tensor& tensor) {
  if (!tensor.defined() || tensor.scalar_type() != at::kBFloat16 ||
      tensor.is_neg() || tensor.is_conj()) return std::nullopt;
  if (auto field=adam_engine::state_field_owner(tensor)) {
    std::optional<state_field_view::View> view;
    if (!adam_engine::state_field_whole_view(tensor,*field)) {
      try {
        view.emplace(field->values,tensor.storage_offset(),tensor.sizes().vec(),tensor.strides().vec());
      } catch (const std::invalid_argument&) {return std::nullopt;}
        catch (const std::overflow_error&) {return std::nullopt;}
    }
    return StateRowsOperand{std::move(field),tensor.storage().getWeakStorageImpl(),{}, {},std::move(view)};
  }
  return std::nullopt;
}
std::optional<StateRowsOperand> state_rows_operand(const at::Tensor& tensor) {
  if (auto field=state_rows_field_operand(tensor)) return field;
  if (!tensor.defined() || tensor.scalar_type()!=at::kBFloat16 || tensor.dim()!=4 || tensor.is_neg() || tensor.is_conj()) return std::nullopt;
  if (!tensor.is_contiguous() || tensor.storage_offset()!=0) return std::nullopt;
  auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if (!allocation || allocation->pending_value.load()) return std::nullopt;
  std::shared_ptr<XdnaVirtualValue> value;
  {
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    value = allocation->virtual_value;
  }
  if (!value || value->rows || !value->operands.empty() || value->segments.size() != 1 ||
      value->composite != XdnaVirtualValue::Composite::None ||
      tensor.sizes() != c10::IntArrayRef(value->sizes) || tensor.strides() != c10::IntArrayRef(value->strides) ||
      tensor.storage_offset() != value->storage_offset || tensor.dtype() != value->dtype) return std::nullopt;
  const auto& segment = value->segments.front();
  if (!segment.source.defined() || segment.up != 1 || segment.dy || segment.dx ||
      (segment.act == XdnaAct::Leaky && segment.slope > 1.f) ||
      !segment.source.sizes().equals(tensor.sizes())) return std::nullopt;
  auto field=state_rows_field_operand(segment.source);
  if (!field || field->field->stamp.epoch!=segment.source_epoch) return std::nullopt;
  field->transform=segment;
  field->expression=std::move(value);
  return field;
}

bool state_rows_operand_current(const StateRowsOperand& operand) {
  const auto storage = operand.source.lock();
  auto* allocation = storage ? xdna_allocation_of(storage.get()) : nullptr;
  if (!allocation) return false;
  std::shared_ptr<DeferredHostJob> reader;
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    reader = allocation->pending_host_write;
  }
  if (!reader) return false;
  std::lock_guard<std::mutex> guard(reader->m);
  return !reader->err && reader->value == operand.field &&
      (reader->state == DeferredHostJob::State::Pending || reader->state == DeferredHostJob::State::Done) &&
      allocation_matches(operand.field->stamp,*allocation);
}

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
  if (!value) {
    // A whole row value may be viewed with different singleton-axis strides.
    // Keep this relaxation local to row reads; all other view checks stay exact.
    value = virtual_value_of(t);
    if (!value || t.sizes() != c10::IntArrayRef(value->sizes) || t.dtype() != value->dtype ||
        t.storage_offset() != value->storage_offset ||
        !output_storage::same_element_offsets(t.sizes(), t.strides(), value->strides)) return std::nullopt;
    sync_value_sources(*value);
  }
  if (value->rows) return RowsOperand{value->rows, nullptr, value};
  const auto* seg = single_segment(value.get());
  if (!seg || !seg->source.is_contiguous() || seg->source.sizes() != t.sizes()) return std::nullopt;
  auto rows = rows_of(seg->source);
  if (!rows) return std::nullopt;
  return RowsOperand{std::move(rows), seg, value};
}

std::shared_ptr<XdnaConvRows> conv_direct_input(const at::Tensor& x, bool partial_chunks) {
  if (!conv_direct_input_enabled() || !conv_rows_enabled()) return nullptr;
  auto op = rows_operand(x);
  // Per-op rows (block_stride 128) and zero-padded chain rows only: other
  // chain outputs hold junk at the grid's padding positions (chain readers
  // zero them in their prologue, tensor_read_zeroes_padding), and the dW has
  // no prologue: reading them gave wrong weight gradients (run_lazy_kernels
  // auto c3.weight, 2026-11-07).  Zero-padded chain rows wider than one row
  // are 128-channel blocks block_stride apart: the dW addresses chunk c at
  // block 64 c / 128, channel 64 c % 128 (dw_stream::DirectRows).  dX
  // epilogue rows are zero-padded (epilogue_half stores g masked to the valid
  // pixels): a dW reads them as dY in place.
  if (!op || op->seg || !op->rows->npu) return nullptr;
  const auto& r = *op->rows;
  const bool blocks = r.zero_padding && x.size(1) > r.row_stride && r.row_stride == 128 && r.block_stride % 2 == 0 &&
      r.block_stride >= r.row_stride;
  if (r.block_stride != 128 && !(r.zero_padding && (x.size(1) <= r.row_stride || blocks))) return nullptr;
  // Whole 64-channel chunks: a chunk's bfp16 blocks (8 channels) would mix in
  // the channels after a partial one.  A dW operand may end inside its last
  // chunk on an 8-channel boundary (partial_chunks): in the dW sum over
  // pixels a padded X channel only reaches gradient columns past cin and a
  // padded dY channel only rows past cout, which the unpack drops, so their
  // content does not matter (unet's 32-channel rows, 64 or 128 wide).  The
  // DMA needs 4-byte aligned rows, and the dW pattern a group stride of 2048
  // rows below 2^20 words.
  const auto row0 = r.base - r.margin * r.row_stride - static_cast<const uint16_t*>(r.npu->ptr);
  const int64_t whole = partial_chunks ? 8 : 64;
  if ((x.size(1) % whole != 0 && !(partial_chunks && r.zero_channels)) || (x.size(1) <= r.row_stride && (x.size(1) + 63) / 64 * 64 > r.row_stride) ||
      r.row_stride % 2 != 0 || r.row_stride >= dw_stream::kMaxDirectRowStride || row0 % 2 != 0) {
    return nullptr;
  }
  return op->rows;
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
  if (lazy_debug())  // step 7 census: which chain inputs cross from the host
    std::fprintf(stderr, "lazy host rows %s (%s)\n", c10::str(t.sizes()).c_str(),
                 virtual_value_of(t) ? "a lazy value's source" : "a host tensor");
  const int64_t B = t.size(0), C = t.size(1), H = t.size(2), W = t.size(3);
  const int64_t kRs = rs ? rs : (C + 63) / 64 * 64;
  const size_t bytes = static_cast<size_t>(groups * 2048 + conv_win_span(wp)) * kRs * 2;
  auto buf = acquire_packed(bytes);
  const std::array<int64_t, 5> tag = {B, C, H, W, -kRs};  // never a pack shape (chunks > 0)
  if (buf->shape != tag) {
    std::memset(buf->ptr, 0, buf->bytes);
    buf->shape = tag;
  }
  // Contiguous sources keep the existing read-only path. Only a strided host
  // fallback normalizes its source, without changing the logical value.
  // (ensure_host_current, also inside cpu_alias, would first compute every
  // lazy value reading this storage on the host, lab04's act(BN(x0)) of this
  // very cat: 15 ms.)
  at::Tensor src;
  if (!t.is_contiguous()) src=contiguous_segment_source(t);
  else {
    sync_host(allocation_from_tensor(t));
    src=cpu_alias_unchecked(t);
  }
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




// One 64-channel chunk's prologue parameters as the B object the conv3x3w
// core reads (conv3x3w_host.prologue_object is the spec): bf16 scale and fp32
// shift per 8-channel block, each block's 8 values repeated for 8 rows (one
// 64-lane vector; the core has no scalar float unit), then int32 {wp,
// (H+2)*wp, m_total, BF16 slope/flags, 1, row0, pad/eq, FP32 slope}.
// Word 7 is used only when word 3 bit 2 is set. Channels past
// `channels` get 0, 0 and stay 0.
// The prologue object's header (byte 3072): geometry and the activation, no
// affine values (a bn_epilogue destination's header before any fold).
std::array<uint8_t, 32> prologue_header(XdnaAct act, float leaky_slope, int64_t wp, int64_t h, int64_t m_total,
                                        int64_t row0) {
  const float slope = act == XdnaAct::Leaky ? leaky_slope : act == XdnaAct::Relu ? 0.f : 1.f;
  uint32_t slope_bits;
  std::memcpy(&slope_bits, &slope, sizeof slope_bits);
  // Preserve the legacy word (including ReLU/divide flags). Non-BF16-exact
  // finite slopes use bit 2 and the otherwise unused final header word.
  const bool exact = (slope_bits & 0x7fffffffu) < 0x7f800000u && (slope_bits & 0xffffu);
  const int32_t hdr[8] = {int32_t(wp), int32_t((h + 2) * wp), int32_t(m_total),
                          // Bit 0: ReLU, whose backward mask differs from a zero slope
                          // for NaN and infinite values (conv3x3w_kernel.cc epilogue_half).
                          int32_t(uint32_t(c10::BFloat16(slope).x) << 16 | uint32_t(act == XdnaAct::Relu) | (exact ? 4u : 0u)),
                          1, int32_t(row0), 0, exact ? int32_t(slope_bits) : 0};
  std::array<uint8_t, 32> bytes{};
  std::memcpy(bytes.data(), hdr, sizeof hdr);
  return bytes;
}

void write_prologue_object(uint8_t* o, const XdnaLazySegment* seg, int64_t c0, int64_t channels,
                           int64_t wp, int64_t h, int64_t m_total, int64_t row0) {
  auto* sc = reinterpret_cast<uint16_t*>(o);
  auto* sh = reinterpret_cast<float*>(o + 1024);
  const auto [scale, shift] = seg ? affine_data(*seg) : std::pair<const float*, const float*>{};
  for (int j = 0; j < 64; ++j) {
    const int64_t c = c0 + j;
    float a = 0.f, b = 0.f;
    if (c < channels) {
      a = scale ? scale[c] : 1.f;
      b = shift ? shift[c] : 0.f;
    }
    const uint16_t abits = c10::BFloat16(a).x;
    for (int r = 0; r < 8; ++r) {
      sc[(j / 8) * 64 + r * 8 + j % 8] = abits;
      sh[(j / 8) * 64 + r * 8 + j % 8] = b;
    }
  }
  const auto hdr = prologue_header(seg ? seg->act : XdnaAct::None, seg ? seg->slope : 0.f, wp, h, m_total, row0);
  std::memcpy(o + 3072, hdr.data(), hdr.size());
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
        std::tie(L.scale, L.shift) = affine_data(*op->seg);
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
  if (value.composite == Composite::ScalarBroadcast) {
    const auto& scalar = value.operands.at(0).source;
    // A dependent holds its value mutex here. Do not re-enter the pending
    // graph via cpu_readonly/ensure_host_current while materializing it.
    make_source_readable(scalar);
    std::fill_n(dst, out.numel(), cpu_alias_unchecked(scalar).const_data_ptr<c10::BFloat16>()->x);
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
  retire_observed_device_value(allocation);
  set_virtual_value(out, std::move(value));
}

at::Tensor broadcast_flat_scalar_meta(const at::Tensor&, const at::Tensor& out) { return out; }

// This write records the scalar as its value. A flush publishes it without
// reading the scalar or filling the flat buffer. A real reader that needs
// canonical host bytes materializes the unchanged BF16 bits on demand.
at::Tensor broadcast_flat_scalar_xdna(const at::Tensor& scalar, const at::Tensor& target) {
  TORCH_CHECK(is_xdna(scalar) && is_xdna(target) && scalar.dim() == 0 && target.dim() == 2 &&
              scalar.scalar_type() == at::kBFloat16 && target.scalar_type() == at::kBFloat16 &&
              !scalar.is_neg() && !scalar.is_conj() && !target.is_neg() && !target.is_conj() &&
              target.storage_offset() == 0 && target.is_contiguous() &&
              target.storage().nbytes() == size_t(target.numel()) * target.element_size() &&
              !scalar.is_alias_of(target), "flat scalar broadcast requires a scalar and a whole BF16 destination");
  auto value = std::make_shared<XdnaVirtualValue>();
  value->composite = Composite::ScalarBroadcast;
  value->operands.push_back(operand_of(scalar));
  auto out = target;
  set_lazy_out(out, std::move(value));
  return out;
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

// Activation backward when the gradient and the activation's input are both in
// rows of one grid: dx stays in rows (mode as xdna_rows_act_backward_bf16).
// `want` is the activation the input's record must end with (None for
// LeakyReLU's input, Relu for relu's result).
at::Tensor rows_act_backward(const at::Tensor& grad, const at::Tensor& self, int mode,
                             XdnaAct want, float slope) {
  if (!conv_rows_enabled() || grad.sizes() != self.sizes()) return {};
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
  if (x->seg && x->seg->affine) {
    // The activation of a BatchNorm output: its backward comes next and reads
    // this gradient and the same rows; sum both here, in the same pass.
    auto stats = std::make_shared<XdnaChannelStats>();
    stats->grad_sum.assign(size_t(self.size(1)), 0.0);
    stats->grad_dot.assign(size_t(self.size(1)), 0.0);
    stats->grad_source = x->rows->base;
    stats->count = double(self.size(0)) * double(self.size(2)) * double(self.size(3));
    const auto [scale, shift] = affine_data(*x->seg);
    xdna_rows_act_backward_stats_bf16(&geom, &rg, &rx, &ro, scale, shift,
                                      mode, slope, stats->grad_sum.data(), stats->grad_dot.data());
    attach_channel_stats(out, std::move(stats));
  } else {
    const auto [scale, shift] = x->seg ? affine_data(*x->seg) : std::pair<const float*, const float*>{};
    xdna_rows_act_backward_bf16(&geom, &rg, &rx, &ro, scale, shift, mode, slope);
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
    const auto [scale, shift] = o.seg ? affine_data(*o.seg) : std::pair<const float*, const float*>{};
    return std::make_tuple(scale, shift, o.seg ? int(o.seg->act) : 0, o.seg ? o.seg->slope : 0.f);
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
  if (!lazy_pointwise_enabled() || !lazy_source_layout_ok(self)) return {};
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

// In-place activation shares the same saved-row ownership and epoch rules
// for ReLU and leaky ReLU. False means the caller must use ordinary fallback.
bool lazy_activation_inplace(at::Tensor& self, XdnaAct act, float slope) {
  if (act == XdnaAct::Leaky) {
    uint32_t bits;
    std::memcpy(&bits, &slope, sizeof bits);
    const uint32_t magnitude=bits&0x7fffffffu;
    // Match the admitted prologue domain before touching self. The legacy
    // max(y,s*y) implementation requires slope<=1; FP32 multiplication also
    // excludes newly admitted non-BF16-exact subnormal slopes.
    if (slope>1.f || magnitude>=0x7f800000u ||
        ((bits&0xffffu)!=0 && magnitude<0x00800000u)) return false;
  }
  if (lazy_pointwise_enabled()) {
    auto value = consumable_value_of(self);
    if (value && value->rows && value->composite == XdnaVirtualValue::Composite::None && lazy_layout_ok(self)) {
      // A conv / add output kept in rows: its record cannot read itself, so
      // the rows move to a new tensor and self becomes its activation (a
      // conv's prologue and the backward chain's mask then read the rows).
      auto src = snapshot_ready_rows(self, value->rows);
      if (src.defined()) {
        auto next = std::make_shared<XdnaVirtualValue>(*value);
        next->rows = nullptr;
        next->segments = {plain_segment(src)};
        next->segments[0].act = act;
        next->segments[0].slope = slope;
        auto* allocation = allocation_from_tensor(self);
        {
          std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
          allocation->virtual_value = std::move(next);
        }
        ++allocation->write_epoch;
        retire_observed_device_value(allocation);
        return true;
      }
    }
    auto composed = value && !value->rows
        ? with_activation(value->segments, act, slope) : std::nullopt;
    if (composed) {
      auto next = std::make_shared<XdnaVirtualValue>(*value);
      next->segments = std::move(*composed);
      auto* allocation = allocation_from_tensor(self);
      {
        std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
        allocation->virtual_value = std::move(next);
      }
      ++allocation->write_epoch;
      retire_observed_device_value(allocation);
      return true;
    }
  }
  return false;
}

at::Tensor& relu__xdna(at::Tensor& self) {
  if (lazy_activation_inplace(self, XdnaAct::Relu, 0.f)) return self;
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::relu_>::call(self);
}
at::Tensor& leaky_relu__xdna(at::Tensor& self, const at::Scalar& negative_slope) {
  if (lazy_activation_inplace(self, XdnaAct::Leaky, negative_slope.to<float>())) return self;
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::leaky_relu_>::call(self, negative_slope);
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
      const auto x=contiguous_segment_source(seg->source);
      xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
      xdna_relu_backward_pw_bf16(
          static_cast<const uint16_t*>(grad_output.const_data_ptr()),
          static_cast<const uint16_t*>(x.const_data_ptr()),
          static_cast<uint16_t*>(out.mutable_data_ptr()),
          int(x.size(0)), int(x.size(1)), long(x.size(2) * x.size(3)),
          affine_data(*seg).first, affine_data(*seg).second);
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
        copy_route("attached","clone shares immutable virtual owner");
        return out;
      }
    }
    // Clones of dense views (including rank-one fields and retain_grad's
    // flatten views) preserve the original image recipe. Host cloning would
    // unpack and discard its rows. Only whole contiguous reshapes qualify;
    // the original image must still pass the exact consumable-view checks.
    if (self.dim() != 4 && self.dim() >= 1 && self.scalar_type() == at::kBFloat16 &&
        !self.is_neg() && !self.is_conj() && self.storage_offset() == 0 &&
        size_t(self.numel()) * self.element_size() == self.storage().nbytes()) {
      auto value = virtual_value_of(self);
      if (value && value->rows && value->rows->npu && value->sizes.size() == 4 &&
          value->storage_offset == 0 && value->dtype == self.dtype() &&
          value->sizes[0] * value->sizes[1] * value->sizes[2] * value->sizes[3] == self.numel()) {
        auto image = self.view(value->sizes);
        if (auto source = consumable_value_of(image)) {
          auto out = xdna_empty_like_layout(image);
          set_virtual_value(out, std::make_shared<XdnaVirtualValue>(*source));
          copy_route("attached","clone shares immutable image owner through whole reshape");
          return out.view(self.sizes());
        }
      }
    }
    // Fields and registered raw dW live in stamped pending readers, not
    // virtual_value. Record an identity read for the original write barrier
    // to preserve through its declared private rows; cloning neither submits
    // device work nor runs a CPU callback (including the raw computation).
    const auto registered_raw = [&]() {
      auto* allocation = xdna_allocation_of(self.storage().unsafeGetStorageImpl());
      if (!allocation) return false;
      std::shared_ptr<DeferredHostJob> reader;
      {
        std::lock_guard<std::mutex> lock(allocation->pending_mutex);
        reader = allocation->pending_host_write;
      }
      if (!reader) return false;
      std::shared_ptr<const RawDwDeviceValue> raw;
      {
        std::lock_guard<std::mutex> lock(reader->m);
        raw = std::dynamic_pointer_cast<const RawDwDeviceValue>(reader->value);
      }
      if (!raw || raw->gradient.values() != self.numel()) return false;
      std::optional<uint64_t> producer;
      {
        std::lock_guard<std::mutex> lock(raw->computation->m);
        const auto* known = std::get_if<deferred_jobs::Known>(&raw->computation->inputs);
        if (!known || known->jobs.size() != 1) return false;
        producer = known->jobs[0].producer;
      }
      return producer && adam_engine::bind_raw_dw_read(self, raw->gradient, *producer).has_value();
    };
    if (self.dim() >= 1 && self.numel() > 0 && self.scalar_type() == at::kBFloat16 &&
        !self.is_neg() && !self.is_conj() && self.storage_offset() == 0 &&
        size_t(self.numel()) == self.storage().nbytes() / self.element_size() &&
        self.storage().nbytes() % self.element_size() == 0 &&
        (adam_engine::whole_state_field_input(self) || registered_raw())) {
      auto image = self;
      if (self.dim() != 4) {
        int64_t channels = self.size(self.dim() - 1);
        if (self.dim() == 1) {
          channels = std::min<int64_t>(channels, 128);
          while (self.numel() % channels) --channels;
        }
        image = self.view({self.numel() / channels, channels, 1, 1});
      }
      auto out = xdna_empty_like_layout(image);
      auto value = std::make_shared<XdnaVirtualValue>();
      value->segments = {plain_segment(image)};
      set_virtual_value(out, std::move(value));
      copy_route("attached","clone registers state/raw dW identity reader");
      return out.view(self.sizes());
    }
  }
  if (lazy_debug() && is_xdna(self)) {  // step 7 census: a clone through the host
    const auto v = virtual_value_of(self);
    std::fprintf(stderr, "lazy clone %s on the host: %s\n", c10::str(self.sizes()).c_str(),
                 !self.is_contiguous() ? "not contiguous" : !v ? "no lazy value" : "not the value's view");
  }
  copy_route("decline",!self.is_contiguous() ? "clone source is noncontiguous" :
      !virtual_value_peek(self) ? "no compatible virtual clone owner" : "clone is not the exact virtual owner view");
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
    if (seg && seg->act == XdnaAct::None && seg->affine && self.is_contiguous()) {
      ScopedMappedCpu mapped_phase("aten::leaky_relu_backward.lazy");
      ensure_host_current(grad_output);
      auto out = xdna_empty_like_layout(self);
      TORCH_CHECK(out.is_contiguous(), "lazy leaky_relu_backward expects a contiguous result");
      const auto x=contiguous_segment_source(seg->source);
      xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
      xdna_leaky_backward_pw_bf16(
          static_cast<const uint16_t*>(grad_output.const_data_ptr()),
          static_cast<const uint16_t*>(x.const_data_ptr()),
          static_cast<uint16_t*>(out.mutable_data_ptr()),
          int(x.size(0)), int(x.size(1)), long(x.size(2) * x.size(3)),
          affine_data(*seg).first, affine_data(*seg).second, negative_slope.to<float>());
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
  auto bytes = [](const at::Tensor& t, const XdnaLazySegment* seg) -> at::Tensor {
    if (seg) return contiguous_segment_source(seg->source);
    sync_host(allocation_from_tensor(t));
    return t;
  };
  const auto a=bytes(self,sa), b=bytes(other,sb);
  // out is written: values that read it are written first (in-place add).
  auto* out_allocation = allocation_from_tensor(out);
  materialize_dependents(out_allocation);
  sync_host(out_allocation);
  auto params = [](const XdnaLazySegment* seg) {
    const auto [scale, shift] = seg ? affine_data(*seg) : std::pair<const float*, const float*>{};
    return std::make_tuple(scale, shift,
                           seg ? int(seg->act) : 0, seg ? seg->slope : 0.f);
  };
  const auto [as, ash, aact, aslope] = params(sa);
  const auto [bs, bsh, bact, bslope] = params(sb);
  xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
  xdna_add_pw_bf16(
      static_cast<const uint16_t*>(a.const_data_ptr()), as, ash, aact, aslope,
      static_cast<const uint16_t*>(b.const_data_ptr()), bs, bsh, bact, bslope,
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
    retire_observed_device_value(allocation);
    set_virtual_value(self, std::make_shared<XdnaVirtualValue>(*virtual_value_of(sum)));
    return self;
  }
  if (mixed_rows_add(other, self, alpha, &self).defined()) return self;
  if (auto v = lazy_add_operands(self, other, alpha)) {
    add_lazy_into(self, self, other, *v);
    return self;
  }
  if(self.scalar_type()==at::kLong && self.dim()==0)
    record_host_placement("aten::add_ host: unrecognized int64 scalar increment");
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
  auto self_cpu = cpu_readonly(self);
  auto other_cpu = cpu_readonly(other);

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
  auto self_cpu = cpu_readonly(self);
  auto other_cpu = cpu_readonly(other);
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
  auto self_cpu = cpu_readonly(self);
  auto other_cpu = cpu_readonly(other);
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
  auto self_cpu = cpu_readonly(self);
  auto other_cpu = cpu_readonly(other);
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
  auto self_cpu = cpu_readonly(self);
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
  auto self_cpu = cpu_readonly(self);
  auto tensor1_cpu = cpu_readonly(tensor1);
  auto tensor2_cpu = cpu_readonly(tensor2);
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
  auto self_cpu = cpu_readonly(self);
  auto tensor1_cpu = cpu_readonly(tensor1);
  auto tensor2_cpu = cpu_readonly(tensor2);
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
  auto self_cpu = cpu_readonly(self);
  auto end_cpu = cpu_readonly(end);
  auto out_cpu = cpu_alias(out);
  at::_ops::lerp_Scalar_out::call(self_cpu, end_cpu, weight, out_cpu);
  mark_host_dirty(out);
  return out;
}

// torch's abs (not a structured op) hands abs.out an empty output that the
// kernel resizes, and the lazy graph never records a resizing op: abs (an L1
// loss) then ran eagerly, off the planner. A same-shape output records it.
// Complex abs returns a real dtype: torch's composite keeps that case.
at::Tensor abs_xdna(const at::Tensor& self) {
  if (self.is_complex()) return at::native::abs(self);
  auto out = at::empty_like(self, at::MemoryFormat::Preserve);
  at::_ops::abs_out::call(self, out);
  return out;
}

// Dropout as a recorded product (torch tags native_dropout random, so the lazy
// graph ran it eagerly: a flush that split the forward from its backward, and
// a planner without the backward cannot plan the forward's activation copies
// for the dW, vgg11). The mask is drawn as the CPU fallback drew it: torch's
// CPU kernel on a zero tensor of the same shape and dtype takes the same random
// numbers (bernoulli of empty_like(input), checked on torch 2.14.1). Its
// output is input * (mask.to(dtype) * scale), the scale rounded to the dtype
// once (bit-equal to the CPU kernel for p 0.1 .. 0.7): one recorded product
// with an outside operand. Other cases keep the CPU computation.
std::tuple<at::Tensor, at::Tensor> native_dropout_xdna(const at::Tensor& input, double p, std::optional<bool> train) {
  if (!train.value_or(true) || input.numel() == 0 || input.scalar_type() != at::kBFloat16) {
    auto r = at::native_dropout(input.cpu(), p, train);
    return {std::get<0>(r).to(input.device()), std::get<1>(r).to(input.device())};
  }
  const auto mask = std::get<1>(at::native_dropout(at::zeros(input.sizes(), input.options().device(at::kCPU)), p, train));
  const double scale = 1. - p == 0 ? 0. : 1. / (1. - p);
  const auto scaled = mask.to(input.scalar_type()).mul(scale).to(input.device());
  return {at::mul(input, scaled), mask.to(input.device())};
}

// Its backward as recorded products too: torch's CPU kernel computes
// grad * mask * scale, and (grad * mask.to(dtype)) * scale gives the same
// bits (an exact 0 / 1 product keeping signs, then one rounding of the scalar
// product; checked on torch 2.14.1 for scales 2, 1/0.9, 1/0.3, 1/0.7). The
// planner keeps a scalar product it cannot round like torch on the host.
at::Tensor native_dropout_backward_xdna(const at::Tensor& grad, const at::Tensor& mask, double scale) {
  if (grad.scalar_type() != at::kBFloat16 || mask.scalar_type() != at::kBool || grad.sizes() != mask.sizes()) {
    return at::native_dropout_backward(grad.cpu(), mask.cpu(), scale).to(grad.device());
  }
  return at::mul(at::mul(grad, mask.to(grad.scalar_type())), scale);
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
  auto self_cpu = cpu_readonly(self);
  auto other_cpu = cpu_readonly(other);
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

at::Tensor log_softmax_xdna(const at::Tensor& self,int64_t dim,bool half_to_float) {
  return at::native::call_fallback_fn<&xdna_cpu_fallback,at::_ops::_log_softmax>::call(self,dim,half_to_float);
}
at::Tensor log_softmax_backward_xdna(const at::Tensor& grad,const at::Tensor& output,int64_t dim,at::ScalarType dtype) {
  return at::native::call_fallback_fn<&xdna_cpu_fallback,at::_ops::_log_softmax_backward_data>::call(grad,output,dim,dtype);
}
std::tuple<at::Tensor,at::Tensor> nll_forward_xdna(const at::Tensor& self,const at::Tensor& target,
    const std::optional<at::Tensor>& weight,int64_t reduction,c10::SymInt ignore) {
  return at::native::call_fallback_fn_symint<&xdna_cpu_fallback,at::_ops::nll_loss_forward>::call(self,target,weight,reduction,ignore);
}
at::Tensor nll_backward_xdna(const at::Tensor& grad,const at::Tensor& self,const at::Tensor& target,
    const std::optional<at::Tensor>& weight,int64_t reduction,c10::SymInt ignore,const at::Tensor& total_weight) {
  return at::native::call_fallback_fn_symint<&xdna_cpu_fallback,at::_ops::nll_loss_backward>::call(
      grad,self,target,weight,reduction,ignore,total_weight);
}

// Retain the framework composite conversion when a cast is not selected.
at::Tensor to_copy_xdna(const at::Tensor& self, std::optional<at::ScalarType> dtype,
    std::optional<at::Layout> layout, std::optional<at::Device> device,
    std::optional<bool> pin_memory, bool non_blocking, std::optional<at::MemoryFormat> memory_format) {
  return at::native::_to_copy(self,dtype,layout,device,pin_memory,non_blocking,memory_format);
}

// Keep the backward as its own original graph event; unselected work falls back.
at::Tensor mse_loss_backward_xdna(
    const at::Tensor& gradient, const at::Tensor& self,
    const at::Tensor& target, int64_t reduction) {
  return at::native::call_fallback_fn<&xdna_cpu_fallback,at::_ops::mse_loss_backward>::call(
      gradient,self,target,reduction);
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
  copy_route("attached","lazy channel cat segments");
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

at::Tensor adaptive_average_xdna(const at::Tensor& self,c10::SymIntArrayRef output_size) {
  return at::native::call_fallback_fn_symint<&xdna_cpu_fallback,at::_ops::_adaptive_avg_pool2d>::call(self,output_size);
}
at::Tensor adaptive_average_backward_xdna(const at::Tensor& gradient,const at::Tensor& self) {
  return at::native::call_fallback_fn<&xdna_cpu_fallback,at::_ops::_adaptive_avg_pool2d_backward>::call(gradient,self);
}

at::Tensor mean_xdna(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  if (auto out = fused_full_reduction(self, dtype, true)) return *out;
  return at::native::call_fallback_fn<&xdna_cpu_fallback, at::_ops::mean>::call(self, dtype);
}

bool try_device_cat(const at::ITensorListRef& tensors,const at::Tensor& out,int64_t dim) {
  const auto decline=[](const char* why){copy_route("decline",why);return false;};
  if(out.scalar_type()!=at::kBFloat16 || !out.is_contiguous() || !out.numel())return decline("cat output is not nonempty contiguous BF16");
  constexpr uint64_t region=uint64_t(1)<<28;
  constexpr size_t sources_per_stream=8;
  struct Source {
    at::Tensor tensor;
    XdnaAllocation* allocation;
    allocation_version::Stamp stamp;
    std::shared_ptr<XdnaVirtualValue> value, rows;
    at::Tensor base;
    allocation_version::Stamp base_stamp;
    std::optional<uint32_t> slope;
    ShimBo* bo;
    uint64_t offset,width,stride,bytes;
  };
  std::vector<Source> sources;
  int64_t rows=1,inner=1;
  for(int64_t d=0;d<dim;++d) rows=adam_layout::layout_product(rows,out.size(d));
  for(int64_t d=dim+1;d<out.dim();++d) inner=adam_layout::layout_product(inner,out.size(d));
  const uint64_t pitch=uint64_t(adam_layout::layout_product(adam_layout::layout_product(out.size(dim),inner),2));
  if(!rows || !pitch || pitch>region)return decline("cat row geometry exceeds 256 MiB relocation window or is empty");
  const auto dst_bytes=(uint64_t(out.numel())+1)/2*4;
  auto* destination=allocation_from_tensor(out);
  if(!destination || !destination->bo || dst_bytes>destination->bytes)return false;
  for(const auto& t:tensors) {
    if(!t.numel())continue;
    if(!is_xdna(t) || t.scalar_type()!=at::kBFloat16 || !t.is_contiguous() || t.is_neg() || t.is_conj() ||
       t.storage_offset()<0)return false;
    auto* a=allocation_from_tensor(t);
    if(!a || !a->bo || a==destination || a->bo==destination->bo || a->pending_value.load(std::memory_order_acquire))
      return decline("cat input has no independent ready BO");
    { std::lock_guard<std::mutex> lock(a->pending_mutex); if(a->pending_host_write)return decline("cat input has pending host write"); }
    const auto width=uint64_t(t.numel()/rows)*2;
    auto offset=uint64_t(t.storage_offset())*2, stride=width, bytes=uint64_t(a->bytes);
    auto* owner=a->bo;
    const auto value=virtual_value_of(t);
    auto v=value;
    auto base_tensor=t;
    auto* base_allocation=a;
    std::optional<uint32_t> slope;
    if(value && cat_gather::owner(*value)==cat_gather::Owner::PendingTransform) {
      const auto* seg=single_segment(value.get());
      if(value->composite!=XdnaVirtualValue::Composite::None || !seg || seg->affine || seg->dx || seg->dy ||
          seg->act!=XdnaAct::Leaky || !std::isfinite(seg->slope) || value->storage_offset || t.storage_offset() ||
          t.sizes().vec()!=value->sizes || t.strides().vec()!=value->strides || !is_xdna(seg->source) ||
          !seg->source.sizes().equals(t.sizes()) || !seg->source.is_contiguous() || seg->source.storage_offset() ||
          seg->source.scalar_type()!=at::kBFloat16 || seg->source.is_neg() || seg->source.is_conj()) {
        copy_route("decline",value->composite!=XdnaVirtualValue::Composite::None ? "cat input has a pending composite" :
                              seg && seg->affine ? "cat input has a pending affine/BN segment" :
                              "cat input is not a single same-view finite-slope LeakyReLU segment");
        if(lazy_debug())std::fprintf(stderr,"lazy cat: host fallback: pending value is not a single same-view finite-slope LeakyReLU\n");
        return false;
      }
      base_tensor=seg->source;
      base_allocation=allocation_from_tensor(base_tensor);
      if(!base_allocation || !base_allocation->bo || base_allocation->pending_value.load(std::memory_order_acquire))return false;
      {std::lock_guard<std::mutex> lock(base_allocation->pending_mutex); if(base_allocation->pending_host_write)return false;}
      TORCH_CHECK(base_allocation->write_epoch.load()==seg->source_epoch,"pending LeakyReLU cat source is stale");
      v=virtual_value_peek(base_tensor);
      offset=0;bytes=base_allocation->bytes;owner=base_allocation->bo;
      uint32_t bits;
      std::memcpy(&bits,&seg->slope,sizeof(bits));
      slope=bits;
    }
    if(v) {
      if(cat_gather::owner(*v)!=cat_gather::Owner::FinishedRows)return decline("cat base is not finished device rows");
      const auto& r=v->rows;
      if(dim!=1 || !r->npu || !r->npu->bo || !r->buffer || !r->base || !r->npu->ptr ||
         v->storage_offset || t.storage_offset() || v->sizes.size()!=4 ||
         v->sizes[0]!=rows || !v->dtype.Match<c10::BFloat16>() ||
         r->strips!=1 || (r->row_stride!=64 && r->row_stride!=128))return false;
      const auto c=v->sizes[1],h=v->sizes[2],w=v->sizes[3];
      if(c<=0 || h<=0 || w<=0 || (h*w>1 && w%2) || uint64_t(c*h*w)!=width/2 ||
          v->strides!=std::vector<int64_t>{c*h*w,h*w,w,1} || r->wp!=w+2 ||
          r->rows!=rows*(h+2)*(w+2) ||
          (c>r->row_stride && (h*w==1 || r->row_stride!=128 || r->block_stride/128<r->rows)) ||
          (t.dim()!=2 && t.sizes().vec()!=v->sizes))return decline("cat raster grid, channel planes or whole-view geometry does not match");
      const auto base=reinterpret_cast<uintptr_t>(r->base), root=reinterpret_cast<uintptr_t>(r->npu->ptr);
      if(base<root || (base-root)%4)return false;
      offset=base-root;stride=uint64_t(r->row_stride)*uint64_t((h+2)*(w+2))*2;bytes=r->npu->bytes;owner=r->npu->bo;
      if(owner==destination->bo)return false;
    }
    if(!width || offset>=bytes || owner==destination->bo)return false;
    if(!v || (v->sizes[2]==1 && v->sizes[3]==1))
      if(width>bytes-offset || uint64_t(rows-1)>(bytes-offset-width)/stride)return false;
    sources.push_back({t,a,allocation_stamp(*a),value,v,base_tensor,allocation_stamp(*base_allocation),slope,
                       owner,offset,width,stride,bytes});
  }
  if(sources.empty())return decline("cat has no nonempty sources");
  const auto service=program_compiler_service();
  if(!service)return decline("cat has no program compiler service");
  const auto& catalogue=program_stream::catalogue();
  chain_exec::StreamList streams;
  std::vector<chain_exec::Targets> targets;
  uint64_t start=0;
  const bool spatial=std::any_of(sources.begin(),sources.end(),[](const Source& s) {
    return s.slope || (s.rows && (s.rows->sizes[2]!=1 || s.rows->sizes[3]!=1));
  });
  const bool aligned=!((pitch)%4) && std::all_of(sources.begin(),sources.end(),[](const Source& s) {
    return !s.rows && s.stride==s.width && !((s.offset|s.width)%4);
  });
  if(spatial) {
    // A channel band whose spatial innermost dimension is even owns whole
    // output words. The two halves address consecutive raster pixels, not
    // neighbouring channels. Each block has its own checked BO window.
    if(pitch%4 || dst_bytes>region)return false;
    for(const auto& s:sources) {
      if(s.width%4)return false;
      const auto add=[&](uint64_t base,int64_t words,int64_t lane_step,int64_t at,
                         const std::vector<std::array<int64_t,3>>& axes)->bool {
        if(base%4 || base>=s.bytes)return false;
        uint64_t end=uint64_t(lane_step)+uint64_t(words-1)*2*uint64_t(lane_step);
        for(const auto& axis:axes)end+=uint64_t(axis[0]-1)*uint64_t(axis[1]);
        const auto extent=(end/2+1)*4;
        if(extent>region || extent>s.bytes-base)return false;
        std::string geometry=s.slope?"l,"+std::to_string(*s.slope):"a";
        for(const int64_t v:{int64_t(extent/4),int64_t(extent/4),int64_t(dst_bytes/4),int64_t(0),lane_step,at})
          geometry+=","+std::to_string(v);
        for(const auto& axis:axes)
          for(const auto v:{axis[0],axis[1],axis[1],axis[2]})geometry+=","+std::to_string(v);
        for(const auto v:{words,2*lane_step,2*lane_step,int64_t(1)})geometry+=","+std::to_string(v);
        auto key=geometry;  // submission key omits the compiler prefix
        std::replace(key.begin(),key.end(),',','_');
        streams.push_back({"halfword_copy",catalogue.submission_key("halfword_copy",key),"--halfword-copy "+geometry,{}});
        targets.push_back({{0,{{s.bo,base}}},{1,{{s.bo,base}}},{2,{{destination->bo,0}}}});
        return true;
      };
      if(s.rows && (s.rows->sizes[2]!=1 || s.rows->sizes[3]!=1)) {
        const auto& r=*s.rows->rows;
        const auto c=s.rows->sizes[1],h=s.rows->sizes[2],w=s.rows->sizes[3];
        for(int64_t plane=0;plane*r.row_stride<c;++plane) {
          const auto channels=std::min(r.row_stride,c-plane*r.row_stride);
          const auto dest=int64_t(start/4)+plane*r.row_stride*h*w/2;
          if(!add(s.offset+uint64_t(plane)*uint64_t(r.block_stride)*2,w/2,r.row_stride,dest,
                 {{rows,int64_t(s.stride/2),int64_t(pitch/4)}, {channels,1,h*w/2}, {h,r.wp*r.row_stride,w/2}}))return false;
        }
      } else if(s.rows || !add(s.offset,int64_t(s.width/4),1,int64_t(start/4),
                               {{rows,int64_t(s.stride/2),int64_t(pitch/4)}}))return false;
      start+=s.width;
    }
  } else if(!aligned) {
    // Partition each output row into full words. A crossing word reads
    // directly from the two source owners; it never merges through output.
    if(dst_bytes>region)return false;
    const auto bind_source=[](const Source& s)->chain_exec::Target {return {s.bo,s.offset&~uint64_t(3)};};
    const auto length=[rows](const Source& s)->int64_t {
      const auto n=uint64_t(rows-1)*s.stride+s.width+s.offset%4;
      return int64_t((n+3)&~uint64_t(3));
    };
    for(const auto& s:sources)
      if(uint64_t(length(s))>region || uint64_t(length(s))>s.bytes-bind_source(s).off)return false;
    const auto append=[&](const Source& a,const Source* b,int64_t x,int64_t y,int64_t at,
                          int64_t count,int64_t words,int64_t ar,int64_t br,int64_t dr) {
      std::string geometry="a";
      for(int64_t v:{length(a)/4,b?length(*b)/4:1,int64_t(dst_bytes/4),x,y,at,count,ar,br,dr,
                     words,int64_t(2),b?int64_t(2):0,int64_t(1)})geometry+=","+std::to_string(v);
      auto key=geometry;  // submission key omits the compiler prefix
      std::replace(key.begin(),key.end(),',','_');
      streams.push_back({"halfword_copy",catalogue.submission_key("halfword_copy",key),"--halfword-copy "+geometry,{}});
      chain_exec::Targets bound{{0,{bind_source(a)}},{2,{{destination->bo,0}}}};
      if(b)bound[1]={bind_source(*b)};
      targets.push_back(std::move(bound));
    };
    const auto row_pitch=int64_t(pitch/2);
    const int64_t parity=(row_pitch&1)?2:1;
    for(size_t i=0;i<sources.size();++i) {
      const auto& s=sources[i];
      const auto w=int64_t(s.width/2), sa=int64_t(s.offset%4/2), ss=int64_t(s.stride/2);
      for(int64_t phase=0;phase<std::min(rows,parity);++phase) {
        const auto da=int64_t(start/2)+phase*row_pitch;
        const auto lead=da%2, tail=(da+w)%2;
        const auto count=(rows-phase+parity-1)/parity;
        if(w>lead+tail) {
          const auto x=sa+phase*ss+lead;
          append(s,&s,x,x+1,(da+lead)/2,count,(w-lead-tail)/2,parity*ss,parity*ss,parity*row_pitch/2);
        }
        if(tail) {
          const bool crosses_row=i+1==sources.size();
          const auto& next=crosses_row?sources.front():sources[i+1];
          const auto ns=int64_t(next.stride/2), next_row=phase+int64_t(crosses_row);
          const auto last=phase+(count-1)*parity;
          const bool spare=crosses_row && last==rows-1;
          if(count>int64_t(spare))
            append(s,&next,sa+phase*ss+w-1,int64_t(next.offset%4/2)+next_row*ns,(da+w-1)/2,
                   count-int64_t(spare),1,parity*ss,parity*ns,parity*row_pitch/2);
          if(spare) append(s,nullptr,sa+last*ss+w-1,-1,(int64_t(start/2)+last*row_pitch+w-1)/2,1,1,0,0,0);
        }
      }
      start+=s.width;
    }
  } else for(size_t first=0;first<sources.size();first+=sources_per_stream) {
    const auto end=std::min(sources.size(),first+sources_per_stream);
    const auto cap=region/pitch;
    for(uint64_t r=0;r<uint64_t(rows);r+=cap) {
      const auto n=std::min(cap,uint64_t(rows)-r);
      std::string geometry="cat,"+std::to_string(n)+","+std::to_string(pitch)+","+std::to_string(start);
      chain_exec::Targets binding{{2,{{destination->bo,r*pitch}}}};
      for(size_t i=first;i<end;++i) {
        const auto& src=sources[i];
        geometry+=","+std::to_string(src.width);
        binding[0].push_back({src.allocation->bo,src.offset+r*src.width});
      }
      const auto key="rowcopy_"+parameter_matrix::compact_key(geometry);
      streams.push_back({"copy",catalogue.submission_key("copy",key),"--row-copy "+geometry,{}});
      targets.push_back(std::move(binding));
    }
    for(size_t i=first;i<end;++i) start+=sources[i].width;
  }
  TORCH_CHECK(start==pitch,"compact cat bands differ from the output pitch");
  const auto plan=service->prepare_images({catalogue.select(streams.front()).needs},catalogue);
  const auto* ready=std::get_if<program_partition::Ready>(&plan.choice.result);
  if(!ready || ready->programs.size()!=1)return false;
  const auto& canonical=plan.choice.candidates.at(ready->programs.front()).identity;
  const auto& image=plan.cached.at(canonical);
  const auto& built=std::get<program_outcome::Image>(image.outcome.result);
  const program_selection::Program selected{canonical,image,
      program_kernel::Identity::compiled((image.directory/"program.xclbin").string(),image.outcome.source_identity,
                                         image.outcome.request_identity,built.static_identity)};
  auto* program=selected_chain_program(selected,streams);
  for(const auto& source:sources) {
    if(source.rows)flush_for_npu_read(*source.rows->rows->npu,"cat raster source");
    else ensure_device_current(source.base);
    auto* base=allocation_from_tensor(source.base);
    TORCH_CHECK(base && allocation_matches(source.base_stamp,*base) && virtual_value_peek(source.base)==source.rows &&
                allocation_from_tensor(source.tensor)==source.allocation && virtual_value_peek(source.tensor)==source.value &&
                allocation_matches(source.stamp,*source.allocation),"cat source or pending transform changed before dispatch");
  }
  prepare_npu_output(out);
  auto scratch=acquire_npu_out_fresh(4096);
  chain_exec::submit(*program,streams,targets,scratch->bo,"npu_compact_cat");
  copy_route("npu",aligned ? "copy (compact cat)" : "halfword_copy (word assembly)");
  mark_device_dirty(out);
  return true;
}

at::Tensor cat_xdna(
    const at::ITensorListRef& tensors,
    int64_t dim) {
  // A directly fusible activation may materialize with the cat itself.
  // All other pending transforms keep the existing attached-consumer route.
  const bool try_leaky=std::any_of(tensors.begin(),tensors.end(),[](const at::Tensor& input) {
    const auto value=virtual_value_peek(input);
    const auto* s=single_segment(value.get());
    return s && !s->affine && !s->dx && !s->dy && s->act==XdnaAct::Leaky && std::isfinite(s->slope);
  });
  if (!try_leaky) if (auto out = lazy_cat(tensors, dim); out.defined()) return out;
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
  // sources when it is reduced or observed. Mixed-plane batches retain an
  // explicit checked partition; write_composite_into's plane optimization
  // remains restricted, with its existing per-batch observer copy otherwise.
  if (fast_cat && ndim == 2 && dim == 1 && dtype == at::ScalarType::BFloat16) {
    const int64_t total = out.size(1);
    auto lazy_flat = [&](const at::Tensor& t) -> std::shared_ptr<XdnaVirtualValue> {
      auto v = virtual_value_of(t);
      if (!v || v->sizes.size() != 4 || v->sizes[0] != t.size(0) || t.storage_offset() != v->storage_offset ||
          v->strides != std::vector<int64_t>{v->sizes[1] * v->sizes[2] * v->sizes[3], v->sizes[2] * v->sizes[3],
                                             v->sizes[3], 1} ||
          v->dtype != t.dtype()) {
        return nullptr;
      }
      const int64_t hw = v->sizes[2] * v->sizes[3];
      if (v->sizes[1] * hw != t.size(1)) return nullptr;
      return v;
    };
    bool any = false;
    for (const auto& t : tensors) any = any || lazy_flat(t) != nullptr;
    if (any) {
      // Lazy: a reduction or elementwise chain reads the pieces (run_ew).
      auto value = std::make_shared<XdnaVirtualValue>();
      value->composite = Composite::FlatCat;
      for (const auto& t : tensors) {
        auto v = lazy_flat(t);
        auto piece = v ? t.as_strided(v->sizes, v->strides, v->storage_offset)
                       : t.view({t.size(0), t.size(1), 1, 1});
        value->operands.push_back(operand_of(piece));
      }
      std::vector<std::array<int64_t,4>> shapes;
      for(const auto& part:value->operands) {
        const auto& shape=part.source;
        shapes.push_back({shape.size(0),shape.size(1),shape.size(2),shape.size(3)});
      }
      const flat_composite::Layout layout{std::move(shapes)};
      TORCH_CHECK(layout.batch==out.size(0) && layout.row==total,"flat cat partition differs from its logical root");
      // Mixed-grid pieces need not start/end on each other's HW planes.
      // The root carries explicit per-batch partitions. The CPU observer's
      // existing non-plane copy remains the fallback, not an internal bridge.
      set_lazy_out(out, std::move(value));
      copy_route("attached","flat cat composite");
      return out;
    }
  }
  if(fast_cat && try_device_cat(tensors,out,dim))return out;
  if (try_leaky) if (auto attached=lazy_cat(tensors,dim); attached.defined()) return attached;
  ScopedMappedCpu mapped_phase("aten::cat");
  record_host_placement("aten::cat host: contiguous or strided CPU copy");
  copy_route("mapped_cpu",fast_cat ? "no standalone or attached cat route; see decline entries" :
                                      "input or output is not contiguous");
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
      const auto [scale, shift] = x->seg ? affine_data(*x->seg) : std::pair<const float*, const float*>{};
      const int act = x->seg ? int(x->seg->act) : 0;
      const float slope = x->seg ? x->seg->slope : 0.f;
      xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
      xdna_rows_maxpool2x2_bf16(&gi, &rx, scale, shift, act, slope, &go, 0, &ry,
                                nullptr, nullptr, nullptr);
      g_lazy_consumed.fetch_add(1, std::memory_order_relaxed);
      auto idx = empty_memory_format({c10::SymInt(B), c10::SymInt(C), c10::SymInt(H / 2), c10::SymInt(W / 2)},
                                     at::ScalarType::Long, at::Layout::Strided, c10::Device(kXdnaType, 0),
                                     false, at::MemoryFormat::Contiguous);
      auto* ip = static_cast<int64_t*>(cpu_alias_unchecked(idx).data_ptr());
      // The job keeps the input's rows and pointwise alive (immutable).
      auto job = std::make_shared<DeferredHostJob>(
          [keep = x->keep, rows = x->rows, affine = x->seg ? x->seg->affine : nullptr,
           gi, go, rx, scale, shift, act, slope, ip]() {
            xdna_conv_set_threads(std::max(1, g_host_threads.load(std::memory_order_relaxed)));
            xdna_rows_maxpool2x2_bf16(&gi, &rx, scale, shift, act, slope, &go, 1,
                                      nullptr, ip, nullptr, nullptr);
          }, deferred_jobs::Known{});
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
  // No device index owner survived selection. Matched maxima may differ
  // from supplied (or mutated) indices even for a nonoverlapping 2x2 pool.
  ScopedMappedCpu mapped_phase("aten::max_pool2d_with_indices_backward");
  const auto host_indices=cpu_readonly(indices);
  if (host_indices.scalar_type()==at::kLong && self.dim()>=2 && host_indices.numel()) {
    const auto flat=host_indices.contiguous();
    const int64_t plane=self.size(-2)*self.size(-1);
    const auto* p=flat.const_data_ptr<int64_t>();
    // The CPU scatter checks only -1 and otherwise writes without a range check.
    TORCH_CHECK(std::all_of(p,p+flat.numel(),[&](int64_t i){return i>=-1 && i<plane;}),
                "max_pool backward index outside input plane, PyTorch behaviour undefined");
  }
  const auto host_grad=cpu_readonly(grad_output);
  const auto host_self=cpu_readonly(self);
  AdoptHostAllocations adopt;
  return adopt_or_copy(at::_ops::max_pool2d_with_indices_backward::call(
      host_grad, host_self, kernel_size, stride, padding, dilation, ceil_mode,host_indices));
}

at::Tensor upsample_nearest2d_xdna(
    const at::Tensor& self,
    c10::SymIntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  if (auto out = lazy_upsample2x(self, output_size, scales_h, scales_w); out.defined()) {
    copy_route("attached", "nearest-2x virtual source");
    return out;
  }
  record_host_placement("aten::upsample_nearest2d host: CPU interpolation");
  copy_route("mapped_cpu", "no virtual nearest-2x source");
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
std::optional<uint64_t> running_deferred_sequence();
void read_deferred_bn_sums(XdnaChannelStats& stats, size_t channels);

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
  const bool published_running = has_rm && has_rv && stats && stats->running_published_owner &&
      stats->running_published_owner == running_deferred_sequence() &&
      allocation_matches(stats->running_published_stamps[0], *allocation_from_tensor(*running_mean)) &&
      allocation_matches(stats->running_published_stamps[1], *allocation_from_tensor(*running_var));
  if (stats && (!has_rm || published_running) && stats->coef_owner && stats->coef_owner == running_deferred_sequence() &&
      stats->exact_coef && stats->coef_saves[0].defined() && stats->coef_saves[1].defined() &&
      !stats->coef_affine.empty() && rows_of(input)) {
    auto out = xdna_empty_like_layout(input);
    if (!out.is_contiguous()) return std::nullopt;
    const size_t channels = size_t(input.size(1));
    auto mean = std::move(stats->coef_saves[0]), invstd = std::move(stats->coef_saves[1]);
    auto exact = std::make_shared<XdnaChannelStats>();
    exact->exact_coef = stats->exact_coef;
    exact->coef_invstd_stamp = allocation_stamp(*allocation_from_tensor(invstd));
    attach_channel_stats(mean, std::move(exact));
    auto value = std::make_shared<XdnaVirtualValue>();
    value->segments.push_back(plain_segment(input));
    value->segments[0].affine = std::make_shared<XdnaAffine>(
        XdnaAffine::Device{stats->coef_affine, channels, stats->coef_width},
        XdnaAffine::BatchNormSource{weight.value_or(at::Tensor{}), bias.value_or(at::Tensor{}), stats->coef_epilogues});
    set_virtual_value(out, std::move(value));
    g_bn_device_saved_pairs.fetch_add(1, std::memory_order_relaxed);
    if (published_running) g_bn_device_running_updates.fetch_add(1, std::memory_order_relaxed);
    return std::make_tuple(std::move(out), std::move(mean), std::move(invstd));
  }
  if (stats && stats->sum.empty() && !stats->deferred_sums.empty()) read_deferred_bn_sums(*stats, size_t(input.size(1)));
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
  // Weight and bias stay unread here (XdnaAffine): the running statistics
  // are host buffers, the parameters the optimizer's.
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

  // The affine (alpha = invstd * weight, beta = bias - mean * alpha) folds
  // only for a host reader. Its parameters' writes fold it first.
  XdnaAffine::BatchNorm folded;
  folded.mean = std::move(mean);
  folded.invstd = std::move(invstd);
  const auto parameter = [](const std::optional<at::Tensor>& t, at::Tensor& to,
                            std::optional<allocation_version::Stamp>& version) {
    if (!t.has_value() || !t->defined()) return;
    to = *t;
    version = allocation_stamp(*allocation_from_tensor(to));
  };
  parameter(weight, folded.weight, folded.weight_version);
  parameter(bias, folded.bias, folded.bias_version);
  std::shared_ptr<XdnaAffine> affine;
  if (coef && !stats->coef_affine.empty()) {
    // Retain this forward's actual affine, not mutable parameter fields. An
    // optimizer write then needs no host fold to preserve a delayed reader.
    affine = std::make_shared<XdnaAffine>(
        XdnaAffine::Device{stats->coef_affine, size_t(C), stats->coef_width},
        XdnaAffine::BatchNormSource{folded.weight, folded.bias, stats->coef_epilogues});
  } else {
    affine = std::make_shared<XdnaAffine>(std::move(folded), std::vector<bn_epilogue::Write>{});
    for (const auto* t : {weight ? &*weight : nullptr, bias ? &*bias : nullptr}) {
      if (!t || !t->defined()) continue;
      auto* allocation = allocation_from_tensor(*t);
      std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
      allocation->affine_readers.remove_if([](const auto& w) { return w.expired(); });
      allocation->affine_readers.push_back(affine);
    }
  }
  auto value = std::make_shared<XdnaVirtualValue>();
  value->segments.push_back(plain_segment(input));
  value->segments[0].affine = std::move(affine);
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
at::Tensor im2col_input(const at::Tensor& input,int64_t K,
                          c10::SymIntArrayRef stride,c10::SymIntArrayRef padding) {
  if(g_npu_mode.load(std::memory_order_relaxed)>0 && stride.size()==2 && stride[0]==stride[1] &&
     padding.size()==2 && padding[0]==padding[1] && input.dim()==4)
    if(const auto* reason=conv_input_geometry::stride_family_gap(input.size(2),input.size(3),K,
            stride[0].expect_int(),padding[0].expect_int(),1))
      TORCH_CHECK(false,"XDNA missing coverage: convolution forward ",reason," would require host im2col for ",input.sizes());
  record_host_placement("aten::convolution host: im2col input transform");
  ScopedMappedCpu phase("aten::convolution.im2col");
  ensure_host_current(input);
  const int64_t B = input.size(0), C = input.size(1);
  const int64_t s0 = stride[0].expect_int(), s1 = stride[1].expect_int();
  const int64_t p0 = padding[0].expect_int(), p1 = padding[1].expect_int();
  const int64_t Ho = (input.size(2) + 2 * p0 - K) / s0 + 1, Wo = (input.size(3) + 2 * p1 - K) / s1 + 1;
  // Temporary transformed inputs must not inherit a tensor-address cache
  // identity. Parameter data is prepared separately, only for a host consumer.
  c10::InferenceMode no_cache;
  auto cols = xdna_empty_like_shape({c10::SymInt(B), c10::SymInt(C * K * K), c10::SymInt(Ho), c10::SymInt(Wo)},
                                    input.scalar_type());
  cpu_alias(cols).view({B, C * K * K, Ho * Wo}).copy_(
      at::im2col(cpu_alias(input).contiguous(), {K, K}, {1, 1}, {p0, p1}, {s0, s1}));
  mark_host_dirty(cols);
  return cols;
}


const char* conv_stride_family_gap(const at::Tensor& input, const at::Tensor& weight,
    c10::SymIntArrayRef stride, c10::SymIntArrayRef padding, c10::SymIntArrayRef dilation,
    bool transposed, const c10::SymInt& groups) {
  if(transposed || groups!=1 || input.dim()!=4 || weight.dim()!=4 || weight.size(2)!=weight.size(3) ||
     stride.size()!=2 || stride[0]!=stride[1] || padding.size()!=2 || padding[0]!=padding[1] ||
     dilation.size()!=2 || dilation[0]!=dilation[1]) return nullptr;
  return conv_input_geometry::stride_family_gap(input.size(2),input.size(3),weight.size(2),
      stride[0].expect_int(),padding[0].expect_int(),dilation[0].expect_int());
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
  // NPU convs run as plans (the chain executor; eager mode records a
  // one-node plan, LazyKernel). This backend function is the fallback of a
  // node the plan leaves to the host (no catalogue engine, a skipped chain):
  // the CPU (step 6: the per-op conv runtimes are gone).
  // TODO(coverage): the deleted per-op full-frame engines' shapes (B4 256->128
  // @ 292 / 584, 128->128 @ 146x141, their dX, 195->64 dX @ 584x564) run here
  // unless the window catalogue takes them. Add catalogue engines for them
  // (plan file: "Open coverage"); revisit before the speed work or any
  // full-frame run.
  if(g_npu_mode.load(std::memory_order_relaxed)>0)
    if(const auto* reason=conv_stride_family_gap(input,weight,stride,padding,dilation,transposed,groups))
      TORCH_CHECK(false,"XDNA missing coverage: convolution forward ",reason," has no resident route for ",input.sizes());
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
  const auto compute_start = std::chrono::steady_clock::now();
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
  record_conv_cpu_compute("aten::convolution_overrideable.cpu_forward", compute_start);
  return adopt_or_copy(out_cpu);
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
  c10::InferenceMode no_cache;  // see im2col_input
  auto out = xdna_empty_like_shape({c10::SymInt(B), c10::SymInt(4 * C), c10::SymInt(H / 2), c10::SymInt(W / 2)},
                                   x.scalar_type());
  cpu_alias(out).copy_(xc.view({B, C, H / 2, 2, W / 2, 2}).permute({0, 3, 5, 1, 2, 4}).reshape({B, 4 * C, H / 2, W / 2}));
  mark_host_dirty(out);
  return out;
}

// x's phase (0, 0) (B, C, ceil(H / 2), ceil(W / 2)): x[c] at (2 i, 2 j), all
// a 1x1 stride-2 conv reads (a host tensor).
at::Tensor phase00(const at::Tensor& x) {
  // Operand packing snapshots this real view before registration returns.
  // Keeping its strides also lets declared field conversion avoid a CPU copy.
  c10::InferenceMode no_cache;
  return x.slice(2,0,x.size(2),2).slice(3,0,x.size(3),2);
}

// dW transforms use existing producer rows, real source views or host
// compatibility operands before the native 3x3 computation: a 1x1 its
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
struct ConvBiasFallbackScope {
  const DeferredNode* node;
  std::function<at::Tensor()> call;
  std::function<at::Tensor(Conv3x3wDwJob&, const at::Tensor&)> ordered_leg;
};
thread_local ConvBiasFallbackScope* conv_bias_fallback = nullptr;

at::Tensor run_selected_conv_bias_fallback() {
  if (!conv_bias_fallback || conv_bias_fallback->node != g_lazy_running) return {};
  auto call = std::exchange(conv_bias_fallback->call, {});
  TORCH_INTERNAL_ASSERT(call, "conv bias fallback consumed twice at one event");
  return call();
}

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
  using namespace dw_operand_geometry;
  const int64_t K = weight.size(2), s = stride[0].expect_int(), pd = padding[0].expect_int();
  if (transposed && (output_padding.size() != 2 || output_padding[0] != 0 || output_padding[1] != 0)) return std::nullopt;
  auto shape = [](const at::Tensor& tensor) { return Shape{tensor.size(0), tensor.size(1), tensor.size(2), tensor.size(3)}; };
  const Request request{shape(input), shape(grad_output), shape(weight), s, pd, transposed};
  const auto* retained = planned_dw_operands(request);
  const auto choices = retained ? std::optional<Choices>{*retained}
                                : dw_operand_geometry::plan(request.input, request.gradient, request.weight, s, pd, transposed);
  if (!choices) return std::nullopt;
  auto selected = choices->primary;
  Conv3x3wDwInputs published;
  at::Tensor x3, dy3;
  if (std::holds_alternative<Center>(selected.transform)) { x3 = input; dy3 = grad_output; }
  else if (std::holds_alternative<Phase00>(selected.transform)) {
    // The forward's phase-(0,0) rows, else the original spatial read view.
    const auto pr = phase_rows_of(input);
    x3 = pr && pr->phase00.defined() && shape(pr->phase00) == selected.input ? pr->phase00 : phase00(input);
    dy3 = grad_output;
  }
  else if (std::holds_alternative<Columns>(selected.transform)) {
    // The publisher chooses whether reusable stem rows exist. Describing both
    // shapes does not run that publisher or make an absent tag mean no work.
    auto sr = stem_rows_of(input, K, s, pd);
    auto rows=sr ? conv_direct_input(sr->rows) : nullptr;
    if (rows && conv3x3w_strips(sr->rows.size(3)).s == 1) {
      if (!choices->stem || shape(sr->rows) != choices->stem->input) return std::nullopt;
      selected = *choices->stem;
      x3 = sr->rows;
      published.input=std::move(rows);
    }
    dy3 = grad_output;
  } else if (std::holds_alternative<Phases>(selected.transform)) {
    // The forward's phase run rows of the input (its four phases as channels,
    // phase_channels' order), read in place, else a host phase split.
    const auto pr = phase_rows_of(input);
    if (pr && pr->phases.defined() && shape(pr->phases) == selected.input) {
      x3 = pr->phases;
    } else if (pr && pr->phases.defined() && choices->padded && shape(pr->phases) == choices->padded->input) {
      selected = *choices->padded;
      x3 = pr->phases;
    } else if(input.is_contiguous() && !input.storage_offset() && input.storage().nbytes()==size_t(input.numel())*2) {
      const auto shift=conv_input_geometry::stem_shift(K,s,pd,input.size(1));
      // One group at shift zero is precisely the unpadded phase order;
      // the forward stem import has a zero tail in its 64-channel stripe.
      if(shift.first==-1 && shift.groups==1 && shift.channels==selected.input[1])
        if(auto stem=stem_rows_of(input,K,s,pd);stem && stem->rows.defined()) {
          const auto dimensions=shape(stem->rows);
          auto rows=conv_direct_input(stem->rows,true);
          if(dimensions[0]==selected.input[0] && dimensions[2]==selected.input[2] && dimensions[3]==selected.input[3] &&
             rows && rows->zero_channels && rows->zero_padding)
            published.input=std::move(rows);
        }
    }
    dy3 = grad_output;
  }
  else {
    // TransposedPhases: the dY's phases as the transposed dX's stage wrote
    // them (the backward phase run, attached to dY), read in place, else a
    // host phase split.
    const auto pr = phase_rows_of(grad_output);
    if (pr && pr->dw_compact) {
      const auto& rows = *pr->dw_compact;
      TORCH_CHECK(rows.row_stride == 64 && selected.input[1] == 12 && rows.wp == selected.input[3] + 2 &&
                      rows.zero_padding && rows.zero_channels,
                  "compact split: published rows do not cover the primary transposed dW input");
      published.input = pr->dw_compact;
    } else if (pr && pr->phases.defined() && shape(pr->phases) == selected.input) {
      x3 = pr->phases;
    } else if (pr && pr->phases.defined() && choices->padded && shape(pr->phases) == choices->padded->input) {
      selected = *choices->padded;
      x3 = pr->phases;
    }
    dy3 = input;
  }
  const auto input_type=x3.defined() ? x3.scalar_type() : (transposed ? grad_output : input).scalar_type();
  if (input_type!=at::kBFloat16 || dy3.scalar_type()!=at::kBFloat16) return std::nullopt;
  const Request effective{selected.input,selected.gradient,selected.weight,1,1,false};
  const auto* declared=planned_dw_geometry(effective);
  auto plan=declared ? std::optional<Conv3x3wDwPlan>{*declared} :
      dw_stream::geometry(effective.input,effective.gradient,effective.weight,false,conv3x3w_strips);
  if (!plan || !planned_dw_program()) return std::nullopt;
  const auto fields=prepare_dw_field_inputs(*plan,std::move(published));
  if (!fields.input && !x3.defined()) {
    record_host_placement("aten::convolution_backward_overrideable host: dW input transform");
    x3=std::holds_alternative<Columns>(selected.transform) ? im2col_input(input,K,stride,padding) :
        phase_channels(transposed ? grad_output : input);
  }
  TORCH_CHECK((fields.input || shape(x3)==selected.input) && (fields.gradient || shape(dy3)==selected.gradient),
              "transformed dW operands do not match their declared geometry");
  const DwOperands operands{dw_operand(x3,fields.input),dw_operand(dy3,fields.gradient)};
  auto rows=dw_slot->prepare_row_inputs(*plan,operands);
  dw_slot->describe_passes(*plan);
  const auto& wshape=selected.weight;
  auto gw3=xdna_empty_like_shape({c10::SymInt(wshape[0]),c10::SymInt(wshape[1]),c10::SymInt(wshape[2]),c10::SymInt(wshape[3])},
                                weight.scalar_type());
  auto captured=make_dw_job(*plan,operands,std::move(rows));
  dw_slot->pack_operands(operands,*plan,*captured);
  // Under TransposedPhases the kernel's second operand is the original X,
  // not grad_output. It cannot provide this side result.
  at::Tensor gb;
  if (output_mask[2] && !transposed) gb = attach_dw_bias(*captured, grad_output.size(1));
  if (output_mask[2] && transposed && conv_bias_fallback && conv_bias_fallback->node == g_lazy_running &&
      conv_bias_fallback->ordered_leg)
    gb = conv_bias_fallback->ordered_leg(*captured, grad_output);
  register_raw_dw(gw3,static_cast<uint16_t*>(cpu_alias(gw3).data_ptr()),dw_slot.get(),*plan,captured,gb);
  async_dw_maybe_kick();
  // The weight's dW from the 3x3 one (cpu tensors).
  const int64_t C = weight.size(1);  // a transposed conv's weight is (cin, cout, 4, 4): C = cout
  auto gw = xdna_empty_like_shape(weight.sym_sizes(), weight.scalar_type());
  auto dst = cpu_alias_unchecked(gw);
  auto job = std::make_shared<DeferredHostJob>([gw3, dst, transform = selected.transform, K, C, s, pd]() mutable {
    ensure_host_current(gw3);
    const auto src = cpu_alias(gw3);  // (co, ci, 3, 3)
    if (std::holds_alternative<StemRows>(transform)) {
      stem_shift_taps(K, s, pd, C, [&](int64_t ch0, int64_t ty, int64_t tx, int64_t ky, int64_t kx) {
        dst.select(3, kx).select(2, ky).copy_(src.narrow(1, ch0, C).select(3, tx).select(2, ty));
      });
    } else if (std::holds_alternative<Center>(transform) || std::holds_alternative<Phase00>(transform)) {
      dst.copy_(src.narrow(2, 1, 1).narrow(3, 1, 1));
    } else if (std::holds_alternative<Columns>(transform)) {
      dst.copy_(src.select(3, 1).select(2, 1).reshape(dst.sizes()));
    } else {
      // (co, ph C + c, ty, tx) -> (co, c, 2 ty - 1 + a, 2 tx - 1 + b), the
      // taps of R4 = {{1, 2}, {0, 1}} (conv3x3w.TAPS4).
      static constexpr int R4[2][2] = {{1, 2}, {0, 1}};
      const auto* padded = std::get_if<PaddedPhases>(&transform);
      const int64_t stride = padded ? padded->stride : C;
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
          const auto ph = src.narrow(1, (2 * a + b) * stride, C);
          for (int ty : R4[a])
            for (int tx : R4[b]) dst.select(3, 2 * tx - 1 + b).select(2, 2 * ty - 1 + a).copy_(ph.select(3, tx).select(2, ty));
        }
    }
  }, pending_dw_inputs(gw3));
  if (std::holds_alternative<Center>(selected.transform) || std::holds_alternative<Phase00>(selected.transform))
    register_flat_dw_read(gw3, job, dw_stream::FlatGradient(C, weight.size(0), dw_stream::CenterFlat{}));
  else if (std::holds_alternative<Columns>(selected.transform))
    register_flat_dw_read(gw3, job, dw_stream::FlatGradient(C, weight.size(0), dw_stream::ColumnFlat{K}));
  else if (std::holds_alternative<StemRows>(selected.transform))
    register_flat_dw_read(gw3, job, dw_stream::FlatGradient(C, weight.size(0), dw_stream::StemFlat{K, s, pd}));
  else if (K == 4 && (std::holds_alternative<Phases>(selected.transform) ||
                      std::holds_alternative<TransposedPhases>(selected.transform) ||
                      std::holds_alternative<PaddedPhases>(selected.transform))) {
    const auto* padded = std::get_if<PaddedPhases>(&selected.transform);
    register_flat_dw_read(gw3, job, dw_stream::FlatGradient(C, weight.size(0),
        dw_stream::FourTapFlat{padded ? padded->stride : C}));
  }
  set_pending_host_write(gw, job);
  if (output_mask[2] && !gb.defined()) gb = run_selected_conv_bias_fallback();
  if (output_mask[2] && !gb.defined()) {
    record_host_placement("aten::convolution_backward_overrideable host: CPU bias gradient");
    // The bias is over the output channels of the conv (a transposed conv's
    // too): grad_output's.
    ensure_host_current(grad_output);
    gb = xdna_empty_like_shape({c10::SymInt(grad_output.size(1))}, weight.scalar_type());
    const auto compute_start = std::chrono::steady_clock::now();
    cpu_alias(gb).copy_(cpu_alias(grad_output).sum(at::IntArrayRef{0, 2, 3}));
    record_conv_cpu_compute("aten::convolution_backward_overrideable.cpu[dBias]", compute_start);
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
  const int npu_mode = g_npu_mode.load(std::memory_order_relaxed);
  const auto* gap=npu_mode>1 ? conv_stride_family_gap(input,weight,stride,padding,dilation,transposed,groups) : nullptr;
  // A selected odd dW may finish after the phase executor has already
  // published dX; the checked resident dW path below still owns that mask.
  if(gap && weight.size(2)==3 && (output_mask[0] || output_mask[1]) &&
     !conv_input_geometry::odd_phase_grid(input.size(0),input.size(2),input.size(3),weight.size(1),weight.size(0)))
    TORCH_CHECK(false,"XDNA missing coverage: convolution backward ",gap," has no resident route for ",input.sizes());
  if (auto r = dw_by_3x3(grad_output, input, weight, stride, padding, dilation, transposed, output_padding, groups,
                         output_mask)) {
    return *r;
  }
  at::Tensor gi;
  at::Tensor gw;
  at::Tensor gb;

  if(gap && (output_mask[0] || (weight.size(2)!=3 && output_mask[1])))
    TORCH_CHECK(false,"XDNA missing coverage: convolution backward ",gap," has no resident route for ",input.sizes());

  // Keep the selected deferred NPU dW, even if the plan left dX to this call.
  std::optional<Conv3x3wDwPlan> w3_dw_plan;
  std::shared_ptr<Conv3x3wPacked> w3_dy_packed;
  std::shared_ptr<Conv3x3wDwJob> w3_dw_job;
  Conv3x3wDwInputs w3_dw_inputs;
  auto& w3_dw_slot = conv3x3w_dw_runtime_slot();
  if (output_mask[1] && npu_mode > 1 && w3_dw_slot) {
    w3_dw_plan = w3_dw_slot->geometry(
        input, grad_output, weight, stride, padding, dilation, transposed,
        output_padding, groups);
    // Its streams run on the step's chosen image (lowered at first use); a
    // dW without a choice runs on the CPU (plan step 6: no fixed image).
    if (w3_dw_plan && !planned_dw_program()) w3_dw_plan.reset();
    if (w3_dw_plan) {
      w3_dw_inputs=prepare_dw_field_inputs(*w3_dw_plan);
      w3_dw_inputs=w3_dw_slot->prepare_row_inputs(*w3_dw_plan,input,grad_output,w3_dw_inputs);
      if(gap) TORCH_CHECK(w3_dw_inputs.input && w3_dw_inputs.gradient,
          "XDNA missing coverage: convolution backward ",gap," needs resident phase and dY raster bands");
      w3_dw_slot->describe_passes(*w3_dw_plan);
    }
  }

  if(gap && output_mask[1] && !w3_dw_plan)
    TORCH_CHECK(false,"XDNA missing coverage: convolution backward ",gap," has no resident route for ",input.sizes());
  auto cpu_mask = output_mask;
  if (w3_dw_plan) {
    gw = xdna_empty_like_shape(weight.sym_sizes(), weight.scalar_type());
    // The job must not hold gw itself (gw's allocation owns the dW future queued
    // below: a cycle); gw's deleter also waits on it.
    w3_dw_job=make_dw_job(*w3_dw_plan,{input,grad_output},std::move(w3_dw_inputs));
    if (output_mask[2]) {
      gb = attach_dw_bias(*w3_dw_job, grad_output.size(1));
      cpu_mask[2] = false;
    }
    cpu_mask[1] = false;
  }

  if (w3_dw_job) {
    // Snapshot X and dY now; only the NPU dispatch is deferred to the gradient's
    // first reader.
    w3_dw_slot->pack_operands({dw_operand(input,w3_dw_job->x_rows),dw_operand(grad_output,w3_dw_job->d_rows)}, *w3_dw_plan, *w3_dw_job);
    auto* gw_ptr = static_cast<uint16_t*>(cpu_alias(gw).data_ptr());
    auto* rt = w3_dw_slot.get();
    if (auto* q = adam_engine::dw_target(weight, *w3_dw_plan, *rt)) {
      // S feeds Adam directly. A separate immutable raw result owns saved G.
      auto rows = std::make_shared<DeferredDwRows>();
      auto into_state = std::make_shared<DeferredHostJob>([job = w3_dw_job, rt, plan = *w3_dw_plan, s = q->s, rows]() {
        rt->compute_state(s, plan, job, rows);
      });
      into_state->inputs = deferred_jobs::Known{{{into_state->id, w3_dw_job->producer}}};
      into_state->ends_dw_epoch = false;  // its reader (g_read or the engine) ends it
      auto read = raw_dw_reader(into_state, rows, *w3_dw_plan, gw_ptr);
      set_pending_host_write(gw, read);
      bind_dw_bias(gb, into_state);
      q->g_job = into_state;
      q->g_read = read;
      q->g_rows = std::move(rows);
      q->g_rt = rt;
      q->g_plan = *w3_dw_plan;
      q->g_dw = w3_dw_job;
      q->gradient = allocation_stamp(*allocation_from_tensor(gw));
      // Not on the async launcher: the step plan runs it in the weight-update
      // submission (with every other weight's dW and the optimizer step).
      // TODO: start that submission's dW part asynchronously after the last
      // dX; revisit when a measured gap between the last dX and the
      // optimizer node shows NPU idle time worth it.
    } else {
      // Plan B4: batched with the step's other dWs (run_dw_batch).  The async
      // helper, when it starts one after the last dX, so starts the batch: it
      // overlaps the rest of backward.
      register_raw_dw(gw,gw_ptr,rt,*w3_dw_plan,w3_dw_job,gb);
    }
  }
  async_dw_maybe_kick();

  if (cpu_mask[2]) {
    gb = run_selected_conv_bias_fallback();
    if (gb.defined()) cpu_mask[2] = false;
  }
  if (cpu_mask[2] && !cpu_mask[0] && !cpu_mask[1] && grad_output.dim() == 4 && !transposed) {
    // Only the bias gradient is left (dX and dW on the NPU): the sum of dY
    // over N, H, W, as convolution_backward computes it, without making the
    // input and weight host-current (unet: each conv before a BatchNorm).
    // TODO: dY's channel sums from the stage that wrote it (a BatchNorm
    // backward's output), no host read of dY.
    record_host_placement("aten::convolution_backward_overrideable host: CPU bias gradient");
    ScopedMappedCpu mapped_phase("aten::convolution_backward.bias");
    ensure_host_current(grad_output);
    AdoptHostAllocations adopt;
    const auto compute_start = std::chrono::steady_clock::now();
    gb = adopt_or_copy(at::sum(cpu_alias(grad_output), {0, 2, 3}));
    record_conv_cpu_compute("aten::convolution_backward_overrideable.cpu[dBias]", compute_start);
    cpu_mask[2] = false;
  }
  if (cpu_mask[0] || cpu_mask[1] || cpu_mask[2]) {
    record_host_placement(c10::str("aten::convolution_backward_overrideable host: CPU gradients",
        cpu_mask[0] ? " dX" : "", cpu_mask[1] ? " dW" : "", cpu_mask[2] ? " dBias" : ""));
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
    const auto compute_start = std::chrono::steady_clock::now();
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
    // One ATen call may compute several gradients. Record its exact mask
    // without counting the same call/time once for every output.
    std::string outputs;
    for (size_t i = 0; i < cpu_mask.size(); ++i) {
      if (!cpu_mask[i]) continue;
      if (!outputs.empty()) outputs += ',';
      outputs += std::array{"dX", "dW", "dBias"}[i];
    }
    record_conv_cpu_compute("aten::convolution_backward_overrideable.cpu[" + outputs + "]", compute_start);
    if (cpu_mask[0]) gi = adopt_or_copy(std::get<0>(grads));
    if (cpu_mask[1]) gw = adopt_or_copy(std::get<1>(grads));
    if (cpu_mask[2]) gb = adopt_or_copy(std::get<2>(grads));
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


struct RowWriteVersion {
  struct Completed {
    c10::weak_intrusive_ptr<c10::StorageImpl> storage;
    allocation_version::Stamp allocation;
  };
  size_t node;
  uint64_t sequence;
  step_graph::Argument argument;
  step_graph::Tensor view;
  std::optional<Completed> completed;
  struct Zero {};
  struct Rows { step_graph::Tensor part; };
  using Basis = std::variant<Zero, Rows>;
  Basis basis = Zero{};
  const step_graph::Tensor& written_view() const {
    const auto* rows = std::get_if<Rows>(&basis);
    return rows ? rows->part : view;
  }
};

struct PublishedWriteVersion {
  size_t node;
  uint64_t sequence;
  step_graph::Output output;
  step_graph::Tensor view;
  RowWriteVersion::Completed completed;
};
struct BoundaryWriteVersion {
  row_declarations::Boundary source;
  step_graph::Tensor view;
  RowWriteVersion::Completed completed;
};
using PreparedWriteVersion=std::variant<std::shared_ptr<const RowWriteVersion>,PublishedWriteVersion,BoundaryWriteVersion>;

struct PreparedNodeResults {
  // Optional exact graph argument metadata for whole reshape writes. The
  // destination itself remains weakly held by the original deferred node.
  struct Whole {
    std::optional<step_graph::Tensor> written;
    std::optional<std::weak_ptr<const allocation_version::Identity>> allocation;
  };
  struct WriteBased {
    PreparedWriteVersion previous;
    step_graph::Tensor part;
  };
  using Scope = std::variant<Whole, WriteBased>;
  struct PreservedRows {
    allocation_version::Stamp stamp;
    at::Tensor snapshot;
  };
  struct Rows {
    std::shared_ptr<XdnaVirtualValue> value;
    step_graph::Tensor view;
    Scope scope = Whole{};
    std::optional<PreservedRows> preserved;
  };
  // Alias payloads own only completed row buffers, never the destination tensor
  // whose pending-writer list owns this node.
  std::vector<std::variant<at::Tensor, Rows>> values;
};

struct DeferredNode {
  explicit DeferredNode(c10::OperatorHandle h) : op(std::move(h)) {}
  ~DeferredNode() {
    if (!done) g_lg_dropped.fetch_add(1, std::memory_order_relaxed);
  }
  c10::OperatorHandle op;
  std::vector<c10::IValue> inputs;                    // dropped once the node ran
  std::optional<PreparedNodeResults> prepared_results;
  std::shared_ptr<RowWriteVersion> row_write_version;
  // Empty selections are authoritative. No recipe means no registered optimizer entry.
  std::optional<optimizer_execution::Invocation> optimizer;
  std::optional<dw_execution::Recipe> dw_recipe;
  std::shared_ptr<DwInputPreparation> dw_inputs;
  std::unordered_set<size_t> logical_bf16_outputs; // representation demand for this flush, not a cached BO
  std::map<size_t, dw_logical::Publication<Conv3x3wPacked>> logical_bf16_values;
  std::optional<flat_composite::Operation> composite_recipe;
  std::optional<std::string> deferred_engine;
  std::shared_ptr<const program_selection::Program> dw_program;  // whole-step choice for this node's dW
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
  c10::DeviceIndex device = g_current_device;
  bool done = false;  // ran, or failed (error set)
  std::exception_ptr error;
};

const dw_logical::Publication<Conv3x3wPacked>* logical_dw_output(
    const DeferredNode& producer, size_t event, size_t output, const at::Tensor& source) {
  const auto found = producer.logical_bf16_values.find(output);
  if (found == producer.logical_bf16_values.end() || !producer.done || producer.error || !is_xdna(source) ||
      output >= producer.outputs.size()) return nullptr;
  const auto root = producer.outputs[output].lock();
  if (!root || source.storage().unsafeGetStorageImpl() != root.get()) return nullptr;
  auto* allocation = xdna_allocation_of(root.get());
  const auto& value = found->second;
  return allocation && value.key.event == event && value.key.output == output &&
         allocation_matches(value.stamp, *allocation) ? &value : nullptr;
}

bool copy_receipts_enabled() {
  static const bool on = [] { const auto* v = std::getenv("XDNA_COPY_RECEIPTS"); return v && std::strcmp(v,"1")==0; }();
  return on;
}

bool is_copy_site(const DeferredNode& n) {
  const auto& name=n.op.schema().name();
  return name=="aten::_copy_from" || name=="aten::_copy_from_and_resize" || name=="aten::copy_" ||
         name=="aten::cat" || name=="aten::clone" || name=="aten::upsample_nearest2d" ||
         name=="aten::permute" || name=="aten::narrow" ||
         name=="aten::slice" || name=="aten::view" || name=="aten::reshape" || name=="aten::_reshape_alias" ||
         name=="aten::as_strided" || name=="aten::transpose";
}

thread_local bool copy_route_recorded=false;
void copy_receipt(const DeferredNode* n,const char* route,const char* detail) {
  if (!copy_receipts_enabled() || !n || !is_copy_site(*n)) return;
  std::fprintf(stderr,"xdna_copy node=%llu op=%s.%s route=%s detail=%s\n",
      static_cast<unsigned long long>(n->seq),n->op.schema().name().c_str(),
      n->op.schema().overload_name().c_str(),route,detail);
  if(n==g_lazy_running && std::strcmp(route,"decline")!=0)copy_route_recorded=true;
}
void copy_route(const char* route,const char* detail) { copy_receipt(g_lazy_running,route,detail); }
void account_clone_host_copy() {
  // native::clone dispatches a copy; only count the actual mapped copy,
  // never attachment or a DMA copy selected by the private-use backend.
  if (g_lazy_running && g_lazy_running->op.schema().name() == "aten::clone")
    record_host_placement("aten::clone host: mapped CPU copy");
}

std::optional<uint64_t> planned_deferred_producer(const char* engine) {
  if (!g_lazy_running || !g_lazy_running->deferred_engine || *g_lazy_running->deferred_engine != engine)
    return std::nullopt;
  return g_lazy_running->seq;
}

std::shared_ptr<const program_selection::Program> planned_dw_program() {
  return g_lazy_running ? g_lazy_running->dw_program : nullptr;
}
std::optional<uint64_t> running_deferred_sequence() {
  if (g_lazy_running) return g_lazy_running->seq;
  return std::nullopt;
}

const dw_operand_geometry::Choices* planned_dw_operands(const dw_operand_geometry::Request& request) {
  if (!g_lazy_running) return nullptr;
  const auto* retained = dw_execution::transformed_operands(g_lazy_running->dw_recipe, request);
  if (retained) g_planned_dw_operand_uses.fetch_add(1, std::memory_order_relaxed);
  return retained;
}
const dw_stream::Plan* planned_dw_geometry(const dw_operand_geometry::Request& request) {
  if (!g_lazy_running) return nullptr;
  if (const auto* retained = dw_execution::native_geometry(g_lazy_running->dw_recipe, request)) {
    g_planned_dw_geometry_uses.fetch_add(1, std::memory_order_relaxed);
    return retained;
  }
  const auto* retained = dw_execution::transformed_geometry(g_lazy_running->dw_recipe, request);
  if (retained) g_planned_transformed_dw_geometry_uses.fetch_add(1, std::memory_order_relaxed);
  return retained;
}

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
bool adopt_virtual_output_strides(const at::Tensor& source, c10::IntArrayRef strides) {
  if (!output_storage::same_element_offsets(source.sizes(), source.strides(), strides)) return false;
  auto* allocation = xdna_allocation_of(source.storage().unsafeGetStorageImpl());
  if (!allocation) return false;
  std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
  if (const auto& value = allocation->virtual_value) {
    if (source.sizes() != c10::IntArrayRef(value->sizes) || source.strides() != c10::IntArrayRef(value->strides) ||
        source.storage_offset() != value->storage_offset || source.dtype() != value->dtype) return false;
    // Other retained descriptions must keep their own original view metadata.
    auto next = std::make_shared<XdnaVirtualValue>(*value);
    next->strides.assign(strides.begin(), strides.end());
    allocation->virtual_value = std::move(next);
  }
  allocation->host_rows_copy.reset();
  return true;
}

at::Tensor tensor_on_storage(c10::intrusive_ptr<c10::StorageImpl> storage, at::IntArrayRef sizes,
                             at::IntArrayRef strides, int64_t offset, at::ScalarType dtype, uint32_t version);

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
  bool movable = is_xdna(r) && r.storage_offset() == 0 &&
      !r.is_conj() && !r.is_neg() && r.use_count() == 1 &&
      r.storage().use_count() == 1 && xdna_allocation_of(r.storage().unsafeGetStorageImpl()) &&
      r.storage().nbytes() >= so->nbytes();
  if (movable && !r.strides().equals(meta.strides))
    movable = adopt_virtual_output_strides(r, meta.strides);
  if (movable) {
    auto* sr = r.storage().unsafeGetStorageImpl();
    const size_t nbytes = sr->nbytes();
    // The dW bias DMA weak reference is to the BO owner in the allocation
    // carried by this DataPtr, not to either StorageImpl. No retargeting or
    // storage-context load can race with a batch acquiring its BO pin.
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
      for (const auto* parts : {&value->segments, &value->operands}) for (const auto& seg : *parts) {
        auto* src = allocation_from_tensor(seg.source);
        std::lock_guard<std::mutex> guard(src->virtual_mutex);
        src->dependents.push_back(c10::weak_intrusive_ptr<c10::StorageImpl>(so));
      }
    }
    g_lg_moved.fetch_add(1, std::memory_order_relaxed);
  } else {
    if (lazy_debug())
      std::fprintf(stderr, "lazy adopt copy %s: xdna=%d offset=%lld conj/neg=%d use=%ld storage_use=%ld alloc=%d bytes=%zu/%zu strides=%s/%s\n",
                   op.schema().name().c_str(), int(is_xdna(r)), (long long)r.storage_offset(), int(r.is_conj() || r.is_neg()),
                   long(r.use_count()), long(r.storage().use_count()),
                   int(bool(xdna_allocation_of(r.storage().unsafeGetStorageImpl()))), size_t(r.storage().nbytes()),
                   size_t(so->nbytes()), c10::str(r.strides()).c_str(), c10::str(c10::IntArrayRef(meta.strides)).c_str());
    old = so->set_data_ptr(g_xdna_allocator.allocate(so->nbytes()));
    // copy_ bumps the destination version. Use the same versioned storage
    // wrapper as reconstructed write operands, not an inference-only VIEW.
    tensor_on_storage(so, meta.sizes, meta.strides, 0, meta.dtype, 0).copy_(r);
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

// Graph capture (lazy_graph_capture_begin/end, plan step 4): every node
// recorded inside the window, in recording order, as JSON for the planner.
// Recording order, not execution order: chains and event-time publication
// finish nodes out of order, and a reader captured before its producer would
// get another storage id than the producer's fresh output (the planner then
// sees no producer stage).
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

namespace max_pool_stripe_exec {
std::vector<int64_t> index_signature(const c10::StorageImpl* storage);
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
       "\",\"x\":" + (is_xdna(t) ? "1" : "0");
  const auto rows=is_xdna(t)?ready_row_root_shape(t.storage().unsafeGetStorageImpl()):std::vector<int64_t>{};
  if(!rows.empty()){o+=",\"rr\":";capture_ints(o,rows);}
  if (is_xdna(t) && t.scalar_type()==at::kLong) {
    const auto pool=max_pool_stripe_exec::index_signature(t.storage().unsafeGetStorageImpl());
    if(!pool.empty()){o+=",\"pool_stripe\":";capture_ints(o,pool);}
  }
  if (is_xdna(t) && t.scalar_type()==at::kBFloat16 && !adam_engine::field_root_metadata(t.storage().unsafeGetStorageImpl())) {
    const auto dense=adam_engine::dense_weight_order_metadata(t.storage().unsafeGetStorageImpl());
    if(!dense.empty()){o+=",\"dense_weight\":";capture_ints(o,dense);}
  }
  if(is_xdna(t) && t.scalar_type()==at::kBFloat16 && t.dim()==2) {
    if(const auto bias=adam_engine::dense_forward_bias_metadata(t.storage().unsafeGetStorageImpl()))
      o+=*bias ? ",\"dense_forward_bias\":true" : ",\"dense_forward_bias\":false";
  }
  if (rows.empty() && is_xdna(t) && t.scalar_type()==at::kBFloat16 && !t.is_neg() && !t.is_conj() &&
      threshold_relu_mask_source(t.storage().unsafeGetStorageImpl(),t.sizes(),t.strides(),t.storage_offset()).defined())
    o+=",\"relu_mask_rows\":true";
  o+="}";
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
    if (std::isfinite(iv.toDouble())) {
      o += b;
      // Keep integral-valued floats distinct from signed integers in JSON.
      if (!std::strpbrk(b, ".eE")) o += ".0";
    } else o += "null";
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
    if ((args[i].alias_info() && args[i].alias_info()->isWrite()) ||
        step_graph::batch_norm_running_write(n.op.schema().name(), i)) {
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

#include "prepared_node_outputs.inc"

void execute_node(DeferredNode& n) {
  if (!n.done && lazy_debug()) std::fprintf(stderr, "lazy run #%lu %s\n", (unsigned long)n.seq, n.op.schema().name().c_str());
  if (n.done) {
    if (n.error) std::rethrow_exception(n.error);
    return;
  }
  ScopedNativeSpan span("deferred.execute_node");
  torch::jit::Stack stack;
  try {
    if (!node_arguments(n, stack)) {
      n.done = true;  // writes only into storages that died: dropped
      n.prepared_results.reset();
      discard_row_write_version(n);
      n.inputs.clear();
      n.after.clear();
      g_lg_dropped.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    LazyInside inside;
    struct Running {
      const DeferredNode* prev = g_lazy_running;
      bool recorded=copy_route_recorded;
      ~Running() { g_lazy_running = prev; copy_route_recorded=recorded; }
    } running;
    g_lazy_running = &n;
    copy_route_recorded=false;
    c10::impl::ForceDispatchKeyGuard keys(n.keys);
    c10::AutoGradMode grad(n.grad_mode);
    struct RestoreSettings {
      c10::DeviceIndex device = g_current_device;
      ~RestoreSettings() { g_current_device = device; }
    } restore;
    g_current_device = n.device;
    const auto write_target = prepare_row_write_version(n, stack);
    if (n.optimizer) {
      ScopedNativeSpan call("deferred.optimizer");
      execute_planned_optimizer(n.op, &stack, *n.optimizer);
    } else if (n.prepared_results) {
      ScopedNativeSpan call("deferred.publish_results");
      copy_route("npu","prepared rows publication");
      publish_prepared_node_results(n, stack);
    } else {
      ScopedNativeSpan call("deferred.redispatch");
      n.op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
    }
    ScopedNativeSpan publish("deferred.adopt_result");
    if(!copy_route_recorded)copy_route("eager","ordinary private-use dispatch");
    TORCH_INTERNAL_ASSERT(stack.size() == n.out_meta.size(), "XDNA lazy graph: return count");
    for (size_t j = 0; j < stack.size(); ++j) {
      if (n.out_meta[j].alias_arg >= 0) continue;
      auto so = n.outputs[j].lock();
      if (!so || !stack[j].isTensor()) continue;
      at::Tensor r = std::move(stack[j]).toTensor();
      stack[j] = c10::IValue();
      adopt_result(so, n.out_meta[j], std::move(r), n.op);
    }
    complete_row_write_version(n, write_target);
  } catch (const std::exception& e) {
    n.done = true;
    n.prepared_results.reset();
    discard_row_write_version(n);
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
namespace forward_exec { struct Handler; }
at::Tensor pixel_linear_weight_cpu(const at::Tensor& weight, const pixel_linear::Matrix& matrix) {
  const auto& columns=matrix.columns();
  const int64_t count=weight.size(0),width=columns.physical_columns()/columns.pixels();
  auto expanded=at::zeros({count,columns.pixels(),width},weight.options());
  expanded.narrow(2,0,columns.channels()).copy_(weight.reshape({count,columns.channels(),columns.pixels()}).permute({0,2,1}));
  auto values=expanded.reshape({count,columns.physical_columns()});
  if (!matrix.transpose()) return values.reshape({count,columns.physical_columns(),1,1});
  auto result=at::zeros({columns.physical_columns(),count,3,3},weight.options());
  result.select(3,1).select(2,1).copy_(values.transpose(0,1));
  return result;
}

struct ChainStage {
  const forward_exec::Handler* handler = nullptr;
  size_t node = 0;          // index into the flush's order
  int src = -1, src2 = -1;  // stages feeding it (-1: a tensor from outside)
  bool im2col = false;      // Conv: a 1x1 conv of its input's im2col (im2col_input)
  bool tconv = false;       // Conv: a 4x4 stride-2 transposed conv (step_plan::tconv_node)
  bool phase_rows = false;  // Conv: stride 2 reading the phase run's rows (step_plan::Stage::phase_rows)
  bool copy_input = false;  // Conv reading parts: also copies its input into zero-padded rows (Stage::copy_input)
  int64_t combine = 0;      // Add: its sources' operations (step_plan::Stage::combine)
  bool total = false;       // Mean: an fp32 sum's total (step_plan::Stage::total)
  std::optional<row_initialization::Initialization> row_init;
  std::array<std::optional<row_input_projection::Declaration>, 2> input_projections;
  std::optional<window_stream::UnfoldPixels> pixel_unfold;
  std::optional<pixel_linear::Matrix> pixel_matrix;
  unary_parameters::Outputs unary_outputs = unary_parameters::Outputs::Value;
  bool raster_unary = false;
  bool subtract = false;    // Add: a - b (step_plan::Stage::subtract)
  std::string scalar;       // Add: x op constant (step_plan::Stage::scalar)
  int scalar_tensor = 0;    // Add: the tensor's argument (step_plan::Stage::scalar_tensor)
  bool uniform_constant = false;  // Add: the constant is one repeated value (its first element)
  std::optional<value_views::Parts> parts;
};
struct ForwardChain {
  std::vector<ChainStage> stages;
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
#include "step_planner.inc"

#include "slice_sum_handoff.h"
#include "chain_executor.inc"
#include "norm_execution.inc"
#include "composite_execution.inc"
#include "tiled_pool_execution.inc"
#include "spatial_window_execution.inc"
#include "spatial_dw_execution.inc"
#include "grouped_spatial_execution.inc"
#include "max_pool_stripe_execution.inc"
#include "tiled_pool_backward_execution.inc"
#include "adaptive_pool_execution.inc"
#include "float_loss_execution.inc"
#include "compact_zero_execution.inc"
#include "bf16_mse_execution.inc"
#include "threshold_backward_rows_execution.inc"
#include "column_bias_execution.inc"
#include "bn_running_execution.inc"
#include "scalar_fold_execution.inc"
#include "float_ce_execution.inc"
#include "image_linear_execution.inc"
#include "dense_linear_execution.inc"

namespace adam_engine {
std::optional<RowGradient> row_gradient_input(const at::Tensor& gradient) {
  if(!gradient.defined() || gradient.device().type()!=kXdnaType ||
     gradient.scalar_type()!=at::kBFloat16 || gradient.is_neg() || gradient.is_conj()) return std::nullopt;
  auto* allocation=xdna_allocation_of(gradient.storage().unsafeGetStorageImpl());
  if(!allocation || allocation->pending_value.load(std::memory_order_acquire)) return std::nullopt;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    if(allocation->pending_host_write) return std::nullopt;
  }
  const auto stamp=allocation_stamp(*allocation);
  std::shared_ptr<const XdnaConvRows> rows;
  std::array<int64_t,4> sizes,strides;
  int64_t root_offset=0;
  {
    std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
    const auto& value=allocation->virtual_value;
    if(!value || !ready_row_value(*value) || value->dtype!=gradient.dtype() ||
       value->sizes.size()!=4 || value->strides.size()!=4 || value->storage_offset<0) return std::nullopt;
    rows=value->rows;root_offset=value->storage_offset;
    std::copy(value->sizes.begin(),value->sizes.end(),sizes.begin());
    std::copy(value->strides.begin(),value->strides.end(),strides.begin());
  }
  const auto layout=chain_exec::describe_row_storage(*rows);
  if(!layout || !rows->npu->bo || !allocation_matches(stamp,*allocation) ||
     allocation->pending_value.load(std::memory_order_acquire) || gradient.storage_offset()<root_offset) return std::nullopt;
  try {
    row_gradient_layout::Source source{sizes,*layout};
    // The completed value supplies the root. Only canonical logical element
    // offsets permit an alias's storage indices to address that root.
    if(!state_field_view::View(source.values,0,sizes,strides).identity())return std::nullopt;
    const state_field_view::View read{source.values,gradient.storage_offset()-root_offset,
        gradient.sizes().vec(),gradient.strides().vec()};
    std::optional<state_field_view::View> view;
    if(!read.identity() || read.sizes!=std::vector<int64_t>(sizes.begin(),sizes.end()))view=read;
    return RowGradient{std::move(rows),{std::move(source),std::move(view)},stamp};
  } catch(const std::invalid_argument&) { return std::nullopt; }
    catch(const std::overflow_error&) { return std::nullopt; }
}
} // namespace adam_engine

bool completed_gradient_rows(const at::Tensor& tensor) {
  return adam_engine::row_gradient_input(tensor).has_value();
}

struct DwInputPreparation {
  enum class Role { Input, Gradient };
  struct Operand {
    Role role;
    chain_exec::StateRowsRead read;
    std::optional<state_field_mapping::Read> projection;
    std::shared_ptr<const program_selection::Program> program;
  };
  std::vector<dw_stream::Plan> geometries;
  std::vector<Operand> operands;
  struct CompositeOperand {
    Role role;
    step_graph::Read read;
    flat_composite::Layout layout;
    size_t piece;
    std::optional<chain_exec::RowProjection> projection;
    std::shared_ptr<const program_selection::Program> program;
  };
  std::vector<CompositeOperand> composites;
  struct RowOperand {
    Role role;
    step_graph::Read read;
    window_inputs::RowStorage source,output;
    row_copy::Plan copy;
    std::shared_ptr<const program_selection::Program> program;
    bool optional_copy=false;
  };
  std::vector<RowOperand> rows;
};

void declare_dw_input_formats(const dw_execution::Declaration& declaration,
    const step_graph::Dataflow& flow, row_declarations::Table& values) {
  const auto inputs = dw_execution::field_inputs(declaration.recipe);
  if (!inputs || inputs->geometry.work.recipe.cochunks < 2 || inputs->geometry.work.recipe.strips != 1)
    return;
  const auto identity = inputs->order == dw_execution::FieldInputOrder::Transposed
      ? declaration.inputs.input : declaration.inputs.gradient;
  if (identity.reader < 0 || identity.operand < 0) return;
  if (const auto* read = flow.read(size_t(identity.reader), size_t(identity.operand)); read && flow.output(*read))
    values.accept_input(size_t(identity.reader), read->argument, row_declarations::Formats::Co128Affine);
}

std::shared_ptr<DwInputPreparation> describe_dw_field_inputs(const dw_execution::Declaration& declaration,
    const step_graph::Dataflow& flow,const std::vector<std::shared_ptr<DeferredNode>>& order,
    const row_declarations::Table& values) {
  const auto inputs=dw_execution::field_inputs(declaration.recipe);
  if (!inputs) return {};
  const auto& native=inputs->geometry;
  auto result=std::make_shared<DwInputPreparation>();result->geometries.push_back(native.work.recipe);
  if (inputs->padded && inputs->padded->work.recipe.strips==1) result->geometries.push_back(inputs->padded->work.recipe);
  if (inputs->stem && inputs->stem->work.recipe.strips==1) result->geometries.push_back(inputs->stem->work.recipe);
  const auto append=[&](DwInputPreparation::Role role,gradient_source::Read identity) {
    if (identity.reader<0 || size_t(identity.reader)>=order.size() || identity.operand<0) return;
    const auto* read=flow.read(size_t(identity.reader),size_t(identity.operand));
    if (!read) return;
    torch::jit::Stack stack;
    if (!node_arguments(*order[size_t(identity.reader)],stack)) return;
    const auto& tensor=adam_engine::tensor_argument_at(read->argument,stack,0);
    if (!tensor.defined() || tensor.dim()!=4) return;
    const chain_exec::Grid grid(tensor.size(0),tensor.size(2),tensor.size(3));
    if (role == DwInputPreparation::Role::Gradient && read->producer) {
      if (const auto index = flow.output(*read)) {
        const row_declarations::Output output{*read->producer, *index};
        if (values.requires_co128(output)) {
          TORCH_CHECK(values.accepted_output(output) != row_declarations::Formats::None,
                      "dW co128-affine dY conflicts with another reader's format");
          if (const auto* rows = row_declarations::primary_rows(values, flow, *read))
            TORCH_CHECK(row_declarations::co128_affine(rows->value.rows, tensor.size(1)),
                        "dW co128-affine dY conflicts with its producer's raster layout");
        }
      }
    }
    const auto append_rows=[&]() {
      const auto& geometry=native.work.recipe;
      if(geometry.real_cin%64 || geometry.cout%64 || !step_graph::contiguous(read->view) || read->view.offset)return false;
      const bool input=role==DwInputPreparation::Role::Input;
      if(input && !geometry.stride2) {
        const auto* sampled=std::get_if<dw_execution::SampledInput>(&inputs->input_map);
        if(!sampled || sampled->steps!=std::array<int64_t,4>{1,1,1,1} || geometry.cin!=geometry.real_cin)return false;
      }
      const int64_t factor=input && geometry.stride2?2:1;
      if(read->view.sizes!=std::vector<int64_t>{geometry.batch,input?geometry.real_cin:geometry.cout,
          factor*geometry.h,factor*geometry.w} || read->view.dtype!="BFloat16" || !read->view.xdna)return false;
      std::optional<window_inputs::RowStorage> source;
      if(const auto* declared=row_declarations::primary_rows(values,flow,*read)) {
        if(row_declarations::same_view(declared->view,read->view))source=declared->value.rows;
      } else if(!read->producer) {
        if(auto ready=chain_exec::capture_row_storage(tensor.storage().unsafeGetStorageImpl()))
          if(row_declarations::same_view(ready->view,read->view))source=chain_exec::describe_row_storage(ready->rows);
      }
      if(!source)return false;
      const bool single=geometry.strips==1 && !geometry.stride2;
      if(!single && !(geometry.stride2 && geometry.strips>1))return false;
      auto copy=single?row_copy::dw_sanitize(geometry,input,*source):row_copy::dw_gather(geometry,input,*source);
      result->rows.push_back({role,*read,*source,row_copy::dw_output(geometry,
          input?geometry.cin:geometry.cout),std::move(copy),{},single});
      return true;
    };
    if(native.work.recipe.strips>1) {append_rows();return;}
    if (auto field=chain_exec::describe_state_rows_read(grid,flow,order,*read,tensor,chain_exec::StateRowsMode::Raw)) {
      std::optional<state_field_mapping::Read> projection;
      const auto* phases=std::get_if<dw_execution::PhaseInput>(&inputs->input_map);
      const auto* sampled=std::get_if<dw_execution::SampledInput>(&inputs->input_map);
      const auto* columns=std::get_if<dw_execution::ColumnInput>(&inputs->input_map);
      if (role==DwInputPreparation::Role::Input && (phases || columns || sampled->steps!=std::array<int64_t,4>{1,1,1,1})) {
        // Read authority stays original. Conversion independently maps into
        // the effective dW input, without a synthetic phase-channel tensor.
        const auto source=field->view ? *field->view : state_field_view::View(tensor.numel(),tensor.storage_offset(),
            {tensor.size(0),tensor.size(1),tensor.size(2),tensor.size(3)},
            {tensor.stride(0),tensor.stride(1),tensor.stride(2),tensor.stride(3)});
        if (phases) projection=state_field_mapping::SpatialPhases(source,2,2,phases->channels);
        else if (columns) projection=state_field_mapping::SpatialWindows(source,columns->kernel,columns->stride,columns->padding);
        else projection=source.subsample(sampled->steps);
        const auto& plan=native.work.recipe;
        TORCH_CHECK(state_field_mapping::sizes(*projection)==dw_operand_geometry::Shape({plan.batch,plan.cin,plan.h,plan.w}),
                    "dW field projection differs from its declared input");
      }
      result->operands.push_back({role,std::move(*field),std::move(projection),{}});
    } else {
      const auto* operation=read->producer && *read->producer<order.size() && order[*read->producer]->composite_recipe
          ? &*order[*read->producer]->composite_recipe : nullptr;
      const auto ready=operation?nullptr:completed_composite_root(tensor);
      const auto* layout=operation?&operation->layout:ready?&ready->layout:nullptr;
      const auto piece=layout?layout->piece(read->view):std::nullopt;
      // Spatial remaps stay on their existing field path. A completed logical
      // root authorizes exactly one explicit piece, never a guessed parent.
      if(!piece) {append_rows();return;}
      if(role==DwInputPreparation::Role::Input) {
        const auto* sampled=std::get_if<dw_execution::SampledInput>(&inputs->input_map);
        if(!sampled || sampled->steps!=std::array<int64_t,4>{1,1,1,1})return;
      }
      const auto& shape=layout->shapes[*piece];
      const auto& geometry=native.work.recipe;
      if(shape!=std::array<int64_t,4>{geometry.batch,role==DwInputPreparation::Role::Input?geometry.cin:geometry.cout,geometry.h,geometry.w})return;
      step_graph::Tensor physical;physical.sizes.assign(shape.begin(),shape.end());
      physical.strides={shape[1]*shape[2]*shape[3],shape[2]*shape[3],shape[3],1};
      physical.dtype="BFloat16";
      // This is private piece-buffer geometry (SID -1), not a view of the
      // logical root allocation. Its read separately retains root identity.
      std::optional<chain_exec::RowProjection> projection;
      // Wide grids support direct rows, not the Materialize window kernel.
      // No unsupported copy request may enter whole-step image selection.
      if(grid.wp<=dw_stream::kMaxPackedWp)
        projection=chain_exec::describe_projection({*read,std::move(physical),0,shape[1]},grid);
      result->composites.push_back({role,*read,*layout,*piece,std::move(projection),{}});
    }
  };
  const bool transposed=inputs->order==dw_execution::FieldInputOrder::Transposed;
  append(DwInputPreparation::Role::Input,transposed ? declaration.inputs.gradient : declaration.inputs.input);
  append(DwInputPreparation::Role::Gradient,transposed ? declaration.inputs.input : declaration.inputs.gradient);
  return result->operands.empty() && result->composites.empty() && result->rows.empty() ? nullptr : result;
}

Conv3x3wDwInputs prepare_dw_field_inputs(const Conv3x3wDwPlan& geometry,Conv3x3wDwInputs published) {
  Conv3x3wDwInputs result=std::move(published);
  const auto preparation=g_lazy_running ? g_lazy_running->dw_inputs : nullptr;
  if (!preparation) return result;
  const bool matches=std::any_of(preparation->geometries.begin(),preparation->geometries.end(),[&](const auto& declared_geometry) {
    return geometry.stride2==declared_geometry.stride2 && geometry.strips==declared_geometry.strips &&
        geometry.strip_out==declared_geometry.strip_out && geometry.grid_w==declared_geometry.grid_w && geometry.batch==declared_geometry.batch &&
        geometry.real_cin==declared_geometry.real_cin && geometry.cin==declared_geometry.cin && geometry.h==declared_geometry.h &&
        geometry.w==declared_geometry.w && geometry.cout==declared_geometry.cout && geometry.wp==declared_geometry.wp && geometry.groups==declared_geometry.groups;
  });
  TORCH_CHECK(matches,"dW field preparation does not match its declared request");
  const chain_exec::Grid grid(geometry.batch,geometry.h,geometry.w);
  chain_exec::StreamList streams;
  std::vector<std::unique_ptr<chain_exec::StateRowsInput>> values;
  WeightUpdateOwners owners;
  torch::jit::Stack original;
  TORCH_CHECK(node_arguments(*g_lazy_running,original),"dW field conversion lost its original arguments");
  for (const auto& operand:preparation->operands) {
    // Published stem rows include real border pixels. Keep that captured format
    // instead of substituting a zero-padded column map with the same shape.
    if (operand.role==DwInputPreparation::Role::Input ? bool(result.input) : bool(result.gradient)) continue;
    const auto& tensor=adam_engine::tensor_argument_at(operand.read.read.argument,original,0);
    auto source=chain_exec::borrow_state_rows_read(operand.read,tensor);
    if (!source) continue;
    TORCH_CHECK(operand.program,"dW field input has no declared registration image");
    const int64_t channels=operand.role==DwInputPreparation::Role::Input ? geometry.cin : geometry.cout;
    auto mapping=operand.projection;
    if (mapping)
      if (const auto* phases=std::get_if<state_field_mapping::SpatialPhases>(&*mapping)) {
        TORCH_CHECK(geometry.cin%4==0,"dW phase input has incomplete channel groups");
        mapping=state_field_mapping::SpatialPhases(phases->source,2,2,geometry.cin/4);
      }
    auto value=std::make_unique<chain_exec::StateRowsInput>(std::move(*source),grid,channels,std::move(mapping));
    value->lower(streams);owners.resize(streams.size(),operand.program);
    auto rows=grid.row_value(value->rows,channels,0,true);
    if (operand.role==DwInputPreparation::Role::Input) result.input=std::move(rows);
    else result.gradient=std::move(rows);
    values.push_back(std::move(value));
  }
  std::vector<std::pair<at::Tensor,allocation_version::Stamp>> row_versions;
  std::vector<std::pair<std::shared_ptr<void>,std::shared_ptr<Conv3x3wPacked>>> row_buffers;
  std::vector<chain_exec::Targets> row_targets;
  chain_exec::StreamList row_streams;WeightUpdateOwners row_owners;
  for(const auto& operand:preparation->rows) {
    if(operand.optional_copy &&
       (operand.role==DwInputPreparation::Role::Input ? bool(result.input) : bool(result.gradient)))continue;
    TORCH_CHECK(operand.output.strips==geometry.strips && operand.output.wp==geometry.wp &&
        operand.output.rows==geometry.batch*geometry.strips*(geometry.h+2)*geometry.wp,
        "dW private strip geometry changed after declaration");
    const auto& tensor=adam_engine::tensor_argument_at(operand.read.argument,original,0);
    auto ready=chain_exec::capture_row_storage(tensor.storage().unsafeGetStorageImpl());
    const auto storage=ready?chain_exec::describe_row_storage(ready->rows):std::nullopt;
    TORCH_CHECK(ready && storage && !tensor.is_neg() && !tensor.is_conj() && tensor_view_matches(tensor,operand.read.view) &&
        row_declarations::same_view(ready->view,operand.read.view) && row_copy::same(*storage,operand.source) &&
        chain_exec::published_rows_current(tensor,*ready) && operand.program,"dW spatial gather lost its declared row source");
    row_versions.emplace_back(tensor,ready->version);
    if(operand.optional_copy) {
      auto direct=conv_direct_input(tensor,true);
      const int64_t channels=operand.role==DwInputPreparation::Role::Input?geometry.cin:geometry.cout;
      if(direct && chain_exec::same_row_publication(*direct,ready->rows) &&
          XdnaConv3x3wDwRuntime::describe_row_input(geometry,*direct,channels)) {
        if(operand.role==DwInputPreparation::Role::Input)result.input=std::move(direct);else result.gradient=std::move(direct);
        continue;
      }
    }
    auto buffer=acquire_npu_out(operand.output.bytes);
    std::memset(buffer->ptr,0,buffer->bytes);
    TORCH_CHECK(shim_bo_sync_to_device(buffer->bo)==0,"dW private row initialization failed");
    row_streams.push_back({"copy",program_stream::catalogue().submission_key("copy",operand.copy.copy_key()),operand.copy.copy_args()});row_owners.push_back(operand.program);
    chain_exec::Targets targets;targets[0]={{ready->rows.npu->bo,0}};targets[2]={{buffer->bo,0}};
    row_targets.push_back(std::move(targets));
    auto rows=std::make_shared<XdnaConvRows>();const auto& layout=operand.output;
    rows->buffer=buffer;rows->npu=buffer.get();rows->base=static_cast<const uint16_t*>(buffer->ptr)+layout.base;
    rows->strips=layout.strips;rows->strip_out=geometry.strip_out;rows->wp=layout.wp;rows->rows=layout.rows;
    rows->row_stride=layout.row_stride;rows->block_stride=layout.block_stride;rows->margin=layout.margin;
    rows->zero_padding=true;rows->zero_channels=true;
    if(operand.role==DwInputPreparation::Role::Input)result.input=rows;else result.gradient=rows;
    row_buffers.emplace_back(ready->rows.buffer,std::move(buffer));
  }
  std::vector<chain_exec::RowProjection> composite_values;
  std::vector<std::pair<at::Tensor,std::shared_ptr<const CompletedCompositeRoot>>> composite_sources;
  for(const auto& operand:preparation->composites) {
    if(operand.role==DwInputPreparation::Role::Input ? bool(result.input) : bool(result.gradient))continue;
    const auto& tensor=adam_engine::tensor_argument_at(operand.read.argument,original,0);
    auto root=completed_composite_root(tensor);
    TORCH_CHECK(root && tensor_view_matches(tensor,operand.read.view) && root->layout.same(operand.layout) &&
        root->layout.piece(operand.read.view)==std::optional<size_t>{operand.piece},"completed composite read/version changed");
    const auto& piece=root->pieces.at(operand.piece);
    const int64_t channels=operand.role==DwInputPreparation::Role::Input ? geometry.cin : geometry.cout;
    composite_sources.emplace_back(tensor,root);
    if(XdnaConv3x3wDwRuntime::describe_row_input(geometry,*piece,channels)) {
      // Capture the exact private piece, never attach it as whole-root rows.
      // The existing CapturedDwRows path rechecks and binds its real strides.
      if(operand.role==DwInputPreparation::Role::Input)result.input=piece;else result.gradient=piece;
      continue;
    }
    TORCH_CHECK(operand.projection,"completed composite piece has neither direct rows nor a supported copy prefix");
    auto projection=*operand.projection;
    projection.rows=grid.out(projection.output);
    chain_exec::OutsideSource source;source.rs=root->pieces[operand.piece]->row_stride;
    for(int64_t block=0;block<chain_exec::Grid::blocks(projection.read.channels);++block) {
      auto target=grid.npu_rows(*root->pieces[operand.piece],projection.read.channels,0,block);
      TORCH_CHECK(target,"completed composite piece does not match its declared dW grid");source.at.push_back(*target);
    }
    TORCH_CHECK(operand.program && chain_exec::bind_projection_input(projection,source),"composite row bridge has no selected source/program");
    chain_exec::prepare_projection_packet(projection,grid);
    chain_exec::lower_projection(projection,streams);owners.resize(streams.size(),operand.program);
    // Materialize writes canonical 128-wide planes even for a narrow piece.
    // Describe that private output, not the logical piece's 64-wide format.
    auto rows=grid.row_value(projection.rows,projection.width(),128,true);rows->zero_channels=true;
    if(operand.role==DwInputPreparation::Role::Input)result.input=std::move(rows);else result.gradient=std::move(rows);
    composite_values.push_back(std::move(projection));
  }
  const size_t row_first=streams.size();
  streams.insert(streams.end(),row_streams.begin(),row_streams.end());owners.insert(owners.end(),row_owners.begin(),row_owners.end());
  step_schedule::Kernels declared;
  for (const auto& operand:preparation->operands) declared.emplace_back(operand.read.needs,true);
  for(const auto& operand:preparation->composites)
    if(operand.projection)declared.emplace_back(operand.projection->tiles.front().work.needs,true);
  for(const auto& operand:preparation->rows)declared.emplace_back(program_stream::catalogue().select("copy",std::nullopt).needs,operand.optional_copy);
  program_stream::validate_schedule(declared,streams,program_stream::catalogue());
  const auto recheck_composites=[&] {
    for(const auto& [tensor,root]:composite_sources)
      TORCH_CHECK(completed_composite_root(tensor)==root,"composite root changed during its private row registration");
  };
  const auto recheck_rows=[&] {
    for(const auto& [tensor,version]:row_versions)
      TORCH_CHECK(allocation_matches(version,*allocation_from_tensor(tensor)),"dW row source changed during its private preparation");
  };
  recheck_composites();recheck_rows();
  if (streams.empty()) return result;
  std::vector<chain_exec::Targets> targets(streams.size());
  for(size_t i=0;i<row_targets.size();++i)targets.at(row_first+i)=std::move(row_targets[i]);
  for (const auto& value:values) value->bind(targets);
  for(const auto& value:composite_values)chain_exec::bind_projection_output(value,grid,targets);
  // These private rows capture this source version at the original backward
  // event. The job owns them until deferred dW finishes, not the mutable S.
  ShimBo* base=!row_buffers.empty()?row_buffers.front().second->bo:values.empty()?composite_values.front().rows->bo:values.front()->rows->bo;
  submit_weight_update(streams,targets,owners,base,"npu_conv3x3w.dw.field_rows");
  recheck_rows();recheck_composites();
  return result;
}

std::optional<at::Tensor> try_read_row_scalar(const at::Tensor& tensor) {
  if(!tensor.defined() || !is_xdna(tensor) || tensor.scalar_type()!=at::kBFloat16 || tensor.numel()!=1 ||
      tensor.storage().nbytes()<=tensor.element_size() || tensor.is_neg() || tensor.is_conj())return std::nullopt;
  // This is the original scalar CPU read event. Raw lookup never resolves a
  // future graph or changes the parent's live row value into a host image.
  auto rows=chain_exec::capture_row_storage(tensor.storage().unsafeGetStorageImpl());
  if(!rows)return std::nullopt;
  const auto point=row_scalar_read::project(prepared_output_view(tensor),rows->view);
  return point ? chain_exec::read_published_scalar(tensor,*point,*rows) : std::nullopt;
}

// Captured physical planning is separate from the logical plan: a boundary
// can publish a different representation without changing its logical view.
struct StepValueMetadata {
  std::string bindings;
  row_declarations::Table values;
  step_schedule::Declarations schedule;
  step_schedule::Positions positions;
  std::vector<size_t> kernel_counts;
  std::vector<chain_exec::ExecBase::RowRecipe> handoffs;
  std::vector<chain_exec::SavedRequirements> saved;
  std::map<size_t,DwInputPreparation> dw_inputs;
  chain_exec::StepSelection selection;
  bool assigned = false;
};
using PreparedExecutors = std::multimap<size_t, std::unique_ptr<chain_exec::ExecBase>>;

std::string step_value_bindings(const std::vector<std::shared_ptr<DeferredNode>>& order,
                                const PreparedExecutors& prepared) {
  std::string key;
  const auto number=[&](auto v){ key.append(reinterpret_cast<const char*>(&v),sizeof(v)); };
  const auto dimensions=[&](const auto& dims){ number(dims.size());for(int64_t d:dims)number(d); };
  const auto geometry=[&](const window_inputs::RowStorage& rows){
    number(rows.strips);number(rows.wp);number(rows.rows);number(rows.row_stride);
    number(rows.block_stride);number(rows.margin);number(rows.base);number(rows.bytes);
  };
  number(prepared.size());
  for (const auto& [event,exec]:prepared) {
    number(event);number(bool(exec));
    if (exec) { const std::string_view name=typeid(*exec).name();number(name.size());key.append(name); }
  }
  // Inspect current owner metadata without resolving any producer or retaining
  // any storage. Shapes, alias ids and modes themselves are in structure_key.
  for (const auto& node:order) {
    torch::jit::Stack args;
    const bool live=node_arguments(*node,args);
    number(live);
    if (!live) continue;
    for (const auto& iv:args) for_each_tensor(iv,[&](const at::Tensor& tensor){
      number(tensor.defined());
      if (!tensor.defined()) return;
      number(tensor.is_neg());number(tensor.is_conj());
      if (!is_xdna(tensor)) return;
      auto* storage=tensor.storage().unsafeGetStorageImpl();
      auto* allocation=xdna_allocation_of(storage);
      number(bool(allocation));
      if (!allocation) return;
      number(tensor.storage().nbytes());number(allocation->bytes);number(bool(allocation->bo));
      number(bool(allocation->pending_value.load(std::memory_order_acquire)));
      { std::lock_guard<std::mutex> lock(allocation->pending_mutex);number(bool(allocation->pending_host_write)); }
      { std::lock_guard<std::mutex> lock(allocation->virtual_mutex);number(bool(allocation->virtual_value)); }
      const auto rows=chain_exec::capture_row_storage(storage);
      number(bool(rows));
      if (rows) {
        dimensions(rows->view.sizes);dimensions(rows->view.strides);number(rows->view.offset);
        number(rows->rows.zero_channels);
        const auto layout=chain_exec::describe_row_storage(rows->rows);
        number(bool(layout));if(layout)geometry(*layout);
      }
      const auto indices=tiled_pool_exec::completed_indices(tensor);
      number(bool(indices));if(indices)geometry(indices->layout);
      const auto composite=completed_composite_root(tensor);
      number(bool(composite));
      if (composite) { number(composite->layout.shapes.size());for(const auto& shape:composite->layout.shapes)dimensions(shape); }
      const auto field=state_rows_operand(tensor);
      number(bool(field));
      if (field) {
        number(field->field->values);number(size_t(field->field->field));
        const auto* native=std::get_if<state_fields::Native>(&field->field->order);
        number(bool(native));if(native){number(native->cin);number(native->cout);}
        const auto* dense=std::get_if<state_fields::Dense>(&field->field->order);
        number(bool(dense));if(dense){number(dense->k);number(dense->o);
          number(dense->fold?dense->fold->channels():0);number(dense->fold?dense->fold->pixels():0);}
        number(field->view.has_value());
        if (const auto& view=field->view) {
          number(view->root_values);number(view->offset);dimensions(view->sizes);dimensions(view->strides);
        }
        number(bool(field->transform));
        if(field->transform){number(int(field->transform->act));number(field->transform->slope);}
      }
      number(bool(adam_engine::flat_parameter_input(tensor)));
    });
  }
  return key;
}

// Shared structural plans contain metadata only. Arenas are separate
// execution resources, selected on the first qualifying captured flush.
std::atomic<uint64_t> g_step_plan_cache_hits{0}, g_step_plan_cache_misses{0};
struct StepPlanCache {
  struct Entry {
    std::shared_ptr<const step_plan::Plan> plan;
    std::shared_ptr<ReplayArena> arena;
    uint64_t flushes = 0, last = 0;
    std::shared_ptr<chain_exec::StepSelection> selection = std::make_shared<chain_exec::StepSelection>();
    // Even when a declined executor prevents caching row recipes, image
    // choice is reusable after exact comparison of the current kernel runs.
    std::shared_ptr<chain_exec::StepSelection> flush_selection = std::make_shared<chain_exec::StepSelection>();
    std::shared_ptr<std::shared_ptr<StepValueMetadata>> values = std::make_shared<std::shared_ptr<StepValueMetadata>>();
  };
  static constexpr size_t kPlans = 64, kArenas = 4;
  std::mutex mutex;
  std::unordered_map<std::string, Entry> entries;
  uint64_t clock = 0, revision = 0;

  // Call with mutex held. Build failures leave the previous cache intact.
  Entry& get(const step_plan::Graph& graph,const row_initialization::ReadyParents& ready_parents={},
             std::shared_ptr<const step_graph::Dataflow> provenance={}) {
    ScopedNativeSpan lookup("plan.cache_lookup");
    auto key = std::to_string(revision) + ":" + step_plan::structure_key(graph,ready_parents);
    auto found = entries.find(key);
    lookup.finish();
    if (found != entries.end()) {
      found->second.last = ++clock;
      g_step_plan_cache_hits.fetch_add(1, std::memory_order_relaxed);
      return found->second;
    }
    ScopedNativeSpan span("plan.cache_miss_build");
    auto plan = std::make_shared<const step_plan::Plan>(step_plan::plan_step(graph,ready_parents,std::move(provenance)));
    if (entries.size() >= kPlans) {
      auto lru = entries.end();
      for (auto entry = entries.begin(); entry != entries.end(); ++entry)
        if ((!entry->second.arena || entry->second.arena->active.load() == 0) &&
            (lru == entries.end() || entry->second.last < lru->second.last))
          lru = entry;
      if (lru != entries.end()) entries.erase(lru);
    }
    auto& entry = entries.emplace(std::move(key), Entry{std::move(plan), nullptr, 0, ++clock}).first->second;
    g_step_plan_cache_misses.fetch_add(1, std::memory_order_relaxed);
    return entry;
  }

  // Call with mutex held. Recording starts with this qualifying flush, not
  // the repeat. A nested invocation cannot rewind an already active arena.
  std::shared_ptr<ReplayArena> acquire_arena(Entry& current) {
    if (current.arena && current.arena->active.load()) return {};
    ++current.flushes;
    if (current.arena) return current.arena;
    size_t count=0;
    auto oldest=entries.end();
    for(auto it=entries.begin();it!=entries.end();++it) {
      if (!it->second.arena) continue;
      ++count;
      if (it->second.arena->active.load()) continue;
      if (oldest==entries.end() || it->second.last<oldest->second.last) oldest=it;
    }
    if (count>=kArenas) {
      if (oldest==entries.end()) return {};
      oldest->second.arena.reset();
    }
    return current.arena=std::make_shared<ReplayArena>();
  }

  // Publication advances policy identity without deleting an active arena or
  // invalidating a retained metadata snapshot from an earlier invocation.
  void invalidate() { ++revision; }
};
StepPlanCache& step_plan_cache() {
  static auto* cache = new StepPlanCache();  // process lifetime, like the old replay cache
  return *cache;
}

// A node a backward chain made unnecessary: its result (a conv backward's dX,
// a skip add's sum) is computed by the node's op only if something reads it
// (a pending host write, dropped unstarted when the tensor dies unread).  A
// conv backward still runs now for its dW / dB.
void run_lazy_result(DeferredNode& n, LazyResult kind) {
  if (n.prepared_results) {
    execute_node(n);
    return;
  }
  if (kind == LazyResult::DwOnly) {
    const auto mask = n.inputs[9].toBoolList();
    if (!mask.get(1) && !mask.get(2)) return chain_exec::finish_node(n, {});
    n.inputs[9] = c10::IValue(c10::List<bool>({false, mask.get(1), mask.get(2)}));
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

// Chooses the images of a step's kernels, once per structure (reused while its
// kernels' requirements stay the same). False when no verified image set
// covers them: a declared NPU schedule must not silently run on the host.
bool choose_step_images(const step_schedule::KernelReferences& kernels, chain_exec::StepSelection& selection) {
  auto runs = step_schedule::selection_runs(kernels);
  const auto& requirements = runs.requirements;
  const auto& lengths = runs.lengths;
  const auto same = [](const program_partition::Requirement& a, const program_partition::Requirement& b) {
    return a.profile == b.profile && a.capabilities == b.capabilities;
  };
  if (requirements.empty()) return false;
  if (selection.programs.empty() || runs.fingerprint != selection.requirements_fingerprint || lengths != selection.requirement_lengths ||
      !std::equal(requirements.begin(), requirements.end(), selection.requirements.begin(), selection.requirements.end(), same)) {
    if (lazy_debug())
      std::fprintf(stderr, "lazy image selection: schedule=%zx kernels=%zu runs=%zu\n",
                   runs.fingerprint, kernels.size(), requirements.size());
    // A published image assignment is reusable. Failure is not a structural
    // result and must not prevent a later flush from choosing available images.
    selection.requirements = requirements;
    selection.requirement_lengths = lengths;
    selection.requirements_fingerprint = runs.fingerprint;
    selection.programs.clear();
    try {
      const auto service = program_compiler_service();
      TORCH_CHECK(service, "program compiler is not configured");
      const auto plan = service->prepare_images(requirements, program_stream::catalogue());
      const auto* ready = std::get_if<program_partition::Ready>(&plan.choice.result);
      TORCH_CHECK(ready, "no verified program set covers this step");
      std::map<size_t, std::shared_ptr<const chain_exec::SelectedProgram>> chosen;
      for (size_t entry = 0; entry < ready->programs.size(); ++entry) {
        const size_t index = ready->programs[entry];
        auto& program = chosen[index];
        if (!program) {
          const auto& canonical = plan.choice.candidates.at(index).identity;
          const auto& image = plan.cached.at(canonical);
          const auto& built = std::get<program_outcome::Image>(image.outcome.result);
          program = std::make_shared<const chain_exec::SelectedProgram>(chain_exec::SelectedProgram{canonical, image,
              program_kernel::Identity::compiled((image.directory / "program.xclbin").string(), image.outcome.source_identity,
                                                 image.outcome.request_identity, built.static_identity)});
        }
        selection.programs.insert(selection.programs.end(), lengths[entry], program);
      }
    } catch (const std::exception& error) {
      selection.programs.clear();
      chain_exec::g_failed_program_choices.fetch_add(1, std::memory_order_relaxed);
      TORCH_CHECK(false, "XDNA whole-step image selection failed; schedule=", runs.fingerprint,
                  " kernels=", kernels.size(), " runs=", requirements.size(), ": ", error.what());
    }
  }
  return !selection.programs.empty();
}

void assign_dw_images(DwInputPreparation* inputs,step_schedule::ProducerPosition positions,
                      const step_schedule::Producer& schedule,const chain_exec::StepSelection& selection,
                      std::shared_ptr<const program_selection::Program>& deferred) {
  if (!schedule.deferred.empty()) deferred=selection.programs.at(positions.deferred);
  const size_t copies=inputs ? size_t(std::count_if(inputs->composites.begin(),inputs->composites.end(),
      [](const auto& operand){return operand.projection.has_value();})) : 0;
  TORCH_CHECK((inputs ? inputs->operands.size()+copies+inputs->rows.size() : 0)==schedule.registration.size(),
              "dW input schedule differs from its declaration");
  if (inputs) {
    size_t position=positions.registration;
    for(auto& operand:inputs->operands)operand.program=selection.programs.at(position++);
    for(auto& operand:inputs->composites) {
      operand.program.reset();
      if(operand.projection)operand.program=selection.programs.at(position++);
    }
    for(auto& operand:inputs->rows)operand.program=selection.programs.at(position++);
  }
}
// An optimizer step's images at its schedule position: one per packed
// parameter (deferred_schedule order), then the flat arena's.
void assign_optimizer_images(optimizer_execution::Invocation& optimizer, step_schedule::OptimizerPosition positions,
                             const step_schedule::Optimizer& schedule, const chain_exec::StepSelection& selection) {
  const size_t gradients=size_t(!optimizer.parameters.empty() || !optimizer.flat.empty());
  const size_t position = positions.update+gradients, count = schedule.update.size();
  TORCH_CHECK(schedule.before_claims.size() == (gradients ? 2 : 0), "optimizer needs preservation and state-input prefix declarations");
  const bool parameter_packing=optimizer.has_parameter_packing();
  const size_t dense=optimizer.dense.empty()?0:2;
  const size_t native_conv=!optimizer.parameters.empty(), resident_four=optimizer.has_resident_four();
  TORCH_CHECK(gradients+optimizer.parameters.size() + !optimizer.flat.empty() + parameter_packing + native_conv + resident_four + dense == count,
              "optimizer schedule does not match its plan");
  optimizer.gradient_program=gradients ? selection.programs.at(positions.update) : nullptr;
  optimizer.preservation_program = gradients ? selection.programs.at(positions.before_claims) : nullptr;
  optimizer.state_input_program = gradients ? selection.programs.at(positions.before_claims+1) : nullptr;
  const size_t packed = optimizer.parameters.size();
  optimizer.programs.assign(selection.programs.begin() + position, selection.programs.begin() + position + packed);
  if (!optimizer.flat.empty()) optimizer.flat_program = selection.programs.at(position + packed);
  if(parameter_packing) optimizer.parameter_pack_program=selection.programs.at(position+packed+size_t(!optimizer.flat.empty()));
  if(native_conv)optimizer.conv_update_program=selection.programs.at(positions.update+count-dense-resident_four-1);
  if(resident_four)optimizer.conv4_update_program=selection.programs.at(positions.update+count-dense-1);
  if(dense) {
    optimizer.dense_ingress_program=selection.programs.at(positions.update+count-2);
    optimizer.dense_update_program=selection.programs.at(positions.update+count-1);
  }
}

// Chooses this structure's programs from its declared kernels, before any graph
// effect. A submission spanning two images runs as one submission per image.
template <class Order>
void select_step_programs(const execution_pipeline::Timeline& timeline, const step_schedule::Declarations& schedule,
                          std::multimap<size_t, std::unique_ptr<chain_exec::ExecBase>>& prepared,
                          chain_exec::StepSelection& selection, Order& order, StepValueMetadata* metadata=nullptr,
                          chain_exec::StepSelection* previous_flush=nullptr) {
  step_schedule::Positions local_positions;
  auto& positions=metadata ? metadata->positions : local_positions;
  bool assigned=metadata && metadata->assigned && !selection.programs.empty();
  if (!assigned) {
    positions={};
    const auto kernels=step_schedule::compose_references(timeline, schedule, &positions);
    auto& candidate = previous_flush ? *previous_flush : selection;
    assigned=choose_step_images(kernels, candidate);
    if (assigned && previous_flush) selection = candidate;
    if(metadata)metadata->assigned=assigned;
  }
  if (!assigned) return;  // no kernels were declared
  size_t next = 0;
  for (auto& [start, execution] : prepared) {
    if (!execution) continue;
    const size_t first = positions.submissions.at(next);
    const size_t count = metadata ? metadata->kernel_counts.at(next) : execution->declared_kernels().size();
    ++next;
    if (!count) continue;
    execution->selected_kernels.assign(selection.programs.begin() + first, selection.programs.begin() + first + count);
    const auto& program = selection.programs.at(first);
    if (!std::all_of(execution->selected_kernels.begin(), execution->selected_kernels.end(),
                     [&](const auto& other) { return other == program; }))
      chain_exec::g_split_submissions.fetch_add(1, std::memory_order_relaxed);
  }
  for (const auto& [node, position] : positions.producers)
    assign_dw_images(order[node]->dw_inputs.get(),position,schedule.producers.at(node),selection,order[node]->dw_program);
  for (const auto& [node, position] : positions.optimizers) {
    auto& optimizer = order[node]->optimizer;
    TORCH_CHECK(optimizer, "optimizer schedule does not match its plan");
    assign_optimizer_images(*optimizer, position, schedule.optimizers.at(node), selection);
  }
}

// Several roots at once (a full flush): one order, so chains across them match.
void run_deferred_all(const std::vector<std::shared_ptr<DeferredNode>>& roots) {
  ScopedNativeSpan gather("plan.collect_graph");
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
  gather.finish();
  if (order.empty()) return;
  for (const auto& node : order) {
    node->optimizer.reset();
    node->dw_recipe.reset();
    node->dw_inputs.reset();
    node->logical_bf16_outputs.clear();
    node->logical_bf16_values.clear();
    node->composite_recipe.reset();
    node->deferred_engine.reset();
    node->dw_program.reset();
  }
  g_lg_flushes.fetch_add(1, std::memory_order_relaxed);
  // The step plan's submissions, each run at its start node (its first
  // stage's, or a FromDx2 stage's conv backward before it; the planner put
  // everything it reads before that); their conv and add nodes are then done.
  std::multimap<size_t, ForwardChain> chains;
  std::multimap<size_t, BackwardChain> bchains;
  std::vector<size_t> scalar_norms;
  flat_composite::Operations composite_operations;
  std::map<size_t,max_pool_plan::Operation> stripe_pools;
  std::map<size_t,step_graph::Read> tiled_pools;
  std::map<size_t,spatial_window::Geometry> spatial_convolutions, spatial_backwards;
  std::map<size_t,spatial_window::WeightGradient> spatial_weight_gradients;
  std::map<size_t,grouped_spatial::Geometry> grouped_forwards, grouped_backwards, grouped_weight_gradients;
  std::map<size_t,std::array<step_graph::Read,3>> tiled_pool_backwards;
  std::map<size_t,adaptive_pool::SweepPlan> adaptive_pools;
  std::map<size_t,adaptive_pool::SweepPlan> adaptive_float_pools;
  std::map<size_t,float_loss_plan::Operation> float_losses;
  std::map<size_t,size_t> compact_zeros;
  std::map<size_t,bf16_mse_plan::Operation> bf16_mse_operations;
  std::vector<size_t> threshold_backward_rows;
  std::vector<size_t> conv_biases;
  std::vector<size_t> bn_running_updates;
  std::map<size_t,scalar_fold_plan::Operation> scalar_folds;
  std::map<size_t,float_ce_plan::Operation> float_ce_operations;
  std::map<size_t,image_linear::Plan> image_linears;
  std::map<size_t,dense_linear::Logical> dense_linears;
  std::map<size_t,dense_linear::Backward> dense_backwards;
  std::map<size_t,dense_linear_exec::AddPlan> dense_adds;
  auto& cache = step_plan_cache();
  // Cache lifetime is not execution lifetime. Even an active flush can
  // release an older completed submission when the instruction heap is full.
  // A record's mutex, not the arena's active count, protects in-flight BOs.
  static const bool evictor = [] {
    instr_evictors().push_back([] {
      auto& cache = step_plan_cache();
      std::unique_lock<std::mutex> lock(cache.mutex, std::try_to_lock);
      if (!lock) return false;
      std::vector<instruction_cache::Candidate> candidates;
      for (auto& [key, e] : cache.entries) {
        if (!e.arena) continue;
        std::lock_guard<std::mutex> records(e.arena->instr_mutex);
        const bool active = e.arena->active.load() > 0;
        for (const auto& in : e.arena->instr) candidates.push_back({in, active});
      }
      return instruction_cache::evict_completed(candidates, g_replay_instr);
    });
    return true;
  }();
  (void)evictor;
  std::shared_ptr<ReplayArena> arena;
  bool has_plan = false;
  std::shared_ptr<const execution_pipeline::Timeline> timeline;
  std::shared_ptr<const step_graph::Dataflow> provenance;
  std::shared_ptr<const std::vector<dw_execution::Declaration>> dw_declarations;
  std::shared_ptr<const step_plan::Plan> shape_plan;
  std::shared_ptr<std::shared_ptr<StepValueMetadata>> value_slot;
  std::shared_ptr<chain_exec::StepSelection> flush_selection;
  auto packing = std::make_shared<parameter_layout::Demands>();
  std::map<std::string, std::vector<std::pair<size_t,uint64_t>>> batch_scope;
  if (chain_dry_run().on || chain_exec_enabled()) {
    ScopedMappedCpu plan_phase("npu_chain.plan");
    ScopedNativeSpan build_graph("plan.graph_metadata");
    const auto g = step_plan::graph_of(order);
    build_graph.finish();
    ScopedNativeSpan describe("plan.ready_boundaries");
    chain_exec::ReadyCopyTargets boundaries;
    std::unique_lock<std::mutex> replays_lock(cache.mutex,std::defer_lock);
    for (;;) {
      replays_lock.lock();
      const auto revision=cache.revision;
      const auto writes=step_plan::catalogue().value_writes;
      replays_lock.unlock();
      boundaries=chain_exec::describe_ready_copy_targets(g,order,writes);
      replays_lock.lock();
      if (revision==cache.revision) break;
      replays_lock.unlock();
    }
    describe.finish();
    has_plan = chain_exec_enabled();
    auto& entry = cache.get(g,boundaries.parents,boundaries.provenance);
    // Only a flush with submissions needs an arena (the small flushes of host
    // reads would push the step's out).
    const bool runs = !entry.plan->optimizer_steps.empty() || !entry.plan->dw_declarations.empty() ||
        std::any_of(entry.plan->subs.begin(), entry.plan->subs.end(),
                    [](const step_plan::Submission& sub) { return !sub.stages.empty(); });
    if (has_plan && runs) arena=cache.acquire_arena(entry);
    const auto& plan = *entry.plan;
    if(!has_plan && lazy_debug())for(const auto& [node,operation]:plan.float_losses)
      if(operation.mode==float_loss_plan::Mode::LogSigmoid)
        std::fprintf(stderr,"lazy Float #%lu mode=%u executor skipped: chain disabled\n",
            (unsigned long)order.at(node)->seq,unsigned(operation.mode));
    if (has_plan) {
      timeline = plan.timeline;
      provenance = plan.dataflow;
      scalar_norms=plan.scalar_norms;
      composite_operations=plan.composite_operations;
      tiled_pools=plan.tiled_pools;
      spatial_convolutions=plan.spatial_convolutions;
      spatial_backwards=plan.spatial_backwards;
      spatial_weight_gradients=plan.spatial_weight_gradients;
      grouped_forwards=plan.grouped_forwards;
      grouped_backwards=plan.grouped_backwards;
      grouped_weight_gradients=plan.grouped_weight_gradients;
      tiled_pool_backwards=plan.tiled_pool_backwards;
      stripe_pools=plan.stripe_pools;
      adaptive_pools=plan.adaptive_pools;
      adaptive_float_pools=plan.adaptive_float_pools;
      float_losses=plan.float_losses;
      compact_zeros=plan.compact_zeros;
      if(lazy_debug())for(size_t node=0;node<order.size();++node)
        if(const auto* input=step_plan::T(g[node],0); input && input->dtype=="Float" &&
            order[node]->op.schema().name()=="aten::log_sigmoid_forward" && !float_losses.count(node))
          std::fprintf(stderr,"lazy Float #%lu mode=%u planner did not admit: %s\n",
              (unsigned long)order[node]->seq,unsigned(float_loss_plan::Mode::LogSigmoid),plan.placement.at(node).c_str());
      bf16_mse_operations=plan.bf16_mse_operations;
      threshold_backward_rows=plan.threshold_backward_rows;
      conv_biases=plan.conv_biases;
      bn_running_updates=plan.bn_running_updates;
      scalar_folds=plan.scalar_folds;
      float_ce_operations=plan.float_ce_operations;
      image_linears=plan.image_linears;
      dense_linears=plan.dense_linears;
      dense_backwards=plan.dense_backwards;
      dense_adds=plan.dense_adds;
      for(const auto& [node,recipe]:composite_operations)order.at(node)->composite_recipe=recipe;
      dw_declarations={entry.plan,&plan.dw_declarations};
      for (const auto& producer : plan.deferred_producers) {
        order[size_t(producer.node)]->deferred_engine = producer.engine;
        batch_scope[producer.engine].push_back({size_t(producer.node), order[size_t(producer.node)]->seq});
      }
      for (const auto& step : plan.optimizer_steps) {
        auto& node = *order[size_t(step.node)];
        node.optimizer = step_plan::bind_optimizer(step, plan.deferred_producers,
            [&](size_t producer) { return order.at(producer)->seq; }, packing, optimizer_execution::Origin::Captured);
      }
      for (const auto& dw : plan.dw_declarations) order[size_t(dw.node)]->dw_recipe = dw.recipe;
      shape_plan = entry.plan;
      value_slot = entry.values;
      flush_selection = entry.flush_selection;
    }
    for (const auto& sub : plan.subs) {
      if (sub.stages.empty()) continue;
      if (chain_dry_run().on) chain_dry_run().found.push_back(step_plan::describe_submission(g, plan, sub));
      if (lazy_debug()) {
        const auto rss = execution_pipeline::parent_rss();
        std::fprintf(stderr, "lazy plan: %s %s RssAnon=%lld kB\n", sub.executor.c_str(),
                     step_plan::describe_submission(g, plan, sub).c_str(), rss.anon_kb);
      }
      // In-place node handlers execute at the same graph event, under the
      // node's dispatch/error context, not through the per-op fallback hook.
      if (step_plan::catalogue().node_handlers.count(sub.executor)) continue;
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
    ReplayArena* mine;
    explicit Arena(ReplayArena* a) : mine(a) {
      if (a) {
        a->next = a->next_instr = 0;
        ++a->active;
      }
      g_replay = a;
    }
    ~Arena() {
      if (mine) --mine->active;
      g_replay = was;
    }
  } arena_scope(arena.get());
  // A flush inside a chain's preparation (a read of a pending input the
  // planner missed) runs its nodes per op, never a chain again.
  thread_local bool in_chain = false;
  std::unordered_map<size_t, LazyResult> lazy;
  chain_exec::SavedSources saved_sources;
  // Multiple submissions may share an event. Keep preparation insertion order,
  // and release each owner before the next submission. lazy outlives them.
  std::multimap<size_t, std::unique_ptr<chain_exec::ExecBase>> prepared;
  // Snapshot actual host-produced storage versions at each graph event.
  // A producer may publish several outputs in different representations.
  std::vector<std::unordered_set<int64_t>> fell_back(order.size());
  std::vector<uint8_t> dw_geometry_declined(order.size(), 0);
  if(has_plan && in_chain && lazy_debug())
    for(const auto& [node,operation]:float_losses)
      if(operation.mode==float_loss_plan::Mode::LogSigmoid)
        std::fprintf(stderr,"lazy Float #%lu mode=%u executor skipped: nested chain\n",
            (unsigned long)order.at(node)->seq,unsigned(operation.mode));
  if (has_plan && !in_chain) {
    // Debug memory receipt for whole-step preparation phases.
    const auto rss_phase = [](const char* phase) {
      if (!lazy_debug()) return;
      const auto rss = execution_pipeline::parent_rss();
      std::fprintf(stderr, "lazy prepare phase %s RssAnon=%lld kB\n", phase, rss.anon_kb);
    };
    rss_phase("start");
    // No graph node, pending writer, input pack or hardware context load may
    // run while constructing forward/backward geometry/output declarations.
    for (auto& [start, chain] : chains)
      prepared.emplace(start, prepare_forward_chain(std::move(chain), order, provenance));
    rss_phase("forward chains");
    for (auto& [start, chain] : bchains)
      prepared.emplace(start, prepare_backward_chain(std::move(chain), order, lazy, provenance));
    rss_phase("backward chains");
    for(const auto node:scalar_norms) {
      const auto* read=provenance->read(node,0);
      const auto output=read?provenance->output(*read):std::nullopt;
      if(read && read->producer && output && *read->producer<node) {
        const auto producer=*read->producer;
        const auto& origin=*order.at(producer);
        const auto* lowering=step_plan::catalogue().find(origin.op.schema().name()+"."+origin.op.schema().overload_name());
        const auto dense=dense_backwards.find(producer);
        const bool dense_weight=dense!=dense_backwards.end() && dense->second.need_weight && *output==0;
        const bool conv_weight=origin.dw_recipe && lowering && !lowering->deferred_batch.empty() &&
            lowering->deferred_output==output;
        const auto* root=provenance->output_write(*read);
        if((dense_weight || conv_weight) && root && logical_norm_read::range(read->view,root->view))
          logical_norm_read::demand(order,producer,*output);
      }
      prepared.emplace(node,norm_exec::prepare(node,order,provenance));
    }
    for(const auto& [node,recipe]:composite_operations)
      prepared.emplace(node,composite_exec::prepare(recipe,order,provenance));
    for(const auto& [node,pool]:stripe_pools)
      prepared.emplace(node,max_pool_stripe_exec::prepare(node,pool,order,provenance));
    for(const auto& [node,read]:tiled_pools)
      prepared.emplace(node,tiled_pool_exec::prepare(node,read,order,provenance));
    for(const auto& [node,shape]:spatial_convolutions)
      prepared.emplace(node,spatial_window_exec::prepare(node,shape,order,provenance));
    for(const auto& [node,shape]:spatial_backwards)
      prepared.emplace(node,spatial_window_exec::prepare(node,shape,order,provenance,&lazy));
    for(const auto& [node,shape]:spatial_weight_gradients)
      prepared.emplace(node,spatial_dw_exec::prepare(node,shape,order,provenance,lazy));
    using grouped_spatial::Pass;
    for(const auto& [node,shape]:grouped_forwards)
      prepared.emplace(node,grouped_spatial_exec::prepare(node,shape,Pass::Forward,order,provenance,lazy));
    for(const auto& [node,shape]:grouped_backwards)
      prepared.emplace(node,grouped_spatial_exec::prepare(node,shape,Pass::InputGradient,order,provenance,lazy));
    for(const auto& [node,shape]:grouped_weight_gradients)
      prepared.emplace(node,grouped_spatial_exec::prepare(node,shape,Pass::WeightGradient,order,provenance,lazy));
    for(const auto& [node,reads]:tiled_pool_backwards)
      prepared.emplace(node,tiled_pool_backward_exec::prepare(node,reads,
          reads[2].producer && tiled_pools.count(*reads[2].producer),order,provenance));
    for(const auto& [node,operation]:adaptive_pools)
      prepared.emplace(node,adaptive_pool_exec::prepare(node,operation,order,provenance));
    for(const auto& [node,operation]:adaptive_float_pools)
      prepared.emplace(node,adaptive_float_pool_exec::prepare(node,operation,order,provenance));
    for(const auto& [node,bytes]:compact_zeros)
      prepared.emplace(node,compact_zero_exec::prepare(node,bytes,order,provenance));
    for(const auto& [node,operation]:float_losses) {
      auto execution=float_loss_exec::prepare(node,operation,order,provenance);
      if(!execution && operation.mode==float_loss_plan::Mode::LogSigmoid && lazy_debug())
        std::fprintf(stderr,"lazy Float #%lu mode=%u executor unavailable: enabled=%d\n",
            (unsigned long)order.at(node)->seq,unsigned(operation.mode),int(chain_exec::execution_enabled(float_loss_exec::contract)));
      prepared.emplace(node,std::move(execution));
    }
    rss_phase("norm/composite/pool/float-loss");
    for(const auto node:threshold_backward_rows)
      prepared.emplace(node,threshold_backward_rows_exec::prepare(node,order,provenance));
    for(const auto& [node,operation]:bf16_mse_operations)
      prepared.emplace(node,bf16_mse_exec::prepare(node,operation,order,provenance));
    for(const auto node:conv_biases)
      prepared.emplace(node,column_bias_exec::prepare(node,order,provenance));
    rss_phase("mse/conv-bias");
    for(const auto node:bn_running_updates)
      prepared.emplace(node,bn_running_exec::prepare(node,order,provenance));
    for(const auto& [node,operation]:scalar_folds)
      prepared.emplace(node,scalar_fold_exec::prepare(node,operation,order,provenance));
    for(const auto& [node,operation]:float_ce_operations)
      prepared.emplace(node,float_ce_exec::prepare(node,operation,order,provenance));
    for(const auto& [node,operation]:image_linears)
      prepared.emplace(node,image_linear_exec::prepare(node,operation,order,provenance));
    for(const auto& [node,operation]:dense_linears)
      prepared.emplace(node,dense_linear_exec::prepare(node,operation,order,provenance));
    for(const auto& [node,operation]:dense_backwards)
      prepared.emplace(node,dense_linear_exec::prepare(node,operation,order,provenance));
    for(const auto& [node,operation]:dense_adds)
      prepared.emplace(node,dense_linear_exec::prepare(node,operation,order,provenance));
    rss_phase("bn/scalar/ce/image-linear");
    for (const auto& [start, execution] : prepared) {
      if (execution) execution->host_producers = &fell_back;
    }
    // Declarations have no device owners. Build the global table only after
    // every local producer layout exists, before planning row handoffs.
    ScopedMappedCpu values_phase("npu_chain.value_metadata");
    auto bindings=step_value_bindings(order,prepared);
    auto metadata=*value_slot;
    const bool hit=metadata && metadata->bindings==bindings;
    for (auto& [event,execution]:prepared) if (execution) execution->packing=packing;
    if (hit) {
      size_t ordinal=0;
      for (auto& [event,execution]:prepared) {
        const auto& recipe=metadata->handoffs.at(ordinal++);
        if (execution && recipe) { recipe(*execution);execution->rebind_row_versions(); }
      }
      for (const auto& [node,inputs]:metadata->dw_inputs)
        order.at(node)->dw_inputs=std::make_shared<DwInputPreparation>(inputs);
    } else {
      metadata=std::make_shared<StepValueMetadata>();
      metadata->bindings=std::move(bindings);
      metadata->schedule=step_plan::deferred_schedule(*shape_plan);
      auto& values=metadata->values;
      auto& schedule=metadata->schedule;
      bool cacheable=true;
      for (const auto& [event,execution]:prepared) if (execution) execution->declare_input_formats(values);
      if (dw_declarations) for (const auto& declaration : *dw_declarations)
        declare_dw_input_formats(declaration,*provenance,values);
      values.resolve_consumers(*provenance);
      for (const auto& [event,execution]:prepared) if (execution) execution->declare_values(values);
      for (auto& [event,execution]:prepared) {
        if (!execution) continue;
        try {
          execution->plan_row_handoffs(values);
        } catch (const std::invalid_argument& error) {
          execution->skip(error.what());
          execution.reset();
          cacheable=false;
        }
      }
      rss_phase("declare values/row handoffs");
      for (const auto& [event,execution]:prepared) if (execution) {
        auto kernels=execution->declared_kernels();
        if (const auto* column = dynamic_cast<const column_bias_exec::Exec*>(execution.get());
            column && column->ordered_dw && column->recipe) {
          auto& dw = schedule.producers.at(event).deferred;
          TORCH_CHECK(!dw.empty(), "ordered transposed bias has no dW stage");
          dw.front().needs.capabilities.insert(kernels.front().needs.capabilities.begin(),
                                               kernels.front().needs.capabilities.end());
        }
        metadata->kernel_counts.push_back(kernels.size());
        if (kernels.empty()) cacheable=false;  // do not freeze a declined operand/executor
        schedule.submissions.emplace(event,std::move(kernels));
      }
      rss_phase("declared kernels");
      if (dw_declarations) for (const auto& declaration:*dw_declarations) {
        std::shared_ptr<DwInputPreparation> inputs;
        try {
          inputs=describe_dw_field_inputs(declaration,*provenance,order,values);
        } catch (const std::invalid_argument& error) {
          dw_geometry_declined.at(size_t(declaration.node)) = 1;
          cacheable=false;
          if (lazy_debug()) std::fprintf(stderr, "lazy dW input geometry declined: %s\n", error.what());
          continue;
        }
        if (!inputs) continue;
        const auto node=size_t(declaration.node);
        auto& producer=schedule.producers.at(node);
        for (const auto& operand:inputs->operands) producer.registration.emplace_back(operand.read.needs,true);
        for(const auto& operand:inputs->composites)
          if(operand.projection)producer.registration.emplace_back(operand.projection->tiles.front().work.needs,true);
        for(const auto& operand:inputs->rows)producer.registration.emplace_back(program_stream::catalogue().select("copy",std::nullopt).needs,operand.optional_copy);
        if (cacheable) metadata->dw_inputs.emplace(node,*inputs);
        order.at(node)->dw_inputs=std::move(inputs);
      }
      rss_phase("dW inputs");
      if (cacheable) {
        size_t consumer=0;
        for (auto& [event,execution]:prepared) {
          metadata->handoffs.push_back(execution ? execution->snapshot_row_recipe() : chain_exec::ExecBase::RowRecipe{});
          metadata->saved.push_back(execution ? execution->describe_saved_requirements(consumer,event) : chain_exec::SavedRequirements{});
          if(execution)execution->rebind_row_versions();
          ++consumer;
        }
        *value_slot=metadata;
      }
    }
    if (timeline) {
      {
        auto& log = chain_exec::submission_log();
        std::lock_guard<std::mutex> lock(log.mutex);
        if (log.lowered_on) log.schedules.push_back(step_schedule::compose(*timeline, metadata->schedule));
      }
      ScopedNativeSpan span("plan.select_images");
      select_step_programs(*timeline,metadata->schedule,prepared,metadata->selection,order,metadata.get(),flush_selection.get());
    }
    rss_phase("program selection");
    size_t consumer=0;
    for (const auto& [event,execution]:prepared) {
      if (execution) execution->connect_saved_sources(saved_sources,consumer,event,
          metadata->saved.empty() ? nullptr : &metadata->saved.at(consumer));
      ++consumer;
    }
  }
  // Batch starts belong to the pure plan. Deferred jobs only execute them.
  struct PlanStart {
    bool was = g_dw_start_by_plan;
    explicit PlanStart(bool on) { g_dw_start_by_plan = on; }
    ~PlanStart() { g_dw_start_by_plan = was; }
  } plan_start(has_plan);
  const auto column_bias_for = [](size_t event, const auto& owner) -> column_bias_exec::Exec* {
    auto* column = dynamic_cast<column_bias_exec::Exec*>(owner.get());
    TORCH_INTERNAL_ASSERT(!column || (column->node == event && column->read_event == event));
    return column;
  };
  auto execute_planned_node = [&](size_t i) {
    ScopedNativeSpan span("deferred.planned_node");
    if (const auto& preparation = order[i]->dw_inputs) {
      const auto host = [&](const step_graph::Read& read) {
        return read.producer && fell_back.at(*read.producer).count(read.view.sid);
      };
      bool blocked = dw_geometry_declined[i];
      for (const auto& operand : preparation->rows) blocked = blocked || host(operand.read);
      for (const auto& operand : preparation->composites) blocked = blocked || host(operand.read);
      for (const auto& operand : preparation->operands) blocked = blocked || host(operand.read.read);
      if (blocked) { order[i]->dw_program.reset(); order[i]->dw_inputs.reset(); }
    } else if (dw_geometry_declined[i]) order[i]->dw_program.reset();
    std::vector<std::pair<int64_t, c10::weak_intrusive_ptr<c10::StorageImpl>>> observed_writes;
    if (provenance && !order[i]->done) {
      torch::jit::Stack arguments;
      if (node_arguments(*order[i], arguments))
        for (const auto& write : provenance->writes.at(i)) {
          const auto* arg = std::get_if<step_graph::Argument>(&write.origin);
          if (const auto* alias = std::get_if<step_graph::AliasedOutput>(&write.origin)) arg = &alias->argument;
          if (!arg) continue;
          const auto& tensor = adam_engine::tensor_argument_at(*arg, arguments, 0);
          if (tensor.defined() && is_xdna(tensor))
            observed_writes.emplace_back(write.view.sid, tensor.storage().getWeakStorageImpl());
        }
    }
    std::vector<std::pair<row_declarations::Written, chain_exec::WrittenSource>> written_sources;
    if (provenance)
      for (const auto& write : provenance->writes.at(i)) {
        const row_declarations::Written key{i, write.view.sid};
        if (!saved_sources.wanted(key) || saved_sources.find(key) ||
            std::any_of(written_sources.begin(), written_sources.end(), [&](const auto& source) { return source.first.sid == key.sid; })) continue;
        if (auto source = chain_exec::prepare_written_source(*order[i], write)) written_sources.emplace_back(key, std::move(*source));
      }
    // The eager max-pool implementation always computes values on the host,
    // including its mapped-row path. That path may write into an NPU BO, so
    // the presence of rows->npu alone does not identify its producer outcome.
    const bool eager_host_pool = !order[i]->done && !order[i]->prepared_results && !lazy.count(i) &&
        order[i]->op.schema().name()=="aten::max_pool2d_with_indices";
    auto fallback = execution_pipeline::find_submission_at(prepared, i,
        [&](const auto& owner) { return column_bias_for(i, owner) != nullptr; });
    ConvBiasFallbackScope local_bias{order[i].get(),{}, {}};
    if (fallback != prepared.end()) {
      if (auto* column = column_bias_for(i, fallback->second)) {
        if (column->ordered_dw)
          local_bias.ordered_leg = [column](auto& job, const auto& original) {
            return column->attach_ordered_leg(job, original);
          };
        local_bias.call = [&,column] {
          at::Tensor result;
          column->returned = &result;
          TORCH_CHECK(chain_exec::run_prepared(fallback->second) && result.defined(),
                      "XDNA missing coverage: selected conv bias fallback cannot read original dY");
          return result;
        };
      }
    }
    {
    struct RestoreBiasScope {
      ConvBiasFallbackScope* previous;
      ~RestoreBiasScope() { conv_bias_fallback=previous; }
    } restore_bias{std::exchange(conv_bias_fallback,local_bias.call?&local_bias:nullptr)};
    if (auto it = lazy.find(i); it != lazy.end() && !order[i]->done) {
      copy_receipt(order[i].get(),"attached","planned lazy result");
      run_lazy_result(*order[i], it->second);
    } else {
      if (!order[i]->done && shape_plan) {
        const auto& why=shape_plan->placement.at(i);
        if(why==step_plan::kAdamDeviceBookkeeping) {
          record_host_placement(c10::str(order[i]->op.schema().name()," ",why));
        } else if (why.starts_with("host:")) {
          record_host_placement(c10::str(order[i]->op.schema().name(), " ", why));
          if (copy_receipts_enabled() && is_copy_site(*order[i]))
            copy_receipt(order[i].get(),"planner_decline",why.c_str());
        }
      }
      execute_node(*order[i]);
    }
    }
    // An actual dW claim bypasses the callable. Release the unused saved
    // dY reader at the same event, not at the end of the entire flush.
    if (fallback != prepared.end()) prepared.erase(fallback);
    if (provenance) {
      for (const auto& write : provenance->writes.at(i))
        if (const auto* output = std::get_if<step_graph::Output>(&write.origin))
          if (output->index < order[i]->outputs.size())
            observed_writes.emplace_back(write.view.sid, order[i]->outputs[output->index]);
      for (const auto& [sid, weak] : observed_writes) {
        const auto storage = weak.lock();
        auto* allocation = storage ? xdna_allocation_of(storage.get()) : nullptr;
        if (!allocation) continue;
        bool pending_host;
        { std::lock_guard<std::mutex> lock(allocation->pending_mutex); pending_host = bool(allocation->pending_host_write); }
        bool virtual_value, host_rows;
        { std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
          const auto& value = allocation->virtual_value;
          virtual_value = bool(value);
          host_rows = value && value->rows && !value->rows->npu; }
        if (eager_host_pool || pending_host || allocation->pending_value.load(std::memory_order_acquire) || host_rows ||
            (allocation->coherency == XdnaCoherency::HostDirty && !virtual_value))
          fell_back[i].insert(sid);
      }
    }
    for (size_t index = 0; index < order[i]->outputs.size(); ++index) {
      const row_declarations::Output output{i, index};
      if (saved_sources.wanted(output)) {
        if (auto value = chain_exec::capture_saved_source(*order[i],index)) saved_sources.publish(output, std::move(*value));
      }
    }
    for (const auto& [written, source] : written_sources)
      if (auto rows = chain_exec::capture_written_source(*order[i], source))
        saved_sources.publish(written, chain_exec::SavedSource{std::move(*rows)});
  };
  if (!timeline) {
    for (size_t i = 0; i < order.size(); ++i) execute_planned_node(i);
    return;
  }
  for (const auto& event : *timeline) {
    if (const auto* prepared_event = std::get_if<execution_pipeline::Prepared>(&event)) {
      const size_t i = prepared_event->node;
      // A backward chain can share this event. Only the column-bias entry
      // waits for the original node to supply its one-shot result slot.
      const auto reserved = [&](const auto& owner) { return column_bias_for(i, owner) != nullptr; };
      if (chain_exec_enabled() && !in_chain) {
        in_chain = true;
        struct Reset {
          ~Reset() { in_chain = false; }
        } reset;
        // As a node's execution: a host read of a chain input then runs only
        // its producer if pending (the planner put those before the chain),
        // never writers recorded later (the optimizer's update of a weight).
        LazyInside inside;
        execution_pipeline::run_submissions_at(prepared, i, chain_exec::run_prepared, reserved);
      } else {
        execution_pipeline::run_submissions_at(prepared, i, [&](auto& execution) {
          if(lazy_debug())if(const auto* loss=dynamic_cast<const float_loss_exec::Exec*>(execution.get());
              loss && loss->operation.mode==float_loss_plan::Mode::LogSigmoid)
            std::fprintf(stderr,"lazy Float #%lu mode=%u executor skipped: chain_enabled=%d in_chain=%d\n",
                (unsigned long)order.at(loss->node)->seq,unsigned(loss->operation.mode),int(chain_exec_enabled()),int(in_chain));
          execution.reset();
        }, reserved);
      }
    } else if (const auto* node = std::get_if<execution_pipeline::Node>(&event)) {
      execute_planned_node(node->node);
    } else {
      const auto& batch = std::get<execution_pipeline::Batch>(event);
      std::vector<uint64_t> scope, available;
      for (const auto& [node, sequence] : batch_scope.at(batch.engine)) {
        scope.push_back(sequence);
        if (node <= batch.node) available.push_back(sequence);
      }
      deferred_batch_starters().at(batch.engine)(deferred_batches::Demand(std::move(scope), std::move(available)));
    }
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
void lazy_flush_pending();
void lazy_flush_all() {
  if (!lazy_graph_enabled() || g_lazy_inside) return;
  lazy_flush_pending();
}

// Whether a host read of `storage` (.item()) can run only the pending nodes
// it depends on.  A scalar read flushes the whole pending graph: it ends the
// step (loss.item() after opt.step()), and the step is planned as one graph.
// A read whose dependency closure no other pending node depends on (no
// ordering edge, no input it produced, no recorded read of a storage it
// writes) cuts no edge of that graph, so flushing the rest gains nothing and
// splits the step: torchvision's Normalize checks (std == 0).any() mid
// forward, which put the forward in a flush without its backward (no
// activation copies for the dW, step 7.4).  Only a read at the recording
// frontier qualifies: its closure is nonempty and recorded after every other
// pending node, a value the program just computed while still building the
// step.  Pending work recorded after it (a step-end loss.item() after
// backward and the optimizer, or a shape-learning step whose forward ran
// eagerly) keeps the full flush and the step boundary.  The closure is
// gathered as run_deferred_all gathers it.
bool scalar_read_isolated(c10::StorageImpl* storage) {
  std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
  std::vector<std::shared_ptr<DeferredNode>> todo;
  std::unordered_set<DeferredNode*> closure;
  auto need = [&](const std::shared_ptr<DeferredNode>& d) {
    if (d && !d->done && closure.insert(d.get()).second) todo.push_back(d);
  };
  if (auto* marker = marker_of(storage)) need(marker->node);
  if (auto* access = lazy_access_of(storage)) {
    for (const auto& w : access->writers) need(w);
  }
  // A value already computed (the shape-learning steps run eagerly) needs
  // nothing: the read keeps its step boundary and runs everything pending.
  if (closure.empty()) return false;
  std::vector<c10::StorageImpl*> written;
  auto writes_of = [&](const DeferredNode& n) {
    for (const auto& o : n.outputs) {
      if (auto s = o.lock()) written.push_back(s.get());
    }
    for (const auto& ww : n.weak_writes) {
      for (const auto& v : ww.views) {
        if (auto s = v.storage.lock()) written.push_back(s.get());
      }
    }
  };
  while (!todo.empty()) {
    auto n = std::move(todo.back());
    todo.pop_back();
    writes_of(*n);
    for (const auto& d : n->after) need(d);
    for (const auto& iv : n->inputs) {
      for_each_tensor(iv, [&](const at::Tensor& t) {
        if (!is_xdna(t)) return;
        if (auto* marker = marker_of(t.storage().unsafeGetStorageImpl())) need(marker->node);
      });
    }
    for (const auto& ww : n->weak_writes) {
      for (const auto& v : ww.views) {
        if (auto s = v.storage.lock()) {
          if (auto* marker = marker_of(s.get())) need(marker->node);
        }
      }
    }
  }
  auto inside = [&](const DeferredNode* d) { return d && closure.count(const_cast<DeferredNode*>(d)) != 0; };
  // A recorded read (or write) of a storage the closure writes, by a node
  // outside it.
  for (auto* s : written) {
    if (auto* access = lazy_access_of(s)) {
      for (const auto& r : access->readers) {
        if (auto rn = r.lock(); rn && !rn->done && !inside(rn.get())) return false;
      }
      for (const auto& w : access->writers) {
        if (w && !w->done && !inside(w.get())) return false;
      }
    }
  }
  uint64_t first = UINT64_MAX;
  for (auto* d : closure) first = std::min(first, d->seq);
  for (const auto& wp : lazy_pending()) {
    auto n = wp.lock();
    if (!n || n->done || inside(n.get())) continue;
    // Work recorded after the value: the program has moved past it (a
    // step-end loss.item() after backward and the optimizer).
    if (n->seq > first) return false;
    for (const auto& d : n->after) {
      if (inside(d.get())) return false;
    }
    bool reads = false;
    for (const auto& iv : n->inputs) {
      for_each_tensor(iv, [&](const at::Tensor& t) {
        if (reads || !is_xdna(t)) return;
        if (auto* marker = marker_of(t.storage().unsafeGetStorageImpl()); marker && inside(marker->node.get())) reads = true;
      });
    }
    if (reads) return false;
  }
  return true;
}
void lazy_flush_pending() {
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
  std::vector<uint8_t> arg_read_write; // written arguments also explicitly read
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
    // Learn: the meta kernel's returns (sizes, strides, dtype), compared with
    // the learned ones (debug log: may meta shapes replace the learning run?).
    std::shared_ptr<const std::vector<DeferredOutMeta>> meta_guess;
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
  info->arg_read_write.assign(args.size(), 0);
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
  for (size_t i = 0; i < args.size(); ++i)
    if (step_graph::batch_norm_running_write(name, i))
      info->arg_write[i] = info->arg_read_write[i] = 1;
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
    const auto optional = ret.type()->cast<c10::OptionalType>();
    // Fresh optional Tensor slots use the same positional Meta/marker ABI.
    // An absent slot remains None; reject aliasing and other optional types.
    const bool fresh_optional_tensor = optional && !ret.alias_info() &&
        optional->getElementType()->kind() == c10::TypeKind::TensorType;
    if (ret.type()->kind() != c10::TypeKind::TensorType && !fresh_optional_tensor) {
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
// The output metadata a catalogue op (one the step planner lowers) returns,
// so its first call records instead of running eagerly to learn it (step 6:
// no per-op work while a graph learns its shapes). The backend's conv hooks
// have no meta kernel; its BatchNorm keeps the saved statistics in the
// parameters' dtype (batch_norm_param_dtype; the meta kernel says float). Other catalogue ops return what
// their meta kernel says (gates: equal to the learned metadata in every zoo
// model). nullopt: learn from a run.
std::optional<std::vector<DeferredOutMeta>> declared_out_metas(const c10::OperatorHandle& op, const LazyOpInfo& info,
                                                               const torch::jit::Stack& stack, size_t base,
                                                               const torch::jit::Stack* meta_returns) {
  const std::string name = op.schema().name() + "." + op.schema().overload_name();
  if (name != "aten::clone." && !step_plan::catalogue().find(name) && !step_plan::catalogue().value_views.count(name)) return std::nullopt;
  // A written argument sharing storage with another one (out= overlapping an
  // input): the eager run makes the op's own overlap checks (torch raises).
  // CPU scalars stay unchanged in lazy_meta_arg. Only device-number copies
  // still lose their wrapped-number flag when converted to meta tensors.
  const size_t n_args = stack.size() - base;
  for (size_t i = 0; i < n_args; ++i)
    if (stack[base + i].isTensor() && stack[base + i].toTensor().defined() &&
        is_xdna(stack[base + i].toTensor()) && stack[base + i].toTensor().unsafeGetTensorImpl()->is_wrapped_number())
      return std::nullopt;
  for (size_t i = 0; i < n_args; ++i) {
    if (!info.arg_write[i] || !stack[base + i].isTensor()) continue;
    const auto& written = stack[base + i].toTensor();
    for (size_t j = 0; j < n_args; ++j)
      if (j != i && stack[base + j].isTensor() && stack[base + j].toTensor().defined() && written.defined() &&
          stack[base + j].toTensor().is_alias_of(written))
        return std::nullopt;
  }
  auto fresh = [](const at::Tensor& t) {
    DeferredOutMeta m;
    m.defined = true;
    m.sizes = t.sizes().vec();
    { const auto cs = c10::contiguous_strides(t.sizes()); m.strides.assign(cs.begin(), cs.end()); }
    m.dtype = t.scalar_type();
    return m;
  };
  auto arg = [&](size_t i) -> const c10::IValue& { return stack[base + i]; };
  std::vector<DeferredOutMeta> metas;
  if (name == "aten::clone.") {
    const auto& schema = op.schema();
    if (n_args != 2 || schema.arguments().size() != 2 || schema.returns().size() != 1 ||
        schema.returns()[0].type()->kind() != c10::TypeKind::TensorType ||
        info.ret_alias != std::vector<int>{-1} || !arg(0).isTensor() ||
        !(arg(1).isNone() || (arg(1).isInt() &&
          (arg(1).toInt() == int64_t(at::MemoryFormat::Preserve) ||
           arg(1).toInt() == int64_t(at::MemoryFormat::Contiguous))))) return std::nullopt;
    const auto& input = arg(0).toTensor();
    if (!input.defined() || !is_xdna(input) || input.scalar_type() != at::kBFloat16 ||
        input.layout() != c10::kStrided || !input.is_contiguous() || input.is_neg() || input.is_conj() ||
        input.storage_offset() != 0 || input.dim() != 2) return std::nullopt;
    for (const auto size : input.sizes()) if (size <= 0) return std::nullopt;
    const auto strides = c10::contiguous_strides(input.sizes());
    if (!input.strides().equals(strides)) return std::nullopt;
    const auto bytes = input.storage().nbytes();
    if (bytes % sizeof(uint16_t) || size_t(input.numel()) != bytes / sizeof(uint16_t)) return std::nullopt;
    metas.push_back(fresh(input));
  } else if (name == "aten::_copy_from.") {
    const auto& schema = op.schema();
    if (n_args != 3 || schema.arguments().size() != 3 || schema.returns().size() != 1 ||
        schema.returns()[0].type()->kind() != c10::TypeKind::TensorType ||
        info.ret_alias != std::vector<int>{1} || !arg(0).isTensor() || !arg(1).isTensor())
      return std::nullopt;
    const auto& source = arg(0).toTensor();
    const auto& target = arg(1).toTensor();
    auto whole = [](const at::Tensor& t) {
      if (!t.defined() || !is_xdna(t) || t.scalar_type() != at::kBFloat16 ||
          t.layout() != c10::kStrided || !t.is_contiguous() || t.is_neg() || t.is_conj() ||
          t.storage_offset() != 0 || t.dim() == 0) return false;
      for (const auto size : t.sizes()) if (size <= 0) return false;
      const auto bytes = t.storage().nbytes();
      return bytes % sizeof(uint16_t) == 0 && size_t(t.numel()) == bytes / sizeof(uint16_t);
    };
    if (!whole(source) || !whole(target) || source.sizes() != target.sizes() || source.is_alias_of(target))
      return std::nullopt;
    auto m = fresh(target);
    m.strides = target.strides().vec();
    m.alias_arg = 1;
    return std::vector<DeferredOutMeta>{std::move(m)};
  } else if (name == "aten::convolution_overrideable.") {
    const auto& x = arg(0).toTensor();
    const auto& w = arg(1).toTensor();
    const auto out = at::convolution(at::empty(x.sizes(), x.options().device(c10::kMeta)),
                                     at::empty(w.sizes(), w.options().device(c10::kMeta)), std::nullopt,
                                     arg(3).toIntVector(), arg(4).toIntVector(), arg(5).toIntVector(), arg(6).toBool(),
                                     arg(7).toIntVector(), arg(8).toInt());
    metas.push_back(fresh(out));
  } else if (name == "aten::convolution_backward_overrideable.") {
    const auto mask = arg(9).toBoolList();
    const auto& x = arg(1).toTensor();
    const auto& w = arg(2).toTensor();
    const bool transposed = arg(6).toBool();
    const int64_t channels = transposed ? w.size(1) * arg(8).toInt() : w.size(0);
    const at::Tensor shapes[3] = {at::empty(x.sizes(), x.options().device(c10::kMeta)),
                                  at::empty(w.sizes(), w.options().device(c10::kMeta)),
                                  at::empty({channels}, w.options().device(c10::kMeta))};
    for (size_t j = 0; j < 3; ++j) metas.push_back(mask.get(j) ? fresh(shapes[j]) : DeferredOutMeta{});
  } else if (meta_returns) {
    const size_t r = op.schema().returns().size();
    if (meta_returns->size() < r) return std::nullopt;
    for (size_t j = meta_returns->size() - r; j < meta_returns->size(); ++j) {
      const auto& v = (*meta_returns)[j];
      DeferredOutMeta m;
      if (v.isTensor() && v.toTensor().defined()) {
        const auto& t = v.toTensor();
        m.defined = true;
        m.sizes = t.sizes().vec();
        m.strides = t.strides().vec();
        m.dtype = t.scalar_type();
      } else if (!v.isNone() && !(v.isTensor() && !v.toTensor().defined())) {
        return std::nullopt;  // a non-tensor return
      }
      metas.push_back(std::move(m));
    }
    if (name == "aten::native_batch_norm.") {
      // Eval mode returns empty statistics (the meta kernel says [C]): learn.
      if (metas.size() != 3 || !arg(5).toBool()) return std::nullopt;
      const auto& input = arg(0).toTensor();
      const auto weight = arg(1).toOptional<at::Tensor>();
      const auto running_mean = arg(3).toOptional<at::Tensor>();
      for (size_t j : {1, 2}) metas[j].dtype = batch_norm_param_dtype(input, weight, running_mean);
    }
  } else {
    return std::nullopt;
  }
  if (metas.size() != info.ret_alias.size()) return std::nullopt;
  for (size_t j = 0; j < metas.size(); ++j) {
    metas[j].alias_arg = info.ret_alias[j];
    if (metas[j].alias_arg >= 0) metas[j] = DeferredOutMeta{metas[j].alias_arg};
  }
  return metas;
}

LazyOpInfo::Entry lazy_meta_check(const c10::OperatorHandle& op, const LazyOpInfo& info,
                                  const torch::jit::Stack& stack, size_t base) {
  using State = LazyOpInfo::Entry::State;
  LazyOpInfo::Entry entry;
  if (info.shape_stable) {
    if (auto metas = declared_out_metas(op, info, stack, base, nullptr)) {
      entry.state = State::Ready;
      entry.metas = std::make_shared<const std::vector<DeferredOutMeta>>(std::move(*metas));
      return entry;
    }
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
    bool resized = false;
    for (size_t i = 0; i < meta_args.size() && !resized; ++i) {
      if (!info.arg_write[i]) continue;
      const auto& before = stack[base + i];
      const auto& after = meta_args[i];
      resized = before.isTensor() && after.isTensor() && before.toTensor().defined() &&
                !before.toTensor().sizes().equals(after.toTensor().sizes());
    }
    if (!resized)
      if (auto metas = declared_out_metas(op, info, stack, base, &ms)) {
        entry.state = State::Ready;
        entry.metas = std::make_shared<const std::vector<DeferredOutMeta>>(std::move(*metas));
        return entry;
      }
    if (lazy_debug()) {
      auto guess = std::make_shared<std::vector<DeferredOutMeta>>();
      const size_t r = op.schema().returns().size();
      for (size_t j = ms.size() >= r ? ms.size() - r : 0; j < ms.size(); ++j) {
        DeferredOutMeta m;
        if (ms[j].isTensor() && ms[j].toTensor().defined()) {
          const auto& t = ms[j].toTensor();
          m.defined = true;
          m.sizes = t.sizes().vec();
          m.strides = t.strides().vec();
          m.dtype = t.scalar_type();
        }
        guess->push_back(std::move(m));
      }
      entry.meta_guess = std::move(guess);
    }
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
  ScopedNativeSpan span("lazy.capture");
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
      if ((info.arg_write[i] && !info.arg_read_write[i]) || info.arg_view[i]) continue;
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
      const auto slot = node->outputs.size();
      node->outputs.emplace_back(c10::intrusive_ptr<c10::StorageImpl>());
      if (op.schema().returns().at(slot).type()->kind() == c10::TypeKind::OptionalType)
        stack->emplace_back();  // preserve a genuine None for unboxed Tensor?
      else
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
  if (lazy_capture().on) {
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    if (lazy_capture().on) capture_node(*node);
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
void lazy_learn(const LazyDecision& decision, const std::vector<at::Tensor>& returns, const std::string& name = "") {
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
  if (entry.state == LazyOpInfo::Entry::State::Ready) entry.metas = metas;
  g_lg_learned.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> guard(info.cache_mutex);
  if (lazy_debug()) {
    auto it = info.entries.find(*decision.learn);
    const auto guess = it != info.entries.end() ? it->second.meta_guess : nullptr;
    bool same = guess && entry.state == LazyOpInfo::Entry::State::Ready && guess->size() == metas->size();
    for (size_t j = 0; same && j < metas->size(); ++j) {
      const auto& a = (*metas)[j];
      const auto& b = (*guess)[j];
      if (a.alias_arg >= 0) continue;
      same = a.defined == b.defined && a.sizes == b.sizes && a.strides == b.strides && a.dtype == b.dtype;
    }
    std::fprintf(stderr, "lazy learned %s: %s%s\n", name.c_str(), !guess ? "no meta guess" :
                 same ? "meta equal" : "META DIFFERS", entry.why ? (std::string(" (") + entry.why + ")").c_str() : "");
  }
  info.entries[*decision.learn] = std::move(entry);
}

// Eager path: the arguments' recorded producers and pending writers run
// first, and for written arguments also their recorded readers.  View sources
// are left alone.
void lazy_prepare_eager(const c10::OperatorHandle& op, const torch::jit::Stack& stack) {
  auto& info = lazy_op_info(op);
  if (op.schema().name() == "aten::_local_scalar_dense") {
    const auto& self = stack[stack.size() - op.schema().arguments().size()];
    const bool isolated = lazy_graph_enabled() && !g_lazy_inside && self.isTensor() && is_xdna(self.toTensor()) &&
                          scalar_read_isolated(self.toTensor().storage().unsafeGetStorageImpl());
    if (isolated) g_isolated_scalar_reads.fetch_add(1, std::memory_order_relaxed);
    else lazy_flush_all();
  }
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
  const std::string base = s.substr(0, dot);
  const std::string name = base.find("::") == std::string::npos ? "aten::" + base : base;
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
    const auto append = [&](const auto& t) {
      if constexpr (std::is_same_v<std::decay_t<decltype(t)>, std::optional<at::Tensor>>)
        out.push_back(t.value_or(at::Tensor{}));
      else
        out.push_back(t);
    };
    std::apply([&](const auto&... t) { (append(t), ...); }, r);
    return out;
  } else {
    return {};
  }
}

#include "flat_parts.inc"
#include "dense_views.inc"
#include "pixel_views.inc"
#include "pixel_linear.inc"
#include "image_linear.inc"

static dense_linear::Logical dense_linear_op(const at::Tensor& input,const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,const at::Tensor& root,c10::IntArrayRef shape,int64_t direction,bool folded) {
  TORCH_CHECK(weight.dim()==2 && root.sizes()==weight.sizes(), "dense Linear requires an [O,K] coefficient root");
  dense_linear::Logical op(shape.vec(), weight.size(1), weight.size(0), direction, bool(bias), folded);
  TORCH_CHECK(input.sizes()==c10::IntArrayRef(op.input_shape()), "dense Linear input differs from its original shape");
  if (bias) TORCH_CHECK(bias->dim()==1 && bias->size(0)==weight.size(0), "invalid dense Linear bias");
  return op;
}
static at::Tensor dense_linear_meta(const at::Tensor& input,const at::Tensor& other,const std::optional<at::Tensor>& bias,
    const at::Tensor& root,c10::IntArrayRef shape,int64_t dir,bool folded) {
  const auto op=dense_linear_op(input,other,bias,root,shape,dir,folded);
  return at::empty(op.output_shape(),input.options().device(at::kMeta));
}
static at::Tensor dense_linear_xdna(const at::Tensor& input,const at::Tensor& other,const std::optional<at::Tensor>& bias,
    const at::Tensor& root,c10::IntArrayRef shape,int64_t dir,bool folded) {
  const auto op=dense_linear_op(input,other,bias,root,shape,dir,folded);
  ScopedMappedCpu phase("dense_linear.cpu_mapped");
  ensure_host_current(input); ensure_host_current(other); if(bias)ensure_host_current(*bias);
  const auto left=cpu_alias(input).reshape({op.batch,dir?op.weight.o:op.weight.k});
  const auto right=cpu_alias(other);
  const auto value=dir?at::matmul(left,right):bias?at::addmm(cpu_alias(*bias),left,right.transpose(0,1)):
      at::matmul(left,right.transpose(0,1));
  return adopt_or_copy(value.reshape(op.output_shape()));
}
#include "dense_backward_op.inc"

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
    if (g_lazy_inside) return Fn(args...);
    // Eager mode (XDNA_LAZY_GRAPH=0): a conv is a one-node plan, recorded
    // and run at once (step 6: no per-op conv runtime), so its errors still
    // surface here. Its inputs are concrete, so the pending graph is it.
    static const bool one_node = std::string_view(Name.s) == "convolution_overrideable" ||
                                 std::string_view(Name.s) == "convolution_backward_overrideable";
    const bool eager = !lazy_graph_enabled();
    if (eager && !one_node) return Fn(args...);
    static const c10::OperatorHandle op = lazy_find_op(Name.s);
    static const std::string name = flat_parts::op_name(op);
    auto stack = c10::impl::boxArgs<Args...>(args...);
    if constexpr (std::is_reference_v<Ret>) {
      if (divide_expanded_pixels(name, stack))
        return lazy_alias_return<Ret>(lazy_op_info(op).ret_alias.at(0), args...);
    }
    bool substituted = false;
    std::optional<std::vector<int64_t>> dense_shape;
    {
      // Plan step 4(e): ops of flat values recorded per part (flat_parts.inc).
      std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
      const auto& info = lazy_op_info(op);
      flat_parts::forget_written(info, stack, 0);
      if constexpr (std::is_reference_v<Ret>) {
        if (flat_parts::splittable(name) && flat_parts::split_elementwise(op, stack, 0))
          return lazy_alias_return<Ret>(info.ret_alias.at(0), args...);
      } else if constexpr (std::is_same_v<Ret, at::Tensor>) {
        if (name == "aten::mean.")
          if (auto mean = flat_parts::split_mean(stack[0].toTensor(), stack[1].template toOptional<at::ScalarType>()))
            return *mean;
      }
      substituted = flat_parts::substitute_parts(info, stack, 0);
      if (!substituted) {
        dense_shape = dense_views::substitute(name, stack, 0);
        substituted = dense_shape.has_value();
      }
    }
    if (substituted) {
      // Run on the parts (this kernel again: it records or runs them eagerly).
      op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
      if constexpr (std::is_reference_v<Ret>) {
        return lazy_alias_return<Ret>(lazy_op_info(op).ret_alias.at(0), args...);
      } else {
        if (dense_shape) dense_views::restore(stack, 0, *dense_shape);
        return c10::impl::PopResult<Ret>::call(stack);
      }
    }
    std::vector<at::Tensor> cat_inputs;
    int64_t cat_dim = 0;
    if (name == "aten::cat.") {
      cat_inputs = stack[0].toTensorVector();
      cat_dim = stack[1].toInt();
    }
    auto decision = lazy_try_defer(op, &stack);
    if constexpr (!std::is_reference_v<Ret>) {
      if (decision.deferred && eager) {
        Ret r = c10::impl::PopResult<Ret>::call(stack);
        std::shared_ptr<DeferredNode> node;
        {
          std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
          if (!lazy_pending().empty()) node = lazy_pending().back().lock();
        }
        lazy_flush_pending();
        if (node && node->error) std::rethrow_exception(node->error);
        return r;
      }
    }
    if (decision.deferred) {
      if constexpr (std::is_reference_v<Ret>) {
        return lazy_alias_return<Ret>(decision.info->ret_alias.at(0), args...);
      } else {
        Ret r = c10::impl::PopResult<Ret>::call(stack);
        if constexpr (std::is_same_v<Ret, at::Tensor>) {
          if (!cat_inputs.empty()) {
            std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
            flat_parts::register_cat(cat_inputs, cat_dim, r);
          }
        }
        return r;
      }
    }
    lazy_prepare_eager(op, stack);
    lazy_learn_begin(decision, op, stack);
    LazyInside inside;
    if constexpr (std::is_reference_v<Ret>) {
      decltype(auto) r = Fn(args...);
      lazy_learn(decision, std::vector<at::Tensor>(decision.info->ret_alias.size()), op.schema().name());
      return r;
    } else {
      Ret r = Fn(args...);
      lazy_learn(decision, lazy_returns_of(r), op.schema().name());
      return r;
    }
  }
};

// Keep same-device dtype conversions as their original fresh-result events.
// Cross-device transfers retain the composite implementation and its boundary
// semantics rather than manufacturing an XDNA lazy output for a CPU result.
at::Tensor lazy_to_copy_xdna(const at::Tensor& self, std::optional<at::ScalarType> dtype,
    std::optional<at::Layout> layout, std::optional<at::Device> device,
    std::optional<bool> pin_memory, bool non_blocking, std::optional<at::MemoryFormat> memory_format) {
  const bool pair=dtype && ((self.scalar_type()==at::kBFloat16 && *dtype==at::kFloat) ||
                            (self.scalar_type()==at::kFloat && *dtype==at::kBFloat16));
  const bool same_device=!device || (device->type()==self.device().type() &&
      (!device->has_index() || device->index()==self.device().index()));
  if(pair && same_device)
    return LazyKernel<"_to_copy", &to_copy_xdna>::call(self,dtype,layout,device,pin_memory,non_blocking,memory_format);
  return to_copy_xdna(self,dtype,layout,device,pin_memory,non_blocking,memory_format);
}

} // namespace

REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_xdna_allocator)
C10_REGISTER_GUARD_IMPL(PrivateUse1, XdnaGuardImpl)

// Kernels behind the lazy graph interceptor (factories and pure view kernels
// stay direct: they never read or write data).
#define XDNA_LAZY_FN(name, fn) TORCH_FN((LazyKernel<name, &fn>::call))

// The module hooks scope permission to the exact registered TensorImpl, not
// every int64 scalar or even another view of the same storage.
struct BatchNormCounterScope {
  uintptr_t module;
  at::Tensor counter;
  bool cumulative;
};
thread_local std::vector<BatchNormCounterScope> batchnorm_counters;
const BatchNormCounterScope* batchnorm_counter_scope(const at::Tensor& candidate) {
  if(candidate.defined() && is_xdna(candidate) && candidate.scalar_type()==at::kLong &&
     candidate.dim()==0 && !candidate.storage_offset() && !candidate.is_neg() && !candidate.is_conj() &&
     candidate.storage().nbytes()==sizeof(int64_t)) {
    for(auto it=batchnorm_counters.rbegin();it!=batchnorm_counters.rend();++it)
      if(candidate.is_same(it->counter))return &*it;
  }
  return nullptr;
}

at::Tensor& lazy_add_inplace_xdna(at::Tensor& self,const at::Tensor& other,const at::Scalar& alpha) {
  if(!g_lazy_inside && !batchnorm_counters.empty() && batchnorm_counter_scope(self) &&
      alpha.isIntegral(false) && alpha.toLong()==1 && other.device().is_cpu() && other.dim()==0 &&
      other.scalar_type()==at::kLong && other.item<int64_t>()==1) {
    static const auto op=lazy_find_op("add_.Tensor");
    resolve_for_access(self,true,op);
    auto* allocation=allocation_from_tensor(self);
    if(allocation && allocation->mapped && allocation->coherency!=XdnaCoherency::DeviceDirty &&
       !allocation->pending_value.load() && !has_unresolved_host_value(*allocation)) {
      const auto ready=[&] {
        std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
        return !allocation->virtual_value && allocation->dependents.empty() && allocation->affine_readers.empty();
      };
      if(ready()) {
        uint64_t value;
        std::memcpy(&value,allocation->mapped,sizeof(value));
        ++value;
        std::memcpy(allocation->mapped,&value,sizeof(value));
        mark_host_dirty(self);
        record_host_placement("aten::add_ scalar bookkeeping: BatchNorm increment (no D2H)");
        return self;
      }
    }
  }
  return LazyKernel<"add_.Tensor",&add__xdna>::call(self,other,alpha);
}

TORCH_LIBRARY(xdna, m) {
  m.def("_fold_pixels(Tensor self) -> Tensor");
  m.def("_pixel_linear(Tensor input, Tensor weight, Tensor? bias, int channels, int pixels, bool transpose=False) -> Tensor");
  m.def("_dense_linear(Tensor input, Tensor other, Tensor? bias, Tensor weight_root, int[] input_shape, int direction, bool folded=False) -> Tensor");
  m.def("_image_linear(Tensor input, Tensor? other, Tensor? bias, int[] image_shape, int outputs, int direction) -> Tensor");
  m.def("_pixel_weight_gradient(Tensor gradient, Tensor input, Tensor weight, int channels, int pixels) -> Tensor");
  m.def("_dense_linear_backward(Tensor input, Tensor grad_output, Tensor weight, int[] image_shape, bool need_weight, bool need_bias) -> (Tensor?, Tensor?)");
  m.def("_unfold_pixels(Tensor self, int channels, int height, int width) -> Tensor");
  m.def("_broadcast_pixels.out(Tensor self, int height, int width, *, Tensor(a!) out) -> Tensor(a!)");
  m.def("_broadcast_flat_scalar(Tensor scalar, Tensor(a!) out) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(xdna, Meta, m) {
  m.impl("_fold_pixels", TORCH_FN(fold_pixels_meta));
  m.impl("_pixel_linear", TORCH_FN(pixel_linear_meta));
  m.impl("_dense_linear", TORCH_FN(dense_linear_meta));
  m.impl("_image_linear", TORCH_FN(image_linear_meta));
  m.impl("_pixel_weight_gradient", TORCH_FN(pixel_weight_gradient_meta));
  m.impl("_dense_linear_backward", TORCH_FN(dense_linear_backward_meta));
  m.impl("_unfold_pixels", TORCH_FN(unfold_pixels_meta));
  m.impl("_broadcast_pixels.out", TORCH_FN(broadcast_pixels_meta));
  m.impl("_broadcast_flat_scalar", TORCH_FN(broadcast_flat_scalar_meta));
}
TORCH_LIBRARY_IMPL(xdna, PrivateUse1, m) {
  m.impl("_fold_pixels", XDNA_LAZY_FN("xdna::_fold_pixels", fold_pixels_xdna));
  m.impl("_pixel_linear", XDNA_LAZY_FN("xdna::_pixel_linear", pixel_linear_xdna));
  m.impl("_dense_linear", XDNA_LAZY_FN("xdna::_dense_linear", dense_linear_xdna));
  m.impl("_image_linear", XDNA_LAZY_FN("xdna::_image_linear", image_linear_xdna));
  m.impl("_pixel_weight_gradient", XDNA_LAZY_FN("xdna::_pixel_weight_gradient", pixel_weight_gradient_xdna));
  m.impl("_dense_linear_backward", XDNA_LAZY_FN("xdna::_dense_linear_backward", dense_linear_backward_xdna));
  m.impl("_unfold_pixels", XDNA_LAZY_FN("xdna::_unfold_pixels", unfold_pixels_xdna));
  m.impl("_broadcast_pixels.out", XDNA_LAZY_FN("xdna::_broadcast_pixels.out", broadcast_pixels_xdna));
  m.impl("_broadcast_flat_scalar", XDNA_LAZY_FN("xdna::_broadcast_flat_scalar", broadcast_flat_scalar_xdna));
}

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
  m.impl("leaky_relu_", XDNA_LAZY_FN("leaky_relu_", leaky_relu__xdna));
  m.impl("leaky_relu_backward", XDNA_LAZY_FN("leaky_relu_backward", leaky_relu_backward_xdna));
  m.impl("add.Tensor", XDNA_LAZY_FN("add.Tensor", add_tensor_xdna));
  m.impl("add_.Tensor", TORCH_FN(lazy_add_inplace_xdna));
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
  m.impl("abs", TORCH_FN(abs_xdna));
  m.impl("native_dropout", TORCH_FN(native_dropout_xdna));
  m.impl("native_dropout_backward", TORCH_FN(native_dropout_backward_xdna));
  m.impl("sub.out", XDNA_LAZY_FN("sub.out", sub_out_xdna));
  m.impl("_log_softmax", XDNA_LAZY_FN("_log_softmax", log_softmax_xdna));
  m.impl("_log_softmax_backward_data", XDNA_LAZY_FN("_log_softmax_backward_data", log_softmax_backward_xdna));
  m.impl("nll_loss_forward", XDNA_LAZY_FN("nll_loss_forward", nll_forward_xdna));
  m.impl("nll_loss_backward", XDNA_LAZY_FN("nll_loss_backward", nll_backward_xdna));
  m.impl("mse_loss", XDNA_LAZY_FN("mse_loss", mse_loss_xdna));
  m.impl("mse_loss_backward", XDNA_LAZY_FN("mse_loss_backward", mse_loss_backward_xdna));
  m.impl("_adaptive_avg_pool2d", XDNA_LAZY_FN("_adaptive_avg_pool2d", adaptive_average_xdna));
  m.impl("_adaptive_avg_pool2d_backward", XDNA_LAZY_FN("_adaptive_avg_pool2d_backward", adaptive_average_backward_xdna));
  m.impl("smooth_l1_loss", XDNA_LAZY_FN("smooth_l1_loss", smooth_l1_loss_xdna));
  m.impl("addmm.out", XDNA_LAZY_FN("addmm.out", addmm_out_xdna));
  m.impl("bmm.out", XDNA_LAZY_FN("bmm.out", bmm_out_xdna));
  m.impl("cat", XDNA_LAZY_FN("cat", cat_xdna));
  m.impl("cat.out", XDNA_LAZY_FN("cat.out", cat_out_xdna));
  m.impl("pow.Tensor_Scalar_out", XDNA_LAZY_FN("pow.Tensor_Scalar_out", pow_scalar_out_xdna));
  m.impl("sum", XDNA_LAZY_FN("sum", sum_xdna));
  m.impl("mean", XDNA_LAZY_FN("mean", mean_xdna));
  m.impl("mean.dim", TORCH_FN(mean_dim_xdna));
  m.impl("upsample_nearest2d", XDNA_LAZY_FN("upsample_nearest2d", upsample_nearest2d_xdna));
  m.impl("max_pool2d_with_indices", XDNA_LAZY_FN("max_pool2d_with_indices", max_pool2d_with_indices_xdna));
  m.impl("max_pool2d_with_indices_backward",
         XDNA_LAZY_FN("max_pool2d_with_indices_backward", max_pool2d_with_indices_backward_xdna));
  m.impl("native_batch_norm", XDNA_LAZY_FN("native_batch_norm", native_batch_norm_xdna));
  m.impl("native_batch_norm_backward", XDNA_LAZY_FN("native_batch_norm_backward", native_batch_norm_backward_xdna));
  m.impl("upsample_nearest2d_backward", XDNA_LAZY_FN("upsample_nearest2d_backward", upsample_nearest2d_backward_xdna));
  m.impl("_to_copy", TORCH_FN(lazy_to_copy_xdna));
  m.impl("_copy_from", XDNA_LAZY_FN("_copy_from", copy_from));
  m.impl("_copy_from_and_resize", XDNA_LAZY_FN("_copy_from_and_resize", copy_from_and_resize));
  m.impl("convolution_overrideable", XDNA_LAZY_FN("convolution_overrideable", convolution_overrideable_xdna));
  m.impl("convolution_backward_overrideable", XDNA_LAZY_FN("convolution_backward_overrideable", convolution_backward_overrideable_xdna));
  m.impl("_thnn_fused_lstm_cell", XDNA_LAZY_FN("_thnn_fused_lstm_cell", fused_lstm_cell_xdna));
  m.impl("_thnn_fused_lstm_cell_backward_impl", XDNA_LAZY_FN("_thnn_fused_lstm_cell_backward_impl", fused_lstm_cell_backward_xdna));
  m.impl("_thnn_fused_gru_cell", XDNA_LAZY_FN("_thnn_fused_gru_cell", fused_gru_cell_xdna));
  m.impl("_thnn_fused_gru_cell_backward", XDNA_LAZY_FN("_thnn_fused_gru_cell_backward", fused_gru_cell_backward_xdna));
}

namespace {
struct FallbackStat {
  uint64_t calls = 0;
  uint64_t non_scalar_calls = 0;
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

void record_cpu_fallback(const std::string& name, bool non_scalar, uint64_t ns) {
  std::lock_guard<std::mutex> guard(fallback_stats_mutex());
  auto& stat = fallback_stats_map()[name];
  ++stat.calls;
  stat.non_scalar_calls += non_scalar;
  stat.total_ns += ns;
}

std::map<std::string, uint64_t>& host_placement_stats_map() {
  static auto* value = new std::map<std::string, uint64_t>();
  return *value;
}

void record_host_placement(std::string reason) {
  std::lock_guard<std::mutex> guard(fallback_stats_mutex());
  ++host_placement_stats_map()[std::move(reason)];
}

// A scalar fallback must have at least one rank-zero tensor and no
// higher-rank tensor on either side. A length-one vector is not a scalar.
struct FallbackRank {
  bool tensor = false;
  bool non_scalar = false;
  void observe(const c10::IValue& item) {
    if (item.isTensor()) {
      const auto t = item.toTensor();
      if (t.defined()) {
        tensor = true;
        non_scalar |= t.dim() != 0;
      }
    } else if (item.isList()) {
      for (const auto& x : item.toListRef()) observe(x);
    } else if (item.isTuple()) {
      for (const auto& x : item.toTupleRef().elements()) observe(x);
    } else if (item.isGenericDict()) {
      for (const auto& x : item.toGenericDict()) { observe(x.key()); observe(x.value()); }
    }
  }
};
}  // namespace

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
  try {
    for (size_t i = 0; i < n; ++i) {
      auto& iv = (*stack)[base + i];
      const auto* alias = args[i].alias_info();
      const bool is_write = alias && alias->isWrite();
      if (iv.isTensor()) {
        const auto t = iv.toTensor();
        if (!t.defined() || t.device().type() != kXdnaType) continue;
        auto cpu = is_write ? cpu_alias(t) : cpu_readonly(t);
        if (is_write) written.emplace_back(cpu, t);
        iv = c10::IValue(cpu);
      } else if (iv.isTensorList()) {
        auto list = iv.toTensorList();
        c10::List<at::Tensor> cpu_list;
        cpu_list.reserve(list.size());
        const bool linear_gradient=i==1 && n==15 && originals[13].isNone() && originals[14].isNone() &&
            (schema.name()=="aten::_fused_adam_" || schema.name()=="aten::_fused_adamw_");
        size_t element=0;
        for (const at::Tensor t : list) {
          auto cpu=t;
          if (t.defined() && t.device().type() == kXdnaType) {
            cpu = is_write ? cpu_alias(t) : cpu_readonly(t);
            if (is_write) written.emplace_back(cpu, t);
          }
          // The schema marks G mutable for unscaling. With both optional
          // controls absent it is read-only, but Torch 2.14 walks it linearly
          // for canonical P. Track the original alias and normalize only the
          // CPU read, never the device gradient handoff.
          if(linear_gradient && cpu.defined() && !cpu.is_contiguous() &&
             originals[0].toTensorList().get(element).is_contiguous())cpu=cpu.contiguous();
          cpu_list.push_back(cpu);
          ++element;
        }
        iv = c10::IValue(cpu_list);
      }
    }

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
  } catch (...) {
    stack->resize(base);
    stack->insert(stack->end(), originals.begin(), originals.end());
    throw;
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
  if (!determinism_fixture::payload()) {
    if (zero_copy && zero_copy_cpu_fallback(op, stack)) return;
    at::native::cpu_fallback(op, stack, false, c10::DispatchKey::CPU);
    return;
  }
  const auto& schema = op.schema();
  const auto n = schema.arguments().size();
  const auto base = stack->size() - n;
  std::vector<std::pair<size_t, c10::IValue>> written;
  for (size_t i = 0; i < n; ++i) {
    const auto* alias = schema.arguments()[i].alias_info();
    if (alias && alias->isWrite()) written.emplace_back(i, stack->at(base + i));
  }
  const bool mapped = zero_copy && zero_copy_cpu_fallback(op, stack);
  if (!mapped) at::native::cpu_fallback(op, stack, false, c10::DispatchKey::CPU);
  const auto key = schema.name() + "." + schema.overload_name();
  std::fprintf(stderr, "DET fallback %s %s\n", key.c_str(), mapped ? "mapped" : "copy");
  auto trace_value = [&](auto&& self, const std::string& slot, const c10::IValue& iv) -> void {
    if (iv.isTensor() && iv.toTensor().defined()) {
      const auto t = iv.toTensor();
      const auto host = (t.device().type() == kXdnaType ? cpu_readonly(t) : t).contiguous();
      const auto label = c10::str(key, " ", slot, " ", host.scalar_type(), " ", host.sizes());
      determinism_fixture::emit("cpu", label, host.const_data_ptr(), host.nbytes(), true);
    } else if (iv.isList() || iv.isTuple()) {
      size_t i = 0;
      if (iv.isList()) for (const auto& item : iv.toListRef()) self(self, slot + "/" + std::to_string(i++), item);
      else for (const auto& item : iv.toTupleRef().elements()) self(self, slot + "/" + std::to_string(i++), item);
    } else {
      const auto scalar = c10::str(iv.tagKind(), ":", iv);
      determinism_fixture::emit("cpu", key + " " + slot, scalar.data(), scalar.size(), true);
    }
  };
  for (size_t i = base; i < stack->size(); ++i)
    trace_value(trace_value, "return/" + std::to_string(i - base), stack->at(i));
  for (const auto& [i, value] : written) trace_value(trace_value, "write/" + std::to_string(i), value);
}

void xdna_cpu_fallback_run(const c10::OperatorHandle& op, torch::jit::Stack* stack);

void xdna_cpu_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  if(!batchnorm_counters.empty() && op.schema().name()=="aten::_local_scalar_dense" && stack->back().isTensor()) {
    const auto& counter=stack->back().toTensor();
    if(const auto* scope=batchnorm_counter_scope(counter);scope && scope->cumulative) {
      resolve_for_access(counter,false,op);
      const auto* allocation=allocation_from_tensor(counter);
      TORCH_CHECK(allocation,"BatchNorm counter has no allocation");
      const bool readback=allocation->coherency==XdnaCoherency::DeviceDirty;
      const auto step=cpu_alias(counter).item<int64_t>();
      record_host_placement("aten::_local_scalar_dense scalar bookkeeping: BatchNorm cumulative read");
      if(readback)record_host_placement("aten::_local_scalar_dense scalar bookkeeping: BatchNorm cumulative D2H");
      stack->back()=c10::IValue(step);
      return;
    }
  }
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
      lazy_learn(*lazy, returns, op.schema().name());
    }
  } learn{lazy, op, stack};
  copy_route("eager","boxed CPU fallback");
  xdna_cpu_fallback_run(op, stack);
  learn.report();
}

// One-node plans reuse captured argument/write encoding and the same node
// executor. Unsupported semantics remain coverage, not an unscoped engine path.
bool execute_single_optimizer(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  const auto* lowering = step_plan::catalogue().find(op.schema().name() + "." + op.schema().overload_name());
  if (!lowering || !step_plan::catalogue().node_handlers.count(lowering->executor) || !op.schema().returns().empty())
    return false;
  const size_t n_args = op.schema().arguments().size();
  TORCH_CHECK(stack->size() >= n_args, "single-op plan has an invalid argument stack");
  const size_t base = stack->size() - n_args;
  step_plan::GraphEncoder encoder;
  auto node = encoder.node(op);
  for (size_t i = 0; i < n_args; ++i) node.args.push_back(encoder.value((*stack)[base + i]));
  std::shared_ptr<const step_plan::Plan> plan;
  std::shared_ptr<chain_exec::StepSelection> selection;
  {
    auto& cache = step_plan_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto& entry = cache.get({std::move(node)});
    plan = entry.plan;
    selection = entry.selection;
  }
  if (plan->optimizer_steps.empty()) return false;
  TORCH_CHECK(plan->optimizer_steps.size() == 1 && plan->optimizer_steps[0].node == 0 && plan->timeline &&
              plan->timeline->size() == 1, "single-op optimizer has an invalid node schedule");
  const auto* event = std::get_if<execution_pipeline::Node>(&plan->timeline->front());
  TORCH_CHECK(event && event->node == 0, "single-op optimizer has an invalid execution event");
  auto invocation = step_plan::bind_optimizer(plan->optimizer_steps[0], plan->deferred_producers,
      [](size_t) -> uint64_t { throw std::logic_error("single-op input has a graph-local writer"); },
      nullptr, optimizer_execution::Origin::SingleOp);
  {
    // The same whole-step image choice as a captured flush (one structure: its
    // own kernels), so the step never needs the fixed weight-update image.
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    const auto schedule = step_plan::deferred_schedule(*plan);
    step_schedule::Positions positions;
    const auto kernels = step_schedule::compose_references(*plan->timeline, schedule, &positions);
    if (choose_step_images(kernels, *selection))
      for (const auto& [node, position] : positions.optimizers)
        assign_optimizer_images(invocation, position, schedule.optimizers.at(node), *selection);
  }
  execute_planned_optimizer(op, stack, invocation);
  return true;
}

// Eager calls are one-node instances of the same catalogue plan and prepared
// executor. A captured node never starts a second independent norm schedule.
bool execute_single_scalar_norm(const c10::OperatorHandle& op,torch::jit::Stack* stack) {
  const auto* lowering=step_plan::catalogue().find(op.schema().name()+"."+op.schema().overload_name());
  if(g_lazy_running || !lowering || lowering->check!="scalar_norm")return false;
  const size_t count=op.schema().arguments().size();
  TORCH_CHECK(stack->size()>=count,"one-node norm has an invalid argument stack");
  const auto first=stack->size()-count;
  step_plan::GraphEncoder encoder;
  auto encoded=encoder.node(op);
  auto node=std::make_shared<DeferredNode>(op);
  for(size_t i=0;i<count;++i) {
    encoded.args.push_back(encoder.value((*stack)[first+i]));
    node->inputs.push_back((*stack)[first+i]);
  }
  node->out_meta.push_back({count==6?5:-1,true,{},{},at::kBFloat16});
  std::shared_ptr<const step_plan::Plan> plan;
  std::shared_ptr<chain_exec::StepSelection> selection;
  {
    auto& cache=step_plan_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto& entry=cache.get({std::move(encoded)});
    plan=entry.plan;selection=entry.selection;
  }
  if(plan->scalar_norms!=std::vector<size_t>{0})return false;
  std::vector<std::shared_ptr<DeferredNode>> order{node};
  std::multimap<size_t,std::unique_ptr<chain_exec::ExecBase>> prepared;
  auto execution=norm_exec::prepare(0,order,plan->dataflow);
  if(!execution)return false;
  auto schedule=step_plan::deferred_schedule(*plan);
  schedule.submissions.emplace(0,execution->declared_kernels());
  prepared.emplace(0,std::move(execution));
  select_step_programs(*plan->timeline,schedule,prepared,*selection,order);
  if(prepared.begin()->second->selected_kernels.empty())return false;
  chain_exec::SavedSources sources;
  prepared.begin()->second->connect_saved_sources(sources,0,0);
  auto output=count==6?node->inputs.at(5).toTensor():xdna_empty_like_shape({},at::kBFloat16);
  if(count==5)node->outputs.push_back(output.storage().getWeakStorageImpl());
  if(!chain_exec::run_prepared(prepared.begin()->second))return false;
  stack->resize(first);stack->emplace_back(std::move(output));
  return true;
}

void xdna_cpu_fallback_run(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  if (execute_single_optimizer(op, stack) || execute_single_scalar_norm(op,stack)) return;
  run_profiled_cpu_fallback(op, stack);
}

namespace {

void run_profiled_cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  FallbackRank rank;
  const auto& schema = op.schema();
  TORCH_INTERNAL_ASSERT(stack->size() >= schema.arguments().size());
  const size_t start = stack->size() - schema.arguments().size();
  for (size_t i = start; i < stack->size(); ++i) rank.observe((*stack)[i]);
  // A scalar input can still produce a sized tensor (e.g. nonzero).
  // Keep boxed bookkeeping only where the schema has no tensor outputs;
  // scalar tensor-producing arithmetic belongs on its explicit engine.
  const bool tensor_result = std::any_of(schema.returns().begin(), schema.returns().end(),
      [](const auto& ret) { return schema_type_has_tensor(ret.type()); });
  auto name = schema.name();
  if (!schema.overload_name().empty()) name += "." + schema.overload_name();
  TORCH_CHECK(rank.tensor && !rank.non_scalar && !tensor_result,
              "XDNA missing coverage: ", name, " has no device implementation (boxed CPU fallback disabled)");
  sync_host_threads();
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
  if (lazy_debug()) {  // step 7 census: which ops still compute on the host, and on what
    std::string shapes;
    const size_t n = op.schema().arguments().size();
    for (size_t i = stack->size() >= n ? stack->size() - n : 0; i < stack->size(); ++i)
      if ((*stack)[i].isTensor() && (*stack)[i].toTensor().defined())
        shapes += " " + c10::str((*stack)[i].toTensor().sizes());
    const auto rss = execution_pipeline::parent_rss();
    std::fprintf(stderr, "lazy cpu fallback %s.%s%s%s RssAnon=%lld kB\n", op.schema().name().c_str(),
                 op.schema().overload_name().c_str(), shapes.c_str(), g_lazy_running ? " (inside a node)" : "",
                 rss.anon_kb);
  }
  const auto t0 = std::chrono::steady_clock::now();
  run_cpu_fallback(op, stack);
  const auto t1 = std::chrono::steady_clock::now();
  for (size_t i = start; i < stack->size(); ++i) rank.observe((*stack)[i]);
  if (profile_timeline()) record_native_span("deferred.cpu_fallback", t0, t1);
  const uint64_t ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  record_cpu_fallback(name, !rank.tensor || rank.non_scalar, ns);
}

}  // namespace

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
  m.def("_compact_image_root", [](const at::Tensor& tensor) -> std::vector<int64_t> {
    if (!is_xdna(tensor) || tensor.scalar_type()!=at::kBFloat16 || tensor.dim()!=2 ||
        tensor.storage_offset() || !tensor.is_contiguous() || tensor.is_neg() || tensor.is_conj()) return {};
    std::lock_guard<std::recursive_mutex> lock(lazy_graph_mutex());
    const std::vector<int64_t> shape{tensor.size(0),tensor.size(1),1,1};
    if (size_t(tensor.numel())!=tensor.storage().nbytes()/sizeof(uint16_t) || tensor.storage().nbytes()%sizeof(uint16_t)) return {};
    const auto compact_writer=[&](const at::Tensor& value)->const DeferredNode* {
      auto* storage=value.storage().unsafeGetStorageImpl();
      const auto* access=lazy_access_of(storage);
      if(access && !access->writers.empty()) {
        if(access->writers.size()!=1 || !access->writers.front() || access->writers.front()->done)return nullptr;
        const auto& writer=*access->writers.front();
        if(writer.out_meta.size()!=1 || writer.out_meta[0].alias_arg<0)return nullptr;
        const auto alias=size_t(writer.out_meta[0].alias_arg);
        for(const auto& write:writer.weak_writes) {
          if(write.arg!=alias || write.list || write.views.size()!=1)continue;
          const auto& target=write.views.front();
          step_graph::Tensor view;view.sizes=target.sizes;view.strides=target.strides;
          return target.defined && target.storage.lock().get()==storage && target.offset==0 &&
              target.dtype==at::kBFloat16 && target.sizes==shape && step_graph::contiguous(view) ? &writer : nullptr;
        }
        return nullptr;
      }
      const auto* marker=marker_of(storage);
      if(!marker || !marker->node || marker->node->done)return nullptr;
      const auto& node=*marker->node;
      for(size_t i=0;i<node.outputs.size();++i) {
        const auto owner=node.outputs[i].lock();
        if(owner.get()!=storage)continue;
        const auto& meta=node.out_meta.at(i);
        step_graph::Tensor view;view.sizes=meta.sizes;view.strides=meta.strides;
        return meta.defined && meta.alias_arg<0 && meta.dtype==at::kBFloat16 &&
            meta.sizes==shape && step_graph::contiguous(view) ? &node : nullptr;
      }
      return nullptr;
    };
    // Follow exact recorded equal-shape values, including an out= result's
    // weak destination. This is logical lineage only, not row readiness.
    // Stop on an existing separate completion; don't turn an ordinary local
    // convolution/prologue chain into a standalone contraction.
    const auto* writer=compact_writer(tensor);
    if(!writer)return {};
    const auto& catalogue=step_plan::catalogue();
    std::vector<const DeferredNode*> pending{writer};
    std::unordered_set<const DeferredNode*> seen{writer};
    for(size_t i=0;i<pending.size();++i) {
      const auto& node=*pending[i];
      const auto* lowering=catalogue.find(flat_parts::op_name(node.op));
      if(!lowering)continue;
      if(lowering->stages.empty() && !lowering->completed_inputs.empty())return shape;
      for(auto argument:lowering->value_dependencies) {
        if(argument>=node.inputs.size() || !node.inputs[argument].isTensor())continue;
        const auto& input=node.inputs[argument].toTensor();
        if(!input.defined() || !is_xdna(input) || input.sizes()!=c10::IntArrayRef(shape) || !input.is_contiguous() ||
            input.scalar_type()!=at::kBFloat16 || input.storage_offset() || input.is_neg() || input.is_conj())continue;
        const auto* source=compact_writer(input);
        if(source && source->seq<node.seq && seen.insert(source).second)pending.push_back(source);
      }
    }
    return {};
  });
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
  m.def("retire_idle_program_contexts", []() {
    py::gil_scoped_release release;
    TORCH_CHECK(!shim_dispatch_poisoned(), "NPU context retirement refused after an incomplete timeout; restart the process");
    return program_contexts().retire_idle();
  });
  m.def("gemm_family_configured", []() {
    return static_cast<bool>(gemm_runtime_slot());
  });
  m.def("enable_conv_engines", [](bool on) { g_conv_engines.store(on); },
        "Whether planned conv chains run on the NPU (XDNA_CONV3X3W)");
  // The weight-update engines run on whole-step images (plan step 6: no
  // fixed weight-update image or stream cache); these switch them on.
  m.def("enable_adam", []() { if (!adam_runtime_slot()) adam_runtime_slot() = std::make_unique<XdnaAdamRuntime>(); });
  m.def("enable_conv3x3w_dw", []() {
    if (!conv3x3w_dw_runtime_slot()) conv3x3w_dw_runtime_slot() = std::make_unique<XdnaConv3x3wDwRuntime>();
  });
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
  m.def("program_selection_stats", [] {
    return std::map<std::string, uint64_t>{{"selected", chain_exec::g_selected_submissions.load()},
                                           {"split", chain_exec::g_split_submissions.load()},
                                           {"failed_choices", chain_exec::g_failed_program_choices.load()},
                                           {"weight_update", g_selected_weight_updates.load()}};
  });
  // Test hook: the composed whole-step kernel schedule of each recorded flush.
  m.def("take_program_schedules", [] {
    namespace py = pybind11;
    std::vector<step_schedule::Kernels> schedules;
    {
      auto& log = chain_exec::submission_log();
      std::lock_guard<std::mutex> lock(log.mutex);
      schedules = std::exchange(log.schedules, {});
    }
    py::list result;
    for (const auto& kernels : schedules) {
      py::list flush;
      for (const auto& kernel : kernels) {
        py::dict entry;
        entry["profile"] = kernel.needs.profile;
        py::list capabilities;
        for (const auto& capability : kernel.needs.capabilities) capabilities.append(capability);
        entry["capabilities"] = capabilities;
        entry["optional"] = kernel.optional_runs;
        flush.append(entry);
      }
      result.append(flush);
    }
    return result;
  });
  // Test hook (plan B3 equivalence): start / stop recording submission
  // fingerprints; returns and clears what was recorded.
  m.def("record_submissions", [](bool on) {
    auto& log = chain_exec::submission_log();
    std::lock_guard<std::mutex> lock(log.mutex);
    log.on = on;
    return std::exchange(log.entries, {});
  });
  // Count actual stream runs without retaining keys, arguments or bindings.
  m.def("count_program_streams", [](bool on) {
    auto& log = chain_exec::submission_log();
    std::lock_guard<std::mutex> lock(log.mutex);
    log.count_on = on;
    return std::exchange(log.stream_counts, {});
  });
  m.def("record_bn_rows", [](bool on) {
    chain_exec::observe_bn_rows = on;
    pybind11::list result;
    for (auto& row : std::exchange(chain_exec::observed_bn_rows, {})) {
      result.append(pybind11::make_tuple(row.sequence, row.input_storage, row.dx_storage,
                                        std::move(row.x), std::move(row.dy), std::move(row.dx)));
    }
    return result;
  });
  m.def("trace_determinism_state", [](const std::string& name, const std::array<at::Tensor, 3>& tensors) {
    TORCH_CHECK(determinism_fixture::payload(), "determinism fixture tracing is not enabled");
    using namespace adam_engine;
    for (size_t r = 0; r < tensors.size(); ++r) {
      const auto label = name + " " + "PMV"[r];
      const auto state = state_field_owner(tensors[r]);
      if (!state) {
        const auto value = cpu_readonly(tensors[r]).contiguous();
        determinism_fixture::emit("state_host", label, value.const_data_ptr(), value.nbytes(), true);
        continue;
      }
      TORCH_CHECK(shim_bo_sync_from_device(state->state->bo) == 0, "cannot sync fixture state field");
      const auto* src = static_cast<const uint16_t*>(state->state->ptr);
      std::vector<uint16_t> logical(state->values);
      const auto copy = [&](int64_t base, int64_t lane, int64_t w) {
        logical[w] = src[state->first * kInObj + base + (2 + size_t(state->field)) * kChunk + lane];
      };
      if (const auto* native = std::get_if<NativeStateOrder>(&state->order)) for_each_value(native->cin, native->cout, copy);
      else if (const auto* dense = std::get_if<DenseStateOrder>(&state->order)) state_fields::for_each_dense_value(*dense, 0, copy);
      else for_each_flat_value(0, state->values, copy);
      determinism_fixture::emit("state", label, logical.data(), logical.size() * sizeof(uint16_t), true);
      if (r != 0) continue;
      if (state->dense_packs) {
        const auto& packs = *state->dense_packs;
        if (packs.forward) determinism_fixture::buffer("pack", name + " F/dense", packs.forward->bo);
        if (packs.dx) determinism_fixture::buffer("pack", name + " D/dense", packs.dx->bo);
      }
      size_t pack_no = 0;
      for (const auto& pack : state->parameter_packs) if (pack && pack->ready)
        determinism_fixture::buffer("pack", name + (pack->layout.transpose ? " D/" : " F/") +
                                    std::to_string(pack_no++), pack->result->bo);
      if (const auto* native = find_param(tensors[0]); native && packed_current(*native, tensors[0])) {
        if (native->f) determinism_fixture::buffer("pack", name + " F/native", native->f->bo);
        if (native->d) determinism_fixture::buffer("pack", name + " D/native", native->d->bo);
      }
    }
  });
  // The actual lowered schedule, including pre-runs, for cold program planning.
  // Convert after taking the records out of the execution log. No graph or
  // runtime lock is held while Python objects are constructed.
  m.def("record_program_streams", [](bool on) {
    namespace py = pybind11;
    std::vector<chain_exec::LoweredSubmission> records;
    {
      auto& log = chain_exec::submission_log();
      std::lock_guard<std::mutex> lock(log.mutex);
      log.lowered_on = on;
      records = std::exchange(log.lowered, {});
    }
    const auto& catalogue = program_stream::catalogue();
    py::list result;
    for (const auto& record : records) {
      py::dict submission;
      submission["program"] = record.program;
      submission["phase"] = record.phase;
      py::list streams;
      for (const auto& entry : record.streams) {
        const auto selected = catalogue.select(entry);
        py::dict engine;
        engine["engine"] = selected.image_engine;
        if (selected.image_engine == "window") {
          engine["engines"] = std::vector<std::string>{selected.window_engine};
          engine["fragments"] = selected.fragments;
        }
        py::dict request;
        request["schema"] = 1;
        request["target"] = catalogue.target;
        request["profile"] = catalogue.profile;
        py::list engines;
        engines.append(engine);
        request["engines"] = engines;
        py::dict stream;
        stream["family"] = entry.family;
        stream["key"] = entry.key;
        stream["arguments"] = entry.compiler_arguments();
        py::dict selectors;
        if (entry.selectors)
          for (size_t i = 0; i < program_stream::kWindowFields.size(); ++i)
            selectors[py::str(program_stream::kWindowFields[i])] = (*entry.selectors)[i];
        stream["selectors"] = selectors;
        stream["request"] = request;
        streams.append(stream);
      }
      submission["streams"] = streams;
      result.append(submission);
    }
    return result;
  });
  m.def("iron_builds_pending", []() {
    auto& report = iron_build_report();
    std::lock_guard<std::mutex> lock(report.m);
    return report.pending;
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
  m.def("conv3x3w_configured", []() { return g_conv_engines.load(); });
  m.def("reset_mapped_cpu_stats", []() {
    { std::lock_guard<std::mutex> guard(execution_pipeline::cost_mutex);
      execution_pipeline::costs.clear(); }
    std::lock_guard<std::mutex> guard(mapped_cpu_stats_mutex());
    mapped_cpu_stats_map().clear();
     auto& c = lazy_graph_counts();
    std::lock_guard<std::mutex> lazy_guard(c.m);
    c.eager.clear();
    c.flush.clear();
  });
  m.def("executor_cost_stats", []() {
    std::lock_guard<std::mutex> guard(execution_pipeline::cost_mutex);
    py::dict out;
    for (const auto& [name, cost] : execution_pipeline::costs) {
      py::dict item;
      item["executions"] = cost.executions;
      item["submissions"] = cost.submissions;
      item["actions"] = cost.actions;
      item["dispatch_pieces"] = cost.dispatch_pieces;
      item["instruction_bytes"] = cost.instruction_bytes;
      item["replayed_pieces"] = cost.replayed_pieces;
      item["replay_misses"] = cost.replay_misses;
      item["replays"] = cost.replays;
      out[py::str(name)] = std::move(item);
    }
    return out;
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

  m.def("_push_batchnorm_counter", [](uintptr_t module,const at::Tensor& counter,bool cumulative) {
    batchnorm_counters.push_back({module,counter,cumulative});
  });
  m.def("_pop_batchnorm_counter", [](uintptr_t module) {
    if(!batchnorm_counters.empty() && batchnorm_counters.back().module==module)batchnorm_counters.pop_back();
  });
  m.def("reset_fallback_stats", []() {
    std::lock_guard<std::mutex> guard(fallback_stats_mutex());
    fallback_stats_map().clear();
    host_placement_stats_map().clear();
  });
  m.def("host_placement_stats", []() {
    std::lock_guard<std::mutex> guard(fallback_stats_mutex());
    return host_placement_stats_map();
  });
  m.def("fallback_stats", []() {
    std::lock_guard<std::mutex> guard(fallback_stats_mutex());
    pybind11::dict out;
    for (const auto& [name, stat] : fallback_stats_map()) {
      pybind11::dict item;
      item["calls"] = pybind11::int_(stat.calls);
      item["non_scalar_calls"] = pybind11::int_(stat.non_scalar_calls);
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
    out["packed_idle_bytes"] = pybind11::int_(packed_buffers().bytes());
    out["max_packed_idle_bytes"] = pybind11::int_(packed_buffers().limit());
    out["dense_update_idle_bytes"] = pybind11::int_(dense_update_buffers().bytes());
    out["max_dense_update_idle_bytes"] = pybind11::int_(dense_update_buffers().limit());
    out["instruction_template_bytes"] = pybind11::int_(instruction_templates().bytes());
    out["fresh_allocations"] = pybind11::int_(cache.fresh_allocations);
    out["reuses"] = pybind11::int_(cache.reuses);
    // Lazy pointwise values: created, applied by a consumer without writing
    // them, and written because something else read them.
    out["lazy_created"] = pybind11::int_(g_lazy_created.load());
    out["pool_index_host_decodes"] = pybind11::int_(g_pool_index_host_decodes.load());
    out["lazy_consumed"] = pybind11::int_(g_lazy_consumed.load());
    out["lazy_materialized"] = pybind11::int_(g_lazy_materialized.load());
    out["bn_stats_reused"] = pybind11::int_(g_bn_stats_reused.load());
    out["bn_device_parameter_gradients"] = pybind11::int_(g_bn_device_parameter_gradients.load());
    out["bn_device_saved_pairs"] = pybind11::int_(g_bn_device_saved_pairs.load());
    out["bn_device_exact_handoffs"] = pybind11::int_(g_bn_device_exact_handoffs.load());
    out["bn_device_running_updates"] = pybind11::int_(g_bn_device_running_updates.load());
    out["lazy_graph_mean_stages"] = pybind11::int_(g_mean_stages.load());
    out["lazy_graph_scalar_folds"] = pybind11::int_(g_scalar_folds.load());
    out["lazy_graph_phase_rows"] = pybind11::int_(g_phase_rows_attached.load());
    out["lazy_graph_input_copies"] = pybind11::int_(g_input_copies.load());
    out["lazy_graph_isolated_scalar_reads"] = pybind11::int_(g_isolated_scalar_reads.load());
    // Lazy graph (XDNA_LAZY_GRAPH=1): ops recorded, run, never needed; runs
    // forced by eager ops; results that kept their buffer vs were copied.
    out["lazy_graph_recorded"] = pybind11::int_(g_lg_recorded.load());
    out["lazy_graph_executed"] = pybind11::int_(g_lg_executed.load());
    out["lazy_graph_chains"] = pybind11::int_(g_chain_runs.load());
    out["lazy_graph_chain_stages"] = pybind11::int_(g_chain_stages.load());
    out["lazy_graph_backward_chains"] = pybind11::int_(g_chain_bwd_runs.load());
    out["lazy_graph_boundary_source_snapshots"] = pybind11::int_(g_boundary_source_snapshots.load());
    out["lazy_graph_dw_operand_uses"] = pybind11::int_(g_planned_dw_operand_uses.load());
    out["lazy_graph_dw_geometry_uses"] = pybind11::int_(g_planned_dw_geometry_uses.load());
    out["lazy_graph_transformed_dw_geometry_uses"] = pybind11::int_(g_planned_transformed_dw_geometry_uses.load());
    out["lazy_graph_optimizer_state_requests"] = pybind11::int_(g_planned_optimizer_state_requests.load());
    out["lazy_graph_optimizer_packing_requests"] = pybind11::int_(g_planned_optimizer_packing_requests.load());
    out["lazy_graph_optimizer_boundary_packing_requests"] = pybind11::int_(g_boundary_optimizer_packing_requests.load());
    out["lazy_graph_optimizer_executions"] = pybind11::int_(g_planned_optimizer_executions.load());
    out["single_op_optimizer_executions"] = pybind11::int_(g_single_optimizer_executions.load());
    out["step_plan_cache_hits"] = pybind11::int_(g_step_plan_cache_hits.load());
    out["step_plan_cache_misses"] = pybind11::int_(g_step_plan_cache_misses.load());
    out["lazy_graph_declared_forward_windows"] = pybind11::int_(g_declared_forward_windows.load());
    out["lazy_graph_declared_forward_boundary_windows"] = pybind11::int_(g_declared_forward_boundary_windows.load());
    out["lazy_graph_published_row_bindings"] = pybind11::int_(g_published_row_bindings.load());
    out["lazy_graph_declared_backward_inputs"] = pybind11::int_(g_declared_backward_inputs.load());
    out["lazy_graph_declared_backward_windows"] = pybind11::int_(g_declared_backward_windows.load());
    out["lazy_graph_declared_epilogue_windows"] = pybind11::int_(g_declared_epilogue_windows.load());
    out["lazy_graph_dw_job_origins"] = pybind11::int_(g_planned_dw_job_origins.load());
    out["lazy_graph_planned_dw_claims"] = pybind11::int_(g_planned_dw_claims.load());
    out["dw_drain_reissues"] = pybind11::int_(g_dw_drain_reissues.load());
    out["lazy_graph_merge_plans_used"] = pybind11::int_(g_merge_plans_used.load());
    out["lazy_graph_saved_source_bindings"] = pybind11::int_(g_saved_source_bindings.load());
    out["lazy_graph_chain_replays"] = pybind11::int_(g_chain_replays.load());
    out["npu_adam_params"] = pybind11::int_(g_npu_adam_params.load());
    out["npu_adam_g_state"] = pybind11::int_(g_npu_adam_g_state.load());
    out["streamed_instruction_submissions"] = pybind11::int_(chain_exec::g_streamed_instruction_submissions.load());
    out["npu_adam_f_reads"] = pybind11::int_(g_npu_adam_f_reads.load());
    out["npu_adam_d_reads"] = pybind11::int_(g_npu_adam_d_reads.load());
    out["npu_adam_host_fills"] = pybind11::int_(g_npu_adam_host_fills.load());
    out["dense_pack_rebuilds"] = pybind11::int_(dense_linear_exec::dense_pack_rebuilds.load());
    out["conv4_adam_published_packs"] = pybind11::int_(adam_engine::g_conv4_adam_published_packs.load());
    out["conv4_adam_legacy_packs"] = pybind11::int_(adam_engine::g_conv4_adam_legacy_packs.load());
    out["coefficient_fields_device"] = pybind11::int_(g_coefficient_fields_device.load());
    out["bn_epilogue_device"] = pybind11::int_(bn_epilogue::g_device_objects.load());
    out["bn_affine_folds"] = pybind11::int_(g_bn_affine_folds.load());
    out["coefficient_field_streams"] = pybind11::int_(g_coefficient_field_streams.load());
    out["parameter_bias_streams"] = pybind11::int_(g_parameter_bias_streams.load());
    out["npu_adam_flat_params"] = pybind11::int_(adam_engine::g_npu_adam_flat_params.load());
    out["npu_adam_flat_arena_allocations"] = pybind11::int_(adam_engine::g_npu_adam_flat_arena_allocations.load());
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
    TORCH_CHECK(d["schema"].cast<int>() == 2, "XDNA planner catalogue: unknown schema");
    step_plan::Catalogue c;
    const auto argument_roles=[](py::handle values) {
      TORCH_CHECK(py::isinstance<py::tuple>(values) || py::isinstance<py::list>(values),
                  "XDNA planner catalogue: argument roles need a list");
      std::vector<size_t> result;
      std::set<size_t> seen;
      for(const auto value:py::reinterpret_borrow<py::iterable>(values)) {
        TORCH_CHECK(py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value),
                    "XDNA planner catalogue: argument role needs integer index");
        const auto index=value.cast<int64_t>();
        TORCH_CHECK(index>=0 && index<=std::numeric_limits<int>::max() && seen.insert(size_t(index)).second,
                    "XDNA planner catalogue: invalid or duplicate argument role");
        result.push_back(size_t(index));
      }
      return result;
    };
    if(d.contains("value_dependencies")) {
      TORCH_CHECK(py::isinstance<py::dict>(d["value_dependencies"]),"XDNA planner catalogue: value dependency table");
      for(const auto& [op,arguments]:d["value_dependencies"].cast<py::dict>()) {
        TORCH_CHECK(py::isinstance<py::str>(op) && !op.cast<std::string>().empty(),
                    "XDNA planner catalogue: value dependency operation name");
        c.value_dependencies.emplace(op.cast<std::string>(),argument_roles(arguments));
      }
    }
    for (const auto& [name, p] : d["profiles"].cast<py::dict>()) {
      const auto pd = p.cast<py::dict>();
      c.image_of[name.cast<std::string>()] = pd.contains("image") ? pd["image"].cast<std::string>() : "";
    }
    for (const auto& [name, e] : d["executors"].cast<py::dict>()) {
      const auto profile = e.cast<py::dict>()["profile"].cast<std::string>();
      TORCH_CHECK(c.image_of.count(profile), "XDNA planner catalogue: executor ", name.cast<std::string>(),
                  ": unknown profile ", profile);
      c.profile_of[name.cast<std::string>()] = profile;
      const auto executor = e.cast<py::dict>();
      if (executor.contains("node_handler")) {
        const auto handler = executor["node_handler"].cast<std::string>();
        TORCH_CHECK(optimizer_node_handlers().count(handler), "XDNA planner catalogue: unknown optimizer node handler ", handler);
        c.node_handlers.emplace(name.cast<std::string>(), handler);
      }
      if (executor.contains("consumes_batches"))
        for (const auto& value : executor["consumes_batches"]) {
          const auto engine = value.cast<std::string>();
          TORCH_CHECK(deferred_batch_starters().count(engine), "XDNA planner catalogue: no batch handler for ", engine);
          TORCH_CHECK(c.consumed_batches[name.cast<std::string>()].insert(engine).second,
                      "XDNA planner catalogue: duplicate consumed batch ", engine);
        }
    }
    const auto handlers = d["stage_handlers"].cast<py::dict>();
    TORCH_CHECK(handlers.size() == 2 && handlers.contains("fwd") && handlers.contains("bwd"),
                "XDNA planner catalogue: expected forward and backward stage handlers");
    auto load_handlers = [&](const char* executor, const auto& registered, int first, int end) {
      for (const auto& [kind, name] : handlers[executor].cast<py::dict>()) {
        const auto stage_kind = kind.cast<std::string>(), id = name.cast<std::string>();
        const auto it = registered.find(id);
        TORCH_CHECK(it != registered.end() && it->second.kind == stage_kind,
                    "XDNA planner catalogue: incompatible or unknown ", executor, " stage handler ", id, " for ", stage_kind);
        c.stage_handlers[executor].emplace(stage_kind, id);
      }
      for (int kind = first; kind < end; ++kind)
        TORCH_CHECK(c.stage_handlers[executor].count(step_plan::kKindNames[kind]),
                    "XDNA planner catalogue: missing ", executor, " stage handler ", step_plan::kKindNames[kind]);
    };
    load_handlers("fwd", forward_exec::handlers(), 0, int(step_plan::Kind::Epi));
    load_handlers("bwd", backward_exec::handlers(), int(step_plan::Kind::Epi), int(step_plan::Kind::Dw));
    std::set<std::string> read_kinds;
    for (const auto& [executor, kinds] : c.stage_handlers)
      for (const auto& [kind, handler] : kinds) read_kinds.insert(kind);
    const auto read_rules = d["stage_reads"].cast<py::dict>();
    TORCH_CHECK(read_rules.size() == read_kinds.size(), "XDNA stage reads: missing or foreign handler kind");
    for (const auto& [kind, values] : read_rules) {
      const auto name = kind.cast<std::string>();
      TORCH_CHECK(read_kinds.count(name), "XDNA stage reads: foreign handler kind ", name);
      auto& rules = c.read_rules[name];
      std::set<int> arguments;
      auto index = [](py::handle value) {
        TORCH_CHECK(py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value),
                    "XDNA stage reads: index is not an integer");
        const auto index = value.cast<int64_t>();
        TORCH_CHECK(index >= 0 && index <= std::numeric_limits<int>::max(), "XDNA stage reads: index out of range");
        return int(index);
      };
      for (const auto& value : values.cast<py::list>()) {
        const auto rule = value.cast<py::dict>();
        std::set<std::string> fields;
        for (const auto& [key, unused] : rule) fields.insert(key.cast<std::string>());
        TORCH_CHECK((fields == std::set<std::string>{"argument"} || fields == std::set<std::string>{"argument", "link"}),
                    "XDNA stage reads: invalid rule fields");
        const int argument = index(rule["argument"]);
        TORCH_CHECK(arguments.insert(argument).second, "XDNA stage reads: duplicate argument");
        if (rule.contains("link")) {
          const int link = index(rule["link"]);
          TORCH_CHECK(link < 2, "XDNA stage reads: invalid link slot");
          rules.push_back(stage_reads::Linked{argument, size_t(link)});
        } else rules.push_back(stage_reads::Argument{argument});
      }
    }
    for (const auto& [op, value] : d["value_views"].cast<py::dict>()) {
      const auto name = op.cast<std::string>();
      const auto rule = value.cast<py::dict>();
      TORCH_CHECK(!name.empty(), "XDNA value view: empty op name");
      std::set<std::string> fields;
      for (const auto& [key, unused] : rule) fields.insert(key.cast<std::string>());
      auto index = [&](py::handle value) {
        TORCH_CHECK(py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value),
                    "XDNA value view: argument index is not an integer");
        const auto argument = value.cast<int64_t>();
        TORCH_CHECK(argument >= 0, "XDNA value view: negative argument index");
        return size_t(argument);
      };
      TORCH_CHECK(rule.contains("kind"), "XDNA value view: missing kind");
      const auto kind = rule["kind"].cast<std::string>();
      if (kind == "concat") {
        TORCH_CHECK((fields == std::set<std::string>{"kind", "input", "dimension"}), "XDNA value view: concat fields");
        const size_t input = index(rule["input"]), dimension = index(rule["dimension"]);
        TORCH_CHECK(input != dimension, "XDNA value view: duplicate argument");
        c.value_views.emplace(name, value_views::Concat{input, dimension});
      } else if (kind == "nearest2x") {
        TORCH_CHECK((fields == std::set<std::string>{"kind", "input", "size", "scales"}), "XDNA value view: upsample fields");
        const auto scales = rule["scales"].cast<py::list>();
        TORCH_CHECK(scales.size() == 2, "XDNA value view: expected two scale arguments");
        const size_t input = index(rule["input"]), size = index(rule["size"]);
        const std::array<size_t, 2> scale{index(scales[0]), index(scales[1])};
        TORCH_CHECK((std::set<size_t>{input, size, scale[0], scale[1]}.size() == 4), "XDNA value view: duplicate argument");
        c.value_views.emplace(name, value_views::Nearest2x{input, size, scale});
      } else TORCH_CHECK(false, "XDNA value view: unknown kind ", kind);
    }
    if (d.contains("value_writes")) {
      TORCH_CHECK(py::isinstance<py::dict>(d["value_writes"]), "XDNA value writes: expected operation table");
      for (const auto& [op, value] : d["value_writes"].cast<py::dict>()) {
        TORCH_CHECK(py::isinstance<py::str>(op) && py::isinstance<py::dict>(value), "XDNA value writes: expected op and rule");
        const auto name = op.cast<std::string>();
        const auto rule = value.cast<py::dict>();
        TORCH_CHECK(!name.empty() && rule.contains("kind") && py::isinstance<py::str>(rule["kind"]),
                    "XDNA value writes: missing op or kind");
        std::set<std::string> fields;
        for (const auto& [key, unused] : rule) fields.insert(key.cast<std::string>());
        const auto argument = [&](const char* field) {
          TORCH_CHECK(rule.contains(field) && py::isinstance<py::int_>(rule[field]) && !py::isinstance<py::bool_>(rule[field]),
                      "XDNA value writes: expected integer argument");
          const int64_t index = rule[field].cast<int64_t>();
          TORCH_CHECK(index >= 0 && index <= std::numeric_limits<int>::max(), "XDNA value writes: argument outside range");
          return step_graph::Argument{size_t(index), {}};
        };
        const auto kind = rule["kind"].cast<std::string>();
        if (kind == "zero") {
          TORCH_CHECK((fields == std::set<std::string>{"kind", "target"}), "XDNA value writes: zero fields");
          c.value_writes.emplace(name, channel_writes::Zero{argument("target")});
        } else if (kind == "copy") {
          TORCH_CHECK((fields == std::set<std::string>{"kind", "source", "target"}), "XDNA value writes: copy fields");
          const auto source = argument("source"), target = argument("target");
          TORCH_CHECK(source.index != target.index, "XDNA value writes: duplicate arguments");
          c.value_writes.emplace(name, channel_writes::Copy{source, target});
        } else if (kind == "fill") {
          TORCH_CHECK((fields == std::set<std::string>{"kind", "target", "scalar"}), "XDNA value writes: fill fields");
          const auto target = argument("target"), scalar = argument("scalar");
          TORCH_CHECK(target.index != scalar.index, "XDNA value writes: duplicate arguments");
          c.value_writes.emplace(name, channel_writes::Fill{target, scalar});
        } else TORCH_CHECK(false, "XDNA value writes: unknown kind ", kind);
      }
    }
    for (const auto& e : d["lowerings"]) {
      step_plan::Lowering l;
      l.name = e["name"].cast<std::string>();
      l.check = e["check"].cast<std::string>();
      l.executor = e["executor"].cast<std::string>();
      if(e.contains("completed_inputs")) l.completed_inputs=argument_roles(e["completed_inputs"]);
      if(e.contains("value_dependencies")) l.value_dependencies=argument_roles(e["value_dependencies"]);
      if(e.contains("completed_predicate")) {
        l.completed_predicate=e["completed_predicate"].cast<std::string>();
        TORCH_CHECK(l.completed_predicate.empty() || l.completed_predicate=="scalar_combine" || l.completed_predicate=="dw_gradient",
                    "XDNA planner catalogue: unknown completed-input predicate");
      }
      if (e.contains("deferred_batch")) {
        l.deferred_batch = e["deferred_batch"].cast<std::string>();
        TORCH_CHECK(deferred_batch_starters().count(l.deferred_batch),
                    "XDNA planner catalogue: no batch handler for ", l.deferred_batch);
        TORCH_CHECK(e.contains("deferred_output") && py::isinstance<py::int_>(e["deferred_output"]) &&
                        !py::isinstance<py::bool_>(e["deferred_output"]),
                    "XDNA planner catalogue: deferred output needs an integer index");
        const auto output = e["deferred_output"].cast<int64_t>();
        TORCH_CHECK(output >= 0 && output <= std::numeric_limits<int>::max(), "XDNA planner catalogue: invalid deferred output index");
        l.deferred_output = size_t(output);
      } else TORCH_CHECK(!e.contains("deferred_output"), "XDNA planner catalogue: deferred output requires a batch");
      if (e.contains("coefficient_fields")) {
        std::set<size_t> seen;
        for (const auto& field : e["coefficient_fields"]) {
          TORCH_CHECK(py::isinstance<py::int_>(field) && !py::isinstance<py::bool_>(field),
                      "XDNA planner catalogue: coefficient fields need integer argument indices");
          const auto index = field.cast<int64_t>();
          TORCH_CHECK(index >= 0 && index <= std::numeric_limits<int>::max() && seen.insert(size_t(index)).second,
                      "XDNA planner catalogue: invalid coefficient field index");
          l.coefficient_fields.push_back(size_t(index));
        }
        TORCH_CHECK(!l.coefficient_fields.empty(), "XDNA planner catalogue: empty coefficient fields");
      }
      TORCH_CHECK(step_plan::kChecks.count(l.check), "XDNA planner catalogue: ", l.name, ": unknown check ", l.check);
      // The executors are native code: a catalogue names only these.
      TORCH_CHECK((l.executor == "fwd" || l.executor == "bwd" || l.executor == "weight_update" ||
                   l.executor == "gradient_norm" || l.executor == "adaptive_pool" || l.executor == "image_linear" || l.executor == "dense_linear" || l.executor == "float_loss" || l.executor == "float_ce") && c.profile_of.count(l.executor),
                  "XDNA planner catalogue: ", l.name, ": executor");
      for (const auto& s : e["stages"]) l.stages.push_back(s.cast<std::string>());
      if (e.contains("link")) {
        const auto link = e["link"].cast<py::dict>();
        l.link_arg = link["arg"].cast<int>();
        l.link_local = link["local"].cast<bool>();
        l.label = link["label"].cast<std::string>();
        if (link.contains("grid_arg")) l.grid_arg = link["grid_arg"].cast<int>();
        if (link.contains("arg2")) l.link_arg2 = link["arg2"].cast<int>();
        if (link.contains("why_producer")) l.why_producer = link["why_producer"].cast<std::string>();
        if (link.contains("why_place")) l.why_place = link["why_place"].cast<std::string>();
        for (const auto& k : link["producers"]) {
          l.link_producers.push_back(k.cast<std::string>());
          TORCH_CHECK(std::find(std::begin(step_plan::kKindNames), std::end(step_plan::kKindNames),
                                l.link_producers.back()) != std::end(step_plan::kKindNames),
                      "XDNA planner catalogue: ", l.name, ": unknown producer kind ", l.link_producers.back());
        }
      }
      for (const auto& f : e["needs"]) l.needs |= step_plan::fragment_bit(f.cast<std::string>());
      if (e.contains("gradient_forms")) {
        for (const auto& f : e["gradient_forms"]) {
          std::vector<std::string> terms;
          for (const auto& x : f["terms"]) terms.push_back(x.cast<std::string>());
          std::sort(terms.begin(), terms.end());
          std::string key;
          for (const auto& x : terms) key += (key.empty() ? "" : "+") + x;
          const auto source = f["source"].cast<std::string>();
          TORCH_CHECK(step_plan::kGradientSources.count(source), "XDNA planner catalogue: ", l.name,
                      ": unknown gradient source ", source);
          TORCH_CHECK(l.forms.emplace(key, source).second, "XDNA planner catalogue: ", l.name, ": form ", key, " twice");
        }
        for (const auto& x : e["outside_terms"]) l.outside_terms.insert(x.cast<std::string>());
      }
      const size_t k = c.lowerings.size();
      for (const auto& op : e["ops"]) {
        TORCH_CHECK(c.by_op.emplace(op.cast<std::string>(), k).second, "XDNA planner catalogue: two lowerings of ",
                    op.cast<std::string>());
      }
      c.lowerings.push_back(std::move(l));
    }
    std::set<std::string> node_executors;
    for (const auto& lowering : c.lowerings)
      if (lowering.check == "optimizer") node_executors.insert(lowering.executor);
    TORCH_CHECK(c.node_handlers.size() == node_executors.size(), "XDNA planner catalogue: optimizer node handler coverage");
    for (const auto& executor : node_executors)
      TORCH_CHECK(c.node_handlers.count(executor), "XDNA planner catalogue: missing optimizer node handler for ", executor);
    for (const auto& op : d["in_place_outputs"]) c.in_place.insert(op.cast<std::string>());
    // Parse compiler-owned stream selectors once. Execution and recording use
    // native data only, never a Python callback while holding graph locks.
    program_stream::Catalogue streams;
    const auto programs = d["programs"].cast<py::dict>();
    TORCH_CHECK(programs["schema"].cast<int>() == 1, "XDNA program stream catalogue: unknown schema");
    streams.target = programs["target"].cast<std::string>();
    streams.profile = programs["profile"].cast<std::string>();
    streams.completion = programs["stream_abi"].cast<py::dict>()["completion"].cast<std::map<std::string, int64_t>>();
    for (const auto& [name, e] : programs["engines"].cast<py::dict>()) {
      const auto family = e.cast<py::dict>()["family"].cast<std::string>();
      TORCH_CHECK(streams.engine_of.emplace(family, name.cast<std::string>()).second,
                  "XDNA program stream catalogue: duplicate family ", family);
      const auto entry = e.cast<py::dict>();
      streams.keys.emplace(family, program_stream::StreamKeys{entry["prefix"].cast<std::string>(),
          entry.contains("submission_prefix") ? entry["submission_prefix"].cast<std::string>() : std::string{}});
      streams.image_order.push_back(name.cast<std::string>());
    }
    auto require_engine = [&](const std::string& engine) {
      TORCH_CHECK(std::find(streams.image_order.begin(), streams.image_order.end(), engine) != streams.image_order.end(),
                  "XDNA planner catalogue: unknown batch engine ", engine);
    };
    for (const auto& lowering : c.lowerings)
      if (!lowering.deferred_batch.empty()) require_engine(lowering.deferred_batch);
    for (const auto& [executor, engines] : c.consumed_batches)
      for (const auto& engine : engines) require_engine(engine);
    const auto window = programs["window_stream"].cast<py::dict>();
    auto names = [](const py::handle& value) {
      TORCH_CHECK(py::isinstance<py::list>(value), "XDNA program stream catalogue: names must be a list");
      std::set<std::string> result;
      for (const auto& item : value.cast<py::list>()) {
        const auto name = item.cast<std::string>();
        TORCH_CHECK(!name.empty() && result.insert(name).second, "XDNA program stream catalogue: duplicate or empty name");
      }
      return result;
    };
    streams.fields = names(window["fields"]);
    for (const auto& mode : window["modes"].cast<py::list>()) {
      const auto value = mode.cast<py::dict>();
      streams.modes.push_back({value["engine"].cast<std::string>(), value["any"].cast<std::vector<std::string>>()});
    }
    for (const auto& [fragment, field] : window["attachments"].cast<py::dict>())
      streams.attachments.emplace_back(fragment.cast<std::string>(), field.cast<std::string>());
    for (const auto& [engine, fragments] : window["compatible"].cast<py::dict>()) {
      streams.window_order.push_back(engine.cast<std::string>());
      streams.compatible.emplace(engine.cast<std::string>(), names(fragments));
    }
    streams.validate();
    auto& cache = step_plan_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    step_plan::catalogue() = std::move(c);
    program_stream::catalogue() = std::move(streams);
    cache.invalidate();
  }, "The step planner's engine catalogue (xdna_train.planner_catalogue)");
#include "program_partition_bindings.inc"
#include "program_outcome_bindings.inc"
#include "program_coordination_bindings.inc"
  m.def("conv_stride_family_gap", &conv_input_geometry::stride_family_gap,
        "Name of a checked convolution family if its resident plan is absent");
  m.def("plan_step_graph", [](const pybind11::list& nodes) {
    auto g = step_plan::graph_of(nodes);
    return step_plan::describe(g, step_plan::plan_captured_step(g));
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
