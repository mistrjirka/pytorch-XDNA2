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
#include <ATen/ops/abs_ops.h>
#include <ATen/ops/abs_native.h>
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
#include "instruction_cache.h"
#include "instruction_binding.h"
#include "packed_buffer.h"
#include "program_kernel.h"
#include "program_partition.h"
#include "program_stream.h"
#include "window_stream.h"
#include "window_inputs.h"
#include "output_storage.h"
#include "execution_pipeline.h"
#include "selected_program.h"
#include "step_schedule.h"
#include "conv_input_geometry.h"
#include "dw_operand_geometry.h"
#include "dw_stream.h"
#include "dw_execution.h"
#include "forward_row_values.h"
#include "coefficient_layout.h"
#include "gradient_sources.h"
#include "backward_stage.h"
#include "step_graph.h"
#include "stage_reads.h"
#include "value_views.h"
#include "row_declarations.h"
#include "scheduled_values.h"
#include "deferred_batches.h"
#include "deferred_jobs.h"
#include "adam_layout.h"
#include "allocation_version.h"
#include "optimizer_execution.h"
#include "parameter_layout.h"
#include "program_outcome.h"
#include "program_coordination.h"
#include "program_compiler.h"
#include "program_coordination_bindings.h"
#include "window_exports.h"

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
// g_conv3x3w_npu_runs counts convolutions actually executed on the NPU.  Every
// conv an NPU engine supports runs there: placement is never chosen by timing
// (plan C2: a CPU path that times faster while the step is mixed CPU / NPU
// measures the unfinished design, not the engine).
at::Tensor xdna_empty_like_layout(const at::Tensor& reference);
// Set by stride2_input_grad around its phase plans (Conv3x3wPlan::tap_class).
thread_local int g_conv_tap_class = 0;
// A packed input for the next run() on this thread whose input shape matches
// (the 4 dX phases share dY's pack); run() takes it, or packs and leaves it here.
thread_local std::shared_ptr<Conv3x3wPacked> g_conv_shared_input;
thread_local bool g_conv_share_input = false;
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

program_kernel::Cache& program_contexts() {
  static auto* cache = new program_kernel::Cache([](const program_kernel::Identity& identity) {
    TORCH_CHECK(!shim_dispatch_poisoned(), "NPU context load refused after an incomplete timeout; restart the process");
    auto* kernel = shim_kernel_load(xdna_device(), identity.image.c_str(), nullptr, QOS_PRIORITY_NONE);
    TORCH_CHECK(kernel, "failed to load ", identity.image, ": ", shim_last_error());
    return program_kernel::Lease(kernel, shim_kernel_close);
  });
  return *cache;
}
program_kernel::Identity compatibility_program(const std::filesystem::path& image) {
  return program_kernel::Identity::compatibility(std::filesystem::absolute(image).lexically_normal().string());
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
  const uint64_t id;
  deferred_jobs::Inputs inputs;  // finalized before publication, no resource owners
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
  // Lazy metadata token, not a BO owner. Epochs can restart when storage
  // replaces its allocation, even while the StorageImpl remains alive.
  std::shared_ptr<const allocation_version::Identity> identity;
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
          std::fprintf(stderr, "torch-xdna2: NPU kernel programs: %d/%d checked, %s elapsed\n",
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
// shapes: each a new graph), and at most StepPlanCache::kArenas are kept (least
// recently used freed: buffers and streams).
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
  size_t next = 0;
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
thread_local ReplayArena::Instr* g_replay_instr = nullptr;
std::atomic<uint64_t> g_replay_instr_clock{0};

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
  const auto& version = t.unsafeGetTensorImpl()->version_counter();
  return {reinterpret_cast<int64_t>(t.const_data_ptr()),
          version.enabled() ? static_cast<int64_t>(version.current_version()) : int64_t(-1),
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
  program_kernel::Lease context;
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
    context.reset();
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
  std::string key;
  // Null after an instruction-memory eviction (instr_evictors): run()
  // uploads it again before its dispatch.
  ShimBo* instr = nullptr;
  size_t instr_words = 0;
  // Keep source words when source regions or private scratch need address
  // patches. Per-dispatch copies use the two patched BOs below.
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

struct XdnaConv3x3wRuntime;
thread_local const XdnaConv3x3wRuntime* g_locked_conv_runtime = nullptr;

struct XdnaConv3x3wRuntime {
  static constexpr int64_t kN = 128;
  static constexpr int64_t kKStep = 64;
  static constexpr int64_t kGroupOutRows = 2048;
  static constexpr int64_t kGroupRows = 2182;
  static constexpr int64_t kMaxGroups = 1024;

  IronStreamBuilder builder;

  std::mutex mutex;  // kernel, streams, dispatch
  struct Guard {
    std::unique_lock<std::mutex> held;
    const XdnaConv3x3wRuntime* was = g_locked_conv_runtime;
    explicit Guard(XdnaConv3x3wRuntime& runtime) : held(runtime.mutex) { g_locked_conv_runtime = &runtime; }
    ~Guard() { g_locked_conv_runtime = was; }
  };
  std::optional<program_kernel::Identity> program;
  std::map<std::string, std::unique_ptr<Conv3x3wStream>> streams;
  std::optional<StreamScratchBinding> scratch_binding;
  std::shared_ptr<Conv3x3wPacked> scratch;

  void patch_scratch(std::vector<uint32_t>& words, ShimBo* base) {
    if (!scratch_binding) return;
    if (!scratch) scratch = acquire_npu_out_fresh(scratch_binding->bytes);
    scratch_binding->patch(words, base, scratch->bo);
  }

  static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

  std::filesystem::path xclbin_path() const {
    return std::filesystem::path(builder.dir) / "conv3x3w.xclbin";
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

  // The instruction BO for one dispatch with source/scratch bindings (run()
  // keeps at most one in flight per stream; two copies for slack).
  // TODO(C1): one-stage plans remove this per-op re-patch/upload path, using
  // the submission service's address-signature replay for scratch as well.
  ShimBo* patched_instr(Conv3x3wStream& st, ShimBo* x_arg, int64_t g0, const ConvMultiInput* mi, ShimKernel* kernel) {
    if (!mi && !scratch_binding) return st.instr;
    auto w = st.words;
    if (mi) {
      std::vector<std::pair<const XdnaConvRows*, int64_t>> srcs;
      for (const auto& src : mi->srcs) srcs.emplace_back(src.rows.get(), 0);
      patch_sources(w, x_arg, g0, srcs);
    }
    // Patch scratch last: its argument-zero offset is already relative to
    // x_arg and must not be interpreted again as a source region.
    patch_scratch(w, x_arg);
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
    Guard guard(*this);
    mr->context = load_kernel_locked();
    auto* kernel = mr->context.get();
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
      } else {
        const auto& src = *pro->rows;
        const size_t row0 = static_cast<size_t>(
            src.base - src.margin * m.in_rs - static_cast<const uint16_t*>(src.npu->ptr)) * 2;
        x_bo = src.npu->sub(row0, static_cast<size_t>(m.groups * kGroupOutRows + kConv3x3wWinRows) *
                                      static_cast<size_t>(m.in_rs) * 2);
      }
      if (mi || scratch_binding) {
        auto w = ms[pr]->words;
        if (mi) patch_sources(w, x_bo, 0, srcs);
        patch_scratch(w, x_bo);
        instr = alloc_instr_bo(kernel, w.size() * 4);
        TORCH_CHECK(instr && shim_bo_write(instr, w.data(), w.size() * 4, 0) == 0 &&
                        shim_bo_sync_to_device(instr) == 0,
                    "failed to upload a patched conv3x3w stream: ", shim_last_error());
        mr->instr.push_back(instr);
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
      Guard lock(*this);
      auto it = streams.find(p.key);
      if (it != streams.end()) return it->second.get();
    }
    if (!builder.ready(p.key, build_args(p))) {
      if (with_pieces) {
        for (const auto& [g0, q] : piece_plans(p)) builder.request(q.key, build_args(q));
      }
      return nullptr;
    }
    Guard lock(*this);
    return load_stream_locked(p.key);
  }

  // A built stream by key, e.g. a materialize one (conv3x3w.py --mat): nullptr
  // until built (the build is queued).
  Conv3x3wStream* stream_by_key(const std::string& key, const std::string& args) {
    {
      Guard lock(*this);
      auto it = streams.find(key);
      if (it != streams.end()) return it->second.get();
    }
    if (!builder.ready(key, args)) return nullptr;
    Guard lock(*this);
    return load_stream_locked(key);
  }

  program_kernel::Lease load_kernel_locked() {
    if (!program) program = compatibility_program(xclbin_path());
    return program_contexts().acquire(*program);
  }

  void upload_instr_locked(Conv3x3wStream& s, const std::vector<char>& blob) {
    const auto context = load_kernel_locked();
    s.instr = alloc_instr_bo(context.get(), blob.size());
    TORCH_CHECK(s.instr, "failed to allocate conv3x3w stream: ", shim_last_error());
    TORCH_CHECK(shim_bo_write(s.instr, blob.data(), blob.size(), 0) == 0 && shim_bo_sync_to_device(s.instr) == 0,
                "failed to upload conv3x3w stream: ", shim_last_error());
    s.instr_words = blob.size() / 4;
  }
  void ensure_instr_locked(Conv3x3wStream& s) {
    if (!s.instr) upload_instr_locked(s, XdnaGemmRuntime::read_file(builder.path(s.key).string()));
  }
  // Instruction-memory pressure: every stream's instruction buffers, when no
  // dispatch of this runtime is in flight (its mutex is free; a caller that
  // holds it is the allocating thread itself).
  bool evict_instr() {
    // The allocator can call back while this thread owns the runtime. Do not
    // try_lock our own non-recursive mutex or free the stream being prepared.
    if (g_locked_conv_runtime == this) return false;
    std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
    if (!lock) return false;
    bool freed = false;
    for (auto& [key, s] : streams) {
      for (ShimBo** bo : {&s->instr, &s->patched[0], &s->patched[1]}) {
        if (!*bo) continue;
        shim_bo_free(*bo);
        *bo = nullptr;
        freed = true;
      }
    }
    return freed;
  }

  Conv3x3wStream* load_stream_locked(const std::string& key) {
    auto it = streams.find(key);  // another thread may have loaded it
    if (it != streams.end()) return it->second.get();
    auto blob = XdnaGemmRuntime::read_file(builder.path(key).string());
    TORCH_CHECK(blob.size() % 4 == 0, "conv3x3w stream is not word aligned: ", key);
    auto s = std::make_unique<Conv3x3wStream>();
    s->key = key;
    upload_instr_locked(*s, blob);
    if (scratch_binding || key.find("_s") != std::string::npos) {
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
      auto* bo = shim_bo_alloc(xdna_device(), nullptr, b_bytes, 2, 0);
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
    Guard guard(*this);
    const auto context = load_kernel_locked();
    auto* kernel = context.get();
    for (auto& pc : pieces) ensure_instr_locked(*pc.stream);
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
      ShimBo* instr = patched_instr(*pc.stream, data[0], pc.g0, multi, kernel);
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
    auto p = plan(input, weight, false, stride, padding, dilation, transposed,
                  output_padding, groups);
    if (!p) return std::nullopt;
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
    // The core reads the input directly whenever it can: the packed
    // alternative is a host pass between engines (plan C2: not chosen by
    // timing).
    if (dp) {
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
    auto out = run(input, weight, false, bias, *p, *s, "npu_conv3x3w.fwd.run",
                   keep && !p->prologue ? &packed : nullptr, nullptr, nullptr,
                   multi ? &*multi : nullptr);
    if (packed) attach_packed(input, p->chunks, std::move(packed));
    std::shared_ptr<Conv3x3wMatRows> mr;
    if (keep && p->prologue && (multi || !plain_rows)) {
      mr = materialize(input, mats, mss, multi ? &*multi : nullptr);
      attach_mat_rows(input, mr);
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
  // A scalar invocation identity, not a retained node. Clearing completed
  // operands also clears this origin; missing origin never means no work.
  std::optional<uint64_t> producer;
  std::shared_ptr<const program_selection::Program> program;  // whole-step choice; none means compatibility image
  std::shared_ptr<const deferred_batches::Bound> batch;  // metadata only, bound before a pending job is claimed
  std::shared_ptr<Conv3x3wPacked> x_buf, d_buf;
  std::shared_ptr<XdnaConvRows> x_rows, d_rows;
  std::shared_ptr<Conv3x3wMatRows> x_mat;  // x_rows came from it: wait before reading
};

using Conv3x3wDwPlan = dw_stream::Plan;

// conv3x3w_dw.S2_COLS: dW column -> (phase, kernel row on the half grid).
constexpr int kDwStride2Cols[6][2] = {{0, 1}, {1, 1}, {2, 0}, {2, 1}, {3, 0}, {3, 1}};

bool npu_adam_weight(const at::Tensor& weight);  // adam_engine: its optimizer state is on the NPU already

// A loaded program (xclbin) and the words of the streams its submissions
// join, keyed by stream name: a window program (step_plan::program_for's
// name, conv3x3w-<program>.xclbin) or the weight-update program (dW and Adam
// streams, "dw:" / "adam:" keys).
struct ChainProgram {
  std::string name;
  std::optional<program_kernel::Identity> program;
  // Guards words and instr: the weight-update program is also submitted from
  // the async dW helper thread (run_dw_batch).
  std::mutex mutex;
  std::map<std::string, std::vector<uint32_t>> words;
  std::vector<InstrPiece> instr;  // the last submission's dispatches (outside a replay arena)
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
        if (!busy || p->instr.empty()) continue;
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
void submit(ChainProgram& prog, const StreamList& stream, std::vector<Targets>& targets, ShimBo* base,
            const char* phase);
}  // namespace chain_exec

struct XdnaConv3x3wDwRuntime {
  static constexpr int64_t kKStep = dw_stream::kKStep;
  static constexpr int64_t kGroupOutRows = dw_stream::kGroupOutRows;
  static constexpr int64_t kGroupRows = 2182;
  // Beyond 15 chunks a packed operand's fill takes one group per task
  // (conv3x3w_dw.py per_task: the shim stride limit).
  static constexpr int64_t kMaxChunks = dw_stream::kMaxChunks;
  static constexpr int64_t kAcc = 3 * 64 * 32;
  static constexpr int64_t kCols = 6, kRows = 4;

  IronStreamBuilder builder;

  std::mutex mutex;
  std::optional<program_kernel::Identity> program;
  ShimBo* c = nullptr;
  void* c_ptr = nullptr;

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

  // Actual published rows can run pending materialization. This is execution
  // preparation, never a shape/layout query during whole-step lowering.
  static void prepare_row_inputs(Conv3x3wDwPlan& p, const at::Tensor& input, const at::Tensor& grad_output) {
    // Stage 6: operands still in directly readable rows are read there (the
    // forward or dX conv read them the same way and packed nothing).  Only
    // rows on this plan's grid: a wide-grid forward (W 128: one strip of 130)
    // writes other rows than the dW's strips (two of 66), and reading them as
    // strips runs past the buffer.
    // TODO: the dW reading wide-grid rows (window segments, as the forward)
    // removes the pack of those operands; revisit with the dW on the window
    // data path (plan A1).
    auto on_grid = [&](const XdnaConvRows& r) { return r.strips == p.strips && r.wp == p.wp; };
    if (auto r = p.stride2 ? nullptr : conv_direct_input(input); r && on_grid(*r)) {
      p.x_rs = r->row_stride;
    } else if (auto m = p.stride2 ? nullptr : mat_rows_of(input, false); m && on_grid(*m->rows)) {
      p.x_rs = m->rows->row_stride;  // P1: the forward's materialized rows
    }
    if (auto r = conv_direct_input(grad_output); r && on_grid(*r)) p.d_rs = r->row_stride;
  }

  static void describe_passes(Conv3x3wDwPlan& p) {
    const auto recipe = dw_stream::recipe(p);
    p.passes = dw_stream::describe(recipe, {dw_stream::input_rows(p.x_rs), dw_stream::input_rows(p.d_rs)});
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

  // True once every pass stream exists (missing ones are queued for build).
  bool ready(const Conv3x3wDwPlan& p) {
    bool all = true;
    for (const auto& [key, args] : p.passes) all &= builder.ready(key, args);
    return all;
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

  program_kernel::Lease load_kernel() {
    if (!program) program = compatibility_program(std::filesystem::path(builder.dir) / builder.xclbin);
    auto context = program_contexts().acquire(*program);
    if (!c) c = alloc(static_cast<size_t>(kCols * kRows * kAcc * 4), &c_ptr);
    return context;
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
  // C [6 col][4 row][3 dx][8 ci blk][4 co blk][8 ci][8 co] fp32 of pass i
  // into gw [cout][cin][3][3] bf16 (stride 2: the phase conv's dW); column =
  // 3 * local input chunk + dy, row = 32-channel slice of the 128 outputs.
  static void unpack_pass(uint16_t* gw, const Conv3x3wDwPlan& p, size_t i, const float* cf) {
    const int64_t ci_pass = static_cast<int64_t>(i) / ceil_div(p.cochunks, 2);
    const int64_t co_pass = static_cast<int64_t>(i) % ceil_div(p.cochunks, 2);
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
  // The passes' _g streams (conv3x3w_dw --g-state): the dW written into the
  // G slots of a parameter's optimizer state s (adam.py's order), no
  // output sync or unpack.
  bool state_ready(const Conv3x3wDwPlan& p) {
    // Stride 2 (_s_g): whole 128-channel blocks of real input chunks.
    bool ok = p.chunks % (p.stride2 ? 8 : 2) == 0 && p.cochunks % 2 == 0;
    for (const auto& pass : p.passes) {
      const auto state = dw_stream::state_pass(pass);
      ok = ok && builder.ready(state.key, state.args);
    }
    return ok;
  }
  // The dW passes into s's G, appended to `joined` with their buffer patches
  // moved onto `base` (any-BO patching, as the chains): one submission per
  // weight (compute_state), or every weight's and the optimizer step's
  // (adam_engine::run_fused).  The caller holds the mutex, the kernel loaded.
  // One pass's output tile, C [6 col][4 row][3 dx][8 ci blk][4 co blk][8 ci][8 co] fp32.
  static constexpr size_t kPassBytes = static_cast<size_t>(kCols * kRows * kAcc) * 4;
  // A job's passes into C tiles, pass i at off + i * kPassBytes of c_out, as
  // entries of a weight-update submission on `prog` ("dw:" keys).
  // `words` receives compatibility stream words. A selected image loads its own.
  void pass_entries(ChainProgram* words, chain_exec::StreamList& stream, std::vector<chain_exec::Targets>& targets,
                    ShimBo* c_out, uint64_t off, const Conv3x3wDwPlan& p, const Conv3x3wDwJob& job) {
    if (job.x_mat) job.x_mat->wait();
    ShimBo* x_bo = operand_bo(p, job.x_buf, job.x_rows);
    ShimBo* d_bo = operand_bo(p, job.d_buf, job.d_rows);
    for (size_t i = 0; i < p.passes.size(); ++i) {
      const auto& key = p.passes[i].first;
      const auto name = program_stream::catalogue().submission_key("conv3x3w_dw", key);
      if (words) {
        std::lock_guard<std::mutex> program_lock(words->mutex);
        if (!words->words.count(name)) words->words.emplace(name, words_of(key));
      }
      stream.push_back({"conv3x3w_dw", name, p.passes[i].second, {}});
      targets.push_back({{0, {{x_bo, 0}}}, {1, {{d_bo, 0}}}, {2, {{c_out, off + i * kPassBytes}}}});
    }
  }
  // The words of stream `key` (guarded by mutex).
  const std::vector<uint32_t>& words_of(const std::string& key) {
    auto it = state_words.find(key);
    if (it == state_words.end()) {
      auto blob = XdnaGemmRuntime::read_file(builder.path(key).string());
      TORCH_CHECK(blob.size() % 4 == 0 && blob.size() >= 16, "conv3x3w_dw stream is not word aligned: ", key);
      std::vector<uint32_t> w(blob.size() / 4);
      std::memcpy(w.data(), blob.data(), blob.size());
      it = state_words.emplace(key, std::move(w)).first;
    }
    return it->second;
  }
  // A weight's dW passes into its state S, as entries of a weight-update
  // submission ("dw:" keys; their words copied into `words`, if compatibility).
  void state_pass_entries(ChainProgram* words, chain_exec::StreamList& stream,
                          std::vector<chain_exec::Targets>& targets, ShimBo* s, const Conv3x3wDwPlan& p,
                          const Conv3x3wDwJob& job) {
    if (job.x_mat) job.x_mat->wait();
    ShimBo* x_bo = operand_bo(p, job.x_buf, job.x_rows);
    ShimBo* d_bo = operand_bo(p, job.d_buf, job.d_rows);
    for (const auto& pass : p.passes) {
      const auto state = dw_stream::state_pass(pass);
      const auto name = program_stream::catalogue().submission_key("conv3x3w_dw", state.key);
      if (words) {
        std::lock_guard<std::mutex> program_lock(words->mutex);
        if (!words->words.count(name)) words->words.emplace(name, words_of(state.key));
      }
      stream.push_back({"conv3x3w_dw", name, state.args, {}});
      targets.push_back({{0, {{x_bo, 0}}}, {1, {{d_bo, 0}}}, {2, {{s, 0}}}});
    }
  }
  void compute_state(ShimBo* s, const Conv3x3wDwPlan& p, const Conv3x3wDwJob& job);
  std::map<std::string, std::vector<uint32_t>> state_words;  // the passes' stream words (guarded by mutex)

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

// Compatibility dW/Adam grouping remains until the plan supplies each
// stream's selected image. Physical context addresses are not identities.
// Streams lower at the selected image's final ABI, and a chosen image is never
// replaced by a per-submission choice.
ChainProgram* selected_chain_program(const program_selection::Program& selected, const program_stream::StreamList& stream) {
  static std::mutex mutex;  // main thread and the async dW helper
  static auto* programs = new std::map<program_kernel::Identity, ChainProgram>();  // process lifetime
  ChainProgram* prog;
  {
    std::lock_guard<std::mutex> lock(mutex);
    prog = &(*programs)[selected.identity];
    if (!prog->program) {
      prog->program = selected.identity;
      prog->name = "selected:" + selected.identity.image;
      prog->scratch_binding = StreamScratchBinding::parse(program_stream::catalogue().completion);
      register_chain_program(prog);
    }
  }
  std::vector<std::pair<std::string, program_stream::Stream>> missing;
  {
    std::lock_guard<std::mutex> lock(prog->mutex);
    for (const auto& entry : stream)
      if (!entry.key.empty() && !prog->words.count(entry.key)) missing.emplace_back(selected.canonical, entry);
  }
  if (missing.empty()) return prog;
  const auto service = program_compiler_service();
  TORCH_CHECK(service, "XDNA program compiler is not configured");
  const auto& catalogue = program_stream::catalogue();
  service->lower_selected(missing, catalogue, {{selected.canonical, selected.image}});
  for (const auto& [canonical, entry] : missing) {
    auto blob = XdnaGemmRuntime::read_file((selected.image.directory / (catalogue.compiler_key(entry) + ".bin")).string());
    TORCH_CHECK(blob.size() % 4 == 0 && blob.size() >= 16, "selected stream is not word aligned: ", entry.key);
    std::vector<uint32_t> words(blob.size() / 4);
    std::memcpy(words.data(), blob.data(), blob.size());
    std::lock_guard<std::mutex> lock(prog->mutex);
    prog->words.emplace(entry.key, std::move(words));
  }
  return prog;
}

ChainProgram& weight_update_program(const program_kernel::Identity& program) {
  static auto* programs = new std::map<program_kernel::Identity, ChainProgram>();
  static std::mutex mutex;  // main thread and the async dW helper
  std::lock_guard<std::mutex> lock(mutex);
  auto& prog = (*programs)[program];
  if (!prog.program) {
    prog.name = "weight_update";
    prog.program = program;
    register_chain_program(&prog);
  }
  return prog;
}

// Streams of one weight-update submission, each with the image its schedule
// position chose. An image change splits it: every stream ends with a full
// worker barrier, and each submission completes before the next starts.
using WeightUpdateOwners = std::vector<std::shared_ptr<const program_selection::Program>>;
std::atomic<uint64_t> g_selected_weight_updates{0};
void submit_weight_update(ChainProgram* compatibility, const chain_exec::StreamList& stream,
                          std::vector<chain_exec::Targets>& targets, const WeightUpdateOwners& owners, ShimBo* base,
                          const char* label) {
  TORCH_CHECK(owners.size() == stream.size(), "weight update stream has no image choice");
  for (size_t first = 0; first < stream.size();) {
    size_t last = first + 1;
    while (last < stream.size() && owners[last] == owners[first]) ++last;
    const chain_exec::StreamList part(stream.begin() + first, stream.begin() + last);
    std::vector<chain_exec::Targets> bound(targets.begin() + first, targets.begin() + last);
    auto* prog = owners[first] ? selected_chain_program(*owners[first], part) : compatibility;
    if (owners[first]) g_selected_weight_updates.fetch_add(part.size(), std::memory_order_relaxed);
    TORCH_CHECK(prog, "weight update stream has no compatibility program");
    chain_exec::submit(*prog, part, bound, base, label);
    first = last;
  }
}

void XdnaConv3x3wDwRuntime::compute_state(ShimBo* s, const Conv3x3wDwPlan& p, const Conv3x3wDwJob& job) {
  chain_exec::StreamList stream;
  std::vector<chain_exec::Targets> targets;
  ChainProgram* prog = nullptr;
  {
    std::lock_guard<std::mutex> guard(mutex);
    if (!job.program) {
      load_kernel();
      prog = &weight_update_program(*program);
    }
    state_pass_entries(prog, stream, targets, s, p, job);
  }
  // The shared service owns the physical lease and instruction storage
  // through completion, including reader-triggered state dWs.
  const WeightUpdateOwners owners(stream.size(), job.program);
  if (!stream.empty()) submit_weight_update(prog, stream, targets, owners, s, "npu_conv3x3w.dw.run");
}

// Plan B4: the step's dW of weights without optimizer-engine state (64-channel,
// 1x1, stem, 4x4 and transposed convs, a weight before its state exists) are
// not started one by one.  They register here; the first one needed (the
// weight-update submission, or a reader of one gradient) runs every pending
// one as ONE submission after the last dX, each pass into its own C tile.
struct HostDwOutput { uint16_t* data; };
struct StateDwOutput { std::shared_ptr<Conv3x3wPacked> buffer; };
using DwOutput = std::variant<HostDwOutput, StateDwOutput>;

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

// The batch's passes as entries of a submission on prog.
void add_dw_batch(DwBatch& b, ChainProgram* prog, chain_exec::StreamList& stream,
                  std::vector<chain_exec::Targets>& targets, WeightUpdateOwners& owners) {
  using R = XdnaConv3x3wDwRuntime;
  size_t passes = 0;
  for (const auto& it : b.items)
    if (std::holds_alternative<HostDwOutput>(it.e.output)) passes += it.e.plan.passes.size();
  if (passes) b.c = acquire_npu_out(passes * R::kPassBytes);
  uint64_t off = 0;
  for (auto& it : b.items) {
    std::unique_lock<std::mutex> lock(it.e.rt->mutex);
    const auto& selected = it.e.dw->program;
    if (const auto* state = std::get_if<StateDwOutput>(&it.e.output)) {
      if (!selected) it.e.rt->load_kernel();
      if (selected || (prog && it.e.rt->program == prog->program)) {
        it.e.rt->state_pass_entries(selected ? nullptr : prog, stream, targets, state->buffer->bo, it.e.plan, *it.e.dw);
      } else {  // another compatibility image: execute before the joined submission
        lock.unlock();
        it.e.rt->compute_state(state->buffer->bo, it.e.plan, *it.e.dw);
      }
    } else if (!it.e.plan.passes.empty()) {
      it.off = off;
      it.e.rt->pass_entries(selected ? nullptr : prog, stream, targets, b.c->bo, off, it.e.plan, *it.e.dw);
      off += it.e.plan.passes.size() * R::kPassBytes;
    }
    owners.resize(stream.size(), selected);
  }
}

// After the submission: every gradient from its C tiles, the claimed jobs
// done (with the failure, if any, which it returns).
std::exception_ptr finish_dw_batch(DwBatch& b, std::exception_ptr failure) {
  using R = XdnaConv3x3wDwRuntime;
  if (!failure && b.c) {
    try {
      ScopedMappedCpu unpack_phase("npu_conv3x3w.dw.unpack");
      TORCH_CHECK(shim_bo_sync_from_device(b.c->bo) == 0, "failed to sync conv3x3w_dw output: ", shim_last_error());
      const auto* cf = static_cast<const uint8_t*>(b.c->ptr);
      for (const auto& it : b.items) {
        const auto* host = std::get_if<HostDwOutput>(&it.e.output);
        if (!host) continue;
        const auto& plan = it.e.plan;
        // Stride 2: dW' of the phase conv first, then its real taps.
        std::vector<uint16_t> phase_dw(plan.stride2 ? size_t(plan.cout * plan.cin * 9) : 0);
        uint16_t* gw = plan.stride2 ? phase_dw.data() : host->data;
        for (size_t i = 0; i < plan.passes.size(); ++i)
          R::unpack_pass(gw, plan, i, reinterpret_cast<const float*>(cf + it.off + i * R::kPassBytes));
        if (plan.stride2) R::stride2_taps(host->data, gw, plan);
      }
    } catch (...) {
      failure = std::current_exception();
    }
  }
  complete_dw_batch(b, failure);
  return failure;
}

// A reader needs one registered dW. Join other jobs only when its producer
// received a bound batch before claiming, never from registry membership alone.
void run_dw_batch(XdnaConv3x3wDwRuntime* rt, const Conv3x3wDwJob* own) {
  DwBatch b;
  std::exception_ptr failure;
  try {
    {
      std::lock_guard<std::mutex> lock(rt->mutex);
      rt->load_kernel();
    }
    const auto demand = own ? own->batch : nullptr;
    const deferred_batches::Bound reader_only(deferred_batches::Demand({}, {}), {});
    b = claim_pending_dws(rt, own, demand ? *demand : reader_only);
    auto& prog = weight_update_program(*rt->program);
    chain_exec::StreamList stream;
    std::vector<chain_exec::Targets> targets;
    WeightUpdateOwners owners;
    add_dw_batch(b, &prog, stream, targets, owners);
    if (!stream.empty()) submit_weight_update(&prog, stream, targets, owners, b.c->bo, "npu_conv3x3w.dw.run");
  } catch (...) {
    failure = std::current_exception();
  }
  if (auto f = finish_dw_batch(b, failure)) std::rethrow_exception(f);  // the caller's own job reports it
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
  IronStreamBuilder builder;
  std::mutex mutex;
  std::optional<program_kernel::Identity> program;
  std::map<std::string, std::vector<uint32_t>> words;  // per stream key
};
std::unique_ptr<XdnaAdamRuntime>& adam_runtime_slot() {
  static auto* slot = new std::unique_ptr<XdnaAdamRuntime>();
  return *slot;
}
std::atomic<uint64_t> g_npu_adam_params{0};  // parameters stepped on the NPU
std::atomic<uint64_t> g_npu_adam_g_state{0};  // of them with the dW's G as it lay
std::atomic<uint64_t> g_npu_adam_host_fills{0};  // parameter / moment tensors filled from S (host reads)

namespace adam_engine {
using namespace adam_layout;

std::array<int64_t, 4> stride2_tap_counts() {
  return {int64_t(kStride2Taps[0].size()), int64_t(kStride2Taps[1].size()),
          int64_t(kStride2Taps[2].size()), int64_t(kStride2Taps[3].size())};
}
int64_t s2_dx_base(int64_t ncho, int64_t d_s2, int ph) {
  return adam_layout::s2_dx_base(ncho, d_s2, ph, stride2_tap_counts());
}

struct Param {
  // Independent optimizers can share a parameter, but not their moments.
  c10::weak_intrusive_ptr<c10::StorageImpl> m_owner{c10::intrusive_ptr<c10::StorageImpl>()};
  c10::weak_intrusive_ptr<c10::StorageImpl> v_owner{c10::intrusive_ptr<c10::StorageImpl>()};
  std::array<const c10::StorageImpl*, 2> moment_storages{};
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
  // P, M, V of S are the parameter's and its moments' values while those
  // tensors are the allocations and write epochs the last step left (their
  // host bytes are then pending host writes filled from S if read).
  std::array<std::optional<allocation_version::Stamp>, 3> pmv;
};

// Selection already matched the gradient allocation/epoch. Own a complete
// execution snapshot before claiming, since step_prepare clears q.g_job.
bool claim_state_dw(DwBatch& batch, Param& q) {
  if (!q.g_rt || !q.g_dw || !q.g_job) return false;
  DwBatch::Item item{q.g_job, {q.g_job, q.g_rt, q.g_plan, q.g_dw, StateDwOutput{q.s}, q.g_dw->producer}};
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
  for (const auto& state : parameter.states) {
    if (state->moment_storages == moments && !state->m_owner.expired() && !state->v_owner.expired() &&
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

// The parameter's stream words once it and the program exist, else null
// (queues a missing build; until it exists the parameter takes the CPU
// fallback).
const std::vector<uint32_t>* stream_words(XdnaAdamRuntime& rt, const std::string& key, const std::string& args) {
  if (!rt.builder.ready(key, args)) return nullptr;
  std::lock_guard<std::mutex> lock(rt.mutex);
  if (!rt.program) rt.program = compatibility_program(std::filesystem::path(rt.builder.dir) / rt.builder.xclbin);
  auto it = rt.words.find(key);
  if (it == rt.words.end()) {
    auto blob = XdnaGemmRuntime::read_file(rt.builder.path(key).string());
    TORCH_CHECK(blob.size() % 4 == 0 && blob.size() >= 16, "adam stream is not word aligned: ", key);
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    it = rt.words.emplace(key, std::move(w)).first;
  }
  return &it->second;
}
const std::vector<uint32_t>* stream(XdnaAdamRuntime& rt, const Param& q) { return stream_words(rt, q.key, q.args); }

// The gradient tensor [cout][cin][3][3] bf16 from G (round to nearest even,
// as the dW program's host unpack).
void unpack_g(const Conv3x3wPacked& state, int64_t cin, int64_t cout, uint16_t* gw) {
  ScopedMappedCpu phase("npu_adam.grad_read");
  TORCH_CHECK(shim_bo_sync_from_device(state.bo) == 0, "failed to sync the adam state: ", shim_last_error());
  const auto* st = static_cast<const uint16_t*>(state.ptr);
  for_each_value(cin, cout, [&](int64_t base, int64_t j, int64_t w) {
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
// s2_dx_slots): per input-channel block, then adam_engine::kDxSpare spare
// objects (identity taps, epilogue).
std::shared_ptr<Conv3x3wPacked> npu_adam_b(const at::Tensor& weight, bool dx, int64_t ob, size_t bytes, int64_t slot,
                                           int64_t s2 = 0, int ph = 0) {
  if (!adam_runtime_slot() || !adam_engine::eligible(weight, weight, weight, weight)) return nullptr;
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
bool npu_adam_current(const at::Tensor& weight, bool dx, int64_t slot, int64_t s2 = 0, size_t bytes = 0) {
  if (!adam_runtime_slot() || !adam_engine::eligible(weight, weight, weight, weight)) return false;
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
  // The last step's gradient may still be unread: fill it before G is
  // overwritten (its tensor alive: gradient accumulation, a later read).
  if (q->g_read) q->g_read->run_or_wait();
  return q;
}

// One step of parameter i on the NPU (torch's fused Adam semantics, adam.py).

const at::Tensor& optimizer_tensor_at(const step_graph::Argument& argument,
                                     const torch::jit::Stack& stack, size_t base) {
  TORCH_CHECK(base <= stack.size() && argument.index < stack.size() - base,
              "optimizer argument is outside its stack");
  const c10::IValue* value = &stack[base + argument.index];
  for (size_t element : argument.elements) {
    TORCH_CHECK(value->isList() && element < value->toListRef().size(), "optimizer argument has an invalid list path");
    value = &value->toListRef()[element];
  }
  TORCH_CHECK(value->isTensor(), "optimizer argument does not name a tensor");
  return value->toTensor();
}

void preserve_optimizer_writes(const std::vector<step_graph::Argument>& writes,
                               const torch::jit::Stack& stack, size_t base) {
  TORCH_CHECK(base <= stack.size(), "optimizer write barrier has an invalid stack base");
  for (const auto& write : writes) {
    const auto& tensor = optimizer_tensor_at(write, stack, base);
    if (tensor.defined() && tensor.device().type() == kXdnaType)
      materialize_dependents(allocation_from_tensor(tensor));
  }
}

// G is also a saved tensor value. A new explicit gradient can replace it
// without another backward (whose dw_target already preserves the old read).
// Finish that read before any dW claim, since it can need another state job.
// TODO(B4/D3): device-version snapshots instead of this host preservation.
bool prepare_state_gradient(Param& q, const at::Tensor& gradient, const optimizer_execution::Gradient& request) {
  if (q.g_job && allocation_matches(q.gradient, *allocation_from_tensor(gradient)) &&
      optimizer_execution::permits_state_gradient(request.source, q.g_job->inputs, q.g_job->id))
    return true;
  if (q.g_read) q.g_read->run_or_wait();
  ensure_host_current(gradient);
  return false;
}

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
    if (allocation_matches(q.pmv[i], *a))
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
    auto* dst = static_cast<uint16_t*>(cpu_alias(*pmv[i]).data_ptr());
    release_pending_host_write(allocation_from_tensor(*pmv[i]));  // a finished job keeps the slot
    set_pending_host_write(*pmv[i], std::make_shared<DeferredHostJob>([cin = q.cin, cout = q.cout, s = q.s, dst, i]() {
      ScopedMappedCpu fill("npu_adam.host_fill");
      const auto* st = static_cast<const uint16_t*>(s->ptr);
      for_each_value(cin, cout, [&](int64_t base, int64_t j, int64_t w) { dst[w] = st[base + (2 + int64_t(i)) * kChunk + j]; });
      g_npu_adam_host_fills.fetch_add(1, std::memory_order_relaxed);
    }, deferred_jobs::Known{}));
    q.pmv[i] = allocation_stamp(*allocation_from_tensor(*pmv[i]));
  }
  q.f_epoch = q.pmv[0]->epoch;
  activate_param(param, q);
  g_npu_adam_params.fetch_add(1, std::memory_order_relaxed);
}

// The flat arena: every planned parameter the 3x3 state layout cannot hold
// (biases, BatchNorm parameters, 1x1 / 4x4 / narrow weights), stepped by
// one Adam stream per optimizer call and step count. Member i owns whole
// chunks from base: value w at chunk base + w / 1024, lane w % 1024, in torch
// order (no weight objects). The arena is whole rounds of the 32 cores, so a
// bias costs no dispatch of its own; tail lanes stay zero (zero G, M, V keep
// P zero). P, M, V stay in S between steps like a 3x3 state's.
std::atomic<uint64_t> g_npu_adam_flat_params{0};
bool flat_eligible(const at::Tensor& p, const at::Tensor& g, const at::Tensor& m, const at::Tensor& v) {
  auto ok = [&](const at::Tensor& t) {
    return t.defined() && t.device().type() == kXdnaType && t.scalar_type() == at::ScalarType::BFloat16 &&
           t.is_contiguous() && t.sizes() == p.sizes() && t.storage_offset() == 0 && !t.is_neg();
  };
  return p.numel() > 0 && ok(p) && ok(g) && ok(m) && ok(v);
}
// A gradient whose deferred producer (a dW job) has not finished: this
// submission may claim that job (claim_pending_dws), so flat_prepare could
// not read it before the run.  Such a parameter takes the host optimizer, as
// the step planner's DwGradient rule (see its flat TODO).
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
struct FlatMember {
  std::array<c10::weak_intrusive_ptr<c10::StorageImpl>, 3> owners{
      c10::weak_intrusive_ptr<c10::StorageImpl>(c10::intrusive_ptr<c10::StorageImpl>()),
      c10::weak_intrusive_ptr<c10::StorageImpl>(c10::intrusive_ptr<c10::StorageImpl>()),
      c10::weak_intrusive_ptr<c10::StorageImpl>(c10::intrusive_ptr<c10::StorageImpl>())};
  std::array<const c10::StorageImpl*, 3> storages{};
  int64_t base = 0, values = 0;
  std::array<std::optional<allocation_version::Stamp>, 3> pmv;  // as Param::pmv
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
std::vector<std::unique_ptr<FlatArena>>& flat_arenas() {
  static auto* arenas = new std::vector<std::unique_ptr<FlatArena>>();  // process lifetime
  return *arenas;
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
               arena->members[i].values == tensors[i][0]->numel();
    if (same) return *arena;
  }
  auto arena = std::make_unique<FlatArena>();
  int64_t chunks = 0;
  for (const auto& member : tensors) {
    FlatMember m;
    for (size_t r = 0; r < 3; ++r) {
      m.owners[r] = member[r]->storage().getWeakStorageImpl();
      m.storages[r] = member[r]->storage().unsafeGetStorageImpl();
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
  return *arenas.back();
}
// A member's values: (state offset in uint16 units of lane 0's chunk, lane, value).
template <class F>
void for_each_flat_value(const FlatMember& member, F f) {
#pragma omp parallel for schedule(static)
  for (int64_t w = 0; w < member.values; ++w) f((member.base + w / kChunk) * kInObj, w % kChunk, w);
}
// Before the joined run: G from the gradients (bf16, exact in fp32), P, M, V
// from the host unless S still holds their values, the scalars, flushed.
void flat_prepare(FlatArena& arena, const std::vector<std::array<const at::Tensor*, 4>>& tensors, double lr, double b1,
                  double b2, double wd, double eps, double t, bool adamw) {
  ScopedMappedCpu phase("npu_adam.flat_prepare");
  auto* st = static_cast<uint16_t*>(arena.s->ptr);
  for (size_t i = 0; i < tensors.size(); ++i) {
    auto& member = arena.members[i];
    const auto& [param, grad, m, v] = tensors[i];
    ensure_host_current(*grad);
    const auto* gp = static_cast<const uint16_t*>(cpu_alias(*grad).data_ptr());
    std::array<const uint16_t*, 3> hp{};
    const std::array<const at::Tensor*, 3> pmv{param, m, v};
    for (size_t r = 0; r < 3; ++r) {
      auto* a = allocation_from_tensor(*pmv[r]);
      if (allocation_matches(member.pmv[r], *a)) {
        release_pending_host_write(a);
      } else {
        ensure_host_current(*pmv[r]);
        hp[r] = static_cast<const uint16_t*>(cpu_alias(*pmv[r]).data_ptr());
      }
    }
    for_each_flat_value(member, [&](int64_t base, int64_t j, int64_t w) {
      st[base + 2 * j] = 0;  // G fp32 = the bf16 gradient, exact
      st[base + 2 * j + 1] = gp[w];
      for (size_t r = 0; r < 3; ++r)
        if (hp[r]) st[base + (2 + int64_t(r)) * kChunk + j] = hp[r][w];
    });
  }
  const float prm[8] = {float(-lr / (1 - std::pow(b1, t))), float(1 / std::sqrt(1 - std::pow(b2, t))), float(eps),
                        float(1 - b1), float(b2), float(1 - b2), float(adamw ? 0.0 : wd), float(adamw ? 1 - lr * wd : 1.0)};
  for (int64_t r = 0; r < kRows; ++r) std::memcpy(static_cast<uint16_t*>(arena.p->ptr) + r * kInObj, prm, sizeof prm);
  ScopedMappedCpu sync_in("npu_adam.sync_in");
  TORCH_CHECK(shim_bo_sync_to_device(arena.s->bo) == 0 && shim_bo_sync_to_device(arena.p->bo) == 0,
              "failed to sync the flat adam arena: ", shim_last_error());
}
// After the joined run: each member's P, M, V tensors are pending host
// writes filled from S if read (step_finish's protocol).
void flat_finish(FlatArena& arena, const std::vector<std::array<const at::Tensor*, 4>>& tensors) {
  {
    ScopedMappedCpu sync_out("npu_adam.sync_out");
    TORCH_CHECK(shim_bo_sync_from_device(arena.s->bo) == 0, "failed to sync the flat adam arena: ", shim_last_error());
  }
  for (size_t i = 0; i < tensors.size(); ++i) {
    auto& member = arena.members[i];
    const std::array<const at::Tensor*, 3> pmv{tensors[i][0], tensors[i][2], tensors[i][3]};
    for (size_t r = 0; r < 3; ++r) {
      auto* dst = static_cast<uint16_t*>(cpu_alias(*pmv[r]).data_ptr());
      release_pending_host_write(allocation_from_tensor(*pmv[r]));
      set_pending_host_write(*pmv[r], std::make_shared<DeferredHostJob>([s = arena.s, member, dst, r]() {
        ScopedMappedCpu fill("npu_adam.host_fill");
        const auto* st = static_cast<const uint16_t*>(s->ptr);
        for_each_flat_value(member, [&](int64_t base, int64_t j, int64_t w) { dst[w] = st[base + (2 + int64_t(r)) * kChunk + j]; });
        g_npu_adam_host_fills.fetch_add(1, std::memory_order_relaxed);
      }, deferred_jobs::Known{}));
      member.pmv[r] = allocation_stamp(*allocation_from_tensor(*pmv[r]));
    }
    g_npu_adam_flat_params.fetch_add(1, std::memory_order_relaxed);
  }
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
    TORCH_CHECK(optimizer_tensor_at(read.argument, *stack, base).is_same(gs[i]),
                "optimizer gradient plan does not match its argument");
  }
  for (size_t i = 0; i < invocation.parameters.size(); ++i) {
    const auto& request = invocation.parameters[i];
    const size_t index = request.index;
    TORCH_CHECK(index < ps.size() && (!i || invocation.parameters[i - 1].index < index),
                "optimizer parameter plan does not match its argument list");
    TORCH_CHECK(optimizer_tensor_at(request.inputs.parameter.argument, *stack, base).is_same(ps[index]) &&
                optimizer_tensor_at(request.inputs.first_moment.argument, *stack, base).is_same(ms[index]) &&
                optimizer_tensor_at(request.inputs.second_moment.argument, *stack, base).is_same(vs[index]),
                "optimizer state context does not match its parameter/moment arguments");
  }
  for (const auto& write : invocation.writes) (void)optimizer_tensor_at(write, *stack, base);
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
  std::vector<bool> done(ps.size(), false);
  std::vector<std::pair<Param*, const std::vector<uint32_t>*>> npu(ps.size(), {nullptr, nullptr});
  size_t left = 0;
  const auto& selected = invocation.parameters;
  TORCH_CHECK(selected.empty() || selected.back().index < ps.size(),
              "optimizer parameter plan does not match its argument list");
  for (size_t i = 0; i < ps.size(); ++i) {
    const auto* request = optimizer_execution::parameter_request(selected, i);
    if (request && eligible(ps[i], gs[i], ms[i], vs[i])) {
      const auto& parameter = optimizer_tensor_at(request->inputs.parameter.argument, *stack, base);
      const auto& first = optimizer_tensor_at(request->inputs.first_moment.argument, *stack, base);
      const auto& second = optimizer_tensor_at(request->inputs.second_moment.argument, *stack, base);
      const auto* local = invocation.packing ? invocation.packing->find(request->inputs.parameter) : nullptr;
      const auto boundary = boundary_layout(parameter, request->inputs.parameter.view);
      const auto* demand = boundary ? &*boundary : local;
      auto& q = state_of(parameter, first, second, &request->initial.recipe, demand);
      if (demand) {
        apply_layout_demand(q, *demand);
        g_planned_optimizer_packing_requests.fetch_add(1, std::memory_order_relaxed);
        if (boundary && !local) g_boundary_optimizer_packing_requests.fetch_add(1, std::memory_order_relaxed);
      }
      if (const auto* words = stream(*slot, q)) {
        npu[i] = {&q, words};
        done[i] = true;
        continue;
      }
    }
    ++left;
  }
  // The planned flat parameters: one arena per step count (the scalars are
  // per dispatch; torch keeps a step tensor per parameter).
  struct FlatRun {
    FlatArena* arena;
    std::vector<const std::vector<uint32_t>*> words;  // per window
    std::vector<size_t> indices;
    double t;
  };
  std::vector<FlatRun> flat_runs;
  {
    std::map<double, std::vector<size_t>> by_step;
    for (const auto& request : invocation.flat) {
      const size_t i = request.index;
      TORCH_CHECK(i < ps.size(), "optimizer flat plan does not match its argument list");
      if (done[i] || !flat_eligible(ps[i], gs[i], ms[i], vs[i]) || gradient_in_flight(gs[i])) continue;
      ensure_host_current(ss[i]);
      by_step[cpu_alias(ss[i]).item<double>()].push_back(i);
    }
    for (auto& [t, indices] : by_step) {
      std::vector<std::array<const at::Tensor*, 3>> members;
      for (size_t i : indices) members.push_back({&ps[i], &ms[i], &vs[i]});
      auto& arena = flat_arena(members);
      std::vector<const std::vector<uint32_t>*> words;
      for (const auto& [window, layout] : arena.windows)
        if (const auto* w = stream_words(*slot, layout.key, layout.args)) words.push_back(w);
      if (words.size() == arena.windows.size()) {
        for (size_t i : indices) {
          done[i] = true;
          --left;
        }
        flat_runs.push_back({&arena, std::move(words), std::move(indices), t});
      }
    }
  }
  auto flat_tensors = [&](const FlatRun& run) {
    std::vector<std::array<const at::Tensor*, 4>> tensors;
    for (size_t i : run.indices) tensors.push_back({&ps[i], &gs[i], &ms[i], &vs[i]});
    return tensors;
  };
  // The step plan's weight-update submission: every planned dW (a weight's
  // passes into its G, from this step's conv backward) and then every NPU
  // step, joined into one dispatch on the weight_update program.  A dW
  // something else already started (a reader of its gradient) is awaited;
  // a gradient the step packs from the tensor is read here (the host
  // fallback's too: it would read them after the NPU step, a switch back).
  const auto& bound_batch = bound.dw;
  std::vector<bool> g_in_state(ps.size(), false);
  {
    ScopedMappedCpu grads("npu_adam.gradients");
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto* read = optimizer_execution::gradient_request(invocation.gradients, i);
      TORCH_CHECK(read, "optimizer parameter is missing its gradient read");
      if (auto* q = npu[i].first) g_in_state[i] = prepare_state_gradient(*q, gs[i], *read);
    }
  }
  // Separate ordered groups preserve host-first/state-second stream order.
  // Both own the same output/emission/completion protocol, not Param pointers.
  DwBatch host_dws, state_dws;
  state_dws.items.reserve(ps.size());
  std::vector<std::pair<Param*, const std::vector<uint32_t>*>> runs;
  WeightUpdateOwners run_programs;
  std::exception_ptr failure;
  try {
    for (size_t i = 0; i < ps.size(); ++i) {
      if (!g_in_state[i]) continue;
      auto& q = *npu[i].first;
      // Preparation finished every replaced saved-G read before these claims.
      if (!q.g_read->consumed.exchange(true) && q.g_read->ends_dw_epoch) async_dw_epoch_end();
      if (!claim_state_dw(state_dws, q)) q.g_job->run_or_wait();
      g_npu_adam_g_state.fetch_add(1, std::memory_order_relaxed);
    }
    // Every other pending dW of the step (weights the host steps) joins this
    // submission; their gradients are read after it (no switch back).
    if (auto& dwrt = conv3x3w_dw_runtime_slot()) {
      {
        std::lock_guard<std::mutex> lock(dwrt->mutex);
        dwrt->load_kernel();
      }
      if (dwrt->program == slot->program)
        host_dws = claim_pending_dws(dwrt.get(), nullptr, *bound_batch);
    }
    for (size_t i = 0; i < ps.size(); ++i) {
      if (!npu[i].first) continue;
      ensure_host_current(ss[i]);
      const double t = cpu_alias(ss[i]).item<double>();
      step_prepare(*npu[i].first, ps[i], gs[i], ms[i], vs[i], lr, b1, b2, wd, eps, t, adamw, g_in_state[i]);
      runs.push_back(npu[i]);
      const auto* request = optimizer_execution::parameter_request(selected, i);
      const auto position = size_t(request - selected.data());
      run_programs.push_back(position < invocation.programs.size() ? invocation.programs[position] : nullptr);
    }
    for (const auto& run : flat_runs) flat_prepare(*run.arena, flat_tensors(run), lr, b1, b2, wd, eps, run.t, adamw);
    // One submission on the weight-update program: the host-stepped
    // weights' dW, every planned dW's passes, then each parameter's step
    // (patched to its own S, P, F, D).
    if (slot->program) {
      auto* wu = &weight_update_program(*slot->program);
      chain_exec::StreamList stream;
      std::vector<chain_exec::Targets> targets;
      WeightUpdateOwners owners;
      add_dw_batch(host_dws, wu, stream, targets, owners);
      add_dw_batch(state_dws, wu, stream, targets, owners);
      {
        std::lock_guard<std::mutex> lock(slot->mutex);
        for (size_t r = 0; r < runs.size(); ++r) {
          const auto& [q, words] = runs[r];
          const auto name = program_stream::catalogue().submission_key("adam", q->key);
          if (!run_programs[r]) {
            std::lock_guard<std::mutex> program_lock(wu->mutex);
            if (!wu->words.count(name)) wu->words.emplace(name, *words);
          }
          owners.push_back(run_programs[r]);
          stream.push_back({"adam", name, q->args, {}});
          targets.push_back({{0, {{q->s->bo, 0}}}, {1, {{q->p->bo, 0}}}, {2, {{q->s->bo, 0}}}, {3, {{q->f->bo, 0}}}, {4, {{q->d->bo, 0}}}});
        }
        for (const auto& run : flat_runs) {
          const auto& arena = *run.arena;
          for (size_t w = 0; w < arena.windows.size(); ++w) {
            const auto& [window, layout] = arena.windows[w];
            const auto name = program_stream::catalogue().submission_key("adam", layout.key);
            if (!invocation.flat_program) {
              std::lock_guard<std::mutex> program_lock(wu->mutex);
              if (!wu->words.count(name)) wu->words.emplace(name, *run.words[w]);
            }
            owners.push_back(invocation.flat_program);
            stream.push_back({"adam", name, layout.args, {}});
            // Every window reads the one P (the scalars) and the placeholders.
            const uint64_t off = uint64_t(window.first * kInObj * 2);
            targets.push_back({{0, {{arena.s->bo, off}}}, {1, {{arena.p->bo, 0}}}, {2, {{arena.s->bo, off}}},
                               {3, {{arena.f->bo, 0}}}, {4, {{arena.d->bo, 0}}}});
          }
        }
        const auto completion = !runs.empty() ? runs[0].first->s->bo : !flat_runs.empty() ? flat_runs[0].arena->s->bo
                                                                                          : host_dws.c->bo;
        if (!stream.empty()) submit_weight_update(wu, stream, targets, owners, completion, "npu_adam.run");
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  failure = finish_dw_batch(host_dws, failure);
  failure = finish_dw_batch(state_dws, failure);
  if (failure) std::rethrow_exception(failure);
  for (size_t i = 0; i < ps.size(); ++i)
    if (!npu[i].first) ensure_host_current(gs[i]);
  for (size_t i = 0; i < ps.size(); ++i)
    if (npu[i].first) step_finish(*npu[i].first, ps[i], ms[i], vs[i]);
  for (const auto& run : flat_runs) flat_finish(*run.arena, flat_tensors(run));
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

bool conv3x3w_dw_wants(int64_t batch, int64_t cin, int64_t cout, int64_t h, int64_t w) {
  auto& rt = conv3x3w_dw_runtime_slot();
  return rt && g_npu_mode.load(std::memory_order_relaxed) > 1 &&
      XdnaConv3x3wDwRuntime::ceil_div(cin, 64) <= XdnaConv3x3wDwRuntime::kMaxChunks &&
      XdnaConv3x3wDwRuntime::ceil_div(cout, 64) <= XdnaConv3x3wDwRuntime::kMaxChunks;
}

struct XdnaFullFrameConvStream {
  std::string name;
  std::vector<char> instructions;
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

    const int gid_tmp = shim_kernel_group_id(kernel, 6);
    const int gid_trace = shim_kernel_group_id(kernel, 7);
    stream.a = shim_bo_alloc(
        xdna_device(), kernel, a_elems(cin, h, w_sched) * 2, 2, 0);
    stream.b = shim_bo_alloc(
        xdna_device(), kernel, static_cast<size_t>(k_gemm * n_phys * 2), 2, 0);
    stream.tmp = shim_bo_alloc(xdna_device(), kernel, 1, 2, gid_tmp);
    stream.trace = shim_bo_alloc(xdna_device(), kernel, 4, 2, gid_trace);
    TORCH_CHECK(
        stream.a && stream.b && stream.tmp && stream.trace,
        "failed to allocate full-frame XDNA Conv buffers: ",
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
    stream.instructions = std::move(blob);
  }

  // Unused full-frame programs must not pin the shared instruction heap.
  // Dispatch holds the runtime mutex through preparation and completion.
  void prepare_instructions(XdnaFullFrameConvStream& stream) {
    if (stream.instr) return;
    TORCH_CHECK(!stream.instructions.empty(), "full-frame Conv stream has no instructions");
    std::unique_ptr<ShimBo, decltype(&shim_bo_free)> instruction(
        alloc_instr_bo(kernel, stream.instructions.size()), shim_bo_free);
    TORCH_CHECK(instruction, "failed to allocate full-frame Conv instructions: ", shim_last_error());
    TORCH_CHECK(shim_bo_write(instruction.get(), stream.instructions.data(), stream.instructions.size(), 0) == 0 &&
                    shim_bo_sync_to_device(instruction.get()) == 0,
                "failed to initialize full-frame Conv instructions: ", shim_last_error());
    stream.instr = instruction.release();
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
        forward_streams[0].instr_words) {
      return &forward_streams[0];
    }
    for (auto& stream : dx_streams) {
      if (!stream.instr_words ||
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
    prepare_instructions(stream);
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
    std::optional<at::Tensor> out;
    bool stem_cpu = false;
    if (auto cols = stem_im2col(input, weight, stride, padding, dilation, transposed, groups, stem_cpu)) {
      const std::vector<c10::SymInt> one = {1, 1}, zero = {0, 0};
      out = w3->try_forward(cols->first, cols->second, bias, one, zero, one, false, zero, 1);
    } else if (!stem_cpu) {
      out = w3->try_forward(input, weight, bias, stride, padding, dilation, transposed,
                            output_padding, groups);
    }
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
    if (auto out = npu_forward()) return *out;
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
    ~Reset() { g_conv_tap_class = 0; g_conv_share_input = false; g_conv_shared_input.reset(); }
  } reset;
  const std::vector<c10::SymInt> one = {1, 1};
  const std::vector<c10::SymInt> zero = {0, 0};
  std::array<at::Tensor, 4> wph;
  std::array<std::optional<Conv3x3wPlan>, 4> plans;
  std::array<Conv3x3wStream*, 4> streams{};
  bool ready = true;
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
  at::Tensor x3, dy3;
  if (std::holds_alternative<Center>(selected.transform)) { x3 = input; dy3 = grad_output; }
  else if (std::holds_alternative<Phase00>(selected.transform)) { x3 = phase00(input); dy3 = grad_output; }
  else if (std::holds_alternative<Columns>(selected.transform)) {
    // The publisher chooses whether reusable stem rows exist. Describing both
    // shapes does not run that publisher or make an absent tag mean no work.
    auto sr = stem_rows_of(input, K, s, pd);
    if (sr && conv_direct_input(sr->rows) && conv3x3w_strips(sr->rows.size(3)).s == 1) {
      if (!choices->stem || shape(sr->rows) != choices->stem->input) return std::nullopt;
      selected = *choices->stem;
      x3 = sr->rows;
    } else x3 = im2col_operands(input, weight, stride, padding).first;
    dy3 = grad_output;
  } else if (std::holds_alternative<Phases>(selected.transform)) { x3 = phase_channels(input); dy3 = grad_output; }
  else {
    x3 = phase_channels(grad_output);
    dy3 = input;
  }
  TORCH_CHECK(shape(x3) == selected.input && shape(dy3) == selected.gradient,
              "transformed dW operands do not match their declared geometry");
  const auto& wshape = selected.weight;
  auto w3 = xdna_empty_like_shape({c10::SymInt(wshape[0]), c10::SymInt(wshape[1]), c10::SymInt(wshape[2]), c10::SymInt(wshape[3])},
                                 weight.scalar_type());
  const std::vector<c10::SymInt> one = {1, 1}, zero = {0, 0};
  auto plan = dw_slot->plan(x3, dy3, w3, one, one, one, false, zero, 1);
  if (!plan || !dw_slot->ready(*plan)) return std::nullopt;
  auto gw3 = std::get<1>(convolution_backward_overrideable_xdna(dy3, x3, w3, one, one, one, false, zero, 1,
                                                                 {false, true, false}));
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
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
          const auto ph = src.narrow(1, (2 * a + b) * C, C);
          for (int ty : R4[a])
            for (int tx : R4[b]) dst.select(3, 2 * tx - 1 + b).select(2, 2 * ty - 1 + a).copy_(ph.select(3, tx).select(2, ty));
        }
    }
  }, pending_dw_inputs(gw3));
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
  if (output_mask[0] && npu_mode > 0 && w3_slot) {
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
    w3_dw_job->producer = planned_deferred_producer("dw");
    w3_dw_job->program = planned_dw_program();
    if (w3_dw_job->producer) g_planned_dw_job_origins.fetch_add(1, std::memory_order_relaxed);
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
      into_state->inputs = deferred_jobs::Known{{{into_state->id, w3_dw_job->producer}}};
      into_state->ends_dw_epoch = false;  // its reader (g_read or the engine) ends it
      // A saved gradient can outlive the parameter and its state-map entry.
      // Keep its actual G buffer, not Param or the unrelated F/D/packing state.
      auto read = std::make_shared<DeferredHostJob>([into_state, s = q->s, cin = q->cin, cout = q->cout, gw_ptr]() {
        into_state->run_or_wait();
        adam_engine::unpack_g(*s, cin, cout, gw_ptr);
      }, into_state->inputs);
      set_pending_host_write(gw, read);
      q->g_job = into_state;
      q->g_read = read;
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
      auto host_job = std::make_shared<DeferredHostJob>([job = w3_dw_job, rt]() { run_dw_batch(rt, job.get()); });
      host_job->inputs = deferred_jobs::Known{{{host_job->id, w3_dw_job->producer}}};
      set_pending_host_write(gw, host_job);
      register_pending_dw({host_job, rt, *w3_dw_plan, w3_dw_job, HostDwOutput{gw_ptr}});
      if (async_dw_enabled()) DeferredJobLauncher::instance().add(host_job);
    }
  }
  async_dw_maybe_kick();

  if (cpu_mask[2] && !cpu_mask[0] && !cpu_mask[1] && grad_output.dim() == 4 && !transposed) {
    // Only the bias gradient is left (dX and dW on the NPU): the sum of dY
    // over N, H, W, as convolution_backward computes it, without making the
    // input and weight host-current (unet: each conv before a BatchNorm).
    // TODO: dY's channel sums from the stage that wrote it (a BatchNorm
    // backward's output), no host read of dY.
    ScopedMappedCpu mapped_phase("aten::convolution_backward.bias");
    ensure_host_current(grad_output);
    AdoptHostAllocations adopt;
    gb = adopt_or_copy(at::sum(cpu_alias(grad_output), {0, 2, 3}));
    cpu_mask[2] = false;
  }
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

using PreparedResult = std::variant<at::Tensor, std::shared_ptr<XdnaVirtualValue>>;

struct DeferredNode {
  explicit DeferredNode(c10::OperatorHandle h) : op(std::move(h)) {}
  ~DeferredNode() {
    if (!done) g_lg_dropped.fetch_add(1, std::memory_order_relaxed);
  }
  c10::OperatorHandle op;
  std::vector<c10::IValue> inputs;                    // dropped once the node ran
  // Empty selections are authoritative. No recipe means no registered optimizer entry.
  std::optional<optimizer_execution::Invocation> optimizer;
  std::optional<dw_execution::Recipe> dw_recipe;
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
  // Producer rows wait for this node's original logical-write event.
  std::optional<std::vector<PreparedResult>> prepared_results;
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

std::optional<uint64_t> planned_deferred_producer(const char* engine) {
  if (!g_lazy_running || !g_lazy_running->deferred_engine || *g_lazy_running->deferred_engine != engine)
    return std::nullopt;
  return g_lazy_running->seq;
}

std::shared_ptr<const program_selection::Program> planned_dw_program() {
  return g_lazy_running ? g_lazy_running->dw_program : nullptr;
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

#include "prepared_outputs.inc"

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
    n.prepared_results.reset();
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
      c10::DeviceIndex device = g_current_device;
      ~RestoreSettings() { g_current_device = device; }
    } restore;
    g_current_device = n.device;
    if (n.prepared_results) publish_node_results(n, stack);
    else if (n.optimizer) execute_planned_optimizer(n.op, &stack, *n.optimizer);
    else n.op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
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
    n.prepared_results.reset();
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
struct ChainStage {
  const forward_exec::Handler* handler = nullptr;
  size_t node = 0;          // index into the flush's order
  int src = -1, src2 = -1;  // stages feeding it (-1: a tensor from outside)
  bool im2col = false;      // Conv: a 1x1 conv of its input's im2col (im2col_operands)
  bool tconv = false;       // Conv: a 4x4 stride-2 transposed conv (step_plan::tconv_node)
  int64_t combine = 0;      // Add: its sources' operations (step_plan::Stage::combine)
  bool total = false;       // Mean: an fp32 sum's total (step_plan::Stage::total)
  bool subtract = false;    // Add: a - b (step_plan::Stage::subtract)
  std::string scalar;       // Add: x op constant (step_plan::Stage::scalar)
  int scalar_tensor = 0;    // Add: the tensor's argument (step_plan::Stage::scalar_tensor)
  bool uniform_constant = false;  // Add: the constant is one repeated value (its first element)
  std::optional<value_views::Parts> parts;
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
#include "step_planner.inc"

#include "chain_executor.inc"

// Shared structural plans contain metadata only. Both captured flushes and
// one-node calls retain a snapshot outside this lock. Arenas are separate
// execution resources and are created only by repeated captured flushes.
std::atomic<uint64_t> g_step_plan_cache_hits{0}, g_step_plan_cache_misses{0};
struct StepPlanCache {
  struct Entry {
    std::shared_ptr<const step_plan::Plan> plan;
    std::shared_ptr<ReplayArena> arena;
    uint64_t flushes = 0, last = 0;
    std::shared_ptr<chain_exec::StepSelection> selection = std::make_shared<chain_exec::StepSelection>();
  };
  static constexpr size_t kPlans = 64, kArenas = 4;
  std::mutex mutex;
  std::unordered_map<std::string, Entry> entries;
  uint64_t clock = 0, revision = 0;

  // Call with mutex held. Build failures leave the previous cache intact.
  Entry& get(const step_plan::Graph& graph) {
    auto key = std::to_string(revision) + ":" + step_plan::structure_key(graph);
    auto found = entries.find(key);
    if (found != entries.end()) {
      found->second.last = ++clock;
      g_step_plan_cache_hits.fetch_add(1, std::memory_order_relaxed);
      return found->second;
    }
    auto plan = std::make_shared<const step_plan::Plan>(step_plan::plan_step(graph));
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

// Chooses this structure's programs from its declared kernels, before any graph
// effect. A submission spanning two images runs as one submission per image.
template <class Order>
void select_step_programs(const execution_pipeline::Timeline& timeline, const step_schedule::Declarations& schedule,
                          std::multimap<size_t, std::unique_ptr<chain_exec::ExecBase>>& prepared,
                          chain_exec::StepSelection& selection, Order& order) {
  step_schedule::Positions positions;
  const auto kernels = step_schedule::compose(timeline, schedule, &positions);
  std::vector<program_partition::Requirement> requirements;
  for (const auto& kernel : kernels) requirements.push_back(kernel.needs);
  const auto same = [](const program_partition::Requirement& a, const program_partition::Requirement& b) {
    return a.profile == b.profile && a.capabilities == b.capabilities;
  };
  if (requirements.empty()) return;
  if (!std::equal(requirements.begin(), requirements.end(), selection.requirements.begin(), selection.requirements.end(), same)) {
    // Decided once per structure. A failed compiler job is missing coverage, not a
    // resource split, so this structure keeps its fixed programs for this process.
    selection.requirements = requirements;
    selection.programs.clear();
    const auto service = program_compiler_service();
    if (!service) return;
    try {
      const auto plan = service->prepare_images(requirements, program_stream::catalogue());
      const auto* ready = std::get_if<program_partition::Ready>(&plan.choice.result);
      TORCH_CHECK(ready, "no verified program set covers this step");
      std::map<size_t, std::shared_ptr<const chain_exec::SelectedProgram>> chosen;
      for (const size_t index : ready->programs) {
        auto& program = chosen[index];
        if (!program) {
          const auto& canonical = plan.choice.candidates.at(index).identity;
          const auto& image = plan.cached.at(canonical);
          const auto& built = std::get<program_outcome::Image>(image.outcome.result);
          program = std::make_shared<const chain_exec::SelectedProgram>(chain_exec::SelectedProgram{canonical, image,
              program_kernel::Identity::compiled((image.directory / "program.xclbin").string(), image.outcome.source_identity,
                                                 image.outcome.request_identity, built.static_identity)});
        }
        selection.programs.push_back(program);
      }
    } catch (const std::exception& error) {
      selection.programs.clear();
      chain_exec::g_failed_program_choices.fetch_add(1, std::memory_order_relaxed);
      std::fprintf(stderr, "torch-xdna2: whole-step program choice failed; using fixed programs. %s\n", error.what());
    }
  }
  if (selection.programs.empty()) return;
  size_t next = 0;
  for (auto& [start, execution] : prepared) {
    if (!execution) continue;
    const size_t first = positions.submissions.at(next++);
    const size_t count = execution->declared_kernels().size();
    if (!count) continue;
    execution->selected_kernels.assign(selection.programs.begin() + first, selection.programs.begin() + first + count);
    const auto& program = selection.programs.at(first);
    if (!std::all_of(execution->selected_kernels.begin(), execution->selected_kernels.end(),
                     [&](const auto& other) { return other == program; }))
      chain_exec::g_split_submissions.fetch_add(1, std::memory_order_relaxed);
  }
  for (const auto& [node, position] : positions.producers)
    if (!schedule.producers.at(node).empty()) order[node]->dw_program = selection.programs.at(position);
  for (const auto& [node, position] : positions.optimizers) {
    auto& optimizer = order[node]->optimizer;
    const size_t count = schedule.optimizers.at(node).size();
    // deferred_schedule order: one kernel per packed parameter, then one for the flat arena.
    TORCH_CHECK(optimizer && optimizer->parameters.size() + !optimizer->flat.empty() == count,
                "optimizer schedule does not match its plan");
    const size_t packed = optimizer->parameters.size();
    optimizer->programs.assign(selection.programs.begin() + position, selection.programs.begin() + position + packed);
    if (!optimizer->flat.empty()) optimizer->flat_program = selection.programs.at(position + packed);
  }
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
  for (const auto& node : order) {
    node->optimizer.reset();
    node->dw_recipe.reset();
    node->deferred_engine.reset();
    node->dw_program.reset();
  }
  g_lg_flushes.fetch_add(1, std::memory_order_relaxed);
  // The step plan's submissions, each run at its start node (its first
  // stage's, or a FromDx2 stage's conv backward before it; the planner put
  // everything it reads before that); their conv and add nodes are then done.
  std::multimap<size_t, ForwardChain> chains;
  std::multimap<size_t, BackwardChain> bchains;
  auto& cache = step_plan_cache();
  auto* replays = &cache.entries;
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
  step_schedule::Declarations schedule;
  std::shared_ptr<chain_exec::StepSelection> selection;
  auto packing = std::make_shared<parameter_layout::Demands>();
  std::map<std::string, std::vector<std::pair<size_t,uint64_t>>> batch_scope;
  if (chain_dry_run().on || chain_exec_enabled()) {
    ScopedMappedCpu plan_phase("npu_chain.plan");
    std::lock_guard<std::mutex> replays_lock(cache.mutex);
    has_plan = chain_exec_enabled();
    const auto g = step_plan::graph_of(order);
    auto& entry = cache.get(g);
    // Only a flush with submissions needs an arena (the small flushes of host
    // reads would push the step's out).
    const bool runs = std::any_of(entry.plan->subs.begin(), entry.plan->subs.end(),
                                  [](const step_plan::Submission& sub) { return !sub.stages.empty(); });
    if (chain_exec_enabled() && runs && ++entry.flushes >= 2) {
      if (!entry.arena) {
        size_t n = 0;
        auto lru = replays->end();
        for (auto j = replays->begin(); j != replays->end(); ++j) {
          if (!j->second.arena) continue;
          ++n;
          if (j->second.arena->active.load() > 0) continue;  // an outer flush runs on it
          if (lru == replays->end() || j->second.last < lru->second.last) lru = j;
        }
        if (n >= StepPlanCache::kArenas && lru != replays->end()) lru->second.arena.reset();
        entry.arena = std::make_shared<ReplayArena>();
      }
      arena = entry.arena;
    }
    const auto& plan = *entry.plan;
    if (has_plan) {
      timeline = plan.timeline;
      provenance = plan.dataflow;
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
      schedule = step_plan::deferred_schedule(plan);
      selection = entry.selection;
    }
    for (const auto& sub : plan.subs) {
      if (sub.stages.empty()) continue;
      if (chain_dry_run().on) chain_dry_run().found.push_back(step_plan::describe_submission(g, plan, sub));
      if (lazy_debug()) {
        std::fprintf(stderr, "lazy plan: %s %s\n", sub.program.c_str(), step_plan::describe_submission(g, plan, sub).c_str());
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
  if (has_plan && !in_chain) {
    // No graph node, pending writer, input pack or hardware context load may
    // run while constructing forward/backward geometry/output declarations.
    for (auto& [start, chain] : chains)
      prepared.emplace(start, prepare_forward_chain(std::move(chain), order, provenance));
    for (auto& [start, chain] : bchains)
      prepared.emplace(start, prepare_backward_chain(std::move(chain), order, lazy, provenance));
    // Declarations have no device owners. Build the global table only after
    // every local producer layout exists, before planning row handoffs.
    ScopedMappedCpu values_phase("npu_chain.value_metadata");
    row_declarations::Table values;
    for (const auto& [start, execution] : prepared)
      if (execution) {
        execution->packing = packing;
        execution->declare_values(values);
      }
    for (const auto& [start, execution] : prepared)
      if (execution) execution->plan_row_handoffs(values);
    for (const auto& [start, execution] : prepared)
      if (execution) schedule.submissions.emplace(start, execution->declared_kernels());
    if (timeline) {
      {
        auto& log = chain_exec::submission_log();
        std::lock_guard<std::mutex> lock(log.mutex);
        if (log.lowered_on) log.schedules.push_back(step_schedule::compose(*timeline, schedule));
      }
      if (chain_exec::g_program_selection.load(std::memory_order_relaxed)) select_step_programs(*timeline, schedule, prepared, *selection, order);
    }
    size_t consumer = 0;
    for (const auto& [start, execution] : prepared) {
      if (execution) execution->connect_saved_sources(saved_sources, consumer, start);
      ++consumer;
    }
  }
  // Batch starts belong to the pure plan. Deferred jobs only execute them.
  struct PlanStart {
    bool was = g_dw_start_by_plan;
    explicit PlanStart(bool on) { g_dw_start_by_plan = on; }
    ~PlanStart() { g_dw_start_by_plan = was; }
  } plan_start(has_plan);
  auto execute_planned_node = [&](size_t i) {
    if (auto it = lazy.find(i); it != lazy.end() && !order[i]->done) {
      run_lazy_result(*order[i], it->second);
    } else {
      execute_node(*order[i]);
    }
    if (saved_sources.wanted({i, 0})) {
      if (auto value = chain_exec::capture_saved_source(*order[i])) saved_sources.publish({i, 0}, std::move(*value));
    }
  };
  if (!timeline) {
    for (size_t i = 0; i < order.size(); ++i) execute_planned_node(i);
    return;
  }
  for (const auto& event : *timeline) {
    if (const auto* prepared_event = std::get_if<execution_pipeline::Prepared>(&event)) {
      const size_t i = prepared_event->node;
      if (chain_exec_enabled() && !in_chain) {
        in_chain = true;
        struct Reset {
          ~Reset() { in_chain = false; }
        } reset;
        // As a node's execution: a host read of a chain input then runs only
        // its producer if pending (the planner put those before the chain),
        // never writers recorded later (the optimizer's update of a weight).
        LazyInside inside;
        execution_pipeline::run_submissions_at(prepared, i, chain_exec::run_prepared);
      } else {
        execution_pipeline::run_submissions_at(prepared, i, [](auto& execution) { execution.reset(); });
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
  if (!step_plan::catalogue().find(name)) return std::nullopt;
  // A written argument sharing storage with another one (out= overlapping an
  // input): the eager run makes the op's own overlap checks (torch raises).
  // A wrapped number (a Python scalar as a tensor): the meta copy loses the
  // flag, so its type promotion differs (x + 1e-6 gave double): learn.
  const size_t n_args = stack.size() - base;
  for (size_t i = 0; i < n_args; ++i)
    if (stack[base + i].isTensor() && stack[base + i].toTensor().defined() &&
        stack[base + i].toTensor().unsafeGetTensorImpl()->is_wrapped_number())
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
  if (name == "aten::convolution_overrideable.") {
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

#include "flat_parts.inc"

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
    bool substituted = false;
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
    }
    if (substituted) {
      // Run on the parts (this kernel again: it records or runs them eagerly).
      op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
      if constexpr (std::is_reference_v<Ret>) {
        return lazy_alias_return<Ret>(lazy_op_info(op).ret_alias.at(0), args...);
      } else {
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
  m.impl("abs", TORCH_FN(abs_xdna));
  m.impl("sub.out", XDNA_LAZY_FN("sub.out", sub_out_xdna));
  m.impl("mse_loss", XDNA_LAZY_FN("mse_loss", mse_loss_xdna));
  m.impl("smooth_l1_loss", XDNA_LAZY_FN("smooth_l1_loss", smooth_l1_loss_xdna));
  m.impl("addmm.out", XDNA_LAZY_FN("addmm.out", addmm_out_xdna));
  m.impl("bmm.out", XDNA_LAZY_FN("bmm.out", bmm_out_xdna));
  m.impl("cat", XDNA_LAZY_FN("cat", cat_xdna));
  m.impl("cat.out", XDNA_LAZY_FN("cat.out", cat_out_xdna));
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
      lazy_learn(*lazy, returns, op.schema().name());
    }
  } learn{lazy, op, stack};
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
  {
    auto& cache = step_plan_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    plan = cache.get({std::move(node)}).plan;
  }
  if (plan->optimizer_steps.empty()) return false;
  TORCH_CHECK(plan->optimizer_steps.size() == 1 && plan->optimizer_steps[0].node == 0 && plan->timeline &&
              plan->timeline->size() == 1, "single-op optimizer has an invalid node schedule");
  const auto* event = std::get_if<execution_pipeline::Node>(&plan->timeline->front());
  TORCH_CHECK(event && event->node == 0, "single-op optimizer has an invalid execution event");
  const auto invocation = step_plan::bind_optimizer(plan->optimizer_steps[0], plan->deferred_producers,
      [](size_t) -> uint64_t { throw std::logic_error("single-op input has a graph-local writer"); },
      nullptr, optimizer_execution::Origin::SingleOp);
  execute_planned_optimizer(op, stack, invocation);
  return true;
}

void xdna_cpu_fallback_run(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  if (execute_single_optimizer(op, stack)) return;
  sync_host_threads();
  run_profiled_cpu_fallback(op, stack);
}

namespace {

void run_profiled_cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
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
  m.def(
      "configure_conv3x3w",
      [](const std::string& dir,
         const std::string& build_cmd,
         bool sync_build,
         const std::map<std::string, int64_t>& scratch_binding) {
        auto runtime = std::make_unique<XdnaConv3x3wRuntime>();
        runtime->builder.dir = dir;
        runtime->builder.cmd = build_cmd;
        runtime->builder.xclbin = "conv3x3w.xclbin";
        runtime->builder.sync = sync_build;
        runtime->scratch_binding = StreamScratchBinding::parse(scratch_binding);
        conv3x3w_runtime_slot() = std::move(runtime);
        static const bool evictor = [] {
          instr_evictors().push_back([] {
            auto& rt = conv3x3w_runtime_slot();
            return rt && rt->evict_instr();
          });
          return true;
        }();
        (void)evictor;
      },
      py::arg("dir"), py::arg("build_cmd"), py::arg("sync_build") = false,
      py::arg("scratch_binding") = std::map<std::string, int64_t>{});
  m.def(
      "configure_adam",
      [](const std::string& dir, const std::string& build_cmd, bool sync_build,
         const std::string& program, const std::string& prefix) {
        auto runtime = std::make_unique<XdnaAdamRuntime>();
        runtime->builder.dir = dir;
        runtime->builder.cmd = build_cmd;
        runtime->builder.xclbin = program.empty() ? "adam.xclbin" : program;
        runtime->builder.prefix = prefix;
        runtime->builder.sync = sync_build;
        adam_runtime_slot() = std::move(runtime);
      },
      py::arg("dir"), py::arg("build_cmd"), py::arg("sync_build") = false, py::arg("program") = "",
      py::arg("prefix") = "");
  m.def(
      "configure_conv3x3w_dw",
      [](const std::string& dir,
         const std::string& build_cmd,
         bool sync_build,
         const std::string& program,
         const std::string& prefix) {
        auto runtime = std::make_unique<XdnaConv3x3wDwRuntime>();
        runtime->builder.dir = dir;
        runtime->builder.cmd = build_cmd;
        runtime->builder.xclbin = program.empty() ? "conv3x3w_dw.xclbin" : program;
        runtime->builder.prefix = prefix;
        runtime->builder.sync = sync_build;
        conv3x3w_dw_runtime_slot() = std::move(runtime);
      },
      py::arg("dir"), py::arg("build_cmd"), py::arg("sync_build") = false, py::arg("program") = "",
      py::arg("prefix") = "");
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
  m.def("set_program_selection", [](bool on) { chain_exec::g_program_selection.store(on); });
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
        stream["arguments"] = entry.arguments;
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
  m.def("conv3x3w_npu_runs", []() { return g_conv3x3w_npu_runs.load(); });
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
    out["lazy_graph_merge_plans_used"] = pybind11::int_(g_merge_plans_used.load());
    out["lazy_graph_saved_source_bindings"] = pybind11::int_(g_saved_source_bindings.load());
    out["lazy_graph_chain_replays"] = pybind11::int_(g_chain_replays.load());
    out["npu_adam_params"] = pybind11::int_(g_npu_adam_params.load());
    out["npu_adam_g_state"] = pybind11::int_(g_npu_adam_g_state.load());
    out["npu_adam_f_reads"] = pybind11::int_(g_npu_adam_f_reads.load());
    out["npu_adam_d_reads"] = pybind11::int_(g_npu_adam_d_reads.load());
    out["npu_adam_host_fills"] = pybind11::int_(g_npu_adam_host_fills.load());
    out["npu_adam_flat_params"] = pybind11::int_(adam_engine::g_npu_adam_flat_params.load());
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
    for (const auto& e : d["lowerings"]) {
      step_plan::Lowering l;
      l.name = e["name"].cast<std::string>();
      l.check = e["check"].cast<std::string>();
      l.executor = e["executor"].cast<std::string>();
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
      TORCH_CHECK(step_plan::kChecks.count(l.check), "XDNA planner catalogue: ", l.name, ": unknown check ", l.check);
      // The executors are native code: a catalogue names only these.
      TORCH_CHECK((l.executor == "fwd" || l.executor == "bwd" || l.executor == "weight_update") &&
                      c.profile_of.count(l.executor),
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
  m.def("set_program_resources", [](const std::map<std::string, std::map<std::string, int64_t>>& programs) {
    std::map<std::string, step_plan::ProgramResources> resources;
    for (const auto& [name, v] : programs)
      resources[name] = {v.at("code"), v.at("data"), v.at("stack"), v.at("stack_reserved")};
    auto& cache = step_plan_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    step_plan::program_resources() = std::move(resources);
    cache.invalidate();
  }, "Per conv-family program its worst core's code, data, stack and reserved stack bytes (build resource reports), for the step planner");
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
