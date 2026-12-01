#include "canonical_raster.h"
#include "layout_raster_replay.h"
// Part of torch_xdna_device.cpp (included there, one translation unit):
// the chain executors: a plan's submissions as joined NPU runs (shared
// Split out along the plan's structure (S12); it relies on everything the
// main file defines before the #include.

// submit / replay service, the forward and backward stage executors).

// --- Plan step 4 (c): the plan's submissions as ONE NPU run each ----------
// Each stage's stream gets every DDR_PATCH moved to argument 0 with an
// offset into the stage's own buffers (any-BO patching; a multi-source
// argument addresses one buffer per 256 MB region), and the streams are
// joined into one (header op counts and sizes summed), as
// tests/run_conv3x3w_res_chain_hw.py does.  It runs on the xclbin of the
// fragments its stages need (conv3x3w.py
// program_keeps).
// Chain nodes get their results in the representation the per-op path
// gives them (NPU rows, lazy segments, channel sums), so host readers and
// the per-op ops around a chain keep working.
#include "chain_packet_cache.h"
#include "float_device_layout.h"
#include "bn_gradient_plan.h"

std::atomic<uint64_t> g_chain_runs{0}, g_chain_stages{0}, g_chain_bwd_runs{0}, g_boundary_source_snapshots{0}, g_merge_plans_used{0}, g_saved_source_bindings{0};
std::atomic<uint64_t> g_chain_replays{0};  // submissions run from their cached stream (ReplayArena)
std::atomic<uint64_t> g_parameter_bias_streams{0};
bool& chain_exec_enabled() {
  static bool on = true;  // lazy_chain_exec (tests compare the graph bit for bit with it off)
  return on;
}

namespace chain_exec {
using R = XdnaConv3x3wRuntime;
constexpr size_t kObj = static_cast<size_t>(R::kKStep * R::kN / 8 * 9);  // one B object
constexpr int64_t kSumGroupRows = 4096;  // a sum stream's group (RTP_PSTEP)
constexpr uint64_t kRegion = uint64_t(1) << 28;  // conv3x3w.SRC_REGION elements * 2
// Stats / epilogue sum partials (32 cores x 64 rows) plus one core region
// the coef stage's gather reads past them.
constexpr size_t kSumBytes = static_cast<size_t>(R::kGroupOutRows + 64) * R::kN * 2;
constexpr size_t kScratchBytes = 4 * 64 * 128 * 2 * 2;

using StreamList = program_stream::StreamList;

// One stream of the window design (conv3x3w.py): its build arguments as
// data.  key() is conv3x3w.stream_key's name for them, which prebuild.py
// parses back; args() the matching command line.  Every chain stage names its
// streams through this, so a stage's stream follows from its fields alone.
using WindowStream = window_stream::Descriptor;

// A multi-source stream addresses source j at region j (conv3x3w.py
// SRC_REGION, 256 MiB): a larger source would overlap the next one's region
// and the patches would read the wrong tensor.  Lowering refuses it; the chain
// runs on the host.  TODO(coverage): a larger SRC_REGION (design change, full
// rebuild) lifts this for full-frame cats (B4 584x564, 128-channel sources).
struct SourceRegionOverflow : std::runtime_error {
  using std::runtime_error::runtime_error;
};
void add_stream(StreamList& list, const WindowStream& s) {
  if (s.srcs.size() > 1) {
    // Rows a source spans: its groups (a sum's iterations step two groups'
    // rows) and one window's tail past them.
    const int64_t rows = s.groups * R::kGroupOutRows * (s.add ? 2 : 1) + 2 * s.wp + 3;
    for (const auto& [chunks, rs] : s.srcs)
      if (uint64_t(rows * rs * 2) > kRegion) throw SourceRegionOverflow("a stream source exceeds its 256 MiB region (" + s.key() + ")");
  }
  list.push_back({"conv3x3w", s.key(), s.args(),
                  s.selectors()});
}

// DDR_PATCH (12 words): opcode 0x81, size 48, argument at +8, 64-bit byte
// offset at +10.  Patches of the arguments in t move to argument 0 (base):
// old offset o in region j -> t[arg][j] + o - j * kRegion.  An argument with
// one target is one contiguous buffer: a tensor over 256 MiB (B4 584x564 x
// 256 channels, the deleted full-frame shapes) reaches past region 0, and its
// region j is that buffer's next 256 MiB.  Several targets are a stream's
// sources (region j = source j): each must fit its region, which the
// executor checks before lowering (TODO(coverage): a larger SRC_REGION in
// conv3x3w.py lifts that limit; a design change, so a full rebuild).
std::optional<uint64_t> patch_address(const Targets& t, uint32_t argument, uint64_t encoded_offset) {
  if (const auto physical=instruction_binding::wide_physical_patch(argument,encoded_offset)) {
    argument=physical->first;
    encoded_offset=physical->second;
  }
  const bool logical = argument >= instruction_binding::kPhysicalPorts;
  TORCH_CHECK(argument < instruction_binding::kWindowLogicalPortEnd,
              "XDNA chain: address patch uses an unknown logical port");
  const auto it = t.find(argument);
  // An unpatched address would leave the transfer on the dispatch's
  // scratch base: the stream would run and silently miss its data.
  TORCH_CHECK(it != t.end(), "XDNA chain: address patch on unbound ", logical ? "logical" : "physical",
              " BO port ", argument);
  TORCH_CHECK(!logical || encoded_offset <= std::numeric_limits<uint32_t>::max(),
              "XDNA chain: logical address patch offset exceeds I32");
  size_t region = size_t(encoded_offset / kRegion);
  const bool linear = !logical && it->second.size() == 1;
  const uint64_t offset = linear ? encoded_offset : encoded_offset % kRegion;
  if (linear) region = 0;
  TORCH_CHECK(region < it->second.size(), "XDNA chain: address patch outside the stage's buffers");
  const auto& target = it->second[region];
  TORCH_CHECK(target.bo, "XDNA chain: address patch has no declared BO");
  return shim_bo_address(target.bo) +
      instruction_binding::checked_bo_offset(target.off, offset, shim_bo_size(target.bo), logical);
}
void patch_targets(std::vector<uint32_t>& w, const Targets& t, ShimBo* base) {
  instruction_binding::relocate_offsets(w, shim_bo_address(base),
      [&](uint32_t argument, uint64_t offset) { return patch_address(t, argument, offset); });
}
// Bank every block's views of a replayed port through logical regions:
// logical (port, block, view) holds that block's views. Ports identical
// for every block repeat block 0's views; the design's template addresses
// every replayed wave through these regions, so each wave moves identical
// bytes to identical addresses as the per-block stream it replaces.
inline void bank_replay_port(Targets& t, uint32_t port, const std::vector<std::vector<Target>>& per_block) {
  TORCH_CHECK(!per_block.empty(), "a replayed port has no bound blocks");
  for (size_t b = 0; b < per_block.size(); ++b) {
    TORCH_CHECK(!per_block[b].empty() && per_block[b].size() == per_block[0].size(),
                "a replayed port's blocks have uneven views");
    for (size_t j = 0; j < per_block[b].size(); ++j) {
      const auto patch = instruction_binding::window_block_patch(port, uint32_t(b), uint32_t(j), 0);
      t[patch.port].push_back(per_block[b][j]);
    }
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

std::atomic<uint64_t> g_selected_submissions{0}, g_split_submissions{0}, g_failed_program_choices{0};
std::atomic<uint64_t> g_streamed_instruction_submissions{0};
using SelectedProgram = program_selection::Program;
// A structure's choice, reused while its declared kernels stay the same.
struct StepSelection {
  std::vector<program_partition::Requirement> requirements;
  std::vector<size_t> requirement_lengths;
  size_t requirements_fingerprint = 0;
  std::vector<std::shared_ptr<const SelectedProgram>> programs;  // per requirement
};

// Address-free fingerprints of the submissions (record_submissions): the
// executor refactor (plan B3) must give every submission the same program,
// streams and buffer bindings.  A buffer is its first-use ordinal and size.
struct LoweredSubmission {
  std::string program, phase;
  StreamList streams;
};
struct SubmissionLog {
  std::mutex mutex;
  bool on = false, lowered_on = false, count_on = false;
  std::map<std::string, size_t> stream_counts;
  std::vector<std::string> entries;
  std::vector<LoweredSubmission> lowered;
  std::vector<step_schedule::Kernels> schedules;
};
SubmissionLog& submission_log() {
  static auto* log = new SubmissionLog();
  return *log;
}
void log_submission(const ChainProgram& prog, std::span<const program_stream::Stream> stream, const std::vector<Targets>& targets,
                    ShimBo* base, const char* phase) {
  auto& log = submission_log();
  std::lock_guard<std::mutex> lock(log.mutex);
  // A selected image's name holds its cache path (it moves with every design
  // identity); which image runs is the partition's and coordination's check.
  const std::string name = prog.name.rfind("selected:", 0) == 0 ? "selected" : prog.name;
  if (log.lowered_on) log.lowered.push_back({name, phase, StreamList(stream.begin(), stream.end())});
  if (log.count_on) for (const auto& entry : stream) ++log.stream_counts[entry.family];
  if (!log.on) return;
  std::map<ShimBo*, size_t> ids;
  auto id = [&](ShimBo* bo) {
    auto [it, fresh] = ids.emplace(bo, ids.size());
    return "b" + std::to_string(it->second) + ":" + std::to_string(shim_bo_size(bo));
  };
  std::string s = std::string(phase) + " " + name + " base=" + id(base);
  for (size_t k = 0; k < stream.size(); ++k) {
    s += "\n  " + (stream[k].key.empty() ? std::string("-") : stream[k].key);
    for (const auto& [arg, ts] : targets[k]) {
      s += " a" + std::to_string(arg) + "=";
      for (const auto& t : ts) s += id(t.bo) + "+" + std::to_string(t.off) + ",";
    }
  }
  log.entries.push_back(std::move(s));
}

// Patches and joins the stages' streams (stream[k], targets[k]; empty key:
// no stream) and runs them as one submission.  Its uploaded stream stays
// (replayed while keys and targets repeat) until instruction-memory pressure
// evicts it (alloc_instr_bo).
void submit(ChainProgram& prog, std::span<const program_stream::Stream> stream, std::vector<Targets>& targets, ShimBo* base,
            const char* phase) {
  const char* cost_label = execution_pipeline::cost_label ? execution_pipeline::cost_label : phase;
  execution_pipeline::cost_submission(cost_label,
      std::count_if(stream.begin(), stream.end(), [](const auto& s) { return !s.key.empty(); }),
      !execution_pipeline::cost_label);
  std::lock_guard<std::mutex> program_lock(prog.mutex);
  TORCH_CHECK(prog.program, "XDNA submission has no program identity");
  struct Submitting {
    ChainProgram* was = g_submitting;
    explicit Submitting(ChainProgram* p) { g_submitting = p; }
    ~Submitting() { g_submitting = was; }
  } submitting(&prog);
  ScopedNativeSpan acquire_context("program.acquire_context");
  const auto context = program_contexts().acquire(*prog.program);
  acquire_context.finish();
  auto* kernel = context.get();
  if (prog.scratch_binding) {
    const auto& binding = *prog.scratch_binding;
    if (!prog.scratch) prog.scratch = acquire_npu_out_fresh(binding.bytes);
    const size_t region = binding.region_bytes / kRegion;
    for (auto& target : targets) {
      auto& buffers = target[binding.argument];
      if (buffers.empty()) buffers.push_back({prog.scratch->bo, 0});  // unused numerical argument
      TORCH_CHECK(region <= buffers.size(), "XDNA stream scratch: binding skips an input region");
      if (region == buffers.size()) buffers.push_back({prog.scratch->bo, 0});
      else TORCH_CHECK(buffers[region].bo == prog.scratch->bo && buffers[region].off == 0,
                       "XDNA stream scratch: reserved region already has a tensor binding");
    }
  }
  log_submission(prog, stream, targets, base, phase);
  constexpr size_t max_piece_words = kMaxDispatchInstrBytes / sizeof(uint32_t);
  ScopedNativeSpan load_templates("instruction.template_lookup");
  std::unordered_map<std::string_view, instruction_cache::Templates::Lease> templates;
  struct Range { size_t first, end, words; };
  std::vector<Range> ranges;
  std::vector<size_t> words;
  std::vector<std::vector<uint64_t>> signatures;
  // Visit already-lowered entries; the byte limit below splits submissions,
  // but does not bound how many entries an individual lowerer may create.
  for (size_t k = 0; k < stream.size(); ++k) {
    const auto& entry = stream[k];
    if (entry.key.empty()) continue;
    const auto [found, first] = templates.try_emplace(entry.key);
    if (first) found->second = load_instruction_template(instruction_asset(prog, entry));
    const auto& code = *found->second;
    if (ranges.empty() || ranges.back().words + code.size() > max_piece_words) {
      ranges.push_back({k, k+1, code.size()});
      signatures.push_back({shim_bo_address(base)});
    } else {
      ranges.back().end = k+1;
      ranges.back().words += code.size()-4;
    }
    auto& sig = signatures.back();
    sig.push_back(code.generation);
    sig.push_back(targets[k].size());
    for (const auto& [argument, buffers] : targets[k]) {
      sig.push_back(argument);
      sig.push_back(buffers.size());
      for (const auto& t : buffers) {
        sig.push_back(shim_bo_address(t.bo));
        sig.push_back(shim_bo_size(t.bo));
        sig.push_back(t.off);
      }
    }
  }
  for (const auto& range : ranges) words.push_back(range.words);
  std::shared_ptr<ReplayArena::Instr> cached;
  if (g_replay) {
    std::lock_guard<std::mutex> records(g_replay->instr_mutex);
    const size_t i = g_replay->next_instr++;
    if (i >= g_replay->instr.size()) g_replay->instr.resize(i + 1);
    if (!g_replay->instr[i])
      g_replay->instr[i] = std::make_shared<ReplayArena::Instr>(&replay_instruction_budget());
    cached = g_replay->instr[i];
  }
  instruction_cache::Record standalone;
  auto& record = cached ? *cached : standalone;
  std::lock_guard<std::mutex> cached_lock(record.mutex);
  struct UsingInstr {
    ReplayArena::Instr* was = g_replay_instr;
    ~UsingInstr() { g_replay_instr = was; }
  } using_instr;
  g_replay_instr = &record;
  record.last = ++g_replay_instr_clock;
  if (lazy_debug() && cached && record.image && *record.image == *prog.program)
    for (size_t i = 0; i < ranges.size() && i < record.bindings.size(); ++i) {
      const auto& was = record.bindings[i];
      const auto& now = signatures[i];
      if (was.empty() || was == now) continue;
      // Decode the first differing field: [base], then per entry generation,
      // argument count, per argument (argument, buffers, (address, size, offset)*).
      size_t at = 0, n = std::min(was.size(), now.size());
      while (at < n && was[at] == now[at]) ++at;
      std::string where = at == 0 ? "base" : "?";
      size_t p = 1;
      for (size_t k = ranges[i].first; k < ranges[i].end && where == "?"; ++k) {
        if (at < p + 2) { where = c10::str("entry ", stream[k].key, at == p ? " generation" : " arguments"); break; }
        p += 2;
        for (const auto& [argument, buffers] : targets[k]) {
          if (at < p + 2) { where = c10::str("entry ", stream[k].key, " argument ", argument, " header"); break; }
          p += 2;
          if (at < p + 3 * buffers.size()) {
            const char* field[] = {"address", "size", "offset"};
            where = c10::str("entry ", stream[k].key, " argument ", argument, " buffer ", (at - p) / 3,
                             " ", field[(at - p) % 3]);
            break;
          }
          p += 3 * buffers.size();
        }
      }
      std::fprintf(stderr, "lazy replay binding mismatch %s piece %zu at %zu (%s): %llx -> %llx\n",
                   prog.name.c_str(), i, at, where.c_str(),
                   (unsigned long long)(at < was.size() ? was[at] : 0),
                   (unsigned long long)(at < now.size() ? now[at] : 0));
    }
  load_templates.finish();
  auto validate = [&](size_t i) {
    ScopedNativeSpan span("instruction.validate_bindings");
    const auto& r = ranges[i];
    for (size_t k = r.first; k < r.end; ++k) {
      if (stream[k].key.empty()) continue;
      instruction_binding::visit_patches(*templates.at(stream[k].key), [&](size_t, uint32_t arg, uint64_t off) {
        (void)patch_address(targets[k], arg, off);
      });
    }
  };
  auto build = [&](size_t i) {
    ScopedMappedCpu prep_phase("npu_chain.join_upload");
    const auto& r = ranges[i];
    std::vector<uint32_t> chunk, w;
    chunk.reserve(r.words);
    for (size_t k = r.first; k < r.end; ++k) {
      if (stream[k].key.empty()) continue;
      const auto& t = *templates.at(stream[k].key);
      w.assign(t.begin(), t.end());
      patch_targets(w, targets[k], base);
      join(chunk, w);
    }
    return chunk;
  };
  auto upload = [&](ShimBo* buffer,const std::vector<uint32_t>& chunk) {
    ScopedMappedCpu prep_phase("npu_chain.join_upload");
    TORCH_CHECK(shim_bo_write(buffer,chunk.data(),chunk.size()*4,0)==0 && shim_bo_sync_to_device(buffer)==0,
                "failed to upload the ",prog.name," stream: ",shim_last_error());
    execution_pipeline::cost_upload(cost_label, chunk.size()*sizeof(uint32_t));
  };
  // Admission cannot evict other records. Only the scratch required for
  // progress can reclaim completed resident pieces under driver pressure.
  auto allocate = [&](size_t bytes) { return alloc_instr_bo(kernel, bytes); };
  auto try_allocate = [&](size_t bytes) {
    return shim_bo_alloc(xdna_device(), kernel, bytes, 1, shim_kernel_group_id(kernel, 1));
  };
  ShimBo* data[5] = {base, base, base, base, base};
  size_t dispatched = 0;
  auto execute_and_wait = [&](const InstrPiece& pc) {
    ScopedMappedCpu run_phase(phase);
    struct Observation { ShimBo* bo; const void* ptr; size_t bytes; uint64_t before; };
    std::vector<Observation> observed;
    uint64_t trace_id = 0;
    std::vector<amdxdna_drm_query_hwctx> trace_contexts;
    if (determinism_fixture::payload()) {
      static std::atomic<uint64_t> next_id{0};
      trace_id = ++next_id;
      const auto& range = ranges.at(dispatched);
      std::string bindings;
      std::string keys;
      auto observe = [&](ShimBo* bo) {
        const auto it = std::find_if(observed.begin(), observed.end(), [=](const auto& x) { return x.bo == bo; });
        if (it != observed.end()) return size_t(it - observed.begin());
        const auto* ptr = shim_bo_map(bo);
        TORCH_CHECK(ptr, "cannot map fixture binding: ", shim_last_error());
        const auto bytes = shim_bo_size(bo);
        observed.push_back({bo, ptr, bytes, determinism_fixture::hash(ptr, bytes)});
        return observed.size() - 1;
      };
      for (size_t k = range.first; k < range.end; ++k) {
        if (stream[k].key.empty()) continue;
        keys += " " + stream[k].key;
        for (const auto& [arg, ts] : targets[k]) {
          size_t region = 0;
          for (const auto& t : ts)
            bindings += c10::str(" ", k - range.first, ":", arg, ":", region++, "=", observe(t.bo), "+", t.off);
        }
      }
      std::fprintf(stderr, "DET dispatch %llu %s image=%s context=%p words=%zu keys:%s bindings:%s\n",
                   static_cast<unsigned long long>(trace_id), phase, prog.program->image.c_str(),
                   static_cast<void*>(kernel), size_t(pc.words), keys.c_str(), bindings.c_str());
      trace_contexts = determinism_fixture::contexts();
    }
    Conv3x3wRun run;
    const bool switched = note_dispatch(kernel, prog.name);
    ScopedNativeSpan dispatch(switched ? "npu.dispatch_after_switch" : "npu.dispatch");
    const auto started = std::chrono::steady_clock::now();
    run.r = shim_run_kernel_start(kernel, 3, pc.bo, pc.words, data, 5);
    execution_pipeline::cost_dispatch(cost_label);
    TORCH_CHECK(run.r, prog.name, " dispatch failed: ", shim_last_error());
    run.wait();
    dispatch.finish();
    if (trace_id) determinism_fixture::placement(trace_id, trace_contexts);
    for (size_t i = 0; i < observed.size(); ++i) {
      const auto& x = observed[i];
      TORCH_CHECK(shim_bo_sync_from_device(x.bo) == 0, "cannot sync fixture binding: ", shim_last_error());
      const bool changed = determinism_fixture::hash(x.ptr, x.bytes) != x.before;
      // A bound view can include input bytes or guard lanes. Record both
      // hashes rather than treating every change as a numerical output.
      determinism_fixture::emit("bo", c10::str(trace_id, " ", i, " ", changed ? "changed" : "unchanged"),
                                x.ptr, x.bytes, changed, x.before);
    }
    if (lazy_debug() && dispatched < ranges.size()) {
      // One line per piece: its wall time and the stream keys it runs.
      const auto& r = ranges[dispatched];
      std::string keys;
      for (size_t k = r.first; k < r.end && keys.size() < 400; ++k)
        if (!stream[k].key.empty()) keys += " " + stream[k].key;
      std::fprintf(stderr, "lazy dispatch %s %.3f ms words %zu:%s\n", phase,
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
                   size_t(pc.words), keys.c_str());
    }
    ++dispatched;
  };
  using Miss = instruction_cache::ReplayMiss;
  constexpr const char* reasons[] = {"empty_record", "rolling", "pressure_eviction", "image", "binding_mismatch"};
  size_t misses[size_t(Miss::Count)] = {}, hits = 0;
  auto miss = [&](Miss reason) { ++misses[size_t(cached ? reason : Miss::Rolling)]; };
  TORCH_CHECK(instruction_cache::dispatch_replay(record, *prog.program, words, std::move(signatures),
                    validate, build, allocate, try_allocate, upload, execute_and_wait, miss, hits),
              "failed to allocate bounded instruction storage for ",prog.name,": ",shim_last_error());
  if (hits) {
    execution_pipeline::cost_replay_pieces(cost_label, hits);
    if (hits == ranges.size()) {
      g_chain_replays.fetch_add(1, std::memory_order_relaxed);
      execution_pipeline::cost_replay(cost_label);
    }
  }
  for (size_t i = 0; i < size_t(Miss::Count); ++i)
    if (misses[i]) execution_pipeline::cost_replay_miss(cost_label, reasons[i], misses[i]);
  if (record.stream_uploads) g_streamed_instruction_submissions.fetch_add(1,std::memory_order_relaxed);
}

// conv3x3w.py phase_plan: units per row phase U (64 half-grid positions
// each, a multiple of 32) and the input rows the phase run reads (every
// unit's base + its windows).
struct PhasePlan {
  int64_t units = 0, read_rows = 0;
};
PhasePlan phase_plan(int64_t batch, int64_t height, int64_t wp) {
  const auto half=conv_input_geometry::half_ceil;
  const int64_t width=wp-2, hh=half(height), wph=half(width)+2, ip=(height+2)*wp, per=(hh+2)*wph;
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
          const auto y=2*(yh-1)+a, x=2*(xh-1);
          if(y<height && x<width)
            span=std::max(span,b*ip+(y+1)*wp+std::min(x+1,width-1)+2-base);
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
std::optional<window_inputs::RowStorage> describe_row_storage(const XdnaConvRows& rows) {
  if(!rows.npu || !rows.base || !rows.npu->ptr)return std::nullopt;
  const auto base=reinterpret_cast<uintptr_t>(rows.base),storage=reinterpret_cast<uintptr_t>(rows.npu->ptr);
  if(base<storage || (base-storage)%sizeof(uint16_t) ||
      (base-storage)/sizeof(uint16_t)>uint64_t(std::numeric_limits<int64_t>::max()))return std::nullopt;
  return window_inputs::RowStorage{rows.strips,rows.wp,rows.rows,rows.row_stride,rows.block_stride,rows.margin,
      int64_t((base-storage)/sizeof(uint16_t)),rows.npu->bytes};
}
struct Grid {
  int64_t B = 0, H = 0, W = 0, wp = 0, m_total = 0, groups = 0, gs = 0, read_rows = 0;
  Grid(int64_t b, int64_t h, int64_t w) : B(b), H(h), W(w), wp(w + 2) {
    m_total = B * (H + 2) * wp;
    groups = R::ceil_div(m_total, R::kGroupOutRows);
    gs = R::ceil_div(m_total, kSumGroupRows);
    read_rows = std::max(rows_alloc_groups(groups) * R::kGroupOutRows, gs * kSumGroupRows) + conv_win_span(wp);
    // ... and what a phase run reads (a stride-2 consumer of an output).
    if ((H%2==0 && W%2==0) || (B%2==0 && H>=2 && W>=2 && W<=conv_input_geometry::kStride2MaxWidth &&
        read_rows-m_total<3*kConv3x3wWinRows)) read_rows = std::max(read_rows, phase_plan(B,H,wp).read_rows);
    if (H % 2 == 0 && W % 2 == 0 && 2 * wp <= kConv3x3wWinRows) read_rows = std::max(read_rows, pool_plan(B, H, wp).read_rows);
  }
  static bool narrow(int64_t c) { return c <= 64; }
  // A c-channel tensor's rows: one block of 64 or 128 channels, or
  // ceil(c / 128) blocks of 128 (the per-op multi-block layout: block b at b *
  // block_stride); channels past c are zero (host_rows pads the same way).
  static int64_t pad(int64_t c) { return window_inputs::padded_channels(c); }
  static int64_t blocks(int64_t c) { return pad(c) > 128 ? pad(c) / 128 : 1; }
  static int64_t bw(int64_t c) { return std::min<int64_t>(pad(c), 128); }
  // Groups of a conv stream writing c channels.
  int64_t conv_groups(int64_t c) const { return narrow(c) ? rows_alloc_groups(groups) : groups; }
  // Per block.
  size_t margin(int64_t c) const { return static_cast<size_t>(wp + 1) * static_cast<size_t>(bw(c)) * 2; }
  size_t dbytes(int64_t c) const { return static_cast<size_t>(read_rows) * static_cast<size_t>(bw(c)) * 2 + margin(c); }
  // A conv stream on this grid writing c channels (its geometry only).
  WindowStream conv(int64_t c) const {
    WindowStream s;
    s.groups = conv_groups(c);
    s.wp = wp;
    return s;
  }
  // The sum stage of two c-channel sources, a prologue each.
  // Sources of rows rs0 / rs1 channels wide (0: c; a pool's rows are 2 c:
  // max, index).
  static program_stream::WindowSelectors sum_selectors() { return window_stream::sum_selectors(); }
  WindowStream sum(int64_t c, int64_t rs0 = 0, int64_t rs1 = 0) const {
    WindowStream s;
    s.groups = gs;
    s.wp = wp;
    s.chunks = c / 64;
    s.srcs = {{c / 64, rs0 ? rs0 : c}, {c / 64, rs1 ? rs1 : c}};
    s.apply_selectors(sum_selectors());
    return s;
  }
  // The merge (DMA only): 4 phase regions of half-grid rows -> rows on this
  // grid, `chunks` 64-channel chunks wide.
  WindowStream merge(int64_t chunks) const {
    WindowStream s;
    s.groups = B;
    s.wp = wp;
    s.chunks = chunks;
    s.merge = H;
    return s;
  }
  // An output buffer of c-channel rows a stage writes `rows` rows of after
  // the margin; zero what it leaves (a pooled buffer holds another layout's
  // rows there, and NaN * 0 would poison sums).
  window_inputs::OutputBuffer output_plan(int64_t rows, int64_t c) const {
    const size_t bytes = dbytes(c), lead = margin(c), stride = size_t(bw(c)) * 2;
    TORCH_CHECK(rows > 0 && lead <= bytes && uint64_t(rows) <= (bytes - lead) / stride,
                "conv chain output exceeds its declared block");
    const size_t written = lead + size_t(rows) * stride, count = size_t(blocks(c));
    auto plan = window_inputs::output_buffer(row_storage(c, bytes * count), count, bytes, lead, written);
    TORCH_CHECK(plan, "conv chain output has an invalid storage declaration");
    return *plan;
  }
  output_storage::Allocation<Conv3x3wPacked> allocate_outputs(const output_storage::Plan& plan) const {
    return output_storage::allocate<Conv3x3wPacked>(plan,
        [](size_t bytes) { return acquire_npu_out(bytes); },
        [](const std::shared_ptr<Conv3x3wPacked>& parent, const output_storage::Region& region) {
          for (size_t b = 0; b < region.output.blocks; ++b) {
            const auto [head, tail] = region.clear_ranges(b);
            if (head.bytes) std::memset(static_cast<uint8_t*>(parent->ptr) + head.offset, 0, head.bytes);
            if (tail.bytes) std::memset(static_cast<uint8_t*>(parent->ptr) + tail.offset, 0, tail.bytes);
            TORCH_CHECK((!head.bytes || shim_bo_sync_to_device(parent->sub(head.offset, head.bytes)) == 0) &&
                            (!tail.bytes || shim_bo_sync_to_device(parent->sub(tail.offset, tail.bytes)) == 0),
                        "failed to sync conv chain margins: ", shim_last_error());
          }
        },
        [](const std::shared_ptr<Conv3x3wPacked>& parent, size_t offset, size_t bytes) {
          return packed_buffer::device_view(parent, offset, bytes);
        });
  }
  std::shared_ptr<Conv3x3wPacked> out(const window_inputs::OutputBuffer& plan) const {
    return allocate_outputs(output_storage::Plan(plan)).first;
  }
  std::shared_ptr<Conv3x3wPacked> out(int64_t rows, int64_t c) const {
    return out(output_plan(rows, c));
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
  std::optional<size_t> row_offset(const XdnaConvRows& r, int64_t c, int64_t rows = 0, int64_t blk = 0) const {
    const auto layout=describe_row_storage(r);
    return layout ? window_inputs::read_offset(*layout,{wp,m_total,c,rows ? rows : read_rows,blk}) : std::nullopt;
  }
  std::optional<Target> npu_rows(const XdnaConvRows& r, int64_t c, int64_t rows = 0, int64_t blk = 0) const {
    const auto offset = row_offset(r, c, rows, blk);
    if (!offset) return std::nullopt;
    flush_for_npu_read(*r.npu, "conv chain input");
    return Target{r.npu->bo, uint64_t(*offset)};
  }
  // The producer's row contract is available before allocation or readback.
  window_inputs::RowStorage row_storage(int64_t c, size_t bytes, int64_t rs = 0) const {
    auto layout = window_inputs::output_rows(wp, m_total, rs ? rs : bw(c), int64_t(dbytes(c) / 2), bytes);
    TORCH_CHECK(layout, "conv chain output does not fit its declared row layout");
    return *layout;
  }
  // A stage's output buffer (c-channel rows) as the rows of a new tensor.
  // rs: rows of rs channels from padded grid row 0 at offset 0 instead (a
  // pool's: max, then index).
  // sync false: a second tensor over a buffer the caller just synced.
  std::shared_ptr<XdnaConvRows> row_value(const std::shared_ptr<Conv3x3wPacked>& o, int64_t c,
                                         int64_t rs = 0, bool zero_padding = false,
                                         const window_inputs::RowStorage* storage = nullptr) const {
    const auto layout = storage ? *storage : row_storage(c, o->bytes, rs);
    auto rows = std::make_shared<XdnaConvRows>();
    rows->base = static_cast<const uint16_t*>(o->ptr) + layout.base;
    rows->npu = o.get();
    rows->margin = layout.margin;
    rows->block_stride = layout.block_stride;
    rows->row_stride = layout.row_stride;
    rows->wp = layout.wp;
    rows->rows = layout.rows;
    rows->buffer = o;
    rows->zero_padding = zero_padding;
    return rows;
  }
  at::Tensor rows_tensor(const std::shared_ptr<Conv3x3wPacked>& o, int64_t c, int64_t rs = 0,
                        bool zero_padding = false, bool sync = true,
                        const window_inputs::RowStorage* storage = nullptr) const {
    if (sync) {
      TORCH_CHECK(shim_bo_sync_from_device(o->bo) == 0, "failed to sync conv chain output: ", shim_last_error());
      o->host_dirty = false;
    }
    auto value = std::make_shared<XdnaVirtualValue>();
    value->rows = row_value(o,c,rs,zero_padding,storage);
    auto r = empty_memory_format({c10::SymInt(B), c10::SymInt(c), c10::SymInt(H), c10::SymInt(W)},
                                 at::ScalarType::BFloat16, at::Layout::Strided, c10::Device(kXdnaType, 0), false,
                                 at::MemoryFormat::Contiguous);
    set_virtual_value(r, std::move(value));
    return r;
  }
};

// Debug-only observations of existing BN backward row buffers. Save CPU
// copies, not graph references: retaining a deferred input can change planning.
struct BnRowObservation {
  uint64_t sequence;
  uintptr_t input_storage;
  uintptr_t dx_storage;
  at::Tensor x, dy, dx;
};
thread_local bool observe_bn_rows = false;
thread_local std::vector<BnRowObservation> observed_bn_rows;

at::Tensor copy_observed_rows(const XdnaConvRows& rows, at::IntArrayRef sizes, bool sync) {
  if (sync) {
    TORCH_CHECK(rows.npu && shim_bo_sync_from_device(rows.npu->bo) == 0,
                "BN diagnostic row readback failed: ", shim_last_error());
  }
  auto snapshot = at::empty(sizes, at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU));
  unpack_rows_into(rows, static_cast<uint16_t*>(snapshot.data_ptr()), sizes);
  return snapshot;
}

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
thread_local const char* copy_receipt_engine=nullptr;
void finish_node(DeferredNode& n, std::vector<at::Tensor> results) {
  if(copy_receipt_engine)copy_receipt(&n,"npu",copy_receipt_engine);
  TORCH_INTERNAL_ASSERT(!n.done && !n.prepared_results,
                        "XDNA chain: a completed or staged node cannot be finished before its event");
  for (size_t j = 0; j < results.size() && j < n.outputs.size(); ++j) {
    if (!results[j].defined() || n.out_meta[j].alias_arg >= 0) continue;
    if (auto so = n.outputs[j].lock()) adopt_result(so, n.out_meta[j], std::move(results[j]), n.op);
  }
  n.done = true;
  n.inputs.clear();
  n.after.clear();
  g_lg_executed.fetch_add(1, std::memory_order_relaxed);
}

// Gives an out= node (tanh.out, tanh_backward.grad_input) its rows: the node
// holds its out= argument weakly (not in its inputs), and that allocation
// takes the rows. Nobody holds it: no reader, nothing to publish.
void publish_out_rows(DeferredNode& n, at::Tensor r) {
  const auto& meta = n.out_meta;
  TORCH_CHECK(!meta.empty() && meta[0].alias_arg >= 0, "XDNA chain: a rows result without an out= argument");
  const auto write = std::find_if(n.weak_writes.begin(), n.weak_writes.end(),
                                  [&](const auto& w) { return w.arg == size_t(meta[0].alias_arg); });
  TORCH_CHECK(write != n.weak_writes.end() && !write->list && write->views.size() == 1 && write->views[0].defined,
              "XDNA chain: an out= argument that is not one tensor");
  const auto& view = write->views[0];
  if (const auto storage = view.storage.lock()) {
    TORCH_CHECK(view.offset == 0 && view.sizes == r.sizes().vec() && view.strides == r.strides().vec(),
                "XDNA chain: an out= argument that is not the whole contiguous result");
    auto* allocation = xdna_allocation_of(storage.get());
    TORCH_CHECK(allocation, "XDNA chain: an out= argument that is not an XDNA allocation");
    {
      std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
      allocation->virtual_value = virtual_value_of(r);
    }
    ++allocation->write_epoch;
    retire_observed_device_value(allocation);
  }
  finish_node(n, {});
}

// Host rows of plain tensor t for the stages (one pack per tensor and chain).
struct HostInputs {
  using Key = std::pair<std::array<int64_t, 12>, std::array<int64_t, 5>>;
  struct Entry {
    c10::weak_intrusive_ptr<c10::StorageImpl> owner{c10::intrusive_ptr<c10::StorageImpl>()};
    Target target{nullptr, 0};
  };
  std::map<Key, Entry> at;
  std::vector<std::shared_ptr<void>> keep;
  Target rows(const at::Tensor& t, const Grid& g) {
    const auto groups = R::ceil_div(g.read_rows, R::kGroupOutRows);
    // One storage can contain several eligible zero-offset tensor views.
    // Their shapes/strides and destination row geometry must not share a pack.
    const Key key{packed_tag_of(t, Grid::pad(t.size(1)) / 64),
                  {reinterpret_cast<int64_t>(t.storage().unsafeGetStorageImpl()) ^ (t.storage_offset() << 1), g.wp,
                   g.m_total, groups, int64_t(t.scalar_type())}};
    auto& entry = at[key];
    if (!entry.target.bo || entry.owner.expired()) {
      // host_rows owns strided normalization without re-entering the source's
      // dependent-read barrier. Offset contiguous views keep their old path.
      std::shared_ptr<XdnaConvRows> r;
      if (!t.is_contiguous() || t.storage_offset() == 0) {
        r = host_rows(t, g.wp, g.m_total, groups, Grid::pad(t.size(1)));
      } else {
        ensure_host_current(t);
        r = host_rows(adopt_or_copy(cpu_alias(t).contiguous()), g.wp, g.m_total, groups, Grid::pad(t.size(1)));
      }
      flush_for_npu_read(*r->npu, "conv chain input");
      entry.owner = t.storage().getWeakStorageImpl();
      entry.target = {r->npu->bo, 0};
      keep.push_back(r);
    }
    return entry.target;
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
      if (lazy_debug()) std::fprintf(stderr, "lazy host rows %s (128-channel blocks)\n", c10::str(t.sizes()).c_str());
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
  bool zero_channels = false;  // host rows of a plain tensor: padded channels 0 (host_rows)
};
bool same_row_publication(const XdnaConvRows& a, const XdnaConvRows& b) {
  return a.buffer == b.buffer && a.npu == b.npu && a.base == b.base && a.block_stride == b.block_stride &&
         a.row_stride == b.row_stride && a.strips == b.strips && a.strip_out == b.strip_out &&
         a.wp == b.wp && a.rows == b.rows && a.margin == b.margin;
}
std::optional<OutsideSource> outside_source(const at::Tensor& t, const Grid& g, int64_t c, HostInputs& host,
                                            std::vector<std::shared_ptr<void>>& keep, int64_t rows = 0,
                                            const XdnaConvRows* published = nullptr) {
  OutsideSource s;
  auto pro = conv_prologue_input(t);
  if (!pro) {
    // Padded rows (Grid::pad: a chain's or the per-op multi-block output, or
    // channels short of a 64-chunk): conv_prologue_input takes only rows
    // with whole chunks and every channel in one row.
    auto op = rows_operand(t);
    // Zero-filled raw exports may hold a narrow logical value in 128-wide
    // canonical rows. The consumer still masks its logical channel count.
    if (op && op->rows->npu && op->rows->strips == 1 &&
        (op->rows->row_stride == Grid::bw(t.size(1)) ||
         (!op->seg && op->rows->zero_channels && op->rows->row_stride == 128 && Grid::bw(t.size(1)) == 64)) &&
        (!op->seg || (op->seg->up == 1 && !(op->seg->act == XdnaAct::Leaky && op->seg->slope > 1.f)))) {
      pro = ConvPrologueInput{op->rows, op->seg, op->keep};
    }
  }
  bool host_pass = false;
  if (pro) {
    // Keep live source admission unchanged. Only an exact physical publication
    // can supply targets, so this does not broaden supported source formats.
    const bool use_published = published && !pro->seg && same_row_publication(*published, *pro->rows);
    const auto& input = use_published ? *published : *pro->rows;
    s.rs = input.row_stride;
    for (int64_t b = 0; b < (c <= s.rs ? 1 : c / 128) && !host_pass; ++b) {
      auto at = g.npu_rows(input, c, rows, b);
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
      s.zero_channels = !pro->seg && input.zero_channels;
      keep.push_back(pro->rows);
      keep.push_back(pro->keep);
      if (use_published) g_saved_source_bindings.fetch_add(1, std::memory_order_relaxed);
      return s;
    }
    ensure_host_current(t);
  }
  const at::Tensor* plain = &t;
  if (auto v = host_pass ? nullptr : virtual_value_of(t)) {
    const XdnaLazySegment* sg = v->rows || v->composite != XdnaVirtualValue::Composite::None ||
            v->segments.size() != 1 ? nullptr : &v->segments[0];
    if (!sg || sg->up != 1 || sg->dy || sg->dx || virtual_value_of(sg->source) ||
        sg->source.sizes() != t.sizes() || !lazy_source_layout_ok(sg->source)) {
      if (lazy_debug())  // step 7 census: which lazy form the chain cannot read
        std::fprintf(stderr, "lazy chain input %s: a lazy value the prologue cannot apply (rows %d, composite %d, segments %zu%s)\n",
                     c10::str(t.sizes()).c_str(), v->rows ? 1 : 0, int(v->composite), v->segments.size(),
                     sg ? (sg->up != 1 ? ", upsampled" : sg->dy || sg->dx ? ", shifted" :
                           virtual_value_of(sg->source) ? ", lazy source" : ", source view") : "");
      return std::nullopt;  // TODO: other lazy inputs
    }
    s.seg = *sg;
    plain = &sg->source;
    keep.push_back(v);
  }
  s.rs = Grid::pad(t.size(1));  // host_rows
  s.zero_channels = !s.seg;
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

// An immutable padding source for a folded row shorter than matrix padding.
Conv3x3wPacked* zero_rows(const Grid& g) {
  static std::mutex mutex;
  static auto* rows=new std::map<size_t,std::shared_ptr<Conv3x3wPacked>>();
  const size_t bytes=g.dbytes(64);
  std::lock_guard<std::mutex> lock(mutex);
  auto& buffer=(*rows)[bytes];
  if (!buffer) {
    auto fresh=acquire_packed_fresh(bytes);
    std::memset(fresh->ptr,0,fresh->bytes);
    TORCH_CHECK(shim_bo_sync_to_device(fresh->bo)==0,"failed to sync matrix zero rows: ",shim_last_error());
    fresh->host_dirty=false;
    buffer=std::move(fresh);
  }
  return buffer.get();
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
#include "pointwise_weight_cache.inc"

// A KxK stride-s pad-p conv of an outside input of few channels (a stem) as
// a 3x3 stride-1 conv at its output grid g: input row s (i + d) + a meets
// kernel row s d + a + p, d in [dmin, dmax] (dmin = floor(-p / s)); the 3x3
// taps cover d in groups of 3 (group gy's tap ty: d = ty - 1 + shift, shift
// = dmin + 3 gy + 1), so channel ((gy G + gx) s^2 + a s + b) C + c of padded
// output pixel (i', j') holds x[c] at (s (i' - 1 + shift_y) + a, s (j' - 1 +
// shift_x) + b), zero outside the image.  The pad ring holds those values
// too (a tap reads it), so the publication starts at padded pixel zero,
// replacing at::im2col and the pack of its K K C channels. The
// weight is W3[co][channel][ty][tx] = W[co][c][s d + a + p][s d' + b + p] (0
// past the kernel; stem_shift_taps).  The NPU runs 9 taps of one chunk
// instead of the im2col's 1 tap of ceil(K K C / 64).  The rows are attached
// to the input: its dW reads them (dw_by_3x3).
struct StemAffineRows {
  std::shared_ptr<Conv3x3wPacked> storage;
  std::array<int64_t,4> steps;
  uint64_t first;
  allocation_version::Stamp stamp;
};
std::optional<StemAffineRows> stem_published_affine(const at::Tensor& input);
std::shared_ptr<Conv3x3wPacked> stem_shift_rows_dma(const at::Tensor& input,int64_t stride,
    const conv_input_geometry::StemShift& shift,const Grid& grid) {
  auto* logical_owner=allocation_from_tensor(input);
  if (!logical_owner || input.scalar_type()!=at::kBFloat16 || input.is_neg() || input.is_conj() ||
      input.storage_offset()<0 || logical_owner->pending_value.load(std::memory_order_acquire)) return nullptr;
  const auto logical_stamp=allocation_stamp(*logical_owner);
  const auto value=virtual_value_peek(input);
  int64_t up=1;
  at::Tensor backing=input;
  if (value && !value->rows) {
    if(value->composite!=XdnaVirtualValue::Composite::None || value->segments.size()!=1 ||
       !input.sizes().equals(value->sizes) || !input.strides().equals(value->strides) ||
       input.storage_offset()!=value->storage_offset) return nullptr;
    const auto& seg=value->segments.front();
    if(seg.up!=2 || seg.affine || seg.act!=XdnaAct::None || seg.dx || seg.dy) return nullptr;
    backing=seg.source;
    up=seg.up;
    if(!is_xdna(backing) || backing.dim()!=4 || backing.scalar_type()!=at::kBFloat16 ||
       backing.is_neg() || backing.is_conj() || backing.storage_offset()<0 ||
       backing.size(0)!=input.size(0) || backing.size(1)!=input.size(1) ||
       input.size(2)%up || input.size(3)%up || backing.size(2)!=input.size(2)/up ||
       backing.size(3)!=input.size(3)/up) return nullptr;
  }
  auto* owner=allocation_from_tensor(backing);
  if(!owner || owner->pending_value.load(std::memory_order_acquire))return nullptr;
  if(up!=1) {
    TORCH_CHECK(owner->write_epoch.load()==value->segments.front().source_epoch,"shifted stem nearest source is stale");
    std::lock_guard<std::mutex> lock(owner->pending_mutex);
    if(owner->pending_host_write)return nullptr;
  }
  const auto backing_value=virtual_value_peek(backing);
  const auto affine=backing_value?stem_published_affine(backing):std::nullopt;
  if(backing_value?!affine:!owner->bo)return nullptr;
  auto* source_bo=affine?affine->storage->bo:owner->bo;
  const auto buffer_bytes=affine?affine->storage->bytes:owner->bytes;
  const auto first=affine?affine->first:uint64_t(backing.storage_offset());
  const auto steps=affine?affine->steps:std::array<int64_t,4>{backing.stride(0),backing.stride(1),backing.stride(2),backing.stride(3)};
  const auto stamp=affine?affine->stamp:allocation_stamp(*owner);
  const auto origin=first&~uint64_t(1);
  uint64_t last=first-origin;
  for (int axis=0;axis<4;++axis) {
    const auto extent=backing.size(axis),step=steps[axis];
    if(extent<=0 || step<=0 || uint64_t(extent-1)>(kRegion/2-1-last)/uint64_t(step)) return nullptr;
    last+=uint64_t(extent-1)*step;
  }
  const auto source_bytes=(last/2+1)*4;
  if(origin>buffer_bytes/2 || source_bytes>buffer_bytes-origin*2 ||
     (!affine && origin+last>=backing.storage().nbytes()/2)) return nullptr;
  const auto service=program_compiler_service();
  if(!service) return nullptr;
  const auto& cat=program_stream::catalogue();
  const auto choice=service->prepare_images({cat.select("halfword_copy",std::nullopt).needs},cat);
  const auto* ready=std::get_if<program_partition::Ready>(&choice.choice.result);
  if(!ready || ready->programs.size()!=1) return nullptr;
  auto out=grid.out(grid.conv_groups(64)*R::kGroupOutRows,64);
  if(out->bytes>kRegion || out->bytes%4) return nullptr;
  std::string text="t";
  for(const auto value:{input.size(0),input.size(1),input.size(2),input.size(3),grid.H,grid.W,stride,
                        shift.first,shift.groups,int64_t(source_bytes/4),int64_t(out->bytes/4),
                        int64_t(first-origin),steps[0],steps[1],steps[2],steps[3]}) text+=","+std::to_string(value);
  if(up!=1)text+=","+std::to_string(up);
  auto key=text;
  std::replace(key.begin(),key.end(),',','_');
  const StreamList stream{{"halfword_copy",cat.submission_key("halfword_copy",key),"--halfword-copy "+text,{}}};
  const auto& canonical=choice.choice.candidates.at(ready->programs.front()).identity;
  const auto& image=choice.cached.at(canonical);
  const auto& built=std::get<program_outcome::Image>(image.outcome.result);
  const program_selection::Program selected{canonical,image,
      program_kernel::Identity::compiled((image.directory/"program.xclbin").string(),image.outcome.source_identity,
                                         image.outcome.request_identity,built.static_identity)};
  auto* program=selected_chain_program(selected,stream);
  if(!affine && up==1)ensure_device_current(backing);
  TORCH_CHECK(allocation_from_tensor(input)==logical_owner && allocation_matches(logical_stamp,*logical_owner) &&
              virtual_value_peek(input)==value && allocation_from_tensor(backing)==owner && allocation_matches(stamp,*owner) &&
              virtual_value_peek(backing)==backing_value && !owner->pending_value.load(std::memory_order_acquire),
              "stem source changed before DMA");
  if(!affine && up!=1 && owner->coherency==XdnaCoherency::HostDirty) {
    // Only upload the original leaf. ensure_device_current would also
    // materialize dependents, including the nearest tensor being bypassed.
    TORCH_CHECK(shim_bo_sync_to_device(source_bo)==0,"failed to sync nearest stem source: ",shim_last_error());
    owner->coherency=XdnaCoherency::Clean;
  }
  auto marker=acquire_npu_out_fresh(4096);
  std::vector<Targets> targets{{{0,{{source_bo,origin*2}}},{2,{{out->bo,0}}}}};
  submit(*program,stream,targets,marker->bo,"npu_stem_shift_rows");
  out->host_dirty=false;
  return out;
}

std::optional<at::Tensor> stem_shift_input(const at::Tensor& input,int64_t K,
                                          int64_t s,int64_t p,const Grid& g) {
  const int64_t B = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
  const auto geometry = conv_input_geometry::stem_shift(K, s, p, C);
  const int64_t dmin = geometry.first, G = geometry.groups, n = geometry.channels;
  if (n > 64 || g.B != B || !is_xdna(input)) return std::nullopt;
  // Release the previous step's sidecar before acquiring the next one.
  attach_stem_rows(input, nullptr);
  auto o=stem_shift_rows_dma(input,s,geometry,g);
  const bool device_zeroed=bool(o);
  if(!o) {
    // V13b: retain the pre-existing pack only for segmented lazy sources.
    const auto value=virtual_value_of(input);
    const char* reason=value && !value->segments.empty()?"segmented lazy transform":
        value && value->rows && value->rows->strips>1?"multi-strip published rows":nullptr;
    TORCH_CHECK(reason,"shifted stem has no device ingress for this BF16 source");
    std::fprintf(stderr,"torch-xdna2: V13b legacy host stem pack: %s\n",reason);
    ScopedMappedCpu phase("npu_chain.stem_pack");
    ensure_host_current(input);
    const auto x = cpu_alias(input).contiguous();
    const auto* xp = static_cast<const uint16_t*>(x.const_data_ptr());
    o = g.out(g.conv_groups(64) * R::kGroupOutRows, 64);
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
  }
  // 64 channels (the rest zero): whole chunks, so the dW reads the rows
  // directly (conv_direct_input) instead of packing a host copy without the ring.
  auto rt = g.rows_tensor(o,64,0,device_zeroed);
  auto& rows=*virtual_value_of(rt)->rows;
  rows.block_stride=128;  // one block: the per-op rows' value (conv_direct_input)
  rows.zero_channels=device_zeroed;
  auto sr = std::make_shared<XdnaStemRows>();
  sr->rows = rt;
  sr->k = K;
  sr->s = s;
  sr->p = p;
  attach_stem_rows(input, std::move(sr));
  return rt;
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
namespace chain_exec {
// Plan B3: what every chain executor shares: the flush's nodes, the window
// runtime, the submission being built (streams, their bindings, program) and
// its host inputs.  A stage-kind executor adds its stages' state and phases.
struct SavedPart {
  XdnaConvRows rows;
  int64_t channels, up;
};
struct CompositeSource {
  std::weak_ptr<XdnaVirtualValue> value;
  std::vector<SavedPart> parts;
};
// Host materialization drops the sidecar, not the logical value. Retain only
// requested immutable rows through the last reader, never their tensor/Exec.
struct PublishedRowSource {
  step_graph::Tensor view;
  allocation_version::Stamp version;
  XdnaConvRows rows;
};

// A direct Float BO is ordinary tensor storage, rather than a virtual BF16 row
// value. Capturing it never resolves pending work or performs a host transfer.
// The caller must establish the original read's producer authority separately;
// a clean allocation alone is not proof that a graph result is ready.
struct CompactDeviceSource {
  c10::Storage storage;
  step_graph::Tensor view;
  allocation_version::Stamp version;
};
using FloatDeviceSource = CompactDeviceSource;
bool compact_device_current(const at::Tensor& tensor, const step_graph::Tensor& view,
                            const CompactDeviceSource& source) {
  if (!tensor_view_matches(tensor, view) || tensor.is_neg() || tensor.is_conj() ||
      tensor.storage().unsafeGetStorageImpl() != source.storage.unsafeGetStorageImpl() ||
      view.dtype!=source.view.dtype ||
      float_device_layout::compact_bytes(view)!=float_device_layout::compact_bytes(source.view)) return false;
  auto* allocation = xdna_allocation_of(source.storage.unsafeGetStorageImpl());
  if (!allocation || !allocation->bo || allocation->pending_value.load(std::memory_order_acquire) ||
      !float_device_layout::compact_whole(view, source.storage.nbytes(), allocation->bytes) ||
      allocation->coherency == XdnaCoherency::HostDirty ||
      !allocation_matches(std::optional<allocation_version::Stamp>{source.version}, *allocation)) return false;
  {
    std::lock_guard<std::mutex> guard(allocation->pending_mutex);
    if (allocation->pending_host_write) return false;
  }
  {
    std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
    if (allocation->virtual_value) return false;
  }
  return !allocation->pending_value.load(std::memory_order_acquire) &&
      allocation_matches(std::optional<allocation_version::Stamp>{source.version}, *allocation);
}
std::optional<CompactDeviceSource> capture_compact_device(const at::Tensor& tensor, const step_graph::Tensor& view) {
  if (!tensor_view_matches(tensor, view) || tensor.is_neg() || tensor.is_conj()) return std::nullopt;
  auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if (!allocation || !float_device_layout::compact_whole(view, tensor.storage().nbytes(), allocation->bytes)) return std::nullopt;
  CompactDeviceSource source{tensor.storage(), view, allocation_stamp(*allocation)};
  if (!compact_device_current(tensor, view, source)) return std::nullopt;
  return source;
}
bool float_device_current(const at::Tensor& tensor, const step_graph::Tensor& view, const FloatDeviceSource& source) {
  return view.dtype=="Float" && compact_device_current(tensor,view,source);
}
std::optional<FloatDeviceSource> capture_float_device(const at::Tensor& tensor, const step_graph::Tensor& view) {
  return view.dtype=="Float" ? capture_compact_device(tensor,view) : std::nullopt;
}
using SavedSource = std::variant<CompositeSource, PublishedRowSource>;
// Expired placeholder only; a cache recipe holds no allocation identity.
const allocation_version::Stamp& unbound_row_stamp() {
  static const allocation_version::Stamp unbound{std::make_shared<const allocation_version::Identity>(),0};
  return unbound;
}
struct SavedRequirements {
  std::vector<row_declarations::Reference> references;
  std::vector<std::pair<row_declarations::Boundary,step_graph::Tensor>> boundaries;
};
struct SavedSources : scheduled_values::Store<row_declarations::Reference, SavedSource> {
  SavedRequirements* recording = nullptr;
  void require(row_declarations::Reference key,size_t consumer) {
    if (recording) recording->references.push_back(std::move(key));
    else scheduled_values::Store<row_declarations::Reference, SavedSource>::require(std::move(key),consumer);
  }
};

std::optional<PublishedRowSource> capture_row_storage(c10::StorageImpl* storage) {
  auto* allocation = storage ? xdna_allocation_of(storage) : nullptr;
  if (!allocation || allocation->pending_value.load(std::memory_order_acquire)) return std::nullopt;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    if (allocation->pending_host_write) return std::nullopt;
  }
  const auto epoch = allocation->write_epoch.load(std::memory_order_acquire);
  std::shared_ptr<XdnaVirtualValue> value;
  {
    std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
    value = allocation->virtual_value;
  }
  // TODO(B3/B4): affine values need a device materialization recipe preserving
  // bf16 semantics before they can bypass live admission after a host read.
  if (!value || !value->rows || !value->rows->npu || !value->rows->buffer ||
      value->rows->strips != 1 || !value->dtype.Match<c10::BFloat16>() || value->sizes.size() != 4)
    return std::nullopt;
  auto version = allocation_stamp(*allocation);
  if (version.epoch != epoch || allocation->write_epoch.load(std::memory_order_acquire) != epoch) return std::nullopt;
  step_graph::Tensor view;
  view.sizes = value->sizes;
  view.strides = value->strides;
  view.offset = value->storage_offset;
  view.dtype = c10::toString(at::ScalarType::BFloat16);
  return PublishedRowSource{std::move(view), std::move(version), *value->rows};
}
std::optional<PublishedRowSource> capture_published_rows(const DeferredNode& node, size_t output = 0) {
  if (!node.done || output >= node.outputs.size()) return std::nullopt;
  const auto storage = node.outputs[output].lock();
  return capture_row_storage(storage.get());
}
// Geometry is declared separately; the writer reference chooses the exact
// publication retained across the producer's execution and argument release.
std::optional<PublishedRowSource> saved_raster(const SavedSources* store,
                                              const std::optional<row_declarations::Reference>& reference) {
  if (store && reference) if (const auto* saved = store->find(*reference))
    if (const auto* rows = std::get_if<PublishedRowSource>(saved)) return *rows;
  return std::nullopt;
}
// Callers validate either the exact whole view or an explicit parent/slice pair.
bool published_rows_current(const at::Tensor& tensor,const PublishedRowSource& saved) {
  auto* allocation=xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if (!allocation || allocation->pending_value.load(std::memory_order_acquire) ||
      !allocation_matches(std::optional<allocation_version::Stamp>{saved.version},*allocation)) return false;
  std::lock_guard<std::mutex> lock(allocation->pending_mutex);
  return !allocation->pending_host_write;
}
std::optional<StemAffineRows> stem_published_affine(const at::Tensor& input) {
  const auto saved=capture_row_storage(input.storage().unsafeGetStorageImpl());
  if(!saved || !tensor_view_matches(input,saved->view) || !published_rows_current(input,*saved))return std::nullopt;
  const auto raster=describe_row_storage(saved->rows);
  if(!raster || input.size(1)>raster->row_stride)return std::nullopt;
  const std::array<int64_t,4> shape{input.size(0),input.size(1),input.size(2),input.size(3)};
  try {
    const auto first=row_copy::pixel(*raster,shape,0,0,0,0)/2;
    const auto row=adam_layout::layout_product(raster->wp,raster->row_stride);
    const auto batch=adam_layout::layout_product(adam_layout::layout_sum(shape[2],2),row);
    auto storage=std::shared_ptr<Conv3x3wPacked>(saved->rows.buffer,saved->rows.npu);
    return StemAffineRows{std::move(storage),{batch,1,row,raster->row_stride},uint64_t(first),saved->version};
  } catch(const std::invalid_argument&) {return std::nullopt;}
    catch(const std::overflow_error&) {return std::nullopt;}
}
std::optional<OutsideSource> published_row_targets(const at::Tensor& tensor, const Grid& grid, int64_t channels,
                                                 const PublishedRowSource& saved, std::vector<std::shared_ptr<void>>& keep) {
  if (channels <= 0 || saved.rows.row_stride <= 0 || !published_rows_current(tensor,saved)) return std::nullopt;
  auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  OutsideSource source;
  source.rs = saved.rows.row_stride;
  if (channels > source.rs && channels % 128) return std::nullopt;
  source.zero_channels = saved.rows.zero_channels;
  // Bound: one view per 128-channel block of the published rows (or one
  // for narrower rows); binding views for one replayed stream, no streams.
  for (int64_t block = 0; block < (channels <= source.rs ? 1 : channels / 128); ++block) {
    const auto target = grid.npu_rows(saved.rows, channels, 0, block);
    if (!target) return std::nullopt;
    source.at.push_back(*target);
  }
  if (!allocation_matches(std::optional<allocation_version::Stamp>{saved.version}, *allocation)) return std::nullopt;
  keep.push_back(saved.rows.buffer);
  g_published_row_bindings.fetch_add(1, std::memory_order_relaxed);
  return source;
}
std::optional<OutsideSource> published_row_input(const at::Tensor& tensor, const Grid& grid, int64_t channels,
                                               const PublishedRowSource& saved, std::vector<std::shared_ptr<void>>& keep) {
  if (!tensor_view_matches(tensor, saved.view)) return std::nullopt;
  return published_row_targets(tensor, grid, channels, saved, keep);
}

std::optional<CompositeSource> capture_composite_source(const DeferredNode& node) {
  if (!node.done || node.outputs.empty()) return std::nullopt;
  const auto storage = node.outputs[0].lock();
  auto* allocation = storage ? xdna_allocation_of(storage.get()) : nullptr;
  auto pending = [](XdnaAllocation* owner) {
    if (!owner || owner->pending_value.load(std::memory_order_acquire)) return true;
    std::lock_guard<std::mutex> lock(owner->pending_mutex);
    return bool(owner->pending_host_write);
  };
  if (pending(allocation)) return std::nullopt;
  std::shared_ptr<XdnaVirtualValue> value;
  {
    std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
    value = allocation->virtual_value;
  }
  if (!value || value->rows || value->composite != XdnaVirtualValue::Composite::None ||
      value->segments.empty()) return std::nullopt;
  CompositeSource saved{value, {}};
  for (const auto& segment : value->segments) {
    const auto& source = segment.source;
    if (!source.defined() || source.device().type() != kXdnaType || !lazy_layout_ok(source) ||
        segment.dy || segment.dx || segment.up <= 0) return std::nullopt;
    auto* owner = xdna_allocation_of(source.storage().unsafeGetStorageImpl());
    if (pending(owner) || owner->write_epoch.load(std::memory_order_acquire) != segment.source_epoch) return std::nullopt;
    std::shared_ptr<XdnaVirtualValue> raw;
    {
      std::lock_guard<std::mutex> lock(owner->virtual_mutex);
      raw = owner->virtual_value;
    }
    if (!raw || !raw->rows || !raw->rows->npu || !raw->rows->buffer ||
        source.sizes() != c10::IntArrayRef(raw->sizes) || source.strides() != c10::IntArrayRef(raw->strides) ||
        source.storage_offset() != raw->storage_offset) return std::nullopt;
    // Only the published rows' buffer owner survives. No Tensor or producer
    // execution is retained, and this read never resolves/synchronizes work.
    saved.parts.push_back({*raw->rows, source.size(1), segment.up});
  }
  return saved;
}

std::optional<SavedSource> capture_saved_source(const DeferredNode& node, size_t output = 0) {
  if (auto rows = capture_published_rows(node,output)) return SavedSource{std::move(*rows)};
  // Composite recipes currently describe only the primary result.
  if (output == 0)
    if (auto composite = capture_composite_source(node)) return SavedSource{std::move(*composite)};
  return std::nullopt;
}

struct WrittenSource {
  step_graph::Tensor view;
  c10::weak_intrusive_ptr<c10::StorageImpl> storage;
};
std::optional<WrittenSource> prepare_written_source(const DeferredNode& node, const step_graph::Write& write) {
  const auto* argument = std::get_if<step_graph::Argument>(&write.origin);
  if (const auto* alias = std::get_if<step_graph::AliasedOutput>(&write.origin)) {
    if (alias->index != 0) return std::nullopt;
    argument = &alias->argument;
  }
  if (!argument || !argument->elements.empty() || node.out_meta.size() != 1 ||
      node.out_meta[0].alias_arg < 0 || size_t(node.out_meta[0].alias_arg) != argument->index)
    return std::nullopt;
  // In-place inputs are released when the event finishes. Out= targets are
  // already weak views. Retain only weak storage across that event, never a
  // destination tensor or a pre-write row snapshot.
  if (argument->index < node.inputs.size() && node.inputs[argument->index].isTensor()) {
    const auto& tensor = node.inputs[argument->index].toTensor();
    if (!tensor_view_matches(tensor, write.view)) return std::nullopt;
    return WrittenSource{write.view, tensor.storage().getWeakStorageImpl()};
  }
  const auto target = std::find_if(node.weak_writes.begin(), node.weak_writes.end(), [&](const auto& value) {
    return value.arg == argument->index && !value.list && value.views.size() == 1 && value.views[0].defined;
  });
  if (target == node.weak_writes.end()) return std::nullopt;
  const auto& view = target->views[0];
  if (view.sizes != write.view.sizes || view.strides != write.view.strides || view.offset != write.view.offset ||
      c10::toString(view.dtype) != write.view.dtype) return std::nullopt;
  return WrittenSource{write.view, view.storage};
}
std::optional<PublishedRowSource> capture_written_source(const DeferredNode& node, const WrittenSource& source) {
  if (!node.done) return std::nullopt;
  const auto storage = source.storage.lock();
  auto rows = capture_row_storage(storage.get());
  if (!rows) return std::nullopt;
  auto parent = rows->view;
  parent.sid = source.view.sid;
  auto* allocation = storage ? xdna_allocation_of(storage.get()) : nullptr;
  if (!channel_writes::channel_offset(source.view, parent) &&
      (!allocation || !channel_writes::whole_reshape(source.view, parent) ||
       !prepared_results::whole_reshape_alias(parent, source.view, storage->nbytes(), allocation->bytes) ||
       !allocation_matches(std::optional<allocation_version::Stamp>{rows->version}, *allocation))) return std::nullopt;
  return rows;
}

struct ExecutorContract {
  const char* what;
  const char* metadata_label;
  const char* prepare_label;
  const char* submission_label;
  bool (*fragments_enabled)();
};
bool execution_enabled(const ExecutorContract& contract) {
  return g_npu_mode.load(std::memory_order_relaxed) != 0 && contract.fragments_enabled() && lazy_pointwise_enabled();
}

// A channel projection is a private format pass. Both executor families own
// its buffers until their consuming stage finishes, without publishing a fake
// graph value or forming an unaligned DMA address into the original slice.
struct ProjectionTile {
  row_input_projection::Read read;
  program_stream::Required<window_stream::Materialize> work;
  std::shared_ptr<Conv3x3wPacked> packet;
  std::optional<OutsideSource> input;
  std::optional<WindowStream> descriptor;
  std::optional<size_t> stream_index;
};
enum class StateRowsMode { Raw, ConsumerPrologue };
struct StateRowsRead {
  step_graph::Read read;
  program_partition::Requirement needs;
  std::optional<state_field_reads::Produced> writer;
  StateRowsMode mode;
  std::optional<state_field_view::View> view;
};
std::optional<StateRowsRead> describe_state_rows_read(const Grid& grid,const step_graph::Dataflow& flow,
    const std::vector<std::shared_ptr<DeferredNode>>& order,const step_graph::Read& read,const at::Tensor& tensor,StateRowsMode mode) {
  if (!tensor.defined() || tensor.dim()!=4 || tensor.size(0)!=grid.B || tensor.size(2)!=grid.H || tensor.size(3)!=grid.W ||
      tensor.scalar_type()!=at::kBFloat16 || tensor.is_neg() || tensor.is_conj()) return std::nullopt;
  const auto field_read=[&](const step_graph::Read& source)->std::optional<state_field_reads::ReadValue> {
    if (!source.producer || *source.producer>=order.size()) return std::nullopt;
    const auto& optimizer=order[*source.producer]->optimizer;
    return optimizer ? state_field_reads::declared_read(flow,*optimizer,source) : std::nullopt;
  };
  auto declared=field_read(read);
  if (!declared && mode==StateRowsMode::ConsumerPrologue && read.producer && *read.producer<order.size()) {
    const auto& schema=order[*read.producer]->op.schema();
    const auto* lowering=step_plan::catalogue().find(schema.name()+"."+schema.overload_name());
    if (lowering && lowering->check=="activation")
      if (const auto* source=state_field_reads::fresh_unary_input(flow,read)) declared=field_read(*source);
  }
  std::optional<state_field_reads::Produced> writer;
  std::optional<state_field_view::View> view;
  if (declared) {writer=declared->writer;view=declared->view;}
  if (!writer) {
    const auto operand=state_rows_operand(tensor);
    if (!operand || (mode==StateRowsMode::Raw && operand->transform)) return std::nullopt;
    view=operand->view;
  }
  return StateRowsRead{read,program_stream::catalogue().select("parameter_pack",std::nullopt).needs,std::move(writer),mode,std::move(view)};
}
std::optional<StateRowsOperand> borrow_state_rows_read(const StateRowsRead& request,const at::Tensor& tensor) {
  TORCH_CHECK(tensor_view_matches(tensor,request.read.view),"state row logical input changed after declaration");
  auto operand=state_rows_operand(tensor);
  if (!operand || (request.mode==StateRowsMode::Raw && operand->transform)) return std::nullopt;
  TORCH_CHECK(request.view.has_value()==operand->view.has_value() &&
              (!request.view || request.view->same(*operand->view)),"state row source view differs from its declaration");
  if (request.writer)
    TORCH_CHECK(operand->field->field==request.writer->field &&
                state_field_reads::same_order(request.writer->order,operand->field->order),
                "optimizer field format differs from its declared writer");
  return operand;
}

// These rows are private intermediates of this consumer's declared prefix.
// They never replace the field's stamped interleaved authority or CPU reader.
struct StateRowsInput {
  struct Batch {
    state_rows::Window recipe;
    size_t controls_offset;  // bytes into merged_controls
  };
  StateRowsOperand source;
  std::shared_ptr<Conv3x3wPacked> rows, staging, scratch, merged_controls;
  std::vector<Batch> batches;
  size_t init_stream = 0, gather_stream = 0, finish_stream = 0;

  StateRowsInput(StateRowsOperand operand,const Grid& grid,int64_t channels,
                 std::optional<state_field_mapping::Read> mapping=std::nullopt)
      : source(std::move(operand)), rows(grid.out(grid.m_total,channels)),
        staging(adam_engine::own_buffer(32*state_rows::kValues*2)) {
    const state_rows::Geometry geometry(grid.B,channels,grid.H,grid.W,grid.read_rows);
    if (!mapping && source.view) mapping=*source.view;
    TORCH_CHECK(geometry.values==uint64_t(mapping ? state_field_mapping::values(*mapping) : source.field->values) &&
                (!mapping || state_field_mapping::source(*mapping).root_values==source.field->values) && rows->bytes==geometry.words*2,
                "state rows differ from their declared consumer extent");
    std::vector<state_rows::Window> recipes;
    for (size_t block=0;block<geometry.blocks;++block) {
      // Bound: one state tile per row-block of the stage geometry (planner
      // metadata, no streams).
      const size_t start=block*geometry.block_words/state_rows::kValues;
      const size_t end=(block*geometry.block_words+(geometry.wp+1+size_t(grid.m_total))*geometry.stride+
                        state_rows::kValues-1)/state_rows::kValues;
      // The existing allocator clears unused group tails. Convert the image
      // and its borders, not all of that padding on every consumer replay.
      for (size_t first=start;first<end;first+=32)
        recipes.emplace_back(geometry,source.field->field,source.field->order,first,std::min<size_t>(32,end-first),mapping);
    }
    // Bound: one stream per op phase (init, gather, finish); every batch
    // replays inside its phase's resident template (same legs, patched
    // absolute addresses). Batches tile the state in ceil(tiles / kCores):
    // one tile per AIE core per dispatch (adam_layout::kCores).
    constexpr size_t kControlsPerBatch = 32*state_rows::kControlWords*sizeof(uint16_t);
    merged_controls = adam_engine::own_buffer(recipes.size()*kControlsPerBatch);
    // Phases run batch after batch, so phases separated into streams need
    // disjoint scratch regions (partitioned, one batch slot each).
    scratch = adam_engine::own_buffer(recipes.size()*33*state_rows::kInputWords*2);
    for (size_t b=0;b<recipes.size();++b) {
      TORCH_CHECK(recipes[b].controls.size()*sizeof(uint16_t)==kControlsPerBatch,
                  "state row batch controls exceed their bounded frames");
      std::memcpy(static_cast<char*>(merged_controls->ptr)+b*kControlsPerBatch,
                  recipes[b].controls.data(),kControlsPerBatch);
      batches.push_back({std::move(recipes[b]),b*kControlsPerBatch});
    }
    TORCH_CHECK(shim_bo_sync_to_device(merged_controls->bo)==0,"failed to sync state row controls: ",shim_last_error());
  }
  void lower(StreamList& entries) {
    // Bound: one parameter_pack stream per op phase, not per batch phase.
    // Every batch replays inside its phase's template; the per-batch trip
    // count is ceil(tiles / kCores), a named hardware bound.
    if (batches.empty()) return;
    const auto shared=batches[0].recipe.args(state_rows::Initialize{});
    std::string list;
    for (const auto& batch:batches)
      list+=std::to_string(batch.recipe.first)+","+std::to_string(batch.recipe.count)+";";
    list.pop_back();
    const auto base=size_t(source.field->first)*state_rows::kInputWords*2;
    const auto key=std::string("parameter_pack_")+batches[0].recipe.key(state_rows::Initialize{});
    const auto suffix="_n"+std::to_string(batches.size())+"_f"+std::to_string(batches[0].recipe.first)+
        "_e"+std::to_string(batches.back().recipe.first+batches.back().recipe.count)+
        "_s"+std::to_string(base);
    for (const auto phase : {"init","gather","finish"}) {
      const auto args=shared+" --batched-row-batches "+list+" --batched-row-base "+std::to_string(base)+
          " --batched-row-stream-phase "+phase;
      const auto stream_key=key+"_batched_"+phase+suffix;
      if (!strcmp(phase,"init")) init_stream=entries.size();
      else if (!strcmp(phase,"gather")) gather_stream=entries.size();
      else finish_stream=entries.size();
      entries.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",stream_key),args,{}});
    }
  }
  void bind(std::vector<Targets>& targets) const {
    TORCH_CHECK(state_rows_operand_current(source),"state field changed before its row conversion");
    if (batches.empty()) return;
    const auto& state=*source.field->state;
    // Roles bound once at BO base zero; the replay emitter patches absolute
    // offsets per batch (region 1 of port 2 is the rows plane).
    const Targets binding={{0,{{state.bo,0}}},{1,{{merged_controls->bo,0}}},
                           {2,{{staging->bo,0},{rows->bo,0}}},{3,{{scratch->bo,0}}}};
    targets.at(init_stream)=binding;
    targets.at(gather_stream)=binding;
    targets.at(finish_stream)=binding;
  }
};

// Keep read authority and its private conversion in one operand owner through
// declaration, lowering and binding. Neither family publishes a tensor sidecar.
struct StateRowsSource {
  gradient_source::Read argument;
  StateRowsRead declaration;
  std::optional<StateRowsInput> prepared;

  void lower(StreamList& stream) { if (prepared) prepared->lower(stream); }
  void bind(std::vector<Targets>& targets) const { if (prepared) prepared->bind(targets); }
};

struct RawRowsRead {
  step_graph::Read read;
  size_t producer;
  std::vector<raw_gradient_layout::Source> roots;
  std::optional<state_field_view::View> view;
  program_partition::Requirement needs;
};
std::vector<raw_gradient_layout::Source> describe_raw_sources(const dw_execution::Recipe& recipe) {
  std::vector<dw_execution::Recipe> alternatives{recipe};
  if(const auto* transformed=std::get_if<dw_execution::Transformed>(&recipe)) {
    // Let flat_output select each existing variant's own projection. Padded
    // FourTap has its own phase stride; stem is not the primary Column map.
    if(transformed->padded) {
      auto candidate=*transformed;
      candidate.primary=*candidate.padded;candidate.padded.reset();
      alternatives.emplace_back(std::move(candidate));
    }
    if(transformed->stem) {
      auto candidate=*transformed;
      candidate.primary=dw_execution::UnsupportedGeometry{};candidate.padded.reset();
      alternatives.emplace_back(std::move(candidate));
    }
  }
  std::vector<raw_gradient_layout::Source> sources;
  for(const auto& alternative:alternatives) {
    const auto& recipe=alternative;
  const auto weight=std::visit([](const auto& value) {
    using T=std::decay_t<decltype(value)>;
    if constexpr(std::is_same_v<T,dw_execution::Transformed>) return value.operands.request.weight;
    else return value.request.weight;
  },recipe);
  const auto projection=dw_execution::flat_output(recipe,weight);
  if(!projection) continue;
  const auto append=[&](const dw_execution::Native& geometry) {
    const auto& plan=geometry.work.recipe;
    if(!projection->matches(plan)) return;
    const size_t count=size_t((plan.stride2 ? plan.chunks/4 : (plan.chunks+1)/2)*((plan.cochunks+1)/2));
    std::vector<dw_output_layout::Pass> passes;
    for(size_t i=0;i<count;++i) passes.push_back(XdnaConv3x3wDwRuntime::describe_output_pass(plan,i));
    raw_gradient_layout::Source candidate{*projection,plan,std::move(passes),count*XdnaConv3x3wDwRuntime::kPassBytes};
    if(std::none_of(sources.begin(),sources.end(),[&](const auto& previous) {
      return previous.descriptor()==candidate.descriptor();
    })) sources.push_back(std::move(candidate));
  };
  if(const auto* native=std::get_if<dw_execution::Native>(&recipe)) append(*native);
  else if(const auto* pixel=std::get_if<dw_execution::Pixel>(&recipe)) append(dw_execution::Native{pixel->request,pixel->work});
  else {
    const auto& transformed=std::get<dw_execution::Transformed>(recipe);
    for(const auto* geometry:{&transformed.primary,transformed.stem ? &*transformed.stem : nullptr,
                             transformed.padded ? &*transformed.padded : nullptr})
      if(const auto* native=geometry ? std::get_if<dw_execution::Native>(geometry) : nullptr) append(*native);
  }
  }
  return sources;
}
std::optional<RawRowsRead> describe_raw_rows_read(const Grid& grid,const step_graph::Dataflow& flow,
    const std::vector<std::shared_ptr<DeferredNode>>& order,const step_graph::Read& read) {
  if(read.view.sizes.size()!=4 || read.view.sizes[0]!=grid.B || read.view.sizes[2]!=grid.H || read.view.sizes[3]!=grid.W)
    return std::nullopt;
  if(!read.producer || *read.producer>=order.size()) return std::nullopt;
  const auto& producer=*order[*read.producer];
  const auto& schema=producer.op.schema();
  const auto* lowering=step_plan::catalogue().find(schema.name()+"."+schema.overload_name());
  if(!lowering || lowering->deferred_batch!="dw" || !lowering->deferred_output ||
     flow.output(read)!=lowering->deferred_output || !producer.dw_recipe) return std::nullopt;
  const auto* write=flow.output_write(read);
  if(!write || !step_graph::contiguous(write->view) || write->view.offset<0 ||
     read.view.dtype!="BFloat16" || !read.view.xdna) return std::nullopt;
  auto sources=describe_raw_sources(*producer.dw_recipe);
  if(sources.empty()) return std::nullopt;
  const auto values=sources.front().values;
  TORCH_CHECK(std::all_of(sources.begin(),sources.end(),[&](const auto& source){return source.values==values;}),
              "raw dW alternatives disagree on their original logical root");
  try {
    const state_field_view::View owner{values,0,write->view.sizes,write->view.strides};
    if(!owner.identity() || read.view.offset<write->view.offset) return std::nullopt;
    state_field_view::View view{values,read.view.offset-write->view.offset,read.view.sizes,read.view.strides};
    std::optional<state_field_view::View> projection;
    if(!view.identity()) projection=std::move(view);
    return RawRowsRead{read,*read.producer,std::move(sources),std::move(projection),
                      program_stream::catalogue().select("parameter_pack",std::nullopt).needs};
  } catch(const std::invalid_argument&) {return std::nullopt;}
    catch(const std::overflow_error&) {return std::nullopt;}
}
struct RawRowsInput {
  struct Batch {
    raw_gradient_layout::Window recipe;
    size_t controls_offset;  // bytes into merged_controls
  };
  adam_engine::RawDwOperand source;
  std::shared_ptr<Conv3x3wPacked> rows,staging,scratch,merged_controls;
  std::vector<Batch> batches;
  size_t init_stream = 0, gather_stream = 0, finish_stream = 0;
  size_t state_base = 0;
  RawRowsInput(adam_engine::RawDwOperand operand,const RawRowsRead& declaration,
               const raw_gradient_layout::Source& declared,const Grid& grid,int64_t channels)
      :source(std::move(operand)),rows(grid.out(grid.m_total,channels)),
       staging(adam_engine::own_buffer(32*state_rows::kValues*2)) {
    const auto& raw=adam_engine::complete_raw_dw_read(source);
    const auto& plan=*source.value->plan;
    state_base=raw.offset;
    TORCH_CHECK(raw.buffer && raw.offset<=raw.buffer->bytes &&
                raw.passes<=(raw.buffer->bytes-raw.offset)/XdnaConv3x3wDwRuntime::kPassBytes,
                "published raw dW job slice exceeds its owner");
    // Extent is this immutable job slice, never the unused tail of a batch BO.
    std::vector<dw_output_layout::Pass> passes;
    for(size_t i=0;i<raw.passes;++i) passes.push_back(XdnaConv3x3wDwRuntime::describe_output_pass(plan,i));
    raw_gradient_layout::Source actual{source.value->gradient,plan,std::move(passes),raw.passes*XdnaConv3x3wDwRuntime::kPassBytes};
    TORCH_CHECK(actual.descriptor()==declared.descriptor(),"raw dW source differs from its declared producer");
    const state_rows::Geometry geometry(grid.B,channels,grid.H,grid.W,grid.read_rows);
    TORCH_CHECK(rows->bytes==geometry.words*2,"raw dW destination differs from its canonical row declaration");
    std::vector<raw_gradient_layout::Window> recipes;
    for(size_t block=0;block<geometry.blocks;++block) {
      // Bound: one state tile per row-block of the stage geometry (planner
      // metadata, no streams).
      const size_t start=block*geometry.block_words/state_rows::kValues;
      const size_t end=(block*geometry.block_words+(geometry.wp+1+size_t(grid.m_total))*geometry.stride+
                        state_rows::kValues-1)/state_rows::kValues;
      for(size_t first=start;first<end;first+=32)
        recipes.emplace_back(actual,declaration.view,geometry,first,std::min<size_t>(32,end-first));
    }
    // Bound: one stream per op phase (init, gather, finish); every batch
    // replays inside its phase's resident template (same legs, patched
    // absolute addresses). Batches tile the state in ceil(tiles / kCores):
    // one tile per AIE core per dispatch (adam_layout::kCores).
    constexpr size_t kControlsPerBatch = 32*state_rows::kControlWords*sizeof(uint16_t);
    merged_controls = adam_engine::own_buffer(recipes.size()*kControlsPerBatch);
    scratch = adam_engine::own_buffer(recipes.size()*33*state_rows::kInputWords*2);
    for (size_t b=0;b<recipes.size();++b) {
      TORCH_CHECK(recipes[b].controls.size()*sizeof(uint16_t)==kControlsPerBatch,
                  "raw row batch controls exceed their bounded frames");
      std::memcpy(static_cast<char*>(merged_controls->ptr)+b*kControlsPerBatch,
                  recipes[b].controls.data(),kControlsPerBatch);
      batches.push_back({std::move(recipes[b]),b*kControlsPerBatch});
    }
    TORCH_CHECK(shim_bo_sync_to_device(merged_controls->bo)==0,"failed to sync raw row controls: ",shim_last_error());
  }
  void lower(StreamList& entries) {
    // Bound: one parameter_pack stream per op phase, not per batch phase.
    // Every batch replays inside its phase's template; the per-batch trip
    // count is ceil(tiles / kCores), a named hardware bound.
    if (batches.empty()) return;
    const auto shared=batches[0].recipe.args(state_rows::Initialize{});
    std::string list;
    for (const auto& batch:batches)
      list+=std::to_string(batch.recipe.first)+","+std::to_string(batch.recipe.count)+";";
    list.pop_back();
    const auto base=state_base;
    const auto key=std::string("parameter_pack_")+batches[0].recipe.key(state_rows::Initialize{});
    const auto suffix="_n"+std::to_string(batches.size())+"_f"+std::to_string(batches[0].recipe.first)+
        "_e"+std::to_string(batches.back().recipe.first+batches.back().recipe.count)+
        "_s"+std::to_string(base);
    for (const auto phase : {"init","gather","finish"}) {
      const auto args=shared+" --batched-row-batches "+list+" --batched-row-base "+std::to_string(base)+
          " --batched-row-stream-phase "+phase;
      const auto stream_key=key+"_batched_"+phase+suffix;
      if (!strcmp(phase,"init")) init_stream=entries.size();
      else if (!strcmp(phase,"gather")) gather_stream=entries.size();
      else finish_stream=entries.size();
      entries.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",stream_key),args,{}});
    }
  }
  void bind(std::vector<Targets>& targets) const {
    TORCH_CHECK(adam_engine::raw_dw_operand_current(source),"raw dW read changed before binding its prefix");
    if (batches.empty()) return;
    const auto& raw=source.value->rows->rows();
    const auto& buffer=*raw.buffer;
    // Roles bound once at BO base zero; the replay emitter patches absolute
    // offsets per batch (region 1 of port 2 is the rows plane).
    const Targets binding={{0,{{buffer.bo,0}}},{1,{{merged_controls->bo,0}}},
                           {2,{{staging->bo,0},{rows->bo,0}}},{3,{{scratch->bo,0}}}};
    targets.at(init_stream)=binding;
    targets.at(gather_stream)=binding;
    targets.at(finish_stream)=binding;
  }
};
struct RawRowsSource {
  RawRowsRead declaration;
  std::optional<RawRowsInput> prepared;
  void prepare(const at::Tensor& tensor,const Grid& grid,int64_t channels,
               const std::vector<std::shared_ptr<DeferredNode>>& order,std::optional<size_t> event) {
    TORCH_CHECK(event && declaration.producer<*event && order.at(declaration.producer)->done,
                "raw dW read reached its declared consumer deadline before registration");
    TORCH_CHECK(tensor_view_matches(tensor,declaration.read.view),"raw dW tensor view changed before its prefix");
    for(const auto& alternative:declaration.roots) {
      auto operand=adam_engine::bind_raw_dw_read(tensor,alternative.gradient,order.at(declaration.producer)->seq);
      if(!operand) continue;
      const auto& plan=*operand->value->plan;
      std::vector<dw_output_layout::Pass> passes;
      for(size_t i=0;i<plan.passes.size();++i) passes.push_back(XdnaConv3x3wDwRuntime::describe_output_pass(plan,i));
      const raw_gradient_layout::Source actual{operand->value->gradient,plan,std::move(passes),
                                              plan.passes.size()*XdnaConv3x3wDwRuntime::kPassBytes};
      if(actual.descriptor()!=alternative.descriptor()) continue;
      if(!prepared) prepared.emplace(std::move(*operand),declaration,alternative,grid,channels);
      return;
    }
    TORCH_CHECK(false,"raw dW consumer lost its declared source/projection/version");
  }
  // The schedule supports a late run count, not an optional missing source.
  // A selected raw declaration must have bound/completed its exact producer.
  void lower(StreamList& stream) {
    TORCH_CHECK(prepared,"raw dW prefix lowered before source preparation");
    prepared->lower(stream);
  }
  void bind(std::vector<Targets>& targets) const {
    TORCH_CHECK(prepared,"raw dW prefix bound before source preparation");
    prepared->bind(targets);
  }
};

struct RowProjection {
  row_input_projection::Read read;
  window_inputs::OutputBuffer output;
  std::shared_ptr<Conv3x3wPacked> rows;
  std::vector<ProjectionTile> tiles;
  int64_t width() const { return std::max<int64_t>(128,Grid::pad(read.channels)); }
};
RowProjection describe_projection(row_input_projection::Read read,const Grid& grid) {
  auto tiles=row_input_projection::input_tiles(read,grid.conv_groups(128),program_stream::catalogue());
  auto output=grid.output_plan(grid.conv_groups(128)*2048,std::max<int64_t>(128,Grid::pad(read.channels)));
  TORCH_CHECK(output.blocks==tiles.size(),"projected output plane count mismatch");
  RowProjection projection{std::move(read),std::move(output),{}, {}};
  projection.tiles.reserve(tiles.size());
  for (auto& tile:tiles) projection.tiles.push_back({std::move(tile.read),std::move(tile.work),{},{},{},{}});
  return projection;
}
bool bind_projection_input(RowProjection& projection,const OutsideSource& parent) {
  if (parent.seg) return false;
  for (const auto& part:projection.tiles) {
    const auto tile=row_input_projection::source_tile(part.read);
    if (!tile || size_t(tile->block+bool(tile->next_channels))>=parent.at.size()) return false;
  }
  TORCH_CHECK(projection.rows,"projected input rows are not allocated");
  for (auto& part:projection.tiles) {
    const auto tile=row_input_projection::source_tile(part.read).value();
    OutsideSource selected=parent;
    selected.at={parent.at.at(size_t(tile.block))};
    if (tile.next_channels) selected.at.push_back(parent.at.at(size_t(tile.block+1)));
    part.descriptor=window_stream::describe(part.work.recipe,{parent.rs,1},tile.next_channels ? parent.rs : 0);
    part.input=std::move(selected);
  }
  return true;
}
// Group projection tiles with identical stream descriptors so one template
// replays per group; each replayed wave binds exactly what the per-tile
// stream it replaces bound. Identical runs share one template; a partial
// tail or an unaligned span forms its own group (constant: at most the
// binding layouts times two chunk widths).
inline std::vector<std::vector<size_t>> projection_replay_groups(const std::vector<ProjectionTile>& tiles) {
  std::vector<std::vector<size_t>> groups;
  for (size_t i = 0; i < tiles.size(); ++i) {
    TORCH_CHECK(tiles[i].descriptor, "projected tile has no bound descriptor");
    const auto key = tiles[i].descriptor->key();
    bool placed = false;
    for (auto& group : groups)
      if (tiles[group[0]].descriptor->key() == key) { group.push_back(i); placed = true; break; }
    if (!placed) groups.push_back({i});
  }
  return groups;
}
// Per-64-channel narrow plans widen into ONE per-output plan: several
// 128-value frames of one loss stream and every source block gathered
// through per-block bases of one bound source allocation
// (bn_gradient_plan::widen_narrow_plans names the bounds).
using bn_gradient_plan::widen_narrow_plans;
void lower_projection(RowProjection& projection,StreamList& streams) {
  // One replayed template per identical-descriptor group (two or more
  // tiles); a single tile stays a single direct stream. No per-block
  // fan-out: every tile-varying port is banked (bind_projection_output).
  for (const auto& group : projection_replay_groups(projection.tiles)) {
    auto replay = *projection.tiles[group[0]].descriptor;
    if (group.size() >= 2) replay.block_replay = int64_t(group.size());
    for (size_t index : group) projection.tiles[index].stream_index = streams.size();
    add_stream(streams, replay);
  }
}
void bind_projection_output(const RowProjection& projection,const Grid& grid,std::vector<Targets>& targets) {
  // One replayed stream per identical-descriptor group: bind the first
  // tile's views, bank every tile's views. No per-tile fan-out.
  for (const auto& group : projection_replay_groups(projection.tiles)) {
    TORCH_CHECK(!group.empty(), "replayed projection group has no tiles");
    const auto& first = projection.tiles[group[0]];
    auto& target = targets.at(first.stream_index.value());
    const auto& first_sources = first.input.value().at;
    target[0] = {first_sources.at(0)};
    if (first_sources.size() == 2) target[3] = {first_sources.at(1)};
    target[1] = {{first.packet->bo, 0}};
    target[2] = {grid.block(projection.rows, projection.width(), int64_t(group[0]), true)};
    if (group.size() < 2) continue;
    std::vector<std::vector<Target>> x_b, b_b, c_b, xe_b;
    for (size_t block : group) {
      const auto& tile = projection.tiles[block];
      const auto& sources = tile.input.value().at;
      TORCH_CHECK(sources.size() == first_sources.size(),
                  "replayed projection group needs one input layout per tile");
      x_b.push_back({sources.at(0)});
      b_b.push_back({Target{tile.packet->bo, 0}});
      c_b.push_back({grid.block(projection.rows, projection.width(), int64_t(block), true)});
      if (sources.size() == 2) xe_b.push_back({sources.at(1)});
    }
    TORCH_CHECK(xe_b.empty() || xe_b.size() == group.size(),
                "replayed projection group needs uniform second inputs");
    bank_replay_port(target, 0, x_b);
    bank_replay_port(target, 1, b_b);
    bank_replay_port(target, 2, c_b);
    if (!xe_b.empty()) bank_replay_port(target, 3, xe_b);
  }
}

struct BoundaryProjection {
  row_input_projection::Boundary parent;
  RowProjection format;
};
struct ReadyRowSource {
  row_input_projection::Boundary parent;
  step_graph::Tensor view;
};
std::optional<ReadyRowSource> describe_ready_row_source(const Grid* grid,
    const std::vector<std::shared_ptr<DeferredNode>>& order,size_t reader,const step_graph::Read& read) {
  if (read.producer || read.view.pending || !read.argument.elements.empty()) return std::nullopt;
  torch::jit::Stack arguments;
  if (order.at(reader)->done || !node_arguments(*order.at(reader),arguments)) return std::nullopt;
  const auto& tensor=adam_engine::tensor_argument_at(read.argument,arguments,0);
  if (tensor.is_neg() || tensor.is_conj() || !tensor_view_matches(tensor,read.view)) return std::nullopt;
  auto snapshot=capture_row_storage(tensor.storage().unsafeGetStorageImpl());
  if (!snapshot) return std::nullopt;
  auto parent=snapshot->view;
  parent.sid=read.view.sid;
  if (parent.sizes.size()!=4 || parent.offset!=0 || !step_graph::contiguous(parent) ||
      !parent.xdna || parent.dtype!="BFloat16") return std::nullopt;
  const auto stride=snapshot->rows.row_stride;
  if ((stride!=64 && stride!=128) || parent.sizes[1]<=0) return std::nullopt;
  const int64_t blocks=(parent.sizes[1]-1)/stride+1;
  if (blocks>std::numeric_limits<int64_t>::max()/stride) return std::nullopt;
  const int64_t channels=blocks*stride;
  if (stride==64 && blocks!=1) return std::nullopt;
  if (grid) {
    if (!grid->row_offset(snapshot->rows,channels,0,0) ||
        !grid->row_offset(snapshot->rows,channels,0,blocks-1)) return std::nullopt;
  } else {
    const auto point=row_scalar_read::project(read.view,parent);
    const auto layout=describe_row_storage(snapshot->rows);
    if (!point || !layout || !row_scalar_read::byte_offset(*point,*layout)) return std::nullopt;
  }
  row_input_projection::Boundary boundary{{reader,read.argument.index},snapshot->version,channels};
  return ReadyRowSource{std::move(boundary),std::move(parent)};
}
std::optional<ReadyRowSource> describe_ready_row_source(const Grid& grid,
    const std::vector<std::shared_ptr<DeferredNode>>& order,size_t reader,const step_graph::Read& read) {
  return describe_ready_row_source(&grid,order,reader,read);
}
struct ReadyCopyTargets {
  row_initialization::ReadyParents parents;
  std::shared_ptr<const step_graph::Dataflow> provenance;
};
// Inspect only actual boundary reads, outside the plan cache lock. The same
// immutable trace then drives planning, so this is not another writer ledger.
ReadyCopyTargets describe_ready_copy_targets(const step_graph::Graph& graph,
    const std::vector<std::shared_ptr<DeferredNode>>& order,const channel_writes::Catalogue& writes) {
  ReadyCopyTargets result;
  const auto copy_rule=[&](const step_graph::Node& node) -> const channel_writes::Copy* {
    const auto rule=writes.find(node.op);
    return rule==writes.end() ? nullptr : std::get_if<channel_writes::Copy>(&rule->second);
  };
  if (!std::any_of(graph.begin(),graph.end(),[&](const auto& node){return copy_rule(node)!=nullptr;})) return result;
  result.provenance=std::make_shared<const step_graph::Dataflow>(step_graph::trace(graph));
  for (size_t node=0;node<graph.size();++node) {
    const auto* rule=copy_rule(graph[node]);
    const auto* target=rule ? result.provenance->read(node,rule->target.index,rule->target.elements) : nullptr;
    const auto* source=rule ? result.provenance->read(node,rule->source.index,rule->source.elements) : nullptr;
    if (target && source && target->view.sizes.size()!=4 && !source->producer) {
      const auto geometry=channel_writes::reshape_witness(*result.provenance,target->view);
      if (geometry) {
        const auto& shape=geometry->sizes;
        const auto parent=describe_ready_row_source(Grid{shape[0],shape[2],shape[3]},order,node,*source);
        if (parent && parent->view.sizes==shape && channel_writes::whole_reshape(source->view,parent->view))
          result.parents.emplace(parent->parent.source,parent->view);
      }
    }
    const auto* read=target;
    if (!read || read->producer || read->view.pending || !read->argument.elements.empty() ||
        !channel_writes::dense_planes(read->view) || row_initialization::whole_target(*result.provenance,node,rule->target)) continue;
    const auto& shape=read->view.sizes;
    const auto parent=describe_ready_row_source(Grid{shape[0],shape[2],shape[3]},order,node,*read);
    if (parent && row_initialization::whole_image(parent->view) && channel_writes::channel_offset(read->view,parent->view))
      result.parents.emplace(parent->parent.source,parent->view);
  }
  return result;
}
std::optional<BoundaryProjection> describe_boundary_projection(const Grid& grid,const step_graph::Dataflow& provenance,
    const std::vector<std::shared_ptr<DeferredNode>>& order,size_t reader,const step_graph::Read& read) {
  auto source=describe_ready_row_source(grid,order,reader,read);
  if (!source) return std::nullopt;
  auto logical=row_input_projection::project_read(provenance,reader,read.argument.index,source->view);
  if (!logical) return std::nullopt;
  return BoundaryProjection{std::move(source->parent),describe_projection(std::move(*logical),grid)};
}
void require_boundary_rows(SavedSources& values,const row_input_projection::Boundary& boundary,
    const step_graph::Tensor& parent,size_t consumer,const std::vector<std::shared_ptr<DeferredNode>>& order,
    bool fresh=false) {
  if (values.recording) {
    values.recording->boundaries.emplace_back(boundary.source,parent);
    return;
  }
  values.require(boundary.source,consumer);
  if (values.find(boundary.source)) return;
  torch::jit::Stack arguments;
  const auto& node=*order.at(boundary.source.node);
  if (node.done || !node_arguments(node,arguments)) return;
  const auto& tensor=adam_engine::tensor_argument_at({boundary.source.argument,{}},arguments,0);
  auto rows=capture_row_storage(tensor.storage().unsafeGetStorageImpl());
  if (rows && (fresh || row_input_projection::same_version(boundary,rows->version)) && row_declarations::same_view(rows->view,parent))
    values.publish(boundary.source,SavedSource{std::move(*rows)});
}

std::optional<at::Tensor> read_published_scalar(const at::Tensor& tensor,const row_scalar_read::Point& point,
                                               const PublishedRowSource& rows) {
  if(!tensor_view_matches(tensor,point.view) || !row_declarations::same_view(rows.view,point.parent) ||
      !published_rows_current(tensor,rows))return std::nullopt;
  const auto layout=describe_row_storage(rows.rows);
  const auto offset=layout ? row_scalar_read::byte_offset(point,*layout) : std::nullopt;
  auto* buffer=rows.rows.npu;
  if(!offset || !buffer || !buffer->bo || *offset>buffer->bytes || sizeof(uint16_t)>buffer->bytes-*offset)return std::nullopt;
  // Readback owns one cache line, not a host copy of the complete parent.
  const size_t first=*offset/64*64,bytes=std::min<size_t>(64,buffer->bytes-first);
  auto* line=buffer->sub(first,bytes);
  uint16_t bits=0;
  TORCH_CHECK(shim_bo_sync_from_device(line)==0 && shim_bo_read(line,&bits,sizeof(bits),*offset-first)==0,
              "scalar row read failed: ",shim_last_error());
  if(!published_rows_current(tensor,rows))return std::nullopt;
  auto scalar=at::empty(std::vector<int64_t>(size_t(tensor.dim()),1),tensor.options().device(at::kCPU));
  scalar.data_ptr<c10::BFloat16>()->x=bits;
  g_published_row_bindings.fetch_add(1,std::memory_order_relaxed);
  return scalar;
}

struct ExecBase {
  const std::vector<std::shared_ptr<DeferredNode>>& order;
  const size_t n_st;
  const ExecutorContract& contract;
  const std::shared_ptr<const step_graph::Dataflow> provenance;
  std::shared_ptr<parameter_layout::Demands> packing;
  // Requirements, not ready packed values. Whole-source admission remains at use.
  std::vector<std::vector<parameter_layout::Request>> parameter_layouts;
  // Optional completed-root coefficient prefixes, declared before image
  // selection. These are indexes into the same consumer-owned demand scope.
  std::vector<std::pair<size_t,size_t>> parameter_field_requests;
  SavedSources* saved_sources = nullptr;
  const std::vector<std::unordered_set<int64_t>>* host_producers = nullptr;
  bool producer_fell_back(const step_graph::Read& read) const {
    return host_producers && read.producer && host_producers->at(*read.producer).count(read.view.sid);
  }
  size_t saved_consumer = 0;
  std::optional<size_t> read_event;
  HostInputs host;
  StreamList stream;
  std::vector<StreamList> geometry_streams;  // typed descriptors, no buffer targets
  std::vector<std::optional<WindowStream>> upsample_geometry;  // the declared upsample window, for replay
  std::vector<program_stream::ScheduledKernel> program_stages;  // kernel order, known before source data
  // Per declared kernel. Consecutive streams on one image share a submission,
  // and every stream ends with a full worker barrier, so any kernel can cut.
  std::vector<std::shared_ptr<const SelectedProgram>> selected_kernels;
  struct Segment { ChainProgram* program; size_t first, count; };
  std::vector<Segment> segments;
  std::vector<Targets> targets;
  ChainProgram* prog = nullptr;
  std::optional<ScopedMappedCpu> phase;
  std::shared_ptr<Conv3x3wPacked> scratch;

  ExecBase(const std::vector<std::shared_ptr<DeferredNode>>& o, size_t stages, const ExecutorContract& spec,
           std::shared_ptr<const step_graph::Dataflow> provenance)
      : order(o), n_st(stages), contract(spec), provenance(std::move(provenance)), parameter_layouts(stages), geometry_streams(stages), upsample_geometry(stages) {
    TORCH_CHECK(this->provenance, "prepared execution needs graph provenance");
  }
  // Stage-slot references point into this object. Move only its unique owner.
  ExecBase(const ExecBase&) = delete;
  ExecBase& operator=(const ExecBase&) = delete;
  virtual ~ExecBase() { finish_saved_sources(); }
  void request_parameter_layout(const parameter_layout::Request& request, const at::Tensor& weight) {
    const auto* declared = chain_match::tensor_arg(*order.at(size_t(request.weight.reader)), size_t(request.weight.operand));
    TORCH_CHECK(declared && declared->is_same(weight), "parameter packing does not match its declared weight read");
    TORCH_CHECK(packing, "parameter packing has no invocation demand scope");
    packing->record(request);
    adam_engine::request_layout(weight, request);
  }
  void declare_parameter_field_prefixes() {
    parameter_field_requests.clear();
    for(size_t stage=0;stage<parameter_layouts.size();++stage)
      for(size_t index=0;index<parameter_layouts[stage].size();++index) {
        const auto& read=parameter_layouts[stage][index].value;
        const auto& view=read.view;
        if(!view.xdna || view.dtype!="BFloat16" || view.offset || !step_graph::contiguous(view))continue;
        if(parameter_pack::original_shape(view.sizes.size(),[&](size_t d){return view.sizes[d];}))
          parameter_field_requests.emplace_back(stage,index);
      }
  }
  step_schedule::Kernels parameter_field_kernels() const {
    step_schedule::Kernels result;
    for(size_t i=0;i<parameter_field_requests.size();++i)
      result.emplace_back(program_stream::catalogue().select("parameter_pack",std::nullopt).needs,true);
    return result;
  }
  bool prepare_parameter_fields() {
    for(size_t index=0;index<parameter_field_requests.size();++index) {
      const auto [stage,at]=parameter_field_requests[index];
      const auto& request=parameter_layouts[stage][at];
      const auto* weight=chain_match::tensor_arg(*order.at(size_t(request.weight.reader)),size_t(request.weight.operand));
      TORCH_CHECK(weight && tensor_view_matches(*weight,request.value.view),
          "parameter pack: the declared weight view changed before binding");
      if(request.value.producer) {
        const auto producer=std::find_if(order.begin(),order.end(),[&](const auto& node){return node->seq==*request.value.producer;});
        if(producer==order.end() || !(*producer)->done)return skip("weight field producer has not completed at its declared read");
      }
      request_parameter_layout(request,*weight);
      const bool dx=std::holds_alternative<parameter_layout::Dx>(request.packing);
      const auto slot=dx ? std::get<parameter_layout::Dx>(request.packing).slot : 10;
      const auto stride=std::visit([](const auto& value){return value.stride2;},request.packing);
      const auto projection=std::visit([](const auto& value){return value.projection;},request.packing);
      // Existing real native/mapped formats retain precedence; an old context
      // is never activated or stamped current merely to obtain its buffers.
      if(npu_adam_current(*weight,dx,slot,stride,0,projection))continue;
      adam_engine::prepare_completed_parameter_field(*weight,request.packing,selected_kernels.at(index));
    }
    return true;
  }
  void bind_parameter_versions() {
    for (auto& requests : parameter_layouts)
      for (auto& request : requests)
        if (request.value.producer) request.value.producer = order.at(*request.value.producer)->seq;
  }
  virtual bool prepare_metadata() = 0;
  virtual bool sources_ready() const { return true; }
  virtual bool run() = 0;
  virtual step_schedule::Kernels declared_kernels() const {
    auto kernels=parameter_field_kernels();
    kernels.insert(kernels.end(),program_stages.begin(),program_stages.end());
    return kernels;
  }
  virtual void declare_input_formats(row_declarations::Table&) const {}
  virtual void declare_values(row_declarations::Table& values) const = 0;
  // Project handoffs only after every producer has declared its output layout.
  virtual void plan_row_handoffs(const row_declarations::Table&) {}
  // Snapshot only the geometry members produced by plan_row_handoffs, before
  // runtime binding. The replay closure does not capture the executor or order.
  using RowRecipe = std::function<void(ExecBase&)>;
  template<class Exec, class... Member>
  static RowRecipe row_recipe(const Exec& exec, Member Exec::*... member) {
    return [members=std::tuple{member...}, geometry=std::tuple{exec.*member...}, stages=exec.program_stages](ExecBase& base) {
      base.program_stages=stages;
      auto& bound=static_cast<Exec&>(base);
      [&]<size_t... I>(std::index_sequence<I...>) {
        ((bound.*std::get<I>(members)=std::get<I>(geometry)),...);
      }(std::index_sequence_for<Member...>{});
    };
  }
  virtual RowRecipe snapshot_row_recipe() { return {}; }
  virtual void rebind_row_versions() {}
  void read_boundary_version(row_input_projection::Boundary& parent) const {
    parent.version=unbound_row_stamp();
    torch::jit::Stack arguments;
    const auto& reader=*order.at(parent.source.node);
    if (reader.done || !node_arguments(reader,arguments)) return;
    const auto& tensor=adam_engine::tensor_argument_at({parent.source.argument,{}},arguments,0);
    if (tensor.defined())
      if (auto rows=capture_row_storage(tensor.storage().unsafeGetStorageImpl())) parent.version=rows->version;
  }
  virtual void require_saved_sources(SavedSources&, size_t, size_t) const {}
  void connect_saved_sources(SavedSources& values, size_t consumer, size_t event,
                             const SavedRequirements* requirements=nullptr) {
    saved_sources = &values;
    saved_consumer = consumer;
    read_event=event;
    if (!requirements) { require_saved_sources(values, consumer, event); return; }
    for (const auto& key:requirements->references) values.require(key,consumer);
    for (const auto& [key,parent]:requirements->boundaries)
      require_boundary_rows(values,{key,unbound_row_stamp(),0},parent,consumer,order,true);
  }
  SavedRequirements describe_saved_requirements(size_t consumer,size_t event) const {
    SavedRequirements recipe;
    SavedSources recorder;
    recorder.recording=&recipe;
    require_saved_sources(recorder,consumer,event);
    return recipe;
  }
  void finish_saved_sources() {
    if (saved_sources) saved_sources->complete(saved_consumer);
    saved_sources = nullptr;
  }
  std::optional<step_graph::Tensor> output_view(size_t node, size_t output,
                                               std::optional<size_t> same_view_argument = std::nullopt) const {
    const auto& source = *order.at(node);
    if (output >= source.out_meta.size()) return std::nullopt;
    const auto& meta = source.out_meta[output];
    step_graph::Tensor view;
    if (meta.alias_arg >= 0) {
      // An alias marker alone does not describe the returned view. Only an
      // explicit handler contract permits the mutable argument's exact view.
      const size_t argument = size_t(meta.alias_arg);
      if (!same_view_argument || *same_view_argument != argument) return std::nullopt;
      if (const auto* tensor = chain_match::tensor_arg(source, argument); tensor && tensor->defined()) {
        view.sizes = tensor->sizes().vec();
        view.strides = tensor->strides().vec();
        view.offset = tensor->storage_offset();
        view.dtype = c10::toString(tensor->scalar_type());
        view.xdna = tensor->device().type() == kXdnaType;
      } else {
        const auto weak = std::find_if(source.weak_writes.begin(), source.weak_writes.end(),
                                       [&](const auto& write) { return write.arg == argument; });
        if (weak == source.weak_writes.end() || weak->list || weak->views.size() != 1 || !weak->views[0].defined)
          return std::nullopt;
        const auto& saved = weak->views[0];
        view.sizes = saved.sizes;
        view.strides = saved.strides;
        view.offset = saved.offset;
        view.dtype = c10::toString(saved.dtype);
      }
    } else {
      if (!meta.defined) return std::nullopt;
      view.sizes = meta.sizes;
      view.strides = meta.strides;
      view.dtype = c10::toString(meta.dtype);
    }
    return view;
  }
  bool load_selected_stream(size_t prerequisites) {
    if (stream.empty()) return false;
    segments.clear();
    std::vector<const SelectedProgram*> owners;
    try {
      const auto assigned = program_stream::align_schedule(program_stages, stream, program_stream::catalogue());
      for (size_t i = 0; i < stream.size(); ++i) {
        const auto* owner = selected_kernels.at(parameter_field_requests.size() + prerequisites + assigned[i]).get();
        TORCH_CHECK(owner, "missing selected image for ", stream[i].key);
        if (owners.empty() || owners.back() != owner) {
          owners.push_back(owner);
          segments.push_back({nullptr, i, 0});
        }
        ++segments.back().count;
      }
    } catch (const std::exception& error) {
      TORCH_CHECK(false, "XDNA selected-stream schedule mismatch; executor=", contract.what,
                  " first=", stream.front().key, " last=", stream.back().key, ": ", error.what());
    }
    for (size_t s = 0; s < segments.size(); ++s) {
      const auto first = stream.begin() + segments[s].first;
      segments[s].program = selected_chain_program(*owners[s], std::span(first, segments[s].count));
    }
    prog = segments.front().program;
    g_selected_submissions.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  void dispatch() {
    phase.reset();
    if (segments.size() < 2) {
      chain_exec::submit(*prog, stream, targets, scratch->bo, contract.submission_label);
      return;
    }
    for (const auto& segment : segments) {
      const auto bound = targets.begin() + segment.first;
      std::vector<Targets> part(bound, bound + segment.count);
      chain_exec::submit(*segment.program, std::span(stream).subspan(segment.first, segment.count),
                         part, scratch->bo, contract.submission_label);
    }
  }
  template <class T> std::vector<T> per_stage(T v = T()) const { return std::vector<T>(n_st, v); }
  bool skip(const char* why) const {
    if (lazy_debug()) std::fprintf(stderr, "lazy %s of %zu stages not run: %s\n", contract.what, n_st, why);
    return false;
  }
  static void sync(const std::shared_ptr<Conv3x3wPacked>& bb) {
    TORCH_CHECK(shim_bo_sync_to_device(bb->bo) == 0, "failed to sync conv chain parameters: ", shim_last_error());
  }
};
// Only the tensors whose bytes enter a host-packed field are dependencies.
// A prologue's activation input, for example, is read by the NPU; its host
// object contains the affine coefficients and scalar geometry, not its pixels.
struct PacketSource {
  c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> tensor;
  c10::weak_intrusive_ptr<c10::StorageImpl> storage;
  std::vector<int64_t> sizes, strides;
  int64_t offset, dtype;
  bool neg, conj;
  uint32_t version;
  std::optional<allocation_version::Stamp> publication;

  bool operator==(const PacketSource& b) const {
    auto live_tensor = tensor.lock();
    auto live_storage = storage.lock();
    return live_tensor && live_storage && live_tensor == b.tensor.lock() && live_storage == b.storage.lock() &&
        sizes == b.sizes && strides == b.strides && offset == b.offset && dtype == b.dtype && neg == b.neg && conj == b.conj &&
        version == b.version && bool(publication) == bool(b.publication) &&
        (!publication || publication->matches(b.publication->identity.lock(), b.publication->epoch));
  }
};
using PacketKey = chain_packet_cache::Key;
using PacketFields = chain_packet_cache::Fields<PacketSource>;
using PacketSignature = PacketFields::Signature;
using PacketCache = chain_packet_cache::Cache<Conv3x3wPacked, PacketSource>;
using PacketUpdate = chain_packet_cache::Update<PacketSource>;

PacketCache& chain_packets() {
  static auto* cache = new PacketCache(size_t(384) << 20);
  return *cache;
}

std::optional<PacketSignature> weight_field(const at::Tensor& weight, PacketKey layout = {}) {
  const auto& version = weight.unsafeGetTensorImpl()->version_counter();
  // Inference tensors have no reliable CPU mutation counter.
  if (!version.enabled()) return {};
  std::optional<allocation_version::Stamp> publication;
  if (is_xdna(weight)) {
    auto* a = xdna_allocation_of(weight.storage().unsafeGetStorageImpl());
    if (!a || a->pending_value.load(std::memory_order_acquire)) return {};
    publication = allocation_stamp(*a);
  }
  PacketSignature signature{std::move(layout), {}};
  signature.sources.push_back({c10::weak_intrusive_ptr(weight.getIntrusivePtr()), weight.storage().getWeakStorageImpl(),
      weight.sizes().vec(), weight.strides().vec(), weight.storage_offset(), int64_t(weight.scalar_type()),
      weight.is_neg(), weight.is_conj(), version.current_version(), publication});
  return signature;
}

PacketCache::Packet chain_packet(const char* kind, const at::Tensor* weight, PacketKey layout, size_t bytes,
                                const std::shared_ptr<Conv3x3wPacked>& view = {}) {
  if (view) {
    // The optimizer owns these views and writes *only* tap bands (adam F/D
    // and parameter_pack object scatter). Only cache host-owned fields; a
    // coef stream's writes and the BN epilogue are never marked valid here.
    layout.add(bytes);
    return chain_packets().device(std::move(layout), view);
  }
  return chain_packets().owned(kind, weight ? reinterpret_cast<uintptr_t>(weight->storage().unsafeGetStorageImpl()) : 0,
                               std::move(layout), bytes, acquire_packed_fresh);
}

PacketKey prologue_key(const Grid& g) {
  PacketKey key;
  key.add(g.wp, g.H, g.m_total);
  return key;
}

void append_prologue(PacketKey& key, const XdnaLazySegment* seg, int64_t channels) {
  key.add(channels, seg ? seg->act : XdnaAct::None, seg ? std::bit_cast<uint32_t>(seg->slope) : 0u,
          seg && bool(seg->affine));
  if (seg && seg->affine) {
    const auto [scale, shift] = affine_data(*seg);
    for (int64_t i = 0; i < channels; ++i)
      key.add(std::bit_cast<uint32_t>(scale[i]), std::bit_cast<uint32_t>(shift[i]));
  }
}

struct PacketBuild {
  PacketCache::Packet packet;
  PacketUpdate update;
  std::shared_ptr<Conv3x3wPacked> bb;
  uint8_t* bytes;
  PacketBuild(const char* kind, const at::Tensor* anchor, PacketKey key, size_t size,
              const std::shared_ptr<Conv3x3wPacked>& view = {})
      : packet(chain_packet(kind, anchor, std::move(key), size, view)), update(packet.entry->fields),
        bb(packet.buffer), bytes(static_cast<uint8_t*>(bb->ptr)) {}
  void finish() { update.finish([&] { ExecBase::sync(bb); }); }

  // Tag-7 headers are compact semantically but use a fixed ABI object. Encode
  // with the unchanged writer, and key the upload by exact nonzero words.
  template<class Encode> void encoded(size_t field, size_t offset, Encode&& encode) {
    std::array<uint32_t, kObj / sizeof(uint32_t)> object;
    encode(reinterpret_cast<uint8_t*>(object.data()));
    PacketKey key;
    for (size_t i = 0; i < object.size(); ++i)
      if (object[i]) key.add(i, object[i]);
    update.field(field, PacketSignature{std::move(key), {}}, [&] { std::memcpy(bytes + offset, object.data(), kObj); });
  }
};

std::shared_ptr<Conv3x3wPacked> prologue_packet(const char* kind, const Grid& g, const XdnaLazySegment* seg,
                                             int64_t channels, int64_t padded) {
  auto key = prologue_key(g);
  key.add(channels, padded);
  auto packet = chain_packet(kind, nullptr, key, size_t(padded / 64) * kObj);
  append_prologue(key, seg, channels);
  PacketUpdate update(packet.entry->fields);
  update.field(0, PacketSignature{std::move(key), {}}, [&] {
    auto* p = static_cast<uint8_t*>(packet.buffer->ptr);
    for (int64_t ch = 0; ch < padded; ch += 64)
      write_prologue_object(p + size_t(ch / 64) * kObj, seg, ch, channels, g.wp, g.H, g.m_total, 0);
  });
  update.finish([&] { ExecBase::sync(packet.buffer); });
  return packet.buffer;
}

void prepare_projection_packet(RowProjection& projection,const Grid& grid) {
  size_t i = 0;
  for (auto& part:projection.tiles) {
    const auto tile=row_input_projection::source_tile(part.read);
    TORCH_CHECK(tile,"projected input has no physical channel tile");
    auto layout = prologue_key(grid);
    layout.add(i++);
    PacketBuild packet("projection", nullptr, layout, kObj);
    packet.encoded(0, 0, [&](uint8_t* p) {
      const std::vector<unary_parameters::Export> output{row_input_projection::placement(part.read)};
      window_exports::write_packet(reinterpret_cast<uint32_t*>(p), part.descriptor.value(),
          {grid.wp,grid.H,grid.m_total}, uint32_t(tile->channels), output);
    });
    packet.finish();
    part.packet = packet.bb;
  }
}
program_stream::Required<window_stream::TapRows> pool_select_recipe(const Grid& half,int64_t channels) {
  program_stream::WindowFeatures features;
  features.set(program_stream::selector_index("prologue"));features.set(program_stream::selector_index("epilogue"));
  window_stream::TapRows select{{half.conv_groups(channels),half.wp,Grid::narrow(channels),features},
      {window_stream::InputRows{0,Grid::bw(channels)/64,1}},2,0};
  return window_stream::require_program(std::move(select),program_stream::catalogue());
}
std::shared_ptr<Conv3x3wPacked> pool_select_packet(const Grid& half,int64_t channels,int64_t gradient_channels,
    int64_t real_channels,int64_t block,int phase,const std::optional<XdnaLazySegment>& transform) {
  const int64_t chunks=Grid::bw(channels)/64,first=block*chunks;
  auto layout = prologue_key(half);
  layout.add(channels, gradient_channels, real_channels, block, phase);
  PacketBuild packet("pool_select", nullptr, layout, size_t(2 * chunks + 1) * kObj);
  append_prologue(layout, transform ? &*transform : nullptr, gradient_channels);
  packet.update.field(0, PacketSignature{std::move(layout), {}}, [&] {
  auto* data = packet.bytes;
  for(int64_t chunk=0;chunk<chunks;++chunk) {
    write_prologue_object(data+size_t(2*chunk)*kObj,transform?&*transform:nullptr,
        (first+chunk)*R::kKStep,gradient_channels,half.wp,half.H,half.m_total,0);
    std::memcpy(data+size_t(2*chunk+1)*kObj,identity_objects(Grid::bw(channels)).data()+size_t(chunk)*kObj,kObj);
  }
  XdnaLazySegment select;
  select.affine=std::make_shared<XdnaAffine>(XdnaAffine::Values{std::vector<float>(size_t(channels),1.f),
      std::vector<float>(size_t(channels),-float(phase))});select.act=XdnaAct::Relu;
  auto* epilogue=data+size_t(2*chunks)*kObj;std::memset(epilogue,0,kObj);
  for(int64_t chunk=0;chunk<chunks;++chunk) {
    write_prologue_object(epilogue+chunk*4096,&select,(first+chunk)*R::kKStep,real_channels,half.wp,half.H,half.m_total,0);
    const int32_t equal=1;std::memcpy(epilogue+chunk*4096+3072+24,&equal,sizeof equal);
  }
  });
  packet.finish();
  return packet.bb;
}
template <class Execution, class... Args>
std::unique_ptr<ExecBase> prepare(const ExecutorContract& contract, Args&&... args) {
  if (!execution_enabled(contract)) return nullptr;
  ScopedMappedCpu phase(contract.metadata_label);
  auto execution = std::make_unique<Execution>(std::forward<Args>(args)...);
  try {
    if (!execution->prepare_metadata()) return nullptr;
  } catch (const SourceRegionOverflow& error) {  // geometry declarations lower streams too
    execution->skip(error.what());
    return nullptr;
  } catch (const std::invalid_argument& error) {
    execution->skip(error.what());
    return nullptr;
  }
  execution->declare_parameter_field_prefixes();
  execution->bind_parameter_versions();
  return execution;
}

bool run_prepared(std::unique_ptr<ExecBase>& prepared) {
  if (!prepared) return false;
  // A disabled executor or one with no declared kernels may decline before
  // touching its sources. A declared, enabled executor must have an image.
  const bool enabled = g_conv_engines.load() && execution_enabled(prepared->contract);
  const bool selected = !prepared->selected_kernels.empty();
  TORCH_CHECK(!enabled || selected || prepared->declared_kernels().empty(),
              "XDNA selected-stream schedule mismatch; executor=", prepared->contract.what,
              ": declared kernels have no selected image");
  if (!enabled || !selected) {
    if(prepared->read_event)copy_receipt(prepared->order.at(*prepared->read_event).get(),"decline",
        prepared->selected_kernels.empty()?"no verified executor image":"executor disabled");
    if(lazy_debug() && prepared->read_event &&
        std::strcmp(prepared->contract.prepare_label,"npu_float_loss.prepare")==0 &&
        prepared->order.at(*prepared->read_event)->op.schema().name()=="aten::log_sigmoid_forward")
      std::fprintf(stderr,"lazy Float #%lu mode=%u run disabled: conv=%d enabled=%d selected=%zu stages=%zu\n",
          (unsigned long)prepared->order.at(*prepared->read_event)->seq,
          unsigned(float_loss_plan::Mode::LogSigmoid),int(g_conv_engines.load()),
          int(execution_enabled(prepared->contract)),prepared->selected_kernels.size(),prepared->program_stages.size());
    prepared->finish_saved_sources();
    return false;
  }
  ScopedMappedCpu prep_phase(prepared->contract.prepare_label);
  // Release execution state before its preparation scope and the next event.
  auto execution = std::move(prepared);
  struct CompleteSources {
    ExecBase& execution;
    ~CompleteSources() { execution.finish_saved_sources(); }
  } complete{*execution};
  if(!execution->sources_ready() || !execution->prepare_parameter_fields()) {
    if(execution->read_event)copy_receipt(execution->order.at(*execution->read_event).get(),"decline",
        "selected executor lacks live declared sources or fields");
    return false;
  }
  struct ReceiptEngine {
    const char* previous;
    ~ReceiptEngine(){copy_receipt_engine=previous;}
  } receipt{std::exchange(copy_receipt_engine,execution->contract.submission_label)};
  return execution->run();
}
}  // namespace chain_exec

void read_deferred_bn_sums(XdnaChannelStats& stats, size_t channels) {
  for (const auto& buffer : stats.deferred_sums) {
    std::vector<double> sum, sumsq;
    chain_exec::read_sums(*buffer, int64_t(stats.coef_width), sum, sumsq);
    stats.sum.insert(stats.sum.end(), sum.begin(), sum.end());
    stats.sumsq.insert(stats.sumsq.end(), sumsq.begin(), sumsq.end());
  }
  stats.sum.resize(channels);
  stats.sumsq.resize(channels);
  stats.deferred_sums.clear();
}

namespace forward_exec {
struct Exec;
struct Source;
using InputLayouts = window_stream::InputLayouts;
enum class LayoutContract { Internal, Conditional };
struct Handler {
  const char* kind;
  void (Exec::*declare_geometry)(size_t);
  conv_input_geometry::Shape (Exec::*geometry_input)(size_t);
  void (Exec::*declare_channels)(size_t);
  void (Exec::*lower)(size_t);
  void (Exec::*host)(size_t);
  void (Exec::*result)(size_t);
  void (Exec::*declare_output)(size_t);
  void (Exec::*allocate_output)(size_t);
  bool (Exec::*prepare_inputs)(size_t);
  void (Exec::*bind_inputs)(size_t);
  size_t inputs;
  std::optional<size_t> same_view_argument = std::nullopt;
  void (Exec::*declare_packing)(size_t) = nullptr;
  coefficient_layout::Plan (Exec::*coefficient_destination)(size_t, int64_t, int64_t, int64_t) = nullptr;
  bool (Exec::*declare_relations)(size_t) = nullptr;
  float (Exec::*coefficient_activation)(size_t) = nullptr;
  void (Exec::*publish_statistics)(size_t, size_t, XdnaChannelStats&) = nullptr;
  void (Exec::*prepare_boundary)(size_t, const at::Tensor&, Source&) = nullptr;
  void (Exec::*declare_geometry_streams)(size_t) = nullptr;
  window_stream::Normal (Exec::*describe_normal_recipe)(size_t) = nullptr;
  void (Exec::*declare_program_stages)(size_t) = nullptr;
};
const std::map<std::string, Handler>& handlers();

using namespace chain_match;
using namespace chain_exec;

// Source 0's prologue of an x op c stage (Exec::constant_prologue): per
// channel an affine (bf16 scale, fp32 shift) or a division's reciprocal pieces.
struct AffinePrologue {
  std::vector<uint16_t> scale;
  std::vector<float> shift;
};
struct DividePrologue {
  std::vector<std::array<uint16_t, 3>> pieces;
};
using ConstantPrologue = std::variant<AffinePrologue, DividePrologue>;

// A source's rows and the prologue that reads them. Handlers own boundary
// format adaptation, while the execution owner retains the existing keepers.
struct Source {
  std::vector<Target> at;
  int64_t rs = 0;
  std::optional<XdnaLazySegment> seg;
  bool coef = false;
  bool raw = false;  // no prologue: the pad rows carry stem-shift data
  bool zero_channels = false;  // OutsideSource::zero_channels
};

// Plan B3: the forward chain executor as phases (geometry, buffers, sources,
// streams, programs and pre-runs, host objects, bindings, submission,
// results), its state as members.
const ExecutorContract contract{"chain", "npu_chain.fwd_metadata", "npu_chain.fwd_prepare", "npu_chain.fwd",
                                [] { return conv_prologue_enabled(); }};
struct Exec : ExecBase {
  ForwardChain c;
  const std::vector<ChainStage>& S = c.stages;

  struct CoefTarget {
    int stage = -1, slot = 0;
    float slope = 1.f;
    std::shared_ptr<bn_epilogue::Destination> epilogue;
    bool owned = false;  // actual BN saves/affine demand, not a graph consumer
  };

  using Src = Source;
  // Kernel needs do not depend on source strides. The same retained recipe
  // later builds the actual stream, without an invented executable key here.
  // TODO(B5): combine all prerequisite/backward/dW/optimizer requirements in
  // the whole-timeline chooser before selecting images.
  using NormalRecipe = program_stream::Required<window_stream::Normal>;
  struct NormalWindow {
    InputLayouts inputs;
    WindowStream descriptor;
    LayoutContract contract = LayoutContract::Internal;
    std::array<std::optional<row_declarations::Reference>, 2> publications{};
  };
  struct TapRecipe {
    window_stream::TapRows recipe;
    program_partition::Requirement needs;
    int64_t blocks;
  };
  // The transposed merge template, stored because Stream entries carry no
  // descriptor to replay (streams_tconv reuses the declared template).
  std::vector<std::optional<WindowStream>> tconv_merges = per_stage<std::optional<WindowStream>>();
  struct CoefficientWindow {
    coefficient_layout::Plan layout;
    WindowStream descriptor;
  };
  struct BiasBuffers {
    std::shared_ptr<const adam_engine::FlatParameterValue> source;
    std::shared_ptr<Conv3x3wPacked> output;
    std::vector<size_t> streams;
    std::vector<std::vector<Target>> destinations;
  };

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

  // Streams: per stage its block streams (sk[k]); a BatchNorm's coef runs.
  struct CoefRun {
    size_t bn, target;  // target: index into coef[bn]
    coefficient_layout::Placement destination;
  };

  // An upsampled part's merge run (block b of its rows), its stream index.
  struct MergeRun {
    const Part* part;
    size_t b, stream;
  };

  struct TransposedRows { size_t block_bytes, total_bytes; };
  struct SplitRows {
    size_t bytes;
    program_stream::Required<window_stream::Split> split;
    int64_t blocks;
    size_t producer;
  };
  struct PhaseRows {
    Grid source;
    int64_t read_rows;
    size_t bytes, written;
    size_t producer;
  };
  using AuxiliaryRows = std::variant<std::monostate, TransposedRows, SplitRows, PhaseRows>;
  std::vector<AuxiliaryRows> auxiliary = per_stage<AuxiliaryRows>();
  std::vector<std::optional<value_views::GeometryParts>> declared_parts =
      per_stage<std::optional<value_views::GeometryParts>>();
  struct MergePlan {
    row_declarations::MergeSource source;
    window_inputs::OutputBuffer output;
  };
  std::vector<std::vector<std::optional<MergePlan>>> merge_plans =
      per_stage<std::vector<std::optional<MergePlan>>>();

  // An im2col conv (a KxK stem): a 1x1 conv of these host operands.
  std::vector<std::optional<at::Tensor>> ic = per_stage<std::optional<at::Tensor>>();
  std::vector<std::optional<conv_input_geometry::Plan>> transforms = per_stage<std::optional<conv_input_geometry::Plan>>();
  std::optional<conv_input_geometry::Shape> x0;
  // cin / cout: the padded widths the streams and buffers use (Grid::pad);
  // cin_r / cout_r: the tensors' channels (weights, parameters, results).
  std::vector<int64_t> cin = per_stage<int64_t>(), cout = per_stage<int64_t>(), cin_r = per_stage<int64_t>(), cout_r = per_stage<int64_t>();
  std::vector<const at::Tensor*> bias = per_stage<const at::Tensor*>(nullptr);
  std::vector<std::optional<program_stream::Required<parameter_pack::Bias>>> bias_layouts =
      per_stage<std::optional<program_stream::Required<parameter_pack::Bias>>>();
  std::vector<std::optional<BiasBuffers>> bias_inputs = per_stage<std::optional<BiasBuffers>>();
  std::vector<bool> s2 = per_stage<bool>(false), k1 = per_stage<bool>(false), k4 = per_stage<bool>(false),
                  pool = per_stage<bool>(false), tc = per_stage<bool>(false);
  std::vector<step_plan::PoolShape> psh = per_stage<step_plan::PoolShape>();
  std::vector<bool> mx = per_stage<bool>(false);
  std::vector<bool> compact_sigmoid = per_stage<bool>(false);
  std::vector<bool> plain_conv_c3_word = per_stage<bool>(false);
  size_t k0 = 0;  // the first conv (its input is x0)
  int64_t f0 = 1, gh = 0, gw = 0;
  bool up0 = false;
  Grid g = Grid(0, 0, 0);
  std::vector<std::vector<int>> users = per_stage<std::vector<int>>();
  // Per BatchNorm, every prologue that applies its coefficients (one coef
  // write each, in that consumer's layout; the first also saves the stats).
  std::vector<std::vector<CoefTarget>> coef = per_stage<std::vector<CoefTarget>>();
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> owned_coefficient =
      per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>();
  std::vector<std::vector<CoefficientWindow>> coefficient_plans = per_stage<std::vector<CoefficientWindow>>();
  struct SavedNarrow {
    size_t output, stream_index = 0;
    bn_gradient_plan::Chunk plan;
    std::shared_ptr<Conv3x3wPacked> input, frame;
  };
  std::vector<std::vector<SavedNarrow>> coefficient_saves = per_stage<std::vector<SavedNarrow>>();
  std::vector<std::array<at::Tensor, 2>> coefficient_results = per_stage<std::array<at::Tensor, 2>>();
  std::vector<std::array<std::optional<allocation_version::Stamp>, 2>> running_read_stamps =
      per_stage<std::array<std::optional<allocation_version::Stamp>, 2>>();
  std::vector<bool> stats = per_stage<bool>(false);
  // A mean stage streams its producer's FP32 channel sums into a scalar;
  // neither intermediate folds nor permutation copies go through DDR.
  struct MeanFold {
    size_t statistics, bytes, first_stream = 0;
    std::string fields;
    at::Tensor result;
  };
  std::vector<std::optional<MeanFold>> mean_folds = per_stage<std::optional<MeanFold>>();
  // Stages whose statistics a BatchNorm reads (its coefficients, the
  // attached host statistics). A mean alone never needs a host copy.
  std::vector<bool> host_statistics = per_stage<bool>(false);
  // A unary tile has already used the export drains. Its reduction reads
  // those rows in a separate sum/combine pass, never through a host tensor.
  std::vector<std::optional<program_stream::Required<WindowStream>>> mean_passes =
      per_stage<std::optional<program_stream::Required<WindowStream>>>();
  // Unary stages a conv stage's stream exports (declare_unary_relations), in C
  // region order from 1: region 0 keeps the conv's own rows (a Copy export).
  struct UnaryExport { size_t stage, output; };
  std::vector<std::vector<UnaryExport>> exports = per_stage<std::vector<UnaryExport>>();
  struct SeparateUnary {
    program_stream::Required<WindowStream> stream;
  };
  // A rejected attachment becomes an NPU materialize stage over the same
  // producer rows. Its value and saved buffer remain one logical node.
  std::vector<std::optional<SeparateUnary>> unary_passes = per_stage<std::optional<SeparateUnary>>();
  std::vector<std::optional<row_declarations::Reference>> unary_references = per_stage<std::optional<row_declarations::Reference>>();
  std::vector<std::optional<window_inputs::RowStorage>> unary_layouts = per_stage<std::optional<window_inputs::RowStorage>>();
  std::vector<std::optional<PublishedRowSource>> unary_inputs = per_stage<std::optional<PublishedRowSource>>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> unary_buffer = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  struct LayoutAttachment { size_t producer; };
  struct ConstantLayoutTile { int64_t block; };
  struct LayoutPass {
    std::variant<ConstantLayoutTile, row_initialization::CopyPass> value;
    program_stream::Required<window_stream::Materialize> work;
    std::optional<WindowStream> descriptor;
  };
  struct LayoutRaster {
    int64_t block;
    bool preserve;
    std::vector<row_initialization::CopyTile> bands;
  };
  struct LayoutMaterialize {
    std::vector<LayoutPass> passes;
    std::vector<LayoutRaster> rasters;
    std::optional<window_inputs::OutputBuffer> temporary;
  };
  // Group materialize passes with identical stream descriptors so one template
  // replays per group; each replayed wave binds exactly what the per-pass
  // stream it replaces bound. Identical runs share one template; a partial
  // tail forms its own group. Constant passes never use port 3; a CopyPass
  // with a non-zero previous forms its own group by binding shape (port 3
  // presence is part of the key).
  static inline bool layout_pass_has_prev_port(const LayoutPass& pass) {
    if (const auto* copy = std::get_if<row_initialization::CopyPass>(&pass.value))
      return !std::holds_alternative<row_initialization::FromZero>(copy->previous);
    return false;
  }
  static inline std::vector<std::vector<size_t>> layout_replay_groups(const std::vector<LayoutPass>& passes) {
    std::vector<std::vector<size_t>> groups;
    for (size_t i = 0; i < passes.size(); ++i) {
      TORCH_CHECK(passes[i].descriptor, "materialize pass has no bound descriptor");
      const auto key = passes[i].descriptor->key();
      const bool prev = layout_pass_has_prev_port(passes[i]);
      bool placed = false;
      for (auto& group : groups)
        if (passes[group[0]].descriptor->key() == key &&
            layout_pass_has_prev_port(passes[group[0]]) == prev) {
          group.push_back(i); placed = true; break;
        }
      if (!placed) groups.push_back({i});
    }
    return groups;
  }
  using LayoutInput = std::variant<LayoutAttachment, LayoutMaterialize>;
  std::vector<std::optional<LayoutInput>> layout_inputs = per_stage<std::optional<LayoutInput>>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> layout_temporary = per_stage<std::shared_ptr<Conv3x3wPacked>>();

  struct SavedRowsPlan {
    using Source=std::variant<row_declarations::Output,row_declarations::Written,row_input_projection::Boundary>;
    Source source;
    step_graph::Tensor view;
    int64_t physical_channels;
    SavedRowsPlan(row_declarations::Reference reference,step_graph::Tensor parent,int64_t channels)
        : source(std::visit([](const auto& role)->Source {
            if constexpr(std::is_same_v<std::decay_t<decltype(role)>,row_declarations::Boundary>)
              throw std::invalid_argument("boundary predecessor needs its allocation stamp");
            else return role;
          },reference)),view(std::move(parent)),physical_channels(channels) {}
    SavedRowsPlan(row_input_projection::Boundary boundary,step_graph::Tensor parent)
        : source(boundary),view(std::move(parent)),physical_channels(boundary.physical_channels) {}
    row_declarations::Reference reference() const {
      return std::visit([](const auto& role)->row_declarations::Reference {
        if constexpr(std::is_same_v<std::decay_t<decltype(role)>,row_input_projection::Boundary>) return role.source;
        else return role;
      },source);
    }
  };
  std::vector<std::optional<SavedRowsPlan>> layout_previous_plans=per_stage<std::optional<SavedRowsPlan>>();
  struct ScalarRowsPlan { SavedRowsPlan parent; row_scalar_read::Point point; };
  std::vector<std::vector<std::optional<ScalarRowsPlan>>> scalar_rows=per_stage<std::vector<std::optional<ScalarRowsPlan>>>();
  struct OutputVersionPlan {
    size_t node;
    uint64_t sequence;
    step_graph::Output output;
    step_graph::Tensor view;
  };
  struct BoundaryVersionPlan { step_graph::Read read; step_graph::Tensor view; };
  using LayoutVersion=std::variant<std::shared_ptr<RowWriteVersion>,OutputVersionPlan,PublishedWriteVersion,
                                   BoundaryVersionPlan,BoundaryWriteVersion>;
  std::vector<LayoutVersion> layout_versions=per_stage<LayoutVersion>();
  std::vector<std::optional<OutsideSource>> layout_previous = per_stage<std::optional<OutsideSource>>();
  std::vector<std::optional<uint16_t>> constant_bits = per_stage<std::optional<uint16_t>>();
  // Their operations, as the conv's recipe requires them.
  std::vector<window_stream::Exports> export_recipes = per_stage<window_stream::Exports>();
  std::vector<std::optional<WindowStream>> export_streams = per_stage<std::optional<WindowStream>>();
  // x op c stages: source 0's prologue (prepare_sum_inputs, written by host_sum).
  std::vector<std::optional<ConstantPrologue>> constant_prologues = per_stage<std::optional<ConstantPrologue>>();
  std::vector<std::shared_ptr<void>> keep;  // alive until the submission ends
  struct CompactRasterCacheEntry {
    allocation_version::Stamp stamp;
    std::vector<int64_t> sizes;
    Src source;
  };
  std::vector<CompactRasterCacheEntry> compact_raster_cache;
  std::vector<std::shared_ptr<Conv3x3wPacked>> out = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<std::optional<window_inputs::OutputBuffer>> output_plans = per_stage<std::optional<window_inputs::OutputBuffer>>();
  std::vector<std::optional<forward_row_values::Value>> row_values = per_stage<std::optional<forward_row_values::Value>>();
  std::vector<std::array<std::optional<forward_row_values::Source>, 2>> source_plans =
      per_stage<std::array<std::optional<forward_row_values::Source>, 2>>();
  struct UnboundProjection {};
  using CopySource=std::variant<UnboundProjection,forward_row_values::Value,row_declarations::ChannelProjection,ReadyRowSource>;
  std::vector<CopySource> copy_sources=per_stage<CopySource>();
  struct InputProjection : RowProjection {
    std::variant<UnboundProjection, forward_row_values::Value, row_declarations::ChannelProjection,
                 row_input_projection::Boundary> parent;
  };
  std::vector<std::array<std::optional<StateRowsSource>,2>> field_rows_sources =
      per_stage<std::array<std::optional<StateRowsSource>,2>>();
  std::vector<std::array<std::optional<RawRowsSource>,2>> raw_rows_sources =
      per_stage<std::array<std::optional<RawRowsSource>,2>>();
  std::vector<std::array<std::optional<InputProjection>, 2>> input_projections =
      per_stage<std::array<std::optional<InputProjection>, 2>>();
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> stat = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(),
    bbuf = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(), param = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(),
    saved = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>();
  std::vector<std::vector<Part>> parts = per_stage<std::vector<Part>>();
  std::vector<int64_t> part_chunks = per_stage<int64_t>(0);
  // A conv reading parts whose input a planned dW reads (S[k].copy_input):
  // per input block one sum-engine copy (its part times ones, the part's
  // prologue applied, padding zeroed) into copy_out, the input's value once
  // the submission completed (results), so the dW reads it in place.
  struct InputCopyBlock { const Part* part; int64_t block; size_t stream; };
  struct InputCopy {
    std::optional<NormalRecipe> recipe;  // declared with the schedule
    std::shared_ptr<Conv3x3wPacked> out;
    std::vector<size_t> streams;         // per part: its stream (replayed over the part's chunks)
    // Per chunk: the part, its 64-channel chunk (planes) or block (whole),
    // and the part's stream.
    std::vector<InputCopyBlock> blocks;
    // Narrow parts (a part not whole 128-channel blocks, unet's 128 + 64):
    // one copy per 64-channel chunk, written at its channel offset into the
    // output's block rows (the sum's out_rs).
    bool planes = false;
    std::vector<std::shared_ptr<Conv3x3wPacked>> b;
    Target ones{};
    at::Tensor input;  // the conv's input (results finish the node, releasing its arguments)
  };
  std::vector<InputCopy> input_copy = per_stage<InputCopy>();
  Grid ghalf = Grid(0, 0, 0), gup = Grid(0, 0, 0), gfull = Grid(0, 0, 0);  // gup: a transposed conv's input grid; gfull: a stride-2 conv's
  std::vector<std::array<Src, 2>> src = per_stage<std::array<Src, 2>>();
  std::vector<std::optional<NormalRecipe>> normal_recipes = per_stage<std::optional<NormalRecipe>>();
  std::vector<std::optional<NormalWindow>> normal_windows = per_stage<std::optional<NormalWindow>>();
  std::vector<std::optional<TapRecipe>> tap_recipes = per_stage<std::optional<TapRecipe>>();
  std::vector<TConvRuns> tcr = per_stage<TConvRuns>();
  std::vector<std::optional<OutsideSource>> split_src = per_stage<std::optional<OutsideSource>>();
  std::vector<std::optional<OutsideSource>> mx_src = per_stage<std::optional<OutsideSource>>();
  std::vector<CoefRun> coef_runs;
  // One stream per coefficient plan (replayed over its writes); runs keep
  // their per-write bindings for banking and epilogue tracking.
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> folded_affines =
      per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>();
  std::vector<std::vector<bn_epilogue::Write>> written_epilogues = per_stage<std::vector<bn_epilogue::Write>>();
  std::vector<MergeRun> merge_runs;
  std::vector<std::vector<size_t>> sk = per_stage<std::vector<size_t>>();
  std::vector<size_t> split_st = per_stage<size_t>(0);  // a declared split producer's first stream
  std::vector<size_t> mx_st = per_stage<size_t>(0);     // a max-mode pool's stream (replayed per 64-channel chunk)
  std::vector<std::vector<size_t>> coef_plan_stream = per_stage<std::vector<size_t>>();  // one stream per coef plan
  StreamList pstream;
  std::vector<StreamList> prerequisite_runs = per_stage<StreamList>();
  std::vector<ChainProgram*> stage_prerequisite = per_stage<ChainProgram*>(nullptr);
  std::vector<int> pidx = per_stage<int>(-1);
  std::vector<std::shared_ptr<Conv3x3wPacked>> phased = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  // A phase run's input, kept while it runs: the node may release its
  // arguments before results() attaches the rows to it (S[k].phase_rows).
  std::vector<at::Tensor> phase_input = per_stage<at::Tensor>();

  Exec(ForwardChain chain, const std::vector<std::shared_ptr<DeferredNode>>& o,
       std::shared_ptr<const step_graph::Dataflow> provenance)
    : ExecBase(o, chain.stages.size(), forward_exec::contract, std::move(provenance)), c(std::move(chain)) {}

  static size_t row_bytes(int64_t rows, int64_t channels) {
    const auto bytes = window_inputs::rows_bytes(rows, channels);
    TORCH_CHECK(bytes, "forward auxiliary rows have an invalid extent");
    return *bytes;
  }
  SplitRows describe_split_rows(size_t k) {
    const auto& input = *tensor_arg(node(k), 0);
    const int64_t blocks = Grid::blocks(cin[k]);
    window_stream::Split split{input.size(0), gfull.wp, Grid::bw(cin[k]) / 64,
                               input.size(2), blocks > 1 ? 4 * cin[k] : 0};
    return {row_bytes(g.read_rows, 4 * cin[k]),
            window_stream::require_program(std::move(split), program_stream::catalogue()), blocks, shared_producer<SplitRows>(k)};
  }
  const SplitRows* split_rows(size_t k) const { return std::get_if<SplitRows>(&auxiliary.at(k)); }
  template <class Rows>
  size_t shared_producer(size_t k) const {
    const auto& input = *tensor_arg(node(k), 0);
    // Exact Tensor identity owns sharing, never ready buffers or equal views.
    for (size_t j = 0; j < k; ++j) {
      const auto* prior = std::get_if<Rows>(&auxiliary.at(j));
      if (prior && prior->producer == j && tensor_arg(node(j), 0)->is_same(input)) return j;
    }
    return k;
  }
  void declare_auxiliary() {
    for (size_t k = 0; k < n_st; ++k) {
      if (tc[k]) {
        const int64_t rows = gup.conv_groups(cout[k]) * R::kGroupOutRows, cb = Grid::bw(cout[k]);
        auxiliary[k] = TransposedRows{row_bytes(rows, cb), row_bytes(rows * Grid::blocks(cout[k]), cb)};
      } else if ((s2[k] || (pool[k] && mx[k] && psh[k].s == 2)) &&
                 (g.B * g.H * g.W * Grid::bw(cin[k])) % 256 == 0 &&
                 !(s2[k] && (S[k].phase_rows || tensor_arg(node(k),0)->size(2)%2 || tensor_arg(node(k),0)->size(3)%2))) {
        // The split (DMA only) leaves the half grid's pads unwritten: a dW
        // reading the input's phases (S[k].phase_rows) needs the phase run.
        auxiliary[k] = describe_split_rows(k);
      } else if (s2[k]) {
        const auto& x = *tensor_arg(node(k), 0);
        const Grid gin(x.size(0), x.size(2), x.size(3));
        const auto pp = phase_plan(x.size(0), x.size(2), gin.wp);
        const size_t written = row_bytes(pp.units * 64, 4 * cin[k]);
        auxiliary[k] = PhaseRows{gin, pp.read_rows, std::max(written, row_bytes(g.read_rows, 4 * cin[k])), written,
                                 shared_producer<PhaseRows>(k)};
      }
    }
  }

  std::optional<value_views::GeometryParts> boundary_geometry(const value_views::Read& read, int64_t channels) const {
    if (read.node >= order.size() || read.argument.index >= order[read.node]->inputs.size()) return std::nullopt;
    c10::IValue input = order[read.node]->inputs[read.argument.index];
    for (size_t element : read.argument.elements) {
      if (input.isTensorList()) {
        const auto values = input.toTensorList();
        if (element >= values.size()) return std::nullopt;
        input = c10::IValue(at::Tensor(values.get(element)));
      } else if (input.isList()) {
        const auto values = input.toList();
        if (element >= values.size()) return std::nullopt;
        input = values.get(element);
      } else return std::nullopt;
    }
    if (!input.isTensor()) return std::nullopt;
    const auto tensor = input.toTensor();
    if (!tensor.defined() || tensor.device().type() != kXdnaType || !lazy_layout_ok(tensor) || tensor.size(1) != channels)
      return std::nullopt;
    // Tensor lookup helpers can resolve the graph. Read only the raw allocation
    // and immutable sidecar metadata, without a fence, sync or pending callback.
    auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
    if (!allocation || allocation->pending_value.load(std::memory_order_acquire)) return std::nullopt;
    {
      std::lock_guard<std::mutex> lock(allocation->pending_mutex);
      if (allocation->pending_host_write) return std::nullopt;
    }
    const uint64_t epoch = allocation->write_epoch.load(std::memory_order_acquire);
    std::shared_ptr<XdnaVirtualValue> value;
    {
      std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
      value = allocation->virtual_value;
    }
    if (value && (tensor.sizes() != c10::IntArrayRef(value->sizes) ||
                  tensor.strides() != c10::IntArrayRef(value->strides) || tensor.storage_offset() != value->storage_offset))
      return std::nullopt;
    value_views::GeometryParts result;
    if (!value || value->rows) result.push_back({channels, 1});
    else {
      if (value->composite != XdnaVirtualValue::Composite::None || value->segments.empty() ||
          value->segments.size() > uint64_t(channels)) return std::nullopt;
      int64_t total = 0;
      for (const auto& segment : value->segments) {
        const auto& source = segment.source;
        if (segment.dy || segment.dx || segment.up <= 0 || !source.defined() || source.device().type() != kXdnaType ||
            !lazy_layout_ok(source) || source.size(0) != tensor.size(0) || source.size(1) > channels - total ||
            tensor.size(2) % source.size(2) || tensor.size(2) / source.size(2) != segment.up ||
            tensor.size(3) % source.size(3) || tensor.size(3) / source.size(3) != segment.up) return std::nullopt;
        const auto* owner = xdna_allocation_of(source.storage().unsafeGetStorageImpl());
        if (!owner || owner->write_epoch.load(std::memory_order_acquire) != segment.source_epoch) return std::nullopt;
        total += source.size(1);
        result.push_back({source.size(1), segment.up});
      }
      if (total != channels) return std::nullopt;
    }
    if (allocation->write_epoch.load(std::memory_order_acquire) != epoch) return std::nullopt;
    g_boundary_source_snapshots.fetch_add(1, std::memory_order_relaxed);
    return result;
  }

  void declare_composite_parts() {
    for (size_t k = 0; k < n_st; ++k)
      if (S[k].parts)
        declared_parts[k] = value_views::resolve_parts(*S[k].parts, [&](const value_views::Read& read, int64_t channels) {
          return boundary_geometry(read, channels);
        });
  }

  void declare_conv_packing(size_t k) {
    if (S[k].pixel_matrix) {
      const auto projection=parameter_matrix::PixelColumns{S[k].pixel_matrix->columns()};
      const auto packing=S[k].pixel_matrix->transpose()
          ? parameter_layout::Packing{parameter_layout::Dx{10,0,projection}}
          : parameter_layout::Packing{parameter_layout::Forward{0,projection}};
      parameter_layouts[k].push_back(parameter_layout::request(*provenance,{int(S[k].node),1},packing));
      return;
    }
    auto request=parameter_layout::forward(*provenance, {int(S[k].node), 1}, s2[k],
        std::holds_alternative<SplitRows>(auxiliary[k]), bool(bias[k]));
    auto& forward=std::get<parameter_layout::Forward>(request.packing);
    if(tc[k]) {
      forward.stride2=1;
      forward.projection=parameter_matrix::FourReverse{bool(bias[k])};
    } else if(k4[k]) {
      forward.projection=parameter_matrix::FourForward{std::holds_alternative<SplitRows>(auxiliary[k]),bool(bias[k])};
    } else if(transforms[k]) {
      if(std::holds_alternative<conv_input_geometry::StemShift>(transforms[k]->transform))
        forward.projection=parameter_matrix::Stem{transforms[k]->stride[0],transforms[k]->padding[0]};
      else forward.projection=parameter_matrix::Columns{};
    } else if(!s2[k] && declared_parts[k]) {
      parameter_matrix::ChannelGroups groups;
      for(const auto& part:*declared_parts[k]) groups.channels.push_back(part.channels);
      if(!parameter_matrix::canonical_groups(weight_shape(k)[1],groups)) forward.projection=std::move(groups);
    }
    parameter_layouts[k].push_back(std::move(request));
  }

  coefficient_layout::Plan matrix_coefficients(size_t k, int64_t blocks, int64_t chunks, int64_t) {
    return coefficient_layout::matrix(blocks, chunks, Grid::blocks(cout[k]), k1[k] ? 2 : 10);
  }
  coefficient_layout::Plan identity_coefficients(size_t, int64_t blocks, int64_t, int64_t slot) {
    return coefficient_layout::identity(blocks, slot);
  }
  void declare_coefficient_layouts() {
    for (size_t k = 0; k < n_st; ++k) {
      coefficient_plans[k].clear();
      // BN itself owns its saved statistics and affine, even when this
      // submission has no downstream prologue consumer.
      const bool conv_source=S[k].src>=0 && std::string(S[size_t(S[k].src)].handler->kind)=="conv";
      if (coef[k].empty() && S[k].handler->publish_statistics && conv_source) {
        const auto& n=node(k);
        const auto* weight=tensor_arg(n,1);const auto* bias=tensor_arg(n,2);
        const auto saved=[&](size_t i) {
          return i<n.out_meta.size() && n.out_meta[i].defined && n.out_meta[i].alias_arg<0 &&
              n.out_meta[i].dtype==at::kBFloat16 && n.out_meta[i].sizes==std::vector<int64_t>{cin_r[k]} &&
              n.out_meta[i].strides==std::vector<int64_t>{1};
        };
        const auto present=[&](size_t i) {
          return (i<n.inputs.size() && n.inputs[i].isTensor() && n.inputs[i].toTensor().defined()) ||
              std::any_of(n.weak_writes.begin(),n.weak_writes.end(),[&](const auto& write) {
                return write.arg==i && std::any_of(write.views.begin(),write.views.end(),[](const auto& view){return view.defined;});
              });
        };
        const bool saves_required=weight && bias && weight->defined() && bias->defined() && n.inputs.size()>=8 &&
            present(3)==present(4) && n.inputs[5].toBool() && n.out_meta.size()==3 && saved(1) && saved(2);
        if(bn_gradient_plan::needs_owned_coefficient(false,true,conv_source,cin_r[k],cout_r[size_t(S[k].src)],saves_required))
          coef[k].push_back({-1,0,1.f,{},true});
      }
      if (!coef[k].empty() && !coef[k][0].owned) {
        const auto* weight = tensor_arg(node(k), 1);
        const auto* bias = tensor_arg(node(k), 2);
        if (weight && bias)
          // Bound: one coef destination per input channel block; host
          // planning records bound to one program selection, no streams.
          for (auto& destination : bn_epilogue::forward_destinations(*weight, *bias, Grid::blocks(cin[k]),
                                                                     Grid::bw(cin[k]) / 64))
            coef[k].push_back({-1, 0, 1.f, std::move(destination)});
      }
      for (const auto& target : coef[k]) {
        coefficient_layout::Plan layout;
        if (target.owned) {
          layout=coefficient_layout::owned_sink(Grid::blocks(cin[k]));
        } else if (target.epilogue) {
          layout.object_stride = 1;
          // Bound: one layout write per input channel block (the TODO step
          // 5 S-region batching folds these runs, not streams).
          for (int64_t block = 0; block < Grid::blocks(cin[k]); ++block)
            layout.writes.push_back({size_t(block), size_t(block), 0, false});
        } else {
          const size_t consumer = size_t(target.stage);
          const auto declare = S.at(consumer).handler->coefficient_destination;
          TORCH_CHECK(declare, "coefficient consumer has no declared prologue layout");
          layout = (this->*declare)(consumer, Grid::blocks(cin[k]), Grid::bw(cin[k]) / 64, target.slot);
        }
        WindowStream descriptor;
        descriptor.groups = 1;
        descriptor.wp = 18;
        descriptor.chunks = descriptor.coef = Grid::bw(cin[k]) / 64;
        descriptor.coef_slot = layout.object_stride;
        coefficient_plans[k].push_back(CoefficientWindow{std::move(layout), std::move(descriptor)});
      }
      const auto& plans = coefficient_plans[k];
      if (lazy_debug() && S[k].handler->publish_statistics)
        std::fprintf(stderr, "lazy BN #%lu coef plan: targets=%zu source=%d channels=%ld first saves=%d\n",
                     (unsigned long)node(k).seq, plans.size(), S[k].src, long(cin_r[k]),
                     !plans.empty() && std::any_of(plans[0].layout.writes.begin(), plans[0].layout.writes.end(),
                                                  [](const auto& p) { return p.source_block == 0 && p.save_statistics; }));
      if (plans.empty() || S[k].src < 0 || cin_r[k] != cout_r[size_t(S[k].src)] ||
          !bn_gradient_plan::supported_saved_channels(cin_r[k]) ||
          std::none_of(plans[0].layout.writes.begin(), plans[0].layout.writes.end(),
                       [](const auto& placement) { return placement.source_block == 0 && placement.save_statistics; })) continue;
      const auto& n = node(k);
      const auto absent = [&](size_t i) {
        const auto& arg = n.inputs.at(i);
        return (arg.isNone() || (arg.isTensor() && !arg.toTensor().defined())) &&
            std::none_of(n.weak_writes.begin(), n.weak_writes.end(), [&](const auto& write) {
              return write.arg == i && std::any_of(write.views.begin(), write.views.end(),
                                                       [](const auto& view) { return view.defined; });
            });
      };
      const bool tracked = n.inputs.size() >= 8 && !absent(3) && !absent(4);
      if (n.inputs.size() < 8 || (!tracked && (!absent(3) || !absent(4))) || !n.inputs[5].toBool() || n.out_meta.size() != 3) {
        if (lazy_debug() && n.inputs.size() >= 8)
          std::fprintf(stderr, "lazy BN #%lu save admission: running=%d/%d training=%d outputs=%zu\n",
                       (unsigned long)n.seq, !absent(3), !absent(4), n.inputs[5].toBool(), n.out_meta.size());
        continue;
      }
      const auto save = [&](size_t i) {
        const auto& meta = n.out_meta[i];
        return meta.defined && meta.alias_arg < 0 && meta.dtype == at::kBFloat16 &&
            meta.sizes == std::vector<int64_t>{cin_r[k]} && meta.strides == std::vector<int64_t>{1};
      };
      if (!save(1) || !save(2)) {
        if (lazy_debug()) std::fprintf(stderr, "lazy BN #%lu save metadata: %s/%s, count=%zu/%zu, stride=%zu/%zu\n",
            (unsigned long)n.seq, c10::toString(n.out_meta[1].dtype), c10::toString(n.out_meta[2].dtype),
            n.out_meta[1].sizes.size(), n.out_meta[2].sizes.size(), n.out_meta[1].strides.size(), n.out_meta[2].strides.size());
        continue;
      }
      // One widened narrow per output (mean/invstd constant); chunks share
      // one frame and one loss instead of one triple per 64 channels.
      for (size_t output : {1u, 2u}) {
        std::vector<bn_gradient_plan::Chunk> chunks;
        for (size_t first = 0; first < size_t(cin_r[k]); first += 64)
          chunks.push_back(bn_gradient_plan::saved_chunk(size_t(cin_r[k]), kObj, first, output));
        coefficient_saves[k].push_back({output, 0, widen_narrow_plans(std::move(chunks)), {}, {}});
      }
    }
  }

  bool prepare_metadata() override {
    if (!geometry()) return false;
    resolve_unary_passes();
    declare_slice_sum_rows();
    declare_coefficient_layouts();
    ghalf = Grid(g.B, g.H / 2, g.W / 2);
    gup = Grid(g.B, g.H / 2, g.W / 2);
    gfull = Grid(g.B, 2 * g.H, 2 * g.W);
    declare_outputs();
    declare_auxiliary();
    declare_composite_parts();
    for (size_t k = 0; k < n_st; ++k)
      if (const auto declare = S[k].handler->declare_packing) (this->*declare)(k);
    if (!plan_inputs()) return false;
    declare_input_projections();
    declare_normal_windows();
    prerequisite_streams();
    for (size_t k = 0; k < n_st; ++k)
      if (const auto declare = S[k].handler->declare_geometry_streams) (this->*declare)(k);
    declare_forward_schedule();
    return true;
  }

  static row_declarations::Reference previous_reference(const row_initialization::CopyWrite& copy) {
    if (const auto* output=std::get_if<step_graph::Output>(&copy.preserved().basis.origin))
      return row_declarations::Output{copy.preserved().basis.node,output->index};
    return row_declarations::Written{copy.preserved().basis.node,copy.value.view.sid};
  }
  void declare_previous_rows(const row_declarations::Table& values) {
    for (size_t k=0;k<n_st;++k) {
      layout_previous_plans[k].reset();
      const auto* copy=S[k].row_init ? std::get_if<row_initialization::Copy>(&*S[k].row_init) : nullptr;
      if (!copy || !copy->write.reads_previous_rows()) continue;
      if (const auto* read=copy->write.ready_target()) {
        auto ready=describe_ready_row_source(g,order,S[k].node,*read);
        if (ready && row_declarations::same_view(ready->view,copy->write.value.view))
          layout_previous_plans[k]=SavedRowsPlan{std::move(ready->parent),copy->write.value.view};
        continue;
      }
      const auto source=previous_reference(copy->write);
      const auto* entry=values.entry(source);
      const auto* value=entry ? std::get_if<row_declarations::Declaration>(entry) : nullptr;
      if (!value || !row_declarations::same_view(value->view,copy->write.value.view) ||
          !std::holds_alternative<forward_row_values::Identity>(value->value.transform)) continue;
      const auto stride=value->value.rows.row_stride;
      if (stride<=0 || value->value.blocks>size_t(std::numeric_limits<int64_t>::max()/stride)) continue;
      const int64_t channels=int64_t(value->value.blocks)*stride;
      if (!row_declarations::merge_source(*value,{g.wp,g.m_total,channels,g.read_rows,0})) continue;
      layout_previous_plans[k]=SavedRowsPlan{source,copy->write.value.view,channels};
    }
  }
  void declare_scalar_reads(const row_declarations::Table& values) {
    for(size_t k=0;k<n_st;++k) {
      const auto* constant=S[k].row_init ? std::get_if<row_initialization::Constant>(&*S[k].row_init) : nullptr;
      const auto* operands=constant ? std::get_if<row_initialization::UniformOperands>(&constant->scalar) : nullptr;
      if(!operands)continue;
      scalar_rows[k].resize(operands->inputs.size());
      for(size_t argument=0;argument<operands->inputs.size();++argument) {
        const auto& read=operands->inputs[argument];
        if(!read.view.xdna)continue;
        if(read.producer) {
          const auto writer=row_declarations::writer_rows(values,*provenance,read);
          if(!writer || !std::holds_alternative<forward_row_values::Identity>(writer->declaration->value.transform))continue;
          const auto& parent=*writer->declaration;
          auto point=row_scalar_read::project(read.view,parent.view);
          if(!point || !row_scalar_read::byte_offset(*point,parent.value.rows))continue;
          const auto stride=parent.value.rows.row_stride;
          if(!parent.value.blocks || parent.value.blocks!=size_t((parent.view.sizes[1]-1)/stride+1) ||
              parent.value.blocks>size_t(std::numeric_limits<int64_t>::max()/stride))continue;
          scalar_rows[k][argument]=ScalarRowsPlan{SavedRowsPlan{writer->source,parent.view,int64_t(parent.value.blocks)*stride},std::move(*point)};
        } else {
          auto parent=describe_ready_row_source(nullptr,order,S[k].node,read);
          auto point=parent ? row_scalar_read::project(read.view,parent->view) : std::nullopt;
          if(point)scalar_rows[k][argument]=ScalarRowsPlan{SavedRowsPlan{std::move(parent->parent),parent->view},std::move(*point)};
        }
      }
    }
  }
  void require_saved_sources(SavedSources& values, size_t consumer, size_t event) const override {
    for (const auto& reference : unary_references) if (reference) values.require(*reference,consumer);
    for(const auto& operands:scalar_rows)
      for(const auto& scalar:operands) {
        if(!scalar)continue;
        const auto& parent=scalar->parent;
        if(const auto* boundary=std::get_if<row_input_projection::Boundary>(&parent.source))
          require_boundary_rows(values,*boundary,parent.view,consumer,order);
        else if(row_declarations::writer_node(parent.reference())<event)values.require(parent.reference(),consumer);
      }
    for (const auto& previous:layout_previous_plans) {
      if (!previous) continue;
      if (const auto* boundary=std::get_if<row_input_projection::Boundary>(&previous->source))
        require_boundary_rows(values,*boundary,previous->view,consumer,order);
      else if (row_declarations::writer_node(previous->reference())<event) values.require(previous->reference(),consumer);
    }
    for (const auto& source:copy_sources) {
      if (const auto* published=std::get_if<row_declarations::ChannelProjection>(&source)) {
        if (row_declarations::writer_node(published->source)<event) values.require(published->source,consumer);
      } else if (const auto* ready=std::get_if<ReadyRowSource>(&source))
        require_boundary_rows(values,ready->parent,ready->view,consumer,order);
    }
    for (const auto& stage : S)
      if (stage.parts && stage.parts->fixed() && stage.parts->producer && *stage.parts->producer < event)
        values.require(row_declarations::Output{*stage.parts->producer, 0}, consumer);
    for (const auto& projections : input_projections)
      for (const auto& input : projections)
        if (input) {
          if (const auto* parent = std::get_if<row_declarations::ChannelProjection>(&input->parent)) {
            if (row_declarations::writer_node(parent->source) < event) values.require(parent->source, consumer);
          } else if (const auto* boundary=std::get_if<row_input_projection::Boundary>(&input->parent)) {
            require_boundary_rows(values,*boundary,input->read.parent,consumer,order);
          }
        }
    for (const auto& plan : normal_windows)
      if (plan)
        for (const auto& output : plan->publications)
          if (output && row_declarations::writer_node(*output) < event) values.require(*output, consumer);
  }

  void declare_values(row_declarations::Table& values) const override {
    std::vector<size_t> nodes;
    for (const auto& stage : S) nodes.push_back(stage.node);
    for (size_t k = 0; k < n_st; ++k) {
      if (!row_values[k]) continue;
      const auto value = row_declarations::globalize(*row_values[k], nodes);
      if (S[k].row_init) {
        TORCH_CHECK(value, "written row value has no global producer");
        values.declare_written(*provenance, S[k].node, {row_initialization::view(*S[k].row_init), *value});
        continue;
      }
      const auto event=S[k].node;
      const auto& producer=*order.at(event);
      // These publishers install whole rows at their original out= write.
      // Use the exact weak destination, not the storage of the first operand.
      if (value && declares_whole_out_rows(k) && producer.out_meta.size()==1 &&
          producer.out_meta[0].alias_arg>=0 && !producer.weak_writes.empty()) {
        const auto argument=size_t(producer.out_meta[0].alias_arg);
        auto view=output_view(event,0,argument);
        if (view && view->offset==0 && step_graph::contiguous(*view) &&
            view->sizes==std::vector<int64_t>{g.B,cout_r[k],g.H,g.W} &&
            std::holds_alternative<forward_row_values::Identity>(value->transform)) {
          for (const auto& write:provenance->writes.at(event)) {
            const auto* alias=std::get_if<step_graph::AliasedOutput>(&write.origin);
            if (!alias || alias->index!=0 || alias->argument.index!=argument || !alias->argument.elements.empty() ||
                !row_declarations::same_view(*view,write.view)) continue;
            view->sid=write.view.sid;
            values.declare_written(*provenance,event,{*view,*value,compact_tconv_sigmoid(k)});
            break;
          }
        }
      } else {
        const auto view = output_view(event, 0, S[k].handler->same_view_argument);
        if (view && value) values.declare({event, 0}, {*view, *value});
      }
      // allocate_unary gives both fresh results the same row geometry, but
      // each result has its own storage, writer role and bounded publication.
      if (S[k].unary_outputs == unary_parameters::Outputs::ValueAndBuffer) {
        const auto buffer_view = output_view(S[k].node, 1);
        if (buffer_view && value) {
          auto buffer=*value;
          buffer.output=1;
          values.declare({S[k].node,1},{*buffer_view,std::move(buffer)});
        }
      }
    }
  }
  void declare_copy_sources(const row_declarations::Table& values) {
    for (size_t k=0;k<n_st;++k) {
      copy_sources[k]=UnboundProjection{};
      const auto* copy=S[k].row_init ? std::get_if<row_initialization::Copy>(&*S[k].row_init) : nullptr;
      if (!copy || S[k].input_projections[0]) continue;
      const auto& read=copy->write.value.assignments.back().source;
      if (!read.producer) {
        auto ready=describe_ready_row_source(g,order,S[k].node,read);
        const auto& geometry=copy->write.value.assignments.back().source_geometry;
        if (ready && (row_declarations::same_view(ready->view,read.view) ||
                      (geometry && row_declarations::same_view(ready->view,*geometry) &&
                       channel_writes::whole_reshape(read.view,ready->view)))) copy_sources[k]=std::move(*ready);
        continue;
      }
      auto parent=row_declarations::projected_channels(values,*provenance,read);
      if (!parent || parent->first!=0) continue;
      auto geometry=parent->parent.view;
      geometry.sid=read.view.sid; // projected_channels resolved the exact writer
      if (!row_declarations::same_view(parent->parent.view,read.view) &&
          !channel_writes::whole_reshape(read.view,geometry)) continue;
      std::optional<forward_row_values::Value> local;
      bool invalid=false;
      for (size_t producer=0;producer<n_st;++producer) {
        if (S[producer].node!=parent->parent.value.producer) continue;
        if (local || producer>=k || !row_values[producer]) { invalid=true;break; }
        local=parent->parent.value;
        local->producer=producer;
      }
      if (invalid) continue;
      if (local) copy_sources[k]=std::move(*local);
      else copy_sources[k]=std::move(*parent);
    }
  }
  void plan_row_handoffs(const row_declarations::Table& values) override {
    declare_scalar_reads(values);
    declare_previous_rows(values);
    declare_copy_sources(values);
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].raster_unary) continue;
      const auto* read = provenance->read(S[k].node,0);
      if (const auto writer = row_declarations::whole_raster(values,*provenance,*read)) {
        const auto& layout = writer->declaration->value.rows;
        auto& descriptor = unary_passes[k]->stream.recipe;
        if ((layout.row_stride != 64 && layout.row_stride != 128) || layout.row_stride < cin_r[k] ||
            !window_inputs::read_offset(layout,{g.wp,g.m_total,cin_r[k],descriptor.groups*R::kGroupOutRows,0})) continue;
        descriptor.in_cin = layout.row_stride;
        unary_layouts[k] = layout;
        unary_references[k] = writer->source;
      }
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].parts || !S[k].parts->fixed() || k1[k] || s2[k] || tc[k] || g.H % 2 || g.W % 2) continue;
      const auto& inputs = S[k].parts->inputs;
      merge_plans[k].resize(inputs.size());
      for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& part = inputs[i];
        if (part.up != 2) continue;
        const auto& stage = std::get<value_views::StageValue>(part.source);
        const auto* value = values.read({stage.producer, 0}, stage.view);
        if (!value) continue;
        const auto source = row_declarations::merge_source(*value,
            {ghalf.wp, ghalf.m_total, Grid::pad(part.channels), ghalf.read_rows, 0});
        if (!source) continue;
        int64_t alignment = (g.B % 256) * (ghalf.H % 256) % 256;
        alignment = alignment * (ghalf.W % 256) % 256;
        if (alignment * (source->row_stride % 256) % 256) continue;
        merge_plans[k][i] = MergePlan{*source, g.output_plan(g.m_total, source->output_width)};
      }
    }
    resolve_input_projections(values);
    declare_global_windows(values);
    declare_state_rows_inputs();
    declare_forward_schedule();
  }
  template<class Fn> void for_row_boundaries(Fn&& fn) {
    for (auto& operands:scalar_rows) for (auto& scalar:operands)
      if (scalar) if (auto* b=std::get_if<row_input_projection::Boundary>(&scalar->parent.source)) fn(*b);
    for (auto& previous:layout_previous_plans)
      if (previous) if (auto* b=std::get_if<row_input_projection::Boundary>(&previous->source)) fn(*b);
    for (auto& source:copy_sources) if (auto* ready=std::get_if<ReadyRowSource>(&source)) fn(ready->parent);
    for (auto& projections:input_projections) for (auto& input:projections)
      if (input) if (auto* b=std::get_if<row_input_projection::Boundary>(&input->parent)) fn(*b);
  }
  void rebind_row_versions() override { for_row_boundaries([&](auto& b){ read_boundary_version(b); }); }
  RowRecipe snapshot_row_recipe() override {
    for_row_boundaries([](auto& b){ b.version=unbound_row_stamp(); });
    auto recipe=row_recipe(*this,&Exec::scalar_rows,&Exec::layout_previous_plans,&Exec::copy_sources,
        &Exec::merge_plans,&Exec::input_projections,&Exec::normal_windows,&Exec::field_rows_sources,
        &Exec::raw_rows_sources,&Exec::bias_layouts,&Exec::unary_passes,&Exec::unary_layouts,&Exec::unary_references);
    std::vector<std::optional<NormalRecipe>> copies;
    for (const auto& copy:input_copy) copies.push_back(copy.recipe);
    return [recipe=std::move(recipe),copies=std::move(copies)](ExecBase& base){
      recipe(base);
      auto& exec=static_cast<Exec&>(base);
      for(size_t k=0;k<copies.size();++k) exec.input_copy[k].recipe=copies[k];
    };
  }

  bool prepare_data() {
    for (size_t k = 0; k < n_st; ++k) {
      // Untracked BatchNorm keeps cleared (undefined) running arguments.
      const auto* running = tensor_arg(node(k), 3);
      if (!coefficient_saves[k].empty() && running && running->defined()) {
        const auto* mean = tensor_arg(node(k), 3);
        const auto* variance = tensor_arg(node(k), 4);
        const int64_t count = g.B * g.H * g.W;
        const auto valid = [&](const at::Tensor* t) {
          if (!t || !is_xdna(*t) || t->scalar_type() != at::kBFloat16 || t->dim() != 1 ||
              t->numel() != cin_r[k] || !t->is_contiguous() || t->storage_offset() != 0 ||
              t->is_neg() || t->is_conj() || t->storage().nbytes() != size_t(t->numel()) * 2 ||
              marker_of(t->storage().unsafeGetStorageImpl()) || virtual_value_of(*t)) return false;
          auto* allocation = allocation_from_tensor(*t);
          if (!allocation || !allocation->bo || allocation->pending_value.load()) return false;
          std::lock_guard<std::mutex> guard(allocation->pending_mutex);
          return !allocation->pending_host_write;
        };
        if (count <= 1 || count > (int64_t(1) << 20) || !valid(mean) || !valid(variance) ||
            mean->storage().unsafeGetStorageImpl() == variance->storage().unsafeGetStorageImpl())
          return skip_stage(k, "unsafe tracked BatchNorm running operands");
        for (size_t i = 0; i < 2; ++i) {
          const auto read = provenance->read(size_t(S[k].node), i + 3);
          if (!read || (read->producer && !order.at(*read->producer)->done))
            return skip_stage(k, "tracked BatchNorm running writer is not complete");
          running_read_stamps[k][i] = allocation_stamp(*allocation_from_tensor(i ? *variance : *mean));
        }
      }
      const auto* copy=S[k].row_init ? std::get_if<row_initialization::Copy>(&*S[k].row_init) : nullptr;
      if (copy) {
        if (copy->write.whole_target()) {
          torch::jit::Stack arguments;
          if (node(k).done || !node_arguments(node(k),arguments) ||
              !whole_copy_target_matches(copy->write,adam_engine::tensor_argument_at(copy->write.copy.target,arguments,0)))
            return skip_stage(k,"a copy destination without exact whole storage");
        }
        if (copy->write.reads_previous_rows() && !layout_previous_plans[k])
          return skip_stage(k,"a copy predecessor without declared immutable rows");
        const auto& projection=input_projections[k][0];
        const bool declared=!std::holds_alternative<UnboundProjection>(copy_sources[k]) ||
            (projection && !std::holds_alternative<UnboundProjection>(projection->parent));
        if (!declared && std::holds_alternative<row_initialization::SnapshotRequired>(copy->source))
          return skip_stage(k,"a changing copy source without declared immutable rows");
        if (const auto* attached=std::get_if<LayoutAttachment>(&*layout_inputs[k]); declared && attached) {
          const auto* local=std::get_if<forward_row_values::Value>(&copy_sources[k]);
          if (!local || local->producer!=attached->producer || local->output!=0)
            return skip_stage(k,"a changing copy source with a different attached output role");
        }
      }
      for (size_t i=0;i<source_count(k);++i) {
        const size_t argument=S[k].scalar_tensor ? 1-i : i;
        const auto& declaration=S[k].input_projections[argument];
        if (declaration && std::holds_alternative<row_input_projection::ExternalRead>(*declaration) && !input_projections[k][i])
          return skip_stage(k,"an external slice without compatible ready full-parent rows");
      }
      bool projected = false;
      for (const auto& input : input_projections[k]) {
        if (!input) continue;
        projected = true;
        if (std::holds_alternative<UnboundProjection>(input->parent))
          return skip_stage(k, "a projected input without declared parent rows");
      }
      if (S[k].row_init || (!projected && std::string(S[k].handler->kind) != "add") ||
          node(k).out_meta.empty() || node(k).out_meta[0].alias_arg < 0) continue;
      torch::jit::Stack arguments;
      if (node(k).done || !node_arguments(node(k), arguments))
        return skip_stage(k, "an elementwise destination that is no longer live");
      // Recorded out= slots are weak writes, not retained stack tensors.
      const auto& target = adam_engine::tensor_argument_at({size_t(node(k).out_meta[0].alias_arg), {}}, arguments, 0);
      auto* storage = target.storage().unsafeGetStorageImpl();
      auto* allocation = is_xdna(target) ? xdna_allocation_of(storage) : nullptr;
      // A destination still pending (an in-place gradient sum into an
      // earlier node's lazy output) has no allocation yet: its writer runs
      // before this node's original event allocates the full storage, and
      // the event-time publisher rechecks it then.
      const bool pending = is_xdna(target) && marker_of(storage) != nullptr;
      if ((!allocation && !pending) || target.is_neg() || target.is_conj())
        return skip_stage(k, "an unsupported elementwise destination");
      const auto view = prepared_output_view(target);
      if (!prepared_results::whole_alias(view, view, storage->nbytes(), allocation ? allocation->bytes : storage->nbytes()))
        return skip_stage(k, "a partial elementwise output destination");
    }
    prepare_transforms();
    return buffers() && sources() && prepare_bias_inputs();
  }

  bool run() override {
    try {
      return execution_pipeline::run(*this);
    } catch (const SourceRegionOverflow& error) {
      return skip(error.what());
    }
  }

  DeferredNode& node(size_t k) const { return *order[S[k].node]; }
  // A skip that names its stage: a whole submission falls back for one.
  bool skip_stage(size_t k, const char* why) const {
    copy_receipt(&node(k),"decline",why);
    if (lazy_debug())
      std::fprintf(stderr, "lazy stage %zu (%s #%lu): %s\n", k, node(k).op.schema().name().c_str(),
                   (unsigned long)node(k).seq, why);
    return skip(why);
  }
  float act_slope(size_t k) {
    const auto& n = node(k);
    const auto& name = n.op.schema().name();
    return name == "aten::relu" || name == "aten::relu_" ? 0.f : float(n.inputs[1].toScalar().toDouble());
  }
  static conv_input_geometry::Shape shape(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.dim() == 4, "forward input geometry needs four dimensions");
    return {tensor.size(0), tensor.size(1), tensor.size(2), tensor.size(3)};
  }
  conv_input_geometry::Shape input_shape(size_t k) {
    return transforms[k] ? transforms[k]->input : shape(*tensor_arg(node(k), 0));
  }
  conv_input_geometry::Shape weight_shape(size_t k) {
    if (S[k].pixel_matrix) return S[k].pixel_matrix->effective_weight();
    return transforms[k] ? transforms[k]->weight : shape(*tensor_arg(node(k), 1));
  }
  bool shifted_input(size_t k) const {
    return transforms[k] && std::holds_alternative<conv_input_geometry::StemShift>(transforms[k]->transform);
  }
  const at::Tensor* conv_x(size_t k) { return ic[k] ? &*ic[k] : tensor_arg(node(k), 0); }
  const at::Tensor* conv_w(size_t k) { return tensor_arg(node(k), 1); }
  at::Tensor cpu_conv_weight(size_t k) {
    const auto& weight=*conv_w(k);
    ensure_host_current(weight);
    auto w=cpu_alias(weight).contiguous();
    if (S[k].pixel_matrix) return pixel_linear_weight_cpu(w,*S[k].pixel_matrix);
    if(!transforms[k]) return w;
    const auto& plan=*transforms[k];
    if(shifted_input(k)) {
      auto projected=at::zeros(std::vector<int64_t>(plan.weight.begin(),plan.weight.end()),w.options());
      stem_shift_taps(weight.size(2),plan.stride[0],plan.padding[0],weight.size(1),
          [&](int64_t ch0,int64_t ty,int64_t tx,int64_t ky,int64_t kx) {
            projected.narrow(1,ch0,weight.size(1)).select(3,tx).select(2,ty).copy_(w.select(3,kx).select(2,ky));
          });
      return projected;
    }
    return w.reshape(std::vector<int64_t>(plan.weight.begin(),plan.weight.end()));
  }
  size_t source_count(size_t k) const {
    return s2[k] || tc[k] ? 0 : S[k].handler->inputs;
  }
  void declare_input_projections() {
    // TODO(B3): route demanded views through compatible producer exports once
    // read-output ownership is explicit. Until then each read costs a private
    // NPU layout pass, not an unaligned DMA alias or a host pack.
    for (size_t k = 0; k < n_st; ++k)
      for (size_t i = 0; i < source_count(k); ++i) {
        const size_t argument = S[k].scalar_tensor ? 1 - i : i;
        const auto& read = S[k].input_projections[argument];
        if (!read) continue;
        const auto* known=std::get_if<row_input_projection::Read>(&*read);
        if (!known) continue;  // A boundary parent is parsed in the row-handoff pass.
        input_projections[k][i] = InputProjection{describe_projection(*known,g),UnboundProjection{}};
      }
  }
  void resolve_input_projections(const row_declarations::Table& values) {
    for (size_t k=0;k<n_st;++k)
      for (size_t i=0;i<source_count(k);++i) {
        const size_t argument=S[k].scalar_tensor ? 1-i : i;
        const auto& declaration=S[k].input_projections[argument];
        if (!declaration) continue;
        const auto* external=std::get_if<row_input_projection::ExternalRead>(&*declaration);
        if (!external) continue;
        auto ready=describe_boundary_projection(g,*provenance,order,S[k].node,external->value);
        if (ready) input_projections[k][i]=InputProjection{std::move(ready->format),std::move(ready->parent)};
      }
    for (size_t k = 0; k < n_st; ++k)
      for (auto& input : input_projections[k]) {
        if (!input || std::holds_alternative<row_input_projection::Boundary>(input->parent)) continue;
        auto plan = row_input_projection::project_input_rows(values, *provenance, input->read.value,
            g.conv_groups(128), program_stream::catalogue());
        // The output role owns storage identity. Shape-only declarations do
        // not carry the graph-local storage ID retained on the original read.
        if (!plan || !row_declarations::same_view(plan->source.parent.view, input->read.parent) ||
            plan->source.first != input->read.first || plan->source.channels != input->read.channels) continue;
        std::optional<forward_row_values::Value> local;
        bool ambiguous = false;
        for (size_t parent = 0; parent < n_st; ++parent) {
          if (S[parent].node != plan->source.parent.value.producer) continue;
          if (local || parent >= k || !row_values[parent]) { ambiguous = true; break; }
          local = row_values[parent];
          local->output=plan->source.parent.value.output;
        }
        if (ambiguous) continue;
        if (local) {
          if (local->producer >= k || local->blocks != plan->source.parent.value.blocks ||
              !std::holds_alternative<forward_row_values::Identity>(local->transform)) continue;
          input->parent = std::move(*local);
        } else {
          input->parent = std::move(plan->source);
        }
      }
  }
  bool plan_inputs() {
    using namespace forward_row_values;
    for (size_t k = 0; k < n_st; ++k) {
      for (size_t i0 = 0; i0 < source_count(k); ++i0) {
        // c - x, c * x, c + x: source 0 is the tensor (argument 1); source 1
        // (ones) is no argument, so its declaration stays the unread constant.
        const size_t i = S[k].scalar_tensor ? 1 - i0 : i0;
        const int parent = i ? S[k].src2 : S[k].src;
        if (S[k].input_projections[i]) {
          source_plans[k][i0] = Argument{S[k].node, i};
        } else if (parent >= 0) {
          if (size_t(parent) >= k || !row_values[size_t(parent)]) return skip("an undeclared forward row value");
          source_plans[k][i0] = *row_values[size_t(parent)];
        } else if (i == 0 && transforms[k]) {
          source_plans[k][i0] = PreparedInput{k};
        } else {
          source_plans[k][i0] = Argument{S[k].node, i};
        }
      }
    }
    return true;
  }
  Src row_source(const forward_row_values::Value& value) {
    TORCH_CHECK(value.output<=1,"forward row value has an invalid output role");
    if (value.output==1)
      TORCH_CHECK(S.at(value.producer).unary_outputs==unary_parameters::Outputs::ValueAndBuffer,
                  "forward secondary rows have no declared buffer");
    const auto& output=unary_output({value.producer,value.output});
    TORCH_CHECK(output, "forward producer rows are not allocated");
    Src s;
    for (size_t b = 0; b < value.blocks; ++b)
      s.at.push_back({output->bo, uint64_t(b) * uint64_t(value.rows.block_stride) * 2});
    s.rs = value.rows.row_stride;
    s.coef = forward_row_values::coefficient_stage(value).has_value();
    s.zero_channels = S.at(value.producer).row_init.has_value() &&
        std::holds_alternative<forward_row_values::Identity>(value.transform);
    if (const auto* act = std::get_if<forward_row_values::Activation>(&value.transform)) s.seg = act_segment(act->slope);
    return s;
  }
  std::optional<Src> projected_source(size_t k, size_t operand) {
    auto& projection = input_projections[k][operand].value();
    const auto* tensor = tensor_arg(node(k), projection.read.value.argument.index);
    if (!tensor || tensor->is_neg() || tensor->is_conj() || !tensor_view_matches(*tensor, projection.read.value.view))
      return std::nullopt;
    Src parent;
    if (const auto* local = std::get_if<forward_row_values::Value>(&projection.parent)) {
      parent = row_source(*local);
    } else {
      const auto* declared=std::get_if<row_declarations::ChannelProjection>(&projection.parent);
      const auto* boundary=std::get_if<row_input_projection::Boundary>(&projection.parent);
      if (!declared && !boundary) return std::nullopt;
      const row_declarations::Reference reference=declared ? declared->source : row_declarations::Reference{boundary->source};
      const auto* saved = saved_sources ? saved_sources->find(reference) : nullptr;
      const auto* rows = saved ? std::get_if<PublishedRowSource>(saved) : nullptr;
      if (!rows || !row_declarations::same_view(rows->view, projection.read.parent)) return std::nullopt;
      // Full logical view/version was checked above. Enumerate the declared
      // padded planes, including a partial last block, before selecting one.
      const int64_t physical_channels = declared ? int64_t(declared->parent.value.blocks) * declared->parent.value.rows.row_stride
                                                 : boundary->physical_channels;
      auto bound = published_row_targets(*tensor, g, physical_channels, *rows, keep);
      if (!bound) return std::nullopt;
      parent.at = std::move(bound->at);
      parent.rs = bound->rs;
    }
    if (parent.coef || !bind_projection_input(projection,
          OutsideSource{std::move(parent.at),parent.rs,std::move(parent.seg),parent.zero_channels})) return std::nullopt;
    Src compact;
    for (size_t block=0;block<projection.tiles.size();++block)
      compact.at.push_back(g.block(projection.rows,projection.width(),int64_t(block)));
    compact.rs = 128;
    compact.zero_channels = true;
    return compact;
  }
  void declare_state_rows_inputs() {
    for (size_t k=0;k<n_st;++k) {
      field_rows_sources[k]={};
      raw_rows_sources[k]={};
      if (!normal_recipes[k] || tc[k] || s2[k]) continue;
      for (size_t i=0;i<source_count(k);++i) {
        if (input_projections[k][i]) continue;
        const auto& source=source_plans[k][i];
        const auto* argument=source ? std::get_if<forward_row_values::Argument>(&*source) : nullptr;
        if (!argument) continue;
        const auto* tensor=tensor_arg(*order[argument->node],argument->operand);
        if (!tensor || tensor->dim()!=4 || tensor->size(0)!=g.B || tensor->size(1)!=cin_r[k] ||
            tensor->size(2)!=g.H || tensor->size(3)!=g.W) continue;
        const auto* read=provenance->read(argument->node,argument->operand);
        TORCH_CHECK(read,"state row input has no declared logical read");
        if (auto declared=describe_state_rows_read(g,*provenance,order,*read,*tensor,StateRowsMode::ConsumerPrologue))
          field_rows_sources[k][i]=StateRowsSource{{int(argument->node),int(argument->operand)},std::move(*declared),std::nullopt};
        else if(auto raw=describe_raw_rows_read(g,*provenance,order,*read))
          raw_rows_sources[k][i]=RawRowsSource{std::move(*raw),std::nullopt};
      }
    }
    // TODO(B4/D3): projected/opaque expressions and other consumer grids
    // need the same declared format prefix, not a CPU bridge.
  }
  std::optional<Src> source(size_t k, int i) {
    if (input_projections[k][size_t(i)]) return projected_source(k, size_t(i));
    const auto& declaration = source_plans[k][size_t(i)];
    TORCH_CHECK(declaration, "forward input has no logical source declaration");
    if (const auto* value = std::get_if<forward_row_values::Value>(&*declaration)) return row_source(*value);
    Src s;
    const at::Tensor* input = nullptr;
    if (const auto* argument = std::get_if<forward_row_values::Argument>(&*declaration)) {
      input = tensor_arg(*order[argument->node], argument->operand);
    } else {
      const size_t stage = std::get<forward_row_values::PreparedInput>(*declaration).stage;
      TORCH_CHECK(ic[stage], "forward transformed input is not prepared");
      input = &*ic[stage];
    }
    TORCH_CHECK(input, "forward boundary source has no tensor");
    const auto& t = *input;
    if (S[k].handler->prepare_inputs==&Exec::prepare_sum_inputs && cin_r[k]<=64 && cin[k]==128) {
      // A scheduled read must use its declared publication, not a newer
      // compatible-looking row owner. No host formatter for this route.
      std::optional<PublishedRowSource> live;
      const PublishedRowSource* stamped=nullptr;
      const auto reference=normal_windows[k]?normal_windows[k]->publications[size_t(i)]:std::nullopt;
      if (reference) {
        const auto* saved=saved_sources?saved_sources->find(*reference):nullptr;
        stamped=saved?std::get_if<PublishedRowSource>(saved):nullptr;
      } else {
        live=capture_row_storage(t.storage().unsafeGetStorageImpl());
        if (live) stamped=&*live;
        else if(is_xdna(t) && !virtual_value_of(t))return compact_copy_raster(t,prepared_output_view(t));
      }
      if (!stamped || stamped->rows.row_stride!=128 || !stamped->rows.zero_channels ||
          !stamped->rows.zero_padding) return std::nullopt;
      const auto published=published_row_input(t,g,128,*stamped,keep);
      if (!published) return std::nullopt;
      s.at=std::move(published->at);
      s.rs=published->rs;
      s.zero_channels=published->zero_channels;
      return s;
    }
    if(auto& raw=raw_rows_sources[k][size_t(i)]) {
      raw->prepare(t,g,t.size(1),order,read_event);
      // Bind one BO view per plane in the consumer's Core C format (128 lanes, or one narrow 64).
      // Bound: one view per 128-channel block; binding views for one replayed stream.
      for(int64_t block=0;block<Grid::blocks(t.size(1));++block)
        s.at.push_back(g.block(raw->prepared->rows,t.size(1),block));
      s.rs=Grid::bw(t.size(1));s.zero_channels=true;
      return s;
    }
    if (auto& field=field_rows_sources[k][size_t(i)]) {
      if (auto operand=borrow_state_rows_read(field->declaration,t)) {
        auto& prepared=field->prepared;
        prepared.emplace(std::move(*operand),g,t.size(1));
        // Bind each physical Core-C-width (128 channels, or one narrow 64) plane; this only builds views.
        // Bound: one view per 128-channel block; binding views for one replayed stream.
        for (int64_t block=0;block<Grid::blocks(t.size(1));++block) s.at.push_back(g.block(prepared->rows,t.size(1),block));
        s.rs=Grid::bw(t.size(1));
        s.seg=prepared->source.transform;
        s.zero_channels=true;
        return s;
      }
    }
    if (saved_sources && normal_windows[k]) {
      const auto& output = normal_windows[k]->publications[size_t(i)];
      const auto* publication = output ? saved_sources->find(*output) : nullptr;
      if (const auto* rows = publication ? std::get_if<PublishedRowSource>(publication) : nullptr)
        if (auto published = published_row_input(t, g, cin[k], *rows, keep)) {
          s.at = std::move(published->at);
          s.rs = published->rs;
          s.zero_channels = published->zero_channels;
          return s;
        }
    }
    // A completed, exact row publication also exists after an ordered slice
    // write that is outside this sum's selected submission. Bind that
    // allocation/version, not a host projection of the compact alias.
    if (S[k].handler->prepare_inputs==&Exec::prepare_sum_inputs && t.size(1)<128) {
      if (const auto stamped=capture_row_storage(t.storage().unsafeGetStorageImpl());
          stamped && stamped->rows.row_stride==128 && stamped->rows.zero_channels) {
        if (auto published=published_row_input(t,g,cin[k],*stamped,keep)) {
          s.at=std::move(published->at);
          s.rs=published->rs;
          s.zero_channels=published->zero_channels;
          return s;
        }
      }
    }
    if (normal_recipes[k] && is_xdna(t) && t.dim()==4 && t.scalar_type()==at::kBFloat16 &&
        t.is_contiguous() && !t.storage_offset() && !virtual_value_of(t)) {
      // This is a standalone ingress only for compact storage, never a
      // substitute for an attached fragment or a stamped row publication.
      if (normal_windows[k] && normal_windows[k]->publications[size_t(i)]) return std::nullopt;
      return compact_copy_raster(t,prepared_output_view(t));
    }
    // A plain wide boundary already has a consumer-owned blocked formatter.
    // Use it before outside_source packs a wide row that would be discarded.
    if (const auto prepare = S[k].handler->prepare_boundary) {
      (this->*prepare)(k, t, s);
      if (!s.at.empty()) return s;
    }
    auto o = outside_source(t, g, cin[k], host, keep);
    if (!o) return std::nullopt;
    s.at = o->at;
    s.rs = o->rs;
    s.seg = o->seg;
    if (const auto prepare = S[k].handler->prepare_boundary) (this->*prepare)(k, t, s);
    return s;
  }
  void prepare_sum_boundary(size_t k, const at::Tensor& t, Src& s) {
    // Preserve the existing boundary pack of a wide plain sum input.
    if (Grid::blocks(cin[k]) > 1 && s.rs != 128 && !s.seg && !virtual_value_of(t)) {
      s.at = host.blocks(t, g);
      s.rs = 128;
    }
  }
  bool cat_parts(size_t k) {
    auto v = virtual_value_of(*tensor_arg(node(k), 0));
    if (!v || v->rows || v->composite != XdnaVirtualValue::Composite::None) return true;  // not a cat / upsample
    bool cat = v->segments.size() > 1;
    for (const auto& sg : v->segments) cat = cat || sg.up != 1;
    if (!cat) return true;
    // Topology does not require source bytes. Resolve source readers only
    // after this path actually needs the composite, not for a field prefix.
    v = consumable_value_of(*tensor_arg(node(k), 0));
    if (!v) return true;
    // TODO(step 5): stride-2/transposed composites need phase-aware sources.
    if (s2[k] || tc[k]) return false;
    // Source j of a parts read sits at stream region j (256 MiB): an eager
    // cat with a larger part (B4 584x564 128-channel parts) is read as one
    // materialized tensor instead, as the planner does for a recorded one.
    // TODO(step 7): the materialization is a host copy of the whole cat.
    if (!declared_parts[k]) {
      const bool fits = std::all_of(v->segments.begin(), v->segments.end(), [&](const auto& sg) {
        const auto& grid = sg.up == 2 ? ghalf : g;
        return uint64_t((grid.m_total + 2 * grid.wp + 3) * Grid::pad(sg.source.size(1)) * 2) <= kRegion;
      });
      if (!fits) {
        make_source_readable(*tensor_arg(node(k), 0));
        return true;
      }
    }
    keep.push_back(v);
    // TODO(B3/B5): future opaque producers and pending boundary encodings still
    // need recipes. Keep their binder until metadata can describe expansion.
    const auto* declared = declared_parts[k] ? &*declared_parts[k] : nullptr;
    TORCH_CHECK(!declared || declared->size() == v->segments.size(), "forward composite part count changed");
    const auto* publication = saved_sources && S[k].parts && S[k].parts->producer
        ? saved_sources->find(row_declarations::Output{*S[k].parts->producer, 0}) : nullptr;
    const auto* saved = publication ? std::get_if<CompositeSource>(publication) : nullptr;
    if (saved && (saved->value.lock() != v || saved->parts.size() != v->segments.size())) saved = nullptr;
    size_t part = 0;
    for (const auto& sg : v->segments) {
      if (sg.dy || sg.dx || (sg.up != 1 && sg.up != 2) || (sg.up == 2 && (g.H % 2 || g.W % 2))) return false;
      Part pt;
      pt.c = declared ? (*declared)[part].channels : sg.source.size(1);
      TORCH_CHECK(!declared || (pt.c == sg.source.size(1) && (*declared)[part].up == sg.up),
                  "forward composite geometry changed after declaration");
      ++part;
      pt.ch0 = part_chunks[k];
      const auto* captured = saved ? &saved->parts[part - 1] : nullptr;
      const auto* published = captured && captured->channels == pt.c && captured->up == sg.up ? &captured->rows : nullptr;
      auto o = outside_source(sg.source, sg.up == 2 ? ghalf : g, Grid::pad(pt.c), host, keep, 0, published);
      if (!o || o->seg) return false;
      if (sg.affine || sg.act != XdnaAct::None) pt.src.seg = sg;
      pt.src.rs = o->rs;
      if (sg.up == 1) {
        pt.src.zero_channels = o->zero_channels && !pt.src.seg;
        pt.src.at = o->at;
      } else {
        if ((o->rs != 64 && o->rs != 128) || g.B * ghalf.H * ghalf.W * o->rs % 256) return false;  // conv3x3w MERGE_OBJ
        pt.half = o->at;
        pt.cm = o->at.size() > 1 ? Grid::pad(pt.c) : o->rs;
        const auto* plan = part <= merge_plans[k].size() && merge_plans[k][part - 1] ? &*merge_plans[k][part - 1] : nullptr;
        if (plan && plan->source.row_stride == o->rs && plan->source.blocks == o->at.size() && plan->source.output_width == pt.cm) {
          pt.merged = g.out(plan->output);
          g_merge_plans_used.fetch_add(1, std::memory_order_relaxed);
        } else {
          // TODO(B3/B4): materialized/opaque source formats still need global
          // publication and bounded lifetimes, not a guessed producer layout.
          pt.merged = g.out(g.m_total, pt.cm);
        }
        // The merge publishes one view per existing 128-channel window plane, not one dispatch per view.
        for (size_t b = 0; b < o->at.size(); ++b) pt.src.at.push_back(g.block(pt.merged, pt.cm, int64_t(b)));
      }
      part_chunks[k] += Grid::pad(pt.c) / 64;
      parts[k].push_back(std::move(pt));
    }
    return true;
  }
  // Only the declared producer emits split runs, one per input block: rows of 4
  // cin channels, block b at channel b * 128 of each phase.
  void emit_split(size_t k) {
    const auto* declared = split_rows(k);
    if (!declared || declared->producer != k) return;
    const auto& plan = std::get<SplitRows>(auxiliary[k]);
    auto descriptor = window_stream::describe(plan.split.recipe, split_src[k]->rs);
    // One template replayed per input block (two or more); a single block
    // stays a single direct stream. No per-block fan-out: every
    // block-varying port is banked (bind, split arm).
    if (plan.blocks >= 2) descriptor.block_replay = plan.blocks;
    split_st[k] = stream.size();
    add_stream(stream, descriptor);
  }
  // The prologue object of chunk `chunk` of a c-channel source.
  void object(uint8_t* o, const Src& s, int64_t chunk, int64_t c) {
    if (s.coef || s.raw) std::memset(o, 0, kObj);  // the coef stage writes it; raw: enable 0, the core skips it
    else write_prologue_object(o, s.seg ? &*s.seg : nullptr, chunk * R::kKStep, c, g.wp, g.H, g.m_total, 0);
  }

  // Per stage variant: its streams, host objects and results (the phase
  // methods below dispatch on the variant).
  void streams_tconv(size_t k) {
    const auto& plan = tap_recipes.at(k).value();
    const auto& input = *tcr[k].x;
    window_stream::InputLayouts layouts{};
    layouts[0] = {input.rs, input.at.size()};
    const auto descriptor = window_stream::describe(plan.recipe, layouts);
    tcr[k].s0 = stream.size();
    // Four phase passes and the merge per op, each replayed per 128-channel
    // block (phases are a constant four); a single block stays five direct
    // streams. The merge reuses the declared template. No per-block fan-out.
    if (plan.blocks >= 2) {
      for (int phase = 0; phase < 4; ++phase) {
        auto replay = descriptor;
        replay.block_replay = plan.blocks;
        add_stream(stream, replay);
      }
      auto merge = tconv_merges.at(k).value();
      merge.block_replay = plan.blocks;
      add_stream(stream, merge);
      return;
    }
    // Four phase passes and the merge (constant: the four stride-2 parity
    // phases); a single block stays five direct streams.
    for (int phase = 0; phase < 4; ++phase) add_stream(stream, descriptor);
    stream.push_back(geometry_streams[k].at(0));
  }

  WindowStream describe_s2_geometry(size_t k) const {
    const bool nr = Grid::narrow(cout[k]);
    // The 4 phases of the input as one direct-rows input of 4 cin channels,
    // phase p's chunks in tap class p + 1 (conv3x3w.TAPS; a 4x4 TAPS4).
    // A 1x1 reads only phase (0, 0): the first cin / 64 chunks, class 1.
    // A bias: one more class-1 chunk (phase (0, 0) holds the centre tap)
    // reading ones (ones_rows), so the input is 2-3 sources: phase (0, 0)'s
    // chunks, the ones, the other phases' chunks (s2_targets).
    const int64_t n = cin[k] / 64, nb = bias[k] ? 1 : 0, i4 = 4 * cin[k], r = k1[k] ? 0 : n;
    // Its split runs (one per input block, rows of 4 cin channels: block b
    // at channel b * 128 of each phase), then every phase chunk with the
    // input's prologue (a 1x1: phase (0, 0), class 1).
    auto s = g.conv(cout[k]);
    s.chunks = (k1[k] ? n : 4 * n) + nb;
    if (!bias[k]) s.in_cin = i4;
    else if (k1[k]) s.srcs = {{n, i4}, {1, 64}};
    else s.srcs = {{n, i4}, {1, 64}, {3 * n, i4}};
    s.classes = {0, n + nb, r, r, r};
    s.prologue = !std::holds_alternative<SplitRows>(auxiliary[k]) ? 0 : k1[k] ? 2 : 30;
    s.narrow = nr;
    s.stats = stats[k];
    s.kernel = k4[k] ? 4 : 0;
    return s;
  }
  void declare_conv_geometry_streams(size_t k) {
    if (tc[k]) {
      program_stream::WindowSelectors fields{};
      fields[program_stream::selector_index("prologue")] = 16;
      std::vector<window_stream::TapSource> sources;
      if (bias[k]) sources.push_back(window_stream::FixedRows{1, 64, 0});
      sources.push_back(window_stream::InputRows{0, cin[k] / 64, 4});
      window_stream::TapRows recipe{{gup.conv_groups(cout[k]), gup.wp, Grid::narrow(cout[k]),
                                    program_stream::window_features(fields)}, std::move(sources), 16, bias[k] ? 4 : 0};
      auto selected = program_stream::catalogue().select_features("conv3x3w", recipe.matrix.features);
      tap_recipes[k] = TapRecipe{std::move(recipe), std::move(selected.needs), Grid::blocks(cout[k])};
      tconv_merges[k] = g.merge(Grid::bw(cout[k]) / 64);
      add_stream(geometry_streams[k], *tconv_merges[k]);
      return;
    }
    if (!s2[k]) return;
    add_stream(geometry_streams[k], describe_s2_geometry(k));
  }
  void streams_s2(size_t k) {
    emit_split(k);
    // One template replayed per 128-channel block (two or more blocks);
    // a single block stays a single direct stream. No per-block fan-out:
    // every block-varying port is banked (bind_conv_inputs).
    if (Grid::blocks(cout[k]) >= 2) {
      auto replay = describe_s2_geometry(k);
      replay.block_replay = Grid::blocks(cout[k]);
      sk[k].push_back(stream.size());
      add_stream(stream, replay);
      return;
    }
    // A single block's stream (constant: one).
    sk[k].push_back(stream.size());
    stream.push_back(geometry_streams[k].at(0));
  }

  WindowStream describe_max_geometry(size_t k) const {
    // Max mode: [its split,] per 64-channel chunk a window reduce over the
    // taps (stride 2: the phase classes of the split's rows, sources at
    // phase p's chunk; stride 1: class 0 of the input's rows), into rows
    // of 2 cin (max, index).
    WindowStream s;
    s.groups = g.groups;
    s.wp = g.wp;
    s.out_rs = cin[k] > 64 ? 2 * cin[k] : 0;
    s.kernel = psh[k].s == 2 && psh[k].k == 2 ? 2 : 0;
    s.max = true;
    if (psh[k].s == 2) {
      const int64_t r4 = 4 * cin[k];
      s.chunks = 4;
      s.srcs = {{1, r4}, {1, r4}, {1, r4}, {1, r4}};
      s.classes = {0, 1, 1, 1, 1};
      s.prologue = 30;
    } else {
      s.chunks = 1;
      // Source preparation already requires one bw(cin) row block.
      s.in_cin = Grid::bw(cin[k]);
      s.prologue = 1;
    }
    return s;
  }
  void declare_max_geometry_streams(size_t k) {
    if (!mx[k]) return;
    add_stream(geometry_streams[k], describe_max_geometry(k));
  }
  void streams_max(size_t k) {
    emit_split(k);
    // Max mode: one template replayed per 64-channel chunk (two or more);
    // a single chunk stays a single direct stream. No per-chunk fan-out:
    // every chunk-varying port is banked (bind, max arm).
    mx_st[k] = stream.size();
    if (cin[k] / 64 >= 2) {
      auto replay = describe_max_geometry(k);
      replay.block_replay = cin[k] / 64;
      add_stream(stream, replay);
      return;
    }
    // A single chunk's stream (constant: one).
    stream.push_back(geometry_streams[k].at(0));
  }

  // After the merges (they write the upsampled parts' full-grid rows), before
  // the conv's own streams (the schedule's optional entry precedes them).
  void streams_input_copy(size_t k) {
    auto& copy = input_copy[k];
    if (!copy.recipe) return;
    // A part whose prologue the coefficient stage writes (src.coef) has its
    // objects only in the conv's own B buffers, never in a copy's.
    bool whole = true, planes = cin[k] > 64;
    for (size_t i = 0; i < parts[k].size(); ++i) {
      const auto& pt = parts[k][i];
      if (pt.src.coef || pt.src.raw) return;
      whole = whole && pt.c % 128 == 0 && pt.src.rs == 128 && pt.ch0 % 2 == 0;
      // Planes: every part from a chunk start, whole chunks but the last
      // (8-channel groups: the dW drops padded columns), rows of whole chunks.
      // A last part of host rows (an image) may end anywhere: its padded
      // channels are 0 (XdnaConvRows::zero_channels).
      const bool last = i + 1 == parts[k].size();
      planes = planes && pt.src.rs % 64 == 0 &&
               (last ? pt.c % 8 == 0 || pt.src.zero_channels : pt.c % 64 == 0);
    }
    if (!whole && !planes) return;
    copy.planes = !whole;
    copy.out = g.out(g.output_plan(g.gs * kSumGroupRows, cin[k]));
    copy.ones = ones_source(Grid::bw(cin[k])).at[0];
    copy.input = *tensor_arg(node(k), 0);
    for (const auto& pt : parts[k]) {
      window_stream::InputLayouts layouts{};
      layouts[0] = {copy.planes ? pt.src.rs : 128, 1};
      layouts[1] = {128, 1};
      auto recipe = copy.recipe->recipe;
      if (copy.planes) {
        auto& sum = std::get<window_stream::Sum>(recipe);
        sum.channels = 64;
        sum.output_stride = Grid::bw(cin[k]);
      }
      const auto descriptor = window_stream::describe(recipe, layouts);
      // One stream per part, replayed over its chunks (two or more); a
      // single chunk stays a single direct stream. No per-chunk fan-out:
      // every chunk-varying port is banked (bind_input_copy).
      const int64_t n = copy.planes ? (pt.c + 63) / 64 : int64_t(pt.src.at.size());
      auto replay = descriptor;
      if (n >= 2) replay.block_replay = n;
      const size_t at = stream.size();
      copy.streams.push_back(at);
      add_stream(stream, replay);
      for (int64_t b = 0; b < n; ++b) copy.blocks.push_back({&pt, b, at});
    }
  }
  void host_input_copy(size_t k) {
    auto& copy = input_copy[k];
    size_t slot = 0;
    // Per chunk: the part's chunk packet (banked per chunk at bind).
    for (const auto& entry : copy.blocks) {
      const auto& [pt, b, stream] = entry;
      (void)stream;
      const int64_t planes = copy.planes ? 1 : 2;
      auto key = prologue_key(g);
      key.add(k, slot++, b, planes, pt->c, pt->src.coef, pt->src.raw);
      PacketBuild packet("fwd_input_copy", nullptr, key, size_t(2 * planes) * kObj);
      if (!pt->src.coef && !pt->src.raw) append_prologue(key, pt->src.seg ? &*pt->src.seg : nullptr, pt->c);
      packet.update.field(0, pt->src.coef ? std::nullopt : std::optional<PacketSignature>{{std::move(key), {}}}, [&] {
      auto* o = packet.bytes;
      for (int64_t ch = 0; ch < planes; ++ch) {
        const int64_t chunk = copy.planes ? b : b * 2 + ch;
        object(o + static_cast<size_t>(ch * 2) * kObj, pt->src, chunk, pt->c);
        object(o + static_cast<size_t>(ch * 2 + 1) * kObj, Src{}, chunk, pt->c);
      }
      });
      packet.finish();
      copy.b.push_back(packet.bb);
    }
  }
  void bind_input_copy(size_t k) {
    auto& copy = input_copy[k];
    // Blocks arrive part-major (streams_input_copy pushes each part's
    // chunks together); each part's stream binds chunk 0 and banks every
    // chunk's views (ports 0, 1, 2). No per-chunk fan-out.
    for (size_t i = 0; i < copy.blocks.size();) {
      const auto& first = copy.blocks[i];
      size_t j = i;
      while (j < copy.blocks.size() && copy.blocks[j].part == first.part &&
             copy.blocks[j].stream == first.stream) ++j;
      const int64_t chunks = int64_t(j - i);
      TORCH_CHECK(chunks >= 1, "replayed copy part has no chunks");
      auto& t = targets[first.stream];
      const auto* pt = first.part;
      std::vector<std::vector<Target>> x_b, b_b, c_b;
      for (size_t h = i; h < j; ++h) {
        const int64_t b = copy.blocks[h].block;
        TORCH_CHECK(copy.b[h]->bo, "replayed copy packet does not match the chunk walk");
        std::vector<Target> x, c;
        if (copy.planes) {
          // Chunk b of the part (64 channels of its rows) into chunk
          // ch0 + b of the output: block q / 2, channels 64 (q % 2).
          const int64_t per = pt->src.rs / 64, q = pt->ch0 + b;
          Target in = pt->src.at[size_t(b / per)], out = g.block(copy.out, cin[k], q / 2, true);
          in.off += static_cast<uint64_t>(b % per) * 128;
          out.off += static_cast<uint64_t>(q % 2) * 128;
          x = {in, copy.ones};
          c = {out};
        } else {
          x = {pt->src.at[size_t(b)], copy.ones};
          c = {g.block(copy.out, cin[k], pt->ch0 / 2 + b, true)};
        }
        if (h == i) {
          t[0] = x;
          t[1] = {{copy.b[h]->bo, 0}};
          t[2] = c;
        }
        x_b.push_back(std::move(x));
        b_b.push_back({Target{copy.b[h]->bo, 0}});
        c_b.push_back(std::move(c));
      }
      if (chunks >= 2) {
        bank_replay_port(t, 0, x_b);
        bank_replay_port(t, 1, b_b);
        bank_replay_port(t, 2, c_b);
      }
      i = j;
    }
  }
  // The copy as the input's value: the same data, now zero-padded rows a
  // dW reads in place (conv_direct_input). The write epoch stays: no write.
  void publish_input_copy(size_t k) {
    auto& copy = input_copy[k];
    if (copy.streams.empty()) return;
    auto r = g.rows_tensor(copy.out, cin_r[k], 0, true);
    virtual_value_of(r)->rows->zero_channels = parts[k].back().src.zero_channels;
    auto* allocation = allocation_from_tensor(copy.input);
    {
      std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
      allocation->virtual_value = virtual_value_of(r);
    }
    copy.input = at::Tensor();
    g_input_copies.fetch_add(1, std::memory_order_relaxed);
  }

  // The copies' sum kernel, declared with the schedule: zero or more runs
  // (none when the parts fall back to one materialized input).
  void schedule_input_copy(size_t k) {
    if (!S[k].copy_input || !S[k].parts) return;
    auto& copy = input_copy[k];
    copy.recipe = window_stream::require_program(
        window_stream::Normal{window_stream::Sum{g.gs, g.wp, Grid::bw(cin[k]), int64_t(1) << 8}},
        program_stream::catalogue());
    program_stages.emplace_back(copy.recipe->needs, true);
  }
  void streams_cat_conv(size_t k) {
    const auto& recipe = std::get<window_stream::Convolution>(normal_recipes.at(k).value().recipe);
    // Parts are padded separately. Their real chunk total can differ from
    // the padded concatenated width retained by the ordinary input recipe.
    std::vector<std::pair<int64_t, int64_t>> sources;
    for (auto& pt : parts[k]) {
      const int64_t per = Grid::pad(pt.c) / 64 / int64_t(pt.src.at.size());
      for (size_t b = 0; b < pt.src.at.size(); ++b) sources.emplace_back(per, pt.src.rs);
    }
    // One merge stream per merged part, replayed over the part's blocks
    // (two or more); a single-block part stays a single direct stream.
    // Parts are an op constant, blocks replay inside one template each.
    for (auto& pt : parts[k]) {
      if (!pt.merged) continue;
      auto merge = g.merge(pt.src.rs / 64);
      if (pt.src.at.size() >= 2) merge.block_replay = int64_t(pt.src.at.size());
      merge_runs.push_back({&pt, 0, stream.size()});
      add_stream(stream, merge);
    }
    streams_input_copy(k);
    if (bias[k]) sources.emplace_back(1, 64);
    // Keep the composite ABI's explicit list even for one source buffer.
    window_stream::MatrixOperands operands{part_chunks[k] + int64_t(bool(bias[k])),
        window_stream::SourceRows{std::move(sources)}, std::nullopt, k1[k]?2:1, 0};
    if(k1[k]) operands.classes=std::array<int64_t,5>{0,part_chunks[k]+int64_t(bool(bias[k])),0,0,0};
    else if (bias[k]) operands.classes = std::array<int64_t, 5>{part_chunks[k], 1, 0, 0, 0};
    auto matrix = recipe.taps.matrix;
    matrix.exports = recipe.exports;
    const auto s = window_stream::describe(matrix, std::move(operands));
    if (!exports[k].empty()) export_streams[k] = s;
    // One template replayed per 128-channel block (two or more blocks);
    // a single block stays a single direct stream. No per-block fan-out:
    // every block-varying port is banked (bind_conv_inputs).
    if (Grid::blocks(cout[k]) >= 2) {
      auto replay = s;
      replay.block_replay = Grid::blocks(cout[k]);
      sk[k].push_back(stream.size());
      add_stream(stream, replay);
      return;
    }
    // A single block's stream (constant: one).
    sk[k].push_back(stream.size());
    add_stream(stream, s);
  }

  window_stream::Normal describe_conv_recipe(size_t k) {
    if (S[k].pixel_matrix) {
      auto recipe=S[k].pixel_matrix->recipe(g.conv_groups(cout[k]),g.wp,stats[k],bool(bias[k]));
      recipe.exports=export_recipes[k];
      return recipe;
    }
    window_stream::Convolution recipe{g.conv_groups(cout[k]), g.wp, cin[k], Grid::narrow(cout[k]),
                                      bool(bias[k]), k1[k], stats[k]};
    recipe.exports = export_recipes[k];
    return recipe;
  }
  window_stream::Normal describe_sum_recipe(size_t k) {
    window_stream::Sum recipe{g.gs, g.wp, Grid::bw(cin[k]), S[k].combine};
    recipe.exports = export_recipes[k];
    recipe.statistics = stats[k];
    // Every division carries the divide mode: the divisor is known only at
    // execution (a run-time constant tensor).
    recipe.divide = S[k].scalar == "div";
    return recipe;
  }
  void declare_normal_recipes() {
    for (size_t k = 0; k < n_st; ++k) {
      normal_recipes[k].reset();
      const auto describe = S[k].handler->describe_normal_recipe;
      if (!source_count(k) || !describe) continue;
      auto recipe = (this->*describe)(k);
      normal_recipes[k] = window_stream::require_program(std::move(recipe), program_stream::catalogue());
    }
  }
  void declare_slice_sum_rows() {
    for (size_t k=0;k<n_st;++k) {
      const auto event=S[k].node;
      if (node(k).op.schema().name()!="aten::add" || S[k].handler->prepare_inputs!=&Exec::prepare_sum_inputs ||
          !S[k].scalar.empty() || S[k].subtract || S[k].combine || cout_r[k]>64 || stats[k] ||
          export_recipes[k].count || !users[k].empty() || node(k).out_meta.size()!=1 || node(k).out_meta[0].alias_arg>=0)
        continue;
      const auto is_copy=[&](size_t i) {
        const auto* read=provenance->read(event,i);
        if (!read || !read->producer || *read->producer>=event ||
            order.at(*read->producer)->op.schema().name()!="aten::_copy_from") return false;
        const auto local=i==0?S[k].src:S[k].src2;
        return local<0 || (layout_inputs[size_t(local)] && cout[size_t(local)]==128 &&
            std::holds_alternative<LayoutMaterialize>(*layout_inputs[size_t(local)]));
      };
      const bool first_copy=is_copy(0), second_copy=is_copy(1);
      if (!first_copy || !second_copy) continue;
      // Widen only completed slice-copy sums read as dY, not every narrow
      // elementwise op. Both halves are arithmetic zeros beyond the logical
      // channels, rather than an unwritten high half in a wider allocation.
      for (size_t consumer=event+1;consumer<order.size();++consumer) {
        if (order[consumer]->op.schema().name()!="aten::convolution_backward_overrideable") continue;
        const auto* grad=provenance->read(consumer,0);
        const bool exact=grad && grad->producer==event && grad->view.offset==0 && step_graph::contiguous(grad->view) &&
            grad->view.sizes==std::vector<int64_t>{g.B,cout_r[k],g.H,g.W};
        if (slice_sum_handoff::admit(cout_r[k],first_copy,second_copy,exact)) {
          cin[k]=cout[k]=slice_sum_handoff::pitch;
          break;
        }
      }
    }
  }
  WindowStream describe_normal_window(size_t k, const InputLayouts& inputs, const char* path) {
    try {
      return window_stream::describe(normal_recipes.at(k).value().recipe, inputs);
    } catch (const window_stream::IncompleteTapRows& error) {
      throw window_stream::IncompleteTapRows(std::string(error.what()) + " stage=" + std::to_string(k) +
          " event=" + std::to_string(S[k].node) + " path=" + path);
    }
  }
  void declare_normal_windows() {
    declare_normal_recipes();
    for (size_t k = 0; k < n_st; ++k) {
      const auto describe = S[k].handler->describe_normal_recipe;
      const size_t count = source_count(k);
      if (!describe || !count) continue;
      InputLayouts inputs{};
      bool complete = true;
      for (size_t i = 0; i < count; ++i) {
        const auto& source = source_plans[k][i];
        const auto* value = source ? std::get_if<forward_row_values::Value>(&*source) : nullptr;
        if (!value) { complete = false; break; }
        inputs[i] = {value->rows.row_stride, value->blocks};
      }
      // TODO(B3/B5): boundary/composite/prerequisite layouts must be declared
      // before they can use this early path. Never inspect future runtime rows.
      if (complete) normal_windows[k] = NormalWindow{inputs, describe_normal_window(k, inputs, "local declaration")};
    }
  }
  void declare_global_windows(const row_declarations::Table& values) {
    for (size_t k = 0; k < n_st; ++k) {
      const auto describe = S[k].handler->describe_normal_recipe;
      const size_t count = source_count(k);
      if (!describe || !count || normal_windows[k]) continue;
      InputLayouts inputs{};
      std::array<std::optional<row_declarations::Reference>, 2> publications{};
      bool complete = true;
      for (size_t i = 0; i < count; ++i) {
        if (input_projections[k][i]) {
          inputs[i] = {128, input_projections[k][i]->tiles.size()};
          continue;
        }
        const auto& source = source_plans[k][i];
        if (const auto* value = source ? std::get_if<forward_row_values::Value>(&*source) : nullptr) {
          inputs[i] = {value->rows.row_stride, value->blocks};
          continue;
        }
        const auto* argument = source ? std::get_if<forward_row_values::Argument>(&*source) : nullptr;
        const auto* read = argument ? provenance->read(argument->node, argument->operand) : nullptr;
        const auto writer = read ? row_declarations::writer_rows(values, *provenance, *read) : std::nullopt;
        const auto* value = writer && row_declarations::same_view(writer->declaration->view,read->view)
            ? writer->declaration : nullptr;
        const auto rows = value ? row_declarations::merge_source(*value, {g.wp, g.m_total, cin[k], g.read_rows, 0})
                                : std::nullopt;
        if (!rows) { complete = false; break; }
        inputs[i] = {rows->row_stride, rows->blocks};
        if (std::holds_alternative<forward_row_values::Identity>(value->value.transform))
          publications[i] = writer->source;
      }
      if (complete) normal_windows[k] = NormalWindow{inputs, describe_normal_window(k, inputs, "global declaration"), LayoutContract::Conditional, publications};
    }
  }
  WindowStream normal_window(size_t k) {
    InputLayouts inputs{};
    for (size_t i = 0; i < source_count(k); ++i) inputs[i] = {src[k][i].rs, src[k][i].at.size()};
    if (const auto& planned = normal_windows[k]) {
      if (inputs == planned->inputs) {
        g_declared_forward_windows.fetch_add(1, std::memory_order_relaxed);
        if (planned->contract == LayoutContract::Conditional)
          g_declared_forward_boundary_windows.fetch_add(1, std::memory_order_relaxed);
        return planned->descriptor;
      }
      TORCH_CHECK(planned->contract == LayoutContract::Conditional, "forward source layout changed after stream declaration");
    }
    return describe_normal_window(k, inputs, "runtime binding");
  }
  void streams_conv(size_t k) {
    auto s = normal_window(k);
    const auto& meta=node(k).out_meta;
    plain_conv_c3_word[k]=output_plans[k] && window_stream::owns_plain_c3_word(s,*output_plans[k],
        R::kGroupOutRows,cout_r[k],meta.size()==1 && meta[0].alias_arg<0);
    if (!exports[k].empty()) export_streams[k] = s;
    // One template replayed per 128-channel block (two or more blocks);
    // a single block stays a single direct stream. No per-block fan-out:
    // every block-varying port is banked (bind_conv_inputs).
    if (Grid::blocks(cout[k]) >= 2) {
      s.block_replay = Grid::blocks(cout[k]);
      sk[k].push_back(stream.size());
      add_stream(stream, s);
      return;
    }
    // A single block's stream (constant: one).
    sk[k].push_back(stream.size());
    add_stream(stream, s);
  }

  void streams_coef(size_t k) {
    // One template replayed per layout write of a plan (two or more
    // writes); a single write stays a single direct stream. The worker
    // loops the replay count with coef_chunk (stateless per call), and
    // every write-varying port is banked (bind). No per-write fan-out.
    for (size_t d = 0; d < coefficient_plans[k].size(); ++d) {
      const auto& plan = coefficient_plans[k][d];
      const int64_t writes = int64_t(plan.layout.writes.size());
      TORCH_CHECK(writes >= 1, "coef plan without writes cannot run");
      auto replay = plan.descriptor;
      if (writes >= 2) replay.block_replay = writes;
      coef_plan_stream[k].push_back(stream.size());
      add_stream(stream, replay);
      for (auto placement : plan.layout.writes) {
        placement.save_statistics = placement.save_statistics && d == 0;  // the stats once per BatchNorm
        coef_runs.push_back({k, d, placement});
      }
    }
  }
  // Saved-statistic narrows read completed coefficient objects and feed only
  // later graph readers, so they run as one tail after every window stage
  // instead of one program switch per BatchNorm.
  void lower_coefficient_saves() {
    auto& catalogue = program_stream::catalogue();
    // Bound: one widened read/loss/write triple per output (mean/invstd
    // constant); 64-channel chunks share one frame and one loss (see
    // widen_narrow_plans). Forward saves hold at most 128 channels
    // (supported_saved_channels), so one frame is exact here.
    for (size_t k = 0; k < n_st; ++k)
      for (auto& narrow : coefficient_saves[k]) {
        TORCH_CHECK(narrow.plan.count <= fp32_fold::values,
                    "widened forward BatchNorm save exceeds one narrow frame");
        narrow.stream_index = stream.size();
        stream.push_back({"copy", catalogue.submission_key("copy", narrow.plan.read.copy_key()), narrow.plan.read.copy_args()});
        stream.push_back({"float_loss", catalogue.submission_key("float_loss", "n1"), "--tasks 1"});
        stream.push_back({"copy", catalogue.submission_key("copy", narrow.plan.write.copy_key()), narrow.plan.write.copy_args()});
      }
  }

  void streams_sum(size_t k) {
    const auto s = normal_window(k);
    if (!exports[k].empty()) export_streams[k] = s;
    // One template replayed per 128-channel block (two or more blocks);
    // a single block stays a single direct stream. No per-block fan-out:
    // every block-varying port is banked (bind_sum_inputs).
    if (Grid::blocks(cout[k]) >= 2) {
      auto replay = s;
      replay.block_replay = Grid::blocks(cout[k]);
      sk[k].push_back(stream.size());
      add_stream(stream, replay);
      return;
    }
    // A single block's stream (constant: one).
    sk[k].push_back(stream.size());
    add_stream(stream, s);
  }

  void host_tconv(size_t k) {
    const auto& o = *tcr[k].x;
    const auto& weight = *conv_w(k);
    const auto* request=parameter_layout::packing_request(parameter_layouts[k],{int(S[k].node),1});
    const int64_t mode=request?std::get<parameter_layout::Forward>(request->packing).stride2:0;
    const auto projection=request?std::get<parameter_layout::Forward>(request->packing).projection:
                                   parameter_matrix::Projection{parameter_matrix::Original{}};
    if(request) request_parameter_layout(*request,weight);
    const bool w_on_npu=request && npu_adam_current(weight,false,10,mode,0,projection);
    at::Tensor w;
    const int64_t n = cin[k] / 64, nob = Grid::blocks(cout[k]), nb = bias[k] ? 1 : 0;
    const auto& taps = kStride2Taps[3];
    const auto& plan = std::get<TransposedRows>(auxiliary[k]);
    tcr[k].out_block = plan.block_bytes;
    tcr[k].b.resize(size_t(nob));
    std::vector<uint8_t> bpk;
    auto pack_bias = [&] {  // bias[o] at input channel0, centre tap
      if (!bpk.empty()) return;
      ensure_host_current(*bias[k]);
      const auto bv = cpu_alias(*bias[k]).contiguous();
      const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
      std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
      for (int64_t q = 0; q < cout_r[k]; ++q) wb[static_cast<size_t>(q * 64 * 9 + 4)] = bp[q];
      bpk.resize(size_t(nob) * 9 * kObj);
      // Bound: one bias centre-tap object per 128-channel output block
      // (banked per block at bind); host packets for the replayed phases.
      for (int64_t ob = 0; ob < nob; ++ob)
        xdna_conv3x3w_pack_weights_bfp16(wb.data(), bpk.data() + size_t(ob) * 9 * kObj, int(cout_r[k]), 64, 1, int(ob));
    };
    auto controls = prologue_key(gup);
    append_prologue(controls, o.seg ? &*o.seg : nullptr, cin_r[k]);
    for (int ph = 0; ph < 4; ++ph) {
      const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
      at::Tensor wt;
      auto load_phase = [&] {
        if (wt.defined()) return;
        if (!w.defined()) {ensure_host_current(weight);w=cpu_alias(weight).contiguous();}
        wt=at::zeros({cout_r[k],cin_r[k],3,3},w.options());
        for (const auto& [cy,cx]:taps)
          wt.select(2,cy).select(2,cx).copy_(w.select(2,3-a-2*cy).select(2,3-bq-2*cx).t());
      };
      std::vector<int> c0, tap;
      for (int64_t ch = 0; ch < n; ++ch)
        for (const auto& [cy, cx] : taps) {
          c0.push_back(int(ch * R::kKStep));
          tap.push_back(cy * 3 + cx);
        }
      const size_t nt = taps.size();
      // Bound: one B packet per (phase, output block) (banked per block
      // at bind); host packets for the replayed phases.
      for (int64_t ob = 0; ob < nob; ++ob) {
        // B: [the bias chunk's tap,] per chunk its prologue object, its taps.
        const size_t bytes=(size_t(nb)+size_t(n)*(nt+1))*kObj;
        auto bb=w_on_npu?npu_adam_b(weight,false,ob,bytes,10,mode,ph,projection):nullptr;
        TORCH_CHECK(bb || !w_on_npu,"transposed forward weight view does not fit its declared phase");
        PacketKey layout;
        layout.add(3, n, nb, cin_r[k], cout_r[k], ph, ob);
        PacketBuild packet("fwd_transposed", &weight, layout, bytes, bb);
        auto prologue = [&](int64_t ch) {return packet.bytes + (size_t(nb) + size_t(ch) * (nt + 1)) * kObj;};
        if (nb && !device_bias_destination(k,ob,packet.bb,0,ph)) packet.update.field(2, weight_field(*bias[k]), [&] {
          pack_bias();
          std::memcpy(packet.bytes, bpk.data() + (size_t(ob) * 9 + 4) * kObj, kObj);
        });
        packet.update.field(1, PacketSignature{controls, {}}, [&] {
          for (int64_t ch = 0; ch < n; ++ch)
            write_prologue_object(prologue(ch), o.seg ? &*o.seg : nullptr, ch * R::kKStep, cin_r[k], gup.wp, gup.H, gup.m_total, 0);
        });
        if (!w_on_npu) packet.update.field(0, weight_field(weight), [&] {
          load_phase();
          std::vector<uint8_t> wpk(c0.size()*kObj);
          xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wt.const_data_ptr()), wpk.data(), int(cout_r[k]),
                                              int(cin_r[k]), int(c0.size()), c0.data(), tap.data(), int(ob));
          for (int64_t ch = 0; ch < n; ++ch) std::memcpy(prologue(ch) + kObj, wpk.data() + size_t(ch) * nt * kObj, nt * kObj);
        });
        packet.finish();
        tcr[k].b[size_t(ob)][size_t(ph)] = packet.bb;
      }
      // Rows from offset 0 (row r = input grid pixel r + wp + 1): only the merge reads them.
      tcr[k].out[size_t(ph)] = acquire_npu_out(plan.total_bytes);
    }
  }

  void host_conv(size_t k) {
    std::vector<uint8_t> wpk;
    const int64_t chunks = parts[k].empty() ? cin[k] / 64 : part_chunks[k];
    // Chunk ch's prologue object: of the input, or of its part.
    auto chunk_object = [&](uint8_t* o, int64_t ch) {
      for (const auto& pt : parts[k])
        if (ch < pt.ch0 + Grid::pad(pt.c) / 64) return object(o, pt.src, ch - pt.ch0, pt.c);
      object(o, src[k][0], ch, cin_r[k]);
    };
    const auto& weight = *conv_w(k);
    // Every block's taps from F (plain and stride-2 branches below): no
    // host weight.  A stride-2 3x3 reads F in tap class order, with a
    // prologue object per chunk after the split, a bias chunk (adam.py
    // --f-s2); the next optimizer step writes the declared layout.
    bool whole = parts[k].empty() && chunks == Grid::pad(weight_shape(k)[1]) / 64;
    const auto* request = parameter_layout::packing_request(parameter_layouts[k], {int(S[k].node), 1});
    const bool transposed_pack=request && std::holds_alternative<parameter_layout::Dx>(request->packing);
    const int64_t f_s2=request?std::visit([](const auto& mode){return mode.stride2;},request->packing):0;
    const auto projection=request?std::visit([](const auto& mode){return mode.projection;},request->packing):
                                   parameter_matrix::Projection{parameter_matrix::Original{}};
    if(!parts[k].empty() && request && !s2[k]) {
      parameter_matrix::ChannelGroups actual;
      for(const auto& part:parts[k]) actual.channels.push_back(part.c);
      if(const auto* declared=std::get_if<parameter_matrix::ChannelGroups>(&projection))
        whole=declared->channels==actual.channels && parameter_matrix::grouped_channels(weight_shape(k)[1],actual)==chunks*64;
      else if(std::holds_alternative<parameter_matrix::Original>(projection))
        whole=parameter_matrix::canonical_groups(weight_shape(k)[1],actual);
    }
    if (whole && request) request_parameter_layout(*request, weight);
    const bool w_on_npu = whole && request && npu_adam_current(weight, transposed_pack, 10, f_s2,0,projection);
    at::Tensor w;
    int64_t wcin = cin_r[k];
    auto load_weight = [&] {
      if (w.defined()) return;
      if (weight.requires_grad()) {
        const char* why = !request ? "no packing request" : !whole ? "input parts not one whole matrix"
                                                                 : "optimizer layout not current";
        record_host_placement(c10::str("convolution weight packing: ", why));
        if (lazy_debug())
          std::fprintf(stderr, "lazy conv #%lu weights %s packed on the host: %s\n", (unsigned long)S[k].node,
                       c10::str(weight.sizes()).c_str(), why);
      }
      w = cpu_conv_weight(k);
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
    };
    PacketKey plain_layout;
    plain_layout.add(1, cin[k], cin_r[k], cout_r[k], chunks, bool(k1[k]), bool(k4[k]), bool(s2[k]), bool(split_rows(k)),
                     bool(bias[k]), bool(stats[k]), !exports[k].empty(), parts[k].size());
    for (const auto& pt : parts[k]) plain_layout.add(pt.ch0, pt.c);
    plain_layout.add(bool(transforms[k]), bool(S[k].pixel_matrix));
    if (transforms[k]) {
      const auto& tr = *transforms[k];
      plain_layout.add(tr.transform.index(), tr.stride[0], tr.stride[1], tr.padding[0], tr.padding[1]);
      for (auto d : tr.weight) plain_layout.add(d);
    }
    if (S[k].pixel_matrix) {
      const auto& pm = *S[k].pixel_matrix;
      plain_layout.add(pm.transpose(), pm.columns().channels(), pm.columns().pixels());
    }
    auto controls = prologue_key(g);
    bool produced_controls = false;
    auto source_controls = [&](const Src& s, int64_t channels) {
      controls.add(s.coef, s.raw);
      if (s.coef) produced_controls = true;
      else if (!s.raw) append_prologue(controls, s.seg ? &*s.seg : nullptr, channels);
    };
    if (!s2[k] || split_rows(k)) {
      source_controls(src[k][0], cin_r[k]);
      for (const auto& pt : parts[k]) source_controls(pt.src, pt.c);
    }
    // Bound: one B packet per 128-channel output block (banked per block
    // at bind); host packets for one replayed stream, no streams.
    for (int64_t ob = 0; ob < Grid::blocks(cout[k]); ++ob) {
      if (k1[k]) {
        // B: per chunk [its prologue object (stride 1),] its centre tap; the
        // bias chunk's [identity prologue,] tap; the stats geometry object.
        const bool pro = !s2[k] || split_rows(k);
        std::vector<int> c0, tap;
        for (int64_t ch = 0; ch < chunks; ++ch) {
          c0.push_back(int(ch * R::kKStep));
          tap.push_back(4);
        }
        const size_t per = pro ? 2 : 1, nb = bias[k] ? 1 : 0;
        // Statistics' geometry object or the exports' tag-7 packet last (they
        // are exclusive per stream).
        const size_t b_bytes=((size_t(chunks) + nb) * per + (stats[k] || !exports[k].empty() ? 1 : 0)) * kObj;
        auto bb=w_on_npu?npu_adam_b(weight,transposed_pack,ob,b_bytes,10,f_s2,0,projection):nullptr;
        TORCH_CHECK(bb || !w_on_npu,"conv chain: flat1x1 weights do not fit the declared objects");
        auto layout = plain_layout;
        layout.add(ob);
        PacketBuild packet("fwd_conv", &weight, std::move(layout), b_bytes, bb);
        auto* b = packet.bytes;
        if (!w_on_npu) packet.update.field(0, weight_field(weight), [&] {
          load_weight();
          std::vector<uint8_t> packed_taps(c0.size() * kObj);
          xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), packed_taps.data(), int(cout_r[k]),
                                               int(wcin), int(c0.size()), c0.data(), tap.data(), int(ob));
          for (int64_t ch = 0; ch < chunks; ++ch)
            std::memcpy(b + (size_t(ch) * per + per - 1) * kObj, packed_taps.data() + size_t(ch) * kObj, kObj);
        });
        if (pro || stats[k]) packet.update.field(1, produced_controls ? std::nullopt : std::optional<PacketSignature>{{controls, {}}}, [&] {
          if (pro) {
            for (int64_t ch = 0; ch < chunks; ++ch) chunk_object(b + size_t(ch) * per * kObj, ch);
            if (bias[k]) write_prologue_object(b + size_t(chunks) * per * kObj, nullptr, 0, 64, g.wp, g.H, g.m_total, 0);
          }
          if (stats[k]) object(b + (size_t(chunks) + nb) * per * kObj, Src{}, 0, cin[k]);
        });
        if (bias[k] && !device_bias_destination(k,ob,packet.bb,(size_t(chunks)*per+per-1)*kObj))
          packet.update.field(2, weight_field(*bias[k]), [&] {
            auto* o = b + size_t(chunks) * per * kObj;
            ensure_host_current(*bias[k]);
            const auto bv = cpu_alias(*bias[k]).contiguous();
            const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
            std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
            for (int64_t o = 0; o < cout_r[k]; ++o) wb[static_cast<size_t>(o * 64 * 9 + 4)] = bp[o];
            std::vector<uint8_t> packed(9 * kObj);
            xdna_conv3x3w_pack_weights_bfp16(wb.data(), packed.data(), int(cout_r[k]), 64, 1, int(ob));
            std::memcpy(o + (per - 1) * kObj, packed.data() + 4 * kObj, kObj);
          });
        if (!exports[k].empty()) packet.encoded(3, (size_t(chunks) + nb) * per * kObj, [&](uint8_t* p) { write_export_packet(k, p); });
        packet.finish();
        bbuf[k].push_back(packet.bb);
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
        std::vector<int> c0, tap;
        for (int ph = 0; ph < 4; ++ph) {
          const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
          for (int64_t ch = 0; ch < chunks; ++ch)
            for (const auto& [ty, tx] : taps[ph]) {
              c0.push_back(int(k4[k] ? ph * cin[k] + ch * R::kKStep : ch * R::kKStep));
              tap.push_back(k4[k] ? ty * 3 + tx : kStride2Kernel[a][ty] * 3 + kStride2Kernel[bq][tx]);
            }
        }

        // With the split: each chunk's prologue object before its taps (the
        // bias chunk's an identity: it zeroes pads of the ones only).
        const bool pro = split_rows(k) != nullptr;
        const size_t nbias = bias[k] ? taps[0].size() : 0;
        const size_t b_bytes =
            (c0.size() + nbias + (stats[k] ? 1 : 0) + (pro ? size_t(4 * chunks) + (bias[k] ? 1 : 0) : 0)) * kObj;
        // F's taps in the same places (adam.py s2_fwd_slots): only the
        // other objects written.
        auto bb = w_on_npu ? npu_adam_b(weight, transposed_pack, ob, b_bytes, 10, f_s2,0,projection) : nullptr;
        TORCH_CHECK(bb || !w_on_npu, "conv chain: the optimizer engine's F does not fit the stride-2 stage");
        auto layout = plain_layout;
        layout.add(ob);
        PacketBuild packet("fwd_conv", &weight, std::move(layout), b_bytes, bb);
        auto walk = [&](auto write) {
          size_t pos = 0, done = 0;
          for (int ph = 0; ph < 4; ++ph) {
            const size_t nt = taps[size_t(ph)].size();
            for (int64_t ch = 0; ch < chunks; ++ch) {
              write(packet.bytes + pos * kObj, ch, nt, done);
              pos += nt + size_t(pro);
              done += nt;
            }
            if (ph == 0) pos += nbias + size_t(pro && bias[k]);
          }
        };
        if (!w_on_npu) packet.update.field(0, weight_field(weight), [&] {
          load_weight();
          if (k4[k]) {
            wq = at::zeros({w.size(0), 4 * cin[k], 3, 3}, w.options());
            for (int ph = 0; ph < 4; ++ph) {
              const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
              for (const auto& [ty, tx] : taps[ph])
                wq.narrow(1, ph * cin[k], cin_r[k]).select(3, tx).select(2, ty).copy_(w.select(3, 2 * tx - 1 + bq).select(2, 2 * ty - 1 + a));
            }
          }
          std::vector<uint8_t> wk(c0.size() * kObj);
          xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>((k4[k] ? wq : w).const_data_ptr()), wk.data(),
                                               int(cout_r[k]), int(k4[k] ? 4 * cin[k] : cin_r[k]), int(c0.size()),
                                               c0.data(), tap.data(), int(ob));
          walk([&](uint8_t* b, int64_t, size_t nt, size_t done) { std::memcpy(b + size_t(pro) * kObj, wk.data() + done * kObj, nt * kObj); });
        });
        const size_t bias_at = (size_t(chunks) * (taps[0].size() + size_t(pro)) + size_t(pro)) * kObj;
        if (pro || stats[k]) packet.update.field(1, produced_controls ? std::nullopt : std::optional<PacketSignature>{{controls, {}}}, [&] {
          if (pro) {
            walk([&](uint8_t* b, int64_t ch, size_t, size_t) { object(b, src[k][0], ch, cin_r[k]); });
            if (bias[k]) write_prologue_object(packet.bytes + bias_at - kObj, nullptr, 0, 64, g.wp, g.H, g.m_total, 0);
          }
          if (stats[k]) object(packet.bytes + b_bytes - kObj, Src{}, 0, cin[k]);
        });
        if (bias[k] && !device_bias_destination(k, ob, packet.bb, bias_at))
          packet.update.field(2, weight_field(*bias[k]), [&] {
            ensure_host_current(*bias[k]);
            const auto bv = cpu_alias(*bias[k]).contiguous();
            const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
            std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
            for (int64_t o = 0; o < cout_r[k]; ++o) wb[static_cast<size_t>(o * 64 * 9 + 4)] = bp[o];
            std::vector<uint8_t> packed(9 * kObj);
            xdna_conv3x3w_pack_weights_bfp16(wb.data(), packed.data(), int(cout_r[k]), 64, 1, int(ob));
            for (size_t j = 0; j < nbias; ++j) {
              const bool centre = taps[0][j] == std::pair<int, int>{1, 1};
              std::memcpy(packet.bytes + bias_at + j * kObj, packed.data() + (centre ? 4 : 0) * kObj, kObj);
            }
          });
        packet.finish();
        bbuf[k].push_back(packet.bb);
        continue;
      }
      // B: per chunk the prologue object, then its 9 taps (output block
      // ob's); the bias chunk's tap; with stats one more object whose
      // header gives the stats engine the geometry.
      const int64_t nb = bias[k] ? 1 : 0;
      const size_t b_bytes = static_cast<size_t>(10 * chunks + nb + (stats[k] || !exports[k].empty() ? 1 : 0)) * kObj;
      // Plan step 5: the optimizer engine's packed weights (F) when it
      // stepped this weight last; only the non-weight objects written.
      auto bb = whole && request ? npu_adam_b(weight,transposed_pack,ob,b_bytes,10,0,0,projection) : nullptr;
      const bool taps_ready = bb != nullptr;
      TORCH_CHECK(taps_ready || !w_on_npu, "conv chain: the optimizer engine's F does not fit the stage");
      auto layout = plain_layout;
      layout.add(ob);
      PacketBuild packet("fwd_conv", &weight, std::move(layout), b_bytes, bb);
      auto* b = packet.bytes;
      if (!taps_ready) packet.update.field(0, weight_field(weight), [&] {
        load_weight();
        wpk.resize(static_cast<size_t>(chunks) * 9 * kObj);
        xdna_conv3x3w_pack_weights_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cout_r[k]), int(wcin), int(chunks), int(ob));
        for (int64_t ch = 0; ch < chunks; ++ch)
          std::memcpy(b + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj, 9 * kObj);
      });
      packet.update.field(1, produced_controls ? std::nullopt : std::optional<PacketSignature>{{controls, {}}}, [&] {
        for (int64_t ch = 0; ch < chunks; ++ch) chunk_object(b + static_cast<size_t>(ch * 10) * kObj, ch);
        if (stats[k]) object(b + static_cast<size_t>(10 * chunks + nb) * kObj, Src{}, 0, cin[k]);
      });
      if (bias[k] && !device_bias_destination(k,ob,packet.bb,size_t(10*chunks)*kObj)) packet.update.field(2, weight_field(*bias[k]), [&] {
        // Host-input/opaque compatibility. Device P writes the same object.
        ensure_host_current(*bias[k]);
        const auto bv = cpu_alias(*bias[k]).contiguous();
        const auto* bp = static_cast<const uint16_t*>(bv.const_data_ptr());
        std::vector<uint16_t> wb(static_cast<size_t>(cout_r[k] * 64 * 9), 0);
        for (int64_t o = 0; o < cout_r[k]; ++o) wb[static_cast<size_t>(o * 64 * 9 + 4)] = bp[o];
        std::vector<uint8_t> packed(9 * kObj);
        xdna_conv3x3w_pack_weights_bfp16(wb.data(), packed.data(), int(cout_r[k]), 64, 1, int(ob));
        std::memcpy(b + static_cast<size_t>(10 * chunks) * kObj, packed.data() + 4 * kObj, kObj);
      });
      if (!exports[k].empty()) packet.encoded(3, size_t(10 * chunks + nb) * kObj, [&](uint8_t* p) { write_export_packet(k, p); });
      packet.finish();
      bbuf[k].push_back(packet.bb);
    }
    host_input_copy(k);
  }

  unary_parameters::Export constant_fill_record(size_t k, int64_t block) {
    TORCH_CHECK(constant_bits[k] && block >= 0 && block < Grid::blocks(cout_r[k]),
                "constant initialization has no prepared output block");
    return {unary_parameters::ConstantFill{*constant_bits[k]}, 0,
            uint32_t(std::min<int64_t>(128, cout_r[k] - block * 128))};
  }
  unary_parameters::Export unary_record(const UnaryExport& output) {
    const size_t u = output.stage;
    if (S[u].row_init) {
      if (std::holds_alternative<row_initialization::Constant>(*S[u].row_init)) {
        TORCH_CHECK(output.output == 0, "constant initialization has only one logical output");
        return constant_fill_record(u, 0);
      }
      const auto& copy = std::get<row_initialization::Copy>(*S[u].row_init).write.value.assignments.back();
      TORCH_CHECK(output.output == 0, "channel initialization has only one placed output");
      return {unary_parameters::ChannelPlace{uint32_t(copy.first)},0,uint32_t(copy.channels)};
    }
    const auto& n = node(u);
    const auto& name = n.op.schema().name();
    const auto float_bits = [](const c10::IValue& v) {
      const float value = float(v.toScalar().toDouble());
      uint32_t bits;
      std::memcpy(&bits, &value, sizeof bits);
      return bits;
    };
    unary_parameters::Operation operation = unary_parameters::Tanh{};
    if (name == "aten::sigmoid") operation = unary_parameters::Sigmoid{};
    if (name == "aten::abs") operation = unary_parameters::Abs{};
    if (name == "aten::sgn") operation = unary_parameters::Sgn{};
    if (name == "aten::sum") operation = unary_parameters::ChannelSum{};
    if (name == "aten::log_sigmoid_forward") {
      operation = output.output == 0 ? unary_parameters::Operation{unary_parameters::LogSigmoid{}}
                                     : unary_parameters::Operation{unary_parameters::LogSigmoidBuffer{}};
    } else {
      TORCH_CHECK(output.output == 0, "unary output has no saved buffer");
    }
    if (name == "aten::clamp") {
      using namespace unary_parameters;
      const bool lower = !n.inputs[1].isNone(), upper = !n.inputs[2].isNone();
      operation = Clamp{lower && upper ? std::variant<Lower, Upper, Between>{Between{float_bits(n.inputs[1]), float_bits(n.inputs[2])}}
                        : lower        ? std::variant<Lower, Upper, Between>{Lower{float_bits(n.inputs[1])}}
                                       : std::variant<Lower, Upper, Between>{Upper{float_bits(n.inputs[2])}}};
    }
    return {operation, uint32_t(unary_first_channel(u)), uint32_t(cin_r[u])};
  }
  // Fused exports keep raw rows in region 0. A separate materialize pass
  // needs only the node's value and optional saved buffer.
  void write_export_packet(size_t k, uint8_t* object) {
    std::vector<unary_parameters::Export> list{{unary_parameters::Copy{}, 0, uint32_t(cout_r[k])}};
    for (const auto& output : exports[k]) list.push_back(unary_record(output));
    window_exports::write_packet(reinterpret_cast<uint32_t*>(object), export_streams[k].value(), {g.wp, g.H, g.m_total},
                                 uint32_t(cout_r[k]), list);
  }
  // Declared once before lowering; publication runs after the transposed
  // convolution's finish_node has released its tensor arguments.
  bool compact_tconv_sigmoid(size_t k) const { return compact_sigmoid[k]; }
  bool declares_whole_out_rows(size_t k) const {
    return S[k].raster_unary || compact_tconv_sigmoid(k) || S[k].handler->prepare_inputs==&Exec::prepare_sum_inputs;
  }
  bool declare_compact_tconv_sigmoid(size_t k) {
    const int p=S[k].src;
    if (p<0 || !tc[size_t(p)]) return false;
    // k4[] describes ordinary, non-transposed convolution only.
    const auto weight=weight_shape(size_t(p));
    if (weight[2]!=4 || weight[3]!=4) return false;
    const auto* x=tensor_arg(node(k),0);
    return node(k).op.schema().name()=="aten::sigmoid" && x && x->dim()==4 &&
        x->size(1)==3 && x->size(2)==128 && x->size(3)==128 && !x->storage_offset();
  }
  void streams_unary(size_t k) {
    if (compact_tconv_sigmoid(k)) {
      const auto& layout=output_plans[k]->rows;
      const std::array<int64_t,4> shape{g.B,3,g.H,g.W};
      const auto base=row_copy::pixel(layout,shape,0,0,0,0);
      const auto pitch=layout.wp*layout.row_stride*2;
      const auto suffix=std::to_string(g.B)+"_"+std::to_string(g.H)+"_"+std::to_string(base)+"_"+std::to_string(pitch);
      const auto args="--loss-reduce sigmoid,"+std::to_string(g.B)+","+std::to_string(g.H)+","+std::to_string(base)+","+std::to_string(pitch);
      sk[k].push_back(stream.size());
      stream.push_back({"float_reduce",program_stream::catalogue().submission_key("float_reduce","sigmoid_"+suffix),args});
      return;
    }
    if (!unary_passes[k]) return;
    sk[k].push_back(stream.size());
    add_stream(stream, unary_passes[k]->stream.recipe);
  }
  void host_unary(size_t k) {
    if (!unary_passes[k]) return;
    auto layout = prologue_key(g);
    layout.add(k);
    PacketBuild packet("fwd_unary", nullptr, layout, kObj);
    packet.encoded(0, 0, [&](uint8_t* p) {
      std::vector<unary_parameters::Export> outputs;
      for (size_t output = 0; output < size_t(unary_exports(k).count); ++output)
        outputs.push_back(unary_record({k, output}));
      window_exports::write_packet(reinterpret_cast<uint32_t*>(p), unary_passes[k]->stream.recipe,
                                   {g.wp, g.H, g.m_total}, uint32_t(S[k].raster_unary ? cin_r[k] : cout_r[size_t(S[k].src)]), outputs);
    });
    packet.finish();
    bbuf[k].push_back(packet.bb);
  }
  void bind_unary(size_t k) {
    if (compact_tconv_sigmoid(k)) {
      const auto producer=size_t(S[k].src);
      TORCH_CHECK(out[producer]->bo!=out[k]->bo,"sigmoid.out must preserve the raw tconv BO");
      auto& bindings=targets[sk[k].at(0)];
      bindings[0]={{out[producer]->bo,0}};
      bindings[2]={{out[k]->bo,0}};
      return;
    }
    if (!unary_passes[k]) return;
    auto& target = targets[sk[k].at(0)];
    if (S[k].raster_unary) {
      const auto& input = *unary_inputs[k];
      const auto rows = unary_passes[k]->stream.recipe.groups * R::kGroupOutRows;
      const auto source = g.npu_rows(input.rows,cin_r[k],rows);
      TORCH_CHECK(source,"unary export source no longer fits its raster");
      target[0] = {*source};
    } else {
      const size_t producer = size_t(S[k].src);
      target[0] = {g.block(out[producer], cout[producer], 0)};
    }
    target[1] = {{bbuf[k].at(0)->bo, 0}};
    // Bound: one export tile per unary output (op count, not size).
    for (size_t output = 0; output < size_t(unary_exports(k).count); ++output)
      target[2].push_back(g.block(unary_output({k, output}), cout[k], 0, true));
  }
  void declare_unary_program_stages(size_t k) {
    if (compact_tconv_sigmoid(k)) {
      program_stages.emplace_back(program_stream::catalogue().select_handler("float_reduce","relu").needs);
      return;
    }
    if (unary_passes[k]) program_stages.emplace_back(unary_passes[k]->stream.needs);
  }

  // A prologue object holds per 8-channel block 8 copies of the block's
  // scales (bf16 at 0) and shifts (fp32 at 1024): channel j at
  // (j / 8) * 64 + r * 8 + j % 8 for r < 8 (write_prologue_object).
  static size_t prologue_slot(int64_t j, int64_t r) { return size_t((j / 8) * 64 + r * 8 + j % 8); }
  // An identity prologue object times -1: the core then reads -x exactly.
  static void negate_prologue(uint8_t* o) {
    auto* scale = reinterpret_cast<uint16_t*>(o);
    auto* shift = reinterpret_cast<float*>(o + 1024);
    for (size_t i = 0; i < 512; ++i) {
      if (scale[i] & 0x7fff) scale[i] ^= 0x8000;
      shift[i] = -shift[i];  // an identity's 0 becomes -0: x + (-0) is x for every x, -0 too
    }
  }
  // An identity prologue object set to chunk `chunk`'s part of x op c: an
  // affine x * scale + shift, or the divide mode's reciprocal pieces (p1 in
  // the scale slot, p2 and p3 as bf16 where the shifts were; bit 1 of the
  // slope word, conv3x3w_kernel.cc divide).
  static void write_constant_prologue(uint8_t* o, const ConstantPrologue& plan, int64_t chunk) {
    auto* scale = reinterpret_cast<uint16_t*>(o);
    std::visit([&](const auto& p) {
      using P = std::decay_t<decltype(p)>;
      for (int64_t j = 0; j < 64; ++j) {
        const size_t c = size_t(chunk * 64 + j);
        if constexpr (std::is_same_v<P, AffinePrologue>) {
          if (c >= p.scale.size()) break;
          for (int64_t r = 0; r < 8; ++r) {
            scale[prologue_slot(j, r)] = p.scale[c];
            reinterpret_cast<float*>(o + 1024)[prologue_slot(j, r)] = p.shift[c];
          }
        } else {
          if (c >= p.pieces.size()) break;
          for (int64_t r = 0; r < 8; ++r)
            for (size_t i = 0; i < 3; ++i) reinterpret_cast<uint16_t*>(o + 1024 * i)[prologue_slot(j, r)] = p.pieces[c][i];
        }
      }
      if constexpr (std::is_same_v<P, DividePrologue>) reinterpret_cast<int32_t*>(o + 3072)[3] |= 2;
    }, plan);
  }
  void host_sum_sources(size_t k, const std::array<int64_t, 2>& channels) {
    // Per block: chunk c's object of source j at object 2 c + j, then the
    // exports' packet (one 64-channel plane: declare_unary_relations).
    const int64_t cb = Grid::bw(cin[k]) / 64;
    auto controls = prologue_key(g);
    controls.add(cin[k], S[k].subtract, bool(constant_prologues[k]));
    bool device_controls = false;
    for (size_t j = 0; j < 2; ++j) {
      const auto& s = src[k][j];
      controls.add(s.coef, s.raw);
      if (s.coef) device_controls = true;
      else if (!s.raw) append_prologue(controls, s.seg ? &*s.seg : nullptr, channels[j]);
    }
    if (constant_prologues[k]) {
      controls.add(constant_prologues[k]->index());
      std::visit([&](const auto& p) {
        using P = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<P, AffinePrologue>) {
          controls.add(p.scale.size(), p.shift.size());
          for (auto v : p.scale) controls.add(v);
          for (float v : p.shift) controls.add(std::bit_cast<uint32_t>(v));
        } else {
          controls.add(p.pieces.size());
          for (const auto& v : p.pieces) controls.add(v[0], v[1], v[2]);
        }
      }, *constant_prologues[k]);
    }
    // Bound: one B packet per 128-channel input block (banked per block
    // at bind); host packets for one replayed sum, no streams.
    for (int64_t ob = 0; ob < Grid::blocks(cin[k]); ++ob) {
      PacketKey layout;
      layout.add(k, ob, cb, bool(stats[k]), !exports[k].empty());
      // Statistics (a mean): the geometry object last (conv3x3w B_stat_tap).
      PacketBuild packet("fwd_sum", nullptr, layout,
                         size_t(2 * cb + !exports[k].empty() + bool(stats[k])) * kObj);
      auto* b = packet.bytes;
      packet.update.field(0, device_controls ? std::nullopt : std::optional<PacketSignature>{{controls, {}}}, [&] {
      for (int64_t ch = 0; ch < cb; ++ch) {
        // Each source's own channels: its prologue zeroes channels past them,
        // and a product's broadcast source has one.
        for (size_t j = 0; j < 2; ++j)
          object(b + static_cast<size_t>(ch * 2 + j) * kObj, src[k][j], ob * cb + ch, channels[j]);
        if (S[k].subtract) negate_prologue(b + static_cast<size_t>(ch * 2 + 1) * kObj);
        if (constant_prologues[k]) write_constant_prologue(b + static_cast<size_t>(ch * 2) * kObj, *constant_prologues[k], ob * cb + ch);
      }
      if (stats[k]) object(b + static_cast<size_t>(2 * cb) * kObj, Src{}, 0, cin[k]);
      });
      if (!exports[k].empty()) packet.encoded(1, size_t(2 * cb) * kObj, [&](uint8_t* p) { write_export_packet(k, p); });
      packet.finish();
      bbuf[k].push_back(packet.bb);
    }
  }

  void host_sum(size_t k) { host_sum_sources(k, {add_source_channels(k, 0), add_source_channels(k, 1)}); }

  void host_coef(size_t k) {
    auto& n = node(k);
    // Per target and block the coef parameter object (conv3x3w.py --coef):
    // float gamma at 0, beta at 1024 (fields the optimizer writes: the
    // objects live across steps, adam_engine::CoefficientObjects), {1/count,
    // eps} at 2048, backward = 0 at 2056, the consumer's prologue header at
    // 3072 (this chain's bytes, written only when they change).
    const int64_t cbw = Grid::bw(cin[k]), blocks = Grid::blocks(cin[k]);
    const at::Tensor *weight = tensor_arg(n, 1), *bias = tensor_arg(n, 2);
    TORCH_CHECK(weight && bias, "conv chain: a BatchNorm coefficient stage without weight and bias");
    const std::vector<const at::Tensor*> parameters{weight, bias};
    auto objects = adam_engine::coefficient_objects(adam_engine::CoefficientObjects::Kind::Forward, parameters,
                                                    cin_r[k], cbw, int64_t(coef[k].size()));
    bool dirty = adam_engine::refresh_coefficient_fields(*objects, parameters, "host_coef", n.seq);
    // param[k]: per coefficient target its blocks (the prologue header is
    // the target's); saved[k]: per block, written by the first target's run.
    const size_t begin = size_t(objects->host_begin);
    for (size_t t = 0; t < coef[k].size(); ++t) {
      std::vector<uint8_t> o(kObj);
      Src geo;
      if (coef[k][t].epilogue)
        std::memcpy(o.data() + 3072, coef[k][t].epilogue->header.data(), 32);
      else {
        if (coef[k][t].slope != 1.f) geo.seg = act_segment(coef[k][t].slope);
        object(o.data(), geo, 0, cin[k]);
      }
      for (int64_t ib = 0; ib < blocks; ++ib) {
        std::vector<uint8_t> chain(size_t(kObj) - begin, 0);
        const float hdr_f[2] = {float(1.0 / double(g.B * g.H * g.W)), float(n.inputs[7].toDouble())};
        std::memcpy(chain.data() + (2048 - begin), hdr_f, sizeof hdr_f);
        std::memcpy(chain.data() + (3072 - begin), o.data() + 3072, 32);
        const size_t index = t * size_t(blocks) + size_t(ib);
        dirty |= adam_engine::write_coefficient_host_bytes(*objects, index, std::move(chain));
        param[k].push_back(objects->views.at(index));
      }
    }
    if (dirty) sync(objects->buffer);
    for (int64_t ib = 0; ib < blocks; ++ib) {
      saved[k].push_back(acquire_npu_out(kObj));
      folded_affines[k].push_back(acquire_npu_out(kObj));
      if (auto owned=std::find_if(coef[k].begin(),coef[k].end(),[](const auto& target){return target.owned;}); owned!=coef[k].end()) {
        const auto& plan=coefficient_plans[k].at(size_t(owned-coef[k].begin()));
        owned_coefficient[k].push_back(acquire_npu_out(coefficient_layout::owned_sink_bytes(
            plan.layout, plan.descriptor.coef, kObj)));
      }
    }
  }

  void results_pool(size_t k) {
    // The max as rows of 2 c (the per-op path reads them through the
    // host: row stride != its width); the indices as a pending host write
    // converting the index rows (torch's flat input index), and the rows
    // attached for the backward's select.
    const int64_t c = cout[k], cr = cout_r[k];
    // Max mode: max_mask zeroed the rows at padding pixels
    // (conv3x3w_kernel.cc) and the buffer's head and tail are cleared, so a
    // dW reads them in place. The pool_unit fallback leaves padding rows.
    auto y = g.rows_tensor(out[k], cr, 2 * c, mx[k]);
    const auto& x = *tensor_arg(node(k), 0);
    auto gi = empty_memory_format({c10::SymInt(g.B), c10::SymInt(cr), c10::SymInt(g.H), c10::SymInt(g.W)}, at::kLong,
                                  at::Layout::Strided, c10::Device(kXdnaType, 0), false, at::MemoryFormat::Contiguous);
    auto dst = cpu_alias_unchecked(gi);
    const auto buf = out[k];
    const int64_t B = g.B, H = g.H, W = g.W, wph = g.wp, W2 = x.size(3);
    const int64_t K = psh[k].k, ps = psh[k].s, pp = psh[k].p;
    auto job = pool_index_host_observer([dst, buf, B, H, W, wph, W2, c, cr, K, ps, pp]() mutable {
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
  }

  // mean of a sum stage's whole output: that stream's per-channel sums.
  bool declare_mean_relations(size_t k) {
    const int p = S[k].src;
    if (p < 0 || size_t(p) >= k) return skip("a mean without its producer");
    const std::string kind = S[size_t(p)].handler->kind;
    if (kind != "add" && kind != "unary") return skip("a mean without supported producer rows");
    stats[kind == "add" ? size_t(p) : k] = true;
    return declare_mean_fold(k);
  }
  // The fold's final frame divides by the exact element count and rounds to
  // BF16 once (a BF16 mean), or keeps the FP32 total (sum(dtype=float32)).
  bool declare_mean_fold(size_t k) {
    const auto& meta = node(k).out_meta.at(0);
    if (!meta.sizes.empty() || (S[k].total ? meta.dtype != at::kFloat : meta.dtype != at::kBFloat16))
      return skip("a mean without a device fold result type");
    const size_t source = stats[k] ? k : size_t(S[k].src);
    const int64_t width = Grid::bw(cout[source]), channels = cin_r[k];
    const auto blocks = Grid::blocks(cout[source]);
    const auto count = adam_layout::layout_product(adam_layout::layout_product(g.B, g.H), adam_layout::layout_product(g.W, channels));
    if (channels <= 0 || width <= 0 || width > 128 || channels > blocks * width || (!S[k].total && count > (int64_t(1) << 24)))
      return skip("a mean outside its exact device fold");
    const auto planes = (channels-1)/width+1;
    if (size_t(planes) > (size_t(1)<<28)/kSumBytes || planes >= 512)
      return skip("statistics exceed the streaming fold argument region");
    mean_folds[k] = MeanFold{source, size_t(planes)*kSumBytes, 0,
        std::to_string(channels)+","+std::to_string(width)+","+std::to_string(kSumBytes)+","+
        std::to_string(S[k].total?1:count)+","+std::to_string(!S[k].total), {}};
    return true;
  }
  void declare_mean_output(size_t k) {
    if (stats[k]) output_plans[k] = g.output_plan(g.gs * kSumGroupRows, cout[k]);
  }
  void allocate_mean(size_t k) {
    if (stats[k]) allocate_rows(k);
    auto& fold = mean_folds.at(k).value();
    const auto& meta = node(k).out_meta.at(0);
    fold.result = xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(), meta.sizes.end()), meta.dtype);
    prepare_npu_output(fold.result);
    const auto* allocation = allocation_from_tensor(fold.result);
    TORCH_CHECK(allocation && allocation->bo && allocation->bytes >= 4, "a mean result has no four-byte device word");
  }
  void declare_mean_stream(size_t k) {
    TORCH_CHECK(mean_folds.at(k), "a mean stage has no declared device fold");
    if (!stats[k]) return;
    const auto& value = row_values.at(size_t(S[k].src));
    TORCH_CHECK(value && std::holds_alternative<forward_row_values::Identity>(value->transform),
                "a reduction needs declared materialized rows");
    window_stream::Sum recipe{g.gs, g.wp, Grid::bw(cin[k]), int64_t(1) << 8};
    recipe.statistics = true;
    const auto required = window_stream::require_program(window_stream::Normal{recipe}, program_stream::catalogue());
    const window_stream::InputLayouts inputs{{{value->rows.row_stride, value->blocks},
                                             {Grid::bw(cin[k]), size_t(Grid::blocks(cin[k]))}}};
    mean_passes[k] = program_stream::Required<WindowStream>{window_stream::describe(required.recipe, inputs), required.needs};
  }
  void streams_mean(size_t k) {
    if (stats[k]) {
      // One template replayed per 128-channel block (two or more blocks);
      // a single block stays a single direct stream. No per-block fan-out.
      const auto& descriptor = mean_passes.at(k).value().recipe;
      if (Grid::blocks(cout[k]) >= 2) {
        auto replay = descriptor;
        replay.block_replay = Grid::blocks(cout[k]);
        sk[k].push_back(stream.size());
        add_stream(stream, replay);
      } else {
        sk[k].push_back(stream.size());
        add_stream(stream, descriptor);
      }
    }
    // After the stream that writes the sums (this pass, or the earlier add
    // producer's), in the same ordered submission list.
    auto& fold = mean_folds.at(k).value();
    const auto& catalogue = program_stream::catalogue();
    auto key = "float_reduce_stats_" + fold.fields;
    std::replace(key.begin(),key.end(),',','_');
    fold.first_stream = stream.size();
    stream.push_back({"float_reduce", catalogue.submission_key("float_reduce",key), "--loss-reduce "+fold.fields});
  }
  void host_mean(size_t k) { if (stats[k]) host_sum_sources(k, {cin_r[k], cin_r[k]}); }
  void bind_mean(size_t k) {
    if (stats[k]) bind_sum_inputs(k);
    const auto& fold = mean_folds.at(k).value();
    const auto& sums = stat.at(fold.statistics);
    TORCH_CHECK(!sums.empty() && sums[0]->parent && sums[0]->parent->bytes>=fold.bytes,
                "streaming mean lost its statistics owner");
    targets.at(fold.first_stream) = {{0, {{sums[0]->parent->bo, 0}}},
        {2, {{allocation_from_tensor(fold.result)->bo, 0}}}};
  }
  void declare_mean_program_stages(size_t k) {
    // One replayed stage per op (or one direct stage); the block walk lives
    // in the banked template, not in the stage list.
    if (stats[k]) program_stages.insert(program_stages.end(), size_t(1), mean_passes.at(k).value().needs);
    program_stages.emplace_back(program_stream::catalogue().select_handler("float_reduce", "stats").needs);
  }
  void results_mean(size_t k) {
    auto& fold = mean_folds.at(k).value();
    TORCH_CHECK(fold.result.defined(), "a mean stage has no device result");
    mark_device_dirty(fold.result);
    g_mean_stages.fetch_add(1, std::memory_order_relaxed);
    std::vector<at::Tensor> res;
    res.push_back(std::move(fold.result));
    finish_node(node(k), std::move(res));
  }
  bool prepare_mean_inputs(size_t k) {
    if (!stats[k]) return true;
    src[k][0] = row_source(row_values.at(size_t(S[k].src)).value());
    src[k][1] = ones_source(cin_r[k]);
    return true;
  }

  void publish_coefficient_statistics(size_t k, size_t source, XdnaChannelStats& st) {
    if (size_t(S[source].src) != k || saved[source].empty()) return;
    // Mean/invstd for chunk c occupy 1024 + 512*c in its saved object.
    const int64_t cbw = Grid::bw(cout[k]);
    st.coef_mean.resize(size_t(cout[k]));
    st.coef_invstd.resize(size_t(cout[k]));
    for (size_t ib = 0; ib < saved[source].size(); ++ib) {
      TORCH_CHECK(shim_bo_sync_from_device(saved[source][ib]->bo) == 0, "failed to sync conv chain stats: ",
                  shim_last_error());
      const auto* sp = static_cast<const uint8_t*>(saved[source][ib]->ptr);
      for (int64_t ch = 0; ch < cbw / 64; ++ch) {
        const size_t at = static_cast<size_t>(int64_t(ib) * cbw + ch * 64);
        std::memcpy(st.coef_mean.data() + at, sp + 1024 + 512 * ch, 64 * sizeof(float));
        std::memcpy(st.coef_invstd.data() + at, sp + 1024 + 512 * ch + 256, 64 * sizeof(float));
      }
    }
    st.coef_mean.resize(size_t(cout_r[k]));
    st.coef_invstd.resize(size_t(cout_r[k]));
    st.coef_affine = folded_affines[source];
    st.coef_width = size_t(cbw);
    st.coef_epilogues = written_epilogues[source];
  }

  std::shared_ptr<XdnaChannelStats> read_statistics(size_t k) {
    if (stat[k].empty()) return {};
    auto st = std::make_shared<XdnaChannelStats>();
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
    return st;
  }

  std::optional<PreparedNodeResults::PreservedRows> preserved_alias_input(size_t k) {
    if (node(k).out_meta.size()!=1 || node(k).out_meta[0].alias_arg<0) return std::nullopt;
    // out= destinations are weak writes, not retained node.inputs. Resolve
    // the original argument views just as publication does at their event.
    torch::jit::Stack arguments;
    const auto alias=size_t(node(k).out_meta[0].alias_arg);
    if (!node_arguments(node(k),arguments) || alias>=arguments.size() || !arguments[alias].isTensor()) return std::nullopt;
    const auto* target=&arguments[alias].toTensor();
    if (!is_xdna(*target)) return std::nullopt;
    const auto snapshot=[&](const step_graph::Read& read,const allocation_version::Stamp& stamp,
                            const std::shared_ptr<Conv3x3wPacked>& buffer)
        ->std::optional<PreparedNodeResults::PreservedRows> {
      if (!read.argument.elements.empty()) return std::nullopt;
      const auto* input=read.argument.index<arguments.size() && arguments[read.argument.index].isTensor() ?
          &arguments[read.argument.index].toTensor() : nullptr;
      auto* allocation=input && is_xdna(*input) ? xdna_allocation_of(input->storage().unsafeGetStorageImpl()) : nullptr;
      if (!allocation || input->storage().unsafeGetStorageImpl()!=target->storage().unsafeGetStorageImpl() ||
          input->dim()!=4 || input->is_neg() || input->is_conj() || !allocation_matches(stamp,*allocation) ||
          !tensor_view_matches(*input,read.view) ||
          !prepared_results::whole_alias(prepared_output_view(*input),prepared_output_view(*target),
                                        target->storage().nbytes(),allocation->bytes)) return std::nullopt;
      // This input was produced by a declared prefix and the consuming stream
      // has completed. Retain its immutable private rows, not the destination
      // tensor, its old CPU reader, or an unexecuted producer.
      return PreparedNodeResults::PreservedRows{stamp,g.rows_tensor(buffer,input->size(1))};
    };
    for (size_t input=0;input<2;++input) {
      if (const auto& field=field_rows_sources[k][input];field && field->prepared) {
        const auto& prepared=*field->prepared;
        if (!prepared.source.transform && (!prepared.source.view || prepared.source.view->identity()) &&
            state_rows_operand_current(prepared.source))
          if (auto saved=snapshot(field->declaration.read,prepared.source.field->stamp,prepared.rows)) return saved;
      }
      if (const auto& raw=raw_rows_sources[k][input];raw && raw->prepared) {
        const auto& prepared=*raw->prepared;
        if ((!raw->declaration.view || raw->declaration.view->identity()) &&
            adam_engine::raw_dw_operand_current(prepared.source))
          if (auto saved=snapshot(raw->declaration.read,prepared.source.stamp,prepared.rows)) return saved;
      }
    }
    return std::nullopt;
  }

  void results_rows(size_t k) {
    // A sum stream enables the prologue of both sources, which zeroes them at
    // the grid's padding positions, so every sum output (an activation copy,
    // an elementwise result such as a loss gradient) holds zeros there and its
    // margins are cleared: a dW may read it in place (conv_direct_input).
    // Each source's prologue also zeroes the channels past its own (host_sum,
    // a constant prologue writes only real channels), so the row's channels
    // past cout_r read 0: a 1- or 3-channel loss gradient is a dW's dY too.
    const bool sum = std::string(S[k].handler->kind) == "add";
    const bool widened = sum && cout_r[k]<=64 && cout[k]==128;
    auto r = g.rows_tensor(out[k], cout_r[k], widened?128:0, sum);
    if (plain_conv_c3_word[k]) virtual_value_of(r)->rows->initialized_c3_word=true;
    if (sum) {
      auto& rows=*virtual_value_of(r)->rows;
      rows.zero_channels=true;
      if (widened) {
        rows.block_stride=output_plans[k]->rows.block_stride;
        TORCH_CHECK(rows.npu && rows.npu->bo && rows.buffer && rows.rows==g.m_total &&
            slice_sum_handoff::publication(g.groups,rows.wp,rows.rows,rows.row_stride,rows.npu->bytes,
                                          rows.zero_padding,rows.zero_channels),
            "Widened slice sum did not publish a complete dW raster");
      }
    }
    std::shared_ptr<XdnaChannelStats> st;
    if (host_statistics[k]) {
      size_t reader = n_st, readers = 0;
      for (size_t source = 0; source < n_st; ++source)
        if (S[source].handler->publish_statistics && S[source].src == int(k)) {
          reader = source;
          ++readers;
        }
      if (lazy_debug() && readers == 1)
        std::fprintf(stderr, "lazy BN #%lu coef results: narrow=%zu saves=%zu affines=%zu\n",
                     (unsigned long)node(reader).seq, coefficient_saves[reader].size(), saved[reader].size(), folded_affines[reader].size());
      if (readers == 1 && !coefficient_saves[reader].empty() && saved[reader].size() == 1 &&
          folded_affines[reader].size() == 1) {
        st = std::make_shared<XdnaChannelStats>();
        st->count = double(g.B * g.H * g.W);
        st->deferred_sums = stat[k];
        st->coef_owner = node(reader).seq;
        st->running_read_stamps = running_read_stamps[reader];
        st->exact_coef = saved[reader][0];
        st->coef_affine = folded_affines[reader];
        st->coef_width = size_t(Grid::bw(cout[k]));
        st->coef_epilogues = written_epilogues[reader];
        for (auto& result : coefficient_results[reader]) mark_device_dirty(result);
        st->coef_saves = std::move(coefficient_results[reader]);
      } else if ((st = read_statistics(k))) {
        for (size_t source = 0; source < n_st; ++source)
          if (const auto publish = S[source].handler->publish_statistics) (this->*publish)(k, source, *st);
      }
    }
    if (sum && !node(k).out_meta.empty() && node(k).out_meta[0].alias_arg >= 0) {
      // An early submission may cross an older host reader of this target.
      // Keep its destination untouched until the original mutation event.
      std::vector<at::Tensor> results;
      results.push_back(std::move(r));
      auto preserved=preserved_alias_input(k);
      stage_node_results(node(k), std::move(results));
      std::get<PreparedNodeResults::Rows>(node(k).prepared_results->values[0]).preserved=std::move(preserved);
      return;
    }
    if (st) attach_channel_stats(r, std::move(st));
    std::vector<at::Tensor> res;
    res.push_back(std::move(r));  // not an initializer list: it would copy (adopt_result moves only sole refs)
    finish_node(node(k), std::move(res));
  }

  conv_input_geometry::Shape stage_shape(size_t k) { return shape(*tensor_arg(node(k), 0)); }
  conv_input_geometry::Shape layout_shape(size_t k) {
    const auto& init=S[k].row_init.value();
    if (const auto* constant=std::get_if<row_initialization::Constant>(&init)) {
      const auto& sizes=constant->geometry ? constant->geometry->sizes : constant->target.view.sizes;
      return {sizes[0],sizes[1],sizes[2],sizes[3]};
    }
    const auto& source=std::get<row_initialization::Copy>(init).write.value.assignments.back();
    if (source.source_geometry) {
      const auto& sizes=source.source_geometry->sizes;
      return {sizes[0],sizes[1],sizes[2],sizes[3]};
    }
    return stage_shape(k);
  }

  void declare_conv_geometry(size_t k) {
    if (S[k].pixel_matrix) {
      k1[k]=!S[k].pixel_matrix->transpose();
      if (!x0) { x0=input_shape(k);k0=k; }
      return;
    }
    if (S[k].im2col) {
      const auto& n = node(k);
      const auto st = n.inputs[3].toIntVector(), pd = n.inputs[4].toIntVector();
      const auto& x = *tensor_arg(n, 0);
      transforms[k] = conv_input_geometry::plan(shape(x), shape(*tensor_arg(n, 1)),
                                               {st[0], st[1]}, {pd[0], pd[1]}, is_xdna(x));
    }
    tc[k] = S[k].tconv;
    k4[k] = !transforms[k] && !tc[k] && weight_shape(k)[2] == 4;
    s2[k] = !transforms[k] && !tc[k] && ints_are(node(k).inputs[3], 2);
    k1[k] = weight_shape(k)[2] == 1;
    // Preserve the current window family's grid anchor. Other engine families
    // need their own grid declaration, not a guessed convolution geometry.
    if (!x0) { x0 = input_shape(k); k0 = k; }
  }
  void declare_pool_geometry(size_t k) {
    pool[k] = true;
    const auto& in = node(k).inputs;
    const auto kk = in[1].toIntVector(), st = in[2].toIntVector(), pd = in[3].toIntVector();
    psh[k] = {kk[0], st.empty() ? kk[0] : st[0], pd[0]};
    const auto& x = *tensor_arg(node(k), 0);
    mx[k] = psh[k].s == 1 || step_plan::split_fits(x.size(0), x.size(2), x.size(3), x.size(1));
  }
  // A chain that opens with an elementwise stage (a backward product after
  // the host finished its uniform operand): the grid is that stage's input.
  void declare_sum_geometry(size_t k) {
    if (!x0) { x0 = add_shape(k); k0 = k; }
  }
  void declare_same_channels(size_t k) { cout_r[k] = cin_r[k]; }
  void declare_unary_geometry(size_t k) {
    if (S[k].raster_unary && !x0) { x0 = stage_shape(k); k0 = k; }
  }
  void declare_unary_channels(size_t k) {
    cout_r[k] = node(k).op.schema().name() == "aten::sum" ? 1 : cin_r[k];
  }
  // A product's 1-channel operand (either argument) broadcasts into the
  // other's channels (step_plan::Stage::combine).
  void declare_add_channels(size_t k) {
    cout_r[k] = S[k].scalar.empty() ? std::max(cin_r[k], tensor_arg(node(k), 1)->size(1)) : cin_r[k];
  }
  // The tensor operand of x op c (argument 1 for c - x), else argument 0.
  const at::Tensor& add_operand(size_t k) { return *tensor_arg(node(k), size_t(S[k].scalar_tensor)); }
  conv_input_geometry::Shape add_shape(size_t k) { return shape(add_operand(k)); }
  // Source j's channels: the ones source of x op c has x's.
  int64_t add_source_channels(size_t k, size_t j) {
    return S[k].scalar.empty() ? tensor_arg(node(k), j)->size(1) : add_operand(k).size(1);
  }
  void declare_conv_channels(size_t k) {
    if (S[k].pixel_matrix) {
      cout_r[k]=S[k].pixel_matrix->output_channels();
      if (node(k).inputs[2].isTensor()) bias[k]=&node(k).inputs[2].toTensor();
      return;
    }
    // A transposed conv's weight is (cin, cout, 4, 4).
    cout_r[k] = tensor_arg(node(k), 1)->size(tc[k] ? 1 : 0);
    if (node(k).inputs[2].isTensor() && node(k).inputs[2].toTensor().defined())
      bias[k] = &node(k).inputs[2].toTensor();
  }

  bool declare_coefficient_relations(size_t b) {
    if (S[b].src < 0 || size_t(S[b].src) >= n_st) return skip("coefficient source has no declared stage");
    stats[size_t(S[b].src)] = true;
    host_statistics[size_t(S[b].src)] = true;
    std::vector<std::pair<int, float>> via{{int(b), 1.f}};
    for (int a : users[b])
      if (const auto activation = S[size_t(a)].handler->coefficient_activation)
        via.emplace_back(a, (this->*activation)(size_t(a)));
    coef[b].clear();
    for (auto [v, slope] : via)
      for (int u : users[size_t(v)])
        if (S[size_t(u)].handler->coefficient_destination)
          coef[b].push_back({u, S[size_t(u)].src == v ? 0 : 1,
                             S[size_t(u)].scalar == "act" ? act_slope(size_t(u)) : slope});  // an activation copy
    return true;
  }

  bool geometry() {
    for (size_t k = 0; k < n_st; ++k) (this->*S[k].handler->declare_geometry)(k);
    if (!x0) return skip("a forward chain without convolution geometry");
    // Each handler declares its logical input and output widths. The common
    // controller validates one output grid before any data preparation.
    f0 = s2[k0] ? 2 : 1;
    up0 = tc[k0];
    const auto half=conv_input_geometry::half_ceil;
    gh = up0 ? 2*(*x0)[2] : s2[k0] ? half((*x0)[2]) : (*x0)[2];
    gw = up0 ? 2*(*x0)[3] : s2[k0] ? half((*x0)[3]) : (*x0)[3];
    for (size_t k = 0; k < n_st; ++k) {
      // The handler's grid input, not argument 0: c - x has its 0-d constant
      // there (the planner's "rsub"), and the whole submission fell back.
      if (!tensor_arg(node(k), 0) && !S[k].row_init) return skip_stage(k, "not one grid: no tensor input");
      conv_input_geometry::Shape dims;
      try {
        dims = (this->*S[k].handler->geometry_input)(k);
      } catch (const c10::Error&) {
        return skip_stage(k, "not one grid: input not 4d");  // shape() checks the rank
      }
      const int64_t f = pool[k] && psh[k].s == 2 ? 2 : 1;
      const bool spatial_matches=tc[k] ? 2*dims[2]==gh && 2*dims[3]==gw :
          s2[k] ? half(dims[2])==gh && half(dims[3])==gw : dims[2]==gh*f && dims[3]==gw*f;
      if(dims[0]!=(*x0)[0] || !spatial_matches) {
        return skip_stage(k, "not one grid");
      }
      cin_r[k] = dims[1];
      (this->*S[k].handler->declare_channels)(k);
      cin[k] = Grid::pad(cin_r[k]);
      cout[k] = Grid::pad(cout_r[k]);
    }
    g = Grid((*x0)[0], gh, gw);
    if (g.groups > R::kMaxGroups) return skip("grid too large");

    // Readers inside the chain, and for each BatchNorm the one conv / add
    // source its coef stage writes the prologue of (directly or through an
    // activation, whose slope the coefficients then carry).
    for (size_t k = 0; k < n_st; ++k)
      for (int s : {S[k].src, S[k].src2})
        if (s >= 0) users[size_t(s)].push_back(int(k));
    for (size_t k = 0; k < n_st; ++k)
      if (const auto declare = S[k].handler->declare_relations)
        if (!(this->*declare)(k)) return false;
    return true;
  }

  void prepare_transforms() {
    for (size_t k = 0; k < n_st; ++k) {
      if (!transforms[k]) continue;
      const auto& plan = *transforms[k];
      const auto& x = *tensor_arg(node(k), 0);
      const auto& w = *tensor_arg(node(k), 1);
      if (shifted_input(k)) {
        ic[k] = stem_shift_input(x, w.size(2), plan.stride[0], plan.padding[0],
                                    Grid(plan.input[0], plan.input[2], plan.input[3]));
        TORCH_CHECK(ic[k], "stem input preparation disagrees with its geometry plan");
      } else {
        const std::vector<c10::SymInt> stride(plan.stride.begin(), plan.stride.end());
        const std::vector<c10::SymInt> padding(plan.padding.begin(), plan.padding.end());
        ic[k] = im2col_input(x, w.size(2), stride, padding);
      }
      TORCH_CHECK(shape(*ic[k]) == plan.input,"prepared convolution input disagrees with its geometry plan");
    }
  }

  void declare_rows(size_t k, const window_inputs::OutputBuffer& plan) {
    output_plans[k] = plan;
    row_values[k] = forward_row_values::Value{k, plan.rows, plan.blocks, forward_row_values::Identity{}};
  }
  void declare_conv_output(size_t k) {
    declare_rows(k, g.output_plan(g.conv_groups(cout[k]) * R::kGroupOutRows, cout[k]));
  }
  void declare_sum_output(size_t k) {
    declare_rows(k, g.output_plan(g.gs * kSumGroupRows, cout[k]));
  }
  int64_t pool_suffix_groups(size_t k) const {
    return mx[k] || cout[k] != Grid::bw(cin[k]) ? 0 :
        window_stream::compact_pool_suffix(g.B, 2*g.H, 2*g.W+2, Grid::bw(cin[k]), g.read_rows);
  }
  void declare_pool_output(size_t k) {
    const int64_t rs = 2 * cout[k];
    const size_t lead = mx[k] ? size_t((g.wp + 1) * rs * 2) : 0;
    const auto suffix = pool_suffix_groups(k);
    const size_t written = mx[k] ? lead + size_t(g.groups * R::kGroupOutRows * rs * 2)
        : suffix ? size_t((g.m_total + suffix * R::kGroupOutRows) * rs * 2)
                 : size_t(pool_plan(g.B, 2 * g.H, 2 * g.W + 2).units * 64 * rs * 2);
    const size_t bytes = std::max(written, size_t(g.read_rows * rs * 2));
    auto plan = window_inputs::output_buffer(g.row_storage(cout[k], bytes, rs), 1, bytes, lead, written);
    TORCH_CHECK(plan, "pool output has an invalid storage declaration");
    declare_rows(k, *plan);
  }
  const forward_row_values::Value* parent_value(size_t k) const {
    const int parent = S[k].src;
    if (parent < 0 || size_t(parent) >= k || !row_values[size_t(parent)]) return nullptr;
    return &*row_values[size_t(parent)];
  }
  void declare_coef_output(size_t k) {
    if (const auto* parent = parent_value(k)) row_values[k] = forward_row_values::coefficients(*parent, k);
  }
  // A unary stage's rows keep its conv's tile layout (row stride, margins).
  void declare_unary_output(size_t k) {
    if (compact_tconv_sigmoid(k)) {
      const auto& src=output_plans.at(size_t(S[k].src)).value();
      TORCH_CHECK(src.blocks==1 && src.rows.row_stride==64 && src.rows.wp==130,
                  "compact sigmoid requires the K4 merge C64 raster");
      declare_rows(k,src);
      return;
    }
    const size_t c = unary_passes[k] ? k : size_t(S[k].src);
    declare_rows(k, g.output_plan(g.conv_groups(cout[c]) * R::kGroupOutRows, cout[c]));
  }
  void declare_activation_output(size_t k) {
    if (const auto* parent = parent_value(k)) row_values[k] = forward_row_values::activation(*parent, act_slope(k));
  }
  void declare_outputs() {
    for (size_t k = 0; k < n_st; ++k) (this->*S[k].handler->declare_output)(k);
  }
  void allocate_rows(size_t k) { out[k] = g.out(*output_plans[k]); }
  void allocate_unary(size_t k) {
    const auto& primary = output_plans[k].value();
    const std::vector<window_inputs::OutputBuffer> additional = S[k].unary_outputs == unary_parameters::Outputs::ValueAndBuffer
        ? std::vector<window_inputs::OutputBuffer>{primary} : std::vector<window_inputs::OutputBuffer>{};
    auto allocation = g.allocate_outputs(output_storage::Plan(primary, additional));
    out[k] = std::move(allocation.first);
    if (!allocation.additional.empty()) unary_buffer[k] = std::move(allocation.additional.at(0));
  }
  const std::shared_ptr<Conv3x3wPacked>& unary_output(const UnaryExport& output) const {
    return output.output == 0 ? out.at(output.stage) : unary_buffer.at(output.stage);
  }
  void allocate_pool(size_t k) {
    const auto& plan = *output_plans[k];
    out[k] = acquire_npu_out(plan.rows.bytes);
    const auto [head, tail] = plan.clear_ranges(0);
    if (head.bytes) {
      std::memset(out[k]->ptr, 0, head.bytes);
      TORCH_CHECK(shim_bo_sync_to_device(out[k]->sub(head.offset, head.bytes)) == 0,
                  "failed to sync pool rows: ", shim_last_error());
    }
    if (tail.bytes) {
      std::memset(static_cast<uint8_t*>(out[k]->ptr) + tail.offset, 0, tail.bytes);
      TORCH_CHECK(shim_bo_sync_to_device(out[k]->sub(tail.offset, tail.bytes)) == 0,
                  "failed to sync pool rows: ", shim_last_error());
    }
  }

  bool buffers() {
    // C > 128: ceil(C/128) channel blocks (Grid::blocks). Each op keeps one
    // stream replayed per block (conv, sum, mean, strided and transposed
    // convs, cats, pools, phases, max, dW, coef).
    phase.emplace("npu_chain.fwd_buffers");
    for (size_t k = 0; k < n_st; ++k) {
      (this->*S[k].handler->allocate_output)(k);
      for (auto& input : input_projections[k])
        if (input) input->rows = g.out(input->output);
      if (stats[k]) {
        const auto planes = Grid::blocks(cout[k]);
        static_assert(kSumBytes % 4096 == 0);
        auto owner = acquire_npu_out(adam_layout::layout_product(planes,kSumBytes));
        for (int64_t o = 0; o < planes; ++o)
          stat[k].push_back(packed_buffer::device_view(owner,size_t(o)*kSumBytes,kSumBytes));
      }
    }
    return true;
  }

  bool prepare_inputs(size_t k) {
    for (size_t i = 0; i < source_count(k); ++i) {
      auto s = source(k, i);
      if (!s) return skip("an outside input the stages cannot read");
      src[k][i] = std::move(*s);
    }
    if (shifted_input(k)) src[k][0].raw = true;
    return true;
  }
  // The first channel a unary stage reads of its conv's output (a channel
  // slice view: step_plan::channel_slice).
  int64_t unary_first_channel(size_t k) {
    const auto& x = *tensor_arg(node(k), 0);
    return x.storage_offset() / (x.size(2) * x.size(3));
  }
  bool declare_unary_relations(size_t k) {
    if (S[k].raster_unary) {
      cout[k] = 128;
      const window_stream::Materialize recipe{g.conv_groups(cout[k]),g.wp,(cin_r[k]+63)/64,unary_exports(k)};
      const auto& catalogue = program_stream::catalogue();
      unary_passes[k] = SeparateUnary{{window_stream::describe(recipe,{128,1}),
                                      catalogue.select("conv3x3w",window_stream::selectors(recipe)).needs}};
      return true;
    }
    const int p = S[k].src;
    const std::string kind = p >= 0 && size_t(p) < k ? S[size_t(p)].handler->kind : "";
    if (kind != "conv" && kind != "add") return skip("a unary stage without its conv or sum");
    const size_t c = size_t(p);
    // A sum exports from its one 64-channel plane (window_exports::tile_shape).
    if (kind == "add" && Grid::bw(cout[c]) != 64) return skip("a unary export of a sum wider than 64 channels");
    compact_sigmoid[k] = declare_compact_tconv_sigmoid(k);
    if (compact_tconv_sigmoid(k)) {
      cout[k]=cout[c];
      return true; // standalone envelope stream after the merge, not an export tile
    }
    const auto& x = *tensor_arg(node(k), 0);
    const int64_t hw = x.size(2) * x.size(3);
    // A 1x1 conv is the same window stream with only its centre tap: its
    // tiles are the 3x3's (lab04's output head).
    if (s2[c] || tc[c] || k4[c] || S[c].im2col || Grid::blocks(cout[c]) != 1 || x.storage_offset() % hw ||
        unary_first_channel(k) + cin_r[k] > cout_r[c])
      return skip("a unary export without its conv's export tile");
    const auto operation = unary_exports(k);
    for (size_t output = 0; output < size_t(operation.count); ++output) exports[c].push_back({k, output});
    if (!export_recipes[c].count) export_recipes[c].count = 1;  // raw producer rows
    export_recipes[c].include_outputs(operation);
    cout[k] = cout[c];  // its rows have the conv's width
    return true;
  }
  window_stream::Exports unary_exports(size_t k) const {
    const auto& op = node(k).op.schema().name();
    window_stream::Exports recipe;
    if (S[k].row_init) {
      recipe.count = 1;
      recipe.channel_layout = true;
      return recipe;
    }
    recipe.count = int64_t(unary_parameters::output_count(S[k].unary_outputs));
    recipe.tanh = op == "aten::tanh";
    recipe.sigmoid = op == "aten::sigmoid";
    recipe.clamp = op == "aten::clamp";
    recipe.abs = op == "aten::abs";
    recipe.sgn = op == "aten::sgn";
    recipe.channel_sum = op == "aten::sum";
    recipe.log_sigmoid = op == "aten::log_sigmoid_forward";
    TORCH_CHECK(recipe.any() && (recipe.count == 1 || recipe.log_sigmoid), "invalid unary output declaration");
    return recipe;
  }
  void set_export_groups(size_t producer, const std::vector<unary_fusion::Group>& groups) {
    exports[producer].clear();
    export_recipes[producer] = {};
    for (const auto& group : groups) {
      const auto operation = unary_exports(group.stage);
      TORCH_CHECK(size_t(operation.count) == group.outputs, "unary output group changed after declaration");
      export_recipes[producer].include_outputs(operation);
      for (size_t output = 0; output < group.outputs; ++output) exports[producer].push_back({group.stage, output});
    }
    if (!groups.empty()) ++export_recipes[producer].count;  // raw producer rows
  }
  void resolve_unary_passes() {
    resolve_layout_inputs();
    const auto compiler = program_compiler_service();
    const auto& catalogue = program_stream::catalogue();
    for (size_t producer = 0; producer < n_st; ++producer) {
      if (exports[producer].empty()) continue;
      std::vector<unary_fusion::Group> groups;
      for (const auto& output : exports[producer])
        if (output.output == 0) groups.push_back({output.stage, size_t(unary_exports(output.stage).count)});
      unary_fusion::Partition partition;
      try {
        partition = unary_fusion::partition(groups, [&](const auto& fused) -> std::optional<unary_fusion::Rejection> {
          set_export_groups(producer, fused);
          if (!compiler) return std::nullopt;  // normal whole-step selection reports the missing service
          const auto describe = S[producer].handler->describe_normal_recipe;
          TORCH_CHECK(describe, "unary producer has no declared window recipe");
          const auto recipe = (this->*describe)(producer);
          const auto needs = catalogue.select_features("conv3x3w", window_stream::features(recipe)).needs;
          const auto plan = compiler->prepare_images({needs}, catalogue);
          return unary_fusion::resource_rejection(plan, catalogue, needs);
        });
      } catch (const std::runtime_error&) {
        // An ordinary compiler failure is not a split reason. Retain only
        // the known drain-capacity cuts, then let whole-step selection fail
        // through its existing warning and CPU fallback.
        partition = unary_fusion::partition(groups, [](const auto&) -> std::optional<unary_fusion::Rejection> {
          return std::nullopt;
        });
      }
      set_export_groups(producer, partition.fused);
      for (auto& detached : partition.separate) {
        const size_t k = detached.group.stage;
        WindowStream stream;
        stream.groups = g.conv_groups(128);
        stream.wp = g.wp;
        stream.chunks = cout[producer] / 64;
        stream.in_cin = cout[producer];
        stream.mat = true;
        unary_exports(k).apply(stream, 0);
        unary_passes[k] = SeparateUnary{{stream, catalogue.select("conv3x3w", stream.selectors()).needs}};
        cout[k] = 128;
        if (lazy_debug()) std::visit([&](const auto& reason) {
          using R = std::decay_t<decltype(reason)>;
          if constexpr (std::is_same_v<R, unary_fusion::QueueOverflow>)
            std::fprintf(stderr, "lazy unary #%lu: NPU materialize, output queue %zu > %zu\n",
                         (unsigned long)node(k).seq, reason.required, reason.capacity);
          else
            std::fprintf(stderr, "lazy unary #%lu: NPU materialize, %s %ld > %ld\n",
                         (unsigned long)node(k).seq, program_partition::resource_name(reason.resource),
                         (long)reason.required, (long)reason.capacity);
        }, detached.reason);
      }
    }
  }
  #include "spatial_fold.inc"

  void declare_layout_geometry(size_t k) {
    if (!x0) { x0 = layout_shape(k); k0 = k; }
  }
  void declare_layout_channels(size_t k) {
    TORCH_CHECK(S[k].row_init, "row initialization has no retained semantics");
    cout_r[k] = row_initialization::view(*S[k].row_init).sizes[1];
  }
  void resolve_layout_inputs() {
    const auto materialize = [&](size_t k) {
      cout[k]=std::max<int64_t>(128,Grid::pad(cout_r[k]));
      LayoutMaterialize result;
      const auto append = [&](auto value,int64_t channels) {
        auto recipe=window_stream::Materialize{g.conv_groups(128),g.wp,(channels+63)/64,unary_exports(k)};
        result.passes.push_back({std::move(value),window_stream::require_program(std::move(recipe),program_stream::catalogue()),{}});
      };
      if (const auto* fill=std::get_if<row_initialization::Constant>(&*S[k].row_init)) {
        // Bound: one raster tile per 128-channel output block (planner
        // metadata for row initialization, no streams).
        for (int64_t block=0;block<Grid::blocks(cout[k]);++block) {
          if (std::holds_alternative<row_initialization::ZeroScalar>(fill->scalar))
            result.rasters.push_back({block,false,{}});
          else append(ConstantLayoutTile{block},std::min<int64_t>(128,cin_r[k]));
        }
      } else {
        const auto& write=std::get<row_initialization::Copy>(*S[k].row_init).write;
        const auto& copy=write.value;
        row_initialization::CopyBasis basis=write.reads_previous_rows()
            ? row_initialization::CopyBasis{row_initialization::FromWritten{}}
            : row_initialization::CopyBasis{row_initialization::FromZero{}};
        for (const auto& pass:row_initialization::copy_passes(copy.assignments.back(),cout_r[k],basis)) {
          if (result.rasters.empty() || result.rasters.back().block!=pass.block)
            result.rasters.push_back({pass.block,write.reads_previous_rows(),{}});
          if (const auto* tile=std::get_if<row_initialization::CopyTile>(&pass.source))
            result.rasters.back().bands.push_back(*tile);
        }
      }
      TORCH_CHECK(!result.passes.empty() || !result.rasters.empty(),"channel initialization has no declared work");
      layout_inputs[k]=std::move(result);
    };
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].row_init) continue;
      if (std::holds_alternative<row_initialization::Constant>(*S[k].row_init)) {
        materialize(k);
        continue;
      }
      const int parent = S[k].src;
      std::optional<int64_t> columns;
      if (parent >= 0 && size_t(parent) < k)
        if (const auto describe = S[size_t(parent)].handler->describe_normal_recipe)
          columns = std::visit([](const auto& recipe) -> std::optional<int64_t> {
            using Recipe = std::decay_t<decltype(recipe)>;
            if constexpr (std::is_same_v<Recipe, window_stream::Convolution>) return recipe.taps.matrix.narrow ? 64 : 128;
            // A sum exposes one plane, and its prologue export geometry is
            // defined only up to wp=66 (window_exports::tile_shape).
            else return recipe.channels == 64 && recipe.wp <= 66 ? std::optional<int64_t>{64} : std::nullopt;
          }, (this->*describe)(size_t(parent)));
      // Only a finished raw producer tile is attachable. A backward unary's
      // derivative exists in export parts, not in its engine's raw gradient
      // tile. Materialize those finished rows instead of reusing raw gradients.
      const auto& initialization=std::get<row_initialization::Copy>(*S[k].row_init).write;
      const bool attach = !S[k].input_projections[0] && !initialization.reads_previous_rows() &&
          parent >= 0 && size_t(parent) < k && S[size_t(parent)].handler->describe_normal_recipe &&
          !stats[size_t(parent)] &&
          (!S[size_t(parent)].parts || (S[size_t(parent)].parts->inputs.size() == 1 && S[size_t(parent)].parts->inputs[0].up == 1)) &&
          !s2[size_t(parent)] && !tc[size_t(parent)] &&
          !k4[size_t(parent)] && Grid::blocks(cout[size_t(parent)]) == 1 &&
          cin_r[k] == cout_r[size_t(parent)] && columns && cout_r[k] <= *columns &&
          (!S[size_t(parent)].handler->coefficient_activation);
      if (attach) {
        const size_t producer = size_t(parent);
        layout_inputs[k] = LayoutAttachment{producer};
        cout[k] = *columns;
        exports[producer].push_back({k,0});
        if (!export_recipes[producer].count) export_recipes[producer].count = 1;
        export_recipes[producer].include_outputs(unary_exports(k));
      } else {
        materialize(k);
      }
    }
  }
  void declare_layout_output(size_t k) {
    TORCH_CHECK(layout_inputs[k], "channel initialization has no input interface declaration");
    declare_rows(k, g.output_plan(g.conv_groups(cout[k]) * R::kGroupOutRows, cout[k]));
    if (auto* materialize=std::get_if<LayoutMaterialize>(&*layout_inputs[k]))
      for (const auto& pass:materialize->passes)
        if (const auto* copy=std::get_if<row_initialization::CopyPass>(&pass.value))
          if (std::holds_alternative<row_initialization::Temporary>(copy->output)) {
            materialize->temporary=g.output_plan(g.conv_groups(128)*R::kGroupOutRows,128);
            break;
          }
    if (const auto* recipe=std::get_if<row_initialization::Copy>(&*S[k].row_init)) {
      const auto* copy=&recipe->write;
      if (copy->whole_target()) return;
      if (const auto* ready=copy->ready_target()) {
        layout_versions[k]=BoundaryVersionPlan{*ready,copy->value.view};
        return;
      }
      if (const auto* argument=std::get_if<step_graph::Argument>(&copy->preserved().basis.origin)) {
        RowWriteVersion::Basis basis=copy->reads_previous_rows()
            ? RowWriteVersion::Basis{RowWriteVersion::Rows{copy->preserved().basis.view}}
            : RowWriteVersion::Basis{RowWriteVersion::Zero{}};
        layout_versions[k]=declare_row_write_version(*order.at(copy->preserved().basis.node),copy->preserved().basis.node,
            *argument,copy->value.view,std::move(basis));
      } else {
        layout_versions[k]=OutputVersionPlan{copy->preserved().basis.node,order.at(copy->preserved().basis.node)->seq,
            std::get<step_graph::Output>(copy->preserved().basis.origin),copy->value.view};
      }
    }
  }
  void allocate_layout(size_t k) {
    const auto* materialize=std::get_if<LayoutMaterialize>(&*layout_inputs[k]);
    const auto& plan=output_plans[k].value();
    // The raster worker owns every word, including the leading and trailing
    // halo. Do not zero the fresh allocation through a mapped CPU writer.
    out[k]=materialize && !materialize->rasters.empty()?acquire_npu_out(plan.rows.bytes):g.out(plan);
    if (materialize && materialize->temporary) layout_temporary[k]=g.out(*materialize->temporary);
  }
  std::optional<at::Tensor> read_scalar_rows(size_t k,size_t operand,const at::Tensor& tensor) {
    const auto& plan=scalar_rows.at(k).at(operand);
    const auto* source=plan && saved_sources ? saved_sources->find(plan->parent.reference()) : nullptr;
    const auto* rows=source ? std::get_if<PublishedRowSource>(source) : nullptr;
    if(!rows || !row_declarations::same_view(rows->view,plan->parent.view) || !published_rows_current(tensor,*rows))return std::nullopt;
    const auto* boundary=std::get_if<row_input_projection::Boundary>(&plan->parent.source);
    if(boundary && !row_input_projection::same_version(*boundary,rows->version))return std::nullopt;
    return read_published_scalar(tensor,plan->point,*rows);
  }
  bool host_scalar_ready(const at::Tensor& tensor) const {
    auto* allocation=xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
    if(!allocation || allocation->pending_value.load(std::memory_order_acquire) ||
        allocation->coherency==XdnaCoherency::DeviceDirty)return false;
    {
      std::lock_guard<std::mutex> lock(allocation->pending_mutex);
      if(allocation->pending_host_write)return false;
    }
    std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
    return !allocation->virtual_value;
  }
  std::optional<uint16_t> constant_row_bits(size_t k, const row_initialization::Constant& fill,
                                            const torch::jit::Stack& arguments) {
    if (std::holds_alternative<row_initialization::ZeroScalar>(fill.scalar)) return uint16_t(0);
    if (const auto* literal = std::get_if<step_graph::Argument>(&fill.scalar))
      return arguments.at(literal->index).toScalar().toBFloat16().x;
    const auto& uniform = std::get<row_initialization::UniformOperands>(fill.scalar);
    const auto declared=[&](size_t operand){return operand<scalar_rows[k].size() && scalar_rows[k][operand].has_value();};
    for (size_t operand=0;operand<uniform.inputs.size();++operand) {
      const auto& read=uniform.inputs[operand];
      const auto& tensor = adam_engine::tensor_argument_at(read.argument, arguments, 0);
      if (!tensor.defined() || !row_declarations::same_view(prepared_output_view(tensor), read.view) ||
          tensor.is_neg() || tensor.is_conj() ||
          (tensor.device().type() != at::kCPU && !is_xdna(tensor))) return std::nullopt;
      if (is_xdna(tensor) && (tensor.storage_offset()!=0 || tensor.storage().nbytes()!=tensor.element_size()) &&
          !declared(operand) && !host_scalar_ready(tensor)) return std::nullopt;
    }
    auto scalar_arguments = arguments;
    for (size_t operand=0;operand<uniform.inputs.size();++operand) {
      const auto& read=uniform.inputs[operand];
      const auto& tensor = adam_engine::tensor_argument_at(read.argument, arguments, 0);
      if(is_xdna(tensor) && declared(operand)) {
        auto scalar=read_scalar_rows(k,operand,tensor);
        if(!scalar)return std::nullopt;
        scalar_arguments.at(read.argument.index)=std::move(*scalar);
        continue;
      }
      if (is_xdna(tensor) && tensor.storage_offset()==0 && tensor.storage().nbytes()==tensor.element_size()) ensure_host_current(tensor);
      const auto cpu = is_xdna(tensor) ? cpu_alias(tensor) : tensor;
      // Rank affects Torch's scalar-tensor promotion. A four-dimensional
      // expanded BF16 input must not become a zero-dimensional BF16 input.
      scalar_arguments.at(read.argument.index) = cpu.as_strided(std::vector<int64_t>(size_t(cpu.dim()), 1),
                                                               cpu.strides(), cpu.storage_offset());
    }
    const auto& target = adam_engine::tensor_argument_at(fill.target.argument, arguments, 0);
    scalar_arguments.at(fill.target.argument.index) = at::empty(std::vector<int64_t>(4, 1), target.options().device(at::kCPU));
    node(k).op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::CPU), &scalar_arguments);
    TORCH_CHECK(scalar_arguments.size() == 1 && scalar_arguments[0].isTensor(), "uniform initialization needs one tensor result");
    const auto& result = scalar_arguments[0].toTensor();
    TORCH_CHECK(result.device().type() == at::kCPU && result.scalar_type() == at::kBFloat16 && result.numel() == 1,
                "uniform initialization changed its scalar result contract");
    return result.const_data_ptr<c10::BFloat16>()->x;
  }
  std::optional<Src> compact_copy_raster(const at::Tensor& tensor,const step_graph::Tensor& geometry) {
    if (!is_xdna(tensor) || geometry.sizes.size()!=4 || tensor.scalar_type()!=at::kBFloat16 ||
        !tensor.is_contiguous() || tensor.is_neg() || tensor.is_conj() || tensor.storage_offset() || virtual_value_of(tensor))
      return std::nullopt;
    const auto& d=geometry.sizes;
    if (d[0]!=g.B || d[2]!=g.H || d[3]!=g.W || d[1]<=0 ||
        tensor.numel()!=adam_layout::layout_product(adam_layout::layout_product(d[0],d[1]),
                                                   adam_layout::layout_product(d[2],d[3]))) return std::nullopt;
    auto* a=allocation_from_tensor(tensor);
    const auto bytes=(uint64_t(tensor.numel())+1)/2*4;
    if (!a || !a->bo || bytes>a->bytes || uint64_t(tensor.numel())*2!=tensor.storage().nbytes() ||
        a->pending_value.load(std::memory_order_acquire)) return std::nullopt;
    {std::lock_guard<std::mutex> lock(a->pending_mutex); if(a->pending_host_write)return std::nullopt;}
    const auto channels=std::max<int64_t>(128,Grid::pad(d[1]));
    const auto plane_bytes=g.dbytes(channels);
    if (plane_bytes%256) return std::nullopt;
    const auto input_sample=uint64_t(tensor.numel()/d[0])*2;
    const auto output_sample=uint64_t(g.m_total/d[0])*256;
    auto window=std::min(kRegion/input_sample,kRegion/output_sample);
    // NchwRaster cuts the shim step and iteration bounds inside its
    // resident template. The host only splits the relocation envelope.
    if(input_sample%4 && uint64_t(d[0])>window)window&=~uint64_t(1);
    if(!window)return std::nullopt; // One indivisible batch row exceeds the relocation region.
    const auto stamp=allocation_stamp(*a);
    for (const auto& cached : compact_raster_cache)
      if (cached.sizes == geometry.sizes && allocation_matches(cached.stamp, *a))
        return cached.source;
    if(d[1]<=128 && tensor.sizes().equals(d)) {
      std::lock_guard<std::mutex> lock(a->packed_mutex);
      if(a->imported_raster && a->imported_raster_shape==d && allocation_matches(a->imported_raster_stamp,*a)) {
        auto cached=std::static_pointer_cast<Conv3x3wPacked>(a->imported_raster->buffer);
        Src source;source.rs=128;source.zero_channels=true;
        source.at.push_back(g.block(cached,channels,0));
        keep.push_back(std::move(cached));
        return source;
      }
    }
    const auto service=program_compiler_service();
    if(!service)return std::nullopt;
    const auto& cat=program_stream::catalogue();
    const auto choice=service->prepare_images({cat.select("halfword_copy",std::nullopt).needs},cat);
    const auto* ready=std::get_if<program_partition::Ready>(&choice.choice.result);
    if(!ready || ready->programs.size()!=1)return std::nullopt;
    const auto& canonical=choice.choice.candidates.at(ready->programs.front()).identity;
    const auto& image=choice.cached.at(canonical);
    const auto& built=std::get<program_outcome::Image>(image.outcome.result);
    const program_selection::Program selected{canonical,image,
        program_kernel::Identity::compiled((image.directory/"program.xclbin").string(),image.outcome.source_identity,
                                           image.outcome.request_identity,built.static_identity)};
    const auto planes=Grid::blocks(channels);
    auto owner=acquire_npu_out_fresh(plane_bytes*size_t(planes));
    Src source;
    source.rs=128;
    source.zero_channels=true;
    StreamList entries;
    std::vector<Targets> bindings;
    const auto append=[&](std::string text,Targets targets) {
      auto key=text;  // submission key omits the compiler prefix
      std::replace(key.begin(),key.end(),',','_');
      entries.push_back({"halfword_copy",cat.submission_key("halfword_copy",key),"--halfword-copy "+text,{}});
      bindings.push_back(std::move(targets));
    };
    for(int64_t plane=0;plane<planes;++plane) source.at.push_back(g.block(owner,channels,plane));
    // Each relocation window owns a run of whole disjoint output planes.
    // A large plane still takes one region at a time as before.
    const auto plane_window=std::max<int64_t>(1,kRegion/plane_bytes);
    for(int64_t plane=0;plane<planes;plane+=plane_window) {
      const auto& dest=source.at[plane];
      const auto run=std::min(planes-plane,plane_window);
      uint64_t written=0;
      for(uint64_t first=0;first<uint64_t(d[0]);first+=window) {
        const auto count=std::min(window,uint64_t(d[0])-first);
        auto span=count*output_sample;
        if(first+count==uint64_t(d[0]))span=std::min(kRegion,plane_bytes-written);
        std::string text="n";
        for(const auto v:{int64_t(count),d[1],d[2],d[3],plane*128,int64_t(span/256)})text+=","+std::to_string(v);
        if(run>1) text+=","+std::to_string(run)+","+std::to_string(plane_bytes/256);
        append(std::move(text),{{0,{{a->bo,first*input_sample}}},{2,{{dest.bo,dest.off+written}}}});
        written+=span;
      }
      while(written<plane_bytes) {
        const auto span=std::min(kRegion,plane_bytes-written);
        const auto s=std::to_string(span/256)+",0,"+std::to_string(g.wp)+","+std::to_string((g.H+2)*g.wp);
        append("r,"+s+",0,0,0,0,0,0,0,0,0,0,128,0",{{2,{{dest.bo,dest.off+written}}}});
        written+=span;
      }
    }
    auto* program=selected_chain_program(selected,entries);
    ensure_device_current(tensor);
    TORCH_CHECK(allocation_from_tensor(tensor)==a && allocation_matches(stamp,*a) && !virtual_value_of(tensor),
                "compact copy source changed before the raster sweep");
    auto marker=acquire_npu_out_fresh(4096);
    submit(*program,entries,bindings,marker->bo,"npu_compact_copy_raster");
    owner->host_dirty=false;
    if(d[1]<=128 && tensor.sizes().equals(d)) {
      auto rows=g.row_value(owner,channels,128,true);
      rows->zero_channels=true;
      std::lock_guard<std::mutex> lock(a->packed_mutex);
      TORCH_CHECK(allocation_matches(stamp,*a),"compact raster publication source changed during import");
      a->imported_raster=std::move(rows);
      a->imported_raster_shape=d;
      a->imported_raster_stamp=stamp;
    }
    keep.push_back(std::move(owner));
    compact_raster_cache.push_back({stamp, geometry.sizes, source});
    return source;
  }
  bool prepare_layout_inputs(size_t k) {
    TORCH_CHECK(layout_inputs[k], "channel initialization has no input interface");
    if (const auto* fill = std::get_if<row_initialization::Constant>(&*S[k].row_init)) {
      torch::jit::Stack arguments;
      if (node(k).done || !node_arguments(node(k), arguments))
        return skip_stage(k, "constant initialization target is no longer live");
      const auto& target = adam_engine::tensor_argument_at(fill->target.argument, arguments, 0);
      const auto& view = fill->target.view;
      const auto& geometry = fill->geometry ? *fill->geometry : view;
      auto* allocation = is_xdna(target) ? xdna_allocation_of(target.storage().unsafeGetStorageImpl()) : nullptr;
      if (!allocation || target.is_neg() || target.is_conj() || !tensor_view_matches(target, view) ||
          !prepared_results::whole_reshape_alias(geometry, prepared_output_view(target), target.storage().nbytes(), allocation->bytes))
        return skip_stage(k, "constant initialization lacks an exact whole-storage target");
      constant_bits[k] = constant_row_bits(k, *fill, arguments);
      if (!constant_bits[k]) return skip_stage(k, "uniform initialization needs scalar storage");
      if (std::holds_alternative<row_initialization::ZeroScalar>(fill->scalar)) return true;
      // Materialize supplies the existing producer/tile interface. The fill
      // renderer ignores its bits, so reuse the process-cached constant rows.
      src[k][0] = ones_source(std::min<int64_t>(128, cin_r[k]));
      return true;
    }
    const auto& init = std::get<row_initialization::Copy>(*S[k].row_init).write;
    const bool whole=init.whole_target()!=nullptr;
    auto& version=layout_versions.at(k);
    const auto* cell=whole ? nullptr : std::get_if<std::shared_ptr<RowWriteVersion>>(&version);
    const auto* output=whole ? nullptr : std::get_if<OutputVersionPlan>(&version);
    const auto* boundary=whole ? nullptr : std::get_if<BoundaryVersionPlan>(&version);
    torch::jit::Stack basis_args, copy_args;
    if ((!whole && ((cell && !*cell) || (!cell && !output && !boundary))) || node(k).done || !node_arguments(node(k),copy_args))
      return skip_stage(k,"channel initialization target is no longer live");
    const auto& target = adam_engine::tensor_argument_at(init.copy.target, copy_args, 0);
    const auto& source_tensor = adam_engine::tensor_argument_at(init.copy.source, copy_args, 0);
    if (!is_xdna(target)) return skip_stage(k,"channel initialization target is not an XDNA value");
    at::Tensor parent_tensor;
    if (whole) {
      parent_tensor=tensor_on_storage(target.storage().getWeakStorageImpl().lock(),init.value.view.sizes,
          init.value.view.strides,init.value.view.offset,at::kBFloat16);
    } else if (boundary) {
      parent_tensor=tensor_on_storage(target.storage().getWeakStorageImpl().lock(),boundary->view.sizes,
          boundary->view.strides,boundary->view.offset,at::kBFloat16);
    } else if (cell && (*cell)->completed) {
      auto storage=(*cell)->completed->storage.lock();
      if (!storage) return skip_stage(k,"channel initialization predecessor storage expired");
      parent_tensor=tensor_on_storage(std::move(storage),(*cell)->view.sizes,(*cell)->view.strides,
                             (*cell)->view.offset,at::kBFloat16);
    } else if (output) {
      parent_tensor=tensor_on_storage(target.storage().getWeakStorageImpl().lock(),output->view.sizes,
          output->view.strides,output->view.offset,at::kBFloat16);
    } else {
      auto& basis_node=*order.at(init.preserved().basis.node);
      if (init.reads_previous_rows() || basis_node.done || !node_arguments(basis_node,basis_args))
        return skip_stage(k,"channel initialization predecessor version is not available");
      parent_tensor=adam_engine::tensor_argument_at(std::get<step_graph::Argument>(init.preserved().basis.origin),basis_args,0);
    }
    auto* allocation = is_xdna(parent_tensor) ? xdna_allocation_of(parent_tensor.storage().unsafeGetStorageImpl()) : nullptr;
    if (!allocation || parent_tensor.is_neg() || parent_tensor.is_conj() || target.is_neg() || target.is_conj() ||
        source_tensor.is_neg() || source_tensor.is_conj() || !is_xdna(target) ||
        target.storage().unsafeGetStorageImpl() != parent_tensor.storage().unsafeGetStorageImpl() ||
        !tensor_view_matches(parent_tensor, init.value.view) || !tensor_view_matches(target, init.value.assignments.back().target) ||
        !tensor_view_matches(source_tensor, init.value.assignments.back().source.view) ||
        !prepared_results::whole_alias(init.value.view, prepared_output_view(parent_tensor), parent_tensor.storage().nbytes(), allocation->bytes) ||
        (cell && (*cell)->completed && !allocation_matches((*cell)->completed->allocation,*allocation)))
      return skip_stage(k, "channel initialization lacks an exact whole-storage target");
    if (const auto& geometry=init.value.assignments.back().source_geometry) {
      auto* source_allocation=is_xdna(source_tensor) ? xdna_allocation_of(source_tensor.storage().unsafeGetStorageImpl()) : nullptr;
      if (!source_allocation || !prepared_results::whole_reshape_alias(*geometry,prepared_output_view(source_tensor),
            source_tensor.storage().nbytes(),source_allocation->bytes))
        return skip_stage(k,"copy source reshape lacks exact whole storage");
    }
    if (std::holds_alternative<LayoutAttachment>(*layout_inputs[k])) return true;
    if (init.reads_previous_rows()) {
      const auto& plan=layout_previous_plans[k];
      const auto* saved=plan && saved_sources ? saved_sources->find(plan->reference()) : nullptr;
      const auto* rows=saved ? std::get_if<PublishedRowSource>(saved) : nullptr;
      const auto* expected=plan ? std::get_if<row_input_projection::Boundary>(&plan->source) : nullptr;
      if (!rows || !row_declarations::same_view(rows->view,plan->view) ||
          (boundary && (!expected || !row_input_projection::same_version(*expected,rows->version))))
        return skip_stage(k,"channel replacement has no completed predecessor publication");
      auto previous=published_row_input(parent_tensor,g,plan->physical_channels,*rows,keep);
      if (!previous || (previous->rs!=64 && previous->rs!=128) ||
          previous->at.size()!=size_t(Grid::blocks(cout[k])))
        return skip_stage(k,"channel replacement has incompatible predecessor rows");
      layout_previous[k]=std::move(*previous);
      if (output) {
        PublishedWriteVersion completed{output->node,output->sequence,output->output,output->view,
            {target.storage().getWeakStorageImpl(),rows->version}};
        version=std::move(completed);
      } else if (boundary) {
        BoundaryWriteVersion completed{expected->source,boundary->view,
            {target.storage().getWeakStorageImpl(),rows->version}};
        version=std::move(completed);
      }
    }
    if (input_projections[k][0]) {
      auto projected=projected_source(k,0);
      if (!projected) return skip_stage(k,"a copy slice without its exact completed parent rows");
      src[k][0]=std::move(*projected);
    } else if (!std::holds_alternative<UnboundProjection>(copy_sources[k])) {
      if (const auto* local=std::get_if<forward_row_values::Value>(&copy_sources[k])) {
        src[k][0]=row_source(*local);
      } else {
        const auto* declared=std::get_if<row_declarations::ChannelProjection>(&copy_sources[k]);
        const auto* ready=std::get_if<ReadyRowSource>(&copy_sources[k]);
        TORCH_CHECK(declared || ready,"copy source has an invalid row declaration");
        const row_declarations::Reference reference=declared ? declared->source : ready->parent.source;
        const auto& view=declared ? declared->parent.view : ready->view;
        const int64_t channels=declared ? int64_t(declared->parent.value.blocks)*declared->parent.value.rows.row_stride
                                        : ready->parent.physical_channels;
        const auto* saved=saved_sources ? saved_sources->find(reference) : nullptr;
        const auto* rows=saved ? std::get_if<PublishedRowSource>(saved) : nullptr;
        if (!rows || !row_declarations::same_view(rows->view,view))
          return skip_stage(k,"a declared copy source without its exact completed publication");
        at::Tensor source_parent=source_tensor;
        if (const auto& geometry=init.value.assignments.back().source_geometry) {
          auto* source_allocation=xdna_allocation_of(source_tensor.storage().unsafeGetStorageImpl());
          if (!source_allocation || !prepared_results::whole_reshape_alias(*geometry,prepared_output_view(source_tensor),
                source_tensor.storage().nbytes(),source_allocation->bytes))
            return skip_stage(k,"copy source reshape lacks exact whole storage");
          source_parent=tensor_on_storage(source_tensor.storage().getWeakStorageImpl().lock(),geometry->sizes,
              geometry->strides,geometry->offset,at::kBFloat16);
        }
        auto bound=published_row_input(source_parent,g,channels,*rows,keep);
        if (!bound) return skip_stage(k,"a declared copy source with a stale view or allocation version");
        src[k][0].at=std::move(bound->at);
        src[k][0].rs=bound->rs;
      }
    } else if (const auto rows=capture_row_storage(source_tensor.storage().unsafeGetStorageImpl())) {
      auto bound=published_row_input(source_tensor,g,Grid::pad(cin_r[k]),*rows,keep);
      if (!bound) return skip_stage(k,"halfword raster source publication has an incompatible view or grid");
      src[k][0].at=std::move(bound->at);
      src[k][0].rs=bound->rs;
      src[k][0].zero_channels=bound->zero_channels;
    } else if (is_xdna(source_tensor)) {
      const auto& assignment=init.value.assignments.back();
      auto compact=compact_copy_raster(source_tensor,assignment.source_geometry?*assignment.source_geometry:assignment.source.view);
      if(!compact)return skip_stage(k,"unbound XDNA copy source has no admitted compact raster sweep");
      src[k][0]=std::move(*compact);
    } else if (!prepare_inputs(k)) return false;
    const auto& input = src[k][0];
    // TODO: declared affine/composite materialization must preserve copy bits.
    // Do not insert an identity float prologue: it can change NaN payloads.
    if (input.at.size() != size_t(Grid::blocks(cin_r[k])) || input.coef || input.seg ||
        (input.rs != 64 && input.rs != 128))
      return skip_stage(k, "channel initialization needs canonical raw source planes");
    const auto& rasters=std::get<LayoutMaterialize>(*layout_inputs[k]).rasters;
    if (!rasters.empty()) {
      const auto fits=[&](const Target& target,int64_t stride) {
        return target.bo && target.off%4==0 && target.off<=shim_bo_size(target.bo) &&
            uint64_t(g.m_total)*uint64_t(stride)*2<=shim_bo_size(target.bo)-target.off;
      };
      for (const auto& raster:rasters) {
        if (raster.preserve) {
          const auto& old=layout_previous[k].value();
          const auto live=std::min<int64_t>(128,cout_r[k]-raster.block*128);
          if (old.rs<live || !fits(old.at.at(size_t(raster.block)),old.rs))
            return skip_stage(k,"halfword raster predecessor lacks its complete readable plane");
        }
        for (const auto& band:raster.bands)
          if (band.source_first+band.channels>input.rs ||
              !fits(input.at.at(size_t(band.source_block)),input.rs))
            return skip_stage(k,"halfword raster bands exceed the completed source plane");
      }
    }
    return true;
  }
  int64_t layout_source_block(const LayoutPass& pass) const {
    if (const auto* copy=std::get_if<row_initialization::CopyPass>(&pass.value))
      if (const auto* source=std::get_if<row_initialization::CopyTile>(&copy->source)) return source->source_block;
    return 0;
  }
  int64_t layout_source_channels(size_t k,const LayoutPass& pass) const {
    if (const auto* copy=std::get_if<row_initialization::CopyPass>(&pass.value))
      if (const auto* source=std::get_if<row_initialization::CopyTile>(&copy->source)) return source->source_channels;
    return std::min<int64_t>(128,cin_r[k]);
  }
  int64_t layout_saved_stride(size_t k,const LayoutPass& pass) const {
    if (const auto* copy=std::get_if<row_initialization::CopyPass>(&pass.value)) {
      if (std::holds_alternative<row_initialization::FromTemporary>(copy->previous)) return 128;
      if (std::holds_alternative<row_initialization::FromWritten>(copy->previous)) return layout_previous[k].value().rs;
    }
    return 0;
  }
  unary_parameters::Export layout_record(size_t k,const LayoutPass& pass) {
    if (const auto* constant=std::get_if<ConstantLayoutTile>(&pass.value)) return constant_fill_record(k,constant->block);
    const auto& copy=std::get<row_initialization::CopyPass>(pass.value);
    const bool replace=!std::holds_alternative<row_initialization::FromZero>(copy.previous);
    const auto channels=uint32_t(std::min<int64_t>(128,cout_r[k]-copy.block*128));
    return std::visit([replace,channels](const auto& tile) -> unary_parameters::Export {
      using Tile=std::decay_t<decltype(tile)>;
      if constexpr(std::is_same_v<Tile,row_initialization::ZeroTile>) {
        if (replace) return {unary_parameters::ChannelKeep{channels},0,0};
        return {unary_parameters::ChannelZero{},0,1};
      } else {
        unary_parameters::Operation operation=replace
            ? unary_parameters::Operation{unary_parameters::ChannelReplace{uint32_t(tile.destination_first),channels}}
            : unary_parameters::Operation{unary_parameters::ChannelPlace{uint32_t(tile.destination_first)}};
        return {std::move(operation),uint32_t(tile.source_first),uint32_t(tile.channels)};
      }
    },copy.source);
  }
  // The relocation ABI has per-argument 256 MiB regions. Bind each window
  // at its actual byte origin; pixel masking keeps the sample phase.
  static constexpr int64_t kHalfwordRasterWindow=(int64_t(1)<<28)/256;
  size_t halfword_raster_windows(size_t k) const {
    return size_t(R::ceil_div(int64_t(output_plans[k]->block_bytes/256),kHalfwordRasterWindow));
  }
  // Raster geometry fields for one window; identical fields share one
  // replay template (same RTP bands/live), differing only in bound addresses.
  std::array<int64_t,15> raster_window_fields(size_t k,const LayoutRaster& raster,int64_t first) const {
    const auto live=std::min<int64_t>(128,cout_r[k]-raster.block*128);
    const auto old=raster.preserve?layout_previous[k].value().rs:0;
    std::array<int64_t,15> fields{int64_t(output_plans[k]->block_bytes/256),g.m_total,g.wp,(g.H+2)*g.wp,old,old?live:0,
                                  0,0,0,0,0,0,0,0,live};
    TORCH_CHECK(raster.bands.size()<=2 && (!old || old>=live),"halfword raster predecessor or plane count changed");
    for (size_t i=0;i<raster.bands.size();++i) {
      const auto& b=raster.bands[i];
      const size_t base=6+4*i;
      fields[base]=src[k][0].rs;
      fields[base+1]=b.source_first;
      fields[base+2]=b.destination_first;
      fields[base+3]=b.channels;
    }
    const auto total=fields[0],sample=fields[3];
    auto part=fields;
    part[0]=std::min(total-first,kHalfwordRasterWindow);
    part[1]=std::clamp(g.m_total-first,int64_t(0),part[0]);
    if(!part[1])std::fill(part.begin()+4,part.begin()+14,0);
    return part;
  }
  static std::string raster_geometry_key(const std::array<int64_t,15>& part,int64_t sample,int64_t first) {
    std::string geometry="r";
    for(auto v:part)geometry+=","+std::to_string(v);
    geometry+=","+std::to_string(first%sample);
    return geometry;
  }
  // Bound addresses for one raster in one window (dest, src0, src1, prev;
  // absent ports are nullopt). Same computation as bind_layout; used here
  // to embed replay offsets in the stream args.
  struct RasterPorts {
    std::optional<Target> dest, src0, src1, prev;
  };
  RasterPorts raster_window_ports(size_t k,const LayoutRaster& raster,int64_t first) const {
    RasterPorts ports;
    const auto at=[first](Target t,int64_t rs) {t.off+=uint64_t(first)*uint64_t(rs)*2; return t;};
    ports.dest=at(g.block(out[k],cout[k],raster.block),128);
    if(first>=uint64_t(g.m_total))return ports;
    if (raster.preserve) {
      const auto& previous=layout_previous[k].value();
      ports.prev=at(previous.at.at(size_t(raster.block)),previous.rs);
    }
    for (size_t j=0;j<raster.bands.size();++j) {
      auto band_src=at(src[k][0].at.at(size_t(raster.bands[j].source_block)),src[k][0].rs);
      if (j==0) ports.src0=band_src; else ports.src1=band_src;
    }
    return ports;
  }
  void lower_layout(size_t k) {
    auto& input = layout_inputs[k].value();
    if (auto* materialize = std::get_if<LayoutMaterialize>(&input)) {
      const auto& catalogue=program_stream::catalogue();
      const auto total=int64_t(output_plans[k]->block_bytes/256),sample=(g.H+2)*g.wp;
      // Bound: one halfword-copy stream per 256MiB/256B raster window
      // (kHalfwordRasterWindow, a named hardware bound). One stream per
      // (op, window): every raster of the window replays inside that
      // stream's resident template (same legs, patched addresses;
      // per-raster bands ride an idle-fenced per-raster RTP patch).
      // No per-raster or per-geometry fan-out. A case the replay cannot
      // express raises here (uneven bands, split BOs), never a fallback
      // per-block stream.
      for(int64_t first=0;first<total;first+=kHalfwordRasterWindow) {
        const auto& rasters=materialize->rasters;
        TORCH_CHECK(!rasters.empty(),"halfword raster window has no rasters");
        const auto carrier=raster_window_fields(k,rasters[0],first);
        const auto geometry=raster_geometry_key(carrier,sample,first);
        auto key=geometry;  // submission key omits the compiler prefix
        std::replace(key.begin(),key.end(),',','_');
        auto ports0=raster_window_ports(k,rasters[0],first);
        TORCH_CHECK(ports0.dest,"replayed raster has no destination");
        const auto dest_bo=ports0.dest->bo;
        std::vector<layout_raster_replay::Entry> entries;
        entries.reserve(rasters.size());
        // Union-bound ports: the template legs cover every role any raster
        // of the window needs; the python emitter binds each role at BO
        // base zero and patches absolute offsets per replay.
        std::optional<Target> union_src0,union_src1,union_prev;
        for (size_t ri=0;ri<rasters.size();++ri) {
          const auto part=raster_window_fields(k,rasters[ri],first);
          auto ports=raster_window_ports(k,rasters[ri],first);
          TORCH_CHECK(ports.dest && ports.dest->bo==dest_bo,"replayed rasters need one destination BO");
          for (const auto& entry : {std::pair<const std::optional<Target>*,std::optional<Target>*>(&ports.src0,&union_src0),
                                    {&ports.src1,&union_src1},{&ports.prev,&union_prev}}) {
            if (*entry.first) {
              if (*entry.second) {
                TORCH_CHECK((*entry.first)->bo==(*entry.second)->bo,
                            "replayed rasters need one BO per band role");
              } else {
                *entry.second=**entry.first;
              }
            }
          }
          const auto off=[&](const std::optional<Target>& t){return t?std::to_string(t->off):std::string("-1");};
          entries.push_back({std::to_string(ports.dest->off)+","+off(ports.src0)+","+off(ports.src1)+","+off(ports.prev),part});
        }
        // Uniform bands already live in the carrier. Repeating them in the
        // key could exceed the stream cache's filename limit.
        const auto replay=layout_raster_replay::encode(carrier,entries);
        sk[k].push_back(stream.size());
        stream.push_back({"halfword_copy",catalogue.submission_key("halfword_copy",key+replay.key_suffix),
                          "--halfword-copy "+geometry+" --raster-replay "+replay.argument,{}});
      }
      // Row-initialization lane: one replayed template per
      // identical-descriptor pass group (two or more passes); a single pass
      // stays a single direct stream. No per-block fan-out: every
      // pass-varying port is banked (bind_layout).
      for (auto& pass:materialize->passes)
        pass.descriptor=window_stream::describe(pass.work.recipe,{src[k][0].rs,1},layout_saved_stride(k,pass));
      for (const auto& group : layout_replay_groups(materialize->passes)) {
        auto replay = *materialize->passes[group[0]].descriptor;
        if (group.size() >= 2) replay.block_replay = int64_t(group.size());
        sk[k].push_back(stream.size());
        add_stream(stream, replay);
      }
    } else {
      streams_unary(k);  // a verified resource/queue defusion, or an attached export
    }
  }
  void host_layout(size_t k) {
    if (!std::holds_alternative<LayoutMaterialize>(layout_inputs[k].value())) {
      host_unary(k);
      return;
    }
    size_t i = 0;
    for (const auto& pass:std::get<LayoutMaterialize>(*layout_inputs[k]).passes) {
      auto layout = prologue_key(g);
      layout.add(k, i++);
      PacketBuild packet("fwd_layout", nullptr, layout, kObj);
      packet.encoded(0, 0, [&](uint8_t* p) {
        window_exports::write_packet(reinterpret_cast<uint32_t*>(p), pass.descriptor.value(),
            {g.wp,g.H,g.m_total}, uint32_t(layout_source_channels(k,pass)), {layout_record(k,pass)});
      });
      packet.finish();
      bbuf[k].push_back(packet.bb);
    }

  }
  void bind_layout(size_t k) {
    if (!std::holds_alternative<LayoutMaterialize>(layout_inputs[k].value())) {
      bind_unary(k);
      return;
    }
    const auto& materialize=std::get<LayoutMaterialize>(*layout_inputs[k]);
    if (!materialize.rasters.empty()) {
      const auto total=int64_t(output_plans[k]->block_bytes/256),sample=(g.H+2)*g.wp;
      size_t stream_index=0;
      // Same grouping as lower_layout: one stream per (op, window). The
      // replay emitter binds every role at BO base zero and patches
      // absolute offsets per raster, so the union of roles is bound here
      // (first raster carrying each role) with per-role BO uniformity.
      for(int64_t first=0;first<total;first+=kHalfwordRasterWindow) {
        TORCH_CHECK(stream_index<sk[k].size(),"halfword raster window count changed");
        auto& target=targets[sk[k][stream_index++]];
        const auto& rasters=materialize.rasters;
        auto ports0=raster_window_ports(k,rasters[0],first);
        TORCH_CHECK(ports0.dest,"replayed raster has no destination");
        target[2]={{ports0.dest->bo,0}};
        if(first>=uint64_t(g.m_total))continue;
        std::optional<Target> union_src0,union_src1,union_prev;
        for (size_t ri=0;ri<rasters.size();++ri) {
          auto ports=raster_window_ports(k,rasters[ri],first);
          TORCH_CHECK(ports.dest && ports.dest->bo==ports0.dest->bo,
                        "replayed rasters need one destination BO");
          for (const auto& entry : {std::pair<const std::optional<Target>*,std::optional<Target>*>(&ports.src0,&union_src0),
                                    {&ports.src1,&union_src1},{&ports.prev,&union_prev}}) {
            if (*entry.first) {
              if (*entry.second) {
                TORCH_CHECK((*entry.first)->bo==(*entry.second)->bo,
                            "replayed rasters need one BO per band role");
              } else {
                *entry.second=**entry.first;
              }
            }
          }
        }
        if (union_src0) target[0]={{union_src0->bo,0}};
        if (union_src1) target[3]={{union_src1->bo,0}};
        if (union_prev) target[1]={{union_prev->bo,0}};
      }
      TORCH_CHECK(stream_index==sk[k].size(),"halfword raster window count changed");
      return;
    }
    const auto& passes=materialize.passes;
    const auto groups = layout_replay_groups(passes);
    TORCH_CHECK(groups.size()==sk[k].size(),"channel layout pass group count changed");
    const auto bind_pass = [&](size_t index, Targets& target) {
      const auto& pass = passes[index];
      target[0]={src[k][0].at.at(size_t(layout_source_block(pass)))};
      target[1]={{bbuf[k].at(index)->bo,0}};
      if (const auto* constant=std::get_if<ConstantLayoutTile>(&pass.value)) {
        target[2]={g.block(out[k],cout[k],constant->block,true)};
        return;
      }
      const auto& copy=std::get<row_initialization::CopyPass>(pass.value);
      if (std::holds_alternative<row_initialization::Temporary>(copy.output)) {
        TORCH_CHECK(layout_temporary[k],"channel copy has no declared temporary");
        target[2]={g.block(layout_temporary[k],128,0,true)};
      } else target[2]={g.block(out[k],cout[k],copy.block,true)};
      if (std::holds_alternative<row_initialization::FromTemporary>(copy.previous)) {
        TORCH_CHECK(layout_temporary[k],"channel copy has no completed temporary");
        target[3]={g.block(layout_temporary[k],128,0)};
      } else if (std::holds_alternative<row_initialization::FromWritten>(copy.previous))
        target[3]={layout_previous[k].value().at.at(size_t(copy.block))};
    };
    // One replayed stream per identical-descriptor group: bind the first
    // pass's views, bank every pass's views. No per-pass fan-out.
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const auto& group = groups[gi];
      TORCH_CHECK(!group.empty(), "replayed layout group has no passes");
      auto& target = targets[sk[k][gi]];
      bind_pass(group[0], target);
      if (group.size() < 2) continue;
      std::vector<std::vector<Target>> x_b, b_b, c_b, p_b;
      const bool prev = layout_pass_has_prev_port(passes[group[0]]);
      for (size_t index : group) {
        const auto& pass = passes[index];
        TORCH_CHECK(layout_pass_has_prev_port(pass) == prev,
                    "replayed layout group needs uniform previous ports");
        Targets single;
        bind_pass(index, single);
        x_b.push_back(single.at(0)); b_b.push_back(single.at(1)); c_b.push_back(single.at(2));
        if (prev) p_b.push_back(single.at(3));
      }
      bank_replay_port(target, 0, x_b);
      bank_replay_port(target, 1, b_b);
      bank_replay_port(target, 2, c_b);
      if (prev) bank_replay_port(target, 3, p_b);
    }
  }
  void declare_layout_program_stages(size_t k) {
    if (const auto* materialize = std::get_if<LayoutMaterialize>(&layout_inputs[k].value())) {
      const auto& catalogue=program_stream::catalogue();
      // Bound: one optional halfword-copy stage per materialize; every
      // raster of one window replays inside one stream (see lower_layout).
      // The optional stage consumes every replayed wave.
      if (!materialize->rasters.empty())
        program_stages.emplace_back(catalogue.select("halfword_copy",std::nullopt).needs,true);
      // Bound: one optional stage per materialize pass list; passes replay
      // inside one banked template per identical-descriptor group (see
      // lower_layout). The optional stage consumes every replayed wave with
      // matching needs. At most 128 channels per pass; a partial tail forms
      // its own group.
      if (!materialize->passes.empty())
        program_stages.emplace_back(materialize->passes.front().work.needs, true);
    } else declare_unary_program_stages(k);
  }
  void results_layout(size_t k) {
    const auto bind_whole = [&](const step_graph::Read& written) {
      torch::jit::Stack arguments;
      TORCH_CHECK(node_arguments(node(k),arguments),"whole row destination is no longer live");
      const auto& target=adam_engine::tensor_argument_at(written.argument,arguments,0);
      auto* allocation=is_xdna(target) ? xdna_allocation_of(target.storage().unsafeGetStorageImpl()) : nullptr;
      auto& rows=std::get<PreparedNodeResults::Rows>(node(k).prepared_results->values[0]);
      TORCH_CHECK(allocation && !target.is_neg() && !target.is_conj() && tensor_view_matches(target,written.view) &&
                  prepared_results::whole_reshape_alias(rows.view,prepared_output_view(target),target.storage().nbytes(),allocation->bytes),
                  "whole row destination changed before staging");
      rows.scope=PreparedNodeResults::Whole{written.view,allocation_stamp(*allocation).identity};
    };
    if (std::holds_alternative<row_initialization::Constant>(*S[k].row_init)) {
      auto value = g.rows_tensor(out[k], cout_r[k], 128, true);
      virtual_value_of(value)->rows->zero_channels = true;
      std::vector<at::Tensor> results;
      results.push_back(std::move(value));
      stage_node_results(node(k), std::move(results));
      const auto& constant=std::get<row_initialization::Constant>(*S[k].row_init);
      bind_whole(constant.target);
      return;
    }
    const auto& init = std::get<row_initialization::Copy>(*S[k].row_init).write;
    auto placed = g.rows_tensor(out[k], cout_r[k], Grid::bw(cout[k]), true);
    virtual_value_of(placed)->rows->zero_channels = true;
    if (const auto* target=init.whole_target()) {
      stage_node_results(node(k),{std::move(placed)});
      bind_whole(*target);
      return;
    }
    const auto& version=layout_versions.at(k);
    if (const auto* cell=std::get_if<std::shared_ptr<RowWriteVersion>>(&version)) {
      stage_channel_copy(node(k),S[k].node,std::move(placed),init,std::shared_ptr<const RowWriteVersion>{*cell});
    } else if (const auto* ready=std::get_if<BoundaryWriteVersion>(&version)) {
      stage_channel_copy(node(k),S[k].node,std::move(placed),init,*ready);
    } else {
      const auto* published=std::get_if<PublishedWriteVersion>(&version);
      TORCH_CHECK(published,"copy output predecessor has not been bound");
      stage_channel_copy(node(k),S[k].node,std::move(placed),init,*published);
    }
  }

  bool prepare_unary_inputs(size_t k) {
    if (S[k].raster_unary) {
      const auto* read = provenance->read(S[k].node,0);
      const auto* tensor = tensor_arg(node(k),0);
      if (!unary_layouts[k] || producer_fell_back(*read) || !tensor || tensor->is_neg() || tensor->is_conj() ||
          !tensor_view_matches(*tensor,read->view)) return skip_stage(k,"unary needs a declared resident raster");
      auto source = saved_raster(saved_sources,unary_references[k]);
      const auto layout = source ? describe_row_storage(source->rows) : std::nullopt;
      if (!layout || !row_copy::same(*layout,*unary_layouts[k]) ||
          !row_declarations::same_view(source->view,read->view) || !published_rows_current(*tensor,*source))
        return skip_stage(k,"unary raster is not the selected version");
      unary_inputs[k] = std::move(source);
      return true;
    }
    const size_t c = size_t(S[k].src);
    // Statistics and cat parts have no export tile (window_exports::tile_shape).
    if (stats[c] || !parts[c].empty()) return skip("a unary export of a conv with statistics or cat inputs");
    return true;
  }
  void results_unary(size_t k) {
    if (S[k].raster_unary)
      TORCH_CHECK(published_rows_current(*tensor_arg(node(k),0),*unary_inputs[k]),"unary raster changed during submission");
    const bool reduced = node(k).op.schema().name() == "aten::sum";
    auto rows = g.rows_tensor(out[k], cout_r[k], cout[k], reduced);
    // The export renderer writes zero to every lane outside its channel range
    // (unary_export_kernel.cc zero_invalid), fused or detached. So a narrow
    // value in a detached 128-wide stream is readable as zero-channel rows,
    // not a host crossing (lab04 BCE: sigmoid/log-sigmoid of the mask logit).
    // The compact sigmoid writes only the live four-lane envelope.
    // Its halo and unused lanes are not published as initialized padding.
    virtual_value_of(rows)->rows->zero_channels = !compact_tconv_sigmoid(k);
    virtual_value_of(rows)->rows->initialized_c3_word = compact_tconv_sigmoid(k);
    if (node(k).out_meta.at(0).alias_arg >= 0) {
      publish_out_rows(node(k), std::move(rows));
      return;
    }
    std::vector<at::Tensor> results;
    results.push_back(std::move(rows));
    if (S[k].unary_outputs == unary_parameters::Outputs::ValueAndBuffer)
    {
      auto buffer = g.rows_tensor(unary_buffer[k], cout_r[k], cout[k]);
      virtual_value_of(buffer)->rows->zero_channels = true;
      results.push_back(std::move(buffer));
    }
    finish_node(node(k), std::move(results));
  }
  bool prepare_conv_inputs(size_t k) {
    if (S[k].pixel_matrix && !S[k].pixel_matrix->transpose()) {
      // This retained matrix recipe reads a whole folded row, including
      // strides outside ordinary convolution's compatibility admission.
      Src input;
      const auto& declared=source_plans[k][0];
      if (declared && std::holds_alternative<forward_row_values::Value>(*declared))
        input=row_source(std::get<forward_row_values::Value>(*declared));
      else {
        auto ready=pixel_source(*tensor_arg(node(k),0),g,cin_r[k]);
        if (!ready) return skip_stage(k,"pixel Linear has no finished folded source");
        input=Src{std::move(ready->at),ready->rs,{},false,false,ready->zero_channels};
        if (ready->seg) return skip_stage(k,"pixel Linear source needs materialization");
      }
      if (input.seg || input.coef || input.at.size()!=1 || input.rs<cin_r[k])
        return skip_stage(k,"pixel Linear needs one raw folded row plane");
      src[k][0]=std::move(input);
      return true;
    }
    if (S[k].pixel_matrix || shifted_input(k)) return prepare_inputs(k);
    // The shifted-stem gather owns its original input transforms. Only
    // ordinary convolution readers expand a cat/nearest source again.
    if (S[k].src < 0) {
      if (!cat_parts(k)) return skip("a cat / upsample input the parts cannot read");
      if (!parts[k].empty()) return true;
    }
    return prepare_inputs(k);
  }
  // x op c: source 0's prologue, one rounding like torch's single op. An
  // affine (scale bf16, shift fp32) for mul / add / sub / rsub / square /
  // copy / neg, nullopt where that is no exact affine (a non-bf16 factor); a
  // division the divide mode's reciprocal pieces (exact_division.h), nullopt
  // for a divisor without them.
  std::optional<ConstantPrologue> constant_prologue(size_t k) {
    const auto& n = node(k);
    const std::string& op = S[k].scalar;
    const int64_t channels = add_operand(k).size(1);
    if (op == "square" || op == "copy" || op == "neg") {
      // No constant operand: x (times x for a square), or -x, both exact.
      return AffinePrologue{std::vector<uint16_t>(size_t(channels), c10::BFloat16(op == "neg" ? -1.f : 1.f).x),
                            std::vector<float>(size_t(channels), -0.f)};
    }
    const auto& value = n.inputs[size_t(1 - S[k].scalar_tensor)];
    std::vector<double> c(static_cast<size_t>(channels), 0.0);
    if (value.isScalar()) {
      std::fill(c.begin(), c.end(), value.toScalar().toDouble());
    } else {
      const auto& t = value.toTensor();
      if (t.device().type() == kXdnaType) ensure_host_current(t);
      const auto& cpu = t.device().type() == kXdnaType ? cpu_alias(t) : t;
      // A uniform constant (the plan proved one repeated value): its first
      // element, not a copy of every element.
      // TODO: the host node that fills it still writes every element
      // (revisit when the fill shows in a step profile).
      const auto host = (S[k].uniform_constant && cpu.numel() > 0 ? cpu.as_strided({1}, {1}, cpu.storage_offset()) : cpu)
                            .to(at::kDouble).contiguous().reshape({-1});
      if (host.numel() != 1 && host.numel() != channels) return std::nullopt;
      for (int64_t j = 0; j < channels; ++j) c[size_t(j)] = host[host.numel() == 1 ? 0 : j].item<double>();
    }
    if (op == "div") {
      // torch divides in float: the divisor as float, x / c rounded to fp32,
      // then to bf16.
      DividePrologue divide;
      for (const double v : c) {
        const auto pieces = cached_reciprocal(float(v));
        if (!pieces) return std::nullopt;
        divide.pieces.push_back(*pieces);
      }
      return divide;
    }
    std::vector<uint16_t> scale(static_cast<size_t>(channels), 0);
    // -0 is the exact additive identity: x * c + 0 would turn torch's -0
    // (-x of +0, x * 0 of a negative x) into +0.
    std::vector<float> shift(static_cast<size_t>(channels), -0.f);
    for (size_t j = 0; j < c.size(); ++j) {
      // torch computes in float: the constant as float, then one rounding.
      double factor = 1.0;
      if (op == "mul") factor = c[j];
      else if (op == "rsub") factor = -1.0;
      const float f = float(factor);
      const c10::BFloat16 b(f);
      // x * f is torch's x * c only if f is c exactly.
      if (float(b) != f || double(f) != factor) return std::nullopt;
      scale[j] = b.x;
      if (op == "add" || op == "rsub") shift[j] = float(c[j]);
      else if (op == "sub") shift[j] = -float(c[j]);
    }
    return AffinePrologue{std::move(scale), std::move(shift)};
  }
  // exact_division::reciprocal per divisor, cached: a divisor usually repeats
  // every step, and each search checks all bf16 x per candidate. Cleared at
  // its bound, so a divisor recomputed every step cannot grow it.
  static std::optional<std::array<uint16_t, 3>> cached_reciprocal(float c) {
    static std::mutex mutex;
    static std::unordered_map<uint32_t, std::optional<std::array<uint16_t, 3>>> cache;
    const uint32_t bits = exact_division::float_bits(c);
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (const auto it = cache.find(bits); it != cache.end()) return it->second;
    }
    auto pieces = exact_division::reciprocal(c);
    std::lock_guard<std::mutex> lock(mutex);
    if (cache.size() >= 4096) cache.clear();
    cache.emplace(bits, pieces);
    return pieces;
  }
  // Ones rows for source 1 of a sum (x * 1 is exact for every value): one
  // block of c channels' block width, every block of the stream reading it.
  Src ones_source(int64_t c) {
    const int64_t blocks = Grid::blocks(c);
    auto shape = std::vector<int64_t>{g.B, blocks > 1 ? Grid::bw(c) : c, g.H, g.W};
    static std::mutex mutex;
    static auto* ones = new std::map<std::vector<int64_t>, at::Tensor>();  // process lifetime, per shape
    at::Tensor one;
    {
      std::lock_guard<std::mutex> guard(mutex);
      auto& cached = (*ones)[shape];
      if (!cached.defined()) {
        // An XDNA allocation (host.rows packs those), filled through its
        // host view: no op is recorded inside the executor.
        std::vector<c10::SymInt> sizes;
        for (const int64_t d : shape) sizes.emplace_back(d);
        cached = empty_memory_format(sizes, at::ScalarType::BFloat16, at::Layout::Strided, c10::Device(kXdnaType, 0),
                                     false, at::MemoryFormat::Contiguous);
        cpu_alias(cached).fill_(1.0);
      }
      one = cached;
    }
    Src s;
    s.at.assign(size_t(blocks), ones_host_rows(one, g));
    s.rs = Grid::pad(one.size(1));
    return s;
  }
  // The ones tensor's host rows, packed once per shape and row geometry and
  // kept for the process: a constant needs no pack per submission (lab04 packed
  // it for every act copy and x op c stage).  Taken outside the replay arena,
  // as ones_rows: no flush owns it, and the NPU only reads it.
  Target ones_host_rows(const at::Tensor& one, const Grid& g) const {
    const int64_t groups = R::ceil_div(g.read_rows, R::kGroupOutRows), rs = Grid::pad(one.size(1));
    static std::mutex mutex;
    static auto* packs = new std::map<std::array<int64_t, 7>, std::shared_ptr<Conv3x3wPacked>>();  // process lifetime
    const std::array<int64_t, 7> key{one.size(0), one.size(1), one.size(2), one.size(3), g.wp, g.m_total, groups};
    std::lock_guard<std::mutex> lock(mutex);
    auto& buf = (*packs)[key];
    if (!buf) {
      TORCH_CHECK(g.wp == one.size(3) + 2, "XDNA chain: ones rows need an untiled grid");
      const size_t bytes = static_cast<size_t>(groups * 2048 + conv_win_span(g.wp)) * size_t(rs) * 2;
      auto fresh = acquire_packed_fresh(bytes);
      std::memset(fresh->ptr, 0, fresh->bytes);
      xdna_nchw_to_rows_bf16(static_cast<const uint16_t*>(cpu_alias_unchecked(one).const_data_ptr()),
                             static_cast<uint16_t*>(fresh->ptr), int(one.size(0)), int(one.size(1)),
                             int(one.size(2)), int(one.size(3)), int(rs));
      TORCH_CHECK(shim_bo_sync_to_device(fresh->bo) == 0, "failed to sync chain ones rows: ", shim_last_error());
      fresh->host_dirty = false;
      buf = std::move(fresh);
    }
    return {buf->bo, 0};
  }
  bool prepare_sum_inputs(size_t k) {
    if (!S[k].scalar.empty()) {
      // x op c: source 0 is x, source 1 ones (x * 1 is exact for every value).
      auto x = source(k, 0);
      if (!x) return skip("an outside input the stages cannot read");
      if (S[k].scalar == "act") {
        // An activation copy (a demanded completed value): source 0's own
        // prologue applies it, a BatchNorm's through its coefficient target
        // (declare_coefficient_relations gives it this node's slope).
        if (x->raw || (x->seg && !x->coef)) return skip("an activation copy of a pending transform");
        if (!x->coef) x->seg = act_segment(act_slope(k));
      } else {
        constant_prologues[k] = constant_prologue(k);
        if (!constant_prologues[k])
          return skip(S[k].scalar == "div" ? "a divisor without an exact fp32 reciprocal"
                                           : "an operation with a constant that is no exact affine");
        if (x->seg || x->coef || x->raw) return skip("an operation with a constant on a pending transform");
      }
      src[k][0] = std::move(*x);
      const auto& t = add_operand(k);
      // The stream reads block b of each source (bind_sum_inputs): wider
      // than one block, every block reads the same 128-channel ones rows.
      src[k][1] = ones_source(t.size(1));
      // A square multiplies x by itself: its prologue on source 0 is an
      // identity, so source 1 reads the same rows.
      if (S[k].scalar == "square") src[k][1] = src[k][0];
      return true;
    }
    if (!prepare_inputs(k)) return false;
    if (cin_r[k]<=64 && cin[k]==128) {
      for (const auto& operand : src[k])
        if (!slice_sum_handoff::input(operand.rs,operand.at.size(),operand.zero_channels,
                                     bool(operand.seg) || bool(operand.coef) || operand.raw))
          return skip_stage(k,"a widened dY slice sum without two completed zero-channel raster planes");
    }
    // a - b negates source 1's prologue: only an identity one can take it.
    if (S[k].subtract && (src[k][1].seg || src[k][1].coef || src[k][1].raw))
      return skip("a subtraction whose subtrahend has a pending transform");
    // A sum stream reads block b of each source with the block's row stride.
    if (Grid::blocks(cin[k]) > 1)
      for (const auto& sr : src[k])
        if (sr.rs != 128) return skip("an add of wide host rows");  // TODO: a sum source of rs-channel rows
    return true;
  }

  bool sources() {
    phase.emplace("npu_chain.fwd_inputs");
    for (size_t k = 0; k < n_st; ++k) {
      if (lazy_debug()) std::fprintf(stderr, "lazy sources of #%lu %s\n", (unsigned long)node(k).seq, node(k).op.schema().name().c_str());  // census: names the reader of the host rows that follow
      if (!(this->*S[k].handler->prepare_inputs)(k)) return false;
    }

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
    // The declared producer owns shared split rows (two stride-2 convs of
    // one input share them: resnet's downsample), split_src its input.
    // A stride-2 max pool reads the split's rows too (one split per input);
    // a stride-1 one its input's rows (mx_src).
    for (size_t k = 0; k < n_st; ++k) {
      if (!(pool[k] && mx[k] && psh[k].s == 1)) continue;
      auto o = outside_source(*tensor_arg(node(k), 0), g, cin[k], host, keep);
      // One row block per 128 channels; its max streams read chunk by chunk.
      if (!o || o->at.size() != size_t(Grid::blocks(cin[k])) || o->rs != Grid::bw(cin[k]))
        return skip("a pool input the max mode cannot read");
      mx_src[k] = std::move(o);
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!std::holds_alternative<SplitRows>(auxiliary[k])) continue;
      const auto& x = *tensor_arg(node(k), 0);
      const size_t producer = split_rows(k)->producer;
      TORCH_CHECK(producer <= k && tensor_arg(node(producer), 0)->is_same(x), "split source identity changed after metadata");
      if (producer != k) {
        TORCH_CHECK(split_src[producer], "declared split source is not prepared");
        src[k][0].seg = split_src[producer]->seg;
        continue;
      }
      // The split reads from conv output row 0 (padded pixel wp + 1).
      auto o = outside_source(x, gfull, cin[k], host, keep, gfull.m_total + gfull.wp + 1);
      if (!o || o->at.size() != size_t(Grid::blocks(cin[k])) || o->rs != Grid::bw(cin[k])) {
        return skip("a stride-2 input the split cannot read");
      }
      src[k][0].seg = o->seg;
      split_src[k] = std::move(o);
    }
    return true;
  }

  void schedule_stream(const StreamList::value_type& entry, size_t runs = 1) {
    program_stages.insert(program_stages.end(), runs, program_stream::catalogue().select(entry).needs);
  }
  void schedule_split(size_t k) {
    const auto* declared = split_rows(k);
    // One split stage per op; the block walk lives in the banked template.
    if (declared && declared->producer == k)
      program_stages.insert(program_stages.end(), size_t(1), declared->split.needs);
  }
  // Materialization can remove a declared resize, and a boundary value can add
  // one. Its kernel stays declared while only its run count waits for the format.
  void schedule_composite_merges(size_t k) {
    bool possible;
    if (S[k].parts && declared_parts[k]) {
      possible = false;
      for (const auto& part : *declared_parts[k]) possible = possible || part.up != 1;
    } else {
      const auto& source = source_plans[k][0];
      possible = S[k].parts || !source || !std::holds_alternative<forward_row_values::Value>(*source);
    }
    if (!possible) return;
    program_stream::WindowSelectors fields{};
    fields[program_stream::selector_index("merge")] = 1;
    program_stages.emplace_back(program_stream::catalogue().select_features("conv3x3w", program_stream::window_features(fields)).needs, true);
  }
  void declare_conv_program_stages(size_t k) {
    if (tc[k]) {
      const auto& plan = tap_recipes.at(k).value();
      // Four phase passes and one merge per op (replayed or direct);
      // phases are a constant four, the block walk lives in the banked
      // templates, not in the stage list.
      program_stages.insert(program_stages.end(), 4, plan.needs);
      schedule_stream(geometry_streams.at(k).at(0));
    } else if (s2[k]) {
      schedule_split(k);
      // One geometry stage per op; the block walk lives in the banked template.
      schedule_stream(geometry_streams.at(k).at(0), 1);
    } else {
      schedule_composite_merges(k);
      schedule_input_copy(k);
      // One stage per op; the block walk lives in the banked template.
      program_stages.insert(program_stages.end(), size_t(1), normal_recipes.at(k).value().needs);
    }
  }
  void declare_coef_program_stages(size_t k) {
    // One stage per coefficient plan (replayed over its writes); the write
    // walk lives in the banked template. No per-write fan-out.
    const auto& catalogue = program_stream::catalogue();
    for (const auto& plan : coefficient_plans.at(k)) {
      StreamList entry;
      add_stream(entry, plan.descriptor);
      program_stages.emplace_back(catalogue.select(entry.at(0)).needs, true);
    }
  }
  void declare_sum_program_stages(size_t k) {
    // One stage per op (replayed or single); the block walk lives in the
    // banked template, not in the stage list.
    program_stages.insert(program_stages.end(), size_t(1), normal_recipes.at(k).value().needs);
  }
  void declare_max_program_stages(size_t k) {
    if (!mx[k]) return;
    schedule_split(k);
    // One stage per op; the chunk walk lives in the banked template.
    schedule_stream(geometry_streams.at(k).at(0), 1);
  }
  // Prerequisites are separate submissions that run before the main stream.
  step_schedule::Kernels declared_kernels() const override {
    auto kernels=parameter_field_kernels();
    for (const auto& runs : prerequisite_runs)
      for (const auto& run : runs) kernels.emplace_back(program_stream::catalogue().select(run).needs);
    kernels.insert(kernels.end(), program_stages.begin(), program_stages.end());
    return kernels;
  }
  bool bias_parameter_supported(size_t k) const {
    const auto* value=bias[k];
    return value && is_xdna(*value) && value->scalar_type()==at::kBFloat16 && value->dim()==1 &&
        value->is_contiguous() && value->storage_offset()==0 && !value->is_neg() && !value->is_conj() &&
        value->numel()>0 && value->numel()<=(int64_t(1)<<16);
  }
  void declare_bias_layout(size_t k) {
    if(!bias_parameter_supported(k)) return;
    const auto* read=provenance->read(S[k].node,2);
    TORCH_CHECK(read,"convolution bias has no declared read");
    // Only inspect ready boundary metadata. An earlier graph writer may
    // publish a device value later, so its conversion stays an optional run.
    if(!read->producer && !adam_engine::flat_parameter_input(*bias[k])) return;
    parameter_pack::Bias recipe{bias[k]->numel(),tc[k]?4:1};
    if(s2[k] && !k1[k] && !tc[k]) {
      const auto& taps=(k4[k]?kStride2Taps4:kStride2Taps)[0];
      const auto centre=std::find(taps.begin(),taps.end(),std::pair<int,int>{1,1});
      TORCH_CHECK(centre!=taps.end(),"stride-two bias has no centre object");
      recipe.objects=int64_t(taps.size());
      recipe.slot=int64_t(centre-taps.begin());
    }
    recipe.validate();
    bias_layouts[k]=program_stream::Required<parameter_pack::Bias>{recipe,
        program_stream::catalogue().select_handler("parameter_pack","bias").needs};
  }
  bool prepare_bias_inputs() {
    for(size_t k=0;k<n_st;++k) {
      if(!bias_parameter_supported(k)) continue;
      auto source=adam_engine::flat_parameter_input(*bias[k]);
      if(!source) continue;  // original host-input/opaque compatibility path
      if(!bias_layouts[k]) return skip_stage(k,"bias format changed after its declaration");
      const auto& recipe=bias_layouts[k]->recipe;
      TORCH_CHECK(source->values==recipe.values,"bias source size changed");
      BiasBuffers data;
      data.source=std::move(source);
      data.output=acquire_npu_out(size_t(recipe.blocks())*recipe.objects*kObj);
      data.destinations.resize(size_t(recipe.blocks()),std::vector<Target>(size_t(recipe.targets),Target{nullptr,0}));
      bias_inputs[k]=std::move(data);
    }
    return true;
  }
  void lower_bias(size_t k) {
    if(!bias_inputs[k]) return;
    auto& data=*bias_inputs[k];
    const auto& recipe=bias_layouts[k]->recipe;
    const auto count=std::min<int64_t>(16,recipe.tiles());
    // One native stream; queue-limited P waves and the 16-BD scatter
    // bank are modeled by the bias table emitter, not by host tile loops.
    data.streams.push_back(stream.size());
    stream.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",recipe.key(0,count)+"_all"),
                      recipe.args(0,count)+" --bias-all 1",{}});
  }
  bool device_bias_destination(size_t k,int64_t block,const std::shared_ptr<Conv3x3wPacked>& buffer,
                               size_t offset,int64_t destination=0) {
    if(!bias_inputs[k]) return false;
    const auto& recipe=bias_layouts[k]->recipe;
    TORCH_CHECK(buffer && offset<=buffer->bytes && size_t(recipe.objects)*kObj<=buffer->bytes-offset,
                "bias objects exceed their consumer buffer");
    auto& target=bias_inputs[k]->destinations.at(size_t(block)).at(size_t(destination));
    TORCH_CHECK(!target.bo,"duplicate bias destination");
    target={buffer->bo,uint64_t(offset)};
    return true;
  }
  void bind_bias_streams(size_t k) {
    if(!bias_inputs[k]) return;
    const auto& data=*bias_inputs[k];
    const auto& recipe=bias_layouts[k]->recipe;
    auto* allocation=xdna_allocation_of(bias[k]->storage().unsafeGetStorageImpl());
    TORCH_CHECK(bias_parameter_supported(k) && bias[k]->numel()==recipe.values && allocation &&
                allocation_matches(data.source->stamp,*allocation),"bias value changed before binding");
    TORCH_CHECK(data.streams.size()==1,"incomplete bias stream list");
    const uint64_t base=uint64_t(data.source->first)*adam_layout::kInObj*2;
    const auto last=parameter_pack::parameter_word(recipe.blocks()*128-1);
    TORCH_CHECK(base<=data.source->state->bytes && 2*(last+1)<=data.source->state->bytes-base,
                "bias source exceeds its owner");
    auto& bound=targets.at(data.streams.front());
    bound[0]={{data.source->state->bo,base}};
    bound[2]={{data.output->bo,0}}; // region zero: complete consumer objects
    // Relocation offsets are 64-bit. Each destination occupies a virtual
    // 256 MiB region under the same argument, not another XRT argument.
    for(const auto& block:data.destinations)for(const auto& destination:block) {
      TORCH_CHECK(destination.bo,"unbound bias consumer");
      bound[2].push_back(destination);
    }
  }
  // Phase and pool prerequisites keep their own retained run lists.
  void declare_forward_schedule() {
    program_stages.clear();
    for (size_t k = 0; k < n_st; ++k) {
      for (const auto& input : input_projections[k]) {
        // Bound: one optional stage per projection; tiles replay inside one
        // template each (see lower_projection). The optional stage consumes
        // every replayed wave with matching needs.
        if (!input || input->tiles.empty()) continue;
        program_stages.emplace_back(input->tiles.front().work.needs, true);
      }
      for (const auto& input : field_rows_sources[k])
        if (input) program_stages.emplace_back(input->declaration.needs,true);
      for (const auto& input : raw_rows_sources[k])
        if (input) program_stages.emplace_back(input->declaration.needs,true);
      bias_layouts[k].reset();
      declare_bias_layout(k);
      if(bias_layouts[k]) program_stages.emplace_back(bias_layouts[k]->needs,true);
      const auto declare = S[k].handler->declare_program_stages;
      TORCH_CHECK(declare, "forward handler has no declared kernel schedule");
      (this->*declare)(k);
    }
    // The saved-statistic narrow tail (lower_coefficient_saves): three
    // stages per widened output.
    const auto& catalogue = program_stream::catalogue();
    for (size_t k = 0; k < n_st; ++k)
      for (size_t i = 0; i < coefficient_saves[k].size(); ++i) {
        program_stages.emplace_back(catalogue.select("copy", std::nullopt).needs);
        program_stages.emplace_back(catalogue.select("float_loss", std::nullopt).needs);
        program_stages.emplace_back(catalogue.select("copy", std::nullopt).needs);
      }
  }

  void lower_conv(size_t k) {
    if (tc[k]) streams_tconv(k);
    else if (s2[k]) streams_s2(k);
    else if (!parts[k].empty()) streams_cat_conv(k);
    else streams_conv(k);
  }
  void lower_coef(size_t k) { if (!coef[k].empty()) streams_coef(k); }
  void lower_max(size_t k) { if (mx[k]) streams_max(k); }
  void host_window(size_t k) { if (tc[k]) host_tconv(k); else host_conv(k); }
  void host_coefficients(size_t k) {
    if (!coef[k].empty()) host_coef(k);
    for (auto& narrow : coefficient_saves[k]) {
      auto& result = coefficient_results[k][narrow.output - 1];
      if (!result.defined()) {
        result = xdna_empty_like_shape({c10::SymInt(cin_r[k])}, at::kBFloat16);
        prepare_npu_output(result);
      }
      narrow.input = acquire_npu_out(fp32_fold::frame);
      narrow.frame = acquire_npu_out(fp32_fold::frame);
      std::memset(narrow.input->ptr, 0, fp32_fold::frame);
      auto* header = static_cast<uint32_t*>(narrow.input->ptr);
      header[0] = 1;  // FP32 to BF16, one RNE store
      header[1] = uint32_t(narrow.plan.count);
      sync(narrow.input);
    }
  }
  void no_stage_work(size_t) {}

  void streams() {
    for (size_t k = 0; k < n_st; ++k) {
      for (auto& input : input_projections[k]) {
        if (!input) continue;
        lower_projection(*input,stream);
      }
      for (auto& input:field_rows_sources[k]) if (input) input->lower(stream);
      for (auto& input:raw_rows_sources[k]) if (input) input->lower(stream);
      lower_bias(k);
      (this->*S[k].handler->lower)(k);
    }
    lower_coefficient_saves();
  }

  void lower() { streams(); }

  void prerequisite_streams() {
    // Unique compiler words and actual executions are different: aliases
    // share phase output, while each pool still writes its own result.
    for (auto& runs : prerequisite_runs) runs.clear();
    for (size_t k = 0; k < n_st; ++k) {
      if (!s2[k] || std::holds_alternative<SplitRows>(auxiliary[k])) continue;
      // One phase run into rows of 4 cin channels (--out-rs, block b at
      // channel b * 128 of each phase), replayed per input block.
      const auto& x = *tensor_arg(node(k), 0);
      WindowStream s;
      s.groups = x.size(0);
      s.wp = x.size(3) + 2;
      s.chunks = Grid::bw(cin[k]) / 64;
      s.in_cin = Grid::bw(cin[k]);
      s.out_rs = Grid::blocks(cin[k]) > 1 ? 4 * cin[k] : 0;
      s.phase = x.size(2);
      const auto key = s.key();
      for (size_t q = 0; q < pstream.size() && pidx[k] < 0; ++q)
        if (pstream[q].key == key) pidx[k] = int(q);
      if (pidx[k] < 0) {
        pidx[k] = int(pstream.size());
        // One template replayed per input block (two or more); a single
        // block stays a single direct stream. No per-block fan-out: every
        // block-varying port is banked (run_prerequisites).
        if (Grid::blocks(cin[k]) >= 2) s.block_replay = Grid::blocks(cin[k]);
        add_stream(pstream, s);
      }
      const auto& phase = std::get<PhaseRows>(auxiliary.at(k));
      if (phase.producer == k) prerequisite_runs[k].assign(size_t(1), pstream.at(size_t(pidx[k])));
    }
    // Pool runs (conv3x3w --pool): input rows of bw channels, one block.
    for (size_t k = 0; k < n_st; ++k) {
      if (!pool[k] || mx[k]) continue;
      const auto& x = *tensor_arg(node(k), 0);
      WindowStream s;
      s.groups = x.size(0);
      s.wp = x.size(3) + 2;
      s.chunks = Grid::bw(cin[k]) / 64;
      s.in_cin = Grid::bw(cin[k]);
      s.pool = x.size(2);
      s.pool_compact = pool_suffix_groups(k);
      TORCH_CHECK(!s.pool_compact || (s.groups == g.B && s.pool == 2*g.H && s.wp == 2*g.W+2),
                  "compact pool prerequisite disagrees with declared output geometry");
      const auto key = s.key();
      for (size_t q = 0; q < pstream.size() && pidx[k] < 0; ++q)
        if (pstream[q].key == key) pidx[k] = int(q);
      if (pidx[k] < 0) {
        pidx[k] = int(pstream.size());
        add_stream(pstream, s);
      }
      prerequisite_runs[k] = {pstream.at(size_t(pidx[k]))};
    }
  }

  bool load_programs() {
    size_t prerequisites = 0;
    for (const auto& runs : prerequisite_runs) prerequisites += runs.size();
    if (load_selected_stream(prerequisites)) {
      // Runs of one stage share their kernel, so its first image serves them all.
      size_t declared = 0;
      for (size_t k = 0; k < n_st; ++k) {
        if (prerequisite_runs[k].empty()) continue;
        stage_prerequisite[k] = selected_chain_program(*selected_kernels.at(parameter_field_requests.size()+declared), prerequisite_runs[k]);
        declared += prerequisite_runs[k].size();
      }
      return true;
    }
    return skip("no lowered streams");
  }

  bool run_prerequisites() {
    scratch = acquire_npu_out(kScratchBytes);

    // The phase runs: input rows (with their prologue: the producer's
    // BatchNorm / activation) -> rows of 4 cin channels on this grid, all
    // positions written (pads 0), zeros after them.
    // Keyed by the input tensor: two stride-2 convs of one input (resnet's
    // downsample block) share its phase rows.
    for (size_t k = 0; k < n_st; ++k) {
      if (const auto* split = split_rows(k)) {  // from padded half-grid row 0
        const size_t j = split->producer;
        phased[k] = j == k ? acquire_npu_out(std::get<SplitRows>(auxiliary[k]).bytes) : phased[j];
        continue;
      }
      if (!s2[k]) continue;
      const auto& x = *tensor_arg(node(k), 0);
      const auto& plan = std::get<PhaseRows>(auxiliary[k]);
      TORCH_CHECK(plan.producer <= k && tensor_arg(node(plan.producer), 0)->is_same(x), "phase source identity changed after metadata");
      if (plan.producer != k) {
        TORCH_CHECK(phased[plan.producer], "declared phase source is not prepared");
        phased[k] = phased[plan.producer];
        continue;
      }
      const auto& gin = plan.source;
      auto o = outside_source(x, gin, cin[k], host, keep, plan.read_rows);
      if (!o || o->at.size() != size_t(Grid::blocks(cin[k]))) return skip("a stride-2 input the phase run cannot read");
      const size_t written = plan.written, bytes = plan.bytes;
      // The last step's rows (a pending dW holds its own reference): released
      // before the acquire, so a replayed flush gets the same buffer back.
      if (S[k].phase_rows) {
        attach_phase_rows(x, nullptr);
        phase_input[k] = x;
      }
      auto po = acquire_npu_out(bytes);
      if (bytes > written) {
        std::memset(static_cast<uint8_t*>(po->ptr) + written, 0, bytes - written);
        TORCH_CHECK(shim_bo_sync_to_device(po->sub(written, bytes - written)) == 0, "failed to sync phase rows: ",
                    shim_last_error());
      }
      // Per block b: its chunks' prologue objects (the segment's channels from
      // b * bw), C at channel b * bw of each phase; one replayed run binds
      // block 0 and banks every block's views. No per-block fan-out.
      const int64_t bw = Grid::bw(cin[k]), nb = Grid::blocks(cin[k]);
      auto pb = prologue_packet("fwd_phase", gin, o->seg ? &*o->seg : nullptr, cin_r[k], cin[k]);
      const auto& runs = prerequisite_runs.at(k);
      TORCH_CHECK(runs.size() == 1, "phase runs differ from declared metadata");
      std::vector<Targets> pt(size_t(1));
      pt[0][0] = {o->at[0]};
      pt[0][1] = {{pb->bo, 0}};
      pt[0][2] = {{po->bo, 0}};
      if (nb >= 2) {
        std::vector<std::vector<Target>> x_b, b_b, c_b;
        for (int64_t b = 0; b < nb; ++b) {
          x_b.push_back({o->at[size_t(b)]});
          b_b.push_back({Target{pb->bo, static_cast<uint64_t>(b * (bw / 64)) * kObj}});
          c_b.push_back({Target{po->bo, static_cast<uint64_t>(b * bw * 2)}});
        }
        bank_replay_port(pt[0], 0, x_b);
        bank_replay_port(pt[0], 1, b_b);
        bank_replay_port(pt[0], 2, c_b);
      }
      submit(*stage_prerequisite[k], runs, pt, po->bo, "npu_chain.phase");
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
      const auto read_rows = pool_suffix_groups(k) ? gin.m_total : pool_plan(gin.B, gin.H, gin.wp).read_rows;
      auto o = outside_source(x, gin, cin[k], host, keep, read_rows);
      if (!o || o->at.size() != 1 || o->rs != Grid::bw(cin[k])) return skip("a pool input the pool run cannot read");
      auto pb = prologue_packet("fwd_pool", gin, o->seg ? &*o->seg : nullptr, cin_r[k], cin[k]);
      std::vector<Targets> pt(1);
      pt[0][0] = {o->at[0]};
      pt[0][1] = {{pb->bo, 0}};
      pt[0][2] = {{out[k]->bo, 0}};
      const auto& runs = prerequisite_runs.at(k);
      TORCH_CHECK(runs.size() == 1, "pool runs differ from declared metadata");
      submit(*stage_prerequisite[k], runs, pt, out[k]->bo, "npu_chain.pool");
      keep.push_back(pb);
    }
    return true;
  }

  bool host_objects() {
    phase.emplace("npu_chain.fwd_weights");
    for (size_t k = 0; k < n_st; ++k) {
      for (auto& input : input_projections[k]) {
        if (!input) continue;
        prepare_projection_packet(*input,g);
      }
      (this->*S[k].handler->host)(k);
    }
    return true;
  }

  void bind_conv_inputs(size_t k) {
    // A single block binds directly; a replayed stream binds block 0 and
    // banks every block's views (ports 0, 1, 2 and 4 for statistics).
    // The template addresses every replayed wave through these regions, so
    // each wave moves identical bytes to identical addresses as the
    // per-block stream it replaces. Port 0 is identical for every block
    // (plain, strided and merged convolutions read the same input rows).
    const auto blocks = Grid::blocks(cout[k]);
    const bool replay = blocks >= 2;
    TORCH_CHECK(!replay || sk[k].size() == 1, "a replayed convolution keeps one stream");
    TORCH_CHECK(!replay || bbuf[k].size() == size_t(blocks),
                "replayed convolution coefficients do not match the block walk");
    TORCH_CHECK(!replay || !stats[k] || stat[k].size() == size_t(blocks),
                "replayed convolution statistics do not match the block walk");
    for (size_t ob = 0; ob < sk[k].size(); ++ob) {
      auto& t = targets[sk[k][ob]];
      if (s2[k] && bias[k]) {
        // The stream key's sources: phase (0, 0)'s chunks, the ones, the rest.
        const auto& ph = src[k][0].at[0];
        t[0] = {ph, {ones_rows(g)->bo, 0}};
        if (!k1[k]) t[0].push_back({ph.bo, ph.off + static_cast<uint64_t>(cin[k] * 2)});
      } else {
        t[0] = src[k][0].at;
        for (const auto& pt : parts[k]) t[0].insert(t[0].end(), pt.src.at.begin(), pt.src.at.end());
        if (S[k].pixel_matrix && S[k].pixel_matrix->zero_chunks()) t[0].push_back({zero_rows(g)->bo,0});
        if (bias[k]) t[0].push_back({ones_rows(g)->bo, 0});
      }
      t[1] = {{bbuf[k][ob]->bo, 0}};
      t[2] = {g.block(out[k], cout[k], int64_t(ob), true)};
      for (const auto& output : exports[k]) t[2].push_back(g.block(unary_output(output), cout[k], 0, true));  // C region j: export j
      if (stats[k]) t[4] = {{stat[k][ob]->parent->bo, size_t(ob)*kSumBytes}};
      if (!replay) continue;
      std::vector<std::vector<Target>> x_b, b_b, c_b, s_b;
      for (int64_t block = 0; block < blocks; ++block) {
        const size_t b = size_t(block);
        x_b.push_back(t[0]);
        b_b.push_back({Target{bbuf[k][b]->bo, 0}});
        // Every block's C views: its output block plus the same export
        // tiles today's per-block streams all appended.
        auto views = std::vector<Target>{g.block(out[k], cout[k], block, true)};
        for (size_t j = 1; j < t[2].size(); ++j) views.push_back(t[2][j]);
        c_b.push_back(std::move(views));
        if (stats[k]) s_b.push_back({Target{stat[k][b]->parent->bo, size_t(block)*kSumBytes}});
      }
      bank_replay_port(t, 0, x_b);
      bank_replay_port(t, 1, b_b);
      bank_replay_port(t, 2, c_b);
      if (stats[k]) bank_replay_port(t, 4, s_b);
    }
    bind_input_copy(k);
  }
  void bind_sum_inputs(size_t k) {
    // A single block binds directly; a replayed stream binds block 0 and
    // banks every block's views (ports 0, 1, 2 and 4 for statistics).
    // The template addresses every replayed wave through these regions, so
    // each wave moves identical bytes to identical addresses as the
    // per-block stream it replaces.
    const auto blocks = Grid::blocks(cout[k]);
    const bool replay = blocks >= 2;
    TORCH_CHECK(!replay || sk[k].size() == 1, "a replayed sum keeps one stream");
    TORCH_CHECK(!replay || bbuf[k].size() == size_t(blocks),
                "replayed sum coefficients do not match the block walk");
    TORCH_CHECK(!replay || !stats[k] || stat[k].size() == size_t(blocks),
                "replayed sum statistics do not match the block walk");
    TORCH_CHECK(!replay || (src[k][0].at.size() == size_t(blocks) && src[k][1].at.size() == size_t(blocks)),
                "replayed sum inputs do not match the block walk");
    for (size_t ob = 0; ob < sk[k].size(); ++ob) {
      auto& t = targets[sk[k][ob]];
      t[0] = {src[k][0].at[ob], src[k][1].at[ob]};
      t[1] = {{bbuf[k][ob]->bo, 0}};
      t[2] = {g.block(out[k], cout[k], int64_t(ob), true)};
      for (const auto& output : exports[k]) t[2].push_back(g.block(unary_output(output), cout[k], 0, true));  // C region j: export j
      if (stats[k]) t[4] = {{stat[k][ob]->parent->bo, size_t(ob)*kSumBytes}};
      if (!replay) continue;
      std::vector<std::vector<Target>> x_b, b_b, c_b, s_b;
      for (int64_t block = 0; block < blocks; ++block) {
        const size_t b = size_t(block);
        x_b.push_back({src[k][0].at[b], src[k][1].at[b]});
        b_b.push_back({Target{bbuf[k][b]->bo, 0}});
        // Every block's C views: its output block plus the same export
        // tiles today's per-block streams all appended.
        auto views = std::vector<Target>{g.block(out[k], cout[k], block, true)};
        for (size_t j = 1; j < t[2].size(); ++j) views.push_back(t[2][j]);
        c_b.push_back(std::move(views));
        if (stats[k]) s_b.push_back({Target{stat[k][b]->parent->bo, size_t(block)*kSumBytes}});
      }
      bank_replay_port(t, 0, x_b);
      bank_replay_port(t, 1, b_b);
      bank_replay_port(t, 2, c_b);
      if (stats[k]) bank_replay_port(t, 4, s_b);
    }
  }

  bool bind() {
    targets = std::vector<Targets>(stream.size());
    for (size_t k = 0; k < n_st; ++k) {
      for (const auto& input : input_projections[k]) {
        if (!input) continue;
        bind_projection_output(*input,g,targets);
      }
      for (const auto& input:field_rows_sources[k]) if (input) input->bind(targets);
      for (const auto& input:raw_rows_sources[k]) if (input) input->bind(targets);
      bind_bias_streams(k);
      (this->*S[k].handler->bind_inputs)(k);
    }
    for (size_t k = 0; k < n_st; ++k) {
      const auto* split = split_rows(k);
      if (!split || split->producer != k) continue;
      // Input from conv output row 0; output from padded half-grid row 0
      // (the split writes row r = padded pixel r + wp + 1), block b at its
      // channels of each phase. One stream replayed per input block (or
      // direct for a single block): block 0 binds directly, every block's
      // views bank through logical regions. No per-block fan-out.
      const auto blocks = Grid::blocks(cin[k]);
      const bool replay = blocks >= 2;
      const auto& o = *split_src[k];
      TORCH_CHECK(!replay || o.at.size() == size_t(blocks),
                  "replayed split inputs do not match the block walk");
      const int64_t iterations = replay ? 1 : blocks;
      std::vector<std::vector<Target>> x_b, c_b;
      for (int64_t b = 0; b < iterations; ++b) {
        auto& t = targets[split_st[k] + size_t(b)];
        const auto& in = o.at[size_t(b)];
        t[0] = {{in.bo, in.off + static_cast<uint64_t>((gfull.wp + 1) * o.rs * 2)}};
        t[2] = {{phased[k]->bo, static_cast<uint64_t>(b * Grid::bw(cin[k]) * 2 + (g.wp + 1) * 4 * cin[k] * 2)}};
      }
      if (!replay) continue;
      for (int64_t b = 0; b < blocks; ++b) {
        const auto& in = o.at[size_t(b)];
        x_b.push_back({Target{in.bo, in.off + static_cast<uint64_t>((gfull.wp + 1) * o.rs * 2)}});
        c_b.push_back({Target{phased[k]->bo, static_cast<uint64_t>(b * Grid::bw(cin[k]) * 2 + (g.wp + 1) * 4 * cin[k] * 2)}});
      }
      bank_replay_port(targets[split_st[k]], 0, x_b);
      bank_replay_port(targets[split_st[k]], 2, c_b);
    }
    // Max-mode pools. B per chunk (banked per chunk at bind): per class chunk the input's
    // prologue object (pad -inf: a pad never wins the max), then per tap
    // {int32 first tap of the group, bf16[64] window index at byte 64}
    // (conv3x3w_kernel.cc max_window).  Stride 2: phase (a, b)'s half-grid tap
    // (ty, tx) is window (2 ty - 1 + a, 2 tx - 1 + b) of a 3x3 (kStride2Kernel),
    // (a, b) of a 2x2; stride 1: class 0's taps (dy, dx).
    for (size_t k = 0; k < n_st; ++k) {
      if (!(pool[k] && mx[k])) continue;
      const auto& in = psh[k].s == 2 ? *split_src[std::get<SplitRows>(auxiliary[k]).producer] : *mx_src[k];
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
      // One template replayed per 64-channel chunk (two or more); a single
      // chunk stays a single direct stream. Chunk 0 binds directly, every
      // chunk's views bank through logical regions. No per-chunk fan-out.
      const bool replay = n >= 2;
      std::vector<std::vector<Target>> x_b, b_b, c_b;
      for (int64_t ch = 0; ch < n; ++ch) {
        auto layout = prologue_key(g);
        layout.add(k, ch, nchunks, cin_r[k], taps.size());
        for (const auto& [phase, tap] : taps) layout.add(phase, tap);
        PacketBuild packet("fwd_max_pool", nullptr, layout, (size_t(nchunks) + taps.size()) * kObj);
        append_prologue(layout, seg, cin_r[k]);
        packet.update.field(0, PacketSignature{std::move(layout), {}}, [&] {
        auto* b = packet.bytes;
        std::memset(b, 0, packet.bb->bytes);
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
        });
        packet.finish();
        const auto& bb = packet.bb;
        // Chunk 0 binds directly; every chunk's packet and views are
        // collected for banking below (replay) or bound per stream (direct).
        std::vector<Target> x_views;
        if (psh[k].s == 2) {
          for (int64_t ph = 0; ph < 4; ++ph)
            x_views.push_back({phased[k]->bo, static_cast<uint64_t>((ph * cin[k] + ch * 64) * 2)});
        } else {
          const int64_t per_block = in.rs / 64;
          const auto& block = in.at.at(size_t(ch / per_block));
          x_views.push_back({block.bo, block.off + static_cast<uint64_t>(ch % per_block * 64 * 2)});
        }
        auto c_view = Target{out[k]->bo, static_cast<uint64_t>(((g.wp + 1) * 2 * cin[k] + ch * 64) * 2)};
        if (!replay) {
          auto& t = targets[mx_st[k] + size_t(ch)];
          t[0] = x_views;
          t[1] = {{bb->bo, 0}};
          t[2] = {c_view};
          keep.push_back(bb);
          continue;
        }
        if (ch == 0) {
          auto& t = targets[mx_st[k]];
          t[0] = x_views;
          t[1] = {{bb->bo, 0}};
          t[2] = {c_view};
        }
        x_b.push_back(std::move(x_views));
        b_b.push_back({Target{bb->bo, 0}});
        c_b.push_back({std::move(c_view)});
        keep.push_back(bb);
      }
      if (replay) {
        auto& t = targets[mx_st[k]];
        bank_replay_port(t, 0, x_b);
        bank_replay_port(t, 1, b_b);
        bank_replay_port(t, 2, c_b);
      }
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!tc[k]) continue;
      const auto& o = *tcr[k].x;
      // Bind four phase convolutions and their merge per op (replayed or
      // direct): four streams and one merge bind block 0, banking every
      // block's views. No per-block fan-out.
      {
        const int64_t plan_blocks = tap_recipes[k]->blocks;
        const bool replay = plan_blocks >= 2;
        TORCH_CHECK(!replay || (tcr[k].b.size() == size_t(plan_blocks) && tcr[k].out.size() == 4),
                    "replayed transposed coefficients do not match the block walk");
        const int64_t iterations = replay ? 1 : plan_blocks;
        for (int64_t ob = 0; ob < iterations; ++ob) {
          const size_t s0 = replay ? tcr[k].s0 : tcr[k].s0 + size_t(ob) * 5;
          const size_t at = size_t(ob) * tcr[k].out_block;
          std::vector<std::vector<Target>> m0_b, m2_b;
          if (replay) {
            for (int64_t block = 0; block < plan_blocks; ++block) {
              const size_t bat = size_t(block) * tcr[k].out_block;
              std::vector<Target> phase_views;
              for (size_t ph = 0; ph < 4; ++ph)
                phase_views.push_back({tcr[k].out[ph]->bo, bat});
              m0_b.push_back(std::move(phase_views));
              m2_b.push_back({g.block(out[k], cout[k], block, true)});
            }
          }
          for (size_t ph = 0; ph < 4; ++ph) {
            auto& t = targets[s0 + ph];
            t[0] = {o.at[0]};
            if (bias[k]) t[0].insert(t[0].begin(), Target{ones_rows(gup)->bo, 0});
            t[1] = {{tcr[k].b[replay ? 0 : size_t(ob)][ph]->bo, 0}};
            t[2] = {{tcr[k].out[ph]->bo, at}};
            targets[s0 + 4][0].push_back({tcr[k].out[ph]->bo, at});
            if (!replay) continue;
            TORCH_CHECK(tcr[k].b[0].size() == 4, "replayed transposed phase packets do not match");
            std::vector<std::vector<Target>> px_b, pb_b, pc_b;
            for (int64_t block = 0; block < plan_blocks; ++block) {
              const size_t b = size_t(block);
              TORCH_CHECK(tcr[k].b[b].size() == 4, "replayed transposed phase packets do not match");
              px_b.push_back(t[0]);
              pb_b.push_back({Target{tcr[k].b[b][ph]->bo, 0}});
              pc_b.push_back({Target{tcr[k].out[ph]->bo, size_t(block) * tcr[k].out_block}});
            }
            bank_replay_port(t, 0, px_b);
            bank_replay_port(t, 1, pb_b);
            bank_replay_port(t, 2, pc_b);
          }
          targets[s0 + 4][2] = {g.block(out[k], cout[k], ob, true)};
          if (!replay) continue;
          bank_replay_port(targets[s0 + 4], 0, m0_b);
          bank_replay_port(targets[s0 + 4], 2, m2_b);
        }
      }
    }
    for (const auto& m : merge_runs) {
      // One merge per part (replayed over the part's blocks, or direct for
      // a single block): phase (a, b)'s region reads pixel (y, x) of the
      // half-grid rows from a (W/2 + 2) + b (conv3x3w --merge). Block 0
      // binds directly, every block's views bank through logical regions.
      const int64_t blocks = int64_t(m.part->half.size());
      TORCH_CHECK(blocks >= 1 && m.part->src.at.size() == size_t(blocks),
                  "replayed merge halves do not match the part walk");
      const bool replay = blocks >= 2;
      auto& t = targets[m.stream];
      std::vector<std::vector<Target>> x_b, c_b;
      for (int64_t block = 0; block < (replay ? blocks : 1); ++block) {
        const auto& h = m.part->half[size_t(block)];
        std::vector<Target> views;
        for (int a = 0; a < 2; ++a)
          for (int b = 0; b < 2; ++b)
            views.push_back({h.bo, h.off + static_cast<uint64_t>(((1 - a) * ghalf.wp + 1 - b) * m.part->src.rs * 2)});
        if (block == 0) for (const auto& view : views) t[0].push_back(view);
        x_b.push_back(std::move(views));
        auto c = g.block(m.part->merged, m.part->cm, block, true);
        if (block == 0) t[2] = {c};
        c_b.push_back({std::move(c)});
      }
      if (!replay) continue;
      bank_replay_port(t, 0, x_b);
      bank_replay_port(t, 2, c_b);
    }
    // One stream per coefficient plan (replayed over its writes, or direct
    // for a single write). Block 0 binds directly; every write's views bank
    // through logical regions. No per-write fan-out.
    for (size_t k = 0; k < n_st; ++k) {
      for (size_t d = 0; d < coefficient_plans[k].size(); ++d) {
        std::vector<size_t> runs;
        for (size_t q = 0; q < coef_runs.size(); ++q)
          if (coef_runs[q].bn == k && coef_runs[q].target == d) runs.push_back(q);
        TORCH_CHECK(!runs.empty(), "replayed coef plan has no writes");
        auto& t = targets[coef_plan_stream[k][d]];
        const auto views_of = [&](size_t q) {
          const auto& run = coef_runs[q];
          const auto& consumer = coef[k].at(run.target);
          const auto& destination = run.destination;
          Target dest{scratch->bo, 0}, epilogue{scratch->bo, 0};
          if (consumer.owned) {
            dest = {owned_coefficient[k].at(destination.source_block)->bo, 0};
            epilogue = {folded_affines[k].at(destination.source_block)->bo, 0};
          } else if (consumer.epilogue) {
            const auto& block = consumer.epilogue->blocks.at(destination.source_block);
            auto buffer = block.buffer.lock();
            TORCH_CHECK(buffer, "BatchNorm backward epilogue buffer expired before binding");
            keep.push_back(buffer);
            epilogue = {buffer->bo, block.offset};
            bn_epilogue::host_written(*consumer.epilogue, destination.source_block);
          } else {
            const size_t u = size_t(consumer.stage);
            dest = {bbuf[u].at(destination.buffer_block)->bo, destination.byte_offset(kObj)};
            if (destination.save_statistics)
              epilogue = {folded_affines[k].at(destination.source_block)->bo, 0};
          }
          std::vector<std::vector<Target>> ports(5);
          ports[0].push_back({stat[size_t(S[k].src)].at(destination.source_block)->bo, 0});
          ports[1].push_back({param[k].at(coef_runs[q].target * size_t(Grid::blocks(cin[k])) + destination.source_block)->bo, 0});
          ports[2].push_back(dest);
          ports[2].push_back(epilogue);
          ports[3].push_back({scratch->bo, 0});
          ports[4].push_back(destination.save_statistics ? Target{saved[k].at(destination.source_block)->bo, 0}
                                                         : Target{scratch->bo, 0});
          return ports;
        };
        auto first = views_of(runs[0]);
        for (uint32_t p = 0; p < 5; ++p) t[p] = first[p];
        if (runs.size() < 2) continue;
        // Collect every write's views, then bank per port: logical
        // (port, write, view) holds that write's views, so each replayed
        // wave moves identical bytes to identical addresses as the
        // per-write stream it replaces.
        std::vector<std::vector<std::vector<Target>>> all;
        for (size_t q : runs) {
          auto views = views_of(q);
          TORCH_CHECK(views.size() == 5 && views[2].size() == 2,
                      "replayed coef writes need dest+epilogue views");
          all.push_back(std::move(views));
        }
        for (uint32_t p = 0; p < 5; ++p) {
          std::vector<std::vector<Target>> per_block;
          for (auto& views : all) per_block.push_back(views[p]);
          bank_replay_port(t, p, per_block);
        }
      }
    }
    for (size_t k = 0; k < n_st; ++k) for (const auto& narrow : coefficient_saves[k]) {
      const auto* allocation = allocation_from_tensor(coefficient_results[k][narrow.output - 1]);
      const size_t s = narrow.stream_index;
      targets.at(s) = {{0, {{saved[k].at(narrow.plan.block)->bo, 0}}}, {2, {{narrow.input->bo, 0}}}};
      targets.at(s + 1) = {{0, {{narrow.input->bo, 0}}}, {2, {{narrow.frame->bo, 0}}}};
      targets.at(s + 2) = {{0, {{narrow.frame->bo, 0}}}, {2, {{allocation->bo, 0}}}};
    }
    return true;
  }

  void results() {
    phase.emplace("npu_chain.fwd_results");
    for(const auto& data:bias_inputs)
      if(data) g_parameter_bias_streams.fetch_add(data->streams.size(),std::memory_order_relaxed);
    for (size_t k = 0; k < n_st; ++k) {
      std::vector<std::pair<std::shared_ptr<bn_epilogue::Destination>, size_t>> writes;
      for (const auto& run : coef_runs)
        if (run.bn == k && coef[k].at(run.target).epilogue)
          writes.emplace_back(coef[k].at(run.target).epilogue, run.destination.source_block);
      if (!writes.empty())
        written_epilogues[k] = bn_epilogue::forward_written(*tensor_arg(node(k), 1), *tensor_arg(node(k), 2), writes);
    }
    for (size_t k = 0; k < n_st; ++k) publish_input_copy(k);
    for (size_t k = 0; k < n_st; ++k) {
      // A mean over a sum producer's statistics owns no rows but still
      // publishes its node's value. Skipping it left the node to recompute the
      // whole reduction on the host (lab04 perceptual and BCE means).
      const bool from_statistics = std::string(S[k].handler->kind) == "mean";
      if (!out[k] && !from_statistics) continue;
      (this->*S[k].handler->result)(k);
    }
    // The phase run's rows of a stride-2 input whose dW reads them
    // (S[k].phase_rows), attached to the input once the runs completed.  Every
    // position is written (pads 0) and the producer's prologue applied, so the
    // dW reads them as X in place (Conv3x3wDwRuntime::direct_x, dw_by_3x3).
    for (size_t k = 0; k < n_st; ++k) {
      const auto* plan = std::get_if<PhaseRows>(&auxiliary[k]);
      if (!S[k].phase_rows || !plan || plan->producer != k || !phased[k] || !phase_input[k].defined()) continue;
      const int64_t c = cin[k];
      auto pr = std::make_shared<XdnaPhaseRows>();
      // c is the padded width: a narrow input's phases carry 4 c channels
      // (PaddedPhases), its phase (0, 0) the real ones.
      pr->phases = g.rows_tensor(phased[k], 4 * c, 4 * c, true);
      pr->phase00 = g.rows_tensor(phased[k], cin_r[k], 4 * c, true, false);
      attach_phase_rows(phase_input[k], std::move(pr));
      g_phase_rows_attached.fetch_add(1, std::memory_order_relaxed);
    }
    g_chain_runs.fetch_add(1, std::memory_order_relaxed);
    g_chain_stages.fetch_add(n_st, std::memory_order_relaxed);
  }

};
// The registry owns stable handler objects. A catalogue picks a handler by
// stage kind, while its numerical variants remain the existing runtime data.
// TODO(B3): unify prerequisite preparation/binding and both handler families,
// then retire family-specific state and planner compatibility adapters.
const std::map<std::string, Handler>& handlers() {
  static const std::map<std::string, Handler> registered{
    {"window.broadcast", {"broadcast", &Exec::declare_broadcast_geometry, &Exec::broadcast_shape, &Exec::declare_broadcast_channels,
                     &Exec::lower_broadcast, &Exec::no_stage_work, &Exec::results_broadcast,
                     &Exec::declare_broadcast_output, &Exec::allocate_broadcast,
                     &Exec::prepare_broadcast_inputs, &Exec::bind_broadcast, 0, size_t(3),
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     &Exec::declare_broadcast_program_stages}},
    {"window.fold", {"fold", &Exec::declare_fold_geometry, &Exec::folded_shape, &Exec::declare_fold_channels,
                     &Exec::lower_fold, &Exec::no_stage_work, &Exec::results_fold,
                     &Exec::declare_fold_output, &Exec::allocate_rows,
                     &Exec::prepare_fold_inputs, &Exec::bind_fold, 0, std::nullopt,
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     &Exec::declare_fold_program_stages}},
    {"window.conv", {"conv", &Exec::declare_conv_geometry, &Exec::input_shape, &Exec::declare_conv_channels,
                     &Exec::lower_conv, &Exec::host_window, &Exec::results_rows,
                     &Exec::declare_conv_output, &Exec::allocate_rows,
                     &Exec::prepare_conv_inputs, &Exec::bind_conv_inputs, 1, std::nullopt,
                     &Exec::declare_conv_packing, &Exec::matrix_coefficients,
                     nullptr, nullptr, nullptr, nullptr, &Exec::declare_conv_geometry_streams, &Exec::describe_conv_recipe,
                     &Exec::declare_conv_program_stages}},
    {"window.coef", {"bn", &Exec::no_stage_work, &Exec::stage_shape, &Exec::declare_same_channels,
                     &Exec::lower_coef, &Exec::host_coefficients, &Exec::results_rows,
                     &Exec::declare_coef_output, &Exec::no_stage_work,
                     &Exec::prepare_inputs, &Exec::no_stage_work, 0, std::nullopt,
                     nullptr, nullptr, &Exec::declare_coefficient_relations, nullptr, &Exec::publish_coefficient_statistics,
                     nullptr, nullptr, nullptr, &Exec::declare_coef_program_stages}},
    {"window.affine", {"act", &Exec::no_stage_work, &Exec::stage_shape, &Exec::declare_same_channels,
                       &Exec::no_stage_work, &Exec::no_stage_work, &Exec::results_rows,
                       &Exec::declare_activation_output, &Exec::no_stage_work,
                       &Exec::prepare_inputs, &Exec::no_stage_work, 0, size_t(0),
                       nullptr, nullptr, nullptr, &Exec::act_slope,
                       nullptr, nullptr, nullptr, nullptr, &Exec::no_stage_work}},
    {"window.sum", {"add", &Exec::declare_sum_geometry, &Exec::add_shape, &Exec::declare_add_channels,
                    &Exec::streams_sum, &Exec::host_sum, &Exec::results_rows,
                    &Exec::declare_sum_output, &Exec::allocate_rows,
                    &Exec::prepare_sum_inputs, &Exec::bind_sum_inputs, 2, size_t(0), nullptr, &Exec::identity_coefficients,
                    nullptr, nullptr, nullptr, &Exec::prepare_sum_boundary, nullptr, &Exec::describe_sum_recipe,
                    &Exec::declare_sum_program_stages}},
    // Attached exports declare no kernel. A verified resource or queue split
    // instead declares a materialize pass through the same handler protocol.
    {"window.channel_layout", {"layout", &Exec::declare_layout_geometry, &Exec::layout_shape, &Exec::declare_layout_channels,
                      &Exec::lower_layout, &Exec::host_layout, &Exec::results_layout,
                      &Exec::declare_layout_output, &Exec::allocate_layout,
                      &Exec::prepare_layout_inputs, &Exec::bind_layout, 1, std::nullopt,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      &Exec::declare_layout_program_stages}},
    {"window.unary", {"unary", &Exec::declare_unary_geometry, &Exec::stage_shape, &Exec::declare_unary_channels,
                      &Exec::streams_unary, &Exec::host_unary, &Exec::results_unary,
                      &Exec::declare_unary_output, &Exec::allocate_unary,
                      &Exec::prepare_unary_inputs, &Exec::bind_unary, 0, std::nullopt,
                      nullptr, nullptr, &Exec::declare_unary_relations, nullptr, nullptr, nullptr, nullptr, nullptr,
                      &Exec::declare_unary_program_stages}},
    // Sum producers attach statistics. Unary results use their own declared
    // row-reduction stream because the export drain cannot also emit stats.
    {"window.mean", {"mean", &Exec::no_stage_work, &Exec::stage_shape, &Exec::declare_same_channels,
                     &Exec::streams_mean, &Exec::host_mean, &Exec::results_mean,
                     &Exec::declare_mean_output, &Exec::allocate_mean,
                     &Exec::prepare_mean_inputs, &Exec::bind_mean, 0, std::nullopt,
                     nullptr, nullptr, &Exec::declare_mean_relations, nullptr, nullptr,
                     nullptr, &Exec::declare_mean_stream, nullptr, &Exec::declare_mean_program_stages}},
    {"window.max", {"pool", &Exec::declare_pool_geometry, &Exec::stage_shape, &Exec::declare_same_channels,
                     &Exec::lower_max, &Exec::no_stage_work, &Exec::results_pool,
                     &Exec::declare_pool_output, &Exec::allocate_pool,
                     &Exec::prepare_inputs, &Exec::no_stage_work, 0, std::nullopt,
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &Exec::declare_max_geometry_streams,
                     nullptr, &Exec::declare_max_program_stages}},
  };
  return registered;
}
}  // namespace forward_exec

std::unique_ptr<chain_exec::ExecBase> prepare_forward_chain(
    ForwardChain c, const std::vector<std::shared_ptr<DeferredNode>>& order, std::shared_ptr<const step_graph::Dataflow> provenance) {
  return chain_exec::prepare<forward_exec::Exec>(forward_exec::contract, std::move(c), order, std::move(provenance));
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
// Runs backward chain c as one submission on the backward program, and gives
// its activation backward nodes (NPU rows with the epilogue's channel sums)
// and BatchNorm backward nodes (dz rows, dgamma, dbeta) their results.  The
// BatchNorm backward reads mean and invstd as the forward saved them.
// PoolDx: a max pool backward (its result has its input's shape); Op: any
// node of one result (the shape it recorded); DwOnly: a conv backward whose
// dX a Dx stage gave (its dW / dB still to run).
namespace backward_exec {
using namespace chain_match;
using namespace chain_exec;

struct Exec;
struct Handler {
  const char* kind;
  bool epilogue;
  void (Exec::*declare_output)(size_t);
  bool (Exec::*prepare_mask)(size_t);
  bool (Exec::*prepare_rows)(size_t);
  void (Exec::*lower)(size_t);
  bool (Exec::*host)(size_t);
  bool (Exec::*bind)(size_t);
  void (Exec::*declare_geometry_streams)(size_t) = nullptr;
  window_stream::MatrixRows (Exec::*describe_matrix_recipe)(size_t) = nullptr;
  void (Exec::*declare_program_stages)(size_t) = nullptr;
};
const std::map<std::string, Handler>& handlers();

// Plan B3: the backward chain executor as phases (inputs and plan,
// streams, program, host objects, bindings, submission, results), its
// state as members.
const ExecutorContract contract{"backward chain", "npu_chain.bwd_metadata", "npu_chain.bwd_prepare", "npu_chain.bwd",
                                [] { return conv_epilogue_enabled(); }};
struct Exec : ExecBase {
  BackwardChain c;
  std::unordered_map<size_t, LazyResult>& lazy;
  const std::vector<BackwardStage>& S = c.stages;
  const uint64_t epilogue_run = bn_epilogue::next_token.fetch_add(1, std::memory_order_relaxed);
  std::vector<std::shared_ptr<bn_epilogue::Destination>> epilogue_destinations =
      per_stage<std::shared_ptr<bn_epilogue::Destination>>();
  std::vector<const Handler*> stage_handlers = per_stage<const Handler*>(nullptr);
  struct EpilogueWindow {
    window_inputs::EpilogueLayout layout;
    StreamList::value_type descriptor;
  };
  std::vector<std::optional<EpilogueWindow>> epilogue_windows = per_stage<std::optional<EpilogueWindow>>();
  struct EpilogueCarry { at::Tensor storage; allocation_version::Stamp stamp; };
  std::map<size_t, int64_t> epilogue_carry_values;
  std::vector<std::optional<EpilogueCarry>> epilogue_carry = per_stage<std::optional<EpilogueCarry>>();
  // An epilogue stage whose mask is a tanh / sigmoid backward: its stream
  // exports the derivative (tag 7) from a saved window of the forward output
  // instead of running the legacy epilogue, and it produces no sums.
  bool unary_backward(size_t k) const { return S[k].mask && S[k].mask->tagged(); }
  bool legacy_epilogue(size_t k) const { return stage_handlers[k]->epilogue && !unary_backward(k); }

  // C > 128: ceil(C/128) channel blocks (Grid::blocks). Each dX/dW stage
  // keeps one stream replayed per block (phases, selects, windows, matrix,
  // coef); a BatchNorm backward keeps one replayed coef run per plan plus
  // one replayed sum.
  // Block b of c-channel rows r: 128-channel block rows, or c-wide rows (host
  // rows) at channel offset 128 b; with their row stride.
  struct Rows {
    Target at{nullptr, 0};
    int64_t rs = 0;
  };

  // b[ph][ob]: phase ph's weights for dX block ob; out[ph]: its output rows,
  // block ob at ob * out_block bytes.
  struct PhaseDx {
    OutsideSource dy, dy2;
    std::array<std::vector<std::shared_ptr<Conv3x3wPacked>>, 4> b;
    std::array<std::shared_ptr<Conv3x3wPacked>, 4> out;
    size_t out_block = 0;
  };

  struct PoolRows {
    size_t phase_bytes, selected_bytes;
    window_inputs::OutputBuffer merged;
  };
  struct PhaseRows {
    size_t block_bytes, total_bytes;
    window_inputs::OutputBuffer merged;
  };
  // The dY's phases (the split, or the phase run: TransposedSplit::phases):
  // the buffer's bytes; the phase run writes [0, written), the tail is cleared.
  struct TransposedRows { size_t bytes, written; };
  struct UpsampleRows {
    size_t split_bytes;
    std::optional<window_inputs::OutputBuffer> dx;
  };
  using AuxiliaryRows = std::variant<std::monostate, PoolRows, PhaseRows, TransposedRows, UpsampleRows>;
  std::vector<AuxiliaryRows> auxiliary = per_stage<AuxiliaryRows>();

  // FromPool of a 3x3 stride-2 pad-1 pool (pool3): output (i, j) covers rows
  // 2 i - 1 + ky, so dX phase (a, b) at (y, x) sums M_t (dY where the index
  // is t = 3 ky + kx) at (y + dy, x + dx) over its terms: rows a = 0 {ky 1,
  // dy 0}, a = 1 {ky 2, dy 0; ky 0, dy 1}, columns alike.
  struct Pool3Term {
    int t, dy, dx;
  };

  using MatrixRecipe = std::variant<program_stream::Required<window_stream::MatrixRows>,
                                    program_stream::Required<window_stream::Materialize>>;
  std::vector<std::optional<MatrixRecipe>> matrix_recipes = per_stage<std::optional<MatrixRecipe>>();
  struct PhaseRecipe {
    std::array<program_stream::Required<window_stream::TapRows>, 4> windows;
    StreamList::value_type merge;
    window_stream::Descriptor merge_descriptor;  // the merge template, for replay
    int64_t blocks;
  };
  std::vector<std::optional<PhaseRecipe>> phase_recipes = per_stage<std::optional<PhaseRecipe>>();
  // Per 128-channel block (2x2: blocks of dY; pool3: one block) its selects,
  // phase sums and merge.
  struct PoolRecipe {
    program_stream::Required<window_stream::TapRows> select;
    int64_t selections;
    std::vector<program_stream::Required<window_stream::TapRows>> sums;
    StreamList::value_type merge;
    window_stream::Descriptor merge_descriptor;  // the merge template, for replay
    int64_t blocks;
  };
  std::vector<std::optional<PoolRecipe>> pool_recipes = per_stage<std::optional<PoolRecipe>>();
  struct UpsampleRecipe {
    std::optional<program_stream::Required<window_stream::TapRows>> window;
    program_stream::Required<window_stream::Split> split;
    int64_t blocks;
  };
  std::vector<std::optional<UpsampleRecipe>> upsample_recipes = per_stage<std::optional<UpsampleRecipe>>();
  std::vector<std::optional<program_stream::Required<window_stream::Split>>> transposed_splits =
      per_stage<std::optional<program_stream::Required<window_stream::Split>>>();
  std::vector<std::optional<program_stream::Stream>> compact_splits = per_stage<std::optional<program_stream::Stream>>();
  std::vector<std::optional<program_stream::Required<WindowStream>>> transposed_phases =
      per_stage<std::optional<program_stream::Required<WindowStream>>>();
  std::vector<window_inputs::Inputs> inputs = per_stage<window_inputs::Inputs>();
  std::vector<bool> internal_inputs_declared = per_stage<bool>(false);
  std::vector<std::optional<window_inputs::Source>> prerequisite_input = per_stage<std::optional<window_inputs::Source>>();
  std::vector<window_inputs::ValueSlot<XdnaConvRows>> tensor_values;
  struct BufferValue {
    window_inputs::ValueSlot<Conv3x3wPacked> slot;
    std::optional<int64_t> block_channels;
  };
  // Producers own their rows. Slots stay stable through dispatch; declarations
  // resolve the allocated tensor/prerequisite value rather than owning a copy.
  std::vector<BufferValue> buffer_values;

  std::vector<int64_t> x0;
  // cw / cdy: the padded widths the streams and buffers use (Grid::pad);
  // cw_r / cdy_r: the tensors' channels; cdx_r: a dX stage's dX channels.
  std::vector<int64_t> cw = per_stage<int64_t>(), cdy = per_stage<int64_t>(0), cw_r = per_stage<int64_t>(),
                     cdy_r = per_stage<int64_t>(0), cdx_r = per_stage<int64_t>(0);
  Grid g = Grid(0, 0, 0), gh = Grid(0, 0, 0), gf = Grid(0, 0, 0);
  std::vector<std::shared_ptr<XdnaConvRows>> mask = per_stage<std::shared_ptr<XdnaConvRows>>(), dot = per_stage<std::shared_ptr<XdnaConvRows>>();
  // A BatchNorm backward's input rows when its z has none (host_source_segment:
  // the epilogue's host rows of it).
  std::vector<std::shared_ptr<XdnaConvRows>> bn_input = per_stage<std::shared_ptr<XdnaConvRows>>();
  std::vector<XdnaLazySegment> epi = per_stage<XdnaLazySegment>();
  std::vector<std::vector<std::shared_ptr<XdnaConvRows>>> tensor_rows = per_stage<std::vector<std::shared_ptr<XdnaConvRows>>>();
  std::vector<std::vector<StateRowsSource>> field_rows_sources=per_stage<std::vector<StateRowsSource>>();
  std::vector<std::vector<std::pair<gradient_source::Read,RawRowsSource>>> raw_rows_sources=
      per_stage<std::vector<std::pair<gradient_source::Read,RawRowsSource>>>();
  struct CanonicalRowsSource {
    gradient_source::Read argument;
    step_graph::Read read;
    row_copy::Plan copy;
    std::shared_ptr<Conv3x3wPacked> rows;
    std::optional<at::Tensor> tensor;
    std::optional<allocation_version::Stamp> stamp;
    size_t stream_index=0;
  };
  std::vector<std::vector<CanonicalRowsSource>> canonical_rows_sources=per_stage<std::vector<CanonicalRowsSource>>();
  std::vector<std::vector<size_t>> sk = per_stage<std::vector<size_t>>();
  struct BnNarrow {
    size_t output, count, tasks, stream_index = 0;
    row_copy::Plan read, write;
    std::shared_ptr<Conv3x3wPacked> input, output_frame;
  };
  std::vector<std::vector<BnNarrow>> bn_narrows = per_stage<std::vector<BnNarrow>>();
  struct BnBias {
    size_t consumer, fold = 0;
    std::shared_ptr<Conv3x3wPacked> partials;
    at::Tensor result;
  };
  std::vector<std::optional<BnBias>> bn_bias = per_stage<std::optional<BnBias>>();
  std::optional<size_t> bn_bias_consumer(size_t k) const {
    const size_t producer = size_t(S[k].node);
    if (!provenance) return std::nullopt;
    for (size_t i = producer + 1; i < order.size(); ++i) {
      const auto& conv = *order[i];
      if (conv.op.schema().name() != "aten::convolution_backward_overrideable" || conv.inputs.size() != 10 ||
          conv.out_meta.size() <= 2 || conv.outputs.size() <= 2 || !conv.inputs[9].toBoolList().get(2)) continue;
      const auto* read = provenance->read(i,0);
      const auto* output = read ? provenance->output_write(*read) : nullptr;
      if (!output || read->producer != producer || !std::holds_alternative<step_graph::Output>(output->origin) ||
          std::get<step_graph::Output>(output->origin).index != 0 || !row_declarations::same_view(output->view,read->view)) continue;
      const auto* dy = tensor_arg(conv,0);
      if (!dy || dy->is_view() || dy->is_neg() || dy->is_conj()) continue;
      const auto& meta = conv.out_meta[2];
      if (meta.dtype == at::kBFloat16 && meta.sizes == std::vector<int64_t>{cw_r[k]} &&
          meta.strides == std::vector<int64_t>{1}) return i;
    }
    return std::nullopt;
  }
  WindowStream bn_bias_fold(size_t k) const {
    WindowStream fold;
    fold.groups = 1; fold.wp = 18;
    fold.chunks = fold.coef = Grid::bw(cw[k])/64;
    fold.coef_bwd = 2;
    if (const auto blocks = Grid::blocks(cw[k]); blocks > 1) fold.block_replay = blocks;
    return fold;
  }
  struct ExactBnCopy { std::shared_ptr<Conv3x3wPacked> source, padded; size_t stream; };
  std::vector<std::optional<ExactBnCopy>> bn_exact_copies = per_stage<std::optional<ExactBnCopy>>();
  std::vector<std::array<at::Tensor, 2>> bn_results = per_stage<std::array<at::Tensor, 2>>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> out = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<window_inputs::OutputBuffer> output_plans = per_stage<window_inputs::OutputBuffer>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> merged = per_stage<std::shared_ptr<Conv3x3wPacked>>(), up_rows = per_stage<std::shared_ptr<Conv3x3wPacked>>();  // up_rows: FromUp's split output
  std::vector<std::shared_ptr<Conv3x3wPacked>> dxt_rows = per_stage<std::shared_ptr<Conv3x3wPacked>>();  // FromDxT: the split's rows
  std::vector<std::shared_ptr<Conv3x3wPacked>> dxt_compact = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<std::optional<allocation_version::Stamp>> dxt_source = per_stage<std::optional<allocation_version::Stamp>>();
  // FromDxT with phases: the phase run's identity prologue objects per chunk.
  std::vector<std::shared_ptr<Conv3x3wPacked>> dxt_objects = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<std::vector<Rows>> mrows = per_stage<std::vector<Rows>>(), drows = per_stage<std::vector<Rows>>();
  struct SavedInputProjection {
    row_input_projection::Parent parent;
    RowProjection format;
  };
  struct SavedProjections {
    std::optional<SavedInputProjection> gradient,input,buffer;
  };
  std::vector<SavedProjections> saved_projections=per_stage<SavedProjections>();
  struct SavedBufferRows {
    std::variant<std::shared_ptr<XdnaConvRows>,std::reference_wrapper<RowProjection>> value;
    std::vector<Rows> blocks;
  };
  std::vector<std::optional<SavedBufferRows>> saved_buffers = per_stage<std::optional<SavedBufferRows>>();
  std::vector<size_t> pre_stream = per_stage<size_t>();
  std::vector<PhaseDx> pdx = per_stage<PhaseDx>();
  std::vector<OutsideSource> up_dy = per_stage<OutsideSource>();
  std::vector<int64_t> xbw = per_stage<int64_t>(0);
  std::vector<std::shared_ptr<Conv3x3wPacked>> up_dxb = per_stage<std::shared_ptr<Conv3x3wPacked>>(), up_dx = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<Target> up_x = per_stage<Target>(Target{nullptr, 0});
  std::vector<int64_t> up_xrs = per_stage<int64_t>(0);
  std::vector<std::vector<Target>> up_xb = per_stage<std::vector<Target>>();
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> upb_dxb = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(), upb_dx = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(), upb_rows = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>();
  std::vector<Target> dxt_x = per_stage<Target>(Target{nullptr, 0});
  std::vector<int64_t> dxt_rs = per_stage<int64_t>(0);
  std::vector<bool> pool3 = per_stage<bool>(false);
  std::vector<std::optional<Rows>> pidx_rows = per_stage<std::optional<Rows>>();
  std::vector<std::vector<size_t>> up_pre = per_stage<std::vector<size_t>>();
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> sums = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(), bbuf = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(), param = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> pool_sums = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<std::array<std::shared_ptr<Conv3x3wPacked>, 9>> p3sel = per_stage<std::array<std::shared_ptr<Conv3x3wPacked>, 9>>(),
                                                          p3m = per_stage<std::array<std::shared_ptr<Conv3x3wPacked>, 9>>();
  std::vector<std::array<std::shared_ptr<Conv3x3wPacked>, 3>> p3sum = per_stage<std::array<std::shared_ptr<Conv3x3wPacked>, 3>>();

  Exec(BackwardChain chain, const std::vector<std::shared_ptr<DeferredNode>>& o,
     std::unordered_map<size_t, LazyResult>& l, std::shared_ptr<const step_graph::Dataflow> provenance)
    : ExecBase(o, chain.stages.size(), backward_exec::contract, std::move(provenance)), c(std::move(chain)), lazy(l) {
      for (size_t k = 0; k < n_st; ++k) {
        stage_handlers[k] = &handlers().at(S[k].handler);
        tensor_rows[k].resize(S[k].input_plan.tensors.size());
      }
    }

  bool copy_gradient(size_t k) const {
    return S[k].mask && S[k].mask->log_sigmoid() && S[k].input_plan.finished_identity();
  }
  static constexpr int64_t kCompactSigmoidPitch = 4;
  bool compact_sigmoid_output(size_t k) const {
    return output_plans[k].rows.row_stride == kCompactSigmoidPitch;
  }
  static bool compact_split_fits(const Grid& source, const Grid& target) {
    const auto fits = [batch=source.B](int64_t height, int64_t width, int64_t stride) {
      const int64_t row = width * stride * 2;
      return row > 0 && height <= (int64_t(1) << 22) / row && row * height <= int64_t(kRegion) / batch;
    };
    return source.B > 0 && source.B % 8 == 0 && source.B <= 512 && source.H % 8 == 0 &&
        source.W <= 128 && source.W % 2 == 0 && source.B / 8 * (source.H / 8) <= 1024 &&
        fits(source.H + 2, source.wp, 64) && fits(target.H + 2, target.wp, 256);
  }
  bool compact_sigmoid_consumer(size_t k) const {
    // Only the existing C3 K4 split (and its ordered dB leg) can consume
    // these rows. Leave the established padded route for any other reader.
    const auto* unary = S[k].mask ? S[k].mask->unary() : nullptr;
    const auto* identity = S[k].input_plan.finished_identity();
    if (!unary || unary->derivative != backward_mask::Derivative::Sigmoid || !identity || !identity->prologue ||
        !std::holds_alternative<backward_inputs::Tensor>(identity->source) || cw_r[k] != 3 || g.wp <= 66 ||
        !provenance || !compact_split_fits(g, Grid(g.B,g.H/2,g.W/2))) return false;
    const size_t producer = size_t(S[k].node);
    bool found = false;
    for (size_t i = producer + 1; i < order.size(); ++i)
      for (const auto& read : provenance->reads.at(i)) {
        if (read.producer != producer || provenance->output(read) != size_t(0)) continue;
        const auto& conv = *order[i];
        const auto* weight = tensor_arg(conv,2);
        const auto* output = provenance->output_write(read);
        if (found || read.argument.index != 0 || !read.argument.elements.empty() || !output ||
            !row_declarations::same_view(output->view, read.view) ||
            conv.op.schema().name() != "aten::convolution_backward_overrideable" || conv.inputs.size() != 10 ||
            !conv.inputs[6].toBool() || !weight || weight->dim()!=4 || weight->size(2)!=4 || weight->size(3)!=4 ||
            conv.out_meta.size() < 2 || !conv.out_meta[0].defined || !conv.out_meta[1].defined) return false;
        const auto stride = conv.inputs[3].toSymIntVector(), padding = conv.inputs[4].toSymIntVector();
        if (stride.size()!=2 || stride[0]!=2 || stride[1]!=2 || padding.size()!=2 || padding[0]!=1 || padding[1]!=1)
          return false;
        found = true;
      }
    return found;
  }
  void declare_window_output(size_t k) {
    const int64_t width=copy_gradient(k) ? std::max<int64_t>(128,cw[k]) : cw[k];
    const auto rows = g.conv_groups(width) * R::kGroupOutRows;
    if (compact_sigmoid_consumer(k)) {
      const auto lead = row_bytes(g.wp + 1,kCompactSigmoidPitch);
      const auto bytes = row_bytes(rows + g.wp + 1,kCompactSigmoidPitch);
      const auto layout = window_inputs::output_rows(g.wp,g.m_total,kCompactSigmoidPitch,bytes/2,bytes);
      TORCH_INTERNAL_ASSERT(layout);
      const auto plan = window_inputs::output_buffer(*layout,1,bytes,lead,bytes);
      TORCH_INTERNAL_ASSERT(plan);
      output_plans[k] = *plan;
      return;
    }
    output_plans[k] = g.output_plan(rows, width);
  }
  void declare_sum_output(size_t k) { output_plans[k] = g.output_plan(g.gs * kSumGroupRows, cw[k]); }
  bool no_stage_data(size_t) { return true; }
  bool host_window(size_t k) { return S[k].input_plan.transposed() ? host_dxt(k) : host_stage(k); }

  static size_t row_bytes(int64_t rows, int64_t channels) {
    const auto bytes = window_inputs::rows_bytes(rows, channels);
    TORCH_CHECK(bytes, "backward auxiliary rows have an invalid extent");
    return *bytes;
  }
  bool declare_auxiliary(size_t k) {
    const int64_t c = cw[k], cb = Grid::bw(c);
    if (S[k].input_plan.pool()) {
      auxiliary[k] = PoolRows{row_bytes(gh.conv_groups(c) * R::kGroupOutRows + gh.wp + 1, cb),
                               row_bytes(gh.read_rows + 2 * gh.wp + 2, cb),
                               g.output_plan(g.conv_groups(c) * R::kGroupOutRows, c)};
    } else if (S[k].input_plan.phase()) {
      const int64_t rows = gh.conv_groups(c) * R::kGroupOutRows;
      auxiliary[k] = PhaseRows{row_bytes(rows, cb), row_bytes(rows * Grid::blocks(c), cb),
                                g.output_plan(g.conv_groups(c) * R::kGroupOutRows, c)};
    } else if (const auto* split = S[k].input_plan.transposed()) {
      if (gf.groups > R::kMaxGroups) return skip("grid too large");
      const size_t bytes = row_bytes(g.read_rows, 4 * Grid::bw(cdy[k]));
      if (split->phases) {
        const size_t written = row_bytes(phase_plan(gf.B, gf.H, gf.wp).units * 64, 4 * Grid::bw(cdy[k]));
        auxiliary[k] = TransposedRows{std::max(bytes, written), written};
      } else {
        auxiliary[k] = TransposedRows{bytes, bytes};
      }
    } else if (S[k].input_plan.upsample()) {
      if (g.B * g.H * g.W * cb % 256) return skip("an upsample's phase size");
      if (gf.groups > R::kMaxGroups) return skip("grid too large");
      UpsampleRows rows{row_bytes(g.read_rows, 4 * cb), {}};
      if (S[k].input_plan.upsample_dx()) {
        xbw[k] = Grid::bw(Grid::pad(cdx_r[k]));
        rows.dx = gf.output_plan(gf.conv_groups(xbw[k]) * R::kGroupOutRows, xbw[k]);
      }
      auxiliary[k] = std::move(rows);
    }
    return true;
  }

  // A1x1 dX retains the existing nine-tap window ABI. Its device pack writes
  // the center object and leaves the other eight initialized to zero.
  static bool centre_tap_only(const at::Tensor& weight) { return weight.size(2) == 1; }
  static at::Tensor dx_taps(const at::Tensor& weight) {
    return centre_tap_only(weight) ? at::constant_pad_nd(weight, {1, 1, 1, 1}).contiguous() : weight;
  }
  struct PhaseShortcutGeometry { int64_t channels, chunks; };
  auto phase_shortcut_geometry(const auto& phase) -> std::optional<PhaseShortcutGeometry> {
    if (!phase.shortcut) return std::nullopt;
    const int64_t channels = planned_tensor(phase.shortcut->gradient).size(1);
    if (channels <= 0) throw std::invalid_argument("backward phase shortcut needs positive channels");
    return PhaseShortcutGeometry{channels, Grid::pad(channels) / 64};
  }
  void declare_parameter_packing(size_t k) {
    if (const auto* dense = S[k].input_plan.dense()) {
      parameter_layouts[k].push_back(parameter_layout::dense_dx(*provenance, dense->operands.weight, dense->prologue));
    }
    if (const auto* phase = S[k].input_plan.phase()) {
      const auto& weight = planned_tensor(phase->primary.weight);
      if (cdy[k] != Grid::pad(weight.size(0)) || cw[k] != Grid::pad(weight.size(1))) return;
      const auto shortcut = phase_shortcut_geometry(*phase);
      auto request=parameter_layout::phase_dx(*provenance, phase->primary.weight, shortcut ? shortcut->chunks : 0);
      if(phase->kernel==4) std::get<parameter_layout::Dx>(request.packing).projection=parameter_matrix::FourReverse{};
      parameter_layouts[k].push_back(std::move(request));
    }
    if(const auto* split=S[k].input_plan.transposed())
      parameter_layouts[k].push_back(parameter_layout::request(*provenance,split->operands.weight,
          parameter_layout::Dx{10,3,parameter_matrix::FourForward{true,false}}));
    // A computed upsample dX (Up stage, FromUp epilogue) is a dense dX with
    // a prologue per chunk: the same D slot-10 layout as dense_dx.
    if (const auto* up = S[k].input_plan.upsample_dx())
      parameter_layouts[k].push_back(parameter_layout::dense_dx(*provenance, up->weight, true));
  }

  void declare_phase_recipe(size_t k) {
    const auto* phase = S[k].input_plan.phase();
    if (!phase) return;
    const auto secondary = phase_shortcut_geometry(*phase);
    auto describe = [&](int index) {
      const int64_t cls = phase->kernel == 4 ? 4 : index + 1, prologue = int64_t(1) << cls;
      program_stream::WindowSelectors fields{};
      fields[program_stream::selector_index("prologue")] = prologue;
      std::vector<window_stream::TapSource> sources{window_stream::InputRows{0, cdy[k] / 64, cls}};
      if (index == 0 && secondary) sources.push_back(window_stream::InputRows{1, secondary->chunks, cls});
      // Class 4 already selects the existing 4x4 phase taps. Keep kernel=0,
      // unlike the distinct forward-transposed bias stream convention.
      window_stream::TapRows recipe{{gh.conv_groups(cw[k]), gh.wp, Grid::narrow(cw[k]),
                                     program_stream::window_features(fields)}, std::move(sources), prologue, 0};
      return window_stream::require_program(std::move(recipe), program_stream::catalogue());
    };
    std::array windows{describe(0), describe(1), describe(2), describe(3)};
    StreamList merged;
    auto merge_descriptor = g.merge(Grid::bw(cw[k]) / 64);
    add_stream(merged, merge_descriptor);
    phase_recipes[k] = PhaseRecipe{std::move(windows), std::move(merged.at(0)), std::move(merge_descriptor), Grid::blocks(cw[k])};
  }

  bool prepare_metadata() override {
    if (!geometry()) return false;
    for (size_t k = 0; k < n_st; ++k) {
      (this->*stage_handlers[k]->declare_output)(k);
      if (const auto* pool = S[k].input_plan.pool()) pool3[k] = pool->kernel == 3;
      if (!declare_auxiliary(k)) return false;
      declare_parameter_packing(k);
      declare_phase_recipe(k);
      declare_source_prerequisites(k);
      declare_pool_recipe(k);
      if (const auto declare = stage_handlers[k]->declare_geometry_streams) (this->*declare)(k);
    }
    declare_internal_window_inputs();
    declare_internal_window_streams();
    declare_program_schedule();
    return true;
  }

  void declare_pool_recipe(size_t k) {
    const auto* pool = S[k].input_plan.pool();
    if (!pool) return;
    const int64_t channels = Grid::bw(cw[k]), chunks = channels / 64;
    program_stream::WindowFeatures features;
    features.set(program_stream::selector_index("prologue"));
    features.set(program_stream::selector_index("epilogue"));
    auto select=pool_select_recipe(gh,cw[k]);
    std::vector<program_stream::Required<window_stream::TapRows>> sums;
    if (pool->kernel == 3) {
      features.reset(program_stream::selector_index("epilogue"));
      for (size_t phase = 1; phase < 4; ++phase) {
        const auto terms = pool3_terms(kStride2Phases[phase][0], kStride2Phases[phase][1]);
        std::vector<window_stream::TapSource> sources(terms.size(), window_stream::FixedRows{chunks, channels, 1});
        window_stream::TapRows sum{{gh.conv_groups(cw[k]), gh.wp, Grid::narrow(cw[k]),
                                   features}, std::move(sources), 2, 0};
        sums.push_back(window_stream::require_program(std::move(sum), program_stream::catalogue()));
      }
    }
    StreamList merged;
    auto merge_descriptor = g.merge(chunks);
    add_stream(merged, merge_descriptor);
    pool_recipes[k] = PoolRecipe{std::move(select),
                                pool->kernel == 3 ? 9 : 4, std::move(sums), std::move(merged.at(0)),
                                std::move(merge_descriptor),
                                pool->kernel == 3 ? 1 : Grid::blocks(cw[k])};
  }

  void declare_source_prerequisites(size_t k) {
    if (S[k].input_plan.upsample()) {
      std::optional<program_stream::Required<window_stream::TapRows>> window;
      if (S[k].input_plan.upsample_dx()) {
        program_stream::WindowSelectors fields{};
        fields[program_stream::selector_index("prologue")] = 1;
        window_stream::TapRows recipe{{gf.conv_groups(xbw[k]), gf.wp, Grid::narrow(xbw[k]),
                                      program_stream::window_features(fields)},
                                      {window_stream::InputRows{0, cdy[k] / 64, 0}}, 1, 0};
        window = window_stream::require_program(std::move(recipe), program_stream::catalogue());
      }
      auto split = window_stream::require_program(
          window_stream::Split{gf.B, gf.wp, Grid::bw(cw[k]) / 64, gf.H}, program_stream::catalogue());
      upsample_recipes[k] = UpsampleRecipe{std::move(window), std::move(split), Grid::blocks(cw[k])};
    }
    transposed_splits[k].reset();
    transposed_phases[k].reset();
    compact_splits[k].reset();
    if (const auto* split = S[k].input_plan.transposed()) {
      if (split->phases) {
        // The phase run (conv3x3w --phase) over dY's full grid: every position
        // of the half-grid rows written, the padding 0 (identity prologue).
        WindowStream s;
        s.groups = gf.B;
        s.wp = gf.wp;
        s.chunks = Grid::bw(cdy[k]) / 64;
        s.in_cin = Grid::bw(cdy[k]);
        s.phase = gf.H;
        transposed_phases[k] = program_stream::Required<WindowStream>{
            s, program_stream::catalogue().select("conv3x3w", s.selectors()).needs};
      } else {
        const auto& outputs = order.at(size_t(split->operands.weight.reader))->out_meta;
        if (cdy_r[k] == 3 && Grid::bw(cdy[k]) == 64 && outputs.size() > 1 && outputs[1].defined &&
            compact_split_fits(gf,g)) {
          compact_splits[k].emplace("compact_phase_split", c10::str("compact_phase_split:b",gf.B,"_h",gf.H,"_w",gf.W),
                                    c10::str("--batch ",gf.B," --height ",gf.H," --width ",gf.W), std::nullopt);
        } else {
          transposed_splits[k] = window_stream::require_program(
              window_stream::Split{gf.B, gf.wp, Grid::bw(cdy[k]) / 64, gf.H}, program_stream::catalogue());
        }
      }
    }
  }

  void require_saved_sources(SavedSources& values,size_t consumer,size_t event) const override {
    for (const auto& saved:saved_projections)
      for (const auto* projection:{&saved.gradient,&saved.input,&saved.buffer}) {
        if (!*projection) continue;
        const auto& parent=(*projection)->parent;
        if (const auto* internal=std::get_if<row_declarations::ChannelProjection>(&parent)) {
          if (row_declarations::writer_node(internal->source)<event) values.require(internal->source,consumer);
        } else {
          const auto& boundary=std::get<row_input_projection::Boundary>(parent);
          require_boundary_rows(values,boundary,(*projection)->format.read.parent,consumer,order);
        }
      }
  }
  const row_declarations::Declaration* declared_rows(const row_declarations::Table& values, gradient_source::Read input) const {
    if (input.reader < 0 || input.operand < 0) return nullptr;
    const auto* read = provenance->read(size_t(input.reader), size_t(input.operand));
    const auto writer=read ? row_declarations::writer_rows(values,*provenance,*read) : std::nullopt;
    return writer && row_declarations::same_view(writer->declaration->view,read->view) ? writer->declaration : nullptr;
  }
  std::optional<SavedInputProjection> project_ready_boundary(size_t reader,const step_graph::Read& read) const {
    auto projection=describe_boundary_projection(g,*provenance,order,reader,read);
    if (!projection) return std::nullopt;
    return SavedInputProjection{std::move(projection->parent),std::move(projection->format)};
  }
  template<class Fn> void for_row_boundaries(Fn&& fn) {
    for (auto& saved:saved_projections)
      for (auto* projection:{&saved.gradient,&saved.input,&saved.buffer})
        if (*projection) if (auto* b=std::get_if<row_input_projection::Boundary>(&(*projection)->parent)) fn(*b);
  }
  void rebind_row_versions() override { for_row_boundaries([&](auto& b){ read_boundary_version(b); }); }
  RowRecipe snapshot_row_recipe() override {
    for_row_boundaries([](auto& b){ b.version=unbound_row_stamp(); });
    return row_recipe(*this,&Exec::saved_projections,&Exec::epilogue_windows,&Exec::field_rows_sources,
        &Exec::raw_rows_sources,&Exec::canonical_rows_sources);
  }
  void plan_row_handoffs(const row_declarations::Table& values) override {
    for (size_t k=0;k<n_st;++k) {
      saved_projections[k]={};
      if (!S[k].mask || !S[k].mask->log_sigmoid()) continue;
      auto project=[&](gradient_source::Read source)->std::optional<SavedInputProjection> {
        const auto* read=provenance->read(size_t(source.reader),size_t(source.operand));
        if (!read) return std::nullopt;
        auto plan=row_input_projection::project_input_rows(values,*provenance,*read,g.conv_groups(128),program_stream::catalogue());
        if (!plan) return project_ready_boundary(size_t(source.reader),*read);
        row_input_projection::Read logical{*read,plan->source.parent.view,plan->source.first,plan->source.channels};
        return SavedInputProjection{std::move(plan->source),describe_projection(std::move(logical),g)};
      };
      if (copy_gradient(k) && S[k].input_plan.gradient)
        saved_projections[k].gradient=project(S[k].input_plan.tensors.at(*S[k].input_plan.gradient));
      saved_projections[k].input=project(S[k].mask->read());
      saved_projections[k].buffer=project(S[k].mask->buffer_read().value());
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!stage_handlers[k]->epilogue || !internal_inputs_declared[k] || !S[k].mask) continue;
      // Two independent saved layouts bind at preparation. A primary-only
      // declaration cannot supply the second value's stride or ownership.
      if (S[k].mask->log_sigmoid()) continue;
      const auto* mask = declared_rows(values, S[k].mask->read());
      if (!mask) continue;
      const row_declarations::Declaration* dot = nullptr;
      if (S[k].consumer >= 0) {
        dot = declared_rows(values, {int(S.at(size_t(S[k].consumer)).node), 1});
        if (!dot) continue;
      }
      const auto layout = row_declarations::epilogue_layout(*mask, dot, {g.wp, g.m_total, cw[k], g.read_rows, 0});
      if (!layout) continue;
      StreamList descriptors;
      add_stream(descriptors, describe_window(k, layout->mask_stride, layout->dot_stride));
      epilogue_windows[k] = EpilogueWindow{*layout, std::move(descriptors.at(0))};
    }
    declare_state_rows_reads();
    for(size_t k=0;k<n_st;++k) {
      canonical_rows_sources[k].clear();
      for(const auto argument:S[k].input_plan.tensors) {
        if(argument.reader<0 || argument.operand<0)continue;
        const auto* read=provenance->read(size_t(argument.reader),size_t(argument.operand));
        const auto* canonical=read?values.canonical(*provenance,*read):nullptr;
        if(!canonical || read->view.sizes.size()!=4 || read->view.sizes[0]!=g.B ||
            read->view.sizes[2]!=g.H || read->view.sizes[3]!=g.W ||
            canonical->view.dtype!="BFloat16" || canonical->view.offset || !step_graph::contiguous(canonical->view))continue;
        const auto channels=read->view.sizes[1];
        try {
          const auto output=g.output_plan(g.m_total,channels);
          auto copy=canonical_raster::plan(read->view,canonical->bytes,output.rows);
          canonical_rows_sources[k].push_back({argument,*read,std::move(copy),{},{},{},0});
        } catch(const std::invalid_argument&) {} catch(const std::overflow_error&) {}
      }
    }
    declare_program_schedule();
  }

  void declare_values(row_declarations::Table& values) const override {
    for (size_t k = 0; k < n_st; ++k) {
      if (std::holds_alternative<backward_results::NoNode>(S[k].results.publication)) continue;
      const auto view = output_view(S[k].node, 0);
      const auto& output = output_plans[k];
      const auto event = size_t(S[k].node);
      if (std::holds_alternative<backward_results::OutRows>(S[k].results.publication)) {
        const auto& meta = order.at(event)->out_meta;
        if (meta.size() != 1 || meta[0].alias_arg < 0) continue;
        const auto argument = size_t(meta[0].alias_arg);
        const auto target = output_view(event, 0, argument);
        if (!target || target->offset || !step_graph::contiguous(*target) ||
            target->sizes != std::vector<int64_t>{g.B,cw_r[k],g.H,g.W}) continue;
        for (const auto& write : provenance->writes.at(event)) {
          const auto* alias = std::get_if<step_graph::AliasedOutput>(&write.origin);
          if (alias && alias->index == 0 && alias->argument.index == argument && alias->argument.elements.empty() &&
              row_declarations::same_view(*target,write.view)) {
            values.declare_written(*provenance,event,{write.view,
                {event,output.rows,output.blocks,forward_row_values::Identity{}}});
            break;
          }
        }
      } else if (view) values.declare({event, 0}, {*view,
          {event, output.rows, output.blocks, forward_row_values::Identity{}}});
    }
  }

  bool prepare_data() { return prepare(); }
  void lower() { lower_inputs(); streams(); }
  // Backward prerequisites are already stages of its main joined stream.
  bool run_prerequisites() { return true; }

  void dispatch() {
    for (const auto& carry : epilogue_carry) if (carry) {
      auto* allocation = allocation_from_tensor(carry->storage);
      TORCH_CHECK(allocation && allocation_matches(carry->stamp, *allocation), "stale epilogue C carry at dispatch");
    }
    ExecBase::dispatch();
    // Joined dispatch is synchronous. No published result references carry.
    for (auto& carry : epilogue_carry) carry.reset();
  }

  bool run() override {
    try {
      return execution_pipeline::run(*this);
    } catch (const SourceRegionOverflow& error) {
      return skip(error.what());
    }
  }

  DeferredNode& node(size_t k) const { return *order[S[k].node]; }
  // A stage's tensor on this grid: its node's input 1 (an act backward's /
  // BatchNorm backward's x, a conv backward's input), an Up stage's result.
  std::vector<int64_t> dims(size_t k) {
    if (S[k].input_plan.upsample_stage()) return node(k).out_meta[0].sizes;
    const auto* t = tensor_arg(node(k), 1);
    return t ? t->sizes().vec() : std::vector<int64_t>{};
  }
  std::optional<Rows> rows_block(const XdnaConvRows& r, int64_t c, int64_t b) {
    const bool wide = r.row_stride >= c;
    auto t = g.npu_rows(r, c, 0, wide ? 0 : b);
    if (!t) return std::nullopt;
    if (wide) t->off += static_cast<uint64_t>(b) * 128 * 2;
    return Rows{*t, wide ? r.row_stride : 128};
  }
  const at::Tensor& planned_tensor(gradient_source::Read read) const {
    TORCH_CHECK(read.reader >= 0 && size_t(read.reader) < order.size() && read.operand >= 0,
                "backward operand has an invalid graph read");
    const auto* tensor = tensor_arg(*order[size_t(read.reader)], size_t(read.operand));
    TORCH_CHECK(tensor, "backward operand has no tensor: argument ", read.operand, " of ", order[size_t(read.reader)]->op.schema().operator_name());
    return *tensor;
  }
  // A stage's output block b.
  Rows out_block(const std::vector<std::shared_ptr<Conv3x3wPacked>>& out, size_t l, int64_t b) {
    return Rows{g.block(out[l], cw[l], b), Grid::bw(cw[l])};
  }
  // An outside gradient's rows: NPU rows of this grid (a channel slice of
  // them too: a cat's backward), else host rows of it.
  // TODO: one host pack per tensor (plain, a lazy pointwise, rows of another
  // layout: the per-op path's strips, W > 64); gone once its producer is a
  // chain stage.
  // A conv's NPU rows hold its border outputs in their padding rows
  // (XdnaConvRows): only a window input with a prologue (which zeroes them)
  // reads them directly; any other read takes host rows (zero padding). A
  // direct read without the prologue gave a 3x3 dX conv those border values
  // as its neighbours (run_conv_prologue: n0.bias 16 % off fp32 instead of
  // 6 %). TODO: zero the padding in the plan (the reading input's prologue,
  // or a producer that publishes zero-padded rows), so these reads need no
  // host pack.
  void declare_state_rows_reads() {
    for (size_t k=0;k<n_st;++k) {
      auto& sources=field_rows_sources[k];
      sources.clear();raw_rows_sources[k].clear();
      if (!std::holds_alternative<backward_inputs::Window>(S[k].input_plan.recipe)) continue;
      auto reads=S[k].input_plan.tensors;
      if (S[k].mask && stage_handlers[k]->epilogue) {
        reads.push_back(S[k].mask->read());
        if (const auto buffer=S[k].mask->buffer_read()) reads.push_back(*buffer);
      }
      for (const auto argument:reads) {
        if (std::any_of(sources.begin(),sources.end(),[&](const auto& source) {
              return source.argument.reader==argument.reader && source.argument.operand==argument.operand;
            })) continue;
        const auto* tensor=tensor_arg(*order.at(size_t(argument.reader)),size_t(argument.operand));
        if (!tensor) continue;
        const auto* read=provenance->read(size_t(argument.reader),size_t(argument.operand));
        TORCH_CHECK(read,"backward field has no declared tensor read");
        if (auto declared=describe_state_rows_read(g,*provenance,order,*read,*tensor,StateRowsMode::Raw))
          sources.push_back({argument,std::move(*declared),std::nullopt});
        else if(auto raw=describe_raw_rows_read(g,*provenance,order,*read))
          if(std::none_of(raw_rows_sources[k].begin(),raw_rows_sources[k].end(),[&](const auto& previous) {
            return previous.first.reader==argument.reader && previous.first.operand==argument.operand;
          })) raw_rows_sources[k].push_back({argument,RawRowsSource{std::move(*raw),std::nullopt}});
      }
    }
  }
  bool sources_ready() const override {
    for(const auto& stage:canonical_rows_sources)for(const auto& source:stage)
      if(producer_fell_back(source.read))return skip("backward canonical source producer fell back");
    return true;
  }
  std::shared_ptr<XdnaConvRows> prepare_field_rows(size_t k,gradient_source::Read argument,const at::Tensor& tensor) {
    for(auto& source:canonical_rows_sources[k]) {
      if(source.argument.reader!=argument.reader || source.argument.operand!=argument.operand)continue;
      auto* allocation=allocation_from_tensor(tensor);
      TORCH_CHECK(source.read.producer && order.at(*source.read.producer)->done && tensor_view_matches(tensor,source.read.view) &&
          !tensor.is_neg() && !tensor.is_conj() && tensor.storage().nbytes()==source.copy.source_bytes &&
          allocation->bo && allocation->bytes>=source.copy.source_bytes && allocation->coherency==XdnaCoherency::DeviceDirty &&
          !allocation->pending_value.load(std::memory_order_acquire),"backward canonical source changed");
      {std::lock_guard<std::mutex> lock(allocation->pending_mutex);
        TORCH_CHECK(!allocation->pending_host_write,"backward canonical source has pending host work");}
      {std::lock_guard<std::mutex> lock(allocation->virtual_mutex);
        TORCH_CHECK(!allocation->virtual_value,"backward canonical source has noncanonical layout");}
      if(!source.rows) {
        source.tensor=tensor;source.stamp=allocation_stamp(*allocation);
        source.rows=acquire_npu_out(source.copy.target_bytes);
        std::memset(source.rows->ptr,0,source.rows->bytes);sync(source.rows);
      } else TORCH_CHECK(source.stamp && allocation_matches(source.stamp,*allocation),"backward canonical source changed");
      auto rows=g.row_value(source.rows,tensor.size(1),0,true);rows->zero_channels=true;
      return rows;
    }
    for(auto& [read,source]:raw_rows_sources[k]) {
      if(read.reader!=argument.reader || read.operand!=argument.operand) continue;
      source.prepare(tensor,g,tensor.size(1),order,read_event);
      auto rows=g.row_value(source.prepared->rows,tensor.size(1),Grid::bw(tensor.size(1)),true);
      rows->zero_channels=true;
      return rows;
    }
    for (auto& source:field_rows_sources[k]) {
      if (source.argument.reader!=argument.reader || source.argument.operand!=argument.operand) continue;
      if (auto operand=borrow_state_rows_read(source.declaration,tensor)) {
        if (!source.prepared) source.prepared.emplace(std::move(*operand),g,tensor.size(1));
        // A private producer slot in this submission, not a ready sidecar on
        // the logical tensor. The declared prefix completes before its reader.
        auto rows=g.row_value(source.prepared->rows,tensor.size(1),Grid::bw(tensor.size(1)),true);
        rows->zero_channels=true;
        return rows;
      }
      break;
    }
    return {};
  }
  std::shared_ptr<XdnaConvRows> prepare_tensor_rows(size_t k,size_t value,const at::Tensor& tensor,int64_t channels,bool zeroes_padding) {
    if (auto rows=prepare_field_rows(k,S[k].input_plan.tensors.at(value),tensor)) return rows;
    return grad_rows(k,tensor,channels,zeroes_padding);
  }
  std::shared_ptr<XdnaConvRows> grad_rows(size_t k, const at::Tensor& t, int64_t c, bool zeroes_padding) {
    auto op = rows_operand(t);
    if (lazy_debug()) {
      std::shared_ptr<XdnaVirtualValue> value;
      if (is_xdna(t)) {
        if (auto* allocation=xdna_allocation_of(t.storage().unsafeGetStorageImpl())) {
          std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
          value=allocation->virtual_value;
        }
      }
      const auto* segment=value ? single_segment(value.get()) : nullptr;
      bool source_rows=false;
      if (segment && segment->source.defined() && is_xdna(segment->source)) {
        if (auto* allocation=xdna_allocation_of(segment->source.storage().unsafeGetStorageImpl())) {
          std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
          source_rows=allocation->virtual_value && bool(allocation->virtual_value->rows);
        }
      }
      const char* reason = op ? "none" :
          t.scalar_type()!=at::kBFloat16 || t.dim()!=4 || t.numel()==0 ? "dtype/rank/empty" :
          !t.is_contiguous() ? "noncontiguous-or-slice" : !value ? "no-virtual-value" :
          t.sizes()!=c10::IntArrayRef(value->sizes) || t.strides()!=c10::IntArrayRef(value->strides) ||
              t.storage_offset()!=value->storage_offset ? "view-mismatch" :
          !value->rows && !segment ? "no-rows-or-single-segment" :
          segment && (!segment->source.defined() || !segment->source.is_contiguous() ||
              segment->source.sizes()!=t.sizes()) ? "segment-view" :
          segment && !source_rows ? "segment-source-has-no-rows" : "slice-or-rows-unavailable";
      const bool admission=op && op->rows && op->rows->npu && bool(g.row_offset(*op->rows,c));
      std::fprintf(stderr, "lazy grad_rows #%lu operand=%d reason=%s prologue=%d npu_rows=%d segment=%d "
                   "read_sizes=%s read_strides=%s read_offset=%lld virtual_sizes=%s virtual_strides=%s virtual_offset=%lld "
                   "virtual_rows=%d source_rows=%d\n",
                   (unsigned long)node(k).seq, int(bool(op)), reason, int(zeroes_padding), int(admission),
                   int(op && op->seg), c10::str(t.sizes()).c_str(), c10::str(t.strides()).c_str(),
                   (long long)t.storage_offset(), value ? c10::str(c10::IntArrayRef(value->sizes)).c_str() : "none",
                   value ? c10::str(c10::IntArrayRef(value->strides)).c_str() : "none", value ? (long long)value->storage_offset : -1LL,
                   int(value && value->rows), int(source_rows));
    }
    std::shared_ptr<XdnaConvRows> r;
    if (zeroes_padding && op && !op->seg && g.npu_rows(*op->rows, c)) {
      r = op->rows;
    } else {
      const at::Tensor src = t.contiguous();
      ensure_host_current(src);
      r = host_rows(src, g.wp, g.m_total, R::ceil_div(g.read_rows, R::kGroupOutRows), Grid::pad(t.size(1)));
      flush_for_npu_read(*r->npu, "conv chain input");
    }
    host.keep.push_back(r);
    return r;
  }
  // Whether stage k's window input reading tensor value `value` applies a
  // prologue (zeroes the padding rows); false when no window input reads it.
  bool tensor_read_zeroes_padding(size_t k, size_t value) const {
    const auto* window = std::get_if<backward_inputs::Window>(&S[k].input_plan.recipe);
    if (!window) return false;
    for (const auto& input : *window) {
      if (const auto* dense = std::get_if<backward_inputs::Dense>(&input)) {
        if (dense->tensor && dense->tensor->value == value) return dense->prologue;
      } else {
        const auto& identity = std::get<backward_inputs::Identity>(input);
        const auto* tensor = std::get_if<backward_inputs::Tensor>(&identity.source);
        if (tensor && tensor->value == value) return identity.prologue;
      }
    }
    return false;
  }
  // Its row stride as a stage reads it (rows_block).
  static int64_t rows_rs(const XdnaConvRows& r, int64_t c) { return r.row_stride >= c ? r.row_stride : int64_t(128); }
  window_inputs::Source tensor_source(std::shared_ptr<XdnaConvRows>& slot) {
    const size_t value = tensor_values.size();
    tensor_values.push_back(window_inputs::value_slot(slot));
    return window_inputs::TensorRows{value};
  }
  window_inputs::Source buffer_source(std::shared_ptr<Conv3x3wPacked>& slot,
                                      std::optional<int64_t> block_channels = {}) {
    const size_t value = buffer_values.size();
    buffer_values.push_back({window_inputs::value_slot(slot), block_channels});
    return window_inputs::BufferRows{value};
  }
  void declare_window_inputs(size_t k) {
    using namespace window_inputs;
    const auto& recipe = S[k].input_plan.recipe;
    if (S[k].input_plan.upsample_stage()) return;  // Its per-block controller binds split rows directly.
    if (S[k].input_plan.transposed()) {
      prerequisite_input[k] = buffer_source(dxt_rows[k]);
      return;
    }
    const int64_t c = cw[k], cb = Grid::bw(c);
    for (const auto& input : std::get<backward_inputs::Window>(recipe)) {
      if (const auto* dense = std::get_if<backward_inputs::Dense>(&input)) {
        if (dense->tensor) {  // a finished gradient: its rows, one source per dY block
          auto& slot = tensor_rows[k].at(dense->tensor->value);
          TORCH_CHECK(slot, "backward dense tensor input is not prepared");
          auto source = std::get<window_inputs::TensorRows>(tensor_source(slot));
          // Bound: one dense input view per dY channel block; binding
          // views for one replayed stream, no streams.
          for (int64_t block = 0; block < Grid::blocks(cdy[k]); ++block) {
            source.dense_block = block;
            inputs[k].push_back({source, Grid::bw(cdy[k]) / 64, rows_rs(*slot, cdy[k]), Weights::Dense, dense->prologue});
          }
          continue;
        }
        // Bound: one stage input per dY channel block; binding views for
        // one replayed stream, no streams.
        for (int64_t block = 0; block < Grid::blocks(cdy[k]); ++block)
          inputs[k].push_back({StageRows{dense->stage, block, false}, Grid::bw(cdy[k]) / 64,
                               Grid::bw(cdy[k]), Weights::Dense, dense->prologue});
        continue;
      }
      const auto& identity = std::get<backward_inputs::Identity>(input);
      std::optional<Source> source;
      int64_t stride = cb, phases = 1;
      if (const auto* rows = std::get_if<backward_inputs::StageRows>(&identity.source)) {
        source = StageRows{rows->stage, rows->channel / 128, true};
        stride = Grid::bw(cw[identity.width_stage]);
      } else if (const auto* tensor = std::get_if<backward_inputs::Tensor>(&identity.source)) {
        auto& slot = tensor_rows[k].at(tensor->value);
        TORCH_CHECK(slot, "backward tensor input is not prepared");
        source = tensor_source(slot);
        stride = rows_rs(*slot, c);
      } else if (std::holds_alternative<backward_inputs::Merged>(identity.source)) {
        source = buffer_source(merged[k], c);
      } else {
        source = buffer_source(up_rows[k]);
        phases = 4;
      }
      inputs[k].push_back({*source, phases * cb / 64, phases * stride, Weights::Identity, identity.prologue});
    }
  }
  void declare_internal_window_inputs() {
    for (size_t k = 0; k < n_st; ++k) {
      if (const auto* window = std::get_if<backward_inputs::Window>(&S[k].input_plan.recipe)) {
        const bool needs_tensor_rows = std::any_of(window->begin(), window->end(), [](const auto& input) {
          if (const auto* dense = std::get_if<backward_inputs::Dense>(&input)) return dense->tensor.has_value();
          const auto* identity = std::get_if<backward_inputs::Identity>(&input);
          return identity && std::holds_alternative<backward_inputs::Tensor>(identity->source);
        });
        if (needs_tensor_rows) continue;
      }
      declare_window_inputs(k);
      internal_inputs_declared[k] = true;
    }
  }
  void lower_inputs() {
    for (size_t k = 0; k < n_st; ++k) {
      if (!internal_inputs_declared[k]) declare_window_inputs(k);
      else if (!inputs[k].empty() || prerequisite_input[k])
        g_declared_backward_inputs.fetch_add(1, std::memory_order_relaxed);
    }
  }
  std::optional<Rows> source_rows(size_t k, const window_inputs::Source& source, int64_t block, int64_t row_stride) {
    if (const auto* rows = std::get_if<window_inputs::StageRows>(&source))
      return out_block(out, rows->stage, rows->block + (rows->follows_output_block ? block : 0));
    if (const auto* rows = std::get_if<window_inputs::TensorRows>(&source))
      return rows->dense_block ? rows_block(*window_inputs::bound_value(tensor_values.at(rows->value)), cdy[k], *rows->dense_block)
                               : rows_block(*window_inputs::bound_value(tensor_values.at(rows->value)), cw[k], block);
    const auto& value = buffer_values.at(std::get<window_inputs::BufferRows>(source).value);
    const auto& buffer = window_inputs::bound_value(value.slot);
    const auto target = value.block_channels ? g.block(buffer, *value.block_channels, block) : Target{buffer->bo, 0};
    return Rows{target, row_stride};
  }

  // FromDx2 of a 4x4 conv (its phases all of class 4).
  bool dx_k4(size_t k) {
    const auto* phase = S[k].input_plan.phase();
    return phase && phase->kernel == 4;
  }
  static std::vector<Pool3Term> pool3_terms(int a, int b) {
    std::vector<std::pair<int, int>> ra = a ? std::vector<std::pair<int, int>>{{2, 0}, {0, 1}} : std::vector<std::pair<int, int>>{{1, 0}};
    std::vector<std::pair<int, int>> rb = b ? std::vector<std::pair<int, int>>{{2, 0}, {0, 1}} : std::vector<std::pair<int, int>>{{1, 0}};
    std::vector<Pool3Term> v;
    for (auto [ky, dy] : ra)
      for (auto [kx, dx] : rb) v.push_back({3 * ky + kx, dy, dx});
    return v;
  }
  // A phase conv's input: dY's buffers (+ dY2's for phase 0) as (chunks, rs).
  void emit_phase_windows(size_t k) {
    const auto& plan = phase_recipes.at(k).value();
    window_stream::InputLayouts inputs{};
    inputs[0] = {pdx[k].dy.rs, pdx[k].dy.at.size()};
    inputs[1] = {pdx[k].dy2.rs, pdx[k].dy2.at.size()};
    pre_stream[k] = stream.size();
    // Four phase passes and one merge per op (replayed or direct): the
    // phases use different tap classes (a constant four), the block walk
    // lives in the banked templates. The merge reuses the declared
    // template. No per-block fan-out.
    if (plan.blocks >= 2) {
      for (const auto& window : plan.windows) {
        auto replay = window_stream::describe(window.recipe, inputs);
        replay.block_replay = plan.blocks;
        add_stream(stream, replay);
      }
      auto merge = plan.merge_descriptor;
      merge.block_replay = plan.blocks;
      add_stream(stream, merge);
      return;
    }
    for (const auto& window : plan.windows) add_stream(stream, window_stream::describe(window.recipe, inputs));
    stream.push_back(plan.merge);
  }
  void emit_pool_windows(size_t k) {
    const auto& plan = pool_recipes.at(k).value();
    window_stream::InputLayouts inputs{};
    // Each select reads one 128-channel block of dY (prepare_pool).
    inputs[0] = {pdx[k].dy.rs, 1};
    const auto epilogue = window_stream::bind_epilogue(plan.select.recipe.matrix, pidx_rows[k].value().rs, 0);
    const auto select = window_stream::describe(plan.select.recipe, inputs, epilogue);
    pre_stream[k] = stream.size();
    // Pool3 is one block: straight-line selects, sums and merge (constant).
    // A 2x2 pool replays four phase selects and one merge per block;
    // selections are the four phases, and it has no sums. No per-block fan-out.
    if (plan.blocks < 2) {
      for (int64_t index = 0; index < plan.selections; ++index) add_stream(stream, select);
      for (const auto& sum : plan.sums) add_stream(stream, window_stream::describe(sum.recipe, inputs));
      stream.push_back(plan.merge);
      return;
    }
    for (int64_t index = 0; index < plan.selections; ++index) {
      auto replay = select;
      replay.block_replay = plan.blocks;
      add_stream(stream, replay);
    }
    for (const auto& sum : plan.sums) {
      auto replay = window_stream::describe(sum.recipe, inputs);
      replay.block_replay = plan.blocks;
      add_stream(stream, replay);
    }
    auto merge = plan.merge_descriptor;
    merge.block_replay = plan.blocks;
    add_stream(stream, merge);
  }
  void emit_up_dx(size_t k) {
    const auto& window = upsample_recipes.at(k).value().window.value();
    window_stream::InputLayouts inputs{};
    inputs[0] = {up_dy[k].rs, up_dy[k].at.size()};
    add_stream(stream, window_stream::describe(window.recipe, inputs));
  }
  void emit_split(const program_stream::Required<window_stream::Split>& declared, int64_t stride) {
    add_stream(stream, window_stream::describe(declared.recipe, stride));
  }

  // Per stage variant (Epi mask and rows, FromOutside, the block stages,
  // BatchNorm, Up, FromUp, FromPool, FromDxT, FromDx2): its parts of the
  // phases below, which dispatch on the variant.
  // --- epi ---
  bool prepare_extra(size_t k) {
    const auto& plan = S[k].input_plan;
    for (size_t value = 0; value < plan.tensors.size(); ++value) {
      if (plan.gradient && value == *plan.gradient) continue;
      const auto read = plan.tensors[value];
      const at::Tensor* tensor = tensor_arg(*order[size_t(read.reader)], size_t(read.operand));
      if (!tensor) return skip("a gradient add without an outside operand");
      tensor_rows[k][value] = prepare_tensor_rows(k,value,*tensor,cw[k],tensor_read_zeroes_padding(k,value));
    }
    return true;
  }

  bool prepare_saved_projection(SavedInputProjection& projection,const at::Tensor& tensor) {
    const auto& read=projection.format.read;
    if (tensor.is_neg() || tensor.is_conj() || !tensor_view_matches(tensor,read.value.view)) return false;
    const auto source=row_input_projection::reference(projection.parent);
    const auto* publication=saved_sources ? saved_sources->find(source) : nullptr;
    const auto* rows=publication ? std::get_if<PublishedRowSource>(publication) : nullptr;
    if (!rows || !row_declarations::same_view(rows->view,read.parent)) return false;
    const int64_t channels=row_input_projection::physical_channels(projection.parent);
    auto parent=published_row_targets(tensor,g,channels,*rows,host.keep);
    return parent && bind_projection_input(projection.format,std::move(*parent));
  }
  bool prepare_epi_rows(size_t k) {
    // Bound: one mask view per 128-channel output block; binding views
    // for one replayed stream, no streams.
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
      std::optional<Rows> m;
      if (const auto& projection=saved_projections[k].input) {
        if (size_t(ob)>=projection->format.tiles.size()) return skip("a saved input projection missing its channel plane");
        m=Rows{g.block(projection->format.rows,projection->format.width(),ob),128};
      } else m=rows_block(*mask[k],cw[k],ob);
      if (!m) return skip("an activation input not in NPU rows");
      mrows[k].push_back(*m);
      if (auto& saved=saved_buffers[k]) {
        auto block=std::visit([&](const auto& source)->std::optional<Rows> {
          if constexpr (std::is_same_v<std::decay_t<decltype(source)>,std::shared_ptr<XdnaConvRows>>)
            return rows_block(*source,cw[k],ob);
          else return size_t(ob)<source.get().tiles.size()
              ? std::optional<Rows>{Rows{g.block(source.get().rows,source.get().width(),ob),128}} : std::nullopt;
        },saved->value);
        if (!block) return skip("a log-sigmoid buffer not in NPU rows");
        saved->blocks.push_back(*block);
      }
      if (dot[k]) {
        auto d = rows_block(*dot[k], cw[k], ob);
        if (!d) return skip("a BatchNorm input not in NPU rows");
        drows[k].push_back(*d);
      }
    }
    return true;
  }

  // xt as one pending per-channel pointwise (want: its act) of an equally
  // shaped contiguous bf16 source the host holds (no lazy value, no rows).
  static std::optional<XdnaLazySegment> host_source_segment(const at::Tensor& xt, XdnaAct want) {
    const auto value = virtual_value_of(xt);
    const auto* seg = single_segment(value.get());
    if (!seg || !seg->source.defined() || seg->act != want || seg->source.sizes() != xt.sizes() ||
        seg->source.scalar_type() != at::ScalarType::BFloat16 || !seg->source.is_contiguous() ||
        virtual_value_of(seg->source) || rows_of(seg->source))
      return std::nullopt;
    ensure_host_current(seg->source);
    return *seg;  // a copy: value owns the segment
  }
  bool prepare_epi_mask(size_t k) {
    // LeakyReLU's backward reads the activation's input, ReLU's its result
    // (threshold_backward): its record ends with the ReLU, and result > 0
    // exactly where input > 0, so the mask is the same.
    TORCH_CHECK(S[k].mask, "backward epilogue has no selected mask");
    const auto& declaration = *S[k].mask;
    const bool relu = declaration.relu();
    const auto& xt = planned_tensor(declaration.read());
    if (declaration.tagged()) {
      // Both operands retain their own rows, strides and owners. A saved
      // buffer is never replaced by X or by a recomputed exponential.
      auto prepare_saved=[&](gradient_source::Read read,const at::Tensor& value)->std::shared_ptr<XdnaConvRows> {
        if (auto rows=prepare_field_rows(k,read,value)) return rows;
        const auto source=rows_operand(value,false);
        if (source && !source->seg && g.npu_rows(*source->rows,cw[k])) return source->rows;
        if (!virtual_value_of(value) && value.is_contiguous()) {
          auto rows=host_rows(value,g.wp,g.m_total,R::ceil_div(g.read_rows,R::kGroupOutRows),Grid::pad(value.size(1)));
          flush_for_npu_read(*rows->npu,"unary backward saved value");
          host.keep.push_back(rows);
          return rows;
        }
        return {};
      };
      if (saved_projections[k].input) {
        if (!prepare_saved_projection(*saved_projections[k].input,xt)) return skip("a projected saved input without its exact published parent");
      } else {
        mask[k]=prepare_saved(declaration.read(),xt);
        if (!mask[k]) return skip("a unary backward's saved input in another lazy form");
      }
      if (const auto read=declaration.buffer_read()) {
        const auto& buffer=planned_tensor(*read);
        if (auto& projection=saved_projections[k].buffer) {
          if (!prepare_saved_projection(*projection,buffer)) return skip("a projected saved buffer without its exact published parent");
          saved_buffers[k]=SavedBufferRows{std::ref(projection->format),{}};
        } else {
          auto rows=prepare_saved(*read,buffer);
          if (!rows) return skip("a log-sigmoid buffer in another lazy form");
          saved_buffers[k]=SavedBufferRows{std::move(rows),{}};
        }
      }
      return S[k].consumer < 0 || skip("a BatchNorm backward of a unary backward");
    }
    auto field=prepare_field_rows(k,declaration.read(),xt);
    const auto m=field ? std::optional<RowsOperand>{RowsOperand{std::move(field),nullptr,{}}} : rows_operand(xt,false);
    const XdnaAct want = relu ? XdnaAct::Relu : XdnaAct::None;
    // Rows of another layout without a pending pointwise (the per-op path's
    // strips, W > 64): through host rows.  TODO: one host pack, gone once
    // their producer is a chain stage.
    const bool other = m && !m->seg && !relu && !g.npu_rows(*m->rows, cw[k]);
    if (other) ensure_host_current(xt);
    if (m && !other) {
      // A ReLU result as plain rows (an activation copy stage wrote them for
      // a dW) is its own mask: result > 0 exactly where input > 0.
      const bool written = relu && !m->seg && m->rows->zero_padding;
      if (!g.npu_rows(*m->rows, cw[k]) || (relu && !m->seg && !written) ||
          (m->seg && (m->seg->up != 1 || m->seg->act != want))) {
        return skip("an activation input not in NPU rows");
      }
      mask[k] = m->rows;
    } else if (other || (!virtual_value_of(xt) && xt.is_contiguous())) {
      // Written out already (a host reader, e.g. the loss read the net's
      // output): its sign is the mask, read from host rows of it.
      mask[k] = host_rows(xt, g.wp, g.m_total, R::ceil_div(g.read_rows, R::kGroupOutRows), Grid::pad(xt.size(1)));
      flush_for_npu_read(*mask[k]->npu, "conv chain mask");
      host.keep.push_back(mask[k]);
    } else if (const auto hs = host_source_segment(xt, want)) {
      // A pending BatchNorm / act over a source the host wrote out (its rows
      // dropped: unet's upsample and cat read the conv output on the host):
      // host rows of the source, the segment applied as for NPU rows.
      // TODO: one host pack; gone once upsample / cat read rows (their
      // conv output keeps its rows).
      mask[k] = host_rows(hs->source, g.wp, g.m_total, R::ceil_div(g.read_rows, R::kGroupOutRows),
                          Grid::pad(hs->source.size(1)));
      flush_for_npu_read(*mask[k]->npu, "conv chain mask source");
      if (lazy_debug()) std::fprintf(stderr, "lazy mask from a host source: %s\n", c10::str(xt.sizes()).c_str());
      host.keep.push_back(mask[k]);
      epi[k] = *hs;
      epi[k].act = relu ? XdnaAct::Relu : XdnaAct::Leaky;
      epi[k].slope = declaration.slope();
      if (S[k].consumer >= 0) {
        // The BatchNorm's input is that source (z): the mask rows serve it.
        const auto& zt = *tensor_arg(node(size_t(S[k].consumer)), 1);
        if (zt.is_alias_of(hs->source)) {
          bn_input[size_t(S[k].consumer)] = mask[k];
        } else {
          auto z = rows_of(zt);
          if (!z || !g.npu_rows(*z, cw[k])) return skip("a BatchNorm input not in NPU rows");
          dot[k] = z;
        }
      }
      return true;
    } else {
      if (lazy_debug()) {
        const auto v = virtual_value_of(xt);
        const auto* first = v && !v->segments.empty() ? &v->segments.front() : nullptr;
        std::fprintf(stderr, "lazy activation input: segments %zu rows %d composite %d contiguous %d "
                     "source rows %d sizes %s\n", v ? v->segments.size() : 0, v && v->rows ? 1 : 0,
                     v ? int(v->composite) : -1, int(xt.is_contiguous()),
                     first && first->source.defined() && rows_of(first->source) ? 1 : 0, c10::str(xt.sizes()).c_str());
        // The flush node that returned the segment's source.
        if (first && first->source.defined())
          for (const auto& o : order)
            for (const auto& w : o->outputs)
              if (auto st = w.lock(); st && st.get() == first->source.storage().unsafeGetStorageImpl())
                std::fprintf(stderr, "lazy activation input source: #%llu %s done %d\n", (unsigned long long)o->seq,
                             o->op.operator_name().name.c_str(), int(o->done));
      }
      return skip("an activation input in another lazy form");
    }
    epi[k] = m && m->seg && !other ? *m->seg : XdnaLazySegment();
    epi[k].act = relu ? XdnaAct::Relu : XdnaAct::Leaky;
    // A coefficient-only pass uses a linear mask over the BatchNorm's z.
    epi[k].slope = declaration.slope();
    if (S[k].consumer >= 0) {
      auto z = rows_of(*tensor_arg(node(size_t(S[k].consumer)), 1));
      if (!z || !g.npu_rows(*z, cw[k])) return skip("a BatchNorm input not in NPU rows");
      if (z->base != mask[k]->base) dot[k] = z;
    }
    return true;
  }

  // --- outside ---
  bool prepare_outside(size_t k) {
    const auto& plan = S[k].input_plan;
    TORCH_CHECK(plan.gradient, "backward stage has no planned gradient read");
    const auto read = plan.tensors.at(*plan.gradient);
    const auto* gt = tensor_arg(*order[size_t(read.reader)], size_t(read.operand));
    if (!gt) {
      if (lazy_debug())
        std::fprintf(stderr, "lazy outside gradient: %s operand %d is not a tensor\n",
                     order[size_t(read.reader)]->op.operator_name().name.c_str(), read.operand);
      return skip("an outside gradient the stages cannot read");
    }
    if (auto& projection=saved_projections[k].gradient) {
      if (!prepare_saved_projection(*projection,*gt))
        return skip("a projected gradient without its exact published parent");
      // This is private format storage, not a new graph output or host value.
      tensor_rows[k][*plan.gradient]=g.row_value(projection->format.rows,cw_r[k],128,true);
      return true;
    }
    // A dense (dX) read takes the conv's dY channels, an identity pass its own.
    const auto* dense = plan.dense();
    tensor_rows[k][*plan.gradient] =
        prepare_tensor_rows(k,*plan.gradient,*gt,dense && dense->tensor ? cdy[k] : cw[k],
                            tensor_read_zeroes_padding(k,*plan.gradient));
    return true;
  }

  // --- stage ---
  bool bind_bn(size_t k) {
    if (const auto& exact = bn_exact_copies[k]) {
      targets.at(exact->stream) = {{0, {{exact->source->bo, 0}}},
          {2, {{exact->padded ? exact->padded->bo : param[k].at(0)->bo, 0}}}};
      if(exact->padded)
        targets.at(exact->stream+1) = {{0, {{exact->padded->bo, 0}}}, {2, {{param[k].at(0)->bo, 0}}}};
    }
    // One coef stream replayed over its blocks (or direct for a single
    // block): block 0 binds directly, every block's views bank through
    // logical regions. No per-block fan-out.
    const int64_t blocks = Grid::blocks(cw[k]);
    const bool replay = blocks >= 2;
    TORCH_CHECK(sk[k].size() == 2, "replayed BN keeps one coef and one sum stream");
    auto& tc = targets[sk[k][0]];
    std::vector<std::vector<Target>> c0_b, c1_b, c2_b, c3_b;
    for (int64_t ob = 0; ob < (replay ? blocks : 1); ++ob) {
      const size_t e = size_t(S[k].src);
      const auto zr = bn_input[k] ? bn_input[k] : rows_of(*tensor_arg(node(k), 1));
      if (!zr) return skip("a BatchNorm input without rows");
      const auto z = rows_block(*zr, cw[k], ob);
      if (!z || z->rs != Grid::bw(cw[k])) return skip("a BatchNorm input of wide rows");  // TODO: a sum source of rs rows
      if (ob == 0) {
        tc[0] = {{sums[e][0]->bo, 0}};
        tc[1] = {{param[k][0]->bo, 0}};
        tc[2] = {{bbuf[k][0]->bo, 0}};
        tc[3] = {{scratch->bo, 0}};
      }
      if (!replay) continue;
      c0_b.push_back({Target{sums[e][size_t(ob)]->bo, 0}});
      c1_b.push_back({Target{param[k][size_t(ob)]->bo, 0}});
      c2_b.push_back({Target{bbuf[k][size_t(ob)]->bo, 0}});
      c3_b.push_back({Target{scratch->bo, 0}});
    }
    if (replay) {
      bank_replay_port(tc, 0, c0_b);
      bank_replay_port(tc, 1, c1_b);
      bank_replay_port(tc, 2, c2_b);
      bank_replay_port(tc, 3, c3_b);
    }
    // A single block binds its sum directly; the narrows below bind for
    // every block count.
    if (blocks < 2) {
      const size_t e = size_t(S[k].src);
      const auto zr = bn_input[k] ? bn_input[k] : rows_of(*tensor_arg(node(k), 1));
      if (!zr) return skip("a BatchNorm input without rows");
      const auto z = rows_block(*zr, cw[k], 0);
      if (!z || z->rs != Grid::bw(cw[k])) return skip("a BatchNorm input of wide rows");
      targets[sk[k].back()][0] = {out_block(out, e, 0).at, z->at};
      targets[sk[k].back()][1] = {{bbuf[k][0]->bo, 0}};
      targets[sk[k].back()][2] = {g.block(out[k], cw[k], 0, true)};
    } else {
      auto& t = targets[sk[k].back()];
      const size_t e = size_t(S[k].src);
      const auto zr = bn_input[k] ? bn_input[k] : rows_of(*tensor_arg(node(k), 1));
      if (!zr) return skip("a BatchNorm input without rows");
      std::vector<std::vector<Target>> x_b, b_b, c_b;
      for (int64_t block = 0; block < blocks; ++block) {
        const size_t b = size_t(block);
        const auto z = rows_block(*zr, cw[k], block);
        if (!z || z->rs != Grid::bw(cw[k])) return skip("a BatchNorm input of wide rows");
        if (block == 0) {
          t[0] = {out_block(out, e, 0).at, z->at};
          t[1] = {{bbuf[k][0]->bo, 0}};
          t[2] = {g.block(out[k], cw[k], 0, true)};
        }
        x_b.push_back({out_block(out, e, block).at, z->at});
        b_b.push_back({Target{bbuf[k][b]->bo, 0}});
        c_b.push_back({g.block(out[k], cw[k], block, true)});
      }
      bank_replay_port(t, 0, x_b);
      bank_replay_port(t, 1, b_b);
      bank_replay_port(t, 2, c_b);
    }
    if (auto& bias = bn_bias[k]) {
      auto* dst = allocation_from_tensor(bias->result);
      auto& s = targets[sk[k].back()];
      auto& f = targets[bias->fold];
      std::vector<std::vector<Target>> partials, output;
      for (int64_t ob = 0; ob < blocks; ++ob) {
        partials.push_back({{bias->partials->bo, size_t(ob)*kSumBytes}});
        output.push_back({{dst->bo, size_t(ob*Grid::bw(cw[k]))*sizeof(uint16_t)}});
      }
      s[4] = f[0] = partials.front();
      // The coefficient reader and the outgoing padding drain must never
      // share the same scratch range in a joined instruction stream.
      f[1] = {{param[k].front()->bo,0}};
      f[2] = output.front();
      f[3] = {{scratch->bo,0}};
      if (replay) {
        bank_replay_port(s,4,partials);
        bank_replay_port(f,0,partials);
        bank_replay_port(f,2,output);
      }
    }
    // The widened read gathers every block through per-block bases of the
    // one sum-B allocation (host_bn); bbuf[k][0] is its first-block view.
    for (const auto& narrow : bn_narrows[k]) {
      const auto* allocation = allocation_from_tensor(bn_results[k][narrow.output - 1]);
      TORCH_CHECK(allocation && allocation->bo && allocation->bytes >= size_t(cw_r[k]) * 2,
                  "BatchNorm gradient has no device allocation");
      const size_t s = narrow.stream_index;
      targets[s] = {{0, {{bbuf[k].at(0)->parent->bo, 0}}}, {2, {{narrow.input->bo, 0}}}};
      targets[s + 1] = {{0, {{narrow.input->bo, 0}}}, {2, {{narrow.output_frame->bo, 0}}}};
      targets[s + 2] = {{0, {{narrow.output_frame->bo, 0}}}, {2, {{allocation->bo, 0}}}};
    }
    return true;
  }

  bool bind_stage(size_t k) {
    // A single block binds directly; a replayed stream binds block 0 and
    // banks every block's views (ports 0-4 as the stage uses them). The
    // template addresses every replayed wave through these regions, so each
    // wave moves identical bytes to identical addresses as the per-block
    // stream it replaces. No per-block fan-out.
    const int64_t blocks = Grid::blocks(cw[k]);
    const bool replay = blocks >= 2;
    TORCH_CHECK(!replay || sk[k].size() == 1, "a replayed dW keeps one stream");
    TORCH_CHECK(!replay || bbuf[k].size() == size_t(blocks),
                "replayed dW coefficients do not match the block walk");
    std::vector<std::vector<Target>> x_b, b_b, c_b, m_b, s_b;
    for (int64_t ob = 0; ob < (replay ? 1 : blocks); ++ob) {
      const size_t s = sk[k][size_t(ob)];
      auto& t = targets[s];
      if (S[k].input_plan.transposed()) {
        // Its four-class controller remains a migration handler, not part
        // of the normal dense/identity input-list conversion yet.
        TORCH_CHECK(prerequisite_input[k], "transposed dX stage has no split input");
        const auto rows = source_rows(k, *prerequisite_input[k], ob, 4 * Grid::bw(cdy[k]));
        t[0].push_back(rows->at);
      } else {
        for (const auto& input : inputs[k]) {
          auto rows = source_rows(k, input.source, ob, input.row_stride);
          if (!rows) return skip("a gradient input not in NPU rows");
          t[0].push_back(rows->at);
        }
      }
      t[1] = {{bbuf[k][size_t(ob)]->bo, 0}};
      t[2] = {compact_sigmoid_output(k) ? Target{out[k]->bo, output_plans[k].lead}
              : g.block(out[k], copy_gradient(k) ? std::max<int64_t>(128,cw[k]) : cw[k], ob, true)};
      if (const auto it = epilogue_carry_values.find(s); it != epilogue_carry_values.end()) {
        auto& carry = epilogue_carry[k];
        if (!carry) {
          auto storage = xdna_empty_like_shape({c10::SymInt(it->second)}, at::kBFloat16);
          prepare_npu_output(storage);
          carry.emplace(EpilogueCarry{storage, allocation_stamp(*allocation_from_tensor(storage))});
        }
        auto* allocation = allocation_from_tensor(carry->storage);
        TORCH_CHECK(allocation && allocation_matches(carry->stamp, *allocation) && carry->storage.numel() == it->second,
                    "stale epilogue C carry binding");
        t[2].push_back({allocation->bo, 0});
      }
      if (!stage_handlers[k]->epilogue) continue;
      t[3] = {mrows[k][size_t(ob)].at};  // the mask's rows, or a unary backward's saved output
      if (unary_backward(k)) {
        if (saved_buffers[k]) t[3].push_back(saved_buffers[k]->blocks.at(size_t(ob)).at);
        continue;
      }
      if (dot[k]) t[3].push_back(drows[k][size_t(ob)].at);
      t[4] = {{sums[k][size_t(ob)]->bo, 0}};
    }
    if (!replay) return true;
    auto& t = targets[sk[k][0]];
    // Collect every block's views. Port 2 repeats the carry alongside
    // each block's output, exactly as the per-block streams appended it.
    const bool carry = t[2].size() > 1;
    for (int64_t block = 0; block < blocks; ++block) {
      const size_t b = size_t(block);
      std::vector<Target> x_views;
      if (S[k].input_plan.transposed()) {
        TORCH_CHECK(prerequisite_input[k], "transposed dX stage has no split input");
        const auto rows = source_rows(k, *prerequisite_input[k], block, 4 * Grid::bw(cdy[k]));
        x_views.push_back(rows->at);
      } else {
        for (const auto& input : inputs[k]) {
          auto rows = source_rows(k, input.source, block, input.row_stride);
          if (!rows) return skip("a gradient input not in NPU rows");
          x_views.push_back(rows->at);
        }
      }
      x_b.push_back(std::move(x_views));
      b_b.push_back({Target{bbuf[k][b]->bo, 0}});
      auto c_views = std::vector<Target>{g.block(out[k], copy_gradient(k) ? std::max<int64_t>(128,cw[k]) : cw[k], block, true)};
      if (carry) c_views.push_back(t[2][1]);
      c_b.push_back(std::move(c_views));
      if (!stage_handlers[k]->epilogue) continue;
      std::vector<Target> mask_views = {mrows[k][b].at};
      if (unary_backward(k)) {
        if (saved_buffers[k]) mask_views.push_back(saved_buffers[k]->blocks.at(b).at);
      } else {
        if (dot[k]) mask_views.push_back(drows[k][b].at);
        s_b.push_back({Target{sums[k][b]->bo, 0}});
      }
      m_b.push_back(std::move(mask_views));
    }
    bank_replay_port(t, 0, x_b);
    bank_replay_port(t, 1, b_b);
    bank_replay_port(t, 2, c_b);
    // Port 3 (mask, dot, saved output) is banked whenever the epilogue
    // binds it; port 4 (sums) only on the non-unary epilogue path, which
    // is the only one that binds sums.
    if (stage_handlers[k]->epilogue) {
      bank_replay_port(t, 3, m_b);
      if (!s_b.empty()) bank_replay_port(t, 4, s_b);
    }
    return true;
  }

  // The tag-7 packet of a unary backward: the derivative of the stage's
  // gradient tile over all its channels, from the saved output.
  void write_derivative_packet(size_t k, uint8_t* object, int64_t ob) {
    const uint32_t channels = uint32_t(std::min<int64_t>(128, cw_r[k] - ob * 128));
    unary_parameters::Operation operation = unary_parameters::TanhBackward{};
    if (S[k].mask->log_sigmoid()) operation=unary_parameters::LogSigmoidBackward{};
    else if (S[k].mask->unary()->derivative != backward_mask::Derivative::Tanh)
      operation = unary_parameters::SigmoidBackward{};
    const int64_t buffer_stride=saved_buffers[k] ? saved_buffers[k]->blocks.at(size_t(ob)).rs : 0;
    window_exports::write_packet(reinterpret_cast<uint32_t*>(object), describe_window(k, mrows[k][size_t(ob)].rs, 0, buffer_stride),
                                 {g.wp, g.H, g.m_total}, channels, {{operation, 0, channels}});
  }

  std::shared_ptr<Conv3x3wPacked> epilogue_buffer(size_t k, size_t bytes, uint64_t offset, int64_t block,
                                                 std::shared_ptr<Conv3x3wPacked> view) {
    const auto& affine = epi[k].affine;
    if (affine && affine->batch_norm && !unary_backward(k) && stage_handlers[k]->epilogue) {
      if (block == 0)
        epilogue_destinations[k] = bn_epilogue::backward_destination(
            affine->batch_norm->weight, affine->batch_norm->bias, epilogue_run,
            prologue_header(epi[k].act, epi[k].slope, g.wp, g.H, g.m_total, 0),
            Grid::bw(cw[k]) / 64, Grid::blocks(cw[k]), offset, bytes, view);
      if (auto& destination = epilogue_destinations[k])
        return bn_epilogue::block_buffer(*destination, size_t(block), std::move(view));
    }
    return view ? view : acquire_packed(bytes);
  }

  void write_stage_epilogue(size_t k, const std::shared_ptr<Conv3x3wPacked>& buffer, uint64_t offset, int64_t block) {
    const auto& destination = epilogue_destinations[k];
    if (destination && epi[k].affine && bn_epilogue::forward_wrote(*epi[k].affine, destination, size_t(block))) {
      bn_epilogue::g_device_objects.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    bn_epilogue::invalidate_object(buffer, offset);
    write_epilogue_object(static_cast<uint8_t*>(buffer->ptr) + offset, epi[k], g, cw_r[k], block * 128);
    if (destination) bn_epilogue::host_written(*destination, size_t(block));
  }

  bool host_stage(size_t k) {
    if (copy_gradient(k)) {
      // Bound: one derivative packet per 128-channel output block (banked
      // per block at bind); host packets for one replayed stream.
      for (int64_t ob=0;ob<Grid::blocks(cw[k]);++ob) {
        auto layout = prologue_key(g);
        layout.add(k, ob);
        PacketBuild packet("bwd_derivative", nullptr, layout, kObj);
        packet.encoded(0, 0, [&](uint8_t* p) { write_derivative_packet(k, p, ob); });
        packet.finish();
        bbuf[k].push_back(packet.bb);
      }
      return true;
    }
    const int64_t c = cw[k], cb = Grid::bw(c), nc = cb / 64;
    const bool epilogue = stage_handlers[k]->epilogue;
    const int64_t ay = cdy[k] / 64;
    const auto input_layout = window_inputs::layout(inputs[k]);
    const size_t dense = input_layout.dense_objects;
    const bool dense_prologue = (input_layout.prologue_mask & 1) != 0;
    const size_t idn_all = size_t(input_layout.identity_chunks);
    const size_t idn_pro = (input_layout.prologue_mask & 2) ? idn_all : 0;
    const size_t idn = idn_pro ? 0 : idn_all;
    std::vector<uint8_t> wpk;
    at::Tensor w;
    const auto* selected = S[k].input_plan.dense();
    TORCH_CHECK(bool(dense) == bool(selected), "backward dense weights do not match the input layout");
    const at::Tensor* dx_weight = selected ? &planned_tensor(selected->operands.weight) : nullptr;
    const int64_t first_block = selected ? selected->operands.channel / 128 : 0;
    const auto* request = selected ? parameter_layout::packing_request(parameter_layouts[k], selected->operands.weight) : nullptr;
    const auto* packing = request ? std::get_if<parameter_layout::Dx>(&request->packing) : nullptr;
    TORCH_CHECK(!dense || (packing && packing->slot == (dense_prologue ? 10 : 9) && packing->stride2 == 0),
                "backward dense input does not match its declared packing");
    if (dense) request_parameter_layout(*request, *dx_weight);
    // B: the dX weights of output block ob (dense chunks), the identity
    // centre taps (skip / outside gradient chunks), the epilogue object.
    // Identity objects: idn taps, or with prologues idn_pro (prologue, tap) pairs.
    const size_t idn_objs = input_layout.identity_objects;
    const size_t b_bytes = (dense + idn_objs + (epilogue ? 1 : 0)) * kObj;
    // Every block's taps from D: no host weight (unless its identity objects
    // do not fit D's spare room: the weights packed here).
    const bool w_on_npu = dense && ay == Grid::pad(dx_weight->size(0)) / 64 &&
                          npu_adam_current(*dx_weight, true, packing->slot, packing->stride2, b_bytes);
    auto layout = prologue_key(g);
    layout.add(2, c, cdx_r[k], cdy_r[k], cw_r[k], ay, dense, dense_prologue, idn_pro, idn, epilogue, bool(unary_backward(k)));
    const bool bn_destination = epi[k].affine && epi[k].affine->batch_norm && !unary_backward(k) && epilogue;
    // Bound: one B packet (and sums slot) per 128-channel output block
    // (banked per block at bind); host packets for one replayed stream.
    for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
      if (legacy_epilogue(k)) sums[k].push_back(acquire_npu_out(kSumBytes));
      // Plan step 5: the optimizer engine's packed dX weights (D) when it
      // stepped this weight last and packed them in this stage's layout.
      auto bb = dense && ay == Grid::pad(dx_weight->size(0)) / 64
                    ? npu_adam_b(*dx_weight, true, first_block + ob, b_bytes, packing->slot)
                    : nullptr;
      const bool taps_ready = bb != nullptr;
      TORCH_CHECK(taps_ready || !w_on_npu, "conv chain: the optimizer engine's D does not fit the stage");
      if (bn_destination) bb = epilogue_buffer(k, b_bytes, (dense + idn_objs) * kObj, ob, std::move(bb));
      auto block = layout;
      block.add(first_block + ob);
      const bool external_epilogue = bool(bb);
      PacketBuild packet("bwd_stage", dx_weight, block, b_bytes, bb);
      bb = packet.bb;
      auto* b = packet.bytes;
      if (dense && !taps_ready) packet.update.field(0, weight_field(*dx_weight), [&] {
        if (!w.defined()) {
          ensure_host_current(*dx_weight);
          w = dx_taps(cpu_alias(*dx_weight).contiguous());
          wpk.resize(static_cast<size_t>(9 * ay) * kObj);
        }
        xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                            int(cdx_r[k]), int(ay), int(first_block + ob));
        if (!dense_prologue) std::memcpy(b, wpk.data(), dense * kObj);
        else for (int64_t ch = 0; ch < ay; ++ch)
          std::memcpy(b + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj, 9 * kObj);
      });
      if (dense_prologue || idn_objs) packet.update.field(1, PacketSignature{block, {}}, [&] {
      if (dense_prologue) for (int64_t ch = 0; ch < ay; ++ch)
        write_prologue_object(b + static_cast<size_t>(ch * 10) * kObj, nullptr, ch * R::kKStep, cdy_r[k], g.wp, g.H, g.m_total, 0);
      if (idn_pro) {
        for (int64_t j = 0; j < int64_t(idn_pro); ++j) {
          const int64_t ch = j % nc;
          write_prologue_object(b + (dense + static_cast<size_t>(2 * j)) * kObj, nullptr, ch * R::kKStep, cw_r[k], g.wp,
                                g.H, g.m_total, 0);
          std::memcpy(b + (dense + static_cast<size_t>(2 * j + 1)) * kObj,
                      identity_objects(cb).data() + static_cast<size_t>(ch) * kObj, kObj);
        }
      } else {
        for (size_t j = 0; j < idn; ++j)
          std::memcpy(b + (dense + j) * kObj, identity_objects(cb).data() + (j % size_t(nc)) * kObj, kObj);
      }
      });
      if (unary_backward(k)) {
        const size_t offset = (dense + idn_objs) * kObj;
        bn_epilogue::invalidate_object(bb, offset);
        if (external_epilogue) packet.update.field(2, {}, [&] { write_derivative_packet(k, b + offset, ob); });
        else packet.encoded(2, offset, [&](uint8_t* p) { write_derivative_packet(k, p, ob); });
      }
      else if (epilogue) {
        auto epi_key = block;
        if (!external_epilogue) append_prologue(epi_key, &epi[k], cw_r[k]);
        auto write = [&] { write_stage_epilogue(k, bb, (dense + idn_objs) * kObj, ob); };
        // Forward may publish into registered epilogue objects independently
        // of the tap writer; defer to its content token, not the packet memo.
        const auto& dest = epilogue_destinations[k];
        if (dest && epi[k].affine && bn_epilogue::forward_wrote(*epi[k].affine, dest, size_t(ob))) write();
        else packet.update.field(2, external_epilogue ? std::nullopt : std::optional<PacketSignature>{{std::move(epi_key), {}}}, write);
      }
      packet.finish();
      bbuf[k].push_back(bb);
    }
    return true;
  }

  // --- bn ---
  bool host_bn(size_t k) {
    auto& n = node(k);
    const int64_t c = cw[k], cb = Grid::bw(c), nc = cb / 64;
    // Per block the coef parameter object, backward: float gamma at 0,
    // chunk c's saved mean[64], invstd[64] at 1024 + 512 c, {1/count, eps}
    // at 2048, backward = 1 at 2056, the sum's prologue header at 3072.
    auto host_f = [&](size_t i) {
      const auto& t = *tensor_arg(n, i);
      ensure_host_current(t);
      return cpu_alias(t).to(at::kFloat).contiguous();
    };
    // Gamma is a field the optimizer writes (adam_engine::CoefficientObjects).
    const at::Tensor* weight = tensor_arg(n, 2);
    TORCH_CHECK(weight, "conv chain: a BatchNorm backward stage without weight");
    const std::vector<const at::Tensor*> parameters{weight};
    auto objects = adam_engine::coefficient_objects(adam_engine::CoefficientObjects::Kind::Backward, parameters,
                                                    cw_r[k], cb, 1);
    bool dirty = adam_engine::refresh_coefficient_fields(*objects, parameters, "host_bn", n.seq);
    const size_t begin = size_t(objects->host_begin);
    // A matched device-save pair is copied after the object controls upload.
    // Compatibility paths preserve the exact forward coefficients as well.
    std::vector<float> mean(size_t(c), 0.f), invstd(size_t(c), 0.f);
    if (!bn_exact_copies[k]) {
      const auto* saved_mean = tensor_arg(n, 5);
      const auto* saved_invstd = tensor_arg(n, 6);
      auto ex = channel_stats_of(*saved_mean);
      if (ex && ex->exact_coef && allocation_matches(ex->coef_invstd_stamp, *allocation_from_tensor(*saved_invstd))) {
        TORCH_CHECK(shim_bo_sync_from_device(ex->exact_coef->bo) == 0, "failed to sync exact BatchNorm saves: ", shim_last_error());
        const auto* bytes = static_cast<const uint8_t*>(ex->exact_coef->ptr);
        for (size_t first = 0; first < size_t(cw_r[k]); first += 64) {
          const auto offset = bn_gradient_plan::saved_offset + (first / 64) * bn_gradient_plan::saved_pair_bytes;
          const size_t count=std::min<size_t>(64,size_t(cw_r[k])-first);
          std::memcpy(mean.data() + first, bytes + offset, count * sizeof(float));
          std::memcpy(invstd.data() + first, bytes + offset + 256, count * sizeof(float));
        }
      } else if (ex && ex->coef_mean.size() == size_t(cw_r[k])) {
        std::copy_n(ex->coef_mean.data(), cw_r[k], mean.begin());
        std::copy_n(ex->coef_invstd.data(), cw_r[k], invstd.begin());
      } else {
        const auto mean_t = host_f(5), invstd_t = host_f(6);
        std::copy_n(mean_t.const_data_ptr<float>(), cw_r[k], mean.begin());
        std::copy_n(invstd_t.const_data_ptr<float>(), cw_r[k], invstd.begin());
      }
    }
    std::vector<uint8_t> o(kObj);
    write_prologue_object(o.data(), nullptr, 0, cb, g.wp, g.H, g.m_total, 0);
    // One sum-B allocation spans every block: the widened narrow reads all
    // blocks through per-block bases of one bound source (see
    // bn_gradient_plan::widen_narrow_plans); per-block views keep every
    // per-block binding (coef, sum, host reads) unchanged.
    const int64_t sum_blocks = Grid::blocks(c);
    auto sum_b = acquire_npu_out(size_t(sum_blocks) * size_t(2 * nc) * kObj);
    // Bound: one coefficient view per 128-channel block (banked per write
    // at bind); host planning records, no streams here.
    for (int64_t ib = 0; ib < sum_blocks; ++ib) {
      std::vector<uint8_t> chain(size_t(kObj) - begin, 0);
      auto* p = chain.data();
      const int64_t c0 = ib * cb;
      for (int64_t ch = 0; ch < nc; ++ch) {
        std::memcpy(p + (1024 - begin) + 512 * ch, mean.data() + c0 + ch * 64, 64 * sizeof(float));
        std::memcpy(p + (1024 - begin) + 512 * ch + 256, invstd.data() + c0 + ch * 64, 64 * sizeof(float));
      }
      const float hdr_f[2] = {float(1.0 / double(g.B * g.H * g.W)), float(n.inputs[8].toDouble())};
      std::memcpy(p + (2048 - begin), hdr_f, sizeof hdr_f);
      const int32_t backward = bn_affine_packet::stable_backward;
      std::memcpy(p + (2056 - begin), &backward, sizeof backward);
      std::memcpy(p + (3072 - begin), o.data() + 3072, 32);
      dirty |= adam_engine::write_coefficient_host_bytes(*objects, size_t(ib), std::move(chain));
      param[k].push_back(objects->views.at(size_t(ib)));
      // The sum's B: chunk c's objects of g and of z at 2 c, 2 c + 1 (the
      // coef writes them, and dgamma, dbeta in the second's tail).
      bbuf[k].push_back(packed_buffer::device_view(sum_b, size_t(ib) * size_t(2 * nc) * kObj,
                                                   size_t(2 * nc) * kObj));
    }
    TORCH_CHECK(bbuf[k].size() == size_t(sum_blocks),
                "BatchNorm sum buffers do not match the block walk");
    if (dirty) sync(objects->buffer);
    if (auto& bias = bn_bias[k]) {
      bias->partials = acquire_npu_out(size_t(sum_blocks)*kSumBytes);
      const auto& meta = order[bias->consumer]->out_meta[2];
      bias->result = xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(), meta.sizes.end()), meta.dtype);
      prepare_npu_output(bias->result);
    }
    for (auto& narrow : bn_narrows[k]) {
      auto& result = bn_results[k][narrow.output - 1];
      if (!result.defined()) {
        const auto& meta = n.out_meta[narrow.output];
        result = xdna_empty_like_shape(std::vector<c10::SymInt>(meta.sizes.begin(), meta.sizes.end()), meta.dtype);
        prepare_npu_output(result);
      }
      // One widened narrow per present output (mean/invstd constant);
      // 64-channel chunks share one frame set and one loss stream (a
      // 128-value frame per task) instead of one triple per 64 channels.
      // Bound (bn_gradient_plan::widen_narrow_plans): frames =
      // ceil(channels / 128) inside ONE "n{frames}" stream.
      narrow.input = acquire_npu_out(narrow.tasks * fp32_fold::frame);
      narrow.output_frame = acquire_npu_out(narrow.tasks * fp32_fold::frame);
      std::memset(narrow.input->ptr, 0, narrow.tasks * fp32_fold::frame);
      for (size_t t = 0; t < narrow.tasks; ++t) {
        auto* header = static_cast<uint32_t*>(narrow.input->ptr) + t * fp32_fold::frame / 4;
        header[0] = 1;  // float_loss narrow: FP32 to BF16 RNE
        header[1] = uint32_t(std::min<size_t>(fp32_fold::values, narrow.count - t * fp32_fold::values));
      }
      TORCH_CHECK(shim_bo_sync_to_device(narrow.input->bo) == 0, "failed to sync BatchNorm narrow controls: ", shim_last_error());
    }
    return true;
  }

  // --- up ---
  bool bind_up(size_t k) {
    // One pass per op (replayed or direct): block 0 binds directly, every
    // block's views bank through logical regions. No per-block fan-out.
    const int64_t blocks = upsample_recipes.at(k).value().blocks;
    const bool replay = blocks >= 2;
    const int64_t iterations = replay ? 1 : blocks;
    if (replay) {
      TORCH_CHECK(up_pre[k].size() == 1 && sk[k].size() == 1,
                  "replayed upsample keeps one pass each");
      TORCH_CHECK(bbuf[k].size() == size_t(blocks), "replayed upsample packets do not match the block walk");
    }
    for (int64_t ob = 0; ob < iterations; ++ob) {
      size_t s0 = replay ? up_pre[k][0] : up_pre[k][size_t(ob)];
      if (S[k].input_plan.upsample_dx()) {
        targets[s0][0] = up_dy[k].at;
        targets[s0][1] = {{upb_dxb[k][size_t(ob)]->bo, 0}};
        targets[s0][2] = {up_xb[k][size_t(ob)]};
        ++s0;
      }
      targets[s0][0] = {up_xb[k][size_t(ob)]};
      targets[s0][2] = {{upb_rows[k][size_t(ob)]->bo, static_cast<uint64_t>((g.wp + 1) * 4 * Grid::bw(cw[k]) * 2)}};
      auto& t = targets[replay ? sk[k][0] : sk[k][size_t(ob)]];
      t[0] = {{upb_rows[k][size_t(ob)]->bo, 0}};
      t[1] = {{bbuf[k][size_t(ob)]->bo, 0}};
      t[2] = {g.block(out[k], cw[k], int64_t(ob), true)};
    }
    if (!replay) return true;
    // Bank every block's views.
    size_t s0 = up_pre[k][0];
    std::vector<std::vector<Target>> w0_b, w1_b, w2_b, sp0_b, sp2_b, s0_b, s1_b, s2_b;
    for (int64_t block = 0; block < blocks; ++block) {
      const size_t b = size_t(block);
      if (S[k].input_plan.upsample_dx()) {
        w0_b.push_back(up_dy[k].at);
        w1_b.push_back({Target{upb_dxb[k][b]->bo, 0}});
        w2_b.push_back({up_xb[k][b]});
      }
      sp0_b.push_back({up_xb[k][b]});
      sp2_b.push_back({Target{upb_rows[k][b]->bo, static_cast<uint64_t>((g.wp + 1) * 4 * Grid::bw(cw[k]) * 2)}});
      s0_b.push_back({Target{upb_rows[k][b]->bo, 0}});
      s1_b.push_back({Target{bbuf[k][b]->bo, 0}});
      s2_b.push_back({g.block(out[k], cw[k], block, true)});
    }
    if (S[k].input_plan.upsample_dx()) {
      auto& w = targets[up_pre[k][0]];
      bank_replay_port(w, 0, w0_b);
      bank_replay_port(w, 1, w1_b);
      bank_replay_port(w, 2, w2_b);
      ++s0;
    }
    auto& sp = targets[s0];
    bank_replay_port(sp, 0, sp0_b);
    bank_replay_port(sp, 2, sp2_b);
    auto& t = targets[sk[k][0]];
    bank_replay_port(t, 0, s0_b);
    bank_replay_port(t, 1, s1_b);
    bank_replay_port(t, 2, s2_b);
    return true;
  }

  // The upsample dX conv's B of input block `block`: per dY chunk its
  // prologue object (dY's BatchNorm / activation) then its 9 dX taps. The
  // taps come from the optimizer engine's D (slot 10) when it packed them
  // for this weight's current value, else from the host weight `w` (packed
  // here). Only the prologue objects are written per step.
  std::shared_ptr<Conv3x3wPacked> upsample_dx_objects(size_t k, const gradient_source::DxOperands& dx, int64_t block,
                                                      bool w_on_npu, at::Tensor& w) {
    const int64_t ay = cdy[k] / 64;
    const size_t bytes = static_cast<size_t>(10 * ay) * kObj;
    const auto& weight = planned_tensor(dx.weight);
    auto db = w_on_npu ? npu_adam_b(weight, true, block, bytes, adam_engine::kSlot) : nullptr;
    const bool taps_ready = db != nullptr;
    TORCH_CHECK(taps_ready || !w_on_npu, "conv chain: the optimizer engine's D does not fit the upsample dX");
    PacketKey layout;
    layout.add(4, ay, cdx_r[k], cdy_r[k], block);
    PacketBuild packet("bwd_upsample_dx", &weight, layout, bytes, db);
    auto* pb = packet.bytes;
    if (!taps_ready) packet.update.field(0, weight_field(weight), [&] {
      if (!w.defined()) {
        ensure_host_current(weight);
        w = dx_taps(cpu_alias(weight).contiguous());
      }
      std::vector<uint8_t> wpk(static_cast<size_t>(9 * ay) * kObj);
      xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                          int(cdx_r[k]), int(ay), int(block));
      for (int64_t ch = 0; ch < ay; ++ch)
        std::memcpy(pb + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj, 9 * kObj);
    });
    const auto* sg = up_dy[k].seg ? &*up_dy[k].seg : nullptr;
    auto controls = prologue_key(gf);
    append_prologue(controls, sg, cdy_r[k]);
    packet.update.field(1, PacketSignature{std::move(controls), {}}, [&] {
      for (int64_t ch = 0; ch < ay; ++ch)
        write_prologue_object(pb + static_cast<size_t>(ch * 10) * kObj, sg, ch * R::kKStep, cdy_r[k], gf.wp, gf.H, gf.m_total, 0);
    });
    packet.finish();
    return packet.bb;
  }
  // Whether the upsample dX reads D (requesting its layout), else the host
  // weight it packs from (`w`, transposed taps).
  bool upsample_dx_on_npu(size_t k, const gradient_source::DxOperands& dx) {
    const auto& weight = planned_tensor(dx.weight);
    const auto* request = parameter_layout::packing_request(parameter_layouts[k], dx.weight);
    if (request) request_parameter_layout(*request, weight);
    const size_t bytes = static_cast<size_t>(10 * (cdy[k] / 64)) * kObj;
    if (request && cdy[k] == Grid::pad(weight.size(0)) &&
        npu_adam_current(weight, true, adam_engine::kSlot, 0, bytes))
      return true;
    return false;
  }

  bool host_up(size_t k) {
    const int64_t c = cw[k], cb = Grid::bw(c), nc = cb / 64;
    const auto& plan = std::get<UpsampleRows>(auxiliary[k]);
    // Per block: the identity sum's B (per phase chunk its identity
    // prologue and identity tap); [the dX conv's B (output block c0 / 128
    // + ob) and rows,] the split's rows.
    at::Tensor w;
    const auto* dx = S[k].input_plan.upsample_dx();
    const bool w_on_npu = dx && upsample_dx_on_npu(k, *dx);
    // Bound: one B packet and row buffer per 128-channel block (banked per
    // block at bind); host packets for one replayed pass each.
    for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
      auto layout = prologue_key(g);
      layout.add(k, ob, cb);
      PacketBuild packet("bwd_upsample_identity", nullptr, layout, size_t(8 * nc) * kObj);
      packet.update.field(0, PacketSignature{layout, {}}, [&] {
        for (int64_t j = 0; j < 4 * nc; ++j) {
          write_prologue_object(packet.bytes + size_t(2 * j) * kObj, nullptr, (j % nc) * R::kKStep, cb, g.wp, g.H, g.m_total, 0);
          std::memcpy(packet.bytes + size_t(2 * j + 1) * kObj, identity_objects(cb).data() + size_t(j % nc) * kObj, kObj);
        }
      });
      packet.finish();
      bbuf[k].push_back(packet.bb);
      upb_rows[k].push_back(acquire_npu_out(plan.split_bytes));
      if (!dx) continue;
      upb_dxb[k].push_back(upsample_dx_objects(k, *dx, dx->channel / 128 + ob, w_on_npu, w));
      TORCH_CHECK(plan.dx, "upsample dX has no output declaration");
      upb_dx[k].push_back(gf.out(*plan.dx));
      up_xb[k].push_back(gf.block(upb_dx[k].back(), xbw[k], 0, true));
    }
    return true;
  }

  // --- from_up ---
  bool bind_from_up(size_t k) {
    size_t s0 = pre_stream[k];
    if (up_dx[k]) {
      targets[s0][0] = up_dy[k].at;
      targets[s0][1] = {{up_dxb[k]->bo, 0}};
      targets[s0][2] = {up_x[k]};
      ++s0;
    }
    targets[s0][0] = {up_x[k]};
    targets[s0][2] = {{up_rows[k]->bo, static_cast<uint64_t>((g.wp + 1) * 4 * Grid::bw(cw[k]) * 2)}};
    return true;
  }

  bool host_from_up(size_t k) {
    const auto& plan = std::get<UpsampleRows>(auxiliary[k]);
    up_rows[k] = acquire_npu_out(plan.split_bytes);
    const auto* dx = S[k].input_plan.upsample_dx();
    if (!dx) return true;
    const int64_t xb = xbw[k];
    at::Tensor w;
    const bool w_on_npu = upsample_dx_on_npu(k, *dx);
    up_dxb[k] = upsample_dx_objects(k, *dx, dx->channel / 128, w_on_npu, w);
    TORCH_CHECK(plan.dx, "upsample dX has no output declaration");
    up_dx[k] = gf.out(*plan.dx);
    up_x[k] = gf.block(up_dx[k], xb, 0, true);  // conv output rows: row r = padded pixel r + wp + 1
    return true;
  }

  // --- pool ---
  bool bind_pool3(size_t k) {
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
    return true;
  }

  bool host_pool(size_t k) {
    const int64_t c = cw[k], nc = Grid::bw(c) / 64;
    const auto& plan = std::get<PoolRows>(auxiliary[k]);
    const auto* dy = &pdx[k].dy;
    // pool3: selects of every window index t, into M_t (t = 4: phase 0's
    // rows directly); then per phase 1-3 its sum's B (per term chunk the
    // identity prologue, zeroing M_t's pads, and identity tap).
    // 2x2: per 128-channel block (its chunks' channels from c0) its four
    // selects (a constant four phases); pool3 has one block (pool_bwd_ok).
    // Bound: selections per block are constant (4 phases, or 9 indices for
    // pool3); packets banked per block at bind, no streams.
    const int64_t blocks = pool_recipes.at(k).value().blocks;
    for (int64_t ob = 0; ob < blocks; ++ob)
    for (int ph = 0; ph < (pool3[k] ? 9 : 4); ++ph) {
      auto bo=pool_select_packet(gh,c,cdy_r[k],cw_r[k],ob,ph,dy->seg);
      // The merge reads phase (a, b) from row a (W/2 + 2) + b (where a phase
      // dX conv writes it): the select writes there (pool_shift), so the
      // block holds those rows more.
      pdx[k].out_block = plan.phase_bytes;
      if (!pool3[k]) {
        pdx[k].b[ph].push_back(std::move(bo));  // bind_merge: block ob's objects
        if (ob + 1 == blocks) pdx[k].out[ph] = acquire_npu_out(pdx[k].out_block * size_t(blocks));
        continue;
      }
      p3sel[k][size_t(ph)] = std::move(bo);
      if (ph == 4) {
        pdx[k].out[0] = acquire_npu_out(pdx[k].out_block);
      } else {  // M_t from padded pixel 0, room for the sums' shifted reads
        p3m[k][size_t(ph)] = acquire_npu_out(plan.selected_bytes);
      }
    }
    for (int ph = 1; ph < 4 && pool3[k]; ++ph) {
      const auto terms = pool3_terms(kStride2Phases[ph][0], kStride2Phases[ph][1]);
      auto layout = prologue_key(gh);
      layout.add(k, ph, nc, cw_r[k]);
      PacketBuild packet("bwd_pool_sum", nullptr, layout, terms.size() * size_t(2 * nc) * kObj);
      packet.update.field(0, PacketSignature{layout, {}}, [&] {
        for (size_t i = 0; i < terms.size(); ++i)
          for (int64_t ch = 0; ch < nc; ++ch) {
            auto* o = packet.bytes + (i * size_t(nc) + size_t(ch)) * 2 * kObj;
            write_prologue_object(o, nullptr, ch * R::kKStep, cw_r[k], gh.wp, gh.H, gh.m_total, 0);
            std::memcpy(o + kObj, identity_objects(Grid::bw(c)).data() + size_t(ch) * kObj, kObj);
          }
      });
      packet.finish();
      p3sum[k][size_t(ph - 1)] = packet.bb;
      pdx[k].out[ph] = acquire_npu_out(pdx[k].out_block);
    }
    pool_sums[k] = acquire_npu_out(kSumBytes);
    merged[k] = g.out(plan.merged);
    return true;
  }

  bool prepare_pool(size_t k) {
    const auto* pool = S[k].input_plan.pool();
    TORCH_CHECK(pool, "backward pool has no selected prerequisite");
    const auto& t = planned_tensor(pool->gradient);
    auto o = outside_source(t, gh, t.size(1), host, host.keep);
    // One target per 128-channel block: separate block rows, or one row
    // block at least c wide (host rows) read at each block's channel offset.
    const int64_t blocks = Grid::blocks(cw[k]), bw = Grid::bw(cw[k]);
    if (!o || (o->at.size() != size_t(blocks) && (o->at.size() != 1 || o->rs < blocks * bw)))
      return skip("a pool dY the select convs cannot read");
    if (o->at.size() == 1 && blocks > 1) {
      const Target first = o->at[0];
      o->at.clear();
      // Each backward select computes one Core C pass (at most 128 channels); these bindings alias the same BO.
      for (int64_t b = 0; b < blocks; ++b) o->at.push_back({first.bo, first.off + static_cast<uint64_t>(b * bw * 2)});
    }
    pdx[k].dy = std::move(*o);
    auto ix = pool_index_of(planned_tensor(pool->indices));
    auto buf = ix ? ix->rows.lock() : nullptr;
    if (!buf) return skip("pool indices not from a chain pool");
    host.keep.push_back(buf);
    pidx_rows[k] = Rows{{buf->bo, static_cast<uint64_t>(ix->c0) * 2}, ix->rs};
    return true;
  }

  // --- dxt ---
  bool bind_dxt(size_t k) {
    if (S[k].input_plan.transposed()->phases) {
      // The phase run reads dY from padded pixel 0 and writes the half grid
      // from padded pixel 0 (the split: from conv output row 0).
      const uint64_t lead = uint64_t((gf.wp + 1) * Grid::bw(cdy[k]) * 2);
      targets[pre_stream[k]][0] = {{dxt_x[k].bo, dxt_x[k].off - lead}};
      targets[pre_stream[k]][1] = {{dxt_objects[k]->bo, 0}};
      targets[pre_stream[k]][2] = {{dxt_rows[k]->bo, 0}};
      return true;
    }
    targets[pre_stream[k]][0] = {dxt_x[k]};
    targets[pre_stream[k]][2] = {{dxt_rows[k]->bo, static_cast<uint64_t>((g.wp + 1) * 4 * Grid::bw(cdy[k]) * 2)}};
    if (compact_splits[k])
      targets[pre_stream[k]][3] = {{dxt_compact[k]->bo, static_cast<uint64_t>((g.wp + 1) * 64 * 2)}};
    return true;
  }

  bool prepare_dxt(size_t k) {
    const auto* split = S[k].input_plan.transposed();
    TORCH_CHECK(split, "transposed backward has no selected split");
    const auto& t = planned_tensor(split->operands.gradient);
    const int64_t cyb = Grid::bw(cdy[k]);
    auto op = rows_operand(t);
    std::shared_ptr<XdnaConvRows> r;
    if (op && !op->seg && op->rows->npu && op->rows->strips == 1 && op->rows->wp == gf.wp && op->rows->rows == gf.m_total &&
        (op->rows->row_stride == cyb || (compact_splits[k] && op->rows->row_stride == kCompactSigmoidPitch))) {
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
    if (dxt_rs[k] != cyb && (!compact_splits[k] || dxt_rs[k] != kCompactSigmoidPitch))
      return skip("a transposed conv's dY of other rows");
    dxt_x[k] = {r->npu->bo, static_cast<uint64_t>((r->base - static_cast<const uint16_t*>(r->npu->ptr)) * 2)};
    const auto& rows = std::get<TransposedRows>(auxiliary[k]);
    if (split->phases) {
      // The phase run reads dY from padded pixel 0, wp + 1 rows before conv
      // output row 0, up to its plan's read rows.
      const int64_t lead = (gf.wp + 1) * cyb, read = phase_plan(gf.B, gf.H, gf.wp).read_rows * cyb;
      const int64_t first = (r->base - static_cast<const uint16_t*>(r->npu->ptr)) - lead;
      if (first < 0 || size_t(first + read) * 2 > r->npu->bytes)
        return skip("a transposed conv's dY the phase run cannot read");
    }
    if (compact_splits[k]) {
      TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.is_contiguous() && !t.storage_offset() &&
                      !t.is_neg() && !t.is_conj() && t.sizes().equals({gf.B,cdy_r[k],gf.H,gf.W}),
                  "compact split: source is not the declared BF16 dY");
      const uint64_t last_prefix = (uint64_t(gf.m_total - 2 * gf.wp - 3) * dxt_rs[k] + 4) * 2;
      TORCH_CHECK(dxt_x[k].off <= r->npu->bytes && last_prefix <= r->npu->bytes - dxt_x[k].off,
                  "compact split: declared dY raster is shorter than its last live C3 word");
      dxt_source[k] = allocation_stamp(*allocation_from_tensor(t));
      dxt_rows[k] = acquire_split_raster(rows.bytes,{g.B,g.H,g.W,256,0});
      const auto read = row_bytes(g.groups * dw_stream::kGroupOutRows + dw_stream::direct_tail(g.wp),64);
      dxt_compact[k] = acquire_split_raster(std::max(g.dbytes(64),read),{g.B,g.H,g.W,64,0});
    } else {
      dxt_rows[k] = acquire_npu_out(rows.bytes);
    }
    if (rows.bytes > rows.written) {
      std::memset(static_cast<uint8_t*>(dxt_rows[k]->ptr) + rows.written, 0, rows.bytes - rows.written);
      TORCH_CHECK(shim_bo_sync_to_device(dxt_rows[k]->sub(rows.written, rows.bytes - rows.written)) == 0,
                  "failed to sync phase rows: ", shim_last_error());
    }
    if (split->phases) {
      // Identity prologue per chunk: the padding of dY's rows and its channels
      // past cdy_r read 0.
      dxt_objects[k] = prologue_packet("bwd_phase", gf, nullptr, cdy_r[k], cyb);
    }
    return true;
  }

  bool host_dxt(size_t k) {
    // dX = the 4x4 stride-2 conv of dY with W_T (cin, cout, 4, 4) as its
    // weight (out cin): phase (a, b)'s tap (ty, tx) is kernel index
    // (2 ty - 1 + a, 2 tx - 1 + b) (kStride2Taps4), from its phase weight
    // (4 phase blocks of cy channels).  B: per phase chunk the identity
    // prologue and its 4 taps, then the epilogue object.
    const auto* split = S[k].input_plan.transposed();
    TORCH_CHECK(split, "transposed backward has no selected split");
    const auto& weight = planned_tensor(split->operands.weight);
    const auto* request=parameter_layout::packing_request(parameter_layouts[k],split->operands.weight);
    const int64_t mode=request?std::get<parameter_layout::Dx>(request->packing).stride2:0;
    const auto projection=request?std::get<parameter_layout::Dx>(request->packing).projection:
                                   parameter_matrix::Projection{parameter_matrix::Original{}};
    if(request) request_parameter_layout(*request,weight);
    const bool w_on_npu=request && npu_adam_current(weight,true,10,mode,0,projection);
    const int64_t cyb = Grid::bw(cdy[k]), ay = cyb / 64;
    const size_t nt = 4, nchunks = static_cast<size_t>(4 * ay);
    sums[k].push_back(acquire_npu_out(kSumBytes));
    const size_t bytes=(nchunks*(nt+1)+1)*kObj;
    auto bb = w_on_npu ? npu_adam_b(weight, true, 0, bytes, 10, mode, 0, projection) : nullptr;
    TORCH_CHECK(!w_on_npu || bb, "transposed backward weight view does not fit its declared matrix");
    const bool bn_destination = epi[k].affine && epi[k].affine->batch_norm && !unary_backward(k) && stage_handlers[k]->epilogue;
    if (bn_destination) bb = epilogue_buffer(k, bytes, nchunks * (nt + 1) * kObj, 0, std::move(bb));
    auto layout = prologue_key(g);
    layout.add(5, cw_r[k], cdy_r[k], cyb, bool(stage_handlers[k]->epilogue));
    PacketBuild packet("bwd_transposed", &weight, layout, bytes, bb);
    auto* b = packet.bytes;
    packet.update.field(1, PacketSignature{layout, {}}, [&] {
      for (size_t j = 0; j < nchunks; ++j)
        write_prologue_object(b + j * (nt + 1) * kObj, nullptr, int64_t(j % size_t(ay)) * R::kKStep, cdy_r[k], g.wp, g.H, g.m_total, 0);
    });
    if (!w_on_npu) packet.update.field(0, weight_field(weight), [&] {
      ensure_host_current(weight);
      const auto w = cpu_alias(weight).contiguous();
      auto wq = at::zeros({cw_r[k],4*cyb,3,3},w.options());
      std::vector<int> c0, tap;
      for (int ph = 0; ph < 4; ++ph) {
        const int a = kStride2Phases[ph][0], bq = kStride2Phases[ph][1];
        for (const auto& [ty,tx]:kStride2Taps4[ph])
          wq.narrow(1,ph*cyb,cdy_r[k]).select(3,tx).select(2,ty).copy_(w.select(3,2*tx-1+bq).select(2,2*ty-1+a));
        for (int64_t ch = 0; ch < ay; ++ch)
          for (const auto& [ty, tx] : kStride2Taps4[ph]) {
            c0.push_back(int(ph * cyb + ch * R::kKStep));
            tap.push_back(ty * 3 + tx);
          }
      }
      std::vector<uint8_t> wpk(c0.size()*kObj);
      xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wq.const_data_ptr()), wpk.data(), int(cw_r[k]),
                                          int(4 * cyb), int(c0.size()), c0.data(), tap.data(), 0);
      for (size_t j = 0; j < nchunks; ++j)
        std::memcpy(b + (j * (nt + 1) + 1) * kObj, wpk.data() + j * nt * kObj, nt * kObj);
    });
    if (stage_handlers[k]->epilogue) {
      if (!bb) append_prologue(layout, &epi[k], cw_r[k]);
      auto write = [&] { write_stage_epilogue(k, packet.bb, nchunks * (nt + 1) * kObj, 0); };
      const auto& dest = epilogue_destinations[k];
      if (dest && epi[k].affine && bn_epilogue::forward_wrote(*epi[k].affine, dest, 0)) write();
      else packet.update.field(2, bb ? std::nullopt : std::optional<PacketSignature>{{std::move(layout), {}}}, write);
    }
    packet.finish();
    bbuf[k].push_back(packet.bb);
    return true;
  }

  // --- dx2 ---
  bool bind_merge(size_t k) {
    // Each dX plane binds four phase convolutions with up to 128 Core C
    // lanes, then one DMA merge. One replayed pass per phase and one merge
    // (two or more blocks); a single block binds directly. Block 0 binds
    // directly, every block's views bank through logical regions.
    // No per-block fan-out.
    const int64_t blocks = Grid::blocks(cw[k]);
    const bool replay = blocks >= 2;
    const int64_t iterations = replay ? 1 : blocks;
    std::vector<std::vector<Target>> m0_b, m2_b;
    std::vector<std::vector<std::vector<Target>>> x_ph_b(4);
    for (int64_t ob = 0; ob < iterations; ++ob) {
      const size_t s0 = replay ? pre_stream[k] : pre_stream[k] + size_t(ob) * 5;
      const size_t at = size_t(ob) * pdx[k].out_block;
      for (int ph = 0; ph < 4; ++ph) {
        targets[s0 + ph][0] = pdx[k].dy.at;
        if (ph == 0) targets[s0][0].insert(targets[s0][0].end(), pdx[k].dy2.at.begin(), pdx[k].dy2.at.end());
        targets[s0 + ph][1] = {{pdx[k].b[ph][size_t(ob)]->bo, 0}};
        targets[s0 + ph][2] = {{pdx[k].out[ph]->bo, at}};
        if (pool_sums[k]) {  // FromPool: block ob's dY, the output at the merge's phase offset, its index rows, the sums
          const size_t bw = size_t(Grid::bw(cw[k]));
          const size_t pool_shift =
              static_cast<size_t>(kStride2Phases[ph][0] * gh.wp + kStride2Phases[ph][1]) * bw * 2;
          targets[s0 + ph][0] = {pdx[k].dy.at.at(size_t(ob))};
          targets[s0 + ph][2] = {{pdx[k].out[ph]->bo, at + pool_shift}};
          Target index = pidx_rows[k]->at;
          index.off += static_cast<uint64_t>(size_t(ob) * bw * 2);
          targets[s0 + ph][3] = {index};
          targets[s0 + ph][4] = {{pool_sums[k]->bo, 0}};
        }
      }
      for (int ph = 0; ph < 4; ++ph) targets[s0 + 4][0].push_back({pdx[k].out[ph]->bo, at});
      targets[s0 + 4][2] = {g.block(merged[k], cw[k], ob, true)};
      if (!replay) continue;
    }
    if (!replay) return true;
    // Collect every block's views for banking (same shapes as above).
    for (int64_t block = 0; block < blocks; ++block) {
      const size_t b = size_t(block), bat = size_t(block) * pdx[k].out_block;
      std::vector<Target> merge_views;
      for (int ph = 0; ph < 4; ++ph) merge_views.push_back({pdx[k].out[ph]->bo, bat});
      m0_b.push_back(std::move(merge_views));
      m2_b.push_back({g.block(merged[k], cw[k], block, true)});
      for (int ph = 0; ph < 4; ++ph) {
        std::vector<Target> x_views;
        if (pool_sums[k]) x_views.push_back(pdx[k].dy.at.at(b));
        else {
          x_views = pdx[k].dy.at;
          if (ph == 0) x_views.insert(x_views.end(), pdx[k].dy2.at.begin(), pdx[k].dy2.at.end());
        }
        x_ph_b[size_t(ph)].push_back(std::move(x_views));
      }
    }
    for (int ph = 0; ph < 4; ++ph) {
      auto& t = targets[pre_stream[k] + size_t(ph)];
      bank_replay_port(t, 0, x_ph_b[size_t(ph)]);
      std::vector<std::vector<Target>> b_b, c_b;
      for (int64_t block = 0; block < blocks; ++block) {
        const size_t b = size_t(block), bat = size_t(block) * pdx[k].out_block;
        b_b.push_back({Target{pdx[k].b[ph][b]->bo, 0}});
        size_t off = bat;
        if (pool_sums[k]) {
          const size_t bw = size_t(Grid::bw(cw[k]));
          off += static_cast<size_t>(kStride2Phases[ph][0] * gh.wp + kStride2Phases[ph][1]) * bw * 2;
        }
        c_b.push_back({Target{pdx[k].out[ph]->bo, off}});
      }
      bank_replay_port(t, 1, b_b);
      bank_replay_port(t, 2, c_b);
      if (pool_sums[k]) {
        const size_t bw = size_t(Grid::bw(cw[k]));
        Target index = pidx_rows[k]->at;
        std::vector<std::vector<Target>> i_b;
        for (int64_t block = 0; block < blocks; ++block) {
          Target indexed = index;
          indexed.off += static_cast<uint64_t>(size_t(block) * bw * 2);
          i_b.push_back({std::move(indexed)});
        }
        bank_replay_port(t, 3, i_b);
        auto& t4 = targets[pre_stream[k] + size_t(ph)];
        std::vector<std::vector<Target>> s4_b(size_t(blocks), t4[4]);
        bank_replay_port(t4, 4, s4_b);
      }
    }
    bank_replay_port(targets[pre_stream[k] + 4], 0, m0_b);
    bank_replay_port(targets[pre_stream[k] + 4], 2, m2_b);
    return true;
  }

  bool host_dx2(size_t k) {
    const int64_t c = cw[k], O = cdy[k], ay = O / 64;
    const auto& plan = std::get<PhaseRows>(auxiliary[k]);
    const auto* dy = &pdx[k].dy;
    const auto* phase = S[k].input_plan.phase();
    TORCH_CHECK(phase, "backward phase has no selected prerequisite");
    const auto& weight = planned_tensor(phase->primary.weight);
    // The optimizer engine's D in FromDx2's phase layout (adam.py --d-s2:
    // phase (0, 0)'s B has the 1x1 shortcut's 2 objects per chunk after it),
    // written by the next step after this consumer applies its declared request.
    const auto* request = parameter_layout::packing_request(parameter_layouts[k], phase->primary.weight);
    const int64_t d_s2 = request ? std::get<parameter_layout::Dx>(request->packing).stride2 : 0;
    const auto projection=request?std::get<parameter_layout::Dx>(request->packing).projection:
                                   parameter_matrix::Projection{parameter_matrix::Original{}};
    if (request) request_parameter_layout(*request, weight);
    const bool w_on_npu = request && npu_adam_current(weight, true, adam_engine::kSlot, d_s2,0,projection);
    at::Tensor w;
    // The 1x1 shortcut: its dY and, as phase (0, 0)'s extra chunks, the
    // centre-tap objects of its transposed weight (a forward conv of dY2).
    const auto* dy2 = &pdx[k].dy2;
    const int64_t nob = Grid::blocks(c);
    const auto* shortcut = phase->shortcut ? &planned_tensor(phase->shortcut->weight) : nullptr;
    const auto secondary_geometry = phase_shortcut_geometry(*phase);
    const int64_t O2 = secondary_geometry ? secondary_geometry->channels : 0;
    const int64_t ay2 = secondary_geometry ? secondary_geometry->chunks : 0;
    at::Tensor wt2;
    auto controls = prologue_key(gh);
    append_prologue(controls, dy->seg ? &*dy->seg : nullptr, cdy_r[k]);
    auto shortcut_controls = prologue_key(gh);
    if (shortcut) append_prologue(shortcut_controls, dy2->seg ? &*dy2->seg : nullptr, O2);
    pdx[k].out_block = plan.block_bytes;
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
      auto load_phase = [&] {
        if (wt.defined()) return;
        if (!w.defined()) {ensure_host_current(weight); w = cpu_alias(weight).contiguous();}
        wt = at::zeros({cw_r[k], cdy_r[k], 3, 3}, w.options());
        for (const auto& [cy, cx] : taps) {
          wt.select(2, cy).select(2, cx).copy_(
              f4 ? w.select(2, 3 - a - 2 * cy).select(2, 3 - bb - 2 * cx).t()
                 : w.select(2, kStride2Kernel[a][2 - a - cy]).select(2, kStride2Kernel[bb][2 - bb - cx]).t());
        }
      };
      const size_t nt = taps.size();
      const int64_t extra = ph == 0 ? ay2 : 0;
      for (int64_t ob = 0; ob < nob; ++ob) {
        // B: per chunk its prologue object, then its taps (phase 0: then the
        // shortcut's chunks, one tap each); D's taps in the same places.
        const size_t b_bytes = (static_cast<size_t>(ay) * (nt + 1) + size_t(extra) * 2) * kObj;
        auto bo = w_on_npu ? npu_adam_b(weight, true, ob, b_bytes, adam_engine::kSlot, d_s2, ph,projection) : nullptr;
        TORCH_CHECK(bo || !w_on_npu, "conv chain: the optimizer engine's D does not fit the FromDx2 stage");
        PacketKey layout;
        layout.add(6, ay, cdy_r[k], cw_r[k], ph, f4, extra, extra ? O2 : 0, ob);
        PacketBuild packet("bwd_dx2", &weight, layout, b_bytes, bo);
        auto primary = [&](int64_t ch) { return packet.bytes + size_t(ch) * (nt + 1) * kObj; };
        auto secondary = [&](int64_t ch) { return primary(ay) + size_t(ch) * 2 * kObj; };
        packet.update.field(1, PacketSignature{controls, {}}, [&] {
          for (int64_t ch = 0; ch < ay; ++ch)
            write_prologue_object(primary(ch), dy->seg ? &*dy->seg : nullptr, ch * R::kKStep, cdy_r[k], gh.wp, gh.H, gh.m_total, 0);
        });
        if (!w_on_npu) packet.update.field(0, weight_field(weight), [&] {
          load_phase();
          std::vector<uint8_t> wpk(c0.size() * kObj);
          xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wt.const_data_ptr()), wpk.data(),
                                               int(cw_r[k]), int(cdy_r[k]), int(c0.size()), c0.data(), tap.data(), int(ob));
          for (int64_t ch = 0; ch < ay; ++ch) std::memcpy(primary(ch) + kObj, wpk.data() + size_t(ch) * nt * kObj, nt * kObj);
        });
        if (extra) {
          packet.update.field(2, PacketSignature{shortcut_controls, {}}, [&] {
            for (int64_t ch = 0; ch < extra; ++ch)
              write_prologue_object(secondary(ch), dy2->seg ? &*dy2->seg : nullptr, ch * R::kKStep, O2, gh.wp, gh.H, gh.m_total, 0);
          });
          // No shortcut tap destination is declared to the optimizer: its
          // packed representation is not the tail of the primary D view.
          packet.update.field(3, weight_field(*shortcut), [&] {
            if (!wt2.defined()) {
              ensure_host_current(*shortcut);
              const auto w2 = cpu_alias(*shortcut).contiguous();
              wt2 = at::zeros({cw_r[k], O2, 3, 3}, w2.options());
              wt2.select(2, 1).select(2, 1).copy_(w2.select(3, 0).select(2, 0).t());
            }
            std::vector<int> starts(size_t(extra), 0), centre(size_t(extra), 4);
            for (int64_t ch = 0; ch < extra; ++ch) starts[size_t(ch)] = int(ch * R::kKStep);
            std::vector<uint8_t> taps(size_t(extra) * kObj);
            xdna_conv3x3w_pack_weights_plan_bfp16(static_cast<const uint16_t*>(wt2.const_data_ptr()), taps.data(),
                                                 int(cw_r[k]), int(O2), int(extra), starts.data(), centre.data(), int(ob));
            for (int64_t ch = 0; ch < extra; ++ch) std::memcpy(secondary(ch) + kObj, taps.data() + size_t(ch) * kObj, kObj);
          });
        }
        packet.finish();
        pdx[k].b[ph].push_back(packet.bb);
      }
      // Output rows from offset 0 (row r = dY grid pixel r + wp + 1): only the
      // merge reads them.
      pdx[k].out[ph] = acquire_npu_out(plan.total_bytes);
    }
    merged[k] = g.out(plan.merged);
    return true;
  }

  bool prepare_dx2(size_t k) {
    const auto* phase = S[k].input_plan.phase();
    TORCH_CHECK(phase, "backward phase has no selected prerequisite");
    for (const auto* operands : {&phase->primary, phase->shortcut ? &*phase->shortcut : nullptr}) {
      if (!operands) continue;
      const auto& t = planned_tensor(operands->gradient);
      auto o = outside_source(t, gh, t.size(1), host, host.keep);
      if (!o) return skip("a stride-2 dY the phase convs cannot read");
      (operands == &phase->primary ? pdx[k].dy : pdx[k].dy2) = std::move(*o);
    }
    return true;
  }

  bool geometry() {
    x0 = dims(0);
    // Per stage the channels it writes (its tensors') and a dX stage's dY
    // channels (the conv backward's grad_output).
    // cw / cdy: the padded widths the streams and buffers use (Grid::pad);
    // cw_r / cdy_r: the tensors' channels (weights, parameters, results).
    // cdx_r: a dX stage's dX channels (the conv input's; more than cw_r when
    // its gradient is a channel slice, from channel c0).
    if (x0.size() != 4) return skip("not one grid");
    for (size_t k = 0; k < n_st; ++k) {
      const auto t = dims(k);
      if (t.size() != 4 || t[0] != x0[0] || t[2] != x0[2] || t[3] != x0[3]) return skip("not one grid");
      cw_r[k] = t[1];
      cw[k] = Grid::pad(cw_r[k]);
      if (const auto* dense = S[k].input_plan.dense()) {
        cdy_r[k] = planned_tensor(dense->operands.gradient).size(1);
        cdx_r[k] = planned_tensor(dense->operands.input).size(1);
      } else if (const auto* pool = S[k].input_plan.pool()) {
        cdy_r[k] = planned_tensor(pool->gradient).size(1);
        cdx_r[k] = planned_tensor(pool->input).size(1);
      } else if (const auto* phase = S[k].input_plan.phase()) {
        cdy_r[k] = planned_tensor(phase->primary.gradient).size(1);
        cdx_r[k] = planned_tensor(phase->primary.input).size(1);
      } else if (const auto* split = S[k].input_plan.transposed()) {
        cdy_r[k] = planned_tensor(split->operands.gradient).size(1);
        cdx_r[k] = planned_tensor(split->operands.input).size(1);
      } else if (const auto* dx = S[k].input_plan.upsample_dx()) {
        cdy_r[k] = planned_tensor(dx->gradient).size(1);
        cdx_r[k] = planned_tensor(dx->input).size(1);
      }
      cdy[k] = cdy_r[k] ? Grid::pad(cdy_r[k]) : 0;
    }
    g = Grid(x0[0], x0[2], x0[3]);
    if (g.groups > R::kMaxGroups) return skip("grid too large");
    const bool phase=std::any_of(S.begin(),S.end(),[](const auto& stage){return stage.input_plan.phase()!=nullptr;});
    gh = phase ? Grid(g.B,conv_input_geometry::half_ceil(g.H),conv_input_geometry::half_ceil(g.W)) : Grid(g.B,g.H/2,g.W/2);
    gf = Grid(g.B, 2 * g.H, 2 * g.W);
    return true;
  }

  bool prepare() {
    for (auto& saved:saved_projections)
      for (auto* projection:{&saved.gradient,&saved.input,&saved.buffer})
        if (*projection) (*projection)->format.rows=g.out((*projection)->format.output);
    // Each Epi stage's mask (the activation input's rows and BatchNorm affine)
    // and the rows its dot phase reads (its consumer's input, if another).
    for (size_t k = 0; k < n_st; ++k) {
      if (lazy_debug()) std::fprintf(stderr, "lazy sources of #%lu %s\n", (unsigned long)node(k).seq, node(k).op.schema().name().c_str());  // census: names the reader of the host rows that follow
      if (!(this->*stage_handlers[k]->prepare_mask)(k)) return false;
    }

    // Outside gradients (FromOutside of an add: its first operand, the second
    // one is the extra source below).
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.gradient) continue;
      if (lazy_debug()) std::fprintf(stderr, "lazy sources of #%lu %s\n", (unsigned long)node(k).seq, node(k).op.schema().name().c_str());  // census: names the reader of the host rows that follow
      if (!prepare_outside(k)) return false;
    }

    for (size_t k = 0; k < n_st; ++k) out[k] = g.out(output_plans[k]);
    // Block ob of stage k's identity chunks' source (FromSkip, Sum: the skip
    // stage's output; FromOutside: the outside gradient; FromDx2: the merge's).
    // Epi stage k block ob's mask / dot rows.
    for (size_t k = 0; k < n_st; ++k) {
      if (lazy_debug()) std::fprintf(stderr, "lazy sources of #%lu %s\n", (unsigned long)node(k).seq, node(k).op.schema().name().c_str());  // census: names the reader of the host rows that follow
      if (!(this->*stage_handlers[k]->prepare_rows)(k)) return false;
    }
    // FromDx2: dY's grid and the first of its 5 streams (4 phases, the merge);
    // dY (and the 1x1 shortcut's dY2) as sources (one buffer or blocks), with
    // their lazy BatchNorm / activation, if any, in the phase convs' prologue.
    // FromUp: dY on the full grid, the dX block's B and rows (full grid,
    // width xbw), the split's rows (this grid, 4 cw channels).
    // dx_rows: the split's input (conv output rows of the Dx stage's dX, from
    // channel c0) and their row stride.
    // Up stages: per block b the split's input (up_xb[k][b]); without a Dx
    // stage the dX conv's B and rows of that block.
    for (size_t k = 0; k < n_st; ++k) {
      const auto* up = S[k].input_plan.upsample();
      if (!up) continue;
      if (lazy_debug()) std::fprintf(stderr, "lazy sources of #%lu %s\n", (unsigned long)node(k).seq, node(k).op.schema().name().c_str());  // census: names the reader of the host rows that follow
      if (const auto* read = std::get_if<gradient_source::Read>(&up->source)) {
        // The original tensor read already includes its channel slice.
        const auto& u = planned_tensor(*read);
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
        // Bound: one input view per 128-channel block (uniform row stride
        // or block stride); binding views for one replayed pass, no streams.
        for (int64_t b = 0; b < Grid::blocks(cw[k]); ++b)
          up_xb[k].push_back({r.npu->bo, base + static_cast<uint64_t>(b * (r.row_stride >= cw[k] ? 128 : r.block_stride)) * 2});
        continue;
      }
      const auto& dx = std::get<gradient_source::DxOperands>(up->source);
      const auto& t = planned_tensor(dx.gradient);
      auto o = outside_source(t, gf, cdy[k], host, host.keep);
      if (!o) return skip("an upsample's dY the dX conv cannot read");
      up_dy[k] = std::move(*o);
      up_xrs[k] = xbw[k];
    }
    // FromDxT: dY's rows on its (2x) grid, read by the split from conv output
    // row 0 (row r = padded pixel r + wp + 1); the split's output, rows of 4
    // cy channels from padded half-grid row 0 (the _f4 conv's direct input).
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.transposed()) continue;
      if (!prepare_dxt(k)) return false;
    }
    // FromPool: the forward pool's index rows (rows of rs channels, the
    // index at channel c0), the outside gradient added to the pool's.
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.pool()) continue;
      if (!prepare_pool(k)) return false;
    }
    // The extra identity source of an Epi stage whose gradient is an add with
    // an outside gradient (padd): the operand its own computation (the pool or
    // stride-2 conv backward; FromOutside: the first operand) does not give.
    for (size_t k = 0; k < n_st; ++k) {
      const auto& plan = S[k].input_plan;
      if (plan.tensors.size() == size_t(bool(plan.gradient))) continue;
      if (!prepare_extra(k)) return false;
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.phase()) continue;
      if (!prepare_dx2(k)) return false;
    }
    return true;
  }

  void declare_window_program_stages(size_t k) {
    // One stage per op; the block walk lives in the banked template.
    std::visit([&](const auto& recipe) {program_stages.push_back(recipe.needs);},matrix_recipes.at(k).value());
  }
  void declare_bn_program_stages(size_t k) {
    const auto& catalogue = program_stream::catalogue();
    if (bn_gradient_plan::supported_saved_channels(cw_r[k])) {
      program_stages.emplace_back(catalogue.select("copy", std::nullopt).needs, true);
      if(cw_r[k]%64)program_stages.emplace_back(catalogue.select("copy", std::nullopt).needs, true);
    }
    // One coef stage and one sum stage per op; the block walks live in the
    // banked templates. No per-block fan-out.
    program_stages.push_back(catalogue.select(geometry_streams.at(k).at(0)).needs);
    program_stages.push_back(catalogue.select(geometry_streams.at(k).at(1)).needs);
    if (bn_bias[k]) {
      StreamList fold;
      add_stream(fold,bn_bias_fold(k));
      // The S partial drain and its ordered fold are one submission.
      program_stages.emplace_back(catalogue.select(fold.front()).needs,false,std::string{},true);
    }
  }
  void declare_upsample_program_stages(size_t k) {
    const auto& plan = upsample_recipes.at(k).value();
    const auto sum = program_stream::catalogue().select(geometry_streams.at(k).at(0)).needs;
    // One stage per pass; the block walk lives in the banked templates.
    if (plan.window) program_stages.push_back(plan.window->needs);
    program_stages.push_back(plan.split.needs);
    program_stages.push_back(sum);
  }
  void declare_program_schedule() {
    const auto& catalogue = program_stream::catalogue();
    program_stages.clear();
    for (size_t k = 0; k < n_st; ++k) {
      for (const auto& source:field_rows_sources[k]) program_stages.emplace_back(source.declaration.needs,true);
      for (const auto& source:raw_rows_sources[k]) program_stages.emplace_back(source.second.declaration.needs,true);
      for (const auto& source:canonical_rows_sources[k]) {
        (void)source;program_stages.emplace_back(catalogue.select("copy",std::nullopt).needs,true);
      }
      for (const auto* projection:{&saved_projections[k].gradient,&saved_projections[k].input,&saved_projections[k].buffer})
        // Bound: one optional stage per saved projection; tiles replay
        // inside one banked template each (see lower_projection).
        if (*projection && !(*projection)->format.tiles.empty())
          program_stages.emplace_back((*projection)->format.tiles.front().work.needs, true);
      if (!S[k].input_plan.upsample_stage()) {
        if (const auto& up = upsample_recipes.at(k)) {
          if (up->window) program_stages.push_back(up->window->needs);
          program_stages.push_back(up->split.needs);
        }
        if (const auto& pool = pool_recipes.at(k)) {
          // Pool3 is one block (straight-line passes); a 2x2 pool has one
          // stage per select, sum and merge (four selects are a constant).
          // The block walk lives in the banked templates, not in the list.
          for (int64_t index = 0; index < pool->selections; ++index) program_stages.push_back(pool->select.needs);
          for (const auto& sum : pool->sums) program_stages.push_back(sum.needs);
          program_stages.push_back(catalogue.select(pool->merge).needs);
        }
        if (const auto& split = transposed_splits.at(k)) program_stages.push_back(split->needs);
        if (const auto& compact = compact_splits.at(k)) program_stages.push_back(catalogue.select(*compact).needs);
        if (const auto& phases = transposed_phases.at(k)) program_stages.push_back(phases->needs);
        if (const auto& phase = phase_recipes.at(k)) {
          // Four phase windows and one merge per op; the block walk lives
          // in the banked templates, not in the stage list.
          for (const auto& window : phase->windows) program_stages.push_back(window.needs);
          program_stages.push_back(catalogue.select(phase->merge).needs);
        }
      }
      const auto declare = stage_handlers.at(k)->declare_program_stages;
      TORCH_CHECK(declare, "backward stage has no program requirement declaration");
      (this->*declare)(k);
    }
    // The BatchNorm gradient narrow tail (lower_bn_narrows): three stages per
    // widened output.
    for (size_t k = 0; k < n_st; ++k)
      for (size_t i = 0; i < bn_narrows[k].size(); ++i) {
        program_stages.push_back(catalogue.select("copy", std::nullopt).needs);
        program_stages.push_back(catalogue.select("float_loss", std::nullopt).needs);
        program_stages.push_back(catalogue.select("copy", std::nullopt).needs);
      }
  }

  WindowStream describe_upsample_geometry(size_t k) const {
    const int64_t c = cw[k], cb = Grid::bw(c);
    const int64_t n4 = 4 * cb / 64;
    auto s = g.conv(c);
    s.chunks = n4;
    s.srcs = {{n4, 4 * cb}};
    s.classes = {0, n4, 0, 0, 0};
    s.prologue = 2;
    s.narrow = Grid::narrow(c);
    return s;
  }
  void declare_upsample_geometry_streams(size_t k) {
    auto descriptor = describe_upsample_geometry(k);
    upsample_geometry[k] = descriptor;
    add_stream(geometry_streams[k], descriptor);
  }
  void lower_upsample(size_t k) {
    const auto& plan = upsample_recipes.at(k).value();
    // Per block [the dX conv,] the split, the upsample window below; one
    // replayed pass each (two or more blocks), direct for a single block.
    // The block walk lives in the banked templates (bind_up). No per-block
    // fan-out.
    const bool replay = plan.blocks >= 2;
    up_pre[k].push_back(stream.size());
    if (plan.window) {
      if (replay) {
        const auto& window = upsample_recipes.at(k).value().window.value();
        window_stream::InputLayouts inputs{};
        inputs[0] = {up_dy[k].rs, up_dy[k].at.size()};
        auto replay_window = window_stream::describe(window.recipe, inputs);
        replay_window.block_replay = plan.blocks;
        add_stream(stream, replay_window);
      } else emit_up_dx(k);
    }
    if (replay) {
      auto replay_split = window_stream::describe(plan.split.recipe, up_xrs[k]);
      replay_split.block_replay = plan.blocks;
      add_stream(stream, replay_split);
      auto replay_window = upsample_geometry.at(k).value();
      replay_window.block_replay = plan.blocks;
      sk[k].push_back(stream.size());
      add_stream(stream, replay_window);
    } else {
      emit_split(plan.split, up_xrs[k]);
      sk[k].push_back(stream.size());
      stream.push_back(geometry_streams[k].at(0));
    }
  }
  void declare_bn_geometry_streams(size_t k) {
    const int64_t cb = Grid::bw(cw[k]);
    WindowStream s;
    s.groups = 1;
    s.wp = 18;
    s.chunks = s.coef = cb / 64;
    s.coef_bwd = true;
    add_stream(geometry_streams[k], s);
    auto sum = g.sum(cb);
    sum.bn_dx = true;
    if (auto consumer = bn_bias_consumer(k)) {
      bn_bias[k] = BnBias{*consumer};
      sum.bn_bias = true;
    }
    add_stream(geometry_streams[k], sum);
    const auto& n = node(k);
    const auto mask = n.inputs[9].toBoolList();
    if (cw_r[k] <= 0 || (cw_r[k] & 1)) return;
    for (size_t output = 1; output <= 2; ++output) {
      if (!mask.get(output) || output >= n.outputs.size() || n.out_meta[output].dtype != at::kBFloat16 ||
          n.out_meta[output].sizes.size() != 1 || n.out_meta[output].sizes[0] != cw_r[k]) continue;
      // One widened narrow per present output; chunks share one frame set
      // and one loss stream instead of one triple per 64 channels. Every
      // source block is gathered through per-block bases of one bound
      // allocation (host_bn's sum-B parent).
      std::vector<bn_gradient_plan::Chunk> chunks;
      for (int64_t first = 0; first < cw_r[k]; first += 64)
        chunks.push_back(bn_gradient_plan::chunk(size_t(cw_r[k]), size_t(cb), kObj, size_t(first), output));
      auto widened = widen_narrow_plans(std::move(chunks));
      const size_t tasks = (widened.count + fp32_fold::values - 1) / fp32_fold::values;
      bn_narrows[k].push_back({output, widened.count, tasks, 0,
                               std::move(widened.read), std::move(widened.write), {}, {}});
    }
  }
  void lower_bn(size_t k) {
    auto& catalogue = program_stream::catalogue();
    if (bn_gradient_plan::supported_saved_channels(cw_r[k])) {
      const auto* mean = tensor_arg(node(k), 5);
      const auto* invstd = tensor_arg(node(k), 6);
      if (mean && invstd && is_xdna(*mean) && is_xdna(*invstd)) {
        const auto exact = channel_stats_of(*mean);
        if (exact && exact->exact_coef && invstd->dim() == 1 && invstd->size(0) == cw_r[k] &&
            invstd->storage_offset() == 0 && invstd->is_contiguous() && !invstd->is_neg() && !invstd->is_conj() &&
            allocation_matches(exact->coef_invstd_stamp, *allocation_from_tensor(*invstd))) {
          const auto plan = bn_gradient_plan::saved_to_backward(size_t(cw_r[k]), kObj);
          std::shared_ptr<Conv3x3wPacked> padded;
          if(cw_r[k]%64) {
            padded=acquire_npu_out(kObj);
            std::memset(padded->ptr,0,kObj);sync(padded);
          }
          bn_exact_copies[k] = ExactBnCopy{exact->exact_coef, std::move(padded), stream.size()};
          stream.push_back({"copy", catalogue.submission_key("copy", plan.copy_key()), plan.copy_args()});
          if(cw_r[k]%64) {
            const auto physical=bn_gradient_plan::saved_to_backward(size_t(Grid::bw(cw_r[k])),kObj);
            stream.push_back({"copy", catalogue.submission_key("copy", physical.copy_key()), physical.copy_args()});
          }
        }
      }
    }
    // One coef stream per op, replayed over its blocks (or direct for a
    // single block), then one identity sum replayed per op (or direct for
    // a single block), then narrows. The block walks live in the banked
    // templates (bind_bn). No per-block fan-out.
    const int64_t bn_blocks = Grid::blocks(cw[k]);
    sk[k].push_back(stream.size());
    if (bn_blocks >= 2) {
      auto replay_coef = geometry_streams[k].at(0);
      // Geometry entries carry no descriptor; rebuild the identical
      // template (same chunks and slots) with replay set.
      WindowStream coef;
      coef.groups = 1;
      coef.wp = 18;
      coef.chunks = coef.coef = Grid::bw(cw[k]) / 64;
      coef.coef_bwd = true;
      coef.block_replay = bn_blocks;
      add_stream(stream, coef);
    } else stream.push_back(geometry_streams[k].at(0));
    sk[k].push_back(stream.size());
    if (bn_blocks >= 2) {
      auto replay_sum = g.sum(Grid::bw(cw[k]));
      replay_sum.bn_dx = true;
      replay_sum.bn_bias = bool(bn_bias[k]);
      replay_sum.block_replay = bn_blocks;
      add_stream(stream, replay_sum);
    } else stream.push_back(geometry_streams[k].at(1));
    if (auto& bias = bn_bias[k]) {
      bias->fold = stream.size();
      add_stream(stream, bn_bias_fold(k));
    }
  }
  // BatchNorm weight/bias gradient narrows read completed sum-B tails and
  // feed only the optimizer, so they run as one tail after every window
  // stage instead of one program switch per BatchNorm.
  void lower_bn_narrows() {
    auto& catalogue = program_stream::catalogue();
    // Bound: one widened read/loss/write triple per present output; the
    // 64-channel chunks share one frame set and one loss stream of
    // ceil(channels / 128) tasks (see widen_narrow_plans).
    for (size_t k = 0; k < n_st; ++k)
      for (auto& narrow : bn_narrows[k]) {
        narrow.stream_index = stream.size();
        stream.push_back({"copy", catalogue.submission_key("copy", narrow.read.copy_key()), narrow.read.copy_args()});
        stream.push_back({"float_loss", catalogue.submission_key("float_loss", "n" + std::to_string(narrow.tasks)),
                          "--tasks " + std::to_string(narrow.tasks)});
        stream.push_back({"copy", catalogue.submission_key("copy", narrow.write.copy_key()), narrow.write.copy_args()});
      }
  }
  window_stream::MatrixRows describe_matrix_recipe(size_t k) {
    program_stream::WindowFeatures features;
    features.set(program_stream::selector_index("prologue"), backward_inputs::requires_window_prologue(S[k].input_plan));
    features.set(program_stream::selector_index("epilogue"), legacy_epilogue(k));
    std::optional<window_stream::MatrixOperands> fixed;
    if (S[k].input_plan.transposed()) {
      const int64_t channels = Grid::bw(cdy[k]), chunks = channels / 64;
      fixed = window_stream::MatrixOperands{4 * chunks, window_stream::DirectRows{4 * channels},
          std::array<int64_t, 5>{0, chunks, chunks, chunks, chunks}, 30, 4};
    }
    window_stream::MatrixRows recipe{g.conv_groups(cw[k]), g.wp, Grid::narrow(cw[k]), features, std::move(fixed)};
    if (unary_backward(k)) {
      recipe.exports.count = 1;  // the derivative is the stage's result: C region 0
      if (S[k].mask->log_sigmoid()) recipe.exports.log_sigmoid_backward=true;
      else {
        const bool tanh = S[k].mask->unary()->derivative == backward_mask::Derivative::Tanh;
        recipe.exports.tanh_backward = tanh;
        recipe.exports.sigmoid_backward = !tanh;
      }
    }
    return recipe;
  }
  void declare_matrix_recipes() {
    for (size_t k = 0; k < n_st; ++k) {
      matrix_recipes[k].reset();
      const auto describe = stage_handlers[k]->describe_matrix_recipe;
      if (!describe) continue;
      auto recipe = (this->*describe)(k);
      if (copy_gradient(k)) {
        // A finished BF16 gradient is data, not an identity-matrix operand.
        // Materialize preserves its bits instead of requantizing it to BFP16.
        matrix_recipes[k]=window_stream::require_program(
            window_stream::Materialize{g.conv_groups(128),g.wp,Grid::bw(cw[k])/64,recipe.exports},
            program_stream::catalogue());
      } else matrix_recipes[k] = window_stream::require_program(std::move(recipe), program_stream::catalogue());
    }
  }
  WindowStream describe_window(size_t k, int64_t mask_stride, int64_t dot_stride, int64_t buffer_stride = 0) {
    return std::visit([&](const auto& planned)->WindowStream {
      using Recipe=std::decay_t<decltype(planned.recipe)>;
      const auto& recipe=planned.recipe;
      if constexpr (std::is_same_v<Recipe,window_stream::Materialize>) {
        if (inputs[k].size()!=1 || inputs[k].front().weights!=window_inputs::Weights::Identity)
          throw std::runtime_error("materialize derivative needs one finished gradient");
        return window_stream::describe(recipe,{inputs[k].front().row_stride,1},mask_stride,buffer_stride);
      } else {
        const bool unary = unary_backward(k);
        const auto epilogue = unary ? std::nullopt : window_stream::bind_epilogue(recipe, mask_stride, dot_stride);
        auto operands = recipe.fixed_inputs ? *recipe.fixed_inputs
            : window_stream::matrix_operands(window_inputs::layout(inputs[k]));
        return window_stream::describe(recipe, std::move(operands), epilogue, unary ? mask_stride : 0, buffer_stride);
      }
    },matrix_recipes.at(k).value());
  }
  void declare_internal_window_streams() {
    declare_matrix_recipes();
    for (size_t k = 0; k < n_st; ++k) {
      if (stage_handlers[k]->describe_matrix_recipe && internal_inputs_declared[k] && !stage_handlers[k]->epilogue)
        add_stream(geometry_streams[k], describe_window(k, 0, 0));
    }
  }
  void lower_window(size_t k) {
    // One template replayed per 128-channel block (two or more); a single
    // block stays a single direct stream. The template is one block's
    // descriptor (strides equal by construction of the row layouts, checked
    // below); every block-varying port is banked (bind_stage). No per-block
    // fan-out.
    const int64_t blocks = Grid::blocks(cw[k]);
    const bool replay = blocks >= 2;
    const bool epilogue = stage_handlers[k]->epilogue;
    if (!geometry_streams[k].empty()) {
      // The internal template is one block's descriptor; replay it.
      sk[k].push_back(stream.size());
      if (replay) {
        // Geometry entries carry no descriptor; rebuild the one template
        // (identical to every per-block stream below) with replay set.
        auto descriptor = describe_window(k, 0, 0, 0);
        descriptor.block_replay = blocks;
        add_stream(stream, descriptor);
      } else stream.push_back(geometry_streams[k].at(0));
      g_declared_backward_windows.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const int64_t mask_stride = epilogue ? mrows[k][0].rs : 0;
    const int64_t dot_stride = epilogue && dot[k] ? drows[k][0].rs : 0;
    const int64_t buffer_stride = saved_buffers[k] ? saved_buffers[k]->blocks.at(0).rs : 0;
    for (int64_t ob = 1; ob < blocks; ++ob) {
      const int64_t mask = epilogue ? mrows[k][size_t(ob)].rs : 0;
      const int64_t dstr = epilogue && dot[k] ? drows[k][size_t(ob)].rs : 0;
      const int64_t buf = saved_buffers[k] ? saved_buffers[k]->blocks.at(size_t(ob)).rs : 0;
      TORCH_CHECK(!replay || (mask == mask_stride && dstr == dot_stride && buf == buffer_stride),
                  "replayed dW blocks need one mask, dot and buffer stride");
    }
    auto descriptor = describe_window(k, mask_stride, dot_stride, buffer_stride);
    if (compact_sigmoid_output(k)) descriptor.out_rs = kCompactSigmoidPitch;
    const auto& planned = epilogue_windows[k];
    sk[k].push_back(stream.size());
    // The carry fast path is single-block only: a replayed stream uses the
    // general per-block est loop instead (same bytes per block; the carry
    // protocol batches K chunks, not output blocks). If the general path
    // does not fit the memtile slabs, placement fails explicitly.
    if (!replay && descriptor.admits_epi_phases()) {
      descriptor.epi_phases = true;
      epilogue_carry_values.emplace(stream.size(), descriptor.groups * R::kGroupOutRows * 128);
      add_stream(stream, descriptor);
    } else if (planned && planned->layout.matches(mask_stride, dot_stride)) {
      // A maturing layout reuses one template for every block: rebuild the
      // same descriptor (strides match) with replay set.
      if (replay) {
        auto maturing = describe_window(k, mask_stride, dot_stride, buffer_stride);
        maturing.block_replay = blocks;
        add_stream(stream, maturing);
      } else stream.push_back(planned->descriptor);
      g_declared_epilogue_windows.fetch_add(1, std::memory_order_relaxed);
    } else {
      if (replay) descriptor.block_replay = blocks;
      add_stream(stream, descriptor);
    }
  }

  void streams() {
    // Up: per op [the dX conv,] the split, the identity sum (sk[k][0]);
    // up_pre[k][0] its first stream. Block walks live in banked templates.
    for (size_t k = 0; k < n_st; ++k) {
      for (auto& source:field_rows_sources[k]) source.lower(stream);
      for (auto& source:raw_rows_sources[k]) source.second.lower(stream);
      // Bound: one copy stream per canonical row source (op-constant
      // sources, not channel blocks); copy lane.
      for (auto& source:canonical_rows_sources[k]) if(source.rows) {
        source.stream_index=stream.size();
        stream.push_back({"copy",program_stream::catalogue().submission_key("copy",source.copy.copy_key()),source.copy.copy_args()});
      }
      for (auto* projection:{&saved_projections[k].gradient,&saved_projections[k].input,&saved_projections[k].buffer})
        if (*projection) lower_projection((*projection)->format,stream);
      if (S[k].input_plan.upsample_stage()) {
        (this->*stage_handlers[k]->lower)(k);
        continue;
      }
      if (S[k].input_plan.upsample()) {
        // The dX block on the full grid (identity or dY's prologue on its
        // chunks), then the split of its first c channels.
        pre_stream[k] = stream.size();
        const auto& plan = upsample_recipes.at(k).value();
        if (plan.window) emit_up_dx(k);
        emit_split(plan.split, up_xrs[k]);
      }
      if (S[k].input_plan.pool()) emit_pool_windows(k);
      if (S[k].input_plan.transposed()) {
        pre_stream[k] = stream.size();
        if (const auto& phases = transposed_phases.at(k)) add_stream(stream, phases->recipe);
        else if (const auto& compact = compact_splits.at(k)) {
          stream.push_back(*compact);
          if (dxt_rs[k] == kCompactSigmoidPitch) {
            stream.back().key += "_s4";
            stream.back().arguments += " --source-pitch 4";
          }
        }
        else emit_split(transposed_splits.at(k).value(), dxt_rs[k]);
      }
      if (S[k].input_plan.phase()) emit_phase_windows(k);
      (this->*stage_handlers[k]->lower)(k);
    }
    lower_bn_narrows();
  }

  bool load_programs() {
    if (load_selected_stream(0)) return true;
    return skip("no lowered streams");
  }

  bool host_objects() {
    phase.emplace("npu_chain.bwd_buffers_weights");
    scratch = acquire_npu_out(kScratchBytes);
    for (size_t k = 0; k < n_st; ++k) {
      for (auto* projection:{&saved_projections[k].gradient,&saved_projections[k].input,&saved_projections[k].buffer})
        if (*projection) prepare_projection_packet((*projection)->format,g);
      const bool ok = (this->*stage_handlers[k]->host)(k);
      if (!ok) return false;
    }

    // FromPool: per phase the select's B (per dY chunk its prologue object and
    // identity tap, then the eq epilogue object: index - ph == 0) and output
    // rows, the merge's output; the selects' sums (unused) in one buffer.
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.pool()) continue;
      if (!host_pool(k)) return false;
    }
    // FromDx2: per phase the weights and output rows, the merge's output (the
    // identity conv's input).
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.phase()) continue;
      if (!host_dx2(k)) return false;
    }
    // FromUp: the dX block's B (per dY chunk its prologue object, then its 9
    // taps), its rows, the split's rows (read from padded row 0: the identity
    // conv's whole read).
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.upsample() || S[k].input_plan.upsample_stage()) continue;
      if (!host_from_up(k)) return false;
    }
    return true;
  }

  bool bind() {
    targets = std::vector<Targets>(stream.size());
    for (const auto& stage:field_rows_sources)
      for (const auto& source:stage) source.bind(targets);
    for (const auto& stage:raw_rows_sources)
      for (const auto& source:stage) source.second.bind(targets);
    for(const auto& stage:canonical_rows_sources)for(const auto& source:stage)if(source.rows) {
      TORCH_CHECK(source.tensor && source.stamp && allocation_matches(source.stamp,*allocation_from_tensor(*source.tensor)),
          "backward canonical source changed before dispatch");
      targets.at(source.stream_index)={{0,{{allocation_from_tensor(*source.tensor)->bo,0}}},{2,{{source.rows->bo,0}}}};
    }
    for (const auto& saved:saved_projections)
      for (const auto* projection:{&saved.gradient,&saved.input,&saved.buffer})
        if (*projection) bind_projection_output((*projection)->format,g,targets);
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.upsample_stage()) continue;
      if (!bind_up(k)) return false;
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!up_rows[k]) continue;  // FromUp: [the dX conv,] the split
      if (!bind_from_up(k)) return false;
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!pool3[k]) continue;
      if (!bind_pool3(k)) return false;
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!merged[k] || pool3[k]) continue;  // FromDx2, FromPool 2x2
      if (!bind_merge(k)) return false;
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.transposed()) continue;
      if (!bind_dxt(k)) return false;
    }
    for (size_t k = 0; k < n_st; ++k) {
      if (!(this->*stage_handlers[k]->bind)(k)) return false;
    }
    return true;
  }

  void results() {
    for(const auto& stage:canonical_rows_sources)for(const auto& source:stage)if(source.rows) {
      TORCH_CHECK(source.tensor && source.stamp && allocation_matches(source.stamp,*allocation_from_tensor(*source.tensor)),
          "backward canonical source changed during dispatch");
      const auto& tensor=*source.tensor;
      // dX already paid for the canonical dY import. Publish only the
      // completed, whole 1x1 raster; the dW rechecks its grid and extent.
      if(tensor.dim()==4 && tensor.size(1)<=128 && tensor.size(2)==1 && tensor.size(3)==1) {
        auto rows=g.row_value(source.rows,tensor.size(1),0,true);
        rows->zero_channels=true;
        auto* allocation=allocation_from_tensor(tensor);
        std::lock_guard<std::mutex> lock(allocation->packed_mutex);
        TORCH_CHECK(allocation_matches(source.stamp,*allocation),"backward dY raster changed before publication");
        allocation->imported_raster=std::move(rows);
        allocation->imported_raster_shape=tensor.sizes().vec();
        allocation->imported_raster_stamp=source.stamp;
      }
    }
    g_chain_bwd_runs.fetch_add(1, std::memory_order_relaxed);
    phase.emplace("npu_chain.bwd_results");
    for (const auto& exact : bn_exact_copies)
      if (exact) g_bn_device_exact_handoffs.fetch_add(1, std::memory_order_relaxed);
    // A transposed dX's dY phases (TransposedSplit::phases): attached to dY
    // before any node finishes (finish_node releases arguments), so the conv
    // backward node, which runs after this submission for its dW, reads them
    // in place (dw_by_3x3, TransposedPhases).
    for (size_t k = 0; k < n_st; ++k) {
      const auto* split = S[k].input_plan.transposed();
      if (!split || (!split->phases && !compact_splits[k])) continue;
      const auto& source = planned_tensor(split->operands.gradient);
      auto pr = std::make_shared<XdnaPhaseRows>();
      if (compact_splits[k]) {
        TORCH_CHECK(allocation_matches(dxt_source[k],*allocation_from_tensor(source)),
                    "compact split: source changed before dW publication");
        pr->dw_compact = g.row_value(dxt_compact[k],12,64,true);
        pr->dw_compact->zero_channels = true;
      } else {
        const int64_t c = 4 * Grid::bw(cdy[k]);
        pr->phases = g.rows_tensor(dxt_rows[k], c, c, true);
      }
      attach_phase_rows(source, std::move(pr));
      g_phase_rows_attached.fetch_add(1, std::memory_order_relaxed);
    }
    for (const auto& st : S)
      for (const auto& effect : st.results.deferred) lazy[size_t(effect.node)] = effect.kind;

    for (size_t k = 0; k < n_st; ++k) {
      const auto& publication = S[k].results.publication;
      if (std::holds_alternative<backward_results::NoNode>(publication)) continue;
      auto& n = node(k);
      // The BatchNorm backward's sum reads both sources through an enabled
      // prologue, which zeroes the padding rows, and the act-backward
      // epilogue stores g masked to the valid pixels (epilogue_half); Grid::out
      // clears the margins: a dW may read these rows in place as dY
      // (conv_direct_input).
      const bool zero_padding = stage_handlers[k]->epilogue || std::string(stage_handlers[k]->kind) == "bnb";
      const auto* compact = compact_sigmoid_output(k) ? &output_plans[k].rows : nullptr;
      auto r = g.rows_tensor(out[k], cw_r[k], copy_gradient(k) ? 128 : 0, zero_padding, true, compact);
      // bind_unary_backward passes the logical channel count to tag 7.
      // unary_export_part clears all invalid lanes *after* the derivative.
      // Publish that guarantee so odd-channel dY can bind its existing
      // partial co64/co128 row without a host pack.
      if (unary_backward(k)) virtual_value_of(r)->rows->zero_channels = true;
      if (std::holds_alternative<backward_results::DxRows>(publication)) {
        // The dX now (its slices' readers may run before the node, which then
        // runs for its dW only: LazyResult::DwOnly).
        if (auto so = n.outputs[0].lock()) adopt_result(so, n.out_meta[0], std::move(r), n.op);
        continue;
      }
      if (std::holds_alternative<backward_results::Rows>(publication)) {
        std::vector<at::Tensor> res;
        res.push_back(std::move(r));
        finish_node(n, std::move(res));
        continue;
      }
      if (std::holds_alternative<backward_results::OutRows>(publication)) {
        publish_out_rows(n, std::move(r));
        continue;
      }
      if (std::holds_alternative<backward_results::EpilogueRows>(publication)) {
        // Sums of g and of g times the BatchNorm input, for a BatchNorm
        // backward the host runs (its rows kernel takes them).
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
      if (observe_bn_rows) {
        const auto& input = *tensor_arg(n, 1);
        const auto z = bn_input[k] ? bn_input[k] : rows_of(input);
        TORCH_CHECK(z && z->npu, "BN diagnostic lost its bound input rows");
        const auto e = size_t(S[k].src);
        const auto dx_storage = n.outputs[0].lock();
        observed_bn_rows.push_back({n.seq,
            reinterpret_cast<uintptr_t>(input.storage().unsafeGetStorageImpl()),
            reinterpret_cast<uintptr_t>(dx_storage.get()),
            copy_observed_rows(*z, input.sizes(), !z->npu->host_dirty),
            copy_observed_rows(*g.row_value(out[e], cw_r[k]), input.sizes(), true),
            copy_observed_rows(*virtual_value_of(r)->rows, input.sizes(), false)});
      }
      if (auto& bias = bn_bias[k]) {
        auto& conv = *order[bias->consumer];
        TORCH_CHECK(!conv.done && bn_bias_consumer(k) == bias->consumer,
                    "BN bias consumer changed before publication");
        if (const char* path = std::getenv("XDNA_DEBUG_BN_BIAS_PARTIALS")) {
          TORCH_CHECK(shim_bo_sync_from_device(bias->partials->bo) == 0,
                      "failed to read BN bias partials");
          const auto name = std::string(path) + "/bn-" + std::to_string(n.seq) + ".bin";
          auto* file = std::fopen(name.c_str(),"wb");
          TORCH_CHECK(file,"cannot write BN bias partials to ",name);
          const auto bytes = size_t(Grid::blocks(cw[k]))*kSumBytes;
          const auto size = std::fwrite(bias->partials->ptr,1,bytes,file);
          std::fclose(file);
          TORCH_CHECK(size==bytes,"short BN bias partial dump");
        }
        mark_device_dirty(bias->result);
        if (auto storage = conv.outputs[2].lock())
          adopt_result(storage,conv.out_meta[2],std::move(bias->result),conv.op);
        const auto mask = conv.inputs[9].toBoolList();
        conv.inputs[9] = c10::IValue(c10::List<bool>({mask.get(0),mask.get(1),false}));
      }
      // dgamma[64], dbeta[64] of chunk c at 4096, 4352 of object 2 c + 1 of
      // each block's sum B.
      const auto mask_out = n.inputs[9].toBoolList();
      const bool host_dg = mask_out.get(1) && n.outputs.size() > 1 && !bn_results[k][0].defined();
      const bool host_db = mask_out.get(2) && n.outputs.size() > 2 && !bn_results[k][1].defined();
      std::vector<float> dg(size_t(cw[k])), db(size_t(cw[k]));
      for (size_t ib = 0; (host_dg || host_db) && ib < bbuf[k].size(); ++ib) {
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
      for (size_t output = 1; output <= 2; ++output) {
        if (!mask_out.get(output) || output >= n.outputs.size()) continue;
        auto& device = bn_results[k][output - 1];
        if (device.defined()) {
          mark_device_dirty(device);
          res[output] = std::move(device);
          g_bn_device_parameter_gradients.fetch_add(1, std::memory_order_relaxed);
        } else {
          res[output] = host_result(n.out_meta[output], output == 1 ? dg.data() : db.data());
        }
      }
      finish_node(n, std::move(res));
    }
    g_chain_runs.fetch_add(1, std::memory_order_relaxed);
    g_chain_stages.fetch_add(n_st, std::memory_order_relaxed);
  }

};
// Source prerequisites remain explicit recipes. These handlers own normal
// stage phases, not separate forward/backward program-selection policy.
const std::map<std::string, Handler>& handlers() {
  static const std::map<std::string, Handler> registered{
    {"window.epilogue", {"epi", true, &Exec::declare_window_output, &Exec::prepare_epi_mask, &Exec::prepare_epi_rows,
                         &Exec::lower_window, &Exec::host_window, &Exec::bind_stage, nullptr, &Exec::describe_matrix_recipe, &Exec::declare_window_program_stages}},
    {"window.backward_coef", {"bnb", false, &Exec::declare_sum_output, &Exec::no_stage_data, &Exec::no_stage_data,
                              &Exec::lower_bn, &Exec::host_bn, &Exec::bind_bn, &Exec::declare_bn_geometry_streams, nullptr, &Exec::declare_bn_program_stages}},
    {"window.gradient_sum", {"sum", false, &Exec::declare_window_output, &Exec::no_stage_data, &Exec::no_stage_data,
                             &Exec::lower_window, &Exec::host_stage, &Exec::bind_stage, nullptr, &Exec::describe_matrix_recipe, &Exec::declare_window_program_stages}},
    {"window.dx", {"dx", false, &Exec::declare_window_output, &Exec::no_stage_data, &Exec::no_stage_data,
                   &Exec::lower_window, &Exec::host_window, &Exec::bind_stage, nullptr, &Exec::describe_matrix_recipe, &Exec::declare_window_program_stages}},
    {"window.upsample", {"up", false, &Exec::declare_window_output, &Exec::no_stage_data, &Exec::no_stage_data,
                         &Exec::lower_upsample, &Exec::host_up, &Exec::no_stage_data, &Exec::declare_upsample_geometry_streams, nullptr, &Exec::declare_upsample_program_stages}},
  };
  return registered;
}
}  // namespace backward_exec

std::unique_ptr<chain_exec::ExecBase> prepare_backward_chain(
    BackwardChain c, const std::vector<std::shared_ptr<DeferredNode>>& order,
    std::unordered_map<size_t, LazyResult>& lazy, std::shared_ptr<const step_graph::Dataflow> provenance) {
  return chain_exec::prepare<backward_exec::Exec>(backward_exec::contract, std::move(c), order, lazy, std::move(provenance));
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
  for (int k : sub.stages) {
    const auto& st = p.stages[size_t(k)];
    ChainStage cs;
    const auto& id = catalogue().stage_handlers.at("fwd").at(kKindNames[int(st.kind)]);
    cs.handler = &forward_exec::handlers().at(id);
    cs.node = size_t(st.node);
    cs.src = local_index(sub, st.src);
    cs.src2 = local_index(sub, st.src2);
    cs.im2col = st.im2col;
    cs.tconv = st.tconv;
    cs.phase_rows = st.phase_rows;
    cs.copy_input = st.copy_input;
    cs.combine = st.combine;
    cs.total = st.total;
    cs.row_init = st.row_init;
    cs.input_projections = st.input_projections;
    cs.pixel_unfold = st.pixel_unfold;
    cs.pixel_matrix = st.pixel_matrix;
    cs.unary_outputs = st.unary_outputs;
    cs.raster_unary = st.raster_unary;
    cs.subtract = st.subtract;
    cs.scalar = st.scalar;
    cs.scalar_tensor = st.scalar_tensor;
    cs.uniform_constant = st.uniform_constant;
    cs.parts = st.forward_parts;
    c.stages.push_back(cs);
  }
  return c;
}
BackwardChain backward_chain(const Plan& p, const Submission& sub) {
  BackwardChain c;
  for (int k : sub.stages) {
    const auto& st = p.stages[size_t(k)];
    BackwardStage bs;
    const auto& id = catalogue().stage_handlers.at("bwd").at(kKindNames[int(st.kind)]);
    bs.handler = id;
    bs.gradient_inputs = gradient_source::localize(backward_input_recipe(p.stages, sub, size_t(k)),
                                                  [&](int stage) { return local_index(sub, stage); });
    bs.mask = st.mask;
    TORCH_CHECK(st.kind != Kind::Epi || bs.mask, "backward epilogue has no planned mask");
    if (bs.mask) bs.mask->read();
    bs.results = st.results;
    for (const auto& term : st.extras) {
      const auto* rows = std::get_if<gradient_source::StageRows>(&term.source);
      bs.extras.push_back(gradient_source::localize(term, rows ? local_index(sub, rows->stage) : -1));
    }
    bs.node = size_t(st.node);
    bs.src = local_index(sub, st.kind == Kind::BnB ? st.src : -1);
    bs.consumer = local_index(sub, st.consumer);
    c.stages.push_back(bs);
  }
  for (size_t k = 0; k < c.stages.size(); ++k) c.stages[k].input_plan = plan_backward_inputs(c.stages, k);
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
