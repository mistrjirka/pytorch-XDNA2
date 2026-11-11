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
// TODO(d): weights are packed and streams joined at every run; cache them per
// structure key when the replay lands.
std::atomic<uint64_t> g_chain_runs{0}, g_chain_stages{0}, g_chain_bwd_runs{0}, g_boundary_source_snapshots{0}, g_merge_plans_used{0}, g_saved_source_bindings{0};
std::atomic<uint64_t> g_chain_replays{0};  // submissions run from their cached stream (ReplayArena)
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
void patch_targets(std::vector<uint32_t>& w, const Targets& t, ShimBo* base) {
  instruction_binding::relocate(w, shim_bo_address(base), [&](uint32_t argument, size_t region) -> std::optional<uint64_t> {
    const auto it = t.find(argument);
    if (it == t.end()) return std::nullopt;
    if (it->second.size() == 1 && region > 0) {
      const auto& one = it->second.front();
      TORCH_CHECK(one.off + region * kRegion < shim_bo_size(one.bo),
                  "XDNA chain: address patch outside the stage's buffer");
      return shim_bo_address(one.bo) + one.off + region * kRegion;
    }
    TORCH_CHECK(region < it->second.size(), "XDNA chain: address patch outside the stage's buffers");
    return shim_bo_address(it->second[region].bo) + it->second[region].off;
  });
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
using SelectedProgram = program_selection::Program;
// A structure's choice, reused while its declared kernels stay the same.
struct StepSelection {
  std::vector<program_partition::Requirement> requirements;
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
  bool on = false, lowered_on = false;
  std::vector<std::string> entries;
  std::vector<LoweredSubmission> lowered;
  std::vector<step_schedule::Kernels> schedules;
};
SubmissionLog& submission_log() {
  static auto* log = new SubmissionLog();
  return *log;
}
void log_submission(const ChainProgram& prog, const StreamList& stream, const std::vector<Targets>& targets,
                    ShimBo* base, const char* phase) {
  auto& log = submission_log();
  std::lock_guard<std::mutex> lock(log.mutex);
  // A selected image's name holds its cache path (it moves with every design
  // identity); which image runs is the partition's and coordination's check.
  const std::string name = prog.name.rfind("selected:", 0) == 0 ? "selected" : prog.name;
  if (log.lowered_on) log.lowered.push_back({name, phase, stream});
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
void submit(ChainProgram& prog, const StreamList& stream, std::vector<Targets>& targets, ShimBo* base,
            const char* phase) {
  std::lock_guard<std::mutex> program_lock(prog.mutex);
  TORCH_CHECK(prog.program, "XDNA submission has no program identity");
  const auto context = program_contexts().acquire(*prog.program);
  auto* kernel = context.get();
  struct Submitting {
    ChainProgram* was = g_submitting;
    explicit Submitting(ChainProgram* p) { g_submitting = p; }
    ~Submitting() { g_submitting = was; }
  } submitting(&prog);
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
  // Replay: the same keys and target addresses as this submission had last
  // time => its uploaded stream as it is (no join, patch or upload).
  std::shared_ptr<ReplayArena::Instr> cached;
  std::unique_lock<std::mutex> cached_lock;
  struct UsingInstr {
    ReplayArena::Instr* was = g_replay_instr;
    ~UsingInstr() { g_replay_instr = was; }
  } using_instr;
  std::vector<uint64_t> sig;
  if (g_replay) {
    {
      std::lock_guard<std::mutex> records(g_replay->instr_mutex);
      const size_t i = g_replay->next_instr++;
      if (i >= g_replay->instr.size()) g_replay->instr.resize(i + 1);
      if (!g_replay->instr[i]) g_replay->instr[i] = std::make_shared<ReplayArena::Instr>();
      cached = g_replay->instr[i];
    }
    cached_lock = std::unique_lock<std::mutex>(cached->mutex);
    g_replay_instr = cached.get();
    cached->last = ++g_replay_instr_clock;
    sig.push_back(shim_bo_address(base));
    for (size_t k = 0; k < stream.size(); ++k) {
      sig.push_back(std::hash<std::string>{}(stream[k].key));
      for (const auto& [arg, ts] : targets[k]) {
        sig.push_back(arg);
        for (const auto& t : ts) sig.push_back(shim_bo_address(t.bo) + t.off);
      }
    }
  }
  // A replayed flush owns its streams. The older non-arena copy is no
  // longer used, and this program's mutex proves its dispatch completed.
  // Keeping both copies can exhaust the instruction heap while the evictor
  // correctly skips the program currently submitting.
  if (cached) {
    for (auto& piece : prog.instr)
      if (piece.bo) shim_bo_free(piece.bo);
    prog.instr.clear();
  }
  auto& pieces = cached ? cached->pieces : prog.instr;
  if (cached && cached->can_replay(*prog.program, sig)) {
    g_chain_replays.fetch_add(1, std::memory_order_relaxed);
  } else {
    // A failed allocation or upload must not leave the old signature paired
    // with partially replaced instruction buffers on a later retry.
    if (cached) cached->sig.clear();
    ScopedMappedCpu prep_phase("npu_chain.join_upload");
    std::vector<std::vector<uint32_t>> joined(1);
    for (size_t k = 0; k < stream.size(); ++k) {
      if (stream[k].key.empty()) continue;
      auto w = prog.words.at(stream[k].key);
      patch_targets(w, targets[k], base);
      if (!joined.back().empty() && (joined.back().size() + w.size()) * 4 > kMaxDispatchInstrBytes) joined.emplace_back();
      join(joined.back(), w);
    }
    if (joined.back().empty()) joined.pop_back();
    // Another program's kernel group, or fewer dispatches: those BOs go.
    if (cached && (!cached->image || !(*cached->image == *prog.program))) cached->free();
    while (pieces.size() > joined.size()) {
      if (pieces.back().bo) shim_bo_free(pieces.back().bo);
      pieces.pop_back();
    }
    pieces.resize(joined.size());
    for (size_t i = 0; i < joined.size(); ++i) {
      const size_t bytes = joined[i].size() * 4;
      auto& pc = pieces[i];
      if (bytes > pc.bytes) {
        if (pc.bo) shim_bo_free(pc.bo);
        pc = {};
        pc.bo = alloc_instr_bo(kernel, bytes);
        if (!pc.bo) {
          size_t arena_bytes = 0, program_bytes = 0;
          if (g_replay) {
            std::lock_guard<std::mutex> records(g_replay->instr_mutex);
            for (const auto& in : g_replay->instr) {
              if (!in) continue;
              std::unique_lock<std::mutex> busy(in->mutex, std::defer_lock);
              if (in != cached && !busy.try_lock()) continue;
              for (const auto& piece : in->pieces)
                if (piece.bo) arena_bytes += piece.bytes;
            }
          }
          for (const auto& piece : prog.instr)
            if (piece.bo) program_bytes += piece.bytes;
          TORCH_CHECK(false, "failed to allocate the ", prog.name, " stream (requested ", bytes,
                      " B, active arena ", arena_bytes, " B, program cache ", program_bytes, " B): ", shim_last_error());
        }
        pc.bytes = bytes;
      }
      TORCH_CHECK(shim_bo_write(pc.bo, joined[i].data(), bytes, 0) == 0 && shim_bo_sync_to_device(pc.bo) == 0,
                  "failed to upload the ", prog.name, " stream: ", shim_last_error());
      pc.words = joined[i].size();
    }
    if (cached) {
      cached->program = prog.name;
      cached->image = prog.program;
      cached->sig = std::move(sig);
    }
  }
  ScopedMappedCpu run_phase(phase);  // dispatch and NPU wait
  ShimBo* data[5] = {base, base, base, base, base};
  for (const auto& pc : pieces) {
    Conv3x3wRun run;
    note_dispatch(kernel, prog.name);
    run.r = shim_run_kernel_start(kernel, 3, pc.bo, pc.words, data, 5);
    TORCH_CHECK(run.r, prog.name, " dispatch failed: ", shim_last_error());
    run.wait();
  }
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
    if (!r.npu || !r.base || !r.npu->ptr) return std::nullopt;
    const auto base = reinterpret_cast<uintptr_t>(r.base), storage = reinterpret_cast<uintptr_t>(r.npu->ptr);
    if (base < storage || (base - storage) % sizeof(uint16_t)) return std::nullopt;
    const window_inputs::RowStorage layout{r.strips, r.wp, r.rows, r.row_stride, r.block_stride, r.margin,
        int64_t((base - storage) / sizeof(uint16_t)), r.npu->bytes};
    return window_inputs::read_offset(layout, {wp, m_total, c, rows ? rows : read_rows, blk});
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
  at::Tensor rows_tensor(const std::shared_ptr<Conv3x3wPacked>& o, int64_t c, int64_t rs = 0,
                        bool zero_padding = false, bool sync = true) const {
    if (sync) {
      TORCH_CHECK(shim_bo_sync_from_device(o->bo) == 0, "failed to sync conv chain output: ", shim_last_error());
      o->host_dirty = false;
    }
    const auto layout = row_storage(c, o->bytes, rs);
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
  TORCH_INTERNAL_ASSERT(!n.done && !n.prepared_results,
                        "XDNA chain: a completed or staged node cannot be finished before its event");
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
      // A channel view (step_plan::channel_view) packs from one host copy of
      // it: host_rows reads contiguous NCHW. TODO: a strided converter would
      // read the view in place (revisit if src_rows shows the copy).
      std::shared_ptr<XdnaConvRows> r;
      if (t.is_contiguous() && t.storage_offset() == 0) {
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
        sg->source.sizes() != t.sizes() || !sg->source.is_contiguous()) {
      if (lazy_debug()) std::fprintf(stderr, "lazy chain input: a lazy value the prologue cannot apply\n");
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
  const auto geometry = conv_input_geometry::stem_shift(K, s, p, C);
  const int64_t dmin = geometry.first, G = geometry.groups, n = geometry.channels;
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
using SavedSource = std::variant<CompositeSource, PublishedRowSource>;
using SavedSources = scheduled_values::Store<row_declarations::Output, SavedSource>;

std::optional<PublishedRowSource> capture_published_rows(const DeferredNode& node) {
  if (!node.done || node.outputs.empty()) return std::nullopt;
  const auto storage = node.outputs[0].lock();
  auto* allocation = storage ? xdna_allocation_of(storage.get()) : nullptr;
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
std::optional<OutsideSource> published_row_input(const at::Tensor& tensor, const Grid& grid, int64_t channels,
                                               const PublishedRowSource& saved, std::vector<std::shared_ptr<void>>& keep) {
  if (channels <= 0 || saved.rows.row_stride <= 0 || !tensor_view_matches(tensor, saved.view)) return std::nullopt;
  auto* allocation = xdna_allocation_of(tensor.storage().unsafeGetStorageImpl());
  if (!allocation || allocation->pending_value.load(std::memory_order_acquire) ||
      !allocation_matches(std::optional<allocation_version::Stamp>{saved.version}, *allocation)) return std::nullopt;
  {
    std::lock_guard<std::mutex> lock(allocation->pending_mutex);
    if (allocation->pending_host_write) return std::nullopt;
  }
  OutsideSource source;
  source.rs = saved.rows.row_stride;
  for (int64_t block = 0; block < (channels <= source.rs ? 1 : channels / 128); ++block) {
    const auto target = grid.npu_rows(saved.rows, channels, 0, block);
    if (!target) return std::nullopt;
    source.at.push_back(*target);
  }
  keep.push_back(saved.rows.buffer);
  g_published_row_bindings.fetch_add(1, std::memory_order_relaxed);
  return source;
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

std::optional<SavedSource> capture_saved_source(const DeferredNode& node) {
  if (auto rows = capture_published_rows(node)) return SavedSource{std::move(*rows)};
  if (auto composite = capture_composite_source(node)) return SavedSource{std::move(*composite)};
  return std::nullopt;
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

struct ExecBase {
  const std::vector<std::shared_ptr<DeferredNode>>& order;
  const size_t n_st;
  const ExecutorContract& contract;
  const std::shared_ptr<const step_graph::Dataflow> provenance;
  std::shared_ptr<parameter_layout::Demands> packing;
  // Requirements, not ready packed values. Whole-source admission remains at use.
  std::vector<std::vector<parameter_layout::Request>> parameter_layouts;
  SavedSources* saved_sources = nullptr;
  size_t saved_consumer = 0;
  HostInputs host;
  StreamList stream;
  std::vector<StreamList> geometry_streams;  // typed descriptors, no buffer targets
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
      : order(o), n_st(stages), contract(spec), provenance(std::move(provenance)), parameter_layouts(stages), geometry_streams(stages) {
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
  void bind_parameter_versions() {
    for (auto& requests : parameter_layouts)
      for (auto& request : requests)
        if (request.value.producer) request.value.producer = order.at(*request.value.producer)->seq;
  }
  virtual bool prepare_metadata() = 0;
  virtual bool run() = 0;
  virtual step_schedule::Kernels declared_kernels() const { return program_stages; }
  virtual void declare_values(row_declarations::Table& values) const = 0;
  // Project handoffs only after every producer has declared its output layout.
  virtual void plan_row_handoffs(const row_declarations::Table&) {}
  virtual void require_saved_sources(SavedSources&, size_t, size_t) const {}
  void connect_saved_sources(SavedSources& values, size_t consumer, size_t event) {
    saved_sources = &values;
    saved_consumer = consumer;
    require_saved_sources(values, consumer, event);
  }
  void finish_saved_sources() {
    if (saved_sources) saved_sources->complete(saved_consumer);
    saved_sources = nullptr;
  }
  std::optional<step_graph::Tensor> primary_view(size_t node, std::optional<size_t> same_view_argument = std::nullopt) const {
    const auto& source = *order.at(node);
    if (source.out_meta.empty()) return std::nullopt;
    const auto& meta = source.out_meta[0];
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
    if (selected_kernels.empty() || stream.empty()) return false;
    const auto assigned = program_stream::align_schedule(program_stages, stream, program_stream::catalogue());
    segments.clear();
    std::vector<const SelectedProgram*> owners;
    for (size_t i = 0; i < stream.size(); ++i) {
      const auto* owner = selected_kernels.at(prerequisites + assigned[i]).get();
      if (owners.empty() || owners.back() != owner) {
        owners.push_back(owner);
        segments.push_back({nullptr, i, 0});
      }
      ++segments.back().count;
    }
    try {
      for (size_t s = 0; s < segments.size(); ++s) {
        const auto first = stream.begin() + segments[s].first;
        segments[s].program = selected_chain_program(*owners[s], StreamList(first, first + segments[s].count));
      }
    } catch (const std::runtime_error& error) {
      // A stream the design cannot build is missing coverage, not a resource
      // split. The compatibility path reports it and keeps the existing fallback.
      if (lazy_debug()) std::fprintf(stderr, "lazy %s: selected stream failed: %s\n", contract.what, error.what());
      segments.clear();
      return false;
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
      const auto first = stream.begin() + segment.first;
      const auto bound = targets.begin() + segment.first;
      std::vector<Targets> part(bound, bound + segment.count);
      chain_exec::submit(*segment.program, StreamList(first, first + segment.count), part, scratch->bo, contract.submission_label);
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
  }
  execution->bind_parameter_versions();
  return execution;
}

bool run_prepared(std::unique_ptr<ExecBase>& prepared) {
  if (!prepared) return false;
  if (!g_conv_engines.load() || !execution_enabled(prepared->contract)) {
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
  return execution->run();
}
}  // namespace chain_exec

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
    std::array<std::optional<row_declarations::Output>, 2> publications{};
  };
  struct TapRecipe {
    window_stream::TapRows recipe;
    program_partition::Requirement needs;
    int64_t blocks;
  };
  struct CoefficientWindow {
    coefficient_layout::Plan layout;
    WindowStream descriptor;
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
  std::vector<std::optional<std::pair<at::Tensor, at::Tensor>>> ic = per_stage<std::optional<std::pair<at::Tensor, at::Tensor>>>();
  std::vector<std::optional<conv_input_geometry::Plan>> transforms = per_stage<std::optional<conv_input_geometry::Plan>>();
  std::optional<conv_input_geometry::Shape> x0;
  // cin / cout: the padded widths the streams and buffers use (Grid::pad);
  // cin_r / cout_r: the tensors' channels (weights, parameters, results).
  std::vector<int64_t> cin = per_stage<int64_t>(), cout = per_stage<int64_t>(), cin_r = per_stage<int64_t>(), cout_r = per_stage<int64_t>();
  std::vector<const at::Tensor*> bias = per_stage<const at::Tensor*>(nullptr);
  std::vector<bool> s2 = per_stage<bool>(false), k1 = per_stage<bool>(false), k4 = per_stage<bool>(false),
                  pool = per_stage<bool>(false), tc = per_stage<bool>(false);
  std::vector<step_plan::PoolShape> psh = per_stage<step_plan::PoolShape>();
  std::vector<bool> mx = per_stage<bool>(false);
  size_t k0 = 0;  // the first conv (its input is x0)
  int64_t f0 = 1, gh = 0, gw = 0;
  bool up0 = false;
  Grid g = Grid(0, 0, 0);
  std::vector<std::vector<int>> users = per_stage<std::vector<int>>();
  // Per BatchNorm, every prologue that applies its coefficients (one coef
  // write each, in that consumer's layout; the first also saves the stats).
  std::vector<std::vector<CoefTarget>> coef = per_stage<std::vector<CoefTarget>>();
  std::vector<std::vector<CoefficientWindow>> coefficient_plans = per_stage<std::vector<CoefficientWindow>>();
  std::vector<bool> stats = per_stage<bool>(false);
  std::vector<float> mean_value = per_stage<float>(0.f);  // a mean stage's result (publish_mean_statistics)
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
    unary_fusion::Rejection reason;
  };
  // A rejected attachment becomes an NPU materialize stage over the same
  // producer rows. Its value and saved buffer remain one logical node.
  std::vector<std::optional<SeparateUnary>> unary_passes = per_stage<std::optional<SeparateUnary>>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> unary_buffer = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  struct LayoutAttachment { size_t producer; };
  using LayoutInput = std::variant<LayoutAttachment, program_stream::Required<window_stream::Materialize>>;
  std::vector<std::optional<LayoutInput>> layout_inputs = per_stage<std::optional<LayoutInput>>();
  std::vector<std::optional<WindowStream>> layout_streams = per_stage<std::optional<WindowStream>>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> layout_zero = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  // Their operations, as the conv's recipe requires them.
  std::vector<window_stream::Exports> export_recipes = per_stage<window_stream::Exports>();
  std::vector<std::optional<WindowStream>> export_streams = per_stage<std::optional<WindowStream>>();
  // x op c stages: source 0's prologue (prepare_sum_inputs, written by host_sum).
  std::vector<std::optional<ConstantPrologue>> constant_prologues = per_stage<std::optional<ConstantPrologue>>();
  std::vector<std::shared_ptr<void>> keep;  // alive until the submission ends
  std::vector<std::shared_ptr<Conv3x3wPacked>> out = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<std::optional<window_inputs::OutputBuffer>> output_plans = per_stage<std::optional<window_inputs::OutputBuffer>>();
  std::vector<std::optional<forward_row_values::Value>> row_values = per_stage<std::optional<forward_row_values::Value>>();
  std::vector<std::array<std::optional<forward_row_values::Source>, 2>> source_plans =
      per_stage<std::array<std::optional<forward_row_values::Source>, 2>>();
  std::vector<std::vector<std::shared_ptr<Conv3x3wPacked>>> stat = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(),
    bbuf = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(), param = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>(),
    saved = per_stage<std::vector<std::shared_ptr<Conv3x3wPacked>>>();
  std::vector<std::vector<Part>> parts = per_stage<std::vector<Part>>();
  std::vector<int64_t> part_chunks = per_stage<int64_t>(0);
  // A conv reading parts whose input a planned dW reads (S[k].copy_input):
  // per input block one sum-engine copy (its part times ones, the part's
  // prologue applied, padding zeroed) into copy_out, the input's value once
  // the submission completed (results), so the dW reads it in place.
  struct InputCopy {
    std::optional<NormalRecipe> recipe;  // declared with the schedule
    std::shared_ptr<Conv3x3wPacked> out;
    std::vector<size_t> streams;         // per copy: its stream
    // Per copy: the part and its block, or (planes) the part's 64-channel chunk.
    std::vector<std::pair<const Part*, int64_t>> blocks;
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
  std::vector<MergeRun> merge_runs;
  std::vector<std::vector<size_t>> sk = per_stage<std::vector<size_t>>();
  std::vector<size_t> split_st = per_stage<size_t>(0);  // a declared split producer's first stream
  std::vector<size_t> mx_st = per_stage<size_t>(0);     // a max-mode pool's first stream (one per 64-channel chunk)
  std::vector<size_t> coef_stream;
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
                 (g.B * g.H * g.W * Grid::bw(cin[k])) % 256 == 0 && !(s2[k] && S[k].phase_rows)) {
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
    if (transforms[k] || tc[k] || k1[k] || k4[k]) return;
    parameter_layouts[k].push_back(parameter_layout::forward(*provenance, {int(S[k].node), 1}, s2[k],
        std::holds_alternative<SplitRows>(auxiliary[k]), bool(bias[k])));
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
      for (const auto& target : coef[k]) {
        const size_t consumer = size_t(target.stage);
        const auto declare = S.at(consumer).handler->coefficient_destination;
        TORCH_CHECK(declare, "coefficient consumer has no declared prologue layout");
        auto layout = (this->*declare)(consumer, Grid::blocks(cin[k]), Grid::bw(cin[k]) / 64, target.slot);
        WindowStream descriptor;
        descriptor.groups = 1;
        descriptor.wp = 18;
        descriptor.chunks = descriptor.coef = Grid::bw(cin[k]) / 64;
        descriptor.coef_slot = layout.object_stride;
        coefficient_plans[k].push_back(CoefficientWindow{std::move(layout), std::move(descriptor)});
      }
    }
  }

  bool prepare_metadata() override {
    if (!geometry()) return false;
    resolve_unary_passes();
    declare_coefficient_layouts();
    ghalf = Grid(g.B, g.H / 2, g.W / 2);
    gup = Grid(g.B, g.H / 2, g.W / 2);
    gfull = Grid(g.B, 2 * g.H, 2 * g.W);
    declare_outputs();
    declare_auxiliary();
    for (size_t k = 0; k < n_st; ++k)
      if (const auto declare = S[k].handler->declare_packing) (this->*declare)(k);
    declare_composite_parts();
    if (!plan_inputs()) return false;
    declare_normal_windows();
    prerequisite_streams();
    for (size_t k = 0; k < n_st; ++k)
      if (const auto declare = S[k].handler->declare_geometry_streams) (this->*declare)(k);
    declare_forward_schedule();
    return true;
  }

  void require_saved_sources(SavedSources& values, size_t consumer, size_t event) const override {
    for (const auto& stage : S)
      if (stage.parts && stage.parts->fixed() && stage.parts->producer && *stage.parts->producer < event)
        values.require({*stage.parts->producer, 0}, consumer);
    for (const auto& plan : normal_windows)
      if (plan)
        for (const auto& output : plan->publications)
          if (output && output->node < event) values.require(*output, consumer);
  }

  void declare_values(row_declarations::Table& values) const override {
    std::vector<size_t> nodes;
    for (const auto& stage : S) nodes.push_back(stage.node);
    for (size_t k = 0; k < n_st; ++k) {
      if (!row_values[k]) continue;
      const auto value = row_declarations::globalize(*row_values[k], nodes);
      if (S[k].channel_init) {
        TORCH_CHECK(value, "written row value has no global producer");
        values.declare_written(*provenance, S[k].node, {S[k].channel_init->value.view, *value});
        continue;
      }
      const auto view = primary_view(S[k].node, S[k].handler->same_view_argument);
      if (view && value) values.declare({S[k].node, 0}, {*view, *value});
    }
  }
  void plan_row_handoffs(const row_declarations::Table& values) override {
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
    declare_global_windows(values);
  }

  bool prepare_data() {
    prepare_transforms();
    return buffers() && sources();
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
    return transforms[k] ? transforms[k]->weight : shape(*tensor_arg(node(k), 1));
  }
  bool shifted_input(size_t k) const {
    return transforms[k] && std::holds_alternative<conv_input_geometry::StemShift>(transforms[k]->transform);
  }
  const at::Tensor* conv_x(size_t k) { return ic[k] ? &ic[k]->first : tensor_arg(node(k), 0); }
  const at::Tensor* conv_w(size_t k) { return ic[k] ? &ic[k]->second : tensor_arg(node(k), 1); }
  size_t source_count(size_t k) const {
    return s2[k] || tc[k] ? 0 : S[k].handler->inputs;
  }
  bool plan_inputs() {
    using namespace forward_row_values;
    for (size_t k = 0; k < n_st; ++k) {
      for (size_t i0 = 0; i0 < source_count(k); ++i0) {
        // c - x, c * x, c + x: source 0 is the tensor (argument 1); source 1
        // (ones) is no argument, so its declaration stays the unread constant.
        const size_t i = S[k].scalar_tensor ? 1 - i0 : i0;
        const int parent = i ? S[k].src2 : S[k].src;
        if (parent >= 0) {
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
    TORCH_CHECK(out[value.producer], "forward producer rows are not allocated");
    Src s;
    for (size_t b = 0; b < value.blocks; ++b)
      s.at.push_back({out[value.producer]->bo, uint64_t(b) * uint64_t(value.rows.block_stride) * 2});
    s.rs = value.rows.row_stride;
    s.coef = forward_row_values::coefficient_stage(value).has_value();
    if (const auto* act = std::get_if<forward_row_values::Activation>(&value.transform)) s.seg = act_segment(act->slope);
    return s;
  }
  std::optional<Src> source(size_t k, int i) {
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
      input = &ic[stage]->first;
    }
    TORCH_CHECK(input, "forward boundary source has no tensor");
    const auto& t = *input;
    if (saved_sources && normal_windows[k]) {
      const auto& output = normal_windows[k]->publications[size_t(i)];
      const auto* publication = output ? saved_sources->find(*output) : nullptr;
      if (const auto* rows = publication ? std::get_if<PublishedRowSource>(publication) : nullptr)
        if (auto published = published_row_input(t, g, cin[k], *rows, keep)) {
          s.at = std::move(published->at);
          s.rs = published->rs;
          return s;
        }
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
    auto v = consumable_value_of(*tensor_arg(node(k), 0));
    if (!v || v->rows || v->composite != XdnaVirtualValue::Composite::None) return true;  // not a cat / upsample
    bool cat = v->segments.size() > 1;
    for (const auto& sg : v->segments) cat = cat || sg.up != 1;
    if (!cat) return true;
    // TODO(step 5): a 1x1 or stride-2 conv of a cat / upsample (not in the
    // benchmark set's census).
    if (k1[k] || s2[k] || tc[k]) return false;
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
        ? saved_sources->find({*S[k].parts->producer, 0}) : nullptr;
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
      if (!sg.scale.empty() || sg.act != XdnaAct::None) pt.src.seg = sg;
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
    const auto descriptor = window_stream::describe(plan.split.recipe, split_src[k]->rs);
    split_st[k] = stream.size();
    for (int64_t block = 0; block < plan.blocks; ++block) add_stream(stream, descriptor);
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
    for (int64_t output = 0; output < plan.blocks; ++output) {
      for (int phase = 0; phase < 4; ++phase) add_stream(stream, descriptor);
      stream.push_back(geometry_streams[k].at(0));
    }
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
      add_stream(geometry_streams[k], g.merge(Grid::bw(cout[k]) / 64));
      return;
    }
    if (!s2[k]) return;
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
    add_stream(geometry_streams[k], s);
  }
  void streams_s2(size_t k) {
    emit_split(k);
    for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
      sk[k].push_back(stream.size());
      stream.push_back(geometry_streams[k].at(0));
    }
  }

  void declare_max_geometry_streams(size_t k) {
    if (!mx[k]) return;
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
    add_stream(geometry_streams[k], s);
  }
  void streams_max(size_t k) {
    emit_split(k);
    mx_st[k] = stream.size();
    for (int64_t ch = 0; ch < cin[k] / 64; ++ch) stream.push_back(geometry_streams[k].at(0));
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
      const int64_t n = copy.planes ? (pt.c + 63) / 64 : int64_t(pt.src.at.size());
      for (int64_t b = 0; b < n; ++b) {
        copy.streams.push_back(stream.size());
        copy.blocks.push_back({&pt, b});
        add_stream(stream, descriptor);
      }
    }
  }
  void host_input_copy(size_t k) {
    auto& copy = input_copy[k];
    for (const auto& [pt, b] : copy.blocks) {
      const int64_t planes = copy.planes ? 1 : 2;
      auto bb = acquire_packed(static_cast<size_t>(2 * planes) * kObj);
      auto* o = static_cast<uint8_t*>(bb->ptr);
      for (int64_t ch = 0; ch < planes; ++ch) {
        const int64_t chunk = copy.planes ? b : b * 2 + ch;
        object(o + static_cast<size_t>(ch * 2) * kObj, pt->src, chunk, pt->c);
        object(o + static_cast<size_t>(ch * 2 + 1) * kObj, Src{}, chunk, pt->c);
      }
      copy.b.push_back(bb);
      sync(bb);
    }
  }
  void bind_input_copy(size_t k) {
    auto& copy = input_copy[k];
    for (size_t i = 0; i < copy.streams.size(); ++i) {
      const auto& [pt, b] = copy.blocks[i];
      auto& t = targets[copy.streams[i]];
      t[1] = {{copy.b[i]->bo, 0}};
      if (copy.planes) {
        // Chunk b of the part (64 channels of its rows, block by block) into
        // chunk ch0 + b of the output: block q / 2, channels 64 (q % 2).
        const int64_t per = pt->src.rs / 64, q = pt->ch0 + b;
        Target in = pt->src.at[size_t(b / per)], out = g.block(copy.out, cin[k], q / 2, true);
        in.off += static_cast<uint64_t>(b % per) * 128;
        out.off += static_cast<uint64_t>(q % 2) * 128;
        t[0] = {in, copy.ones};
        t[2] = {out};
        continue;
      }
      t[0] = {pt->src.at[size_t(b)], copy.ones};
      t[2] = {g.block(copy.out, cin[k], pt->ch0 / 2 + b, true)};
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
      for (size_t b = 0; b < pt.src.at.size(); ++b) {
        sources.emplace_back(per, pt.src.rs);
        if (!pt.merged) continue;
        merge_runs.push_back({&pt, b, stream.size()});
        add_stream(stream, g.merge(pt.src.rs / 64));
      }
    }
    streams_input_copy(k);
    if (bias[k]) sources.emplace_back(1, 64);
    // Keep the composite ABI's explicit list even for one source buffer.
    window_stream::MatrixOperands operands{part_chunks[k] + int64_t(bool(bias[k])),
        window_stream::SourceRows{std::move(sources)}, std::nullopt, 1, 0};
    if (bias[k]) operands.classes = std::array<int64_t, 5>{part_chunks[k], 1, 0, 0, 0};
    auto matrix = recipe.taps.matrix;
    matrix.exports = recipe.exports;
    const auto s = window_stream::describe(matrix, std::move(operands));
    if (!exports[k].empty()) export_streams[k] = s;
    for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
      sk[k].push_back(stream.size());
      add_stream(stream, s);
    }
  }

  window_stream::Normal describe_conv_recipe(size_t k) {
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
  WindowStream describe_normal_window(size_t k, const InputLayouts& inputs) {
    return window_stream::describe(normal_recipes.at(k).value().recipe, inputs);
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
      if (complete) normal_windows[k] = NormalWindow{inputs, describe_normal_window(k, inputs)};
    }
  }
  void declare_global_windows(const row_declarations::Table& values) {
    for (size_t k = 0; k < n_st; ++k) {
      const auto describe = S[k].handler->describe_normal_recipe;
      const size_t count = source_count(k);
      if (!describe || !count || normal_windows[k]) continue;
      InputLayouts inputs{};
      std::array<std::optional<row_declarations::Output>, 2> publications{};
      bool complete = true;
      for (size_t i = 0; i < count; ++i) {
        const auto& source = source_plans[k][i];
        if (const auto* value = source ? std::get_if<forward_row_values::Value>(&*source) : nullptr) {
          inputs[i] = {value->rows.row_stride, value->blocks};
          continue;
        }
        const auto* argument = source ? std::get_if<forward_row_values::Argument>(&*source) : nullptr;
        const auto* read = argument ? provenance->read(argument->node, argument->operand) : nullptr;
        const auto* value = read ? row_declarations::primary_rows(values, *provenance, *read) : nullptr;
        const bool primary = value != nullptr;
        if (!value && read) value = row_declarations::written_rows(values, *provenance, *read);
        const auto rows = value ? row_declarations::merge_source(*value, {g.wp, g.m_total, cin[k], g.read_rows, 0})
                                : std::nullopt;
        if (!rows) { complete = false; break; }
        inputs[i] = {rows->row_stride, rows->blocks};
        // TODO(B4): requested written snapshots need their own bounded store
        // key/capture path. Never alias them to output zero. Live validated
        // rows remain available, but an intervening host read may repack.
        if (primary && std::holds_alternative<forward_row_values::Identity>(value->value.transform))
          publications[i] = row_declarations::Output{*read->producer, 0};
      }
      if (complete) normal_windows[k] = NormalWindow{inputs, describe_normal_window(k, inputs), LayoutContract::Conditional, publications};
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
    return describe_normal_window(k, inputs);
  }
  void streams_conv(size_t k) {
    const auto s = normal_window(k);
    if (!exports[k].empty()) export_streams[k] = s;
    for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
      sk[k].push_back(stream.size());
      add_stream(stream, s);
    }
  }

  void streams_coef(size_t k) {
    for (size_t d = 0; d < coefficient_plans[k].size(); ++d) {
      const auto& plan = coefficient_plans[k][d];
      for (auto placement : plan.layout.writes) {
        placement.save_statistics = placement.save_statistics && d == 0;  // the stats once per BatchNorm
        coef_runs.push_back({k, d, placement});
        coef_stream.push_back(stream.size());
        add_stream(stream, plan.descriptor);
      }
    }
  }

  void streams_sum(size_t k) {
    const auto s = normal_window(k);
    if (!exports[k].empty()) export_streams[k] = s;
    for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) {
      sk[k].push_back(stream.size());
      add_stream(stream, s);
    }
  }

  void host_tconv(size_t k) {
    const auto& o = *tcr[k].x;
    const auto& weight = *conv_w(k);
    ensure_host_current(weight);
    const auto w = cpu_alias(weight).contiguous();
    const int64_t n = cin[k] / 64, nob = Grid::blocks(cout[k]), nb = bias[k] ? 1 : 0;
    const auto& taps = kStride2Taps[3];
    const auto& plan = std::get<TransposedRows>(auxiliary[k]);
    tcr[k].out_block = plan.block_bytes;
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
    const bool whole = parts[k].empty() && !k1[k] && !k4[k] && chunks == weight.size(1) / 64;
    const auto* request = parameter_layout::packing_request(parameter_layouts[k], {int(S[k].node), 1});
    const int64_t f_s2 = request ? std::get<parameter_layout::Forward>(request->packing).stride2 : 0;
    if (whole && request) request_parameter_layout(*request, weight);
    const bool w_on_npu = whole && request && npu_adam_current(weight, false, 10, f_s2);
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
        const bool pro = !s2[k] || split_rows(k);
        std::vector<int> c0, tap;
        for (int64_t ch = 0; ch < chunks; ++ch) {
          c0.push_back(int(ch * R::kKStep));
          tap.push_back(4);
        }
        std::vector<uint8_t> taps(c0.size() * kObj);
        xdna_conv3x3w_pack_weights_plan_bfp16(wptr, taps.data(), int(cout_r[k]), int(cin_r[k]), int(c0.size()), c0.data(),
                                              tap.data(), int(ob));
        const size_t per = pro ? 2 : 1, nb = bias[k] ? 1 : 0;
        // Statistics' geometry object or the exports' tag-7 packet last (they
        // are exclusive per stream).
        auto bb = acquire_packed(((size_t(chunks) + nb) * per + (stats[k] || !exports[k].empty() ? 1 : 0)) * kObj);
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
        if (!exports[k].empty()) write_export_packet(k, b + (size_t(chunks) + nb) * per * kObj);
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
        const bool pro = split_rows(k) != nullptr;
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
      const size_t b_bytes = static_cast<size_t>(10 * chunks + nb + (stats[k] || !exports[k].empty() ? 1 : 0)) * kObj;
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
      if (!exports[k].empty()) write_export_packet(k, b + static_cast<size_t>(10 * chunks + nb) * kObj);
      bbuf[k].push_back(bb);
      sync(bb);
    }
    host_input_copy(k);
  }

  unary_parameters::Export unary_record(const UnaryExport& output) {
    const size_t u = output.stage;
    if (S[u].channel_init) {
      const auto& copy = S[u].channel_init->value.assignments.at(0);
      TORCH_CHECK(output.output < 2, "channel initialization has only placed and zero outputs");
      return {output.output == 0 ? unary_parameters::Operation{unary_parameters::ChannelPlace{uint32_t(copy.first)}}
                                 : unary_parameters::Operation{unary_parameters::ChannelZero{}},
              0, uint32_t(copy.channels)};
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
  void streams_unary(size_t k) {
    if (!unary_passes[k]) return;
    sk[k].push_back(stream.size());
    add_stream(stream, unary_passes[k]->stream.recipe);
  }
  void host_unary(size_t k) {
    if (!unary_passes[k]) return;
    auto packet = acquire_packed(kObj);
    std::vector<unary_parameters::Export> outputs;
    for (size_t output = 0; output < size_t(unary_exports(k).count); ++output)
      outputs.push_back(unary_record({k, output}));
    window_exports::write_packet(static_cast<uint32_t*>(packet->ptr), unary_passes[k]->stream.recipe,
                                 {g.wp, g.H, g.m_total}, uint32_t(cout_r[size_t(S[k].src)]), outputs);
    sync(packet);
    bbuf[k].push_back(std::move(packet));
  }
  void bind_unary(size_t k) {
    if (!unary_passes[k]) return;
    const size_t producer = size_t(S[k].src);
    auto& target = targets[sk[k].at(0)];
    target[0] = {g.block(out[producer], cout[producer], 0)};
    target[1] = {{bbuf[k].at(0)->bo, 0}};
    for (size_t output = 0; output < size_t(unary_exports(k).count); ++output)
      target[2].push_back(g.block(unary_output({k, output}), cout[k], 0, true));
  }
  void declare_unary_program_stages(size_t k) {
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
    for (int64_t ob = 0; ob < Grid::blocks(cin[k]); ++ob) {
      // Statistics (a mean): the geometry object last (conv3x3w B_stat_tap).
      auto bb = acquire_packed(static_cast<size_t>(2 * cb + (exports[k].empty() ? 0 : 1) + (stats[k] ? 1 : 0)) * kObj);
      auto* b = static_cast<uint8_t*>(bb->ptr);
      for (int64_t ch = 0; ch < cb; ++ch) {
        // Each source's own channels: its prologue zeroes channels past them,
        // and a product's broadcast source has one.
        for (size_t j = 0; j < 2; ++j)
          object(b + static_cast<size_t>(ch * 2 + j) * kObj, src[k][j], ob * cb + ch, channels[j]);
        if (S[k].subtract) negate_prologue(b + static_cast<size_t>(ch * 2 + 1) * kObj);
        if (constant_prologues[k]) write_constant_prologue(b + static_cast<size_t>(ch * 2) * kObj, *constant_prologues[k], ob * cb + ch);
      }
      if (!exports[k].empty()) write_export_packet(k, b + static_cast<size_t>(2 * cb) * kObj);
      if (stats[k]) object(b + static_cast<size_t>(2 * cb) * kObj, Src{}, 0, cin[k]);
      bbuf[k].push_back(bb);
      sync(bb);
    }
  }

  void host_sum(size_t k) { host_sum_sources(k, {add_source_channels(k, 0), add_source_channels(k, 1)}); }

  void host_coef(size_t k) {
    auto& n = node(k);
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
    // param[k]: per coefficient target its blocks (the prologue header is
    // the target's); saved[k]: per block, written by the first target's run.
    const int64_t blocks = Grid::blocks(cin[k]);
    for (const auto& target : coef[k])
      for (int64_t ib = 0; ib < blocks; ++ib) {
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
        if (target.slope != 1.f) geo.seg = act_segment(target.slope);
        object(o.data(), geo, 0, cin[k]);
        std::memcpy(p + 3072, o.data() + 3072, 32);
        param[k].push_back(pp);
        sync(pp);
      }
    for (int64_t ib = 0; ib < blocks; ++ib)
      saved[k].push_back(acquire_npu_out(kObj));  // the backward parameter object it saves mean, invstd into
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
  }

  // mean of a sum stage's whole output: that stream's per-channel sums.
  bool declare_mean_relations(size_t k) {
    const int p = S[k].src;
    if (p < 0 || size_t(p) >= k) return skip("a mean without its producer");
    const std::string kind = S[size_t(p)].handler->kind;
    if (kind != "add" && kind != "unary") return skip("a mean without supported producer rows");
    stats[kind == "add" ? size_t(p) : k] = true;
    return true;
  }
  void declare_mean_output(size_t k) {
    if (stats[k]) output_plans[k] = g.output_plan(g.gs * kSumGroupRows, cout[k]);
  }
  void allocate_mean(size_t k) { if (stats[k]) allocate_rows(k); }
  void declare_mean_stream(size_t k) {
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
    if (!stats[k]) return;
    const auto& descriptor = mean_passes.at(k).value().recipe;
    for (int64_t block = 0; block < Grid::blocks(cout[k]); ++block) {
      sk[k].push_back(stream.size());
      add_stream(stream, descriptor);
    }
  }
  void host_mean(size_t k) { if (stats[k]) host_sum_sources(k, {cin_r[k], cin_r[k]}); }
  void bind_mean(size_t k) { if (stats[k]) bind_sum_inputs(k); }
  void declare_mean_program_stages(size_t k) {
    if (stats[k]) program_stages.insert(program_stages.end(), size_t(Grid::blocks(cout[k])), mean_passes.at(k).value().needs);
  }
  void mean_from_statistics(size_t k, const XdnaChannelStats& st) {
    // Accumulate the existing per-channel FP32 results and round only once.
    double total = 0;
    for (int64_t c = 0; c < cin_r[k]; ++c) total += st.sum[size_t(c)];
    mean_value[k] = S[k].total ? float(total) : float(total / (st.count * double(cin_r[k])));
    g_mean_stages.fetch_add(1, std::memory_order_relaxed);
  }
  void publish_mean_statistics(size_t k, size_t source, XdnaChannelStats& st) {
    if (S[source].handler->publish_statistics != &Exec::publish_mean_statistics || size_t(S[source].src) != k) return;
    mean_from_statistics(source, st);
  }
  void results_mean(size_t k) {
    if (stats[k]) {
      const auto sums = read_statistics(k);
      TORCH_CHECK(sums, "a reduction pass has no statistics buffer");
      mean_from_statistics(k, *sums);
    }
    std::vector<at::Tensor> res;
    res.push_back(host_result(node(k).out_meta[0], &mean_value[k]));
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

  void results_rows(size_t k) {
    // A sum stream enables the prologue of both sources, which zeroes them at
    // the grid's padding positions, so every sum output (an activation copy,
    // an elementwise result such as a loss gradient) holds zeros there and its
    // margins are cleared: a dW may read it in place (conv_direct_input).
    // Each source's prologue also zeroes the channels past its own (host_sum,
    // a constant prologue writes only real channels), so the row's channels
    // past cout_r read 0: a 1- or 3-channel loss gradient is a dW's dY too.
    const bool sum = std::string(S[k].handler->kind) == "add";
    auto r = g.rows_tensor(out[k], cout_r[k], 0, sum);
    if (sum) virtual_value_of(r)->rows->zero_channels = true;
    auto st = read_statistics(k);
    if (st) {
      for (size_t source = 0; source < n_st; ++source)
        if (const auto publish = S[source].handler->publish_statistics) (this->*publish)(k, source, *st);
    }
    if (!node(k).out_meta.empty() && node(k).out_meta[0].alias_arg > 0) {
      // An out= overload (mul.out): the rows publish into that allocation.
      // Its statistics (a mean's) were published above.
      publish_out_rows(node(k), std::move(r));
      return;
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
      return;
    }
    if (st) attach_channel_stats(r, std::move(st));
    std::vector<at::Tensor> res;
    res.push_back(std::move(r));  // not an initializer list: it would copy (adopt_result moves only sole refs)
    finish_node(node(k), std::move(res));
  }

  conv_input_geometry::Shape stage_shape(size_t k) { return shape(*tensor_arg(node(k), 0)); }

  void declare_conv_geometry(size_t k) {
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
    // A transposed conv's weight is (cin, cout, 4, 4).
    cout_r[k] = tensor_arg(node(k), 1)->size(tc[k] ? 1 : 0);
    if (node(k).inputs[2].isTensor() && node(k).inputs[2].toTensor().defined())
      bias[k] = &node(k).inputs[2].toTensor();
  }

  bool declare_coefficient_relations(size_t b) {
    if (S[b].src < 0 || size_t(S[b].src) >= n_st) return skip("coefficient source has no declared stage");
    stats[size_t(S[b].src)] = true;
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
    gh = up0 ? 2 * (*x0)[2] : (*x0)[2] / f0;
    gw = up0 ? 2 * (*x0)[3] : (*x0)[3] / f0;
    for (size_t k = 0; k < n_st; ++k) {
      // The handler's grid input, not argument 0: c - x has its 0-d constant
      // there (the planner's "rsub"), and the whole submission fell back.
      if (!tensor_arg(node(k), 0)) return skip_stage(k, "not one grid: no tensor input");
      conv_input_geometry::Shape dims;
      try {
        dims = (this->*S[k].handler->geometry_input)(k);
      } catch (const c10::Error&) {
        return skip_stage(k, "not one grid: input not 4d");  // shape() checks the rank
      }
      const int64_t f = s2[k] || (pool[k] && psh[k].s == 2) ? 2 : 1;
      if (dims[0] != (*x0)[0] ||
          (tc[k] ? 2 * dims[2] != gh || 2 * dims[3] != gw : dims[2] != gh * f || dims[3] != gw * f)) {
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
        ic[k] = stem_shift_operands(x, w, plan.stride[0], plan.padding[0],
                                    Grid(plan.input[0], plan.input[2], plan.input[3]));
        TORCH_CHECK(ic[k], "stem input preparation disagrees with its geometry plan");
      } else {
        const std::vector<c10::SymInt> stride(plan.stride.begin(), plan.stride.end());
        const std::vector<c10::SymInt> padding(plan.padding.begin(), plan.padding.end());
        ic[k] = im2col_operands(x, w, stride, padding);
      }
      TORCH_CHECK(shape(ic[k]->first) == plan.input && shape(ic[k]->second) == plan.weight,
                  "prepared convolution operands disagree with their geometry plan");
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
  void declare_pool_output(size_t k) {
    const int64_t rs = 2 * cout[k];
    const size_t lead = mx[k] ? size_t((g.wp + 1) * rs * 2) : 0;
    const size_t written = mx[k] ? lead + size_t(g.groups * R::kGroupOutRows * rs * 2)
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
    if (S[output.stage].channel_init && output.output == 1) return layout_zero.at(output.stage);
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
    // C > 128: a stage runs per 128-channel block (Grid::blocks): a conv one
    // stream per output block (all input chunks each), a sum one per block, a
    // BatchNorm one coef run per (its block, consumer block).
    // TODO(step 5): one coef run per BatchNorm for all blocks and consumer
    // blocks (design: coef over several S regions + a DMA copy of the prologue
    // objects); now a BatchNorm of C feeding a conv of cout costs
    // blocks(C) * blocks(cout) coef runs (~0.35 ms each).  Revisit when the
    // NPU-resident profile shows them.
    phase.emplace("npu_chain.fwd_buffers");
    for (size_t k = 0; k < n_st; ++k) {
      (this->*S[k].handler->allocate_output)(k);
      if (stats[k])
        for (int64_t o = 0; o < Grid::blocks(cout[k]); ++o) stat[k].push_back(acquire_npu_out(kSumBytes));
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
    const int p = S[k].src;
    const std::string kind = p >= 0 && size_t(p) < k ? S[size_t(p)].handler->kind : "";
    if (kind != "conv" && kind != "add") return skip("a unary stage without its conv or sum");
    const size_t c = size_t(p);
    // A sum exports from its one 64-channel plane (window_exports::tile_shape).
    if (kind == "add" && Grid::bw(cout[c]) != 64) return skip("a unary export of a sum wider than 64 channels");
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
    if (S[k].channel_init) { recipe.count = 2; recipe.channel_layout = true; return recipe; }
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
        unary_passes[k] = SeparateUnary{{stream, catalogue.select("conv3x3w", stream.selectors()).needs}, detached.reason};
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
  void declare_layout_geometry(size_t k) {
    if (!x0) { x0 = stage_shape(k); k0 = k; }
  }
  void declare_layout_channels(size_t k) {
    TORCH_CHECK(S[k].channel_init, "channel initialization has no retained semantics");
    cout_r[k] = S[k].channel_init->value.view.sizes[1];
  }
  void resolve_layout_inputs() {
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].channel_init) continue;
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
      const bool attach = parent >= 0 && size_t(parent) < k && S[size_t(parent)].handler->describe_normal_recipe &&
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
        for (size_t output = 0; output < 2; ++output) exports[producer].push_back({k, output});
        if (!export_recipes[producer].count) export_recipes[producer].count = 1;
        export_recipes[producer].include_outputs(unary_exports(k));
      } else {
        cout[k] = 128;
        auto recipe = window_stream::Materialize{g.conv_groups(128), g.wp, Grid::pad(cin_r[k]) / 64, unary_exports(k)};
        layout_inputs[k] = window_stream::require_program(std::move(recipe), program_stream::catalogue());
      }
    }
  }
  void declare_layout_output(size_t k) {
    TORCH_CHECK(layout_inputs[k], "channel initialization has no input interface declaration");
    declare_rows(k, g.output_plan(g.conv_groups(cout[k]) * R::kGroupOutRows, cout[k]));
  }
  void allocate_layout(size_t k) {
    const auto& plan = output_plans[k].value();
    auto buffers = g.allocate_outputs(output_storage::Plan(plan, {plan}));
    out[k] = std::move(buffers.first);
    layout_zero[k] = std::move(buffers.additional.at(0));
  }
  bool prepare_layout_inputs(size_t k) {
    TORCH_CHECK(layout_inputs[k], "channel initialization has no input interface");
    const auto& init = S[k].channel_init.value();
    auto& zero_node = *order.at(init.value.zero);
    torch::jit::Stack zero_args, copy_args;
    if (zero_node.done || node(k).done || !node_arguments(zero_node, zero_args) || !node_arguments(node(k), copy_args))
      return skip_stage(k, "channel initialization target is no longer live");
    const auto& zero = adam_engine::tensor_argument_at(init.zero.target, zero_args, 0);
    const auto& target = adam_engine::tensor_argument_at(init.copy.target, copy_args, 0);
    const auto& source_tensor = adam_engine::tensor_argument_at(init.copy.source, copy_args, 0);
    auto* allocation = is_xdna(zero) ? xdna_allocation_of(zero.storage().unsafeGetStorageImpl()) : nullptr;
    if (!allocation || zero.is_neg() || zero.is_conj() || target.is_neg() || target.is_conj() ||
        source_tensor.is_neg() || source_tensor.is_conj() || !is_xdna(target) ||
        target.storage().unsafeGetStorageImpl() != zero.storage().unsafeGetStorageImpl() ||
        !tensor_view_matches(zero, init.value.view) || !tensor_view_matches(target, init.value.assignments[0].target) ||
        !tensor_view_matches(source_tensor, init.value.assignments[0].source.view) ||
        !prepared_results::whole_alias(init.value.view, prepared_output_view(zero), zero.storage().nbytes(), allocation->bytes))
      return skip_stage(k, "channel initialization lacks an exact whole-storage target");
    if (std::holds_alternative<LayoutAttachment>(*layout_inputs[k])) return true;
    if (!prepare_inputs(k)) return false;
    const auto& input = src[k][0];
    // TODO: declared affine/composite materialization must preserve copy bits.
    // Do not insert an identity float prologue: it can change NaN payloads.
    if (input.at.size() != 1 || input.coef || input.seg || (input.rs != 64 && input.rs != 128))
      return skip_stage(k, "channel initialization needs one raw row source");
    return true;
  }
  void lower_layout(size_t k) {
    const auto& input = layout_inputs[k].value();
    if (const auto* materialize = std::get_if<program_stream::Required<window_stream::Materialize>>(&input)) {
      layout_streams[k] = window_stream::describe(materialize->recipe, {src[k][0].rs, 1});
      sk[k].push_back(stream.size());
      add_stream(stream, *layout_streams[k]);
    } else {
      streams_unary(k);  // a verified resource/queue defusion, or an attached export
    }
  }
  void host_layout(size_t k) {
    if (!std::holds_alternative<program_stream::Required<window_stream::Materialize>>(layout_inputs[k].value())) {
      host_unary(k);
      return;
    }
    auto packet = acquire_packed(kObj);
    window_exports::write_packet(static_cast<uint32_t*>(packet->ptr), layout_streams[k].value(),
        {g.wp, g.H, g.m_total}, uint32_t(cin_r[k]), {unary_record({k, 0}), unary_record({k, 1})});
    sync(packet);
    bbuf[k].push_back(std::move(packet));
  }
  void bind_layout(size_t k) {
    if (!std::holds_alternative<program_stream::Required<window_stream::Materialize>>(layout_inputs[k].value())) {
      bind_unary(k);
      return;
    }
    auto& target = targets[sk[k].at(0)];
    target[0] = src[k][0].at;
    target[1] = {{bbuf[k].at(0)->bo, 0}};
    target[2] = {g.block(out[k], cout[k], 0, true), g.block(layout_zero[k], cout[k], 0, true)};
  }
  void declare_layout_program_stages(size_t k) {
    if (const auto* materialize = std::get_if<program_stream::Required<window_stream::Materialize>>(&layout_inputs[k].value()))
      program_stages.emplace_back(materialize->needs);
    else declare_unary_program_stages(k);
  }
  void results_layout(size_t k) {
    const auto& init = S[k].channel_init.value();
    auto& zero_node = *order.at(init.value.zero);
    auto zero = g.rows_tensor(layout_zero[k], cout_r[k], cout[k], true);
    auto placed = g.rows_tensor(out[k], cout_r[k], cout[k], true);
    virtual_value_of(zero)->rows->zero_channels = true;
    virtual_value_of(placed)->rows->zero_channels = true;
    auto version = declare_zero_write_version(zero_node, init.value.zero, init.zero, init.value.view);
    try {
      std::vector<at::Tensor> zeros;
      zeros.push_back(std::move(zero));
      stage_node_results(zero_node, std::move(zeros));
      stage_zero_based_copy(node(k), S[k].node, std::move(placed), init.value, std::move(version));
    } catch (...) {
      zero_node.prepared_results.reset();
      discard_zero_write_version(zero_node);
      node(k).prepared_results.reset();
      throw;
    }
  }

  bool prepare_unary_inputs(size_t k) {
    const size_t c = size_t(S[k].src);
    // Statistics and cat parts have no export tile (window_exports::tile_shape).
    if (stats[c] || !parts[c].empty()) return skip("a unary export of a conv with statistics or cat inputs");
    return true;
  }
  void results_unary(size_t k) {
    const bool reduced = node(k).op.schema().name() == "aten::sum";
    auto rows = g.rows_tensor(out[k], cout_r[k], cout[k], reduced);
    if (reduced) virtual_value_of(rows)->rows->zero_channels = true;
    if (node(k).out_meta.at(0).alias_arg >= 0) {
      publish_out_rows(node(k), std::move(rows));
      return;
    }
    std::vector<at::Tensor> results;
    results.push_back(std::move(rows));
    if (S[k].unary_outputs == unary_parameters::Outputs::ValueAndBuffer)
      results.push_back(g.rows_tensor(unary_buffer[k], cout_r[k], cout[k]));
    finish_node(node(k), std::move(results));
  }
  bool prepare_conv_inputs(size_t k) {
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
        // An activation copy (the planner's dW input): source 0's own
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
      if (!o || o->at.size() != 1 || o->rs != Grid::bw(cin[k])) return skip("a pool input the max mode cannot read");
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
    if (declared && declared->producer == k)
      program_stages.insert(program_stages.end(), size_t(declared->blocks), declared->split.needs);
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
    const size_t outputs = size_t(Grid::blocks(cout[k]));
    if (tc[k]) {
      const auto& plan = tap_recipes.at(k).value();
      for (int64_t output = 0; output < plan.blocks; ++output) {
        program_stages.insert(program_stages.end(), 4, plan.needs);
        schedule_stream(geometry_streams.at(k).at(0));
      }
    } else if (s2[k]) {
      schedule_split(k);
      schedule_stream(geometry_streams.at(k).at(0), outputs);
    } else {
      schedule_composite_merges(k);
      schedule_input_copy(k);
      program_stages.insert(program_stages.end(), outputs, normal_recipes.at(k).value().needs);
    }
  }
  void declare_coef_program_stages(size_t k) {
    for (const auto& plan : coefficient_plans.at(k)) {
      StreamList entry;
      add_stream(entry, plan.descriptor);
      schedule_stream(entry.at(0), plan.layout.writes.size());
    }
  }
  void declare_sum_program_stages(size_t k) {
    program_stages.insert(program_stages.end(), size_t(Grid::blocks(cout[k])), normal_recipes.at(k).value().needs);
  }
  void declare_max_program_stages(size_t k) {
    if (!mx[k]) return;
    schedule_split(k);
    schedule_stream(geometry_streams.at(k).at(0), size_t(cin[k] / 64));
  }
  // Prerequisites are separate submissions that run before the main stream.
  step_schedule::Kernels declared_kernels() const override {
    step_schedule::Kernels kernels;
    for (const auto& runs : prerequisite_runs)
      for (const auto& run : runs) kernels.emplace_back(program_stream::catalogue().select(run).needs);
    kernels.insert(kernels.end(), program_stages.begin(), program_stages.end());
    return kernels;
  }
  // Phase and pool prerequisites keep their own retained run lists.
  void declare_forward_schedule() {
    program_stages.clear();
    for (size_t k = 0; k < n_st; ++k) {
      const auto declare = S[k].handler->declare_program_stages;
      TORCH_CHECK(declare, "forward handler has no declared kernel schedule");
      (this->*declare)(k);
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
  void host_coefficients(size_t k) { if (!coef[k].empty()) host_coef(k); }
  void no_stage_work(size_t) {}

  void streams() {
    for (size_t k = 0; k < n_st; ++k) (this->*S[k].handler->lower)(k);
  }

  void lower() { streams(); }

  void prerequisite_streams() {
    // Unique compiler words and actual executions are different: aliases
    // share phase output, while each pool still writes its own result.
    for (auto& runs : prerequisite_runs) runs.clear();
    for (size_t k = 0; k < n_st; ++k) {
      if (!s2[k] || std::holds_alternative<SplitRows>(auxiliary[k])) continue;
      // Several blocks: a run per block into rows of 4 cin channels (--out-rs,
      // block b at channel b * 128 of each phase).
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
        add_stream(pstream, s);
      }
      const auto& phase = std::get<PhaseRows>(auxiliary.at(k));
      if (phase.producer == k) prerequisite_runs[k].assign(size_t(Grid::blocks(cin[k])), pstream.at(size_t(pidx[k])));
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
    program_stream::validate_schedule(program_stages, stream, program_stream::catalogue());
    size_t prerequisites = 0;
    for (const auto& runs : prerequisite_runs) prerequisites += runs.size();
    if (load_selected_stream(prerequisites)) {
      // Runs of one stage share their kernel, so its first image serves them all.
      size_t declared = 0;
      for (size_t k = 0; k < n_st; ++k) {
        if (prerequisite_runs[k].empty()) continue;
        stage_prerequisite[k] = selected_chain_program(*selected_kernels.at(declared), prerequisite_runs[k]);
        declared += prerequisite_runs[k].size();
      }
      return true;
    }
    // No verified program covers this submission (a failed whole-step choice,
    // a stream the design cannot build): its nodes run on the host (step 6:
    // the fixed per-fragment programs are gone).
    return skip("no selected program");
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
      // b * bw), C at channel b * bw of each phase; one submission for all.
      const int64_t bw = Grid::bw(cin[k]), nb = Grid::blocks(cin[k]);
      auto pb = acquire_packed(static_cast<size_t>(cin[k] / 64) * kObj);
      for (int64_t ch = 0; ch < cin[k] / 64; ++ch) {
        write_prologue_object(static_cast<uint8_t*>(pb->ptr) + static_cast<size_t>(ch) * kObj, o->seg ? &*o->seg : nullptr,
                              ch * R::kKStep, cin_r[k], gin.wp, gin.H, gin.m_total, 0);
      }
      TORCH_CHECK(shim_bo_sync_to_device(pb->bo) == 0, "failed to sync phase parameters: ", shim_last_error());
      std::vector<Targets> pt(static_cast<size_t>(nb));
      const auto& runs = prerequisite_runs.at(k);
      TORCH_CHECK(runs.size() == size_t(nb), "phase runs differ from declared metadata");
      for (int64_t b = 0; b < nb; ++b) {
        pt[size_t(b)][0] = {o->at[size_t(b)]};
        pt[size_t(b)][1] = {{pb->bo, static_cast<uint64_t>(b * (bw / 64)) * kObj}};
        pt[size_t(b)][2] = {{po->bo, static_cast<uint64_t>(b * bw * 2)}};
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
      const auto& runs = prerequisite_runs.at(k);
      TORCH_CHECK(runs.size() == 1, "pool runs differ from declared metadata");
      submit(*stage_prerequisite[k], runs, pt, out[k]->bo, "npu_chain.pool");
      keep.push_back(pb);
    }
    return true;
  }

  bool host_objects() {
    phase.emplace("npu_chain.fwd_weights");
    for (size_t k = 0; k < n_st; ++k) (this->*S[k].handler->host)(k);
    return true;
  }

  void bind_conv_inputs(size_t k) {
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
        if (bias[k]) t[0].push_back({ones_rows(g)->bo, 0});
      }
      t[1] = {{bbuf[k][ob]->bo, 0}};
      t[2] = {g.block(out[k], cout[k], int64_t(ob), true)};
      for (const auto& output : exports[k]) t[2].push_back(g.block(unary_output(output), cout[k], 0, true));  // C region j: export j
      if (stats[k]) t[4] = {{stat[k][ob]->bo, 0}};
    }
    bind_input_copy(k);
  }
  void bind_sum_inputs(size_t k) {
    for (size_t ob = 0; ob < sk[k].size(); ++ob) {
      auto& t = targets[sk[k][ob]];
      t[0] = {src[k][0].at[ob], src[k][1].at[ob]};
      t[1] = {{bbuf[k][ob]->bo, 0}};
      t[2] = {g.block(out[k], cout[k], int64_t(ob), true)};
      for (const auto& output : exports[k]) t[2].push_back(g.block(unary_output(output), cout[k], 0, true));  // C region j: export j
      if (stats[k]) t[4] = {{stat[k][ob]->bo, 0}};
    }
  }

  bool bind() {
    targets = std::vector<Targets>(stream.size());
    for (size_t k = 0; k < n_st; ++k) (this->*S[k].handler->bind_inputs)(k);
    for (size_t k = 0; k < n_st; ++k) {
      const auto* split = split_rows(k);
      if (!split || split->producer != k) continue;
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
      const size_t k = run.bn, u = size_t(coef[k].at(run.target).stage);
      auto& t = targets[coef_stream[q]];
      const auto& destination = run.destination;
      const Target dest{bbuf[u].at(destination.buffer_block)->bo, destination.byte_offset(kObj)};
      t[0] = {{stat[size_t(S[k].src)].at(destination.source_block)->bo, 0}};
      t[1] = {{param[k].at(run.target * size_t(Grid::blocks(cin[k])) + destination.source_block)->bo, 0}};
      // Region 1: the dX epilogue's copy of the object (unused: the backward
      // chain writes its own).
      t[2] = {dest, {scratch->bo, 0}};
      t[3] = {{scratch->bo, 0}};
      t[4] = {destination.save_statistics ? Target{saved[k].at(destination.source_block)->bo, 0}
                                         : Target{scratch->bo, 0}};
    }
    return true;
  }

  void results() {
    phase.emplace("npu_chain.fwd_results");
    for (size_t k = 0; k < n_st; ++k) publish_input_copy(k);
    for (size_t k = 0; k < n_st; ++k) {
      if (!out[k]) continue;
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
    {"window.channel_layout", {"layout", &Exec::declare_layout_geometry, &Exec::stage_shape, &Exec::declare_layout_channels,
                      &Exec::lower_layout, &Exec::host_layout, &Exec::results_layout,
                      &Exec::declare_layout_output, &Exec::allocate_layout,
                      &Exec::prepare_layout_inputs, &Exec::bind_layout, 1, std::nullopt,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      &Exec::declare_layout_program_stages}},
    {"window.unary", {"unary", &Exec::no_stage_work, &Exec::stage_shape, &Exec::declare_unary_channels,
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
                     nullptr, nullptr, &Exec::declare_mean_relations, nullptr, &Exec::publish_mean_statistics,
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
  std::vector<const Handler*> stage_handlers = per_stage<const Handler*>(nullptr);
  struct EpilogueWindow {
    window_inputs::EpilogueLayout layout;
    StreamList::value_type descriptor;
  };
  std::vector<std::optional<EpilogueWindow>> epilogue_windows = per_stage<std::optional<EpilogueWindow>>();
  // An epilogue stage whose mask is a tanh / sigmoid backward: its stream
  // exports the derivative (tag 7) from a saved window of the forward output
  // instead of running the legacy epilogue, and it produces no sums.
  bool unary_backward(size_t k) const { return S[k].mask && S[k].mask->unary(); }
  bool legacy_epilogue(size_t k) const { return stage_handlers[k]->epilogue && !unary_backward(k); }

  // C > 128: per 128-channel block (Grid::blocks).  A dX stage runs one
  // stream per output block (all dY chunks, that block's identity chunks,
  // mask, dot and sums); a BatchNorm backward one coef bwd + sum per block.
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

  using MatrixRecipe = program_stream::Required<window_stream::MatrixRows>;
  std::vector<std::optional<MatrixRecipe>> matrix_recipes = per_stage<std::optional<MatrixRecipe>>();
  struct PhaseRecipe {
    std::array<program_stream::Required<window_stream::TapRows>, 4> windows;
    StreamList::value_type merge;
    int64_t blocks;
  };
  std::vector<std::optional<PhaseRecipe>> phase_recipes = per_stage<std::optional<PhaseRecipe>>();
  struct PoolRecipe {
    program_stream::Required<window_stream::TapRows> select;
    int64_t selections;
    std::vector<program_stream::Required<window_stream::TapRows>> sums;
    StreamList::value_type merge;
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
  std::vector<std::vector<size_t>> sk = per_stage<std::vector<size_t>>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> out = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<window_inputs::OutputBuffer> output_plans = per_stage<window_inputs::OutputBuffer>();
  std::vector<std::shared_ptr<Conv3x3wPacked>> merged = per_stage<std::shared_ptr<Conv3x3wPacked>>(), up_rows = per_stage<std::shared_ptr<Conv3x3wPacked>>();  // up_rows: FromUp's split output
  std::vector<std::shared_ptr<Conv3x3wPacked>> dxt_rows = per_stage<std::shared_ptr<Conv3x3wPacked>>();  // FromDxT: the split's rows
  // FromDxT with phases: the phase run's identity prologue objects per chunk.
  std::vector<std::shared_ptr<Conv3x3wPacked>> dxt_objects = per_stage<std::shared_ptr<Conv3x3wPacked>>();
  std::vector<std::vector<Rows>> mrows = per_stage<std::vector<Rows>>(), drows = per_stage<std::vector<Rows>>();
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

  void declare_window_output(size_t k) { output_plans[k] = g.output_plan(g.conv_groups(cw[k]) * R::kGroupOutRows, cw[k]); }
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

  // A 1x1 conv's dX taps: its weights as a 3x3 with only the centre tap (pad
  // 0 of a 1x1 is pad 1 of that 3x3), packed from the host.
  // TODO: the optimizer's D pack of a 1x1 (one tap per chunk, not 9): a host
  // pack per step and 8 zero taps per chunk now; revisit with step 8 or when
  // a 1x1 dX dominates a network's backward.
  static bool centre_tap_only(const at::Tensor& weight) { return weight.size(2) == 1; }
  static at::Tensor dx_taps(const at::Tensor& weight) {
    return centre_tap_only(weight) ? at::constant_pad_nd(weight, {1, 1, 1, 1}).contiguous() : weight;
  }
  void declare_parameter_packing(size_t k) {
    if (const auto* dense = S[k].input_plan.dense()) {
      // A 1x1 (centre_tap_only): host-packed, no D layout to request.
      if (planned_tensor(dense->operands.weight).size(2) != 1)
        parameter_layouts[k].push_back(parameter_layout::dense_dx(*provenance, dense->operands.weight, dense->prologue));
    }
    if (const auto* phase = S[k].input_plan.phase()) {
      const auto& weight = planned_tensor(phase->primary.weight);
      if (phase->kernel == 4 || cdy[k] != weight.size(0) || cw[k] != weight.size(1)) return;
      const int64_t shortcut = phase->shortcut ? Grid::pad(planned_tensor(phase->shortcut->gradient).size(1)) / 64 : 0;
      parameter_layouts[k].push_back(parameter_layout::phase_dx(*provenance, phase->primary.weight, shortcut));
    }
  }

  void declare_phase_recipe(size_t k) {
    const auto* phase = S[k].input_plan.phase();
    if (!phase) return;
    const int64_t secondary = phase->shortcut ? Grid::pad(planned_tensor(phase->shortcut->gradient).size(1)) / 64 : 0;
    auto describe = [&](int index) {
      const int64_t cls = phase->kernel == 4 ? 4 : index + 1, prologue = int64_t(1) << cls;
      program_stream::WindowSelectors fields{};
      fields[program_stream::selector_index("prologue")] = prologue;
      std::vector<window_stream::TapSource> sources{window_stream::InputRows{0, cdy[k] / 64, cls}};
      if (index == 0 && secondary) sources.push_back(window_stream::InputRows{1, secondary, cls});
      // Class 4 already selects the existing 4x4 phase taps. Keep kernel=0,
      // unlike the distinct forward-transposed bias stream convention.
      window_stream::TapRows recipe{{gh.conv_groups(cw[k]), gh.wp, Grid::narrow(cw[k]),
                                     program_stream::window_features(fields)}, std::move(sources), prologue, 0};
      return window_stream::require_program(std::move(recipe), program_stream::catalogue());
    };
    std::array windows{describe(0), describe(1), describe(2), describe(3)};
    StreamList merged;
    add_stream(merged, g.merge(Grid::bw(cw[k]) / 64));
    phase_recipes[k] = PhaseRecipe{std::move(windows), std::move(merged.at(0)), Grid::blocks(cw[k])};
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
    window_stream::TapRows select{{gh.conv_groups(cw[k]), gh.wp, Grid::narrow(cw[k]),
                                  features},
                                  {window_stream::InputRows{0, chunks, 1}}, 2, 0};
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
    add_stream(merged, g.merge(chunks));
    pool_recipes[k] = PoolRecipe{window_stream::require_program(std::move(select), program_stream::catalogue()),
                                pool->kernel == 3 ? 9 : 4, std::move(sums), std::move(merged.at(0))};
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
        transposed_splits[k] = window_stream::require_program(
            window_stream::Split{gf.B, gf.wp, Grid::bw(cdy[k]) / 64, gf.H}, program_stream::catalogue());
      }
    }
  }

  const row_declarations::Declaration* declared_rows(const row_declarations::Table& values, gradient_source::Read input) const {
    if (input.reader < 0 || input.operand < 0) return nullptr;
    const auto* read = provenance->read(size_t(input.reader), size_t(input.operand));
    return read ? row_declarations::primary_rows(values, *provenance, *read) : nullptr;
  }
  void plan_row_handoffs(const row_declarations::Table& values) override {
    for (size_t k = 0; k < n_st; ++k) {
      if (!stage_handlers[k]->epilogue || !internal_inputs_declared[k] || !S[k].mask) continue;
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
  }

  void declare_values(row_declarations::Table& values) const override {
    for (size_t k = 0; k < n_st; ++k) {
      if (std::holds_alternative<backward_results::NoNode>(S[k].results.publication)) continue;
      const auto view = primary_view(S[k].node);
      const auto& output = output_plans[k];
      if (view) values.declare({S[k].node, 0}, {*view,
          {S[k].node, output.rows, output.blocks, forward_row_values::Identity{}}});
    }
  }

  bool prepare_data() { return prepare(); }
  void lower() { lower_inputs(); streams(); }
  // Backward prerequisites are already stages of its main joined stream.
  bool run_prerequisites() { return true; }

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
  std::shared_ptr<XdnaConvRows> grad_rows(const at::Tensor& t, int64_t c, bool zeroes_padding) {
    auto op = rows_operand(t);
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
          for (int64_t block = 0; block < Grid::blocks(cdy[k]); ++block) {
            source.dense_block = block;
            inputs[k].push_back({source, Grid::bw(cdy[k]) / 64, rows_rs(*slot, cdy[k]), Weights::Dense, dense->prologue});
          }
          continue;
        }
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
    for (int64_t block = 0; block < plan.blocks; ++block) {
      for (const auto& window : plan.windows) add_stream(stream, window_stream::describe(window.recipe, inputs));
      stream.push_back(plan.merge);
    }
  }
  void emit_pool_windows(size_t k) {
    const auto& plan = pool_recipes.at(k).value();
    window_stream::InputLayouts inputs{};
    // The existing pool binder reads one channel-block view, not every
    // buffer of a wider logical gradient. Its admission remains unchanged.
    inputs[0] = {pdx[k].dy.rs, 1};
    const auto epilogue = window_stream::bind_epilogue(plan.select.recipe.matrix, pidx_rows[k].value().rs, 0);
    const auto select = window_stream::describe(plan.select.recipe, inputs, epilogue);
    pre_stream[k] = stream.size();
    for (int64_t index = 0; index < plan.selections; ++index) add_stream(stream, select);
    for (const auto& sum : plan.sums) add_stream(stream, window_stream::describe(sum.recipe, inputs));
    stream.push_back(plan.merge);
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
      tensor_rows[k][value] = grad_rows(*tensor, cw[k], tensor_read_zeroes_padding(k, value));
    }
    return true;
  }

  bool prepare_epi_rows(size_t k) {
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
    const auto m = rows_operand(xt, false);
    if (declaration.unary()) {
      // The saved forward output: plain NPU rows (a forward unary stage's
      // export), else host rows of the written-out tensor.
      if (m && !m->seg && g.npu_rows(*m->rows, cw[k])) {
        mask[k] = m->rows;
      } else if (!virtual_value_of(xt) && xt.is_contiguous()) {
        mask[k] = host_rows(xt, g.wp, g.m_total, R::ceil_div(g.read_rows, R::kGroupOutRows), Grid::pad(xt.size(1)));
        flush_for_npu_read(*mask[k]->npu, "unary backward saved output");
        host.keep.push_back(mask[k]);
      } else {
        return skip("a unary backward's saved output in another lazy form");
      }
      return S[k].consumer < 0 || skip("a BatchNorm backward of a unary backward");
    }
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
    // A dense (dX) read takes the conv's dY channels, an identity pass its own.
    const auto* dense = plan.dense();
    tensor_rows[k][*plan.gradient] =
        grad_rows(*gt, dense && dense->tensor ? cdy[k] : cw[k], tensor_read_zeroes_padding(k, *plan.gradient));
    return true;
  }

  // --- stage ---
  bool bind_bn(size_t k) {
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
      const size_t s = sk[k][size_t(ob)];
      const size_t e = size_t(S[k].src);
      const auto zr = bn_input[k] ? bn_input[k] : rows_of(*tensor_arg(node(k), 1));
      if (!zr) return skip("a BatchNorm input without rows");
      const auto z = rows_block(*zr, cw[k], ob);
      if (!z || z->rs != Grid::bw(cw[k])) return skip("a BatchNorm input of wide rows");  // TODO: a sum source of rs rows
      targets[s][0] = {{sums[e][size_t(ob)]->bo, 0}};
      targets[s][1] = {{param[k][size_t(ob)]->bo, 0}};
      targets[s][2] = {{bbuf[k][size_t(ob)]->bo, 0}};
      targets[s][3] = {{scratch->bo, 0}};
      targets[s + 1][0] = {out_block(out, e, ob).at, z->at};
      targets[s + 1][1] = {{bbuf[k][size_t(ob)]->bo, 0}};
      targets[s + 1][2] = {g.block(out[k], cw[k], ob, true)};
    }
    return true;
  }

  bool bind_stage(size_t k) {
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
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
      t[2] = {g.block(out[k], cw[k], ob, true)};
      if (!stage_handlers[k]->epilogue) continue;
      t[3] = {mrows[k][size_t(ob)].at};  // the mask's rows, or a unary backward's saved output
      if (unary_backward(k)) continue;
      if (dot[k]) t[3].push_back(drows[k][size_t(ob)].at);
      t[4] = {{sums[k][size_t(ob)]->bo, 0}};
    }
    return true;
  }

  // The tag-7 packet of a unary backward: the derivative of the stage's
  // gradient tile over all its channels, from the saved output.
  void write_derivative_packet(size_t k, uint8_t* object, int64_t ob) {
    const bool tanh = S[k].mask->unary()->derivative == backward_mask::Derivative::Tanh;
    const uint32_t channels = uint32_t(std::min<int64_t>(128, cw_r[k] - ob * 128));
    unary_parameters::Operation operation = unary_parameters::TanhBackward{};
    if (!tanh) operation = unary_parameters::SigmoidBackward{};
    window_exports::write_packet(reinterpret_cast<uint32_t*>(object), describe_window(k, mrows[k][size_t(ob)].rs, 0),
                                 {g.wp, g.H, g.m_total}, channels, {{operation, 0, channels}});
  }

  bool host_stage(size_t k) {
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
    const bool centre_tap = dense && centre_tap_only(*dx_weight);
    TORCH_CHECK(!dense || centre_tap || (packing && packing->slot == (dense_prologue ? 10 : 9) && packing->stride2 == 0),
                "backward dense input does not match its declared packing");
    if (dense && !centre_tap) request_parameter_layout(*request, *dx_weight);
    // B: the dX weights of output block ob (dense chunks), the identity
    // centre taps (skip / outside gradient chunks), the epilogue object.
    // Identity objects: idn taps, or with prologues idn_pro (prologue, tap) pairs.
    const size_t idn_objs = input_layout.identity_objects;
    const size_t b_bytes = (dense + idn_objs + (epilogue ? 1 : 0)) * kObj;
    // Every block's taps from D: no host weight (unless its identity objects
    // do not fit D's spare room: the weights packed here).
    const bool w_on_npu = dense && !centre_tap && ay == dx_weight->size(0) / 64 &&
                          npu_adam_current(*dx_weight, true, packing->slot, packing->stride2, b_bytes);
    if (dense && !w_on_npu) {
      ensure_host_current(*dx_weight);
      w = dx_taps(cpu_alias(*dx_weight).contiguous());
      wpk.resize(static_cast<size_t>(9 * ay) * kObj);
    }
    for (int64_t ob = 0; ob < Grid::blocks(c); ++ob) {
      if (legacy_epilogue(k)) sums[k].push_back(acquire_npu_out(kSumBytes));
      // Plan step 5: the optimizer engine's packed dX weights (D) when it
      // stepped this weight last and packed them in this stage's layout.
      auto bb = dense && !centre_tap && ay == dx_weight->size(0) / 64
                    ? npu_adam_b(*dx_weight, true, first_block + ob, b_bytes, packing->slot)
                    : nullptr;
      const bool taps_ready = bb != nullptr;
      TORCH_CHECK(taps_ready || !w_on_npu, "conv chain: the optimizer engine's D does not fit the stage");
      if (!bb) bb = acquire_packed(b_bytes);
      auto* b = static_cast<uint8_t*>(bb->ptr);
      if (dense) {
        // The selected channel slice chooses the dX block of the conv's input channels.
        if (!taps_ready)
          xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                              int(cdx_r[k]), int(ay), int(first_block + ob));
        if (!dense_prologue) {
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
          write_prologue_object(b + (dense + static_cast<size_t>(2 * j)) * kObj, nullptr, ch * R::kKStep, cw_r[k], g.wp,
                                g.H, g.m_total, 0);
          std::memcpy(b + (dense + static_cast<size_t>(2 * j + 1)) * kObj,
                      identity_objects(cb).data() + static_cast<size_t>(ch) * kObj, kObj);
        }
      } else {
        for (size_t j = 0; j < idn; ++j)
          std::memcpy(b + (dense + j) * kObj, identity_objects(cb).data() + (j % size_t(nc)) * kObj, kObj);
      }
      if (unary_backward(k)) write_derivative_packet(k, b + (dense + idn_objs) * kObj, ob);
      else if (epilogue) write_epilogue_object(b + (dense + idn_objs) * kObj, epi[k], g, cw_r[k], ob * 128);
      bbuf[k].push_back(bb);
      sync(bb);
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
    return true;
  }

  // --- up ---
  bool bind_up(size_t k) {
    for (size_t ob = 0; ob < up_pre[k].size(); ++ob) {
      size_t s0 = up_pre[k][ob];
      if (S[k].input_plan.upsample_dx()) {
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
    return true;
  }

  bool host_up(size_t k) {
    const int64_t c = cw[k], cb = Grid::bw(c), nc = cb / 64;
    const auto& plan = std::get<UpsampleRows>(auxiliary[k]);
    // Per block: the identity sum's B (per phase chunk its identity
    // prologue and identity tap); [the dX conv's B (output block c0 / 128
    // + ob) and rows,] the split's rows.
    at::Tensor w;
    const auto* dx = S[k].input_plan.upsample_dx();
    if (dx) {
      const auto& weight = planned_tensor(dx->weight);
      ensure_host_current(weight);
      w = dx_taps(cpu_alias(weight).contiguous());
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
      upb_rows[k].push_back(acquire_npu_out(plan.split_bytes));
      if (!dx) continue;
      std::vector<uint8_t> wpk(static_cast<size_t>(9 * ay) * kObj);
      xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                          int(cdx_r[k]), int(ay), int(dx->channel / 128 + ob));
      auto db = acquire_packed(static_cast<size_t>(10 * ay) * kObj);
      auto* pb = static_cast<uint8_t*>(db->ptr);
      const auto* sg = up_dy[k].seg ? &*up_dy[k].seg : nullptr;
      for (int64_t ch = 0; ch < ay; ++ch) {
        write_prologue_object(pb + static_cast<size_t>(ch * 10) * kObj, sg, ch * R::kKStep, cdy_r[k], gf.wp, gf.H, gf.m_total, 0);
        std::memcpy(pb + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj, 9 * kObj);
      }
      sync(db);
      upb_dxb[k].push_back(std::move(db));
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
    const int64_t ay = cdy[k] / 64, xb = xbw[k];
    const auto& weight = planned_tensor(dx->weight);
    ensure_host_current(weight);
    const auto w = dx_taps(cpu_alias(weight).contiguous());
    std::vector<uint8_t> wpk(static_cast<size_t>(9 * ay) * kObj);
    xdna_conv3x3w_pack_weights_dx_bfp16(static_cast<const uint16_t*>(w.const_data_ptr()), wpk.data(), int(cdy_r[k]),
                                        int(cdx_r[k]), int(ay), int(dx->channel / 128));
    auto bo = acquire_packed(static_cast<size_t>(10 * ay) * kObj);
    auto* pb = static_cast<uint8_t*>(bo->ptr);
    const auto* sg = up_dy[k].seg ? &*up_dy[k].seg : nullptr;
    for (int64_t ch = 0; ch < ay; ++ch) {
      write_prologue_object(pb + static_cast<size_t>(ch * 10) * kObj, sg, ch * R::kKStep, cdy_r[k], gf.wp, gf.H, gf.m_total, 0);
      std::memcpy(pb + static_cast<size_t>(ch * 10 + 1) * kObj, wpk.data() + static_cast<size_t>(ch * 9) * kObj, 9 * kObj);
    }
    sync(bo);
    up_dxb[k] = std::move(bo);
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
      pdx[k].out_block = plan.phase_bytes;
      if (!pool3[k]) {
        pdx[k].b[ph].push_back(std::move(bo));
        pdx[k].out[ph] = acquire_npu_out(pdx[k].out_block);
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
    merged[k] = g.out(plan.merged);
    return true;
  }

  bool prepare_pool(size_t k) {
    const auto* pool = S[k].input_plan.pool();
    TORCH_CHECK(pool, "backward pool has no selected prerequisite");
    const auto& t = planned_tensor(pool->gradient);
    auto o = outside_source(t, gh, t.size(1), host, host.keep);
    if (!o || o->at.size() != 1) return skip("a pool dY the select convs cannot read");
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
    const auto& rows = std::get<TransposedRows>(auxiliary[k]);
    if (split->phases) {
      // The phase run reads dY from padded pixel 0, wp + 1 rows before conv
      // output row 0, up to its plan's read rows.
      const int64_t lead = (gf.wp + 1) * cyb, read = phase_plan(gf.B, gf.H, gf.wp).read_rows * cyb;
      const int64_t first = (r->base - static_cast<const uint16_t*>(r->npu->ptr)) - lead;
      if (first < 0 || size_t(first + read) * 2 > r->npu->bytes)
        return skip("a transposed conv's dY the phase run cannot read");
    }
    dxt_rows[k] = acquire_npu_out(rows.bytes);
    if (rows.bytes > rows.written) {
      std::memset(static_cast<uint8_t*>(dxt_rows[k]->ptr) + rows.written, 0, rows.bytes - rows.written);
      TORCH_CHECK(shim_bo_sync_to_device(dxt_rows[k]->sub(rows.written, rows.bytes - rows.written)) == 0,
                  "failed to sync phase rows: ", shim_last_error());
    }
    if (split->phases) {
      // Identity prologue per chunk: the padding of dY's rows and its channels
      // past cdy_r read 0.
      auto pb = acquire_packed(size_t(cyb / 64) * kObj);
      for (int64_t ch = 0; ch < cyb / 64; ++ch)
        write_prologue_object(static_cast<uint8_t*>(pb->ptr) + size_t(ch) * kObj, nullptr, ch * R::kKStep, cdy_r[k],
                              gf.wp, gf.H, gf.m_total, 0);
      TORCH_CHECK(shim_bo_sync_to_device(pb->bo) == 0, "failed to sync phase parameters: ", shim_last_error());
      dxt_objects[k] = pb;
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
    return true;
  }

  // --- dx2 ---
  bool bind_merge(size_t k) {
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
    if (request) request_parameter_layout(*request, weight);
    const bool w_on_npu = request && npu_adam_current(weight, true, adam_engine::kSlot, d_s2);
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
    if (phase->shortcut) {
      const int64_t O2 = planned_tensor(phase->shortcut->gradient).size(1);
      ay2 = Grid::pad(O2) / 64;
      const auto& w2t = planned_tensor(phase->shortcut->weight);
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
                                planned_tensor(phase->shortcut->gradient).size(1), gh.wp, gh.H, gh.m_total, 0);
          std::memcpy(o + kObj, w2pk[size_t(ob)].data() + size_t(ch) * kObj, kObj);
        }
        sync(bo);
        pdx[k].b[ph].push_back(std::move(bo));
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
    gh = Grid(g.B, g.H / 2, g.W / 2);
    gf = Grid(g.B, 2 * g.H, 2 * g.W);
    return true;
  }

  bool prepare() {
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
    for (int64_t block = 0; block < Grid::blocks(cw[k]); ++block)
      program_stages.push_back(matrix_recipes.at(k).value().needs);
  }
  void declare_bn_program_stages(size_t k) {
    const auto& catalogue = program_stream::catalogue();
    for (int64_t block = 0; block < Grid::blocks(cw[k]); ++block) {
      program_stages.push_back(catalogue.select(geometry_streams.at(k).at(0)).needs);
      program_stages.push_back(catalogue.select(geometry_streams.at(k).at(1)).needs);
    }
  }
  void declare_upsample_program_stages(size_t k) {
    const auto& plan = upsample_recipes.at(k).value();
    const auto sum = program_stream::catalogue().select(geometry_streams.at(k).at(0)).needs;
    for (int64_t block = 0; block < plan.blocks; ++block) {
      if (plan.window) program_stages.push_back(plan.window->needs);
      program_stages.push_back(plan.split.needs);
      program_stages.push_back(sum);
    }
  }
  void declare_program_schedule() {
    const auto& catalogue = program_stream::catalogue();
    program_stages.clear();
    for (size_t k = 0; k < n_st; ++k) {
      if (!S[k].input_plan.upsample_stage()) {
        if (const auto& up = upsample_recipes.at(k)) {
          if (up->window) program_stages.push_back(up->window->needs);
          program_stages.push_back(up->split.needs);
        }
        if (const auto& pool = pool_recipes.at(k)) {
          for (int64_t index = 0; index < pool->selections; ++index) program_stages.push_back(pool->select.needs);
          for (const auto& sum : pool->sums) program_stages.push_back(sum.needs);
          program_stages.push_back(catalogue.select(pool->merge).needs);
        }
        if (const auto& split = transposed_splits.at(k)) program_stages.push_back(split->needs);
        if (const auto& phases = transposed_phases.at(k)) program_stages.push_back(phases->needs);
        if (const auto& phase = phase_recipes.at(k)) {
          for (int64_t block = 0; block < phase->blocks; ++block) {
            for (const auto& window : phase->windows) program_stages.push_back(window.needs);
            program_stages.push_back(catalogue.select(phase->merge).needs);
          }
        }
      }
      const auto declare = stage_handlers.at(k)->declare_program_stages;
      TORCH_CHECK(declare, "backward stage has no program requirement declaration");
      (this->*declare)(k);
    }
  }

  void declare_upsample_geometry_streams(size_t k) {
    const int64_t c = cw[k], cb = Grid::bw(c);
    const int64_t n4 = 4 * cb / 64;
    auto s = g.conv(c);
    s.chunks = n4;
    s.srcs = {{n4, 4 * cb}};
    s.classes = {0, n4, 0, 0, 0};
    s.prologue = 2;
    s.narrow = Grid::narrow(c);
    add_stream(geometry_streams[k], s);
  }
  void lower_upsample(size_t k) {
    const auto& plan = upsample_recipes.at(k).value();
    for (int64_t ob = 0; ob < plan.blocks; ++ob) {
      up_pre[k].push_back(stream.size());
      if (plan.window) emit_up_dx(k);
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
    add_stream(geometry_streams[k], g.sum(cb));
  }
  void lower_bn(size_t k) {
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
      sk[k].push_back(stream.size());
      stream.push_back(geometry_streams[k].at(0));
      stream.push_back(geometry_streams[k].at(1));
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
      const bool tanh = S[k].mask->unary()->derivative == backward_mask::Derivative::Tanh;
      recipe.exports.count = 1;  // the derivative is the stage's result: C region 0
      recipe.exports.tanh_backward = tanh;
      recipe.exports.sigmoid_backward = !tanh;
    }
    return recipe;
  }
  void declare_matrix_recipes() {
    for (size_t k = 0; k < n_st; ++k) {
      matrix_recipes[k].reset();
      const auto describe = stage_handlers[k]->describe_matrix_recipe;
      if (!describe) continue;
      auto recipe = (this->*describe)(k);
      matrix_recipes[k] = window_stream::require_program(std::move(recipe), program_stream::catalogue());
    }
  }
  WindowStream describe_window(size_t k, int64_t mask_stride, int64_t dot_stride) {
    const auto& recipe = matrix_recipes.at(k).value().recipe;
    // A unary backward reads its saved output where an epilogue reads its mask.
    const bool unary = unary_backward(k);
    const auto epilogue = unary ? std::nullopt : window_stream::bind_epilogue(recipe, mask_stride, dot_stride);
    auto operands = recipe.fixed_inputs ? *recipe.fixed_inputs
        : window_stream::matrix_operands(window_inputs::layout(inputs[k]));
    return window_stream::describe(recipe, std::move(operands), epilogue, unary ? mask_stride : 0);
  }
  void declare_internal_window_streams() {
    declare_matrix_recipes();
    for (size_t k = 0; k < n_st; ++k) {
      if (stage_handlers[k]->describe_matrix_recipe && internal_inputs_declared[k] && !stage_handlers[k]->epilogue)
        add_stream(geometry_streams[k], describe_window(k, 0, 0));
    }
  }
  void lower_window(size_t k) {
    for (int64_t ob = 0; ob < Grid::blocks(cw[k]); ++ob) {
      sk[k].push_back(stream.size());
      if (!geometry_streams[k].empty()) {
        stream.push_back(geometry_streams[k].at(0));
        g_declared_backward_windows.fetch_add(1, std::memory_order_relaxed);
      } else {
        const bool epilogue = stage_handlers[k]->epilogue;
        const int64_t mask_stride = epilogue ? mrows[k][size_t(ob)].rs : 0;
        const int64_t dot_stride = epilogue && dot[k] ? drows[k][size_t(ob)].rs : 0;
        if (const auto& planned = epilogue_windows[k]; planned && planned->layout.matches(mask_stride, dot_stride)) {
          stream.push_back(planned->descriptor);
          g_declared_epilogue_windows.fetch_add(1, std::memory_order_relaxed);
        } else {
          // Host materialization/other formats retain the same late constructor.
          add_stream(stream, describe_window(k, mask_stride, dot_stride));
        }
      }
    }
  }

  void streams() {
    // Up: per block [the dX conv,] the split, the identity sum (sk[k][b]);
    // up_pre[k][b] its block's first stream.
    for (size_t k = 0; k < n_st; ++k) {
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
        else emit_split(transposed_splits.at(k).value(), dxt_rs[k]);
      }
      if (S[k].input_plan.phase()) emit_phase_windows(k);
      (this->*stage_handlers[k]->lower)(k);
    }
  }

  bool load_programs() {
    program_stream::validate_schedule(program_stages, stream, program_stream::catalogue());
    if (load_selected_stream(0)) return true;
    return skip("no selected program");  // as the forward chain's
  }

  bool host_objects() {
    phase.emplace("npu_chain.bwd_buffers_weights");
    scratch = acquire_npu_out(kScratchBytes);
    for (size_t k = 0; k < n_st; ++k) {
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
    g_chain_bwd_runs.fetch_add(1, std::memory_order_relaxed);
    phase.emplace("npu_chain.bwd_results");
    // A transposed dX's dY phases (TransposedSplit::phases): attached to dY
    // before any node finishes (finish_node releases arguments), so the conv
    // backward node, which runs after this submission for its dW, reads them
    // in place (dw_by_3x3, TransposedPhases).
    for (size_t k = 0; k < n_st; ++k) {
      const auto* split = S[k].input_plan.transposed();
      if (!split || !split->phases) continue;
      const int64_t c = 4 * Grid::bw(cdy[k]);
      auto pr = std::make_shared<XdnaPhaseRows>();
      pr->phases = g.rows_tensor(dxt_rows[k], c, c, true);
      attach_phase_rows(planned_tensor(split->operands.gradient), std::move(pr));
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
      auto r = g.rows_tensor(out[k], cw_r[k], 0, zero_padding);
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
                   &Exec::lower_window, &Exec::host_stage, &Exec::bind_stage, nullptr, &Exec::describe_matrix_recipe, &Exec::declare_window_program_stages}},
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
    cs.channel_init = st.channel_init;
    cs.unary_outputs = st.unary_outputs;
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
