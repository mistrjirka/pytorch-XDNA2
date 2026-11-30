"""Host-only tests for the dense Linear / Adam / dW physical ABI."""
from pathlib import Path
import subprocess

import pytest


def test_dense_linear_plan(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "dense.cc"
    source.write_text(r'''
#include "dense_linear.h"
#include "parameter_pack_layout.h"
#include "optimizer_execution.h"
#include "dw_stream.h"
#include "allocation_version.h"
#include "field_gradient_layout.h"
#include "state_field_reads.h"
#include "dense_sample_stream.h"
#include "dense_state_ingress.h"
#include <cassert>
#include <limits>
#include <set>
#include <tuple>
using namespace dense_linear;
int main() {
  assert(samples({769}) == 1);
  assert(samples({4, 77, 768}) == 308);
  assert(samples({4, 0, 768}) == 0);
  WeightLayout folded(65 * 7, 129, pixel_columns::Layout(65, 7));
  assert(folded.k_padded == 896 && folded.o_padded == 256);
  for (int k = 0; k < folded.k; ++k)
    assert(folded.logical_column(folded.physical_column(k)) == k);
  for (int q = 0; q < folded.k_padded; ++q)
    assert(folded.logical_column(q).has_value() == (q % 128 < 65));
  // Same parameter used in ordinary and folded contractions. Verify the
  // actual word descriptors against independent logical indexing.
  const WeightLayout plain(455, 129);
  assert(canonical_weight({folded, folded}).same_order(folded));
  const RootPlan tied({folded, plain}, {{13, folded}, {19, plain}});
  auto canonical = tied.state;
  assert(tied.gradients.size() == 2 && tied.inputs.size() == 2);
  assert(tied.contraction(3, Direction::Forward).weight.same_order(plain));
  assert(tied.contraction(3, Direction::InputGradient).weight.same_order(plain));
  assert(tied.dw_x(3).channels == 512 && tied.dw_dy(3).channels == 256);
  assert(tied.inputs[0].source_column(1) == 128 && tied.inputs[0].inverse_column(128) == 1);
  const auto rx = SampleStream::compact(3,455,512,false);
  const auto tx = SampleStream::compact(3,455,512,true);
  assert(rx.plain_bytes()==2732 && tx.sample_bytes()==1024*512*2);
  assert(rx.key()!=tx.key() && tx.args().find("--sample-stream-inverse 1")!=std::string::npos);
  const auto image_tx=SampleStream::raster(3,65,1,7,896,9,128,0,128,10368,true,true);
  assert(image_tx.plain_bytes()==20736);
  bool halo_rejected=false;
  try { (void)SampleStream::raster(3,65,1,7,896,9,128,0,128,10368,true,false); }
  catch(const std::invalid_argument&) {halo_rejected=true;}
  assert(halo_rejected);
  const dense_state_ingress::Recipe pmv_init{tied.state,dense_state_ingress::Mode::ParameterMoments};
  const dense_state_ingress::Recipe p_only{tied.state,dense_state_ingress::Mode::ParameterOnly};
  assert(pmv_init.key()!=p_only.key() && pmv_init.state_bytes()==tied.state.state_bytes());
  const FoldWorker fold{3, 65, 1, 7, 128, 9, 1152, 128, 3456, tied.state, false, false};
  assert(fold.key() == "fold_worker_3_65_1_7_128_9_1152_128_3456_0_0_0_0");
  assert(fold.args().find("--fold-worker-state-channels 0") != std::string::npos);
  auto uninitialized = fold;
  uninitialized.inverse = true;
  bool fold_denied = false;
  try { uninitialized.validate(); } catch (const std::invalid_argument&) { fold_denied = true; }
  assert(fold_denied);
  uninitialized.image_zero = true;
  uninitialized.validate();
  for (int q = 0; q < tied.state.k_padded; ++q) {
    const auto source = tied.inputs[0].source_column(q);
    if (q < tied.state.k) assert(source && tied.inputs[0].inverse_column(*source) == q);
    else assert(!source);
  }
  assert(tied.adam_chunks() == canonical.state_chunks());
  assert(tied.gradients[0].first == 13 && tied.gradients[1].first == 19);
  const auto read = [](int64_t sid) {
    step_graph::Tensor v;
    v.sid = sid; v.sizes = {129,455}; v.strides = {455,1}; v.dtype = "BFloat16";
    return step_graph::Read{v, {0, {}}, {}};
  };
  const optimizer_execution::DenseUpdate update({read(1),read(2),read(3)}, tied);
  assert(update.layout().state_bytes == size_t(tied.state.state_bytes()));
  assert(update.accepts_gradient_order(tied.gradient_input(13).state));
  assert(!update.accepts_gradient_order(folded));
  assert(update.gradient_add_stream().bytes() == size_t(tied.state.chunks * 2048));
  assert(update.gradient_add_stream().key() == "bf16add131072");
  {
    using namespace step_graph;
    Graph graph(22);
    const auto tensor = [&read](int64_t sid) {
      Value v; v.kind = Value::Tensor_; v.t = read(sid).view; return v;
    };
    graph[13].out = {read(10).view};
    graph[19].out = {read(11).view};
    graph[20].op = "aten::add_.Tensor";
    graph[20].args = {tensor(10), tensor(11)};
    graph[20].out_alias = {0};
    graph[21].args = {tensor(10)};
    const auto plan = optimizer_execution::dense_gradient(update, graph, trace(graph), 21, {0,{}});
    assert(plan.terms == std::vector<size_t>({13,19}));
    assert(plan.result.producer == 20 && plan.result.view.sid == 10);
    assert(plan.adds.size() == 1 && plan.adds[0].aliases_left);
    assert(plan.adds[0].left.producer == 13 && plan.adds[0].right.producer == 19);
    const int64_t gbytes = update.gradient_add_stream().bytes();
    const int64_t sbytes = update.layout().state_bytes;
    const auto bound = optimizer_execution::bind_dense_gradient(update, plan, plan.result, plain,
        64, 64 + gbytes, 128, 128 + sbytes, false);
    assert(bound.source == 64 && bound.state == 128);
    assert(bound.source_bytes() == gbytes && bound.state_bytes() == sbytes);
    assert(bound.active_chunks == bound.state_chunks);
    const auto rejected = [&](int64_t source_capacity, int64_t state_capacity) {
      try { (void)optimizer_execution::bind_dense_gradient(update, plan, plan.result, plain,
          64, source_capacity, 128, state_capacity, false); }
      catch(const std::invalid_argument&) { return true; }
      return false;
    };
    assert(rejected(63+gbytes,128+sbytes));
    assert(rejected(64+gbytes,127+sbytes));
    bool stale_denied = false;
    try { (void)optimizer_execution::bind_dense_gradient(update, plan, plan.adds[0].left, plain,
        64, 64 + gbytes, 128, 128 + sbytes, false); }
    catch (const std::invalid_argument&) { stale_denied = true; }
    assert(stale_denied);
    graph[21].args = {tensor(11)};
    bool denied = false;
    try { (void)optimizer_execution::dense_gradient(update, graph, trace(graph), 21, {0,{}}); }
    catch (const std::invalid_argument&) { denied = true; }
    assert(denied);  // missing the sum must not update from just one contribution
  }
  {
    // The host read .grad before opt.step(): G completed in an earlier flush,
    // so this flush has no dW terms and the read has no producer.
    using namespace step_graph;
    const optimizer_execution::DenseUpdate later({read(1),read(2),read(3)}, RootPlan({plain}, {}, plain));
    const auto plan_for = [&later](Tensor g) {
      Graph graph(1);
      Value v; v.kind = Value::Tensor_; v.t = std::move(g);
      graph[0].args = {v};
      return optimizer_execution::dense_gradient(later, graph, trace(graph), 0, {0,{}});
    };
    const auto finished = plan_for(read(10).view);
    assert(!finished.result.producer && finished.result.view.sid == 10);
    assert(finished.terms.empty() && finished.adds.empty());
    const auto rejected = [&](Tensor g) {
      try { (void)plan_for(std::move(g)); } catch (const std::invalid_argument&) { return true; }
      return false;
    };
    auto pending = read(10).view; pending.pending = true;
    auto shaped = read(10).view; shaped.sizes = {455,129};
    auto host = read(10).view; host.xdna = false;
    assert(rejected(pending) && rejected(shaped) && rejected(host));
    // With dW terms in this flush, a producerless G still omits them.
    Graph graph(1);
    Value v; v.kind = Value::Tensor_; v.t = read(10).view;
    graph[0].args = {v};
    bool omitted = false;
    try { (void)optimizer_execution::dense_gradient(update, graph, trace(graph), 0, {0,{}}); }
    catch (const std::invalid_argument&) { omitted = true; }
    assert(omitted);
  }
  const dw_stream::Map1x1 dw(3, tied.dw_x(3).channels, tied.dw_dy(3).channels, plain.panel_channels());
  for (int o = 0; o < plain.o_padded; ++o)
    for (int q = 0; q < plain.k_padded; ++q)
      assert(dw.gradient_byte(q, o, true) == plain.cell(o, q).state_element(1) * 2);
  assert(!tied.gradients[0].second.direct() && tied.gradients[1].second.direct());
  assert(canonical.same_order(canonical_weight({plain, folded})));
  assert(canonical.same_order(canonical_weight({folded}, canonical)));
  assert(canonical_weight({plain}, folded).same_order(folded));  // later flush
  const CoefficientMap mapped(canonical, folded), direct(canonical, plain);
  assert(!mapped.direct() && direct.direct());
  assert(folded.physical_column(1) == 128 && canonical.physical_column(1) == 1);
  std::vector<int> state(canonical.state_bytes() / 2);
  const auto fill = [](const WeightLayout& w, auto fn) {
    std::vector<int> compact(w.chunks * 1024);
    for (int o = 0; o < w.o; ++o)
      for (int q = 0; q < w.k; ++q)
        compact[w.cell(o, w.physical_column(q)).packed_element()] = fn(o, q);
    return compact;
  };
  for (int o = 0; o < canonical.o; ++o)
    for (int q = 0; q < canonical.k; ++q) {
      const auto c = canonical.cell(o, q);
      state[c.state_element(2)] = 1 + o % 7 + q % 17;
      state[c.state_element(3)] = 9;
      state[c.state_element(4)] = 10;
    }
  const auto transfer = [](const CoefficientMap& m, const auto& source, bool gradient) {
    const auto& dst = gradient ? m.state : m.consumer;
    std::vector<int> result(dst.chunks * 1024);
    for (int64_t tile = 0; tile < dst.chunks; ++tile) {
      const auto frame = parameter_pack::dense_map_frame(m, tile, gradient);
      for (auto span : frame.spans)
        for (int64_t i = 0; i < 2 * span.words; ++i)
          result.at(tile * 1024 + 2 * span.target + i) = source.at(2 * span.source + i);
    }
    return result;
  };
  const auto packed_p = transfer(mapped, state, false);
  assert(packed_p == fill(folded, [](int o, int q){return 1 + o % 7 + q % 17;}));
  for (int o = 0; o < folded.o_padded; ++o)
    for (int ci = 0; ci < folded.k_padded; ++ci) {
      const auto q = folded.logical_column(ci);
      auto f = mapped.pack_cell(false, o, ci), d = mapped.pack_cell(true, ci, o);
      assert(bool(f) == bool(d) && bool(f) == (bool(q) && o < folded.o));
      if (f) {
        assert(f->state_element(2) == d->state_element(2));
        assert(packed_p[folded.cell(o,ci).packed_element()] == state[f->state_element(2)]);
      }
    }
  const auto g0 = fill(plain, [](int o, int q){return 3 + o % 5 + q % 11;});
  const auto g1 = fill(folded, [](int o, int q){return -11 + o % 13 - q % 5;});
  const auto into_state = transfer(mapped, g1, true);
  const auto logical_g1 = fill(plain, [](int o, int q){return -11 + o % 13 - q % 5;});
  assert(into_state == logical_g1);
  for (int o = 0; o < canonical.o; ++o)
    for (int q = 0; q < canonical.k; ++q) {
      const auto c = canonical.cell(o,q);
      const auto at = c.packed_element();
      state[c.state_element(1)] = g0[at] + into_state[at];
      assert(state[c.state_element(1)] == -8 + o % 5 + q % 11 + o % 13 - q % 5);
      assert(state[c.state_element(3)] == 9 && state[c.state_element(4)] == 10);
    }
  // Persist a homogeneous folded order, then reuse it in a later flush
  // where only the ordinary use is visible. Model two publications with
  // real allocation stamps and read each logical P/M/V field explicitly.
  const state_fields::Dense persisted = std::get<state_fields::Dense>(state_field_reads::root_order(
      step_graph::FieldRoot{455 * 129, 0, 0, 0, 455, 129, 65, 7}));
  const auto identity = std::make_shared<const allocation_version::Identity>();
  const allocation_version::Stamp old(identity, 4), next(identity, 5);
  assert(old.matches(identity, 4) && !old.matches(identity, 5) && next.matches(identity, 5));
  assert(!next.matches(std::make_shared<const allocation_version::Identity>(), 5));
  assert(canonical_weight({plain}, persisted).same_order(folded));
  assert(!state_fields::same_order(persisted, plain));
  const int64_t first = 3;
  std::vector<uint16_t> pmv(persisted.state_bytes()/2 + first * adam_layout::kInObj, 0);
  struct Owner { state_fields::Field field; state_fields::Order order; const void* state; int64_t first; };
  const Owner bindings[] = {{state_fields::Field::Parameter,persisted,&pmv,first},
    {state_fields::Field::FirstMoment,persisted,&pmv,first},{state_fields::Field::SecondMoment,persisted,&pmv,first}};
  const Owner* live[] = {&bindings[0],&bindings[1],&bindings[2]};
  assert(state_fields::same_dense_arena(persisted,live));
  live[1] = old.matches(identity,5) ? &bindings[1] : nullptr;
  assert(!state_fields::same_dense_arena(persisted,live));
  live[1] = next.matches(identity,5) ? &bindings[1] : nullptr;
  assert(state_fields::same_dense_arena(persisted,live));
  assert(!state_fields::same_dense_arena(plain,live));
  for (int step = 1; step <= 2; ++step) {
    for (int64_t role = 0; role < 3; ++role) {
      const field_gradient_layout::Source source{455 * 129, state_fields::Field(role), persisted};
      for (int64_t j = 0; j < source.values; ++j) pmv.at(first * adam_layout::kInObj + source.word(j)) += uint16_t(j%53 + role + 1);
      state_fields::for_each_dense_value(persisted, first, [&](int64_t base, int64_t lane, int64_t j) {
        assert(pmv.at(base+(2+role)*1024+lane) == step*(j%53+role+1));
      });
      assert(pmv.at(first * adam_layout::kInObj + persisted.cell(0,65).state_element(2+role)) == 0);
      assert(pmv.at(first * adam_layout::kInObj + persisted.cell(129,0).state_element(2+role)) == 0);
    }
  }
  WeightLayout a(131, 171);
  std::set<std::pair<int64_t, int64_t>> cells;
  for (int o = 0; o < a.o_padded; ++o)
    for (int k = 0; k < a.k_padded; ++k) {
      const auto p = a.cell(o, k);
      assert(p.chunk >= 0 && p.chunk < a.chunks && p.lane >= 0 && p.lane < 1024);
      assert(cells.emplace(p.chunk,p.lane).second);
    }
  assert(cells.size() == 256 * 256 && a.chunks == 64);
  assert(a.p_chunk(false, 1, 1, 0, 0) == 24);
  assert(a.p_chunk(false, 1, 1, 1, 3) == 31);
  assert(a.p_chunk(true, 1, 1, 0, 0) == 36);
  assert(a.p_chunk(true, 1, 1, 1, 3) == 55);
  const auto large = WeightLayout(25088, 4096);
  assert(large.state_bytes() == 1027604480);
  const Plan f(3, large, Direction::Forward, true), d(3, large, Direction::InputGradient, false);
  assert(f.weight_bytes() == 115900416 && d.weight_bytes() == 115605504);
  assert(f.blocks() == 32 && f.chunks() == 392 && f.objects_per_block() == 393);
  assert(d.blocks() == 196 && d.chunks() == 64 && d.objects_per_block() == 64);
  assert(f.streams() == d.streams() && f.streams() == 1);
  for (const Plan* p : {&f, &d}) {
    using P = parameter_pack::DensePackLayout;
    const P pack{*p};
    const int stripes = 1;
    std::set<int64_t> targets;
    for (int64_t line = 0; line < pack.lines(); ++line)
      for (int64_t first = 0; first < stripes; ++first)
        for (int64_t pos = first; pos < pack.line_extent();) {
          const auto lo = pack.run(line, pos, 0, stripes);
          const auto hi = pack.run(line, pos, 1, stripes);
          assert(lo.count == hi.count && lo.count >= 1 && lo.target + P::kHalfWords == hi.target);
          for (const auto& task : {lo, hi})
            for (int64_t i = 0; i < task.count; ++i) {
              const auto at = pos + i * stripes;
              const auto block = p->transpose() ? at : line;
              const auto reduction = p->transpose() ? line : at;
              const int half = task.target % P::kObjectWords != 0;
              const auto src = task.source + i * task.source_repeat_stride;
              const auto dst = task.target + i * task.target_repeat_stride;
              assert(targets.insert(dst).second);
              assert(dst + P::kHalfWords <= p->weight_bytes() / 4);
              for (int slot = 0; slot < 4; ++slot)
                assert(src + (slot / 2 * 2 + slot % 2) * P::kStateChunkWords ==
                    p->weight.p_chunk(p->transpose(), block, reduction, half, slot) * P::kStateChunkWords + P::kParamFieldWords);
            }
          pos += lo.count * stripes;
        }
    assert(targets.size() == size_t(p->blocks() * p->chunks() * 2));
  }
  const Plan over(1025, WeightLayout(65600, 4097), Direction::Forward, false);
  assert(over.groups() == 2 && over.core_iterations() == 66 && over.reduction_parts() == 2);
  assert(over.reduction_part(0).count == 1023);
  assert(over.reduction_part(1).first == 1023 && over.reduction_part(1).count == 3);
  const Plan inverse(1025, WeightLayout(65600, 4097), Direction::InputGradient, false);
  assert(over.result().bytes() == inverse.activations().bytes());
  assert(over.result().element(1024, 128) == inverse.activations().element(1024, 128));
  const Plan empty(0, WeightLayout(1, 1), Direction::Forward, false);
  assert(empty.streams() == 0 && empty.output_bytes() == 0);
  const Plan s1(257, WeightLayout(513, 137), Direction::Forward, false);
  const Plan s4(1028, WeightLayout(513, 137), Direction::Forward, false);
  assert(s1.streams() == s4.streams());
  bool rejected = false;
  try { WeightLayout(std::numeric_limits<int64_t>::max(), 3); }
  catch (const std::overflow_error&) { rejected = true; }
  assert(rejected);
  // More than INT32_MAX mathematical weights still has a valid 64-bit layout.
  assert(WeightLayout(70000, 70000).state_bytes() > int64_t{1} << 32);
}
''')
    exe = tmp_path / "dense"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers",
                    "-Wno-error=deprecated-declarations",
                    "-I", str(root / "xdna_train/_native"), str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, cwd=tmp_path)


def test_design_sample_and_pack_patterns(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    # These two modules contain only arithmetic descriptors, not AIE imports.
    monkeypatch.syspath_prepend(str(root / "xdna_train/_designs"))
    from dense_window_layout import DenseWindow
    from flat_weight_pack import DensePack

    w = DenseWindow(1025, 392, 32, 1)
    assert w.x(0, 0, 0, 392, 32).sizes == (32, 392, 128, 64)
    assert w.x(0, 0, 0, 392, 32).strides[0] == 0
    assert w.c(1, 0, 0, 32).offset == 1024 * 64
    assert w.c(1, 0, 0, 32).strides[:2] == (4 * 1024 * 64, 2 * 1024 * 64)
    assert w.c(1, 7, 31, 1).sizes == (1, 2, 16, 512)
    assert w.valid_rows(1, 0, 0) == 1 and w.valid_rows(1, 0, 1) == 0
    with pytest.raises(ValueError):
        w.x(0, 0, 0, 391, 32)
    for transpose, stripe, bias in [(False, 16, True), (True, 4, False)]:
        pack = DensePack(25088, 4096, transpose, bias)
        assert pack.result_bytes == (115605504 if transpose else 115900416)
        source, target = pack.run(0, 0, 0, stripe)
        assert source[0] == 1024 and target[0] == 0
        assert source[1][0][0] == target[1][0][0] > 1
        assert pack.run(0, 0, 1, stripe)[1][0] == 1152
    _, (_, shape) = DensePack(25088, 4096, True).run(0, 0, 0, 8)
    assert shape[0] == (1, 0)  # 8-way D stripe exceeds the address stride field


def test_tied_folded_and_plain_share_one_adam_state(monkeypatch):
    """Check reference address equivalence and reuse state over two updates."""
    import array
    import torch

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "xdna_train/_designs"))
    from dense_weight_mapping import DenseWeightMapping
    from flat_weight_pack import CHUNK, STATE_WORDS

    k, o = 65 * 7, 3
    pmap = DenseWeightMapping(k, o, 0, consumer_channels=65, consumer_pixels=7)
    gmap = DenseWeightMapping(k, o, 1, consumer_channels=65, consumer_pixels=7)
    state, consumer = pmap.orders
    assert consumer.physical(1) == 128 and state.physical(1) == 1
    assert (state.ci_blocks, consumer.ci_blocks) == (8, 14)

    def pack(root, order, field=0, stride=CHUNK):
        buf = array.array('H', [0]) * (order.chunks * stride)
        idx = root.contiguous().view(torch.uint16).tolist()
        for a, row in enumerate(idx):
            for j, v in enumerate(row):
                ch, lane = order.cell(a, order.physical(j))
                buf[ch * stride + field + lane] = v
        return buf

    def unpack(buf, order, field=0, stride=CHUNK):
        out = []
        for a in range(o):
            for j in range(k):
                ch, lane = order.cell(a, order.physical(j))
                out.append(buf[ch * stride + field + lane])
        return torch.tensor(out, dtype=torch.uint16).view(torch.bfloat16).reshape(o, k)

    def dma_transfer(spec, src):
        dst = array.array('H', [0xFFFF]) * (spec.span_bytes(spec.orders[1]) // 2)
        for zero, start, end, n in spec.spans():
            a, b, words = start // 2, end // 2, n // 2
            assert end % 4 == start % 4 == n % 4 == 0
            dst[b:b + words] = array.array('H', [0]) * words if zero else src[a:a + words]
        return dst

    rng = torch.Generator().manual_seed(21)
    weight = torch.randn((o, k), generator=rng).bfloat16()
    x0, x1 = [torch.randn((3, k), generator=rng).bfloat16() for _ in range(2)]
    dy0, dy1 = [torch.randn((3, o), generator=rng).bfloat16() for _ in range(2)]
    g0, g1 = (dy0.T.float() @ x0.float()).bfloat16(), (dy1.T.float() @ x1.float()).bfloat16()
    p = pack(weight, state, 2 * CHUNK, STATE_WORDS)
    folded_p = dma_transfer(pmap, p)
    assert torch.equal(unpack(folded_p, consumer, 2 * CHUNK, STATE_WORDS), weight)
    # P is shared by both F and D packing; the D consumer switches n/k
    # before forming exponent groups, not before selecting a state root.
    for col in (0, 1, 6, 7, 454):
        q = consumer.physical(col)
        for co in range(o):
            ch, lane = consumer.cell(co, q)
            assert folded_p[ch * STATE_WORDS + 2 * CHUNK + lane] == weight.view(torch.uint16)[co, col].item()
    private_term = pack(g1, consumer)
    assert torch.equal(unpack(dma_transfer(gmap, private_term), state), g1)

    # Work in the selected sample order instead of moving live weights or
    # gradient fields. The original pixel-major source has exact zero holes.
    src_columns = [consumer.physical(j) for j in range(k)]
    x_folded = torch.zeros((3, consumer.ci_blocks * 64), dtype=torch.bfloat16)
    x_folded[:, src_columns] = x1
    canonical_x = torch.zeros((3, state.ci_blocks * 64), dtype=torch.bfloat16)
    canonical_x[:, :k] = x_folded[:, src_columns]
    assert not torch.count_nonzero(canonical_x[:, k:])
    g1_folded_call = (dy1.T.float() @ canonical_x[:, :k].float()).bfloat16()
    assert torch.equal(g1_folded_call, g1)
    p0 = torch.nn.Parameter(weight.clone())
    p1 = torch.nn.Parameter(weight.clone())
    opt0, opt1 = torch.optim.Adam([p0]), torch.optim.Adam([p1])
    for step, sign in enumerate((1, -1), 1):
        p0.grad = g0 + sign * g1
        p1.grad = g0 + sign * g1_folded_call
        opt0.step()
        opt1.step()
        for field in ('step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(opt0.state[p0][field], opt1.state[p1][field])
        assert opt1.state[p1]['step'].item() == step and len(opt1.state) == 1
        assert torch.equal(p0, p1)
        forward = canonical_x[:, :k].float() @ p1.T.float()
        torch.testing.assert_close(forward, x1.float() @ p0.T.float(), rtol=0, atol=0)
        dx_folded = torch.zeros_like(x_folded)
        dx_folded[:, src_columns] = (dy1.float() @ p1.float()).bfloat16()
        assert torch.equal(dx_folded[:, src_columns], (dy1.float() @ p0.float()).bfloat16())
