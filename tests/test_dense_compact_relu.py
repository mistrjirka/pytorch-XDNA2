"""Host-only check of Dense V2 compact egress into in-place BF16 ReLU."""
from pathlib import Path
import subprocess


def test_dense_compact_relu_does_not_materialize(tmp_path):
    root = Path(__file__).resolve().parents[1]
    native = root / 'xdna_train/_native'
    dense = (native / 'dense_linear_execution.inc').read_text()
    relu = (native / 'float_loss_execution.inc').read_text()
    # Compile the production egress and admission branches with fake BOs,
    # rather than duplicating their pending-writer or coherency checks.
    egress = dense[dense.index('      if(plan.transpose() && weight.fold)return skip("ordinary dX'):]
    egress = egress.split('\n    }\n', 1)[0]
    publish = dense[dense.index('      egress.owner.reset(); // release the temporary Tensor pin'):]
    publish = publish.split('\n    }\n', 1)[0]
    admission = relu[relu.index('    if(operation.mode==M::Bf16Relu) {'):]
    admission = admission.split('\n    for(size_t i=0;i<reads.size();++i)', 1)[0]
    cpp = tmp_path / 'compact.cpp'
    cpp.write_text(r'''
#include "dense_sample_stream.h"
#include "float_loss_plan.h"
#include "allocation_version.h"
#include <atomic>
#include <cassert>
#include <functional>
#include <memory>
#include <mutex>
extern "C" void loss_map_frame(const uint8_t*,const uint8_t*,uint8_t*,const uint8_t*,
    uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
namespace c10 { using SymInt=int64_t; }
enum class XdnaCoherency { HostDirty, DeviceDirty };
struct Allocation {
  std::vector<uint16_t> payload;
  uint16_t* bo;
  size_t bytes;
  XdnaCoherency coherency=XdnaCoherency::HostDirty;
  std::atomic<bool> pending_value{false};
  std::mutex pending_mutex;
  std::function<void()> pending_host_write;
  explicit Allocation(size_t n):payload(n,0xffff),bo(payload.data()),bytes(n*2) {}
};
namespace at {
constexpr int kBFloat16=0;
struct Tensor {
  std::shared_ptr<Allocation> allocation;
  auto storage() const { return *this; }
  size_t nbytes() const { return allocation->bytes; }
  bool is_neg() const { return false; }
  bool is_conj() const { return false; }
};
}
auto* allocation_from_tensor(const at::Tensor& t) { return t.allocation.get(); }
bool virtual_value_of(const at::Tensor&) { return false; }
bool tensor_view_matches(const at::Tensor& t,const step_graph::Tensor& v) {
  return t.nbytes()==size_t(v.sizes[0]*v.sizes[1]*2);
}
int allocation_stamp(const Allocation&) { return 0; }
bool skip(const char*) { return false; }
at::Tensor xdna_empty_like_shape(const std::vector<int64_t>& shape,int) {
  return {std::make_shared<Allocation>(shape.at(0)*shape.at(1))};
}
struct Buffer { std::shared_ptr<Allocation> owner; };
void prepare_npu_output(const at::Tensor& t) { assert(t.allocation->bo); }
Buffer borrow_allocation(const at::Tensor& t) { return {t.allocation}; }
void mark_device_dirty(const at::Tensor& t) { t.allocation->coherency=XdnaCoherency::DeviceDirty; }
struct Node { bool done; at::Tensor tensor; };
namespace chain_match {
const at::Tensor* tensor_arg(const Node& n,int) { return &n.tensor; }
}
struct Harness {
  float_loss_plan::Operation operation;
  struct Read { std::optional<size_t> producer; step_graph::Tensor view; };
  std::vector<Read> reads;
  std::vector<std::unique_ptr<Node>> order;
  size_t node=1;
  at::Tensor target;
  std::optional<int> target_stamp;
  bool admit() {
    using M=float_loss_plan::Mode;
''' + admission + r'''
    return false;
  }
};
int main() {
  const dense_linear::Logical logical({8,512,7,7},25088,4096,0,true,true);
  const auto weight=logical.weight;
  const dense_linear::Plan plan(logical.batch,weight,logical.direction,logical.bias);
  at::Tensor result;
  Buffer egress;
  int out=0,stream=0,targets=0,copies=0;
  const auto append_sample_stream=[&](const auto& recipe,int,int,int,const Buffer& dst) {
    assert(recipe.inverse && size_t(recipe.plain_bytes())==dst.owner->bytes);
    // Model the device drain; no mapped host read or deferred job is needed.
    for(size_t i=0;i<dst.owner->payload.size();++i)dst.owner->bo[i]=i%2?0x3f80:0xbf80;
    ++copies;
  };
  const auto publish_compact=[&]() -> bool {
''' + egress + publish + r'''
    return true;
  };
  assert(publish_compact() && copies==1 && !result.allocation->pending_host_write);
  step_graph::Tensor view;
  view.xdna=true; view.dtype="BFloat16"; view.sizes=logical.output_shape(); view.strides={4096,1};
  const auto op=float_loss_plan::dense_relu(view,logical);
  assert(op);
  Harness h{*op,{{0,view}},{}};
  h.order.emplace_back(std::make_unique<Node>(Node{true,{}}));
  h.order.emplace_back(std::make_unique<Node>(Node{false,result}));
  int materializations=0;
  assert(h.admit() && h.target.allocation==result.allocation);
  auto* words=h.target.allocation->bo;
  for(size_t first=0;first<op->count;first+=512) {
    auto* frame=reinterpret_cast<uint8_t*>(words+first);
    loss_map_frame(frame,nullptr,frame,nullptr,512,16,op->count,first/512,0,0);
  }
  for(size_t i=0;i<op->count;++i)assert(words[i]==(i%2?0x3f80:0));
  assert(materializations==0);
  // Negative control: a real pending host writer must be rejected, not run.
  result.allocation->pending_host_write=[&] { ++materializations; };
  assert(!h.admit() && materializations==0);
  result.allocation->pending_host_write(); // stand-in for an explicit host reader
  assert(materializations==1);
}
''')
    exe = cpp.with_suffix('')
    subprocess.run(['c++', '-std=c++17', '-I'+str(native), str(cpp),
                    str(root/'xdna_train/_designs/float_loss_kernel.cc'), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=5)
