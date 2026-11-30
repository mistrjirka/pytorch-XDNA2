"""Exercise the actual staged-result shell without Torch, XRT or an NPU."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PreparedNodeOutputsTest(unittest.TestCase):
    def test_event_preflight_old_readers_ownership_and_failure_cleanup(self):
        compiler = shutil.which('c++')
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        native = root / 'xdna_train/_native'
        text = (native / 'torch_xdna_device.cpp').read_text()
        declaration = 'struct RowWriteVersion {' + text.split('struct RowWriteVersion {', 1)[1].split('struct DeferredNode {', 1)[0]
        begin = text.index('const at::Tensor& tensor_argument_at(')
        resolver = text[begin:text.index('\nvoid preserve_optimizer_writes(', begin)]
        source = r'''
#include "prepared_results.h"
#include "channel_writes.h"
#include "row_initialization.h"
#include "allocation_version.h"
#include <atomic>
#include <cassert>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#define TORCH_CHECK(condition, message) do { if (!(condition)) throw std::runtime_error(message); } while (false)
struct XdnaAllocation;
struct DeferredNode;
namespace c10 {
template<class T> using weak_intrusive_ptr = std::weak_ptr<T>;
enum ScalarType { BFloat16, Float };
inline std::string toString(ScalarType value) { return value == BFloat16 ? "BFloat16" : "Float"; }
struct StorageImpl {
  size_t extent = 96;
  bool marker = false;
  std::shared_ptr<XdnaAllocation> allocation;
  std::shared_ptr<DeferredNode> writer;
};
struct Storage {
  std::shared_ptr<StorageImpl> owner;
  StorageImpl* unsafeGetStorageImpl() const { return owner.get(); }
  size_t nbytes() const { return owner->extent; }
  auto getWeakStorageImpl() const { return weak_intrusive_ptr<StorageImpl>(owner); }
};
}
namespace at {
constexpr auto kBFloat16 = c10::BFloat16;
struct Shape {
  std::vector<int64_t> value;
  std::vector<int64_t> vec() const { return value; }
  bool operator==(const Shape& other) const { return value==other.value; }
};
struct Tensor {
  std::shared_ptr<c10::StorageImpl> owner;
  std::vector<int64_t> shape{2,4,2,3}, stride{24,6,3,1};
  int64_t offset = 0;
  c10::ScalarType type = c10::BFloat16;
  bool xdna = true, negative = false, conjugate = false;
  bool defined() const { return bool(owner); }
  auto scalar_type() const { return type; }
  auto dtype() const { return c10::toString(type); }
  size_t dim() const { return shape.size(); }
  auto sizes() const { return Shape{shape}; }
  auto strides() const { return Shape{stride}; }
  auto storage_offset() const { return offset; }
  auto storage() const { return c10::Storage{owner}; }
  bool is_neg() const { return negative; }
  bool is_conj() const { return conjugate; }
  bool is_contiguous() const { step_graph::Tensor t; t.sizes=shape; t.strides=stride; return step_graph::contiguous(t); }
};
}
namespace c10 {
struct IValue {
  std::variant<std::monostate,at::Tensor,std::vector<IValue>> value;
  IValue() = default;
  IValue(at::Tensor tensor) : value(std::move(tensor)) {}
  IValue(std::vector<IValue> values) : value(std::move(values)) {}
  bool isTensor() const { return std::holds_alternative<at::Tensor>(value); }
  bool isList() const { return std::holds_alternative<std::vector<IValue>>(value); }
  const auto& toTensor() const { return std::get<at::Tensor>(value); }
  const auto& toListRef() const { return std::get<std::vector<IValue>>(value); }
};
}
namespace torch::jit { using Stack = std::vector<c10::IValue>; }
struct Conv3x3wPacked { void* bo = reinterpret_cast<void*>(1); int tag = 0; };
struct XdnaConvRows { std::shared_ptr<void> buffer; Conv3x3wPacked* npu = nullptr; };
struct XdnaVirtualValue {
  enum class Composite { None, Other };
  Composite composite = Composite::None;
  std::vector<int> segments, operands;
  std::shared_ptr<XdnaConvRows> rows;
  std::vector<int64_t> sizes{2,4,2,3}, strides{24,6,3,1};
  int64_t storage_offset = 0;
  std::string dtype = "BFloat16";
};
using SavedSnapshot=std::variant<at::Tensor>;
using SavedValueFactory=std::function<SavedSnapshot(const at::Tensor&)>;
struct Job { std::function<void()> work; bool done = false; };
struct XdnaAllocation {
  size_t bytes = 4096;
  std::atomic<bool> pending_value{false};
  std::atomic<uint64_t> write_epoch{5};
  std::mutex pending_mutex, virtual_mutex;
  std::shared_ptr<Job> pending_host_write;
  std::shared_ptr<XdnaVirtualValue> virtual_value;
  std::shared_ptr<void> channel_stats, pool_index, stem_rows, phase_rows;
  std::shared_ptr<const allocation_version::Identity> identity = std::make_shared<allocation_version::Identity>();
  std::function<void()> dependents;
  std::function<void(const SavedValueFactory&)> saved_dependents;
};
bool is_xdna(const at::Tensor& value) { return value.defined() && value.xdna; }
bool tensor_view_matches(const at::Tensor& tensor,const step_graph::Tensor& view) {
  return is_xdna(tensor) && view.xdna && tensor.shape==view.sizes && tensor.stride==view.strides &&
      tensor.offset==view.offset && tensor.dtype()==view.dtype;
}
void* marker_of(c10::StorageImpl* storage) { return storage && storage->marker ? storage : nullptr; }
XdnaAllocation* xdna_allocation_of(c10::StorageImpl* storage) { return storage ? storage->allocation.get() : nullptr; }
allocation_version::Stamp allocation_stamp(XdnaAllocation& allocation) { return {allocation.identity,allocation.write_epoch.load()}; }
bool allocation_matches(const std::optional<allocation_version::Stamp>& stamp, XdnaAllocation& allocation) {
  return allocation_version::matches(stamp,allocation.identity,allocation.write_epoch.load());
}
void wait_pending_host_write(XdnaAllocation* allocation) {
  auto job = allocation->pending_host_write;
  if (job && !job->done) { job->done=true; job->work(); }
}
void retire_observed_device_value(XdnaAllocation* allocation) {
  assert(allocation->virtual_mutex.try_lock());
  allocation->virtual_mutex.unlock();
}
void materialize_dependents(XdnaAllocation* allocation,const SavedValueFactory& snapshot={}) {
  auto work = std::move(allocation->dependents);
  if (work) work();
  auto saved=std::move(allocation->saved_dependents);
  if (saved) saved(snapshot);
}
void release_pending_host_write(XdnaAllocation* allocation) {allocation->pending_host_write.reset();}
auto virtual_value_peek(const at::Tensor& tensor) {return tensor.owner->allocation->virtual_value;}
bool ready_row_value(const XdnaVirtualValue& value) {
  return value.rows && value.rows->buffer && value.rows->npu && value.rows->npu->bo &&
      value.segments.empty() && value.operands.empty() && value.composite==XdnaVirtualValue::Composite::None;
}
''' + declaration + r'''
struct DeferredOutMeta {
  int alias_arg = -1;
  bool defined = false;
  std::vector<int64_t> sizes, strides;
  c10::ScalarType dtype = c10::BFloat16;
};
struct DeferredNode {
  bool done=false, optimizer=false;
  uint64_t seq = 0;
  std::optional<PreparedNodeResults> prepared_results;
  std::shared_ptr<RowWriteVersion> row_write_version;
  std::vector<DeferredOutMeta> out_meta;
  struct WeakView { std::weak_ptr<c10::StorageImpl> storage; };
  struct WeakWrite { std::vector<WeakView> views; };
  std::vector<WeakWrite> weak_writes;
  std::vector<c10::IValue> inputs;
};
namespace adam_engine {
''' + resolver + r'''
}
#include "prepared_node_outputs.inc"

void stage_channel_copy(DeferredNode& node,size_t graph_node,at::Tensor result,
                        const channel_writes::Value& value,std::shared_ptr<const RowWriteVersion> previous) {
  const bool first=value.assignments.size()==1;
  const size_t writer=first ? value.zero : value.assignments[value.assignments.size()-2].node;
  const auto& view=first ? value.view : value.assignments[value.assignments.size()-2].target;
  channel_writes::Initialization declaration{value,{{0,{}}},{{0,{}},{1,{}}},{writer,{view,{first?0u:1u,{}},std::nullopt}}};
  stage_channel_copy(node,graph_node,std::move(result),row_initialization::CopyWrite{std::move(declaration)},std::move(previous));
}

at::Tensor rows(int tag) {
  at::Tensor value; value.owner=std::make_shared<c10::StorageImpl>();
  value.owner->allocation=std::make_shared<XdnaAllocation>();
  auto frame=std::make_shared<Conv3x3wPacked>(); frame->tag=tag;
  auto r=std::make_shared<XdnaConvRows>(); r->buffer=frame; r->npu=frame.get();
  value.owner->allocation->virtual_value=std::make_shared<XdnaVirtualValue>();
  value.owner->allocation->virtual_value->rows=r;
  return value;
}
int tag(const at::Tensor& value) { return value.owner->allocation->virtual_value->rows->npu->tag; }
std::weak_ptr<void> frame(const at::Tensor& value) { return value.owner->allocation->virtual_value->rows->buffer; }
DeferredOutMeta alias(int argument) { DeferredOutMeta meta; meta.alias_arg=argument; return meta; }
DeferredOutMeta fresh(const at::Tensor& value) {
  return {-1,value.defined(),value.shape,value.stride,value.type};
}
DeferredNode alias_node(int argument) { DeferredNode node; node.out_meta={alias(argument)}; return node; }
template<class F> void rejects(F&& f) {
  bool rejected=false; try { f(); } catch (const std::runtime_error&) { rejected=true; } assert(rejected);
}
void event_and_ownership() {
  for (int argument=0; argument<4; ++argument) {
    auto node=alias_node(argument); auto target=rows(7), source=rows(42);
    auto* allocation=target.owner->allocation.get(); auto* storage=target.owner.get();
    const auto source_frame=frame(source);
    allocation->channel_stats=allocation->pool_index=allocation->stem_rows=allocation->phase_rows=std::make_shared<int>(7);
    std::vector<int> events;
    allocation->pending_host_write=std::make_shared<Job>(Job{[&] { events.push_back(1); allocation->virtual_value->rows->npu->tag=11; }});
    allocation->dependents=[&] { events.push_back(2); assert(tag(target)==11 && allocation->write_epoch==5); };
    stage_node_results(node,{source}); source={};
    assert(!source_frame.expired() && tag(target)==7 && allocation->write_epoch==5 && events.empty() && !node.done);
    torch::jit::Stack stack(size_t(argument)+1); stack[size_t(argument)]=target;
    publish_prepared_node_results(node,stack);
    assert(events==std::vector<int>({1,2}));
    assert(!node.prepared_results && !node.done && tag(target)==42 && allocation->write_epoch==6);
    assert(!allocation->pending_host_write);
    assert(!allocation->channel_stats && !allocation->pool_index && !allocation->stem_rows && !allocation->phase_rows);
    assert(stack.size()==1 && stack[0].toTensor().owner.get()==storage && target.owner->allocation.get()==allocation);
  }
  auto target=rows(7), source=rows(42); const auto source_frame=frame(source);
  auto node=std::make_shared<DeferredNode>(); node->out_meta={alias(1)};
  node->weak_writes={{{{target.owner}}}}; target.owner->writer=node;
  const std::weak_ptr<DeferredNode> weak_node=node;
  const std::weak_ptr<c10::StorageImpl> weak_target=target.owner;
  stage_node_results(*node,{source}); source={}; node.reset(); target={};
  assert(weak_node.expired() && weak_target.expired() && source_frame.expired());
}
void preflight_and_failures() {
  auto target=rows(7), other=rows(8), source=rows(42);
  int preserved=0; target.owner->allocation->dependents=[&] { ++preserved; };
  auto node=alias_node(0); node.out_meta.push_back(alias(1));
  stage_node_results(node,{source,source});
  other.owner->extent += 2;
  torch::jit::Stack stack{target,other};
  rejects([&] { publish_prepared_node_results(node,stack); });
  assert(!node.prepared_results && tag(target)==7 && tag(other)==8 && preserved==0);
  other.owner->extent -= 2;
  stage_node_results(node,{source,source}); stack={target,target};
  rejects([&] { publish_prepared_node_results(node,stack); });
  assert(preserved==0 && tag(target)==7);
  for (int failure=0; failure<4; ++failure) {
    auto n=alias_node(0); auto t=rows(7), s=rows(42); const auto weak=frame(s);
    auto allocation=t.owner->allocation; int dependents=0;
    allocation->dependents=[&] { ++dependents; };
    allocation->pending_host_write=std::make_shared<Job>(Job{[&,failure] {
      if (failure==0) throw std::runtime_error("pending write failed");
      if (failure==1) ++allocation->write_epoch;
      if (failure==2) allocation->identity=std::make_shared<allocation_version::Identity>();
      if (failure==3) t.owner->allocation=rows(99).owner->allocation;
    }});
    stage_node_results(n,{s}); s={}; torch::jit::Stack args{t};
    rejects([&] { publish_prepared_node_results(n,args); });
    assert(!n.prepared_results && dependents==0 && weak.expired());
    assert(tag(t)==(failure==3 ? 99 : 7));
  }
  auto n=alias_node(0); n.out_meta.push_back(alias(1)); target=rows(7); other=rows(8);
  other.owner->allocation->dependents=[&] { ++target.owner->allocation->write_epoch; };
  stage_node_results(n,{source,source}); stack={target,other};
  rejects([&] { publish_prepared_node_results(n,stack); });
  assert(tag(target)==7 && tag(other)==8 && !n.prepared_results);
}
void fresh_and_rejection() {
  auto target=rows(7), source=rows(42), fresh_value=rows(51);
  const std::weak_ptr<c10::StorageImpl> fresh_owner=fresh_value.owner;
  DeferredNode mixed; mixed.out_meta={fresh(fresh_value),alias(1)};
  std::vector<at::Tensor> values; values.push_back(std::move(fresh_value)); values.push_back(source);
  stage_node_results(mixed,std::move(values)); torch::jit::Stack stack(2); stack[1]=target;
  publish_prepared_node_results(mixed,stack);
  assert(tag(stack[0].toTensor())==51 && tag(stack[1].toTensor())==42 && fresh_owner.use_count()==1);
  auto n=alias_node(0); n.done=true; rejects([&] { stage_node_results(n,{source}); }); n.done=false;
  n.optimizer=true; rejects([&] { stage_node_results(n,{source}); }); n.optimizer=false;
  rejects([&] { stage_node_results(n,{}); });
  for (int failure=0; failure<6; ++failure) {
    auto bad=rows(42);
    if (failure==0) bad.owner->allocation->pending_value=true;
    if (failure==1) bad.owner->allocation->pending_host_write=std::make_shared<Job>();
    if (failure==2) bad.owner->allocation->virtual_value.reset();
    if (failure==3) bad.owner->allocation->virtual_value->segments.push_back(1);
    if (failure==4) bad.negative=true;
    if (failure==5) bad.conjugate=true;
    rejects([&] { stage_node_results(n,{bad}); }); assert(!n.prepared_results);
  }
  stage_node_results(n,{source});
  rejects([&] { stage_node_results(n,{source}); }); assert(n.prepared_results);
  n.prepared_results.reset();
  DeferredNode cycle; cycle.out_meta={fresh(target),alias(1)};
  cycle.weak_writes={{{{target.owner}}}};
  rejects([&] { stage_node_results(cycle,{target,source}); }); assert(!cycle.prepared_results);
  cycle.weak_writes.clear(); cycle.inputs.resize(2); cycle.inputs[1]=target;
  rejects([&] { stage_node_results(cycle,{target,source}); }); assert(!cycle.prepared_results);
  auto marker=rows(44); marker.owner->marker=true;
  DeferredNode unresolved; unresolved.out_meta={fresh(marker)};
  rejects([&] { stage_node_results(unresolved,{marker}); });
}
channel_writes::Value copy_recipe(const at::Tensor& parent,int first,int channels) {
  using namespace step_graph;
  auto full=prepared_output_view(parent); full.sid=20;
  Tensor source{10,{2,channels,2,3},{channels*6,6,3,1},0,"BFloat16",true,false};
  auto part=full; part.sizes[1]=channels; part.offset=first*6;
  auto tensor=[](Tensor view) { step_graph::Value v; v.kind=step_graph::Value::Tensor_; v.t=std::move(view); return v; };
  Graph graph(4); graph[0].out={source};
  graph[1].args={tensor(full)}; graph[1].writes={0}; graph[1].out_alias={0};
  graph[2].args={tensor(source),tensor(part)}; graph[2].out_alias={1}; graph[3].args={tensor(full)};
  const std::vector<channel_writes::Operation> semantics{channel_writes::Unknown{},channel_writes::Zero{{0,{}}},
      channel_writes::Copy{{0,{}},{1,{}}},channel_writes::Unknown{}};
  const auto flow=trace(graph);
  return std::get<channel_writes::Value>(channel_writes::describe(flow,semantics,3,*flow.read(3,0)));
}
void zero_based_copies() {
  for (int mask=0; mask<2; ++mask) {
    const int first=mask?3:0,channels=mask?1:3;
    auto parent=rows(7), mapped=rows(42); auto part=parent; part.shape[1]=channels; part.offset=first*6;
    const auto value=copy_recipe(parent,first,channels);
    DeferredNode zero; zero.seq=101;
    const auto version=declare_row_write_version(zero,1,{0,{}},value.view);
    assert(version==declare_row_write_version(zero,1,{0,{}},value.view));
    assert(zero.row_write_version==version && !version->completed);
    rejects([&] { declare_row_write_version(zero,1,{1,{}},value.view); });
    assert(zero.row_write_version==version && !version->completed);
    auto early=alias_node(1); early.seq=102;
    stage_channel_copy(early,2,mapped,value,version);
    torch::jit::Stack copy_args(2); copy_args[1]=part;
    rejects([&] { publish_prepared_node_results(early,copy_args); });
    assert(!early.prepared_results && !version->completed && tag(parent)==7);
    const auto targets=prepare_row_write_version(zero,{parent});
    assert(targets && !version->completed);
    parent.owner->allocation->virtual_value->rows->npu->tag=0;
    ++parent.owner->allocation->write_epoch; // the original zero event
    complete_row_write_version(zero,targets); zero.done=true;
    assert(version->completed && !zero.row_write_version);
    auto node=alias_node(1); node.seq=102;
    int readers=0;
    parent.owner->allocation->dependents=[&] { assert(tag(parent)==0); ++readers; };
    stage_channel_copy(node,2,mapped,value,version);
    copy_args.resize(2); copy_args[1]=part;
    publish_prepared_node_results(node,copy_args);
    assert(readers==1 && tag(parent)==42 && parent.owner->allocation->write_epoch==7);
    assert(copy_args.size()==1 && copy_args[0].toTensor().shape[1]==channels && copy_args[0].toTensor().offset==first*6);
    assert(copy_args[0].toTensor().owner==parent.owner && parent.owner->allocation->virtual_value->sizes[1]==4);
    assert(!allocation_matches(version->completed->allocation,*parent.owner->allocation));
  }
  auto parent=rows(7); const auto value=copy_recipe(parent,0,3);
  DeferredNode nested; nested.seq=101;
  const auto version=declare_row_write_version(nested,1,{1,{0}},value.view);
  torch::jit::Stack args(2); args[1]=c10::IValue(std::vector<c10::IValue>{parent});
  const auto targets=prepare_row_write_version(nested,args);
  ++parent.owner->allocation->write_epoch; complete_row_write_version(nested,targets);
  assert(version->completed);
  DeferredNode dropped; dropped.seq=103;
  const auto discarded=declare_row_write_version(dropped,4,{0,{}},value.view);
  discard_row_write_version(dropped);
  assert(!discarded->completed && !dropped.row_write_version);
}
void zero_based_rejection() {
  for (int failure=0; failure<7; ++failure) {
    auto parent=rows(7), mapped=rows(42); auto part=parent; part.shape[1]=3;
    const auto value=copy_recipe(parent,0,3);
    DeferredNode zero; zero.seq=101;
    const auto version=declare_row_write_version(zero,1,{0,{}},value.view);
    const auto targets=prepare_row_write_version(zero,{parent});
    parent.owner->allocation->virtual_value->rows->npu->tag=0;
    ++parent.owner->allocation->write_epoch;
    complete_row_write_version(zero,targets);
    auto node=alias_node(1); node.seq=102;
    stage_channel_copy(node,2,mapped,value,version);
    if (failure==0) ++parent.owner->allocation->write_epoch;
    if (failure==1) { parent.owner->allocation=rows(99).owner->allocation; parent.owner->allocation->write_epoch=6; }
    if (failure==2) parent.owner->extent += 2;
    if (failure==3) part.offset=1;
    if (failure==4) part.owner=rows(0).owner;
    if (failure==5) version->completed.reset();
    if (failure==6) part.negative=true;
    torch::jit::Stack args(2); args[1]=part;
    rejects([&] { publish_prepared_node_results(node,args); });
    assert(!node.prepared_results && tag(parent)==(failure==1?99:0));
  }
  auto parent=rows(7), mapped=rows(42); const auto value=copy_recipe(parent,0,3);
  DeferredNode zero; zero.seq=101;
  const auto version=declare_row_write_version(zero,1,{0,{}},value.view);
  auto node=alias_node(1); node.seq=102;
  auto bad=value; bad.assignments.push_back(bad.assignments[0]);
  rejects([&] { stage_channel_copy(node,2,mapped,bad,version); });
  bad=value; bad.assignments[0].first=1;
  rejects([&] { stage_channel_copy(node,2,mapped,bad,version); });
  rejects([&] { stage_channel_copy(node,3,mapped,value,version); });
  rejects([&] { stage_channel_copy(node,2,mapped,value,nullptr); });
  assert(!node.prepared_results);
  parent.owner->extent += 2;
  rejects([&] { prepare_row_write_version(zero,{parent}); });
  assert(!version->completed);
  parent.owner->extent -= 2;
  const auto targets=prepare_row_write_version(zero,{parent}); parent.offset=1;
  // Bindings retain the original view, so changing a different view does not
  // fabricate a changed producer. Changing the shared storage extent does.
  parent.owner->extent += 2;
  rejects([&] { complete_row_write_version(zero,targets); });
  assert(!version->completed);
  discard_row_write_version(zero);
  const auto orphan=[] {
    auto tensor=rows(0); DeferredNode writer; writer.seq=101;
    auto view=prepared_output_view(tensor); view.sid=20;
    auto result=declare_row_write_version(writer,1,{0,{}},view);
    const auto targets=prepare_row_write_version(writer,{tensor});
    complete_row_write_version(writer,targets);
    return result;
  }();
  assert(orphan->completed && !orphan->completed->storage.lock());
}
void ordered_copy_versions() {
  auto parent=rows(7), first_result=rows(42), replacement=rows(84);
  const auto first_value=copy_recipe(parent,0,3);
  DeferredNode zero;zero.seq=101;
  const auto zero_version=declare_row_write_version(zero,1,{0,{}},first_value.view);
  const auto zero_target=prepare_row_write_version(zero,{parent});
  parent.owner->allocation->write_epoch++;
  complete_row_write_version(zero,zero_target);zero.done=true;
  auto first=alias_node(1);first.seq=102;
  auto part=parent;part.shape[1]=3;
  const auto first_version=declare_row_write_version(first,2,{1,{}},first_value.view,
      RowWriteVersion::Rows{first_value.assignments[0].target});
  rejects([&] { declare_row_write_version(first,2,{1,{}},first_value.view); });
  torch::jit::Stack args(2);args[1]=part;
  const auto first_target=prepare_row_write_version(first,args);
  stage_channel_copy(first,2,first_result,first_value,zero_version);
  publish_prepared_node_results(first,args);
  complete_row_write_version(first,first_target);first.done=true;
  assert(first_version->completed && !first.row_write_version && tag(parent)==42);
  assert(allocation_matches(first_version->completed->allocation,*parent.owner->allocation));
  auto value=first_value;
  auto assignment=value.assignments[0];assignment.node=3;assignment.first=1;assignment.target.offset=6;
  assignment.source.view.sid=11;value.assignments.push_back(assignment);
  auto second=alias_node(1);second.seq=103;
  rejects([&] { stage_channel_copy(second,3,replacement,value,zero_version); });
  int preserved=0;
  parent.owner->allocation->dependents=[&] { assert(tag(parent)==42);++preserved; };
  stage_channel_copy(second,3,replacement,value,first_version);
  part.offset=6;args.resize(2);args[1]=part;
  publish_prepared_node_results(second,args);
  assert(preserved==1 && tag(parent)==84 && args.size()==1 && args[0].toTensor().offset==6);
  assert(!allocation_matches(first_version->completed->allocation,*parent.owner->allocation));
}
void nonzero_copy_version() {
  auto parent=rows(7),result=rows(42);auto part=parent;part.shape[1]=3;
  const auto value=copy_recipe(parent,0,3);
  row_initialization::CopyWrite declaration{value.view,value.assignments,{{0,{}},{1,{}}},
      {1,{value.view,{0,{}},std::nullopt}},1};
  assert(declaration.reads_previous_rows() && std::holds_alternative<row_initialization::WrittenRoot>(declaration.preserved().root));
  DeferredNode fill;fill.seq=101;
  const auto previous=declare_row_write_version(fill,1,{0,{}},value.view,RowWriteVersion::Rows{value.view});
  const auto targets=prepare_row_write_version(fill,{parent});
  ++parent.owner->allocation->write_epoch;complete_row_write_version(fill,targets);fill.done=true;
  auto copy=alias_node(1);copy.seq=102;
  int readers=0;parent.owner->allocation->dependents=[&]{assert(tag(parent)==7);++readers;};
  stage_channel_copy(copy,2,result,declaration,previous);
  torch::jit::Stack args(2);args[1]=part;publish_prepared_node_results(copy,args);
  assert(readers==1 && tag(parent)==42 && args[0].toTensor().owner==parent.owner);
  auto wrong=declaration;wrong.preserved().basis.node=0;
  auto invalid=alias_node(1);invalid.seq=102;
  rejects([&]{stage_channel_copy(invalid,2,result,wrong,previous);});
}
void whole_copy_scope() {
  auto parent=rows(7),result=rows(42);
  auto view=prepared_output_view(parent);view.sid=20;
  auto source=view;source.sid=21;
  const step_graph::Read target{view,{1,{}},std::nullopt};
  channel_writes::Assignment assignment{2,{source,{0,{}},std::nullopt},view,0,4};
  row_initialization::CopyWrite copy{target,assignment,{{0,{}},{1,{}}}};
  assert(copy.whole_target() && !copy.reads_previous_rows() && whole_copy_target_matches(copy,parent));
  for(int failure=0;failure<8;++failure) {
    auto invalid=rows(7);
    if(failure==0)invalid.owner->extent++;
    if(failure==1)invalid.owner->allocation->bytes=95;
    if(failure==2)invalid.offset=1;
    if(failure==3)invalid.shape[1]=3;
    if(failure==4)invalid.negative=true;
    if(failure==5)invalid.conjugate=true;
    if(failure==6)invalid.type=c10::Float;
    if(failure==7)invalid.xdna=false;
    assert(!whole_copy_target_matches(copy,invalid));
  }
  auto node=alias_node(1);
  int reads=0;parent.owner->allocation->dependents=[&]{assert(tag(parent)==7);++reads;};
  const auto owners=parent.owner.use_count();
  stage_node_results(node,{result});
  assert(!node.row_write_version && parent.owner.use_count()==owners && reads==0);
  assert(std::holds_alternative<PreparedNodeResults::Whole>(std::get<PreparedNodeResults::Rows>(node.prepared_results->values[0]).scope));
  torch::jit::Stack args(2);args[1]=parent;publish_prepared_node_results(node,args);
  assert(reads==1 && tag(parent)==42 && args[0].toTensor().owner==parent.owner);
}
void published_copy_versions() {
  for(size_t role:{size_t(0),size_t(1)}) {
    auto parent=rows(7),result=rows(42);auto part=parent;part.shape[1]=3;
    const auto value=copy_recipe(parent,0,3);
    row_initialization::CopyWrite declaration{value.view,value.assignments,{{0,{}},{1,{}}},
        row_initialization::CopyPredecessor{1,value.view,step_graph::Output{role}},row_initialization::OutputRoot{1,role}};
    const auto owners=parent.owner.use_count();
    PublishedWriteVersion previous{1,101,{role},value.view,
        {parent.storage().getWeakStorageImpl(),allocation_stamp(*parent.owner->allocation)}};
    assert(parent.owner.use_count()==owners);
    auto invalid=alias_node(1);invalid.seq=102;
    auto wrong=declaration;std::get<step_graph::Output>(wrong.preserved().basis.origin).index=1-role;
    rejects([&]{stage_channel_copy(invalid,2,result,wrong,previous);});
    auto copy=alias_node(1);copy.seq=102;
    int readers=0;parent.owner->allocation->dependents=[&]{assert(tag(parent)==7);++readers;};
    stage_channel_copy(copy,2,result,declaration,previous);
    assert(parent.owner.use_count()==owners && !copy.done);
    torch::jit::Stack args(2);args[1]=part;publish_prepared_node_results(copy,args);
    assert(readers==1 && tag(parent)==42 && args[0].toTensor().owner==parent.owner);
    auto stale=alias_node(1);stale.seq=102;
    stage_channel_copy(stale,2,result,declaration,previous);args.resize(2);args[1]=part;
    rejects([&]{publish_prepared_node_results(stale,args);});
  }
}
void boundary_copy_versions() {
  for(int failure=-1;failure<8;++failure) {
    auto parent=rows(7),result=rows(42);auto part=parent;part.shape[1]=3;
    auto value=copy_recipe(parent,0,3);auto assignment=value.assignments.back();
    assignment.node=0;assignment.source.producer.reset();
    row_initialization::CopyWrite declaration{{assignment.target,{1,{}},std::nullopt},value.view,
        assignment,{{0,{}},{1,{}}}};
    const auto owners=parent.owner.use_count();
    BoundaryWriteVersion previous{{0,1},value.view,
        {parent.storage().getWeakStorageImpl(),allocation_stamp(*parent.owner->allocation)}};
    assert(parent.owner.use_count()==owners);
    auto copy=alias_node(1);copy.seq=0;
    if(failure==0)previous.source.node=1;
    if(failure==1)previous.source.argument=0;
    if(failure==2)std::get<row_initialization::ReadyTarget>(declaration.target).read.producer=0;
    if(failure<3 && failure>=0) {
      rejects([&]{stage_channel_copy(copy,0,result,declaration,previous);});continue;
    }
    int readers=0;parent.owner->allocation->dependents=[&]{assert(tag(parent)==7);++readers;
      if(failure==6)++parent.owner->allocation->write_epoch;};
    stage_channel_copy(copy,0,result,declaration,previous);
    assert(parent.owner.use_count()==owners && !copy.row_write_version);
    if(failure==3)++parent.owner->allocation->write_epoch;
    if(failure==4)parent.owner->allocation->identity=std::make_shared<allocation_version::Identity>();
    if(failure==5)parent.owner->extent+=2;
    auto other=rows(8);
    if(failure==7) {
      auto& scope=std::get<PreparedNodeResults::WriteBased>(std::get<PreparedNodeResults::Rows>(copy.prepared_results->values[0]).scope);
      std::get<BoundaryWriteVersion>(scope.previous).completed.storage=other.storage().getWeakStorageImpl();
    }
    torch::jit::Stack args(2);args[1]=part;
    if(failure>=3) {rejects([&]{publish_prepared_node_results(copy,args);});assert(tag(parent)==7);}
    else {publish_prepared_node_results(copy,args);assert(readers==1 && tag(parent)==42 &&
        args[0].toTensor().owner==parent.owner && args[0].toTensor().shape==part.shape);}
  }
}
void preserved_device_input() {
  auto target=rows(7),source=rows(42),snapshot=rows(7);
  auto* allocation=target.owner->allocation.get();
  allocation->virtual_value.reset(); // A field is authoritative only in its deferred reader.
  int host_reads=0,preserved=0;
  allocation->pending_host_write=std::make_shared<Job>(Job{[&]{++host_reads;}});
  at::Tensor old;
  allocation->saved_dependents=[&](const SavedValueFactory& factory){
    assert(factory && allocation->write_epoch==5 && !allocation->virtual_value);
    old=std::get<at::Tensor>(factory(target));++preserved;
    assert(old.owner!=target.owner && tag(old)==7);
  };
  auto node=alias_node(0);stage_node_results(node,{source});
  std::get<PreparedNodeResults::Rows>(node.prepared_results->values[0]).preserved=
      PreparedNodeResults::PreservedRows{allocation_stamp(*allocation),snapshot};
  torch::jit::Stack args{target};publish_prepared_node_results(node,args);
  assert(host_reads==0 && preserved==1 && !allocation->pending_host_write && allocation->write_epoch==6);
  assert(tag(target)==42 && tag(old)==7);
  target.owner->allocation->virtual_value->rows->npu->tag=99;
  assert(tag(old)==7); // The saved input remains independent after another write.
  for(int failure=0;failure<9;++failure){
    auto t=rows(7),s=rows(42),saved=rows(7);auto* a=t.owner->allocation.get();
    auto n=alias_node(0);stage_node_results(n,{s});auto stamp=allocation_stamp(*a);
    if(failure==0)++a->write_epoch;
    if(failure==1)saved=t;
    if(failure==2)saved.shape={1,8,2,3};
    if(failure==3)saved.negative=true;
    if(failure==4)saved.offset=1;
    if(failure==5)saved.owner->allocation->virtual_value->segments.push_back(1);
    if(failure==6)saved.owner->allocation->pending_host_write=std::make_shared<Job>();
    if(failure==7)saved.owner->allocation->pending_value=true;
    if(failure==8)saved.owner->allocation->virtual_value.reset();
    std::get<PreparedNodeResults::Rows>(n.prepared_results->values[0]).preserved=
        PreparedNodeResults::PreservedRows{stamp,saved};
    int reads=0;a->pending_host_write=std::make_shared<Job>(Job{[&]{++reads;}});
    torch::jit::Stack stack{t};rejects([&]{publish_prepared_node_results(n,stack);});
    assert(reads==0 && tag(t)==7);
  }
}
void geometry() {
  auto value=prepared_output_view(rows(1));
  assert(prepared_results::whole_alias(value,value,96,4096));
  assert(!prepared_results::whole_alias(value,value,98,4096));
  assert(!prepared_results::whole_alias(value,value,94,4096));
  assert(!prepared_results::whole_alias(value,value,96,95));
  auto invalid=value; invalid.offset=1;
  assert(!prepared_results::whole_alias(value,invalid,96,4096));
  invalid=value; invalid.strides[3]=2;
  assert(!prepared_results::whole_alias(value,invalid,96,4096));
  invalid=value; invalid.dtype="Float";
  assert(!prepared_results::whole_alias(value,invalid,96,4096));
  invalid=value; invalid.sizes[0]=0;
  assert(!prepared_results::whole_alias(invalid,invalid,0,4096));
  invalid=value; invalid.sizes={std::numeric_limits<int64_t>::max(),4,2,3};
  assert(!prepared_results::whole_alias(invalid,invalid,96,4096));
}
void whole_reshape_event() {
  for (int failure=0; failure<6; ++failure) {
    auto parent=rows(7), result=rows(42);
    for (auto* tensor : {&parent,&result}) {
      tensor->shape={2,4,1,1}; tensor->stride={4,1,1,1}; tensor->owner->extent=16;
      auto& value=*tensor->owner->allocation->virtual_value;
      value.sizes=tensor->shape; value.strides=tensor->stride;
    }
    auto node=alias_node(0);
    stage_node_results(node,{result});
    auto& staged=std::get<PreparedNodeResults::Rows>(node.prepared_results->values[0]);
    step_graph::Tensor actual{0,{2,4},{4,1},0,"BFloat16",true,false};
    staged.scope=PreparedNodeResults::Whole{actual,allocation_stamp(*parent.owner->allocation).identity};
    auto target=parent; target.shape={2,4}; target.stride={4,1};
    int barriers=0;
    parent.owner->allocation->dependents=[&] {
      ++barriers;
      if (failure==3) ++parent.owner->allocation->write_epoch;
      if (failure==4) parent.owner->allocation->identity=std::make_shared<allocation_version::Identity>();
    };
    if (failure==1) { target.shape={4,2}; target.stride={2,1}; }
    if (failure==2) parent.owner->extent=18;
    if (failure==5) parent.owner->allocation->identity=std::make_shared<allocation_version::Identity>();
    torch::jit::Stack args{target};
    if (failure) { rejects([&]{publish_prepared_node_results(node,args);}); assert(tag(parent)==7); }
    else { publish_prepared_node_results(node,args); assert(barriers==1 && tag(parent)==42); }
  }
}
int main() { geometry(); whole_reshape_event(); preserved_device_input(); event_and_ownership(); preflight_and_failures(); fresh_and_rejection(); zero_based_copies(); zero_based_rejection(); ordered_copy_versions(); nonzero_copy_version(); whole_copy_scope(); published_copy_versions(); boundary_copy_versions();
  std::cout << "Actual staged-result shell: event order, all-target preflight, versions, ownership and failures pass\n";
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'prepared.cc', Path(folder) / 'prepared'
            cpp.write_text(source)
            build = subprocess.run([compiler, '-std=c++17', '-O0', '-g0', '-fsanitize=address,undefined',
                '-fno-omit-frame-pointer', '-no-pie', '-I'+str(native), str(cpp), '-o', str(binary)],
                capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            print(run.stdout, end='')


if __name__ == '__main__':
    unittest.main()
