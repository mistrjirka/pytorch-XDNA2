"""The native argument encoder retains exact views and schema write paths."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sysconfig
from sys import prefix
import unittest


class GraphEncoderTest(unittest.TestCase):
    def test_actual_encoder_uses_graph_local_ids_full_views_and_schema_writes(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/step_planner.inc").read_text()
        start = native.index("struct GraphEncoder {")
        encoder = native[start:native.index("// The planner's graph of a flush", start)]
        key_start = native.index('std::string structure_key(')
        key = native[key_start:native.index('}  // namespace step_plan',key_start)]
        py_start = native.index('Graph graph_of(const pybind11::list& nodes)')
        python_adapter=native[py_start:native.index('Plan plan_captured_step',py_start)]
        device = (root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        first = device.index('std::atomic<uint64_t> g_step_plan_cache_hits')
        cache = device[first:device.index('StepPlanCache& step_plan_cache()',first)]
        first = device.index('void capture_value(')
        last = device.index('\n}',first)+2
        serialize = device[first:last]
        first = device.index('struct ReplayArena {')
        arena = device[first:device.index('thread_local ReplayArena*',first)]
        source = r'''
#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include "row_initialization.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <functional>
#include <atomic>
#include <mutex>
#include <cassert>
#include <memory>
#include <unordered_set>
namespace c10 {
struct StorageImpl {};
using IntArrayRef=std::vector<int64_t>;
}
namespace at {
enum class ScalarType {BF16,Float,Long};
constexpr ScalarType kBFloat16=ScalarType::BF16,kLong=ScalarType::Long;
struct Tensor {
  std::shared_ptr<c10::StorageImpl> owner;
  std::vector<int64_t> shape{2,3},steps{3,1};int64_t offset=0;
  ScalarType dtype=ScalarType::BF16;bool xdna=true;
  bool defined() const{return bool(owner);}
  struct Storage {
    c10::StorageImpl* ptr;
    auto unsafeGetStorageImpl() const{return ptr;}
  };
  Storage storage() const{return {owner.get()};}
  const auto& sizes() const{return shape;}
  const auto& strides() const{return steps;}
  int64_t storage_offset() const{return offset;}
  ScalarType scalar_type() const{return dtype;}
  bool is_neg() const{return false;}
  bool is_conj() const{return false;}
};
}
namespace max_pool_stripe_exec { std::vector<int64_t> index_signature(const c10::StorageImpl*){return {};} }
at::Tensor threshold_relu_mask_source(const c10::StorageImpl*,c10::IntArrayRef,c10::IntArrayRef,int64_t){return {};}
namespace c10 {
const char* toString(at::ScalarType type){return type==at::ScalarType::BF16?"BFloat16":type==at::ScalarType::Long?"Long":"Float";}
struct IValue {
  enum Tag {None,Tensor,Ints,Bools,Tensors,List,Bool,Int,Double,Scalar_} tag=None;
  at::Tensor tensor;std::vector<int64_t> ints;std::vector<bool> bools;
  std::vector<at::Tensor> tensors;std::vector<IValue> list;double number=0;bool boolean=false;int64_t integer=0;
  IValue()=default;IValue(at::Tensor t):tag(Tensor),tensor(std::move(t)){}
  bool isNone() const{return tag==None;}
  const char* tagKind() const{return "stub";}
  bool isTensor() const{return tag==Tensor;}const auto& toTensor() const{return tensor;}
  bool isIntList() const{return tag==Ints;}const auto& toIntVector() const{return ints;}
  bool isBoolList() const{return tag==Bools;}const auto& toBoolList() const{return bools;}
  bool isTensorList() const{return tag==Tensors;}const auto& toTensorList() const{return tensors;}
  bool isList() const{return tag==List;}const auto& toListRef() const{return list;}
  bool isBool() const{return tag==Bool;}bool toBool() const{return boolean;}
  bool isInt() const{return tag==Int;}int64_t toInt() const{return integer;}
  bool isDouble() const{return tag==Double;}double toDouble() const{return number;}
  bool isScalar() const{return tag==Scalar_;}
  struct Scalar {double value;double toDouble() const{return value;}};
  Scalar toScalar() const{return {number};}
};
struct Alias {bool write=false;bool isWrite() const{return write;}};
struct Argument {
  std::optional<Alias> alias;
  const Alias* alias_info() const{return alias?&*alias:nullptr;}
};
struct Schema {
  std::string op="aten::example",overload="test";
  std::vector<Argument> args;
  const auto& name() const{return op;}const auto& overload_name() const{return overload;}
  const auto& arguments() const{return args;}
};
struct OperatorHandle {Schema s;const Schema& schema() const{return s;}};
}
std::unordered_set<c10::StorageImpl*> pending;
const void* marker_of(c10::StorageImpl* storage){return pending.count(storage)?storage:nullptr;}
bool is_xdna(const at::Tensor& tensor){return tensor.xdna;}
namespace adam_engine {std::optional<step_graph::FieldRoot>field_root_metadata(const c10::StorageImpl*){return {};}}
std::unordered_map<const c10::StorageImpl*,std::vector<int64_t>>row_roots;
auto ready_row_root_shape(const c10::StorageImpl*storage){return row_roots[storage];}
using namespace step_graph;
''' + encoder + '\nnamespace step_plan {\n' + key + '\n}\n' + python_adapter + r'''
using step_plan::structure_key;
struct LazyCapture{};
void capture_tensor(std::string&,LazyCapture&,const at::Tensor&) { assert(false); }
void capture_ints(std::string&,const std::vector<int64_t>&) { assert(false); }
''' + serialize + r'''
namespace step_plan {
using step_graph::Graph;
struct Plan { int64_t ignore; };
Plan plan_step(const Graph& g,const row_initialization::ReadyParents&,std::shared_ptr<const step_graph::Dataflow>) {
  return {*g.at(0).args.at(0).scalar_int};
}
}
namespace chain_exec { struct StepSelection {}; }
namespace instruction_cache {
struct Record {};
}
struct Conv3x3wPacked {size_t bytes;bool host_dirty=true;};
struct StepValueMetadata {};
''' + arena + cache + r'''
int main(){
  namespace py=pybind11;
  py::scoped_interpreter runtime;
  auto decode=[](py::object value){
    py::dict n;
    n["op"]="aten::nll_loss_forward.";n["seq"]=1;
    n["args"]=py::make_tuple(value).cast<py::list>();
    n["w"]=py::list();n["out"]=py::list();
    py::list ns;ns.append(n);
    return graph_of(ns);
  };
  StepPlanCache replay;
  LazyCapture writer;
  auto json_loads=py::module_::import("json").attr("loads");
  for(int64_t n:{INT64_MIN,INT64_MIN+1,int64_t(1)<<53,(int64_t(1)<<53)+1}) {
    c10::IValue v;v.tag=c10::IValue::Int;v.integer=n;
    std::string serialized;capture_value(serialized,writer,v);
    auto captured=decode(json_loads(serialized));
    GraphEncoder native;
    Graph live=captured;
    live[0].args[0]=native.value(v);
    assert(captured[0].args[0].scalar_int==n && live[0].args[0].scalar_int==n);
    assert(structure_key(captured)==structure_key(live));
    const auto misses=g_step_plan_cache_misses.load(),hits=g_step_plan_cache_hits.load();
    auto first=replay.get(captured).plan;
    assert(first->ignore==n && g_step_plan_cache_misses==misses+1);
    assert(replay.get(live).plan==first && g_step_plan_cache_hits==hits+1);
    assert(replay.get(captured).plan==first && g_step_plan_cache_hits==hits+2);
    replay.invalidate();
    assert(replay.get(live).plan->ignore==n && g_step_plan_cache_misses==misses+2);
    assert(replay.get(captured).plan==replay.get(live).plan);
  }
  assert(structure_key(decode(py::bool_(true)))!=structure_key(decode(py::int_(1))));
  c10::IValue f;f.tag=c10::IValue::Double;f.number=1.;
  std::string serialized_float;capture_value(serialized_float,writer,f);
  assert(structure_key(decode(json_loads(serialized_float)))!=structure_key(decode(py::int_(1))));
  auto owner=std::make_shared<c10::StorageImpl>(),other=std::make_shared<c10::StorageImpl>();
  at::Tensor a{owner},b{owner};b.shape={1,3};b.steps={9,2};b.offset=4;b.dtype=at::ScalarType::Float;b.xdna=false;
  const auto count=owner.use_count();GraphEncoder encoder;
  const auto av=encoder.value(c10::IValue(a)),bv=encoder.value(c10::IValue(b));
  assert(owner.use_count()==count && av.t.sid==0 && bv.t.sid==0);
  assert(av.t.row_root_shape.empty());row_roots[owner.get()]={2,64,4,33};
  const auto row_value=encoder.value(c10::IValue(a));
  assert(row_value.t.row_root_shape==row_roots[owner.get()] && owner.use_count()==count);
  assert(av.t.sizes==a.shape && bv.t.sizes==b.shape && bv.t.strides==b.steps && bv.t.offset==4);
  assert(av.t.dtype=="BFloat16" && bv.t.dtype=="Float" && av.t.xdna && !bv.t.xdna);
  pending.insert(owner.get());assert(encoder.value(c10::IValue(a)).t.pending && !av.t.pending);
  assert(encoder.value(c10::IValue(at::Tensor{})).kind==Value::None);
  assert(encoder.id(other.get(),false)==1 && encoder.id(owner.get(),true)==2);
  assert(encoder.value(c10::IValue(a)).t.sid==2 && encoder.id(other.get(),false)==1);
  GraphEncoder independent;assert(independent.value(c10::IValue(a)).t.sid==0);
  c10::IValue tensors;tensors.tag=c10::IValue::Tensors;tensors.tensors={a,b};
  c10::IValue nested;nested.tag=c10::IValue::List;nested.list={c10::IValue(a),tensors,c10::IValue{}};
  auto encoded=encoder.value(nested);
  assert(encoded.kind==Value::List && encoded.list.size()==3 && encoded.list[1].list.size()==2);
  assert(encoded.list[1].list[1].t.offset==4 && encoded.list[2].kind==Value::None);
  c10::OperatorHandle op;op.s.args.resize(3);
  op.s.args[0].alias=c10::Alias{true};op.s.args[1].alias=c10::Alias{false};op.s.args[2].alias=c10::Alias{true};
  auto node=encoder.node(op);node.args={encoded,encoder.value(c10::IValue(a)),bv};
  assert(node.op=="aten::example.test" && (node.writes==std::vector<int>{0,2}));
  auto flow=trace({node});auto writes=flow.written_arguments(0);
  assert(writes.size()==4 && writes[0].index==0 && writes[0].elements==std::vector<size_t>{0});
  assert(writes[1].elements==std::vector<size_t>({1,0}) && writes[2].elements==std::vector<size_t>({1,1}));
  assert(writes[3].index==2 && writes[3].elements.empty());
  assert(flow.read(0,0,{1,1})->view.offset==4 && !flow.read(0,0,{1,1})->producer);
  c10::OperatorHandle bn;bn.s.op="aten::native_batch_norm";bn.s.overload="";bn.s.args.resize(8);
  auto bnnode=encoder.node(bn);
  bnnode.args.resize(8);bnnode.args[3]=encoder.value(c10::IValue(a));bnnode.args[4]=encoder.value(c10::IValue(at::Tensor{other}));
  assert((bnnode.writes==std::vector<int>{3,4}));
  auto bnflow=trace({bnnode,bnnode});
  assert(bnflow.read(0,3) && bnflow.read(0,4));
  assert(bnflow.read(1,3)->producer==0 && bnflow.read(1,4)->producer==0);
  auto bnwrites=bnflow.written_arguments(0);
  assert(bnwrites.size()==2 && bnwrites[0].index==3 && bnwrites[1].index==4);
  for(auto tag:{c10::IValue::Ints,c10::IValue::Bools,c10::IValue::Bool,c10::IValue::Int,c10::IValue::Double,c10::IValue::Scalar_}){
    c10::IValue value;value.tag=tag;value.ints={-1,2};value.bools={true,false};value.boolean=true;value.number=-3.5;value.integer=-3;
    auto result=encoder.value(value);
    if(tag==c10::IValue::Ints)assert(result.kind==Value::Ints && result.ints==value.ints);
    else if(tag==c10::IValue::Bools)assert(result.kind==Value::Bools && result.bools==value.bools);
    else if(tag==c10::IValue::Bool)assert(result.kind==Value::Bool && result.b);
    else assert(result.kind==Value::Scalar && result.num==(tag==c10::IValue::Int?-3:-3.5));
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "graph_encoder.cpp", Path(folder) / "graph_encoder"
            cpp.write_text(source)
            inc = Path(prefix)/'lib'/f'python{sysconfig.get_python_version()}'/'site-packages'/'torch'/'include'
            lib = sysconfig.get_config_var('LIBDIR')
            if not (inc/'pybind11'/'embed.h').is_file():
                self.skipTest('pybind11 headers unavailable')
            built = subprocess.run([compiler, "-std=c++17", "-O1", "-I", str(root / "xdna_train/_native"),
                                    '-I',str(inc),'-I',sysconfig.get_path('include'),str(cpp), '-L',lib,
                                    f'-lpython{sysconfig.get_python_version()}', f'-Wl,-rpath,{lib}', '-o', str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
