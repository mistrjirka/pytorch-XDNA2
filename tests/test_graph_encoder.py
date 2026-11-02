"""The native argument encoder retains exact views and schema write paths."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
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
        source = r'''
#include "step_graph.h"
#include <cassert>
#include <memory>
#include <unordered_set>
namespace c10 {
struct StorageImpl {};
using IntArrayRef=std::vector<int64_t>;
}
namespace at {
enum class ScalarType {BF16,Float};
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
};
}
namespace c10 {
const char* toString(at::ScalarType type){return type==at::ScalarType::BF16?"BFloat16":"Float";}
struct IValue {
  enum Tag {None,Tensor,Ints,Bools,Tensors,List,Bool,Int,Double,Scalar_} tag=None;
  at::Tensor tensor;std::vector<int64_t> ints;std::vector<bool> bools;
  std::vector<at::Tensor> tensors;std::vector<IValue> list;double number=0;bool boolean=false;
  IValue()=default;IValue(at::Tensor t):tag(Tensor),tensor(std::move(t)){}
  bool isTensor() const{return tag==Tensor;}const auto& toTensor() const{return tensor;}
  bool isIntList() const{return tag==Ints;}const auto& toIntVector() const{return ints;}
  bool isBoolList() const{return tag==Bools;}const auto& toBoolList() const{return bools;}
  bool isTensorList() const{return tag==Tensors;}const auto& toTensorList() const{return tensors;}
  bool isList() const{return tag==List;}const auto& toListRef() const{return list;}
  bool isBool() const{return tag==Bool;}bool toBool() const{return boolean;}
  bool isInt() const{return tag==Int;}int64_t toInt() const{return int64_t(number);}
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
using namespace step_graph;
''' + encoder + r'''
int main(){
  auto owner=std::make_shared<c10::StorageImpl>(),other=std::make_shared<c10::StorageImpl>();
  at::Tensor a{owner},b{owner};b.shape={1,3};b.steps={9,2};b.offset=4;b.dtype=at::ScalarType::Float;b.xdna=false;
  const auto count=owner.use_count();GraphEncoder encoder;
  const auto av=encoder.value(c10::IValue(a)),bv=encoder.value(c10::IValue(b));
  assert(owner.use_count()==count && av.t.sid==0 && bv.t.sid==0);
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
  for(auto tag:{c10::IValue::Ints,c10::IValue::Bools,c10::IValue::Bool,c10::IValue::Int,c10::IValue::Double,c10::IValue::Scalar_}){
    c10::IValue value;value.tag=tag;value.ints={-1,2};value.bools={true,false};value.boolean=true;value.number=-3.5;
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
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
