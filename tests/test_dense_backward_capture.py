"""Host regression for the lazy capture check that rejected paired dense dW/dbias."""
from pathlib import Path
import subprocess


def test_lazy_return_admission(tmp_path):
    root = Path(__file__).resolve().parents[1]
    native = (root / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
    start = native.index('  for (const auto& ret : schema.returns()) {')
    stop = native.index('  for (const auto& arg : args)', start)
    loop = native[start:stop]
    # Exercise the production classification loop with the tiny subset of
    # the c10 schema API that it uses, without linking or building the backend.
    source = tmp_path / 'returns.cc'
    source.write_text(r'''
#include <cassert>
#include <vector>
namespace c10 {
enum class TypeKind { TensorType, OptionalType, IntType };
struct Type {
  TypeKind k;
  const Type* element = nullptr;
  TypeKind kind() const { return k; }
  const Type* getElementType() const { return element; }
  template<class T> const Type* cast() const { return k == TypeKind::OptionalType ? this : nullptr; }
};
using OptionalType = Type;
}
struct Alias {
  bool isWrite() const { return true; }
  int beforeSets() const { return 0; }
};
struct Slot {
  const c10::Type* t;
  const Alias* alias = nullptr;
  const c10::Type* type() const { return t; }
  const Alias* alias_info() const { return alias; }
};
struct Schema {
  std::vector<Slot> slots;
  const auto& returns() const { return slots; }
};
struct Info { bool fresh_returns = false, rejected = false; std::vector<int> ret_alias; };
Info classify(Schema schema, std::vector<Slot> args = {}) {
  Info result;
  auto* info = &result;
  const bool copy_from = false;
  auto refuse = [&](const char*) { result.rejected = true; };
''' + loop + r'''
  return result;
}
int main() {
  using c10::Type; using c10::TypeKind;
  const Type tensor{TypeKind::TensorType}, integer{TypeKind::IntType};
  const Type maybe_tensor{TypeKind::OptionalType, &tensor}, maybe_integer{TypeKind::OptionalType, &integer};
  const auto dense = classify({{{&maybe_tensor}, {&maybe_tensor}}});
  assert(!dense.rejected && dense.fresh_returns && dense.ret_alias == std::vector<int>({-1, -1}));
  assert(classify({{{&maybe_integer}}}).rejected);
  const Alias alias;
  assert(classify({{{&maybe_tensor, &alias}}}, {{&tensor, &alias}}).rejected);
  const auto inplace = classify({{{&tensor, &alias}}}, {{&tensor, &alias}});
  assert(!inplace.rejected && inplace.ret_alias == std::vector<int>({0}));
}
''')
    exe = tmp_path / 'returns'
    subprocess.run(['g++', '-std=c++17', str(source), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_mixed_dense_weight_flat_bias_gradient_declarations(tmp_path):
    root = Path(__file__).resolve().parents[1]
    planner = (root / 'xdna_train/_native/step_planner.inc').read_text()
    start = planner.index('        if (at(1).kind != Value::Tensor_) continue;',
                          planner.index('std::vector<optimizer_execution::DenseRequest> dense;',
                                        planner.index('const bool plain = optimizer_plain(n)')))
    stop = planner.index('        const auto* parameter=dataflow.read', start)
    # Compile the actual declaration before the routing fork. Also guard
    # against a second declaration in either route (the ABI is one per arg).
    end = planner.index('      const auto stepped', stop)
    assert 'gradients.' not in planner[stop:end]
    cpp = tmp_path / 'mixed.cc'
    cpp.write_text(r'''
#include "optimizer_execution.h"
#include <cassert>
using namespace step_graph;
int main() {
  Graph g(12);
  const auto tensor=[](int64_t sid,bool weight) {
    Tensor t;
    t.sid=sid; t.dtype="BFloat16";
    t.sizes=weight?std::vector<int64_t>{192,25088}:std::vector<int64_t>{192};
    t.strides=weight?std::vector<int64_t>{25088,1}:std::vector<int64_t>{1};
    Value v; v.kind=Value::Tensor_; v.t=t; return v;
  };
  for (int i : {5,11}) {
    const auto gw=tensor(i==5?10:24,true), gb=tensor(i==5?11:25,false);
    auto& bw=g[i-1]; bw.seq=i; bw.op="xdna::_dense_linear_backward."; bw.out={gw.t,gb.t};
    auto& opt=g[i]; opt.seq=i+1; opt.op="aten::_fused_adam_.";
    for (const auto& list : {std::vector<Value>{tensor(6,true),tensor(7,false)}, {gw,gb},
                             {tensor(12,true),tensor(13,false)}, {tensor(14,true),tensor(15,false)}}) {
      Value v; v.kind=Value::List; v.list=list; opt.args.push_back(v);
    }
    opt.writes={0,2,3};
  }
  const auto dataflow=trace(g);
  struct Cat {
    struct Entry { std::string deferred_batch; std::optional<size_t> deferred_output; };
    const Entry* find(const std::string& s) const { assert(s=="xdna::_dense_linear_backward."); return nullptr; }
  } cat;
  for (int i : {5,11}) {
    std::vector<optimizer_execution::Gradient> gradients;
    for (size_t k=0;k<2;++k) {
      auto at=[&](size_t arg)->const Value& { return g[i].args[arg].list[k]; };
''' + planner[start:stop] + r'''
      assert(std::get<optimizer_execution::ValueGradient>(source).producer==size_t(i-1));
      if (k==0) continue;  // Dense owns the weight; the bias uses flat Adam.
    }
    assert(gradients.size()==2);
    for (size_t k=0;k<2;++k) {
      const auto* read=optimizer_execution::gradient_request(gradients,k);
      assert(read && read->parameter==k && read->argument.index==1 && read->argument.elements==std::vector<size_t>{k});
      const auto& bound=*dataflow.read(i,read->argument.index,read->argument.elements);
      assert(bound.view.sid==(i==5?10:24)+int64_t(k) && dataflow.output(bound)==k);
      assert(g.at(*bound.producer).seq==i);
    }
  }
}
''')
    exe = tmp_path / 'mixed'
    subprocess.run(['g++', '-std=c++17', '-I', str(root / 'xdna_train/_native'),
                    str(cpp), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, cwd=tmp_path)


def test_dense_executors_bind_static_contract(tmp_path):
    root = Path(__file__).resolve().parents[1]
    native = (root / 'xdna_train/_native/dense_linear_execution.inc').read_text()
    import re

    executors = ('Exec', 'BackwardExec', 'AddExec')
    args = []
    for name in executors:
        start = native.index('struct ' + name + ' final')
        match = re.search(r':\s*ExecBase\(ordering,\s*1,\s*([\w:]+),\s*std::move\(flow\)\)', native[start:])
        assert match, name
        args.append(match[1])
    # The base has an identically named reference member. A deleted
    # constructor argument type is unnecessary: prefill the storage with
    # zero so the real initializer arguments exercise that invalid reference.
    src = tmp_path / 'contracts.cc'
    src.write_text('''
#include <cassert>
#include <new>
struct Contract { bool (*enabled)(); };
struct ExecBase {
  const Contract& contract;
  explicit ExecBase(const Contract& c) : contract(c) {}
};
namespace dense_linear_exec {
const Contract contract{[]{ return true; }};
''' + '\n'.join(f'struct {n} : ExecBase {{ {n}() : ExecBase({arg}) {{}} }};'
                for n, arg in zip(executors, args)) + '''
}
template<class T> void unselected() {
  alignas(T) unsigned char storage[sizeof(T)]{};
  const auto* exec = new (storage) T;
  assert(&exec->contract == &dense_linear_exec::contract);
  assert(exec->contract.enabled());
}
int main() {
''' + '\n'.join(f'  unselected<dense_linear_exec::{n}>();' for n in executors) + '\n}\n')
    exe = tmp_path / 'contracts'
    subprocess.run(['g++', '-std=c++17', '-Werror=uninitialized', str(src), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, cwd=tmp_path)
