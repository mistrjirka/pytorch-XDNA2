"""Host contracts for the original Float L1 and BCE event admission."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FloatLossEvents(unittest.TestCase):
    def test_original_event_admission(self):
        planner = (ROOT / 'xdna_train/_native/step_planner.inc').read_text()
        start = planner.index('    // Original Float loss events')
        branch = planner[start:planner.index('    if(check=="float_log_softmax"', start)]
        code = r'''
#include "float_loss_plan.h"
#include "float_device_layout.h"
#include <cassert>
#include <cstring>
#include <cmath>
#include <map>
#include <string>
using namespace step_graph;
const Tensor* T(const Node& n,size_t i) { return i<n.args.size() && n.args[i].kind==Value::Tensor_?&n.args[i].t:nullptr; }
double num(const Value& v) { return v.num; }
Value tensor(int sid,std::vector<int64_t> shape,std::vector<int64_t> stride,std::string dtype="Float",bool xdna=true) {
 Value v;v.kind=Value::Tensor_;v.t.sid=sid;v.t.dtype=dtype;v.t.sizes=shape;v.t.strides=stride;v.t.xdna=xdna;return v;
}
Value scalar(double x){Value v;v.kind=Value::Scalar;v.num=x;return v;}
int admit(Node n) {
 Graph g{n};auto dataflow=trace(g);
 struct {std::map<size_t,float_loss_plan::Operation> float_losses;std::vector<std::string> placement{1};} p;
 for(int i=0;i<1;++i){const auto& n=g[size_t(i)];
''' + branch + r'''
 }
 return p.float_losses.empty()?-1:int(p.float_losses.begin()->second.mode);
}
int main(){
 auto image=tensor(1,{2,3,4,4},{48,16,4,1});auto other=image;other.t.sid=2;auto out=image;out.t.sid=3;
 Node n;n.op="aten::sub.out";n.args={image,other,scalar(1),out};n.writes={3};n.out={std::nullopt};n.out_alias={3};
 assert(admit(n)==int(float_loss_plan::Mode::Sub));
 n.args[2]=scalar(2);assert(admit(n)==-1);n.args[2]=scalar(1);
 n.op="aten::mul.out";n.args={image,other,out};n.writes={2};n.out_alias={2};assert(admit(n)==int(float_loss_plan::Mode::Mul));
 n.op="aten::abs.out";n.args={image,out};n.writes={1};n.out_alias={1};assert(admit(n)==int(float_loss_plan::Mode::Abs));
 n.op="aten::sgn.out";assert(admit(n)==int(float_loss_plan::Mode::Sign));
 n.op="aten::sigmoid.out";assert(admit(n)==int(float_loss_plan::Mode::Sigmoid));
 n.op="aten::fill_.Scalar";n.args={out,scalar(1)};n.writes={0};n.out_alias={0};assert(admit(n)==int(float_loss_plan::Mode::Fill));
 n.op="aten::mean.";n.args={image,Value{}};n.writes={};auto result=tensor(4,{},{});n.out={result.t};n.out_alias={-1};assert(admit(n)==int(float_loss_plan::Mode::Mean));
 n.op="aten::log_sigmoid_forward.";n.args={image};n.out={image.t,other.t};n.out_alias={-1,-1};
 const auto retained=admit(n);assert(retained==int(float_loss_plan::Mode::LogSigmoid));
 n.out[1]=std::nullopt;assert(admit(n)==retained);
 n.out_alias[1]=0;assert(admit(n)==-1);n.out_alias[1]=-1;
 n.out[1]=other.t;n.out[1]->dtype="BFloat16";assert(admit(n)==-1);
 n.out[1]=other.t;n.out[1]->sizes={2,3,4,3};assert(admit(n)==-1);
 auto expanded=tensor(5,{2,3,4,4},{0,0,0,0});auto divisor=tensor(6,{}, {},"Long",false);
 n.op="aten::div.out";n.args={expanded,divisor,out};n.writes={2};n.out={std::nullopt};n.out_alias={2};assert(admit(n)==int(float_loss_plan::Mode::DivCount));
 n.args[1].t.xdna=true;assert(admit(n)==-1);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'events.cc'
            binary = Path(tmp) / 'events'
            source.write_text(code)
            subprocess.run(['g++', '-std=c++20', '-Wno-deprecated-declarations', '-I',
                            str(ROOT / 'xdna_train/_native'), str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_log_sigmoid_output_metadata(self):
        execution = (ROOT / 'xdna_train/_native/float_loss_execution.inc').read_text()
        metadata = execution.index('  bool prepare_metadata()override')
        start = execution.index('    if(operation.mode==float_loss_plan::Mode::LogSigmoid) {', metadata)
        method = 'bool prepare_metadata() {\n' + execution[start:execution.index('  const char* engine()', start)]
        code = r'''
#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>
namespace at { enum ScalarType { kFloat, kOther }; }
namespace R { constexpr int kMaxGroups=64; }
namespace float_loss_plan { enum class Mode { LogSigmoid, Other }; }
struct Meta { int alias_arg=-1; bool defined=true; std::vector<int64_t> sizes{2,3},strides{3,1}; at::ScalarType dtype=at::kFloat; };
struct Node { std::vector<Meta> out_meta{Meta{},Meta{}}; };
struct Grid { int groups=1; };
struct Exec { std::unique_ptr<Grid> grid; struct { float_loss_plan::Mode mode=float_loss_plan::Mode::LogSigmoid; } operation;
 std::vector<std::shared_ptr<Node>> order{std::make_shared<Node>()}; size_t node=0;
''' + method + r'''
};
int main() {
 Exec e;assert(e.prepare_metadata());auto& aux=e.order[0]->out_meta[1];
 aux.defined=false;assert(!e.prepare_metadata());aux.defined=true;
 aux.dtype=at::kOther;assert(!e.prepare_metadata());aux.dtype=at::kFloat;
 aux.sizes={6};assert(!e.prepare_metadata());aux.sizes={2,3};
 aux.strides={1,2};assert(!e.prepare_metadata());aux.strides={3,1};
 aux.alias_arg=0;assert(!e.prepare_metadata());
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'metadata.cc'
            binary = Path(tmp) / 'metadata'
            source.write_text(code)
            subprocess.run(['g++', '-std=c++17', str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_cast_tail_admission(self):
        planner = (ROOT / 'xdna_train/_native/step_planner.inc').read_text()
        start = planner.index('    if(check=="float_cast"')
        end = planner.index('      p.placement[size_t(i)]=reason.empty()?"completed Float cast":"host: "+reason;', start)
        branch = planner[start:planner.index('\n    }', end) + len('\n    }')]
        code = r'''
#include "float_loss_plan.h"
#include "float_device_layout.h"
#include <cassert>
#include <map>
#include <string>
using namespace step_graph;
const Tensor* T(const Node& n,size_t i) { return i<n.args.size() && n.args[i].kind==Value::Tensor_?&n.args[i].t:nullptr; }
std::optional<float_loss_plan::Operation> admit(Node n) {
 Graph g{n};auto dataflow=trace(g);
 struct {std::map<size_t,float_loss_plan::Operation> float_losses;std::vector<std::string> placement{1};} p;
 for(int i=0;i<1;++i){const auto& n=g[size_t(i)];const std::string check=n.op=="aten::_copy_from."?"channel_init":"float_cast";
''' + branch + r'''
 }
 if(p.float_losses.empty())return std::nullopt;return p.float_losses.begin()->second;
}
Node cast(std::vector<int64_t> shape,std::vector<int64_t> strides,bool narrow) {
 Node n;n.op="aten::_to_copy.";Value v;v.kind=Value::Tensor_;v.t.sid=1;v.t.dtype=narrow?"Float":"BFloat16";
 v.t.sizes=shape;v.t.strides=strides;n.args={v};auto out=v.t;out.sid=2;out.dtype=narrow?"BFloat16":"Float";
 n.out={out};n.out_alias={-1};return n;
}
int main() {
 auto wide=admit(cast({32,100},{100,1},false));assert(wide && wide->mode==float_loss_plan::Mode::Widen && wide->flat);
 for(int c:{2,5,63,65,99,100,101,127,129,191}) {
  auto n=cast({2,c,2,5},{c*10,10,5,1},true);auto op=admit(n);
  assert(op && !op->flat && op->mode==float_loss_plan::Mode::Narrow && op->shape[1]==c);
  n.args[0].t.strides[3]=2;assert(!admit(n));
 }
 for(bool narrow:{false,true}) {
  auto ae=cast({16,3,128,128},{49152,16384,128,1},narrow);
  auto op=admit(ae);assert(op && op->count==786432 && !op->flat);
  ae.args[0].t.offset=1;assert(!admit(ae));
 }
 auto odd=cast({1,101},{101,1},true);assert(!admit(odd));
 auto scalar=cast({},{},true);scalar.op="aten::_copy_from.";
 auto arg=scalar.args[0];arg.t=*scalar.out[0];scalar.args.push_back(arg);
 scalar.out_alias={1};
 auto n=admit(scalar);assert(n && n->flat && n->count==1 && n->mode==float_loss_plan::Mode::Narrow);
 scalar.args[1].t.offset=1;assert(!admit(scalar));
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'cast.cc'
            binary = Path(tmp) / 'cast'
            source.write_text(code)
            subprocess.run(['g++', '-std=c++20', '-Wno-deprecated-declarations', '-I',
                            str(ROOT / 'xdna_train/_native'), str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    unittest.main()
