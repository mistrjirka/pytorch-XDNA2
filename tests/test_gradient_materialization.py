"""Completed-value demands follow exact reads without breaking prologue fusion."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class GradientMaterializationTest(unittest.TestCase):
    def test_post_placement_completion_requires_original_rows_for_both_dw_masks(self):
        planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
        start=planner.index('void demand_deferred_gradient_values(')
        actual=planner[start:planner.index('// Placements of later stages',start)]
        code=r'''
#include "backward_stage.h"
#include "row_declarations.h"
#include <cassert>
#include <set>
using namespace step_graph;
struct Lowering {std::string completed_predicate="dw_gradient";};
Lowering lowering;struct Catalogue{const Lowering*find(const std::string&op)const{return op=="consumer"?&lowering:nullptr;}};
Catalogue&catalogue(){static Catalogue value;return value;}
struct Stage {int node=0,sub=0;bool dropped=false;backward_results::Plan results{backward_results::NoNode{},{}};};
struct Sub{std::vector<int>stages{0};};struct Plan{std::vector<Stage>stages;std::vector<Sub>subs{1};};
''' +actual+r'''
Graph graph(bool dx){
 Tensor value;value.sid=10;value.sizes={2,64,2,65};value.strides={8320,130,65,1};value.dtype="BFloat16";
 Graph g(2);g[0].op="any_original_producer";g[0].out={value};g[1].op="consumer";g[1].args.resize(10);
 g[1].args[0].kind=Value::Tensor_;g[1].args[0].t=value;g[1].args[9].kind=Value::Bools;g[1].args[9].bools={dx,true,false};return g;
}
int main(){
 for(bool dx:{false,true}){
  const auto g=graph(dx);const auto flow=trace(g);auto demand=[&](const Plan&p){std::set<size_t>required;
   demand_deferred_gradient_values(g,flow,p,required);return required;};
  assert(demand({})==std::set<size_t>{0});
  Plan plan;plan.stages.resize(1);
  // The old skipped Add contract computes arithmetic elsewhere but retains
  // only a host redispatch reader. Even a real dX mask cannot make it ready.
  plan.stages[0].results={backward_results::NoNode{},{{0,LazyResult::Add}}};assert(demand(plan)==std::set<size_t>{0});
  plan.stages[0].results.publication=backward_results::DxRows{};assert(demand(plan)==std::set<size_t>{0});
  plan.stages[0].results.publication=backward_results::EpilogueRows{};assert(demand(plan)==std::set<size_t>{0});
  // Preserve a genuine original-node Rows publisher, regardless of stage name.
  plan.stages[0].results.publication=backward_results::Rows{};assert(demand(plan).empty());
  plan.stages[0].node=1;assert(demand(plan)==std::set<size_t>{0});plan.stages[0].node=0;
  plan.stages[0].dropped=true;assert(demand(plan)==std::set<size_t>{0});plan.stages[0].dropped=false;
  plan.subs[0].stages.clear();assert(demand(plan)==std::set<size_t>{0});
  plan.subs[0].stages={1};assert(demand(plan)==std::set<size_t>{0});plan.subs[0].stages={0};
  plan.stages[0].sub=-1;assert(demand(plan)==std::set<size_t>{0});plan.stages[0].sub=0;
  auto wrong=g;wrong[0].out[0]->sizes[3]--;std::set<size_t>required;
  demand_deferred_gradient_values(wrong,flow,plan,required);assert(required==std::set<size_t>{0});
  auto no_dw=g;no_dw[1].args[9].bools={true,false,false};required.clear();
  demand_deferred_gradient_values(no_dw,trace(no_dw),{},required);assert(required.empty());
  required={0};demand_deferred_gradient_values(g,flow,{},required);assert(required==std::set<size_t>{0});
 }
 lowering.completed_predicate.clear();auto g=graph(true);std::set<size_t>required;
 demand_deferred_gradient_values(g,trace(g),{},required);assert(required.empty());
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'completion.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

    def test_actual_add_branch_materializes_demanded_value_instead_of_omitting_sum(self):
        planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
        start=planner.index('constexpr auto kUnclaimedGradientSum');reason=planner[start:planner.index('\n',start)]
        start=planner.index('      bool written_sum =');statement=planner[start:planner.index('\n',start)]
        start=planner.index('      if (!composite && !written_sum && n.op')
        branch=planner[start:planner.index('      } else {\n        const auto *a',start)]
        code=r'''
#include "step_graph.h"
#include "backward_stage.h"
#include <cassert>
#include <set>
using namespace step_graph;
const Tensor*T(const Node&n,size_t a){return &n.args[a].t;}
int grid_of(const Tensor&){return 0;}
struct Stage {enum Kind {None,Sum};Kind kind=None;int dz=0,skip=0;
 struct {backward_results::Rows publication;}result_recipe;};
using Kind=Stage::Kind;
''' +reason+r'''
std::pair<bool,std::string> select(bool demanded){
 const size_t i=0;std::set<size_t>demanded_writers;if(demanded)demanded_writers.insert(i);
 bool composite=false,ordinary=false;std::string why;Stage sk;
 Node n;n.op="aten::add.Tensor";n.args.resize(2);struct Lowering{int needs=0;}lowering;auto*low=&lowering;
 auto skip_add=[](size_t,Stage&){return false;};auto read_by_act_bwd=[](size_t){return false;};
 auto conv_dy_sum=[](size_t,Stage&,std::vector<int>&){return false;};auto backward_gradient_sum=[](size_t){return true;};
 auto place=[](Stage&,const char*,int,const std::vector<int>&,int){return 0;};
 struct Catalogue{int stage_needs(const char*)const{return 0;}}cat;
''' +statement+branch+r'''
 }else{ordinary=true;}
 return {ordinary,why};
}
int main(){
 const auto completed=select(true);assert(completed.first && completed.second.empty());
 const auto folded=select(false);assert(!folded.first && folded.second=="add: a gradient sum its backward reader takes");
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'combine.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                '-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20);self.assertEqual(ran.returncode,0,ran.stderr)

    def test_actual_consumer_demand_tracks_paths_and_writer_versions(self):
        planner=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
        start=planner.index('bool optimizer_writable(')
        functions=planner[start:planner.index('Plan plan_pass(',start)]
        code=r'''
#include "adam_layout.h"
#include "step_graph.h"
#include "state_field_view.h"
#include "value_views.h"
#include <cassert>
#include <cstring>
#include <limits>
#include <set>
using namespace step_graph;
struct Lowering {std::string check;std::vector<size_t> completed_inputs,value_dependencies;std::string completed_predicate;};
struct Catalogue {
 std::map<std::string,Lowering> operations{{"step",{"optimizer"}},{"another_step",{"optimizer"}},
  {"other",{"other"}},{"act",{"arbitrary_transform_check",{0},{0}}},{"conv",{"convolution"}},
  {"add",{"add"}},{"unary",{"unary",{0}}},{"backward",{"activation_backward"}}};
 value_views::Catalogue value_views{{"cat",value_views::Concat{0,1}}};
 std::map<std::string,std::vector<size_t>> value_dependencies{{"aten::clone.",{0}}};
 const Lowering* find(const std::string& name)const{
  auto found=operations.find(name);return found==operations.end()?nullptr:&found->second;
 }
};
Catalogue& catalogue(){static Catalogue value;return value;}
double num(const Value& value){return value.kind==Value::Bool?double(value.b):value.num;}
'''+functions+r'''
Tensor tensor(int64_t sid){Tensor t;t.sid=sid;t.xdna=true;t.dtype="BFloat16";
 t.sizes={2,4,2,2};t.strides={16,4,2,1};return t;}
Value value(const Tensor& t){Value v;v.kind=Value::Tensor_;v.t=t;return v;}
Value list(std::initializer_list<Tensor> tensors){Value v;v.kind=Value::List;
 for(const auto& t:tensors)v.list.push_back(value(t));return v;}
Graph graph(){
 Graph g(3);g[0].out={tensor(10)};g[1].out={tensor(11)};
 auto& step=g[2];step.op="step";step.args.resize(15);
 step.args[0]=list({tensor(20),tensor(21)});step.args[1]=list({tensor(10),tensor(11)});
 step.args[2]=list({tensor(30),tensor(31)});step.args[3]=list({tensor(40),tensor(41)});
 return g;
}
int main(){
 Node activation;activation.op="aten::relu.";assert(activation_slope_exact(activation));
 activation.op="aten::leaky_relu.";activation.args.resize(2);activation.args[1].kind=Value::Scalar;
 for(double slope:{.25,.5,1.,-.25,0.,.2,.1,-.2,double(std::numeric_limits<float>::min()),
     double(std::numeric_limits<float>::denorm_min())*65536}){activation.args[1].num=slope;assert(activation_slope_exact(activation));}
 for(double slope:{double(std::numeric_limits<float>::denorm_min()),
     -double(std::numeric_limits<float>::denorm_min()),double(std::numeric_limits<float>::min())/2+double(std::numeric_limits<float>::denorm_min()),
     std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}){
  activation.args[1].num=slope;assert(!activation_slope_exact(activation));
 }
 activation.args[1].kind=Value::None;assert(!activation_slope_exact(activation));
 auto check=[](const Graph& g,const std::set<size_t>& want){assert(optimizer_gradient_writers(g,trace(g))==want);};
 check(graph(),{0,1});
 auto g=graph();g[2].op="another_step";check(g,{0,1});
 for(int flag:{11,12,13,14}){
  g=graph();g[2].args[flag]=value(tensor(50));g[2].args[flag].num=1;check(g,{});
 }
 g=graph();g[2].op="other";check(g,{});
 g=graph();g[2].op="unknown";check(g,{});
 g=graph();g[2].args[2].list[0].t.offset=1;check(g,{1});
 g=graph();g[2].args[1].list[0].t.dtype="Float";check(g,{1});
 g=graph();g[2].args[0].list[0].t.sizes[0]=3;check(g,{1});
 g=graph();g[2].args[1].list.pop_back();check(g,{0});
 g=graph();g[2].args[1].kind=Value::None;check(g,{});
 // A parameter read of producer 0 is not authority for an external gradient.
 g=graph();g[2].args[0].list[0]=value(tensor(10));g[2].args[1].list[0]=value(tensor(50));check(g,{1});
 // An alias read retains the real full producer, not a parent inferred from strides.
 g=graph();g[0].out[0]->sizes={2,195,3,5};g[0].out[0]->strides={2925,15,5,1};
 auto& read=g[2].args[1].list[0].t;read.offset=1905;read.strides={2925,15,5,2};check(g,{0,1});
 // An intervening mutation replaces writer 0 even though the storage is unchanged.
 g=graph();g[1].args={value(tensor(10))};g[1].writes={0};g[1].out.clear();
 check(g,{1});
 auto demanded=[](const Graph& graph){return expression_writers(graph,trace(graph));};
 auto chain=[](std::initializer_list<std::string> ops){Graph graph;int64_t sid=100;
  for(const auto& op:ops){Node node;node.op=op;node.args={value(tensor(sid))};
   node.out={tensor(++sid)};graph.push_back(node);}return graph;};
 // Single activation remains the conv/add/backward consumer's prologue.
 for(const auto& consumer:{"conv","add","backward"}) {
  auto graph=chain({"conv","act",consumer});
  assert(!demanded(graph).count(1));
 }
 // An additional transform needs the first rounded result, not multiplied
 // slopes or a recomputation from leaves. Arbitrary depth, branch and views.
 auto nested=chain({"conv","act","act","act","conv"});
 assert(demanded(nested).count(1));assert(demanded(nested).count(2));
 assert(!demanded(nested).count(3));
 auto cloned=chain({"conv","act","aten::clone.","act","conv"});
 assert(demanded(cloned).count(1));
 auto viewed=chain({"conv","act","cat","act","conv"});
 viewed[2].args[0]=list({tensor(102),tensor(101)});
 assert(demanded(viewed).count(1));
 auto concrete=chain({"conv","act","add","act","conv"});
 assert(!demanded(concrete).count(1));assert(!demanded(concrete).count(3));
 auto exported=chain({"conv","act","unary"});assert(demanded(exported).count(1));
 // A catalogue-only rename carries the same completed-input and dependency
 // roles without a new lowering check or operation-name branch in the walker.
 catalogue().operations["new_loss_transform"]=catalogue().operations.at("act");
 catalogue().value_dependencies["renamed_clone"]={0};
 auto renamed=chain({"conv","new_loss_transform","renamed_clone","new_loss_transform","conv"});
 assert(demanded(renamed).count(1));assert(!demanded(renamed).count(3));
 catalogue().operations["new_loss_transform"].completed_inputs.clear();
 assert(!demanded(renamed).count(1));
 // Actual combine eligibility can add one exact read writer before the next
 // closure pass; it does not change ordinary two-input prologue requirements.
 auto affine=chain({"conv","act","add"});
 assert(!demanded(affine).count(1));
 assert(expression_writers(affine,trace(affine),{1}).count(1));
 // Conditional dW completion cannot be inferred from masks before placement.
 // Both masks are resolved against actual original-output publication below.
 catalogue().operations["dw_only"]={"convolution_backward",{},{},"dw_gradient"};
 auto dw=chain({"conv","add","dw_only"});dw[2].args.resize(10);dw[2].args[0]=value(tensor(102));
 dw[2].args[9].kind=Value::Bools;dw[2].args[9].bools={false,true,false};
 assert(!demanded(dw).count(1));
 dw[2].args[9].bools[0]=true;assert(!demanded(dw).count(1));
 dw[2].args[9].bools={false,false,false};assert(!demanded(dw).count(1));
 catalogue().operations["dw_only"].completed_predicate.clear();
 dw[2].args[9].bools={false,true,false};assert(!demanded(dw).count(1));
 // Unknown producers stop closure, never infer dependencies from sid/strides.
 auto unknown=chain({"conv","act","unknown","act"});
 assert(!demanded(unknown).count(1));
 // Original read versions survive a later mutation of the same allocation.
 nested=chain({"conv","act","act","conv"});
 Node mutate;mutate.op="unknown";mutate.args={value(tensor(102))};mutate.writes={0};
 nested.push_back(mutate);assert(demanded(nested).count(1));
 // Optimizer root demand traverses nested activations, including node zero.
 auto opt=graph();opt[0].op="act";opt[0].args={value(tensor(9))};
 opt[1].op="act";opt[1].args={value(tensor(10))};
 opt[2].args[1]=list({tensor(11)});assert(demanded(opt).count(0));assert(demanded(opt).count(1));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'demand.cpp',Path(directory)/'demand'
            cpp.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                '-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            run=subprocess.run([str(binary)],capture_output=True,text=True,timeout=15)
            self.assertEqual(run.returncode,0,run.stderr)


if __name__=='__main__':unittest.main()
