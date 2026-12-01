"""A compact sigmoid publishes after its tconv has dropped its arguments."""
from pathlib import Path
import subprocess
import tempfile


def test_compact_sigmoid_publication_after_inputs_release():
    root = Path(__file__).resolve().parents[1]
    source = (root / 'xdna_train/_native/chain_executor.inc').read_text()

    def section(first, last):
        start = source.index(first)
        return source[start:source.index(last, start)]

    predicate = section('  bool compact_tconv_sigmoid(', '  void streams_unary(')
    handoff = section('  void declare_values(row_declarations::Table& values) const override', '      // allocate_unary')
    assert 'declares_whole_out_rows(k)' in handoff
    assert 'values.declare_written(*provenance,event' in handoff
    publish = section('  void results_unary(', '  bool prepare_conv_inputs(')
    # Execute the real publication body with a minimal stand-in for tensor
    # and row ownership. A released argument fails rather than invoking UB.
    prefix = r'''
#include <array>
#include <cassert>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
namespace unary_parameters { enum class Outputs {Value, ValueAndBuffer}; }
struct Tensor { long dim()const{return 4;} long size(int i)const{return i==1?3:128;}
  long storage_offset()const{return 0;} };
namespace at {using Tensor=::Tensor;}
struct RasterVersion { bool current; };
bool published_rows_current(const Tensor&,const RasterVersion& raster){return raster.current;}
#define TORCH_CHECK(condition,message) if(!(condition))throw std::runtime_error(message)
struct Rows { bool zero_channels=true, initialized_c3_word=false; } rows;
struct Value { Rows* rows; } value{&rows};
Value* virtual_value_of(Tensor){return &value;}
struct Grid { Tensor rows_tensor(int,int,int,bool=false){return {};} };
struct Node {
  struct Schema { std::string name()const{return "aten::sigmoid";} };
  struct Op { Schema schema()const{return {};} } op;
  struct Meta { int alias_arg=-1; }; std::vector<Meta> out_meta{1};
  std::vector<Tensor> inputs{1};
};
void finish_node(Node& node,std::vector<Tensor>){node.inputs.clear();}
void publish_out_rows(Node& node,Tensor) {assert(node.out_meta[0].alias_arg==1);node.inputs.clear();}
struct Exec {
  bool prepare_sum_inputs(size_t){return true;}
  struct Handler { bool (Exec::*prepare_inputs)(size_t)=nullptr; };
  Handler handler;
  struct Stage {int src=-1; unary_parameters::Outputs unary_outputs=unary_parameters::Outputs::Value; Handler* handler=nullptr; bool raster_unary=false;};
  std::array<Stage,2> S{{{}, {0}}};
  std::array<Node,2> nodes;
  Node& node(size_t k){return nodes.at(k);}
  std::vector<bool> compact_sigmoid{false,false};
  std::vector<bool> tc{true,false};
  std::array<int,2> out{},cout_r{},cout{},unary_buffer{};
  std::array<std::optional<RasterVersion>,2> unary_inputs{};
  Grid g;
  std::array<int,4> weight_shape(size_t k){
    if(node(k).inputs.empty())throw std::runtime_error("released producer arguments");
    return {32,3,4,4};
  }
  const Tensor* tensor_arg(Node& n,int i){return &n.inputs.at(i);}
'''
    main = r'''
};
int main(){
  Exec e;
  e.compact_sigmoid[1]=e.declare_compact_tconv_sigmoid(1);
  assert(e.compact_tconv_sigmoid(1));
  assert(e.declares_whole_out_rows(1));
  finish_node(e.node(0),{});
  e.results_unary(1);
  assert(e.node(1).inputs.empty() && !rows.zero_channels && rows.initialized_c3_word);
  Exec aliased; aliased.compact_sigmoid[1]=aliased.declare_compact_tconv_sigmoid(1);
  aliased.node(1).out_meta[0].alias_arg=1;
  finish_node(aliased.node(0),{});
  aliased.results_unary(1);
  assert(aliased.node(1).inputs.empty() && !rows.zero_channels && rows.initialized_c3_word);
  Exec plain; plain.compact_sigmoid[1]=false; plain.S[1].handler=&plain.handler;
  assert(!plain.declares_whole_out_rows(1));
  finish_node(plain.node(0),{});
  plain.results_unary(1);
  assert(rows.zero_channels && !rows.initialized_c3_word);
  Exec raster;
  raster.S[1].raster_unary=true;
  raster.node(1).out_meta[0].alias_arg=1;
  raster.unary_inputs[1]=RasterVersion{false};
  assert(raster.declares_whole_out_rows(1));
  bool stale=false;
  try { raster.results_unary(1); } catch(const std::runtime_error&) { stale=true; }
  assert(stale && !raster.node(1).inputs.empty());
  raster.unary_inputs[1]=RasterVersion{true};
  raster.results_unary(1);
  assert(raster.node(1).inputs.empty() && rows.zero_channels && !rows.initialized_c3_word);
}
'''
    with tempfile.TemporaryDirectory() as folder:
        cpp = Path(folder) / 'sigmoid.cc'
        exe = Path(folder) / 'sigmoid'
        cpp.write_text(prefix + predicate + publish + main)
        subprocess.run(['g++', '-std=c++20', str(cpp), '-o', str(exe)], check=True)
        run = subprocess.run([str(exe)], cwd=folder, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
