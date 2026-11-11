"""Raw producer tile admission must not confuse sum planes with wide tiles."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from cpp_program_catalogue import catalogue_setup
from program_catalogue import catalogue


class ChannelLayoutInputTest(unittest.TestCase):
    def test_actual_resolver_preserves_chunk_interfaces(self):
        compiler=shutil.which(os.environ.get('CXX','c++'))
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/chain_executor.inc').read_text()
        start=native.index('  void resolve_layout_inputs() {')
        resolver=native[start:native.index('  void declare_layout_output(',start)]
        source=r'''
#include "window_stream.h"
#include <cassert>
struct Exec;
struct Handler { window_stream::Normal(Exec::*describe_normal_recipe)(size_t)=nullptr;
                 float(Exec::*coefficient_activation)(size_t)=nullptr; };
struct Grid {
  int64_t wp=18;
  static int64_t pad(int64_t c){return (c+63)/64*64;}
  static int64_t blocks(int64_t c){return pad(c)>128?pad(c)/128:1;}
  int64_t conv_groups(int64_t)const{return 2;}
};
struct Exec {
  struct LayoutAttachment {size_t producer;};
  using LayoutInput=std::variant<LayoutAttachment,program_stream::Required<window_stream::Materialize>>;
  struct Part {int up=1;};
  struct Parts {std::vector<Part> inputs;};
  struct Stage {bool channel_init=false;int src=-1;const Handler* handler=nullptr;std::optional<Parts> parts;};
  size_t n_st=2;Grid g;
  std::vector<Stage>S=std::vector<Stage>(2);
  std::vector<int64_t>cin_r{64,3},cout_r{3,4},cout{64,64};
  std::vector<bool>stats{false,false},s2{false,false},tc{false,false},k4{false,false};
  std::vector<std::optional<LayoutInput>>layout_inputs=std::vector<std::optional<LayoutInput>>(2);
  std::vector<std::vector<std::pair<size_t,size_t>>>exports=std::vector<std::vector<std::pair<size_t,size_t>>>(2);
  std::vector<window_stream::Exports>export_recipes=std::vector<window_stream::Exports>(2);
  window_stream::Exports unary_exports(size_t){window_stream::Exports r;r.count=2;r.channel_layout=true;return r;}
  window_stream::Normal conv(size_t){return window_stream::Convolution{2,g.wp,64,cout[0]==64,false,true,stats[0]};}
  window_stream::Normal sum(size_t){return window_stream::Sum{1,g.wp,Grid::pad(cout_r[0])};}
''' + resolver + r'''
};
int main(){
 auto& c=program_stream::catalogue();
 SETUP
 c.validate();
 Handler conv{&Exec::conv},sum{&Exec::sum},opaque;
 for(const Handler* handler:{&conv,&sum,&opaque})for(int64_t wp:{18,66,98})for(int64_t source:{3,35,65,128})for(int64_t target:{64,128}){
  if(target<source)continue;
  Exec e;e.g.wp=wp;e.S[0].handler=handler;e.S[1].channel_init=true;e.S[1].src=0;
  e.cout_r[0]=source;e.cin_r[1]=source;e.cout_r[1]=target;e.cout[0]=Grid::pad(source);
  const bool fits=handler!=&opaque && target<=e.cout[0] && (handler!=&sum || (source<=64 && wp<=66));
  e.resolve_layout_inputs();assert(e.layout_inputs[1]);
  assert(std::holds_alternative<Exec::LayoutAttachment>(*e.layout_inputs[1])==fits);
  if(fits){
   assert(std::get<Exec::LayoutAttachment>(*e.layout_inputs[1]).producer==0);
   assert(e.exports[0].size()==2 && e.export_recipes[0].count==3 && e.export_recipes[0].channel_layout);
   assert(e.cout[1]==e.cout[0]);
  }else{
   assert(e.exports[0].empty() && e.cout[1]==128);
   const auto& materialize=std::get<program_stream::Required<window_stream::Materialize>>(*e.layout_inputs[1]);
   assert(materialize.recipe.chunks==Grid::pad(source)/64 && materialize.recipe.exports.count==2);
   assert(materialize.needs.capabilities.count("window/engine/materialize"));
   assert(materialize.needs.capabilities.count("window/fragment/channel_layout"));
  }
 }
 for(int reason=0;reason<5;++reason){
  Exec e;e.S[0].handler=&conv;e.S[1].channel_init=true;e.S[1].src=0;
  if(reason==0)e.S[1].src=-1;
  if(reason==1)e.stats[0]=true;
  if(reason==2)e.s2[0]=true;
  if(reason==3)e.S[0].parts=Exec::Parts{{{1},{1}}};
  if(reason==4)e.S[0].parts=Exec::Parts{{{2}}};
  e.resolve_layout_inputs();assert(std::holds_alternative<program_stream::Required<window_stream::Materialize>>(*e.layout_inputs[1]));
 }
}
'''.replace('SETUP',catalogue_setup(catalogue()))
        with tempfile.TemporaryDirectory() as folder:
            cpp,binary=Path(folder)/'layout.cc',Path(folder)/'layout'
            cpp.write_text(source)
            result=subprocess.run([compiler,'-std=c++17','-O1','-I'+str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
