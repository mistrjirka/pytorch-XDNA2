"""Pure norm frame, C++/Python ABI, scalar arithmetic and packed-field contracts."""
from pathlib import Path
import math
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from gradient_norm import GradientNorm,RawNormGather
from test_raw_gradient_rows import CASES,root_descriptor
from raw_gradient import narrow_bits
from flat_weight_pack import CHUNK,STATE_WORDS


class GradientNormTest(unittest.TestCase):
    def test_physical_parity_and_scalar_kernel(self):
        code=r'''
#include "gradient_norm.h"
#include "gradient_norm_bits.h"
#include "program_stream.h"
#include <cmath>
#include <iomanip>
#include <iostream>
int main(int argc,char** argv) {
  const auto phase=std::string(argv[2]);
  gradient_norm::Window w{std::stoll(argv[1]),phase=="square"?gradient_norm::Phase::Square:
      phase=="fold"?gradient_norm::Phase::Fold:gradient_norm::Phase::Singleton,
      std::stoull(argv[3]),std::stoull(argv[4]),std::stoi(argv[5])};
  std::cout<<w.key()<<"\n"<<w.args()<<"\n"<<w.source_view().offset<<" "<<w.source_view().bytes<<"\n";
  const auto control=w.controls();const auto* bytes=reinterpret_cast<const unsigned char*>(control.data());
  for(size_t i=0;i<sizeof(control);++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(bytes[i]);
  std::cout<<"\n";
  uint16_t x[256]={0x3f80,0xc000};
  if(gradient_norm_bits::square_sum(x,2,false)!=5.f)return 2;
  x[0]=0x7f80;x[1]=0x7fc0;
  if(!std::isnan(gradient_norm_bits::square_sum(x,2,false)))return 3;
  x[0]=0x60ad; // >1e19: singleton abs must not overflow
  if(!std::isfinite(gradient_norm_bits::square_sum(x,1,true)))return 4;
  if(!std::isinf(gradient_norm_bits::square_sum(x,1,false)))return 5;
  x[0]=0x8da2; // tiny negative singleton must not underflow
  if(!(gradient_norm_bits::square_sum(x,1,true)>0.f))return 6;
  if(gradient_norm_bits::square_sum(x,1,false)!=0.f)return 7;
  x[0]=0x8000;
  if(std::signbit(gradient_norm_bits::square_sum(x,1,true)))return 8;
  program_stream::Catalogue catalogue;
  catalogue.target="npu2";catalogue.profile="broadcast_split_one_hot_v1";
  catalogue.engine_of["parameter_pack"]="parameter_pack";
  const auto needs=catalogue.select("parameter_pack",std::nullopt).needs;
  program_stream::StreamList streams;
  for(int i=0;i<std::stoi(argv[6]);++i)streams.push_back({"parameter_pack","phase",{},std::nullopt});
  const auto assigned=program_stream::align_schedule({program_stream::ScheduledKernel{needs,true}},streams,catalogue);
  if(assigned.size()!=streams.size())return 11;
  for(auto index:assigned)if(index!=0)return 12;
  for(auto n:{1,2,8192,8193,2097153}) {
    const auto levels=gradient_norm::levels(n,0);
    if(levels.back().partials()!=1)return 9;
    for(size_t i=1;i<levels.size();++i)
      if(levels[i].values!=int64_t(levels[i-1].partials()) || levels[i].field!=-1)return 10;
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'norm.cpp';binary=Path(directory)/'norm'
            cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-ffp-contract=off','-I',str(ROOT/'xdna_train/_native'),
                            '-I',str(ROOT/'xdna_train/_designs'),str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            raw=RawNormGather(root_descriptor(CASES[-1]),count=32)
            actual_streams=2+len(raw.gathers)+3 # real init/gather/finish + square/fold dispatches
            for values,phase,first,count in [(1,'singleton',0,1),(2,'square',0,1),(8193,'square',32,1),
                                            (20000,'square',32,32),(257,'fold',0,2)]:
                for field in (-1,0,1,2) if phase!='fold' else (-1,):
                    spec=GradientNorm(values,phase,first,count,field)
                    lines=subprocess.run([str(binary),str(values),phase,str(first),str(count),str(field),str(actual_streams)],
                                         check=True,capture_output=True,text=True).stdout.splitlines()
                    self.assertEqual('parameter_pack_'+lines[0],spec.key)
                    self.assertEqual(lines[1],f' --norm-values {values} --norm-phase {phase} --first {first} --count {count} --norm-field {field}')
                    self.assertEqual(list(map(int,lines[2].split())),[spec.source_view.offset,spec.source_view.bytes])
                    self.assertEqual(bytes.fromhex(lines[3]),spec.headers())
                    for ordinal in range(first*256,min((first+count)*256,values)):
                        expected=ordinal*spec.element_bytes if field==-1 else (ordinal//CHUNK*STATE_WORDS+(2+field)*CHUNK+ordinal%CHUNK)*2
                        self.assertEqual(spec.source_offset(ordinal),expected)

    def test_raw_prefix_retains_pairs_and_exact_narrowing(self):
        for case in CASES:
            descriptor=root_descriptor(case)
            probe=RawNormGather(descriptor,count=1)
            count=min(32,(probe.values+255)//256)
            spec=RawNormGather(descriptor,count=count)
            headers=spec.headers()
            self.assertEqual(spec.destination_field,0)
            for worker in range(32):
                self.assertEqual(struct.unpack_from('<i',headers,worker*spec.control_bytes+56)[0],4)
            samples=(0,0x80000000,0x3f808000,0x3f818000,0x7f800000,0xff800000,0x7f800001,0x7fc01234)
            for tile_number,tile in enumerate(spec.tiles):
                frame=[0]*5120
                for part in tile.inputs:
                    for word in range(part.source,part.source+part.values):
                        bits=samples[(word//2)%len(samples)]
                        frame[part.target+word-part.source]=(bits>>(16*(word%2)))&0xffff
                for lane,index in enumerate(tile.indices):
                    if index==0xffff:continue
                    # An even raw low halfword must retain its neighboring
                    # high halfword in the exact same aligned source envelope.
                    bits=frame[288+index]|(frame[288+index+1]<<16)
                    expected=samples[(spec.root.word(tile_number*256+lane)//2)%len(samples)]
                    self.assertEqual(bits,expected)
                    self.assertEqual(narrow_bits(bits),narrow_bits(expected))
            self.assertLess(len(spec.key),128)

    def test_raw_cpp_parity(self):
        code=r'''
#include "gradient_norm.h"
#include <iomanip>
#include <iostream>
int main() {
  dw_stream::Plan plan;plan.cin=3;plan.real_cin=3;plan.cout=5;plan.chunks=1;plan.cochunks=1;
  std::array<dw_output_layout::Column,6> columns;
  for(int col=0;col<6;++col)columns[col]={col/3*64,col%3};
  std::vector<dw_output_layout::Pass> passes;passes.emplace_back(3,5,0,columns);
  raw_gradient_layout::Source root{{3,5,dw_stream::NativeFlat{}},plan,passes,dw_output_layout::pass_values*4};
  state_field_view::View view{root.values,7,{2,3},{9,2}};
  gradient_norm::RawWindow window{{root,view},0,1};
  for(const auto& phase:window.phases()) {
    const auto source=window.source_view(phase);
    std::cout<<window.key(phase)<<"\n"<<window.args(phase)<<"\n"<<source.offset<<" "<<source.bytes<<"\n";
  }
  const auto* bytes=reinterpret_cast<const unsigned char*>(window.controls.data());
  for(size_t i=0;i<window.controls.size()*2;++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(bytes[i]);
  std::cout<<"\n";
}
'''
        from dataclasses import replace
        spec=RawNormGather(root_descriptor(CASES[0]),count=1,gradient_read_view='r2,7,2,3,9,2')
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'raw.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            lines=subprocess.run([str(binary)],check=True,capture_output=True,text=True).stdout.splitlines()
        for phase,index in [('init',0)]+[('gather',i) for i in range(len(spec.gathers))]+[('finish',0)]:
            current=replace(spec,norm_raw_phase=phase,norm_raw_window=index)
            self.assertEqual('parameter_pack_'+lines.pop(0),current.key)
            self.assertEqual(lines.pop(0),f'--norm-raw-source {spec.norm_raw_source} --first 0 --count 1 --norm-raw-phase {phase} --norm-raw-window {index} --gradient-read-view r2,7,2,3,9,2')
            self.assertEqual(list(map(int,lines.pop(0).split())),[current.source_view.offset,current.source_view.bytes])
        self.assertEqual(bytes.fromhex(lines.pop(0)),spec.headers())
        self.assertFalse(lines)

    def test_subnormal_squares_and_positive_fp32_fold(self):
        code=r'''
#include "gradient_norm_bits.h"
#include <cassert>
#include <cmath>
#include <cstdint>
int main(){
 using namespace gradient_norm_bits;
 for(uint32_t word=0;word<8192;++word){
   volatile float value=widen(uint16_t(word));
   const float square=value*value;
   assert(subnormal_square_units(uint16_t(word))==bits(square));
   assert(subnormal_square_units(uint16_t(word|0x8000))==bits(square));
 }
 uint32_t seed=17;
 for(int i=0;i<1000000;++i){
   seed=seed*1664525u+1013904223u;const uint32_t a=seed&0x7fffffffu;
   seed=seed*1664525u+1013904223u;const uint32_t b=seed&0x7fffffffu;
   volatile float x=from_bits(a),y=from_bits(b);const float expected=x+y;
   const uint32_t actual=add_positive(a,b);
   if(std::isnan(expected))assert(actual==0x7fc00000u);
   else assert(actual==bits(expected));
   assert(units_to_bits(seed)==bits(std::ldexp(float(seed),-149)));
 }
 assert(add_positive(1,0x7fffff)==0x800000);
 const float tiny[]={from_bits(0x20000),from_bits(0x20000)};
 assert(bits(fold(tiny,2))==0x40000);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'subnormal.cpp';binary=cpp.with_suffix('')
            cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-I'+str(ROOT/'xdna_train/_designs'),str(cpp),'-o',str(binary)],check=True,capture_output=True)
            subprocess.run([str(binary)],check=True,capture_output=True)

    def test_row_bf16_destination_matches_actual_cpp(self):
        from row_gradient import RowGradient
        import shlex
        code=r'''
#include "row_gradient_layout.h"
#include <iomanip>
#include <iostream>
int main(){
  const auto storage=window_inputs::output_rows(5,20,128,550400,1100800);
  if(!storage)return 1;
  const bf16_gradient::ReadSource<row_gradient_layout::Source> source{{{1,65,2,3},*storage},std::nullopt};
  for(int role=-1;role<3;++role){
    const auto destination=role<0?std::optional<state_fields::Field>{}:
        std::optional<state_fields::Field>{state_fields::Field(role)};
    const bf16_gradient::Window<decltype(source)> window{source,state_fields::Flat{},0,2,destination};
    for(const auto& phase:window.phases()){
      std::cout<<window.key(phase)<<"\n"<<window.args(phase)<<"\n";
      const auto* bytes=reinterpret_cast<const unsigned char*>(window.controls.data());
      for(size_t i=0;i<window.controls.size()*2;++i)
        std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(bytes[i]);
      std::cout<<"\n"<<std::dec;
    }
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'row.cpp';binary=cpp.with_suffix('')
            cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-I'+str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],check=True,capture_output=True)
            lines=subprocess.check_output([str(binary)],text=True).splitlines()
        self.assertEqual(len(lines),36)
        for first in range(0,len(lines),3):
            key,arguments,headers=lines[first:first+3]
            tokens=shlex.split(arguments)
            options={name.removeprefix('--').replace('-','_'):
                     value if name=='--gradient-row-phase' else int(value)
                     for name,value in zip(tokens[::2],tokens[1::2],strict=True)}
            spec=RowGradient(**options)
            self.assertEqual(spec.key,'parameter_pack_'+key)
            self.assertEqual(spec.headers().hex(),headers)
            if spec.destination_field<0:self.assertIn('_q0-0_i',key)
            else:self.assertIn('_q0-0_b'+str(spec.destination_field)+'_',key)
        for invalid in (-2,3,True):
            with self.assertRaises(ValueError):
                RowGradient(1,65,2,3,20,128,550400,768,1100800,count=2,gradient_row_destination=invalid)

    def test_native_executor_registration_guard(self):
        # Compile the actual native registration predicate, not a duplicated
        # Python allowlist. This catches a new catalogue executor being valid
        # in Python but rejected by set_planner_catalogue before any NPU work.
        source=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        registration=source.split('m.def("set_planner_catalogue",',1)[1]
        marker='// The executors are native code: a catalogue names only these.'
        guard=registration.split(marker,1)[1].split('TORCH_CHECK(',1)[1]
        predicate=guard.split(',\n                  "XDNA planner catalogue: ", l.name, ": executor");',1)[0]
        self.assertNotEqual(predicate,guard,'native executor validation seam moved')
        code='''
#include <map>
#include <string>
struct Lowering { std::string executor; };
struct Catalogue { std::map<std::string,std::string> profile_of; };
bool admitted(const Lowering& l,const Catalogue& c) { return '''+predicate+'''; }
int main() {
  Catalogue c;
  for(const auto* name:{"fwd","bwd","weight_update","gradient_norm"})c.profile_of[name]="shared";
  for(const auto& entry:c.profile_of)if(!admitted({entry.first},c))return 1;
  c.profile_of["unknown_executor"]="shared";
  if(admitted({"unknown_executor"},c))return 2;
  c.profile_of.erase("gradient_norm");
  if(admitted({"gradient_norm"},c))return 3;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'registration.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1',str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            subprocess.run([str(binary)],check=True,capture_output=True,text=True)

    def test_actual_norm_nodes_and_scalar_output_authority(self):
        # Installed Torch's default frontend records an autogenerated out op:
        # self, 2, None, False, None, scalar_out; return aliases argument 5.
        # Exercise the ACTUAL planner branch with real step_graph::Node types.
        source=(ROOT/'xdna_train/_native/step_planner.inc').read_text()
        branch='    if (check=="scalar_norm") {'+source.split('    if (check=="scalar_norm") {',1)[1].split('    auto uniform_rows',1)[0]
        code=r'''
#include "gradient_norm.h"
using namespace step_graph;
const Tensor* T(const Node& n,size_t i) {return i<n.args.size() && n.args[i].kind==Value::Tensor_?&n.args[i].t:nullptr;}
double num(const Value& v) {return v.num;}
bool admitted(const Node& n) {
  struct Plan {std::vector<size_t> scalar_norms;std::vector<std::string> placement{1};} p;
  const std::string check="scalar_norm";const size_t i=0;
  for(int once=0;once<1;++once) {
'''+branch+r'''
  }
  return p.scalar_norms==std::vector<size_t>{0};
}
int main() {
  Node n;n.op="aten::linalg_vector_norm.out";n.args.resize(6);n.writes={5};n.out_alias={5};
  n.args[0].kind=Value::Tensor_;n.args[0].t={0,{1,65,2,3},{390,6,3,1},0,"BFloat16",true,false};
  n.args[1].kind=Value::Scalar;n.args[1].num=2;n.args[3].kind=Value::Bool;
  n.args[5].kind=Value::Tensor_;n.args[5].t={1,{},{},0,"BFloat16",true,false};
  if(!admitted(n))return 1;
  auto fresh=n;fresh.op="aten::linalg_vector_norm.";fresh.args.resize(5);fresh.writes.clear();fresh.out_alias={-1};
  if(!admitted(fresh))return 2;
  auto bad=n;bad.args[1].num=1;if(admitted(bad))return 3;
  bad=n;bad.args[2].kind=Value::Ints;bad.args[2].ints={0};if(admitted(bad))return 4;
  bad=n;bad.args[3].b=true;if(admitted(bad))return 5;
  bad=n;bad.args[4].kind=Value::Scalar;bad.args[4].num=6;if(admitted(bad))return 6;
  bad=n;bad.args[5].t.sizes={1};bad.args[5].t.strides={1};if(admitted(bad))return 7;
  bad=n;bad.args[5].t.offset=1;if(admitted(bad))return 8;
  bad=n;bad.args[5].t.dtype="Float";if(admitted(bad))return 9;
  bad=n;bad.args.resize(7);if(admitted(bad))return 10;
  const auto scalar=n.args[5].t;
  if(!gradient_norm::whole_scalar_output(scalar,2,64))return 11;
  if(gradient_norm::whole_scalar_output(scalar,4,64))return 12;
  if(gradient_norm::whole_scalar_output(scalar,2,1))return 13;
  auto view=scalar;view.offset=1;if(gradient_norm::whole_scalar_output(view,2,64))return 14;
  view=scalar;view.sizes={1};view.strides={1};if(gradient_norm::whole_scalar_output(view,2,64))return 15;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'nodes.cpp';binary=cpp.with_suffix('');cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            subprocess.run([str(binary)],check=True,capture_output=True,text=True)

    def test_validation(self):
        for args in [(0,), (3,'singleton',0,1), (1,'fold',0,1,0), (256,'square',1,1),
                     (256,'square',0,2), (256,'bad',0,1), (256,'square',0,1,3)]:
            with self.assertRaises(ValueError):GradientNorm(*args)


if __name__=='__main__':unittest.main()
