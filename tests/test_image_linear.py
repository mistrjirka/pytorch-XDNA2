"""Focused image-Linear contracts, without backend or hardware imports."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))
from image_linear_transport import LinearFrames


class ImageLinearTest(unittest.TestCase):
    def test_bias_before_one_round_actual_kernel(self):
        kernel = (ROOT / 'xdna_train/_designs/pack_flat_kernel.cc').read_text()
        branch = kernel[kernel.index('  if (h[14] == 7) {'):kernel.index('  if (h[14] == 4) {')]
        code = r'''
#include "adaptive_pool_bits.h"
#include "fp32_bf16_bits.h"
#include <cassert>
#include <cstring>
#include <cstdint>
using bfloat16=uint16_t;
void actual(const bfloat16* in,bfloat16* out) {
 const auto* h=reinterpret_cast<const int32_t*>(in);
BRANCH
}
uint32_t bits(float value){uint32_t result;std::memcpy(&result,&value,4);return result;}
float value(uint32_t word){float result;std::memcpy(&result,&word,4);return result;}
int main(){
 alignas(64) uint16_t input[5120]{},output[288];input[28]=7;
 const uint32_t raw[]={0,0x80000000,1,0x80000001,0x7fffff,0x807fffff,
  0x800000,0x80800000,0x3f808000,0xbf808000,0x3f800000,0xbf800000,
  0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00001,0xff800001};
 for(auto word:raw)for(unsigned first=0;first<65536;first+=256){
   for(unsigned i=0;i<288;++i)output[i]=0xa55a;
   for(unsigned i=0;i<256;++i){
     input[32+i]=uint16_t(2*i);input[288+2*i]=uint16_t(word);input[289+2*i]=uint16_t(word>>16);
     input[4864+i]=uint16_t(first+i);
   }
   actual(input,output+16);
   for(unsigned i=0;i<256;++i){
     volatile float left=value(word),right=value((first+i)<<16);
     const uint32_t expected=bits(left+right);
     assert(output[16+i]==fp32_bf16_bits::narrow(expected));
   }
   for(unsigned i=0;i<16;++i)assert(output[i]==0xa55a && output[272+i]==0xa55a);
 }
 // The reported RNE tie must add in FP32, not after narrowing.
 input[32]=0;input[288]=0x8000;input[289]=0x3f80;input[4864]=0x3b80;
 actual(input,output+16);assert(output[16]==0x3f81);
 // Arbitrary BF16 bias 1+1/128 must not pass through BFP quantization.
 input[288]=input[289]=0;input[4864]=0x3f81;
 actual(input,output+16);assert(output[16]==0x3f81);
 input[32]=0xffff;actual(input,output+16);assert(output[16]==0);
}
'''.replace('BRANCH', branch)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'bias.cpp'
            binary = source.with_suffix('')
            source.write_text(code)
            compiled = subprocess.run(['c++', '-std=c++17', '-O2', '-I' + str(ROOT / 'xdna_train/_designs'),
                                       str(source), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)

    def test_actual_root_projection_tiles_and_bounds(self):
        code = r'''
#include "image_linear.h"
#include "dw_output_layout.h"
#include <cassert>
#include <vector>
int main(){
 using namespace image_linear;
 for(auto channels:{65,512}){
   const int pixels=channels==512?49:3;
   Root root{{3,channels,1,pixels},4096};
   std::vector<int> seen(size_t(channels*pixels),0);
   for(int64_t q=0;q<root.columns.physical_columns();++q){
     const auto original=root.columns.original_column(q);
     const auto c=q%pixel_columns::padded_channels(channels),p=q/pixel_columns::padded_channels(channels);
     if(c>=channels){assert(!original);continue;}
     assert(original && *original==c*pixels+p);++seen[size_t(*original)];
     Plan forward(root,Direction::Forward,true);
     assert(forward.image_index(2,q)==2*channels*pixels+c*pixels+p);
     assert(forward.weight_index(4095,q)==4095*channels*pixels+c*pixels+p);
   }
   for(auto count:seen)assert(count==1);
   for(auto direction:{Direction::Forward,Direction::InputGradient,Direction::WeightGradient,Direction::BiasGradient}){
     Plan plan(root,direction,direction==Direction::Forward);
     int64_t count=0,volume=0;
     plan.tiles([&](const Tile& t){
       assert(t.batches>0 && t.batches<=64 && t.outputs>0 && t.outputs<=128 && t.columns>0 && t.columns<=128);
       ++count;volume+=t.outputs*t.columns*t.batches;
     });
     assert(count>0);
     const auto physical=root.columns.physical_columns();
     if(direction==Direction::Forward)assert(volume==3*4096);
     if(direction==Direction::InputGradient)assert(volume==3*physical);
     if(direction==Direction::WeightGradient)assert(volume==4096*physical);
     if(direction==Direction::BiasGradient)assert(volume==4096);
     for(int64_t r=0;r<plan.reduction.values;++r){
       const auto physical=(r/64+1)*66+r%64+1;
       assert(plan.reduction.logical(physical)==r);
     }
     assert(!plan.reduction.logical(0));
   }
 }
 Plan fwd{Root{{1,512,7,7},64},Direction::Forward,true};
 assert(fwd.reduction.groups==13);
 for(auto count:{0ll,2147483647ll}){
   bool rejected=false;try{Reduction r(count);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 }
 bool rejected=false;try{Root r{{1,512,7,7},100000};}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 // Actual DW raw-output map, not an invented center-slice ordering.
 std::array<dw_output_layout::Column,6> columns;
 for(int i=0;i<6;++i)columns[i]={i/3*64,i%3};
 dw_output_layout::Pass pass{1,128,0,columns};
 for(int o=0;o<128;++o){
   const auto raw=pass.source_index(o*9+4);assert(raw);
   const int expected=(4+o/32)*6144+(((8*4+(o%32)/8)*8)*8+o%8);
   assert(*raw==expected);
 }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'geometry.cpp'
            binary = source.with_suffix('')
            source.write_text(code)
            compiled = subprocess.run(['c++', '-std=c++17', '-O1', '-fsanitize=address,undefined',
                                       '-I' + str(ROOT / 'xdna_train/_native'), str(source), '-o', str(binary)],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)

    def test_actual_write_event_alias_epoch_and_source_windows(self):
        code = r'''
#include "image_linear.h"
#include "allocation_version.h"
#include <cassert>
int main(){
 using namespace image_linear;
 using namespace step_graph;
 Tensor weight{7,{4096,25088},{25088,1},0,"BFloat16"};
 Value value;value.kind=Value::Tensor_;value.t=weight;
 Value list;list.kind=Value::List;list.list={value};
 Node read;read.args={value};
 Node update;update.args={list};update.writes={0};
 const auto flow=trace({read,update,read,update,read});
 auto p=flow.read(2,0);auto request=flow.read(1,0,{0});
 assert(p && request);
 const auto root=written_flat_field(flow,*p,1,*request,0);
 assert(root && root->values==4096LL*25088 && root->field==0 && !root->cin && !root->cout);
 assert(!written_flat_field(flow,*flow.read(0,0),1,*request,0));
 assert(!written_flat_field(flow,*flow.read(4,0),1,*request,0));
 assert(written_flat_field(flow,*flow.read(4,0),3,*flow.read(3,0,{0}),0));
 auto view=*p;view.view.sizes={1,4096,25088,1};view.view.strides={1,25088,1,99};
 assert(written_flat_field(flow,view,1,*request,0));
 view.view.sid=8;assert(!written_flat_field(flow,view,1,*request,0));
 view=*p;view.view.offset=1;assert(!written_flat_field(flow,view,1,*request,0));
 view=*p;view.view.strides={0,1};assert(!written_flat_field(flow,view,1,*request,0));
 auto shared=flow;shared.writes[1].push_back(shared.writes[1].front());
 assert(!written_flat_field(shared,*p,1,*request,0));
 auto partial=*request;partial.view.field_root=FieldRoot{root->values+1,0};
 assert(!written_flat_field(flow,*p,1,partial,0));
 auto identity=std::make_shared<const allocation_version::Identity>();
 allocation_version::Stamp before(identity,3);
 assert(before.matches(identity,3));assert(!before.matches(identity,4));
 assert(!before.matches(std::make_shared<const allocation_version::Identity>(),3));
 identity.reset();assert(before.identity.expired());
 constexpr size_t region=size_t(1)<<28;
 assert(source_line(14,32,true)==0 && source_line(region/2+2,region+32,true)==region/2);
 const auto windows=bf16_gather::source_windows<state_rows::SourceWindow>(
     {{0,0,16},{region/2,16,16}},region+32,region);
 assert(windows.size()==2 && windows[0].view.offset==0 && windows[0].view.bytes==32 &&
        windows[1].view.offset==region && windows[1].view.bytes==32);
 const auto rejected=[](auto f){bool caught=false;try{f();}catch(const std::invalid_argument&){caught=true;}assert(caught);};
 rejected([]{source_line(15,32,true);});rejected([]{source_line(16,34,false);});
 rejected([]{source_line(16,32,false);});
 check_pairs({4,5,0,1},8,12);
 rejected([]{check_pairs({0,1,0,1},8,12);});rejected([]{check_pairs({1,2},4,12);});
 rejected([]{check_pairs({4,5},4,10);});
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'bindings.cpp'
            binary = source.with_suffix('')
            source.write_text(code)
            compiled = subprocess.run(['c++', '-std=c++17', '-O2', '-I' + str(ROOT / 'xdna_train/_native'),
                                       str(source), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)

    def test_bounded_frame_metadata(self):
        self.assertEqual(LinearFrames(32, 1, 1).key, 'parameter_pack_linear_n32_r1_b1')
        self.assertEqual(LinearFrames(1).input_bytes, 33 * 5120 * 2)
        self.assertEqual(LinearFrames(1).result_bytes, 32 * 512)
        for values in ((0, 0, 0), (33, 0, 0), (1, 0, 1), (1, 2, 0), (1, 1, 2)):
            with self.assertRaises(ValueError):
                LinearFrames(*values)


if __name__ == '__main__':
    unittest.main()
