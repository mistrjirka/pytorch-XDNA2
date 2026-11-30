"""Field widening scatters G without overwriting interleaved P/M/V."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from parameter_pack import ParameterGradient


class GradientFieldsTest(unittest.TestCase):
    def test_native_controls_scatter_and_window_bounds(self):
        source=r'''
#include "parameter_pack_layout.h"
#include <cassert>
#include <iostream>
int main(int argc,char** argv){
  if(argc==1){
    for(int64_t values:{int64_t(0),int64_t(-1),int64_t(65537),INT64_MAX}){
      bool bad=false;try{parameter_pack::GradientField{values}.key(0,1);}catch(const std::invalid_argument&){bad=true;}assert(bad);
    }
    auto f=parameter_pack::GradientField{4097};
    for(auto p:{std::pair<int64_t,int64_t>{-1,1},{1,1},{0,33},{32,2}}){
      bool bad=false;try{f.key(p.first,p.second);}catch(const std::invalid_argument&){bad=true;}assert(bad);
    }
    bool bad=false;try{f.destination_offset(33);}catch(const std::invalid_argument&){bad=true;}assert(bad);return 0;
  }
  parameter_pack::GradientField g{std::stoll(argv[1])};g.validate();
  const int64_t first=std::stoll(argv[2]),count=std::stoll(argv[3]);
  auto field=g.field();const auto view=field.source_view(first,count);
  std::cout<<g.key(first,count)<<"\n"<<g.args(first,count)<<"\n";
  std::cout<<"["<<g.staging_bytes()<<","<<g.destination_bytes()<<","<<view.offset<<","<<view.bytes;
  for(int64_t b=first;b<first+count;++b){
    alignas(64) uint8_t control[64];field.write_control(control,b);
    const auto* words=reinterpret_cast<const int32_t*>(control);
    std::cout<<","<<g.destination_offset(b)<<","<<words[0]<<","<<words[1]<<","<<words[14];
    for(int i=2;i<16;++i)if(i!=14)assert(words[i]==0);
  }
  std::cout<<"]\n";
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'gradient.cpp',Path(directory)/'gradient'
            cpp.write_text(source)
            subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                            '-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            subprocess.run([str(binary)],check=True,capture_output=True,text=True)
            for values in (1,127,128,129,1023,1024,1025,4097,65536):
                blocks=(values+127)//128
                result=bytearray([0xa5])*(((values+1023)//1024)*10240)
                touched=set()
                for first in range(0,blocks,32):
                    count=min(32,blocks-first)
                    spec=ParameterGradient(values,first,count)
                    output=subprocess.run([str(binary),str(values),str(first),str(count)],check=True,capture_output=True,text=True).stdout.splitlines()
                    self.assertEqual('parameter_pack_'+output[0],spec.key)
                    self.assertEqual(output[1],f'--gradient-values {values} --first {first} --count {count}')
                    expected=[spec.field.packed_offset,spec.destination_bytes,spec.field.source_view.offset,spec.field.source_view.bytes]
                    for block in range(first,first+count):
                        destination=spec.destinations(block)[0]-(1<<28)
                        # Independent consumer address: FP32 lane in its 1024-value G chunk.
                        ordinal=block*128
                        self.assertEqual(destination,(ordinal//1024)*10240+(ordinal%1024)*4)
                        expected.extend((destination,min(128,values-ordinal),128,2))
                        for byte in range(destination,destination+512):
                            self.assertNotIn(byte,touched)
                            touched.add(byte);result[byte]=0x37
                    self.assertEqual(json.loads(output[2]),expected)
                for byte,value in enumerate(result):
                    if byte%10240>=4096:self.assertEqual(value,0xa5)

    def test_actual_transfer_owns_buffers_and_checks_source_version(self):
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        first=native.index('void append_gradient_field_input(')
        actual=native[first:native.index('template<class Source>',first)]
        code=r'''
#include "parameter_pack_layout.h"
#include <cassert>
#include <map>
#include <memory>
#include <vector>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("invalid field transfer");}while(false)
using namespace adam_layout;
struct Allocation {int epoch=0;};
namespace at {struct Tensor {struct Storage {Allocation* allocation;Allocation* unsafeGetStorageImpl()const{return allocation;}} value;Storage storage()const{return value;}};}
Allocation* xdna_allocation_of(Allocation* value){return value;}
bool allocation_matches(int stamp,Allocation& value){return stamp==value.epoch;}
struct Conv3x3wPacked {std::vector<uint8_t> data;size_t bytes;void* bo;void* ptr;explicit Conv3x3wPacked(size_t n):data(n),bytes(n),bo(this),ptr(data.data()) {}};
std::vector<std::weak_ptr<Conv3x3wPacked>> allocated;
auto own_buffer(size_t bytes){auto p=std::make_shared<Conv3x3wPacked>(bytes);allocated.push_back(p);return p;}
int shim_bo_sync_to_device(void*){return 0;}const char* shim_last_error(){return "";}
enum class StateField {Parameter,First,Second};
struct StateFieldValue {std::shared_ptr<Conv3x3wPacked> state;int64_t first,values;int stamp;StateField field;};
namespace program_selection {struct Program {};}
namespace program_stream {struct Catalogue {std::string submission_key(const std::string& f,const std::string& k)const{return f+":"+k;}};Catalogue catalogue(){return {};}}
namespace chain_exec {
struct Entry {std::string family,key,args;std::map<std::string,int> selectors;};
using StreamList=std::vector<Entry>;
using Targets=std::map<int,std::vector<std::pair<void*,uint64_t>>>;
}
using WeightUpdateOwners=std::vector<std::shared_ptr<const program_selection::Program>>;
'''+actual+r'''
int main(){
  Allocation allocation;at::Tensor gradient{{&allocation}};
  auto source=own_buffer(8*kInObj*2),destination=own_buffer(12*kInObj*2);
  auto program=std::make_shared<const program_selection::Program>();
  for(int role=0;role<3;++role){
    StateFieldValue field{source,3,4097,0,StateField(role)};
    chain_exec::StreamList stream;std::vector<chain_exec::Targets> targets;WeightUpdateOwners owners;
    std::vector<std::shared_ptr<Conv3x3wPacked>> buffers;
    append_gradient_field_input(field,gradient,7,4097,destination,program,stream,targets,owners,buffers);
    assert(stream.size()==2 && targets.size()==2 && owners.size()==2 && buffers.size()==5);
    const parameter_pack::GradientField layout{4097};
    for(int i=0;i<2;++i){
      const int first=i*32,count=i?1:32;const auto view=layout.field().source_view(first,count);
      const parameter_pack::GradientField local{i?1:4096};
      assert(stream[i].key=="parameter_pack:"+local.key(0,count) && stream[i].args==local.args(0,count));
      assert(targets[i].at(0)[0].first==source->bo && targets[i].at(0)[0].second==uint64_t((3*kInObj+role*kChunk)*2)+view.offset);
      assert(targets[i].at(1)[0].first==buffers[0]->bo && targets[i].at(1)[0].second==uint64_t(first)*64);
      assert(targets[i].at(2)[0].first==buffers[1]->bo && targets[i].at(2)[1].first==destination->bo && targets[i].at(2)[1].second==7*kInObj*2+layout.destination_offset(first));
    }
    const auto* headers=static_cast<const int32_t*>(buffers[0]->ptr);
    assert(headers[32*16]==1 && headers[63*16]==0 && headers[63*16+14]==2);
    std::weak_ptr<Conv3x3wPacked> temporary=buffers[0];assert(!temporary.expired());buffers.clear();assert(temporary.expired());
    const auto before=allocated.size();stream.clear();targets.clear();owners.clear();
    allocation.epoch=1;bool stale=false;
    try{append_gradient_field_input(field,gradient,7,4097,destination,program,stream,targets,owners,buffers);}catch(const std::runtime_error&){stale=true;}
    assert(stale && allocated.size()==before && stream.empty() && buffers.empty());allocation.epoch=0;
    bool short_target=false;
    try{append_gradient_field_input(field,gradient,8,4097,destination,program,stream,targets,owners,buffers);}catch(const std::runtime_error&){short_target=true;}
    assert(short_target && allocated.size()==before && stream.empty() && buffers.empty());
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'transfer.cpp',Path(directory)/'transfer'
            cpp.write_text(code)
            subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                            '-I',str(ROOT/'xdna_train/_native'),str(cpp),'-o',str(binary)],check=True,capture_output=True,text=True)
            subprocess.run([str(binary)],check=True,capture_output=True,text=True)

    def test_invalid_gradient_formats(self):
        for values,first,count in ((0,0,1),(-1,0,1),(65537,0,1),(True,0,1),(1025,1,1),(1025,0,33),(1025,0,10)):
            with self.subTest(values=values,first=first,count=count),self.assertRaises((ValueError,TypeError)):
                ParameterGradient(values,first,count)
        with self.assertRaises(ValueError):ParameterGradient(1025,0,9).destinations(9)


if __name__=='__main__':unittest.main()
